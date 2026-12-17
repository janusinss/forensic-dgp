#!/usr/bin/env python3
"""R3-PH Filipino CodeFormer Completion Fine-Tuning Pipeline.

Trains a drop-in 497-tensor CodeFormer completion checkpoint (`{'params_ema': state_dict}`,
CPU float32, finite, strict=True compatible with `completion_runtime.load_frozen_cpu_completion`)
starting from `codeformer_completion_r2.pth`.

Key architectural and training improvements over R2:
1. Native spatial-w SFT modulation (`w_in=0.0` inside hole, `w_out=1.0` outside) + Masked-AdaIN
   during training so `Fuse_sft_block` never flattens lips/nose from white (+1.0) mask skips.
2. Filipino-first cohort weighting (Filipino 4x vs SEA 1x) from `manifest.json`.
3. Four realistic covering regimes (KN95/surgical, half-face vertical, opaque sunglasses,
   irregular/combined strokes) + photometric/CCTV degradations with strict `lo <= hi` RNG guards.
4. Composite loss:
   - 16x16 Codebook Token CE (`hole=1.0, ring_1cell=0.5, visible=0.15`) + Latent MSE from frozen R2 teacher
   - raw512 Hole L1 (1.0) + Seam L1 (1.0) + Gradient/Edge L1 (0.25) + Multi-scale Perceptual (0.15)
   - Differentiable CIE-LAB Skin-Chroma Continuity Loss (0.20)
   - Explicit 1.5x Lower-Face Mouth [y:0.62..0.84, x:0.32..0.68] & Nose [y:0.42..0.66, x:0.38..0.62] weighting
   - L2 Trust-Region Anchor (coef=1e-4) toward R2 weights
5. Dual compute support:
   - Kaggle 2x T4 (`--device cuda --amp --steps 2500 --batch-size 4`, automatic DataParallel)
   - Local RTX 3050 4GB (`--device cuda --amp --grad-checkpoint --batch-size 1 --grad-accum 4`)
   - CPU dry-run smoke test (`--device cpu --steps 2 --smoke-test`)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torch.utils.checkpoint as grad_ckpt


# ---------------------------------------------------------------------------
# Constants & Canonical FFHQ Anatomy Boxes
# ---------------------------------------------------------------------------
EXPECTED_NUM_TENSORS = 497
COVERING_REGIMES: Tuple[str, ...] = (
    "kn95_surgical",
    "half_face",
    "sunglasses",
    "irregular_combined",
)

# Canonical FFHQ 512x512 normalized [y0, y1, x0, x1] anatomy boxes
FFHQ_MOUTH_BOX: Tuple[float, float, float, float] = (0.62, 0.84, 0.32, 0.68)
FFHQ_NOSE_BOX: Tuple[float, float, float, float] = (0.42, 0.66, 0.38, 0.62)
FFHQ_SKIN_ELLIPSE: Tuple[float, float, float, float] = (0.50, 0.535, 0.325, 0.405)  # cx, cy, rx, ry


# ---------------------------------------------------------------------------
# Guarded RNG Helpers (learned-invariants.md [ml-training])
# Every lo <= hi is derived relative to image dims/range and guarded by hi > lo.
# ---------------------------------------------------------------------------
def safe_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Return uniform sample in [lo, hi] if hi > lo else lo."""
    lo_f = float(lo)
    hi_f = float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        raise ValueError(f"Non-finite bounds in safe_uniform: lo={lo_f}, hi={hi_f}")
    if hi_f > lo_f:
        return float(rng.uniform(lo_f, hi_f))
    return lo_f


def safe_integers(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Return integer sample in [lo, hi) if hi > lo else lo."""
    lo_i = int(lo)
    hi_i = int(hi)
    if hi_i > lo_i:
        return int(rng.integers(lo_i, hi_i))
    return lo_i


def safe_int_inclusive(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Return integer sample in [lo, hi] if hi > lo else lo."""
    lo_i = int(lo)
    hi_i = int(hi)
    if hi_i > lo_i:
        return int(rng.integers(lo_i, hi_i + 1))
    return lo_i


def _clamp_box_coords(
    lo: int,
    hi: int,
    min_val: int,
    max_val: int,
) -> Tuple[int, int]:
    """Clamp integer bounds cleanly into [min_val, max_val] with lo <= hi."""
    lo_c = max(min_val, min(int(lo), max_val))
    hi_c = max(lo_c, min(int(hi), max_val))
    return lo_c, hi_c


# ---------------------------------------------------------------------------
# Realistic Covering Mask Generator (4 Regimes)
# ---------------------------------------------------------------------------
def _draw_kn95_surgical_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """KN95 / surgical lower-face mask polygon covering mouth + lower nose + cheeks."""
    mask = np.zeros((h, w), dtype=np.uint8)
    s = float(min(h, w))

    # Nose-bridge apex (peaked KN95 or flatter surgical top edge)
    is_kn95 = safe_uniform(rng, 0.0, 1.0) < 0.65
    cx = w * safe_uniform(rng, 0.46, 0.54)
    apex_y = h * safe_uniform(rng, 0.43, 0.53)
    upper_side_y = h * safe_uniform(rng, 0.50, 0.60) if is_kn95 else apex_y + h * safe_uniform(rng, 0.0, 0.04)
    lower_cheek_y = h * safe_uniform(rng, 0.72, 0.84)
    chin_y = h * safe_uniform(rng, 0.82, 0.95)

    left_x_top = w * safe_uniform(rng, 0.17, 0.27)
    right_x_top = w * safe_uniform(rng, 0.73, 0.83)
    left_x_bot = w * safe_uniform(rng, 0.22, 0.34)
    right_x_bot = w * safe_uniform(rng, 0.66, 0.78)

    # Slight in-plane roll
    angle_rad = math.radians(safe_uniform(rng, -8.0, 8.0))
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

    raw_pts = [
        (cx, apex_y),
        (cx + (right_x_top - cx) * 0.55, apex_y + (upper_side_y - apex_y) * 0.45),
        (right_x_top, upper_side_y),
        (right_x_bot, lower_cheek_y),
        (cx + (right_x_bot - cx) * 0.45, chin_y - h * 0.02),
        (cx, chin_y),
        (cx - (cx - left_x_bot) * 0.45, chin_y - h * 0.02),
        (left_x_bot, lower_cheek_y),
        (left_x_top, upper_side_y),
        (cx - (cx - left_x_top) * 0.55, apex_y + (upper_side_y - apex_y) * 0.45),
    ]
    pts = []
    pivot_x, pivot_y = 0.5 * w, 0.66 * h
    for px, py in raw_pts:
        dx, dy = px - pivot_x, py - pivot_y
        rx = pivot_x + dx * cos_a - dy * sin_a
        ry = pivot_y + dx * sin_a + dy * cos_a
        pts.append([
            max(0, min(w - 1, int(round(rx)))),
            max(0, min(h - 1, int(round(ry)))),
        ])
    poly = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [poly], 1)

    # Optional subtle chin rounding + ear-loop straps
    if safe_uniform(rng, 0.0, 1.0) < 0.40:
        strap_t = max(1, int(round(s * safe_uniform(rng, 0.005, 0.015))))
        cv2.line(mask, tuple(pts[2]), (w - 1, max(0, min(h - 1, int(round(h * safe_uniform(rng, 0.44, 0.56)))))), 1, strap_t)
        cv2.line(mask, tuple(pts[8]), (0, max(0, min(h - 1, int(round(h * safe_uniform(rng, 0.44, 0.56)))))), 1, strap_t)

    # Optional clear-glasses rim + KN95 combination (35% chance, mirrors real glasses+KN95 cases)
    if safe_uniform(rng, 0.0, 1.0) < 0.35:
        eye_cy = h * safe_uniform(rng, 0.43, 0.49)
        half_sep = w * safe_uniform(rng, 0.13, 0.17)
        lens_rx = max(2, int(round(w * safe_uniform(rng, 0.075, 0.115))))
        lens_ry = max(2, int(round(h * safe_uniform(rng, 0.055, 0.085))))
        rim_t = max(1, int(round(s * safe_uniform(rng, 0.010, 0.022))))
        l_c = (max(0, min(w - 1, int(round(0.5 * w - half_sep)))), max(0, min(h - 1, int(round(eye_cy)))))
        r_c = (max(0, min(w - 1, int(round(0.5 * w + half_sep)))), max(0, min(h - 1, int(round(eye_cy)))))
        cv2.ellipse(mask, l_c, (lens_rx, lens_ry), 0.0, 0, 360, 1, rim_t)
        cv2.ellipse(mask, r_c, (lens_rx, lens_ry), 0.0, 0, 360, 1, rim_t)
        cv2.line(
            mask,
            (min(w - 1, l_c[0] + lens_rx), l_c[1]),
            (max(0, r_c[0] - lens_rx), r_c[1]),
            1,
            rim_t,
        )
    return mask


def _draw_half_face_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Left or right half-face vertical occlusion (paper/sheet/hand) with slight tilt."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cover_left = safe_integers(rng, 0, 2) == 0

    split_x_mid = w * safe_uniform(rng, 0.44, 0.56)
    tilt_dx = w * safe_uniform(rng, -0.10, 0.10)
    top_y = int(round(h * safe_uniform(rng, 0.0, 0.14)))
    bot_y = int(round(h * safe_uniform(rng, 0.86, 1.00)))
    top_y, bot_y = _clamp_box_coords(top_y, bot_y, 0, h - 1)
    if bot_y <= top_y:
        top_y, bot_y = 0, h - 1

    x_top = max(1, min(w - 2, int(round(split_x_mid - tilt_dx))))
    x_bot = max(1, min(w - 2, int(round(split_x_mid + tilt_dx))))

    if cover_left:
        outer_x = max(0, int(round(w * safe_uniform(rng, 0.0, 0.10))))
        poly = np.asarray(
            [[outer_x, top_y], [x_top, top_y], [x_bot, bot_y], [outer_x, bot_y]],
            dtype=np.int32,
        )
    else:
        outer_x = min(w - 1, int(round(w * safe_uniform(rng, 0.90, 1.00))))
        poly = np.asarray(
            [[x_top, top_y], [outer_x, top_y], [outer_x, bot_y], [x_bot, bot_y]],
            dtype=np.int32,
        )
    cv2.fillPoly(mask, [poly.reshape((-1, 1, 2))], 1)
    return mask


def _draw_sunglasses_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Opaque sunglasses or eye-bar covering eyes + nose bridge."""
    mask = np.zeros((h, w), dtype=np.uint8)
    s = float(min(h, w))

    eye_cy = h * safe_uniform(rng, 0.42, 0.49)
    angle_deg = safe_uniform(rng, -7.0, 7.0)
    use_eyebar = safe_uniform(rng, 0.0, 1.0) < 0.30

    if use_eyebar:
        bar_w = max(2.0, w * safe_uniform(rng, 0.56, 0.72))
        bar_h = max(2.0, h * safe_uniform(rng, 0.13, 0.21))
        cx = w * safe_uniform(rng, 0.47, 0.53)
        rect = ((cx, eye_cy), (bar_w, bar_h), angle_deg)
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillPoly(mask, [box.reshape((-1, 1, 2))], 1)
    else:
        cx = w * safe_uniform(rng, 0.48, 0.52)
        half_sep = w * safe_uniform(rng, 0.13, 0.17)
        lens_rx = max(2, int(round(w * safe_uniform(rng, 0.09, 0.14))))
        lens_ry = max(2, int(round(h * safe_uniform(rng, 0.06, 0.11))))
        rad = math.radians(angle_deg)
        dx = half_sep * math.cos(rad)
        dy = half_sep * math.sin(rad)

        l_center = (max(0, min(w - 1, int(round(cx - dx)))), max(0, min(h - 1, int(round(eye_cy - dy)))))
        r_center = (max(0, min(w - 1, int(round(cx + dx)))), max(0, min(h - 1, int(round(eye_cy + dy)))))
        cv2.ellipse(mask, l_center, (lens_rx, lens_ry), angle_deg, 0, 360, 1, -1)
        cv2.ellipse(mask, r_center, (lens_rx, lens_ry), angle_deg, 0, 360, 1, -1)

        # Bridge + temples
        bridge_t = max(1, int(round(s * safe_uniform(rng, 0.020, 0.045))))
        cv2.line(mask, l_center, r_center, 1, bridge_t)
        temple_t = max(1, int(round(s * safe_uniform(rng, 0.012, 0.025))))
        cv2.line(mask, l_center, (max(0, int(round(w * 0.10))), l_center[1]), 1, temple_t)
        cv2.line(mask, r_center, (min(w - 1, int(round(w * 0.90))), r_center[1]), 1, temple_t)
    return mask


def _draw_irregular_combined_mask(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Random curved brush strokes / partial hand / scarf / combined occlusion."""
    mask = np.zeros((h, w), dtype=np.uint8)
    s = float(min(h, w))

    # Optional base scarf or hand blob (45% chance)
    if safe_uniform(rng, 0.0, 1.0) < 0.45:
        if safe_uniform(rng, 0.0, 1.0) < 0.55:
            # Scarf / collar rising over chin & mouth
            y_left = int(round(h * safe_uniform(rng, 0.58, 0.78)))
            y_mid = int(round(h * safe_uniform(rng, 0.54, 0.74)))
            y_right = int(round(h * safe_uniform(rng, 0.58, 0.78)))
            poly = np.asarray(
                [
                    [0, max(0, min(h - 1, y_left))],
                    [w // 2, max(0, min(h - 1, y_mid))],
                    [w - 1, max(0, min(h - 1, y_right))],
                    [w - 1, h - 1],
                    [0, h - 1],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [poly.reshape((-1, 1, 2))], 1)
        else:
            # Partial hand / palm ellipse over cheek/mouth/nose
            cx = int(round(w * safe_uniform(rng, 0.28, 0.72)))
            cy = int(round(h * safe_uniform(rng, 0.45, 0.78)))
            rx = max(2, int(round(w * safe_uniform(rng, 0.10, 0.24))))
            ry = max(2, int(round(h * safe_uniform(rng, 0.12, 0.28))))
            ang = safe_uniform(rng, -45.0, 45.0)
            cv2.ellipse(mask, (cx, cy), (rx, ry), ang, 0, 360, 1, -1)

    # 2 to 5 curved thick brush strokes inside face bounds
    n_strokes = safe_int_inclusive(rng, 2, 5)
    min_thick = max(1, int(round(s * 0.03)))
    max_thick = max(min_thick, int(round(s * 0.11)))
    x_lo, x_hi = _clamp_box_coords(int(round(0.14 * w)), int(round(0.86 * w)), 0, w - 1)
    y_lo, y_hi = _clamp_box_coords(int(round(0.24 * h)), int(round(0.90 * h)), 0, h - 1)

    for _ in range(n_strokes):
        n_verts = safe_int_inclusive(rng, 3, 6)
        vx = safe_int_inclusive(rng, x_lo, x_hi)
        vy = safe_int_inclusive(rng, y_lo, y_hi)
        pts = [(vx, vy)]
        step_span = max(1, int(round(s * 0.18)))
        for _ in range(n_verts - 1):
            nx = max(x_lo, min(x_hi, vx + safe_int_inclusive(rng, -step_span, step_span)))
            ny = max(y_lo, min(y_hi, vy + safe_int_inclusive(rng, -step_span, step_span)))
            pts.append((nx, ny))
            vx, vy = nx, ny
        thick = safe_int_inclusive(rng, min_thick, max_thick)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(mask, p0, p1, 1, thickness=thick)
            cv2.circle(mask, p1, max(1, thick // 2), 1, -1)

    return mask


def generate_covering_mask(
    height: int,
    width: int,
    rng: np.random.Generator,
    regime: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Generate a binary uint8 {0, 1} covering mask of shape (height, width).

    Strictly enforces `lo <= hi` relative to `(height, width)` and guarantees
    a non-empty mask with bounded coverage `<= 0.72` across any resolution >= 16.
    """
    h = int(height)
    w = int(width)
    if h < 16 or w < 16:
        raise ValueError(f"Expected height, width >= 16; got ({h}, {w})")

    if regime is None:
        # Weighted toward KN95/surgical (40%), half-face (20%), sunglasses (20%), irregular (20%)
        u = safe_uniform(rng, 0.0, 1.0)
        if u < 0.40:
            chosen = "kn95_surgical"
        elif u < 0.60:
            chosen = "half_face"
        elif u < 0.80:
            chosen = "sunglasses"
        else:
            chosen = "irregular_combined"
    else:
        if regime not in COVERING_REGIMES:
            raise ValueError(f"Unknown mask regime {regime!r}; expected one of {COVERING_REGIMES}")
        chosen = regime

    if chosen == "kn95_surgical":
        mask = _draw_kn95_surgical_mask(h, w, rng)
    elif chosen == "half_face":
        mask = _draw_half_face_mask(h, w, rng)
    elif chosen == "sunglasses":
        mask = _draw_sunglasses_mask(h, w, rng)
    else:
        mask = _draw_irregular_combined_mask(h, w, rng)

    mask = (mask > 0).astype(np.uint8)
    cov = float(mask.mean())
    if cov > 0.72:
        # Trim outer border to preserve sufficient visible facial support for completion
        y0 = int(round(0.12 * h))
        y1 = max(y0 + 1, int(round(0.92 * h)))
        x0 = int(round(0.12 * w))
        x1 = max(x0 + 1, int(round(0.88 * w)))
        crop_keep = np.zeros_like(mask)
        crop_keep[y0:y1, x0:x1] = 1
        mask = (mask & crop_keep).astype(np.uint8)
        cov = float(mask.mean())

    if cov <= 0.005:
        # Deterministic resolution-scaled lower-face fallback
        y0, y1 = _clamp_box_coords(int(round(0.55 * h)), int(round(0.85 * h)), 0, h - 1)
        x0, x1 = _clamp_box_coords(int(round(0.28 * w)), int(round(0.72 * w)), 0, w - 1)
        mask[y0 : max(y0 + 1, y1), x0 : max(x0 + 1, x1)] = 1

    return (mask > 0).astype(np.uint8), chosen


def apply_photometric_cctv_degradation(
    rgb_u8: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.70,
) -> np.ndarray:
    """Apply realistic photometric / CCTV / mobile-camera degradations to RGB uint8 image.

    Returns float32 RGB in [0.0, 1.0]. Every random bound is relative to image dimensions
    and guarded with `lo <= hi`.
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array; got shape {rgb_u8.shape}")
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    img = rgb_u8.astype(np.float32) / np.float32(255.0)
    if safe_uniform(rng, 0.0, 1.0) >= float(prob):
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    # 1. Brightness / contrast / gamma / warm-cool white balance
    if safe_uniform(rng, 0.0, 1.0) < 0.75:
        gain = safe_uniform(rng, 0.85, 1.18)
        bias = safe_uniform(rng, -0.06, 0.06)
        gamma = safe_uniform(rng, 0.85, 1.20)
        wb = np.array(
            [
                safe_uniform(rng, 0.93, 1.08),
                safe_uniform(rng, 0.96, 1.04),
                safe_uniform(rng, 0.92, 1.08),
            ],
            dtype=np.float32,
        )
        img = np.clip(img * gain + bias, 0.0, 1.0)
        img = np.power(np.maximum(img, 1e-6), gamma) * wb[None, None, :]
        img = np.clip(img, 0.0, 1.0)

    # 2. Mild CCTV blur / resolution down-up sampling (strictly scaled to min(h, w))
    min_side = min(h, w)
    if min_side >= 32 and safe_uniform(rng, 0.0, 1.0) < 0.45:
        if safe_uniform(rng, 0.0, 1.0) < 0.55:
            scale_lo = max(0.35, 24.0 / float(min_side))
            scale_hi = max(scale_lo, 0.85)
            scale = safe_uniform(rng, scale_lo, scale_hi)
            dw = max(16, int(round(w * scale)))
            dh = max(16, int(round(h * scale)))
            small = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
            interp_up = cv2.INTER_LINEAR if safe_integers(rng, 0, 2) == 0 else cv2.INTER_CUBIC
            img = cv2.resize(small, (w, h), interpolation=interp_up)
        else:
            max_sigma = max(0.25, min(1.8, float(min_side) / 128.0))
            sigma = safe_uniform(rng, 0.25, max_sigma)
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # 3. JPEG compression artifacts
    if safe_uniform(rng, 0.0, 1.0) < 0.50:
        q = safe_int_inclusive(rng, 38, 92)
        bgr_u8 = np.rint(np.clip(img[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", bgr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None and dec.shape[:2] == (h, w):
                img = dec[..., ::-1].astype(np.float32) / np.float32(255.0)

    # 4. Mild sensor Gaussian noise
    if safe_uniform(rng, 0.0, 1.0) < 0.45:
        noise_std = safe_uniform(rng, 0.004, 0.024)
        noise = rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
        img = img + noise

    return np.clip(np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# CodeFormer Dynamic Loader (works from repo root OR Kaggle dataset bundle)
# ---------------------------------------------------------------------------
def load_codeformer_class(arch_dir: Optional[Path] = None):
    """Load canonical `CodeFormer` class without polluting sys.modules with broken imports."""
    candidates: List[Path] = []
    if arch_dir is not None:
        candidates.append(Path(arch_dir))
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    candidates.extend(
        [
            repo_root / "integrated_app" / "third_party" / "codeformer_completion",
            script_dir / "codeformer_completion",
            Path("/kaggle/input/forensic-dgp-r3-ph-bundle/codeformer_completion"),
            Path("/kaggle/working/codeformer_completion"),
        ]
    )
    resolved: Optional[Path] = None
    for cand in candidates:
        if (cand / "codeformer_arch.py").is_file() and (cand / "vqgan_arch.py").is_file() and (cand / "registry.py").is_file():
            resolved = cand.resolve()
            break
    if resolved is None:
        raise FileNotFoundError(
            "Could not locate codeformer_arch.py / vqgan_arch.py / registry.py in: "
            + ", ".join(str(c) for c in candidates)
        )

    pkg_name = "_r3_codeformer_completion_pkg"
    if f"{pkg_name}.codeformer_arch" in sys.modules:
        return sys.modules[f"{pkg_name}.codeformer_arch"].CodeFormer

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(resolved)]
    sys.modules[pkg_name] = pkg

    for mod_stem in ("registry", "vqgan_arch", "codeformer_arch"):
        full_name = f"{pkg_name}.{mod_stem}"
        spec = importlib.util.spec_from_file_location(full_name, str(resolved / f"{mod_stem}.py"))
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load spec for {resolved / (mod_stem + '.py')}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)

    return sys.modules[f"{pkg_name}.codeformer_arch"].CodeFormer


def build_r3_codeformer(
    arch_dir: Optional[Path] = None,
    fix_modules: Optional[Sequence[str]] = ("quantize", "generator"),
):
    """Instantiate exact 497-tensor CodeFormer completion architecture."""
    CodeFormerCls = load_codeformer_class(arch_dir)
    net = CodeFormerCls(
        dim_embd=512,
        codebook_size=512,
        n_head=8,
        n_layers=9,
        connect_list=["32", "64", "128"],
        fix_modules=list(fix_modules) if fix_modules is not None else None,
    )
    if len(net.state_dict()) != EXPECTED_NUM_TENSORS:
        raise RuntimeError(f"Expected {EXPECTED_NUM_TENSORS} tensors, got {len(net.state_dict())}")
    return net


def load_r2_params_ema(checkpoint_path: Path) -> Dict[str, torch.Tensor]:
    """Load and validate `{'params_ema': state_dict}` checkpoint."""
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "params_ema" not in ckpt:
        raise ValueError(f"Checkpoint {checkpoint_path} must contain 'params_ema' dict.")
    params = ckpt["params_ema"]
    if len(params) != EXPECTED_NUM_TENSORS:
        raise ValueError(f"Expected {EXPECTED_NUM_TENSORS} keys in params_ema, got {len(params)}")
    out: Dict[str, torch.Tensor] = {}
    for k, v in params.items():
        t = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Non-finite weights in {checkpoint_path} key {k!r}")
        out[k] = t
    return out


def compute_logical_state_sha256(params_ema: Dict[str, torch.Tensor]) -> str:
    """Compute exact logical SHA-256 matching `completion_runtime.load_frozen_cpu_completion`."""
    h = hashlib.sha256()
    for name, value in sorted(params_ema.items()):
        v = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(name.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(str(v.dtype).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def export_r3_checkpoint(
    ema_state: Dict[str, torch.Tensor],
    out_path: Path,
    expected_keys: Optional[Sequence[str]] = None,
    *,
    compute_sha: bool = True,
) -> Tuple[int, str]:
    """Export verified 497-tensor finite CPU float32 `{'params_ema': ...}` checkpoint."""
    clean_state: Dict[str, torch.Tensor] = {}
    for k, v in ema_state.items():
        t = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(t).all().item()):
            raise RuntimeError(f"Refusing to export non-finite tensor {k!r}")
        clean_state[k] = t
    if len(clean_state) != EXPECTED_NUM_TENSORS:
        raise RuntimeError(f"Expected {EXPECTED_NUM_TENSORS} exported tensors, got {len(clean_state)}")
    if expected_keys is not None and set(clean_state.keys()) != set(expected_keys):
        missing = sorted(set(expected_keys) - set(clean_state.keys()))
        extra = sorted(set(clean_state.keys()) - set(expected_keys))
        raise RuntimeError(f"Export key mismatch: missing={missing[:5]}, extra={extra[:5]}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save({"params_ema": clean_state}, tmp_path)
    os.replace(tmp_path, out_path)
    sha = compute_logical_state_sha256(clean_state) if compute_sha else ""
    return len(clean_state), sha


# ---------------------------------------------------------------------------
# DataParallel-Safe Spatial-w + Masked-AdaIN Training Wrapper
# ---------------------------------------------------------------------------
class R3SpatialCodeFormerWrapper(nn.Module):
    """Executes canonical CodeFormer with native Spatial-w SFT modulation + Masked-AdaIN.

    Because `mask512` is passed as a forward argument (rather than captured in a closure),
    this wrapper works identically on CPU, single GPU, and `nn.DataParallel` (Kaggle 2x T4),
    and leaves `self.net` state_dict completely untouched (exact 497 keys).
    """

    def __init__(
        self,
        net: nn.Module,
        *,
        w_in: float = 0.0,
        w_out: float = 1.0,
        adain_alpha: float = 0.55,
        feather_ksize: int = 3,
        ste_scale: float = 0.25,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.net = net
        self.w_in = float(w_in)
        self.w_out = float(w_out)
        self.adain_alpha = float(adain_alpha)
        self.feather_ksize = int(feather_ksize)
        self.ste_scale = float(ste_scale)
        self.grad_checkpoint = bool(grad_checkpoint)

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpoint and self.training and x.requires_grad:
            return grad_ckpt.checkpoint(block, x, use_reentrant=False)
        return block(x)

    def _apply_masked_adain(
        self,
        quant_feat: torch.Tensor,
        lq_feat: torch.Tensor,
        mask512: torch.Tensor,
        adain_alpha_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = quant_feat.shape
        if adain_alpha_override is not None:
            alpha_vec = adain_alpha_override.to(device=quant_feat.device, dtype=quant_feat.dtype).reshape(b, 1, 1, 1)
            if float(alpha_vec.max().item()) <= 0.0:
                return quant_feat
        else:
            if self.adain_alpha <= 0.0:
                return quant_feat
            alpha_vec = torch.full((b, 1, 1, 1), float(self.adain_alpha), device=quant_feat.device, dtype=quant_feat.dtype)

        if mask512.shape[-2] == 512 and mask512.shape[-1] == 512 and h > 0 and 512 % h == 0 and h == w:
            m_small = F.avg_pool2d(mask512, kernel_size=512 // h)
        else:
            m_small = F.interpolate(mask512, size=(h, w), mode="area")

        vis = (m_small < 0.25).to(dtype=quant_feat.dtype)
        # Per-sample fallback to m_small < 0.55 if very heavily masked
        vis_counts = vis.reshape(b, 1, -1).sum(dim=2, keepdim=True)
        vis_loose = (m_small < 0.55).to(dtype=quant_feat.dtype)
        use_loose = (vis_counts < 16.0).reshape(b, 1, 1, 1)
        vis = torch.where(use_loose, vis_loose, vis)

        vis_flat = vis.reshape(b, 1, -1)
        denom = vis_flat.sum(dim=2, keepdim=True).clamp_min(1.0)
        valid_sample = (vis_flat.sum(dim=2, keepdim=True) >= 12.0).to(dtype=quant_feat.dtype).reshape(b, 1, 1, 1)

        lq_flat = lq_feat.reshape(b, c, -1)
        q_flat = quant_feat.reshape(b, c, -1)

        s_mean = (lq_flat * vis_flat).sum(dim=2, keepdim=True) / denom
        s_var = (((lq_flat - s_mean) ** 2) * vis_flat).sum(dim=2, keepdim=True) / denom
        s_std = (s_var + 1e-5).sqrt()

        c_mean = (q_flat * vis_flat).sum(dim=2, keepdim=True) / denom
        c_var = (((q_flat - c_mean) ** 2) * vis_flat).sum(dim=2, keepdim=True) / denom
        c_std = (c_var + 1e-5).sqrt()

        ratio = (s_std / c_std).clamp(0.65, 1.50)
        normed = ((q_flat - c_mean) * ratio + s_mean).reshape(b, c, h, w)
        alpha = alpha_vec * valid_sample
        return quant_feat * (1.0 - alpha) + normed * alpha

    def forward(
        self,
        x: torch.Tensor,
        mask512: torch.Tensor,
        regime_params: Optional[torch.Tensor] = None,
        code_only: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        net = self.net
        enc_feat_dict: Dict[str, torch.Tensor] = {}
        out_list = [net.fuse_encoder_block[f_size] for f_size in net.connect_list]

        enc_trainable = any(p.requires_grad for p in net.encoder.parameters())
        h = x
        if not enc_trainable:
            with torch.no_grad():
                for i, block in enumerate(net.encoder.blocks):
                    h = block(h)
                    if i in out_list:
                        enc_feat_dict[str(h.shape[-1])] = h
        else:
            for i, block in enumerate(net.encoder.blocks):
                h = self._run_block(block, h)
                if i in out_list:
                    enc_feat_dict[str(h.shape[-1])] = h

        lq_feat = h
        pos_emb = net.position_emb.unsqueeze(1).repeat(1, lq_feat.shape[0], 1)
        query_emb = net.feat_emb(lq_feat.flatten(2).permute(2, 0, 1))
        for layer in net.ft_layers:
            if self.grad_checkpoint and self.training and query_emb.requires_grad:
                query_emb = grad_ckpt.checkpoint(
                    lambda q, p, lyr=layer: lyr(q, query_pos=p),
                    query_emb,
                    pos_emb,
                    use_reentrant=False,
                )
            else:
                query_emb = layer(query_emb, query_pos=pos_emb)

        logits = net.idx_pred_layer(query_emb).permute(1, 0, 2)  # (B, 256, 512)
        if code_only:
            # DataParallel-safe empty placeholder for Stage-II code-only training
            return torch.empty((x.shape[0], 0), device=x.device, dtype=x.dtype), logits, lq_feat

        # Hard discrete codebook lookup (exact inference match) + optional scaled STE
        soft_one_hot = F.softmax(logits.float(), dim=2)
        _, top_idx = torch.topk(soft_one_hot, 1, dim=2)
        hard_quant = net.quantize.get_codebook_feat(top_idx, shape=[lq_feat.shape[0], 16, 16, 256])
        hard_quant = hard_quant.to(dtype=lq_feat.dtype)

        if self.training and self.ste_scale > 0.0 and logits.requires_grad:
            emb_w = net.quantize.embedding.weight.detach().to(dtype=soft_one_hot.dtype)
            soft_quant = torch.einsum("btn,nc->btc", soft_one_hot, emb_w)
            soft_quant = soft_quant.permute(0, 2, 1).reshape(lq_feat.shape).to(dtype=lq_feat.dtype)
            quant_feat = hard_quant + float(self.ste_scale) * (soft_quant - soft_quant.detach())
        else:
            quant_feat = hard_quant.detach()

        # Per-sample or default regime params: [w_in_32, w_in_64, w_in_128, adain_alpha]
        if regime_params is not None:
            rp = regime_params.to(device=quant_feat.device, dtype=quant_feat.dtype)
            w_in_by_size = {
                "32": rp[:, 0].reshape(-1, 1, 1, 1),
                "64": rp[:, 1].reshape(-1, 1, 1, 1),
                "128": rp[:, 2].reshape(-1, 1, 1, 1),
            }
            adain_alpha_override: Optional[torch.Tensor] = rp[:, 3]
        else:
            w_in_by_size = None
            adain_alpha_override = None

        # Masked-AdaIN matching visible lq_feat statistics
        quant_feat = self._apply_masked_adain(quant_feat, lq_feat, mask512, adain_alpha_override=adain_alpha_override)

        # Generator + Spatial-w Fuse_sft_block (w_in inside hole, w_out outside)
        g = quant_feat
        fuse_list = [net.fuse_generator_block[f_size] for f_size in net.connect_list]
        for i, block in enumerate(net.generator.blocks):
            g = self._run_block(block, g)
            if i in fuse_list:
                f_size = str(g.shape[-1])
                s = int(f_size)
                m_s = F.interpolate(mask512.to(dtype=g.dtype), size=(s, s), mode="bilinear", align_corners=False)
                if self.feather_ksize >= 3:
                    pad = self.feather_ksize // 2
                    m_s = F.avg_pool2d(m_s, kernel_size=self.feather_ksize, stride=1, padding=pad)
                w_in_s = w_in_by_size[f_size].to(dtype=g.dtype) if w_in_by_size is not None else self.w_in
                w_spatial = (1.0 - m_s) * self.w_out + m_s * w_in_s
                dec_feat = g
                fused = net.fuse_convs_dict[f_size](enc_feat_dict[f_size].detach(), dec_feat, 1.0)
                g = dec_feat + w_spatial * (fused - dec_feat)

        return g, logits, lq_feat


STAGE3_LARGE_SW_PRESETS: Tuple[Tuple[float, float, float, float], ...] = (
    (0.45, 0.30, 0.15, 0.55),
    (0.35, 0.25, 0.15, 0.55),
    (0.30, 0.30, 0.30, 0.55),
    (0.15, 0.15, 0.15, 0.55),
    (0.45, 0.45, 0.45, 0.55),
)


def make_regime_tensor(
    batch_size: int,
    w_in_32: float,
    w_in_64: float,
    w_in_128: float,
    adain_alpha: float,
    device: torch.device,
) -> torch.Tensor:
    row = torch.tensor([w_in_32, w_in_64, w_in_128, adain_alpha], device=device, dtype=torch.float32)
    return row.unsqueeze(0).expand(int(batch_size), 4).contiguous()


def sample_stage3_regime_params(
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, str]:
    """Per-batch randomized Stage-III inference regimes:
    40% base_w1 (w_in=1.0, adain=0.0),
    35% large_sw_adain (w_in in {0.15, 0.30, 0.45}, adain=0.55),
    25% sw0_adain (w_in=0.0, adain=0.55).
    """
    u = safe_uniform(rng, 0.0, 1.0)
    if u < 0.40:
        return make_regime_tensor(batch_size, 1.0, 1.0, 1.0, 0.0, device), "base_w1"
    if u < 0.75:
        preset = STAGE3_LARGE_SW_PRESETS[safe_integers(rng, 0, len(STAGE3_LARGE_SW_PRESETS))]
        return make_regime_tensor(batch_size, preset[0], preset[1], preset[2], preset[3], device), "large_sw_adain"
    return make_regime_tensor(batch_size, 0.0, 0.0, 0.0, 0.55, device), "sw0_adain"


class FrozenR2Teacher(nn.Module):
    """Frozen R2 VQGAN encoder + quantizer producing clean 16x16 ground-truth codes & latents."""

    def __init__(self, r2_net: nn.Module):
        super().__init__()
        self.encoder = copy.deepcopy(r2_net.encoder).eval()
        self.quantize = copy.deepcopy(r2_net.quantize).eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, clean512_m11: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(clean512_m11)
        _, _, stats = self.quantize(latent)
        indices = stats["min_encoding_indices"].reshape(clean512_m11.shape[0], 256).long()
        return indices, latent.detach()


# ---------------------------------------------------------------------------
# Differentiable Loss Functions
# ---------------------------------------------------------------------------
def build_anatomy_weight_map(
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    boost: float = 0.5,
) -> torch.Tensor:
    """Build (1, 1, H, W) canonical FFHQ mouth + nose boost map (1.0 + boost inside boxes)."""
    wmap = torch.ones((1, 1, height, width), device=device, dtype=dtype)
    for y0_f, y1_f, x0_f, x1_f in (FFHQ_MOUTH_BOX, FFHQ_NOSE_BOX):
        y0 = max(0, min(height - 1, int(round(y0_f * height))))
        y1 = max(y0 + 1, min(height, int(round(y1_f * height))))
        x0 = max(0, min(width - 1, int(round(x0_f * width))))
        x1 = max(x0 + 1, min(width, int(round(x1_f * width))))
        wmap[:, :, y0:y1, x0:x1] = 1.0 + float(boost)
    return wmap


def build_face_ellipse_mask(
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build (1, 1, H, W) canonical FFHQ skin ellipse indicator."""
    cx, cy, rx, ry = FFHQ_SKIN_ELLIPSE
    yy = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype).view(1, 1, height, 1)
    xx = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype).view(1, 1, 1, width)
    ell = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0).to(dtype=dtype)
    return ell


def rgb_to_lab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Differentiable sRGB [0, 1] (B,3,H,W) -> CIE LAB (L in [0,100], a/b in ~[-128,128])."""
    x = rgb.clamp(0.0, 1.0)
    # Linearize sRGB safely
    lin = torch.where(
        x <= 0.04045,
        x / 12.92,
        torch.pow(((x + 0.055) / 1.055).clamp_min(1e-6), 2.4),
    )
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    # sRGB to XYZ (D65)
    X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = torch.where(X > eps, torch.pow(X.clamp_min(1e-6), 1.0 / 3.0), (kappa * X + 16.0) / 116.0)
    fy = torch.where(Y > eps, torch.pow(Y.clamp_min(1e-6), 1.0 / 3.0), (kappa * Y + 16.0) / 116.0)
    fz = torch.where(Z > eps, torch.pow(Z.clamp_min(1e-6), 1.0 / 3.0), (kappa * Z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return torch.cat([L, a, b_ch], dim=1)


def inner_boundary_band(mask: torch.Tensor) -> torch.Tensor:
    """7x7 morphological inner boundary band inside mask."""
    return (mask - (1.0 - F.max_pool2d(1.0 - mask, kernel_size=7, stride=1, padding=3))).clamp(0.0, 1.0)


def lab_skin_chroma_continuity_loss(
    pred01: torch.Tensor,
    clean01: torch.Tensor,
    mask512: torch.Tensor,
    face_ell: torch.Tensor,
    anat_w512: torch.Tensor,
) -> torch.Tensor:
    """Match masked-region LAB luminance/chroma smoothly to visible face skin & GT."""
    pred_lab = rgb_to_lab_torch(pred01.float())
    clean_lab = rgb_to_lab_torch(clean01.float())
    # Scale LAB channels to ~[0, 1] order of magnitude
    scale = torch.tensor([1.0 / 100.0, 1.0 / 60.0, 1.0 / 60.0], device=pred_lab.device, dtype=pred_lab.dtype).view(1, 3, 1, 1)
    p_s = pred_lab * scale
    c_s = clean_lab * scale

    # 1. Direct masked-region LAB L1 (with 1.5x mouth/nose weight)
    hole_w = (mask512.float() * anat_w512.float()).clamp_min(0.0)
    direct_l1 = ((p_s - c_s).abs() * hole_w).sum() / (hole_w.sum().clamp_min(1.0) * 3.0)

    # 2. Visible-to-masked skin continuity statistics (delta mean + std matching)
    vis_skin = ((1.0 - mask512.float()) * face_ell.float()).clamp(0.0, 1.0)
    hole_skin = (mask512.float() * face_ell.float()).clamp(0.0, 1.0)
    vis_cnt = vis_skin.sum(dim=(2, 3), keepdim=True)
    hole_cnt = hole_skin.sum(dim=(2, 3), keepdim=True)
    valid = ((vis_cnt >= 64.0) & (hole_cnt >= 64.0)).float()

    vis_mean = (c_s * vis_skin).sum(dim=(2, 3), keepdim=True) / vis_cnt.clamp_min(1.0)
    p_hole_mean = (p_s * hole_skin).sum(dim=(2, 3), keepdim=True) / hole_cnt.clamp_min(1.0)
    c_hole_mean = (c_s * hole_skin).sum(dim=(2, 3), keepdim=True) / hole_cnt.clamp_min(1.0)

    p_hole_std = ((((p_s - p_hole_mean) ** 2) * hole_skin).sum(dim=(2, 3), keepdim=True) / hole_cnt.clamp_min(1.0) + 1e-5).sqrt()
    c_hole_std = ((((c_s - c_hole_mean) ** 2) * hole_skin).sum(dim=(2, 3), keepdim=True) / hole_cnt.clamp_min(1.0) + 1e-5).sqrt()

    # Relative shift from visible unmasked skin -> generated masked skin matches GT shift
    shift_l1 = (((p_hole_mean - vis_mean) - (c_hole_mean - vis_mean)).abs() * valid).sum() / (valid.sum().clamp_min(1.0) * 3.0)
    std_l1 = ((p_hole_std - c_hole_std).abs() * valid).sum() / (valid.sum().clamp_min(1.0) * 3.0)
    return 0.55 * direct_l1 + 0.30 * shift_l1 + 0.15 * std_l1


def spatial_gradient_edge_l1(
    pred01: torch.Tensor,
    clean01: torch.Tensor,
    mask512: torch.Tensor,
    anat_w512: torch.Tensor,
) -> torch.Tensor:
    """Weighted finite-difference gradient L1 over dilated mask + 1.5x mouth/nose zone."""
    support = F.max_pool2d(mask512.float(), kernel_size=3, stride=1, padding=1) * anat_w512.float()
    mx = torch.maximum(support[:, :, :, 1:], support[:, :, :, :-1])
    my = torch.maximum(support[:, :, 1:, :], support[:, :, :-1, :])
    gx = (pred01[:, :, :, 1:] - pred01[:, :, :, :-1]) - (clean01[:, :, :, 1:] - clean01[:, :, :, :-1])
    gy = (pred01[:, :, 1:, :] - pred01[:, :, :-1, :]) - (clean01[:, :, 1:, :] - clean01[:, :, :-1, :])
    lx = (gx.abs() * mx).sum() / (mx.sum().clamp_min(1.0) * 3.0)
    ly = (gy.abs() * my).sum() / (my.sum().clamp_min(1.0) * 3.0)
    return 0.5 * (lx + ly)


class MultiScalePerceptualLoss(nn.Module):
    """Optional LPIPS / VGG perceptual loss with deterministic zero-download Laplacian fallback."""

    def __init__(self, device: torch.device, allow_pretrained: bool = True):
        super().__init__()
        self.backend = "laplacian_multiscale"
        self.lpips_net: Optional[nn.Module] = None
        self.vgg_slices: Optional[nn.ModuleList] = None

        if allow_pretrained:
            try:
                import lpips  # type: ignore

                self.lpips_net = lpips.LPIPS(net="vgg").to(device).eval()
                for p in self.lpips_net.parameters():
                    p.requires_grad = False
                self.backend = "lpips_vgg"
                return
            except Exception:
                self.lpips_net = None

            try:
                import torchvision.models as tv_models  # type: ignore

                vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features.to(device).eval()
                for p in vgg.parameters():
                    p.requires_grad = False
                self.vgg_slices = nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23]])
                self.register_buffer("vgg_mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
                self.register_buffer("vgg_std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
                self.backend = "torchvision_vgg16"
                return
            except Exception:
                self.vgg_slices = None

        # Zero-download multi-scale Laplacian + Sobel structural feature bank
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        sy = sx.t()
        bank = torch.stack([lap, sx, sy], dim=0).unsqueeze(1)  # (3, 1, 3, 3)
        self.register_buffer("filter_bank", bank.to(device))

    def _laplacian_features(self, x01: torch.Tensor) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        cur = x01
        fb = self.filter_bank.to(device=x01.device, dtype=x01.dtype)
        for _ in range(4):
            b, c, h, w = cur.shape
            flat = cur.reshape(b * c, 1, h, w)
            resp = F.conv2d(flat, fb, padding=1).reshape(b, c * 3, h, w)
            feats.append(resp)
            if h >= 64 and w >= 64:
                cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
            else:
                break
        return feats

    def forward(self, pred01: torch.Tensor, clean01: torch.Tensor, mask512: torch.Tensor) -> torch.Tensor:
        # Evaluate perceptual loss on composited face (visible clean + masked prediction)
        comp = clean01 * (1.0 - mask512) + pred01 * mask512
        if self.lpips_net is not None:
            comp_in = comp.clamp(0.0, 1.0).float()
            clean_in = clean01.clamp(0.0, 1.0).float()
            if comp_in.shape[-2] > 256 or comp_in.shape[-1] > 256:
                comp_in = F.interpolate(comp_in, size=(256, 256), mode="bilinear", align_corners=False)
                clean_in = F.interpolate(clean_in, size=(256, 256), mode="bilinear", align_corners=False)
            comp_m11 = comp_in * 2.0 - 1.0
            clean_m11 = clean_in * 2.0 - 1.0
            return self.lpips_net(comp_m11, clean_m11).mean()
        if self.vgg_slices is not None:
            p = (comp.clamp(0.0, 1.0).float() - self.vgg_mean) / self.vgg_std
            c = (clean01.clamp(0.0, 1.0).float() - self.vgg_mean) / self.vgg_std
            total = torch.zeros((), device=pred01.device, dtype=torch.float32)
            for sl in self.vgg_slices:
                p = sl(p)
                c = sl(c)
                total = total + F.l1_loss(p, c)
            return total / float(len(self.vgg_slices))

        p_feats = self._laplacian_features(comp.float())
        c_feats = self._laplacian_features(clean01.float())
        total = torch.zeros((), device=pred01.device, dtype=torch.float32)
        for pf, cf in zip(p_feats, c_feats):
            total = total + F.l1_loss(pf, cf)
        return total / float(max(1, len(p_feats)))


def compute_stage2_code_loss(
    logits: torch.Tensor,
    lq_feat: torch.Tensor,
    target_codes: torch.Tensor,
    target_latent: torch.Tensor,
    mask512: torch.Tensor,
    anat_w16: torch.Tensor,
    *,
    w_token_ce: float = 1.0,
    w_latent_mse: float = 0.50,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Stage-II decoupled codebook prediction loss (hole CE + ring/visible consistency + latent L2)."""
    b = logits.shape[0]
    m512 = mask512.float()
    m16 = F.max_pool2d(m512, kernel_size=32, stride=32)  # (B, 1, 16, 16)
    dil16 = F.max_pool2d(m16, kernel_size=3, stride=1, padding=1)
    r16 = (dil16 - m16).clamp(0.0, 1.0)
    v16 = (1.0 - m16 - r16).clamp(0.0, 1.0)
    anat_hole16 = 1.0 + (anat_w16.float() - 1.0) * m16
    w16_raw = (1.0 * m16 + 0.50 * r16 + 0.20 * v16) * anat_hole16
    w16_norm = w16_raw / w16_raw.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)

    per_tok_ce = F.cross_entropy(
        logits.float().reshape(-1, 512),
        target_codes.reshape(-1),
        reduction="none",
    ).reshape(b, 1, 16, 16)
    loss_ce = (per_tok_ce * w16_norm).mean()
    hole_ce = (per_tok_ce * m16).sum() / m16.sum().clamp_min(1.0)
    vis_ce = (per_tok_ce * v16).sum() / v16.sum().clamp_min(1.0)

    per_tok_mse = (lq_feat.float() - target_latent.float()).square().mean(dim=1, keepdim=True)
    loss_latent = (per_tok_mse * w16_norm).mean()

    total = float(w_token_ce) * loss_ce + float(w_latent_mse) * loss_latent

    with torch.no_grad():
        pred_idx = logits.argmax(dim=-1)
        m16_flat = (m16.reshape(b, 256) > 0.5).float()
        v16_flat = (v16.reshape(b, 256) > 0.5).float()
        hole_acc = ((pred_idx == target_codes).float() * m16_flat).sum() / m16_flat.sum().clamp_min(1.0)
        vis_acc = ((pred_idx == target_codes).float() * v16_flat).sum() / v16_flat.sum().clamp_min(1.0)

    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_ce": float(loss_ce.detach().item()),
        "hole_ce": float(hole_ce.detach().item()),
        "vis_ce": float(vis_ce.detach().item()),
        "hole_top1_acc": float(hole_acc.item()),
        "vis_top1_acc": float(vis_acc.item()),
        "loss_latent": float(loss_latent.detach().item()),
        "loss_hole_l1": 0.0,
        "loss_seam_l1": 0.0,
        "loss_grad_l1": 0.0,
        "loss_perceptual": 0.0,
        "loss_lab_chroma": 0.0,
        "mouth_max_b_minus_g": 0.0,
    }
    return total, metrics


def _sobel_gradient_l1(
    pred01: torch.Tensor,
    clean01: torch.Tensor,
    mask512: torch.Tensor,
    anat_w512: torch.Tensor,
) -> torch.Tensor:
    """Sobel X/Y edge gradient L1 inside dilated mask + mouth/nose boost."""
    support = F.max_pool2d(mask512.float(), kernel_size=3, stride=1, padding=1) * anat_w512.float()
    b, c, h, w = pred01.shape
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=pred01.device, dtype=torch.float32) / 4.0
    ky = kx.t()
    kern = torch.stack([kx, ky], dim=0).unsqueeze(1)  # (2, 1, 3, 3)
    p_g = F.conv2d(pred01.float().reshape(b * c, 1, h, w), kern, padding=1).reshape(b, c, 2, h, w)
    c_g = F.conv2d(clean01.float().reshape(b * c, 1, h, w), kern, padding=1).reshape(b, c, 2, h, w)
    diff = (p_g - c_g).abs().mean(dim=2)  # (B, C, H, W)
    return (diff * support).sum() / (support.sum().clamp_min(1.0) * float(c))


def compute_r3_composite_loss(
    raw512: torch.Tensor,
    logits: torch.Tensor,
    lq_feat: torch.Tensor,
    target_codes: torch.Tensor,
    target_latent: torch.Tensor,
    clean512: torch.Tensor,
    mask512: torch.Tensor,
    perceptual_fn: MultiScalePerceptualLoss,
    anat_w512: torch.Tensor,
    anat_w16: torch.Tensor,
    face_ell512: torch.Tensor,
    *,
    w_token_ce: float = 1.0,
    w_latent_mse: float = 0.25,
    w_hole_l1: float = 1.0,
    w_seam_l1: float = 1.0,
    w_grad_l1: float = 0.25,
    w_perceptual: float = 0.15,
    w_lab_chroma: float = 0.20,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute the full R4-PH composite loss (dual-res 512+256 damped L1, Sobel+FD grad, LPIPS, LAB) and diagnostics."""
    b = raw512.shape[0]
    m512 = mask512.float()
    c512 = clean512.float()
    pred512_unclamped = (raw512.float() + 1.0) * 0.5
    pred512_clamped = pred512_unclamped.clamp(0.0, 1.0)

    # 1. 16x16 Codebook Token Cross-Entropy (hole=1.0, ring_1cell=0.5, visible=0.15) + Latent MSE
    m16 = F.max_pool2d(m512, kernel_size=32, stride=32)  # (B, 1, 16, 16)
    dil16 = F.max_pool2d(m16, kernel_size=3, stride=1, padding=1)
    r16 = (dil16 - m16).clamp(0.0, 1.0)
    v16 = (1.0 - m16 - r16).clamp(0.0, 1.0)
    # Apply 1.5x mouth/nose anatomy weight on masked 16x16 cells
    anat_hole16 = 1.0 + (anat_w16.float() - 1.0) * m16
    w16_raw = (1.0 * m16 + 0.50 * r16 + 0.15 * v16) * anat_hole16
    w16_norm = w16_raw / w16_raw.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)

    per_tok_ce = F.cross_entropy(
        logits.float().reshape(-1, 512),
        target_codes.reshape(-1),
        reduction="none",
    ).reshape(b, 1, 16, 16)
    loss_ce = (per_tok_ce * w16_norm).mean()
    hole_ce = (per_tok_ce * m16).sum() / m16.sum().clamp_min(1.0)

    per_tok_mse = (lq_feat.float() - target_latent.float()).square().mean(dim=1, keepdim=True)
    loss_latent = (per_tok_mse * w16_norm).mean()

    # 2. Dual-res (512 + 256) Hole L1 with soft tiny-mask area damping area/(area+300) + Seam + Sobel/FD Grad + Perceptual
    diff512 = (pred512_unclamped - c512).abs()
    hole_w512 = m512 * anat_w512.float()
    area_per = hole_w512.sum(dim=(1, 2, 3))
    damp_per = area_per / (area_per + 300.0)
    l1_512_per = (diff512 * hole_w512).sum(dim=(1, 2, 3)) / (area_per.clamp_min(1.0) * 3.0)
    loss_hole_512 = (l1_512_per * damp_per).sum() / damp_per.sum().clamp_min(1e-6)

    pred256 = F.interpolate(pred512_unclamped, size=(256, 256), mode="bilinear", align_corners=False)
    clean256 = F.interpolate(c512, size=(256, 256), mode="bilinear", align_corners=False)
    m256 = F.interpolate(m512, size=(256, 256), mode="area")
    anat256 = F.interpolate(anat_w512.float(), size=(256, 256), mode="area")
    hw256 = m256 * anat256
    area256 = hw256.sum(dim=(1, 2, 3))
    damp256 = area256 / (area256 + 75.0)
    l1_256_per = ((pred256 - clean256).abs() * hw256).sum(dim=(1, 2, 3)) / (area256.clamp_min(1.0) * 3.0)
    loss_hole_256 = (l1_256_per * damp256).sum() / damp256.sum().clamp_min(1e-6)
    loss_hole = 0.65 * loss_hole_512 + 0.35 * loss_hole_256

    seam512 = inner_boundary_band(m512)
    loss_seam = (diff512 * seam512).sum() / (seam512.sum().clamp_min(1.0) * 3.0)

    loss_grad = 0.5 * spatial_gradient_edge_l1(pred512_unclamped, c512, m512, anat_w512) + 0.5 * _sobel_gradient_l1(
        pred512_unclamped, c512, m512, anat_w512
    )
    loss_perc = perceptual_fn(pred512_clamped, c512, m512)

    # 3. LAB Skin-Chroma Continuity Loss
    loss_lab = lab_skin_chroma_continuity_loss(pred512_clamped, c512, m512, face_ell512, anat_w512)

    total = (
        w_token_ce * loss_ce
        + w_latent_mse * loss_latent
        + w_hole_l1 * loss_hole
        + w_seam_l1 * loss_seam
        + w_grad_l1 * loss_grad
        + w_perceptual * loss_perc
        + w_lab_chroma * loss_lab
    )

    with torch.no_grad():
        pred_idx = logits.argmax(dim=-1)
        m16_flat = (m16.reshape(b, 256) > 0.5).float()
        hole_acc = ((pred_idx == target_codes).float() * m16_flat).sum() / m16_flat.sum().clamp_min(1.0)
        # Purple lower-lip artifact probe: max 255*(B - G) inside masked mouth box
        my0, my1 = int(round(FFHQ_MOUTH_BOX[0] * 512)), int(round(FFHQ_MOUTH_BOX[1] * 512))
        mx0, mx1 = int(round(FFHQ_MOUTH_BOX[2] * 512)), int(round(FFHQ_MOUTH_BOX[3] * 512))
        mouth_m = m512[:, 0, my0:my1, mx0:mx1] > 0.5
        if bool(mouth_m.any().item()):
            b_minus_g = (pred512_clamped[:, 2, my0:my1, mx0:mx1] - pred512_clamped[:, 1, my0:my1, mx0:mx1]) * 255.0
            mouth_max_bg = float(b_minus_g[mouth_m].max().item())
        else:
            mouth_max_bg = 0.0

    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_ce": float(loss_ce.detach().item()),
        "hole_ce": float(hole_ce.detach().item()),
        "hole_top1_acc": float(hole_acc.item()),
        "loss_latent": float(loss_latent.detach().item()),
        "loss_hole_l1": float(loss_hole.detach().item()),
        "loss_seam_l1": float(loss_seam.detach().item()),
        "loss_grad_l1": float(loss_grad.detach().item()),
        "loss_perceptual": float(loss_perc.detach().item()),
        "loss_lab_chroma": float(loss_lab.detach().item()),
        "mouth_max_b_minus_g": mouth_max_bg,
    }
    return total, metrics


def anchor_trust_region_penalty(
    trainable_params: Sequence[nn.Parameter],
    anchor_tensors: Sequence[torch.Tensor],
    coef: float = 1e-4,
) -> torch.Tensor:
    """Quadratic L2 trust-region penalty anchoring trainable weights to R2 initialization."""
    if coef <= 0.0 or not trainable_params:
        dev = trainable_params[0].device if trainable_params else torch.device("cpu")
        return torch.zeros((), device=dev, dtype=torch.float32)
    sq_sum = torch.zeros((), device=trainable_params[0].device, dtype=torch.float32)
    for p, anc in zip(trainable_params, anchor_tensors):
        sq_sum = sq_sum + (p.float() - anc).square().sum()
    return 0.5 * float(coef) * sq_sum


# ---------------------------------------------------------------------------
# Dataset & Cohort Weighting (Filipino 4x vs SEA 1x)
# ---------------------------------------------------------------------------
def _cohort_weight(record: Dict[str, Any]) -> float:
    if "weight" in record:
        try:
            w = float(record["weight"])
            if math.isfinite(w) and w > 0.0:
                return w
        except (TypeError, ValueError):
            pass
    cohort = str(record.get("cohort", "sea")).strip().lower()
    if cohort in ("filipino", "ph", "philippines", "filipino_wikimedia", "filipino_portrait"):
        return 4.0
    return 1.0


def _resolve_manifest_image_path(data_dir: Path, raw_path: str, cohort: str) -> Optional[Path]:
    """Resolve local/relative/Windows-formatted manifest image paths portably across Windows & Kaggle Linux."""
    norm = str(raw_path).replace("\\", "/").strip()
    if not norm:
        return None
    p_direct = Path(raw_path)
    p_norm = Path(norm)
    basename = norm.rsplit("/", 1)[-1]
    sub_parts = norm.split("/")
    tail2 = "/".join(sub_parts[-2:]) if len(sub_parts) >= 2 else basename
    candidates = [
        data_dir / norm,
        data_dir / tail2,
        data_dir / cohort / basename,
        data_dir / "filipino" / basename,
        data_dir / "sea" / basename,
        data_dir / "images" / norm,
        data_dir / "images" / basename,
        data_dir / basename,
        p_direct,
        p_norm,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_manifest_records(data_dir: Path, split: str) -> List[Dict[str, Any]]:
    """Load train or val records from `manifest.json` or Phase 2 `split_manifest.json` under `data_dir`."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        alt_split = data_dir / "split_manifest.json"
        if alt_split.is_file():
            manifest_path = alt_split
        else:
            raise FileNotFoundError(f"Missing cohort manifest: {manifest_path} (or {alt_split})")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    want_val = split.lower() in ("val", "validation", "eval")

    # Schema A: Phase 2 `filipino-cohort-split-v1` (split_manifest.json with train_filipino/val_filipino/train_sea/val_sea)
    if isinstance(raw, dict) and any(k in raw for k in ("train_filipino", "val_filipino", "train_sea", "val_sea")):
        bucket_keys = (
            [("val_filipino", "filipino"), ("val_sea", "sea")]
            if want_val
            else [("train_filipino", "filipino"), ("train_sea", "sea")]
        )
        records: List[Dict[str, Any]] = []
        for bkey, cohort in bucket_keys:
            for entry in raw.get(bkey) or []:
                raw_p = entry if isinstance(entry, str) else (
                    entry.get("local_path") or entry.get("path") or entry.get("rel_path") or ""
                    if isinstance(entry, dict)
                    else ""
                )
                resolved = _resolve_manifest_image_path(data_dir, str(raw_p), cohort)
                if resolved is None:
                    continue
                records.append(
                    {
                        "path": resolved,
                        "cohort": cohort,
                        "weight": 4.0 if cohort == "filipino" else 1.0,
                        "split": "val" if want_val else "train",
                    }
                )
        return records

    # Schema B: Standard list or dict-wrapped list of {path, cohort, split}
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = None
        for key in ("samples", "items", "records", "entries", "files", "images"):
            if isinstance(raw.get(key), list):
                items = raw[key]
                break
        if items is None:
            raise ValueError(f"Unrecognized manifest schema in {manifest_path}")
    else:
        raise ValueError(f"Manifest must be list or dict, got {type(raw).__name__}")

    records = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        item_split = str(item.get("split", "")).strip().lower()
        if not item_split:
            item_split = "val" if (idx % 10 == 0) else "train"
        is_val = item_split in ("val", "validation", "eval")
        if is_val != want_val:
            continue

        rel = None
        for pk in ("path", "rel_path", "local_path", "image_path", "file", "filename", "image"):
            if item.get(pk):
                rel = str(item[pk])
                break
        if not rel:
            continue

        cohort = str(item.get("cohort", "sea")).strip().lower()
        resolved = _resolve_manifest_image_path(data_dir, rel, cohort)
        if resolved is None:
            continue

        records.append(
            {
                "path": resolved,
                "cohort": cohort,
                "weight": _cohort_weight(item),
                "split": "val" if is_val else "train",
                "gender": str(item.get("gender", "unknown")).strip().lower() or "unknown",
            }
        )
    return records


def compute_balanced_sample_weights(
    records: Sequence[Dict[str, Any]],
    *,
    gender_balance: bool = True,
) -> List[float]:
    """Compute sampling weights preserving 4x Filipino cohort mass while balancing female/male 50/50."""
    raw_weights = [max(1e-6, float(r.get("weight", 1.0))) for r in records]
    if not gender_balance or not records:
        return raw_weights

    # Group indices by cohort -> gender
    by_cohort: Dict[str, Dict[str, List[int]]] = {}
    for i, r in enumerate(records):
        coh = str(r.get("cohort", "sea")).strip().lower()
        gen = str(r.get("gender", "unknown")).strip().lower()
        if gen not in ("female", "male"):
            gen = "unknown"
        by_cohort.setdefault(coh, {}).setdefault(gen, []).append(i)

    out = list(raw_weights)
    for coh, gmap in by_cohort.items():
        f_idx = gmap.get("female", [])
        m_idx = gmap.get("male", [])
        if not f_idx or not m_idx:
            continue
        tot_fm = sum(raw_weights[i] for i in f_idx) + sum(raw_weights[i] for i in m_idx)
        target_half = 0.5 * tot_fm
        f_sum = sum(raw_weights[i] for i in f_idx)
        m_sum = sum(raw_weights[i] for i in m_idx)
        f_scale = target_half / max(1e-6, f_sum)
        m_scale = target_half / max(1e-6, m_sum)
        for i in f_idx:
            out[i] = raw_weights[i] * f_scale
        for i in m_idx:
            out[i] = raw_weights[i] * m_scale
    return out


def _apply_gray_bg_isolation(rgb_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Composite FFHQ head/neck oval onto Stage-1 neutral #808080 background."""
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    cx = safe_uniform(rng, 0.48, 0.52)
    cy = safe_uniform(rng, 0.49, 0.55)
    rx = safe_uniform(rng, 0.36, 0.43)
    ry = safe_uniform(rng, 0.44, 0.50)
    dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    head_mask = (dist <= 1.0).astype(np.float32)
    sigma = max(1.0, safe_uniform(rng, 0.004, 0.010) * float(min(h, w)))
    alpha = np.clip(cv2.GaussianBlur(head_mask, (0, 0), sigmaX=sigma, sigmaY=sigma), 0.0, 1.0)[..., None]
    bg = np.full_like(rgb_u8, 128, dtype=np.float32)
    comp = rgb_u8.astype(np.float32) * alpha + bg * (1.0 - alpha)
    return np.rint(np.clip(comp, 0.0, 255.0)).astype(np.uint8)


def _apply_bilateral_lighting_ramp(rgb_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply smooth horizontal directional lighting gradient (teaches midline shading continuation)."""
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    left_gain = safe_uniform(rng, 0.82, 1.18)
    right_gain = safe_uniform(rng, 0.82, 1.18)
    if abs(left_gain - right_gain) < 0.08:
        if left_gain >= 1.0:
            right_gain = max(0.82, left_gain - 0.16)
        else:
            right_gain = min(1.18, left_gain + 0.16)
    ramp = np.linspace(left_gain, right_gain, w, dtype=np.float32)[None, :, None]
    out = rgb_u8.astype(np.float32) * ramp
    return np.rint(np.clip(out, 0.0, 255.0)).astype(np.uint8)


class FilipinoCohortDataset(Dataset):
    """Loads 512x512 aligned RGB faces and synthesizes covering masks + CCTV/Stage-1 degradations."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        *,
        is_train: bool = True,
        img_size: int = 512,
        seed: int = 42,
        degrade_prob: float = 0.70,
        gender_balance: bool = True,
        bg_gray_prob: float = 0.25,
        lighting_ramp_prob: float = 0.30,
        grayscale_prob: float = 0.10,
    ):
        self.records = list(records)
        self.is_train = bool(is_train)
        self.img_size = int(img_size)
        self.seed = int(seed)
        self.degrade_prob = float(degrade_prob) if is_train else 0.0
        self.bg_gray_prob = float(bg_gray_prob) if is_train else 0.0
        self.lighting_ramp_prob = float(lighting_ramp_prob) if is_train else 0.0
        self.grayscale_prob = float(grayscale_prob) if is_train else 0.0
        self.weights = compute_balanced_sample_weights(self.records, gender_balance=bool(gender_balance and is_train))
        self._call_counter = 0

    def __len__(self) -> int:
        return len(self.records)

    def _load_rgb(self, rec: Dict[str, Any]) -> np.ndarray:
        if "synthetic_rgb" in rec:
            arr = rec["synthetic_rgb"]
            if arr.shape[:2] != (self.img_size, self.img_size):
                arr = cv2.resize(arr, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            return arr
        with Image.open(rec["path"]) as im:
            im = im.convert("RGB")
            if im.size != (self.img_size, self.img_size):
                im = im.resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
            return np.asarray(im, dtype=np.uint8)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        rgb = self._load_rgb(rec)

        if self.is_train:
            self._call_counter += 1
            seed_val = (self.seed * 1000003 + idx * 9176 + self._call_counter * 1013 + os.getpid()) & 0xFFFFFFFF
            rng = np.random.default_rng(seed_val)
            if safe_uniform(rng, 0.0, 1.0) < 0.50:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            if self.lighting_ramp_prob > 0.0 and safe_uniform(rng, 0.0, 1.0) < self.lighting_ramp_prob:
                rgb = _apply_bilateral_lighting_ramp(rgb, rng)
            if self.bg_gray_prob > 0.0 and safe_uniform(rng, 0.0, 1.0) < self.bg_gray_prob:
                rgb = _apply_gray_bg_isolation(rgb, rng)
            if self.grayscale_prob > 0.0 and safe_uniform(rng, 0.0, 1.0) < self.grayscale_prob:
                g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                rgb = np.stack([g, g, g], axis=-1)
            regime = None
        else:
            # Deterministic regime rotation on val split
            rng = np.random.default_rng((self.seed * 10007 + idx * 97) & 0xFFFFFFFF)
            regime = COVERING_REGIMES[idx % len(COVERING_REGIMES)]

        mask_u8, chosen_regime = generate_covering_mask(self.img_size, self.img_size, rng, regime=regime)
        deg01 = apply_photometric_cctv_degradation(rgb, rng, prob=self.degrade_prob)
        clean01 = rgb.astype(np.float32) / np.float32(255.0)

        clean_t = torch.from_numpy(clean01).permute(2, 0, 1).contiguous()
        deg_t = torch.from_numpy(deg01).permute(2, 0, 1).contiguous()
        mask_t = torch.from_numpy(mask_u8.astype(np.float32)).unsqueeze(0).contiguous()
        # Exact CompletionAdapter input policy: white (+1.0) inside hole, [-1, 1] outside
        x_in = (deg_t * (1.0 - mask_t) + mask_t) * 2.0 - 1.0

        return {
            "x_in": x_in,
            "clean512": clean_t,
            "mask512": mask_t,
            "regime": chosen_regime,
            "cohort": rec.get("cohort", "sea"),
        }


def make_synthetic_smoke_records(n_samples: int = 8, seed: int = 1234) -> List[Dict[str, Any]]:
    """Generate deterministic face-like RGB 512x512 arrays for fast CPU smoke testing."""
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []
    yy, xx = np.mgrid[:512, :512].astype(np.float32)
    face = (((xx - 256.0) / 160.0) ** 2 + ((yy - 270.0) / 205.0) ** 2) <= 1.0
    for i in range(n_samples):
        img = np.full((512, 512, 3), 42 + (i * 7) % 30, dtype=np.uint8)
        # Warm Filipino/moreno skin tone gradient inside face ellipse
        skin_r = int(safe_int_inclusive(rng, 165, 215))
        skin_g = int(safe_int_inclusive(rng, 118, 165))
        skin_b = int(safe_int_inclusive(rng, 88, 132))
        img[face] = (skin_r, skin_g, skin_b)
        # Eyes, nose shadow, lips for realistic anatomy structure
        cv2.circle(img, (192, 238), 16, (35, 28, 25), -1)
        cv2.circle(img, (320, 238), 16, (35, 28, 25), -1)
        cv2.ellipse(img, (256, 305), (22, 28), 0, 0, 360, (max(0, skin_r - 28), max(0, skin_g - 24), max(0, skin_b - 20)), -1)
        cv2.ellipse(img, (256, 372), (50, 18), 0, 0, 360, (158, 72, 74), -1)
        cohort = "filipino" if (i % 2 == 0) else "sea"
        records.append(
            {
                "synthetic_rgb": img,
                "cohort": cohort,
                "weight": 4.0 if cohort == "filipino" else 1.0,
                "split": "train" if i < max(1, n_samples - 2) else "val",
            }
        )
    return records


# ---------------------------------------------------------------------------
# Validation & Visualization
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_validation(
    model: nn.Module,
    teacher: FrozenR2Teacher,
    val_loader: DataLoader,
    perceptual_fn: MultiScalePerceptualLoss,
    anat_w512: torch.Tensor,
    anat_w16: torch.Tensor,
    face_ell512: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    grid_out_path: Optional[Path] = None,
    max_batches: int = 16,
    *,
    regime_tuple: Optional[Tuple[float, float, float, float]] = None,
    code_only: bool = False,
) -> Dict[str, float]:
    """Evaluate validation split and save side-by-side `[Input | Prediction | GT]` PNG grid."""
    model.eval()
    totals: Dict[str, float] = {}
    max_mouth_bg = 0.0
    n_seen = 0
    grid_rows: List[np.ndarray] = []

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        x_in = batch["x_in"].to(device, non_blocking=True)
        clean512 = batch["clean512"].to(device, non_blocking=True)
        mask512 = batch["mask512"].to(device, non_blocking=True)
        bs = int(x_in.shape[0])
        rp = (
            make_regime_tensor(bs, regime_tuple[0], regime_tuple[1], regime_tuple[2], regime_tuple[3], device)
            if regime_tuple is not None
            else None
        )

        target_codes, target_latent = teacher(clean512 * 2.0 - 1.0)
        amp_ctx = torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"))
        with amp_ctx:
            raw512, logits, lq_feat = model(x_in, mask512, rp, code_only)
            if code_only:
                _, m = compute_stage2_code_loss(
                    logits,
                    lq_feat,
                    target_codes,
                    target_latent,
                    mask512,
                    anat_w16,
                )
            else:
                _, m = compute_r3_composite_loss(
                    raw512,
                    logits,
                    lq_feat,
                    target_codes,
                    target_latent,
                    clean512,
                    mask512,
                    perceptual_fn,
                    anat_w512,
                    anat_w16,
                    face_ell512,
                )

        max_mouth_bg = max(max_mouth_bg, float(m.get("mouth_max_b_minus_g", 0.0)))
        for k, v in m.items():
            totals[k] = totals.get(k, 0.0) + v * bs
        n_seen += bs

        if not code_only and grid_out_path is not None and len(grid_rows) < 6:
            pred01 = ((raw512.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            comp01 = clean512.float() * (1.0 - mask512.float()) + pred01 * mask512.float()
            in01 = ((x_in.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            for j in range(min(bs, 6 - len(grid_rows))):
                p_in = (in01[j].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                p_out = (comp01[j].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                p_gt = (clean512[j].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                row = np.concatenate(
                    [
                        cv2.resize(p_in, (256, 256), interpolation=cv2.INTER_AREA),
                        cv2.resize(p_out, (256, 256), interpolation=cv2.INTER_AREA),
                        cv2.resize(p_gt, (256, 256), interpolation=cv2.INTER_AREA),
                    ],
                    axis=1,
                )
                grid_rows.append(row)

    if grid_out_path is not None and grid_rows:
        grid_out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(grid_rows, axis=0)).save(grid_out_path)

    model.train()
    if n_seen == 0:
        return {}
    out = {k: v / float(n_seen) for k, v in totals.items()}
    out["mouth_max_b_minus_g"] = max_mouth_bg
    return out


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------
def configure_trainable_parameters(
    net: nn.Module,
    *,
    lr_main: float = 5e-6,
    lr_late_decoder: float = 1e-6,
    unfreeze_late_decoder: bool = False,
    stage: str = "joint",
    lr_transformer_scale: float = 0.1,
) -> Tuple[List[Dict[str, Any]], List[nn.Parameter], List[str]]:
    """Freeze VQGAN quantizer+generator strictly, configure stage-specific LR groups.

    stage:
      - 'stage2': encoder + feat_emb + position_emb + ft_layers + idx_pred_layer (code prediction)
      - 'stage3': fuse_convs_dict at lr_main (+ optional 0.1x lr on transformer; encoder/VQGAN strictly frozen)
      - 'joint': legacy joint training (encoder + transformer + fuse_convs_dict)
    """
    for p in net.parameters():
        p.requires_grad = False

    param_groups: List[Dict[str, Any]] = []
    all_trainable: List[nn.Parameter] = []

    if stage == "stage2":
        s2_params: List[nn.Parameter] = [net.position_emb]
        net.position_emb.requires_grad = True
        for mod in (net.encoder, net.feat_emb, net.ft_layers, net.idx_pred_layer):
            for p in mod.parameters():
                p.requires_grad = True
                s2_params.append(p)
        param_groups.append({"params": s2_params, "lr": float(lr_main), "base_lr": float(lr_main)})
        all_trainable.extend(s2_params)
    elif stage == "stage3":
        fuse_params: List[nn.Parameter] = []
        for p in net.fuse_convs_dict.parameters():
            p.requires_grad = True
            fuse_params.append(p)
        param_groups.append({"params": fuse_params, "lr": float(lr_main), "base_lr": float(lr_main)})
        all_trainable.extend(fuse_params)
        if float(lr_transformer_scale) > 0.0:
            tf_lr = float(lr_main) * float(lr_transformer_scale)
            tf_params: List[nn.Parameter] = [net.position_emb]
            net.position_emb.requires_grad = True
            for mod in (net.feat_emb, net.ft_layers, net.idx_pred_layer):
                for p in mod.parameters():
                    p.requires_grad = True
                    tf_params.append(p)
            param_groups.append({"params": tf_params, "lr": tf_lr, "base_lr": tf_lr})
            all_trainable.extend(tf_params)
    else:
        main_modules = [
            net.encoder,
            net.feat_emb,
            net.ft_layers,
            net.idx_pred_layer,
            net.fuse_convs_dict,
        ]
        main_params: List[nn.Parameter] = [net.position_emb]
        net.position_emb.requires_grad = True
        for mod in main_modules:
            for p in mod.parameters():
                p.requires_grad = True
                main_params.append(p)
        param_groups.append({"params": main_params, "lr": float(lr_main), "base_lr": float(lr_main)})
        all_trainable.extend(main_params)

        if unfreeze_late_decoder:
            late_params: List[nn.Parameter] = []
            for blk in net.generator.blocks[15:]:
                for p in blk.parameters():
                    p.requires_grad = True
                    late_params.append(p)
            if late_params:
                param_groups.append(
                    {"params": late_params, "lr": float(lr_late_decoder), "base_lr": float(lr_late_decoder)}
                )
                all_trainable.extend(late_params)

    # Guarantee quantize (and generator when not unfreeze_late_decoder) stay strictly frozen
    for p in net.quantize.parameters():
        p.requires_grad = False
    if stage in ("stage2", "stage3") or not unfreeze_late_decoder:
        for p in net.generator.parameters():
            p.requires_grad = False

    trainable_names = [n for n, p in net.named_parameters() if p.requires_grad]
    return param_groups, all_trainable, trainable_names


def update_ema_state(
    ema_state: Dict[str, torch.Tensor],
    net: nn.Module,
    decay: float,
    frozen_keys: Optional[Sequence[str]] = None,
) -> None:
    """Update CPU float32 EMA shadow dict ONLY for unfrozen trainable parameters.

    Strictly skips frozen parameters (`requires_grad == False`) so frozen VQGAN
    `quantize.*` + `generator.*` (165 tensors) remain bit-exact (`max_abs_diff == 0.0`).
    """
    if frozen_keys is None:
        frozen_set = {n for n, p in net.named_parameters() if not p.requires_grad}
    else:
        frozen_set = set(frozen_keys)
    live = net.state_dict()
    d = float(decay)
    one_minus_d = 1.0 - d
    with torch.no_grad():
        for k, v in live.items():
            if k in frozen_set:
                continue
            v_cpu = v.detach().to(device="cpu", dtype=torch.float32)
            ema_state[k].mul_(d).add_(v_cpu, alpha=one_minus_d)


def compute_frozen_vqgan_max_abs_diff(
    state_a: Dict[str, torch.Tensor],
    state_b: Dict[str, torch.Tensor],
) -> Tuple[int, float]:
    """Return (n_vqgan_tensors, max_abs_diff) across all quantize.* and generator.* tensors."""
    vq_keys = sorted(k for k in state_a.keys() if k.startswith(("quantize.", "generator.")))
    max_diff = 0.0
    for k in vq_keys:
        diff = float((state_a[k].float() - state_b[k].float()).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return len(vq_keys), max_diff


def cosine_lr(base_lr: float, min_lr: float, step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * float(step) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return base_lr
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = max(0.0, min(1.0, prog))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def train_r3_filipino(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute R3/R4-PH Filipino CodeFormer Completion fine-tuning and return summary dict."""
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    regime_rng = np.random.default_rng(int(args.seed) + 7777)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load CodeFormer (497 tensors)
    arch_dir = Path(args.arch_dir) if args.arch_dir else None
    net = build_r3_codeformer(arch_dir=arch_dir, fix_modules=["quantize", "generator"])
    expected_keys = list(net.state_dict().keys())

    if args.init_weights and str(args.init_weights).lower() != "none":
        r2_state = load_r2_params_ema(Path(args.init_weights))
        net.load_state_dict(r2_state, strict=True)
    elif not args.smoke_test:
        raise ValueError("--init-weights is required unless --smoke-test is enabled.")

    # Save exact R2 reference state for trust-region anchoring & bit-exact frozen-VQGAN verification
    r2_init_cpu: Dict[str, torch.Tensor] = {
        k: v.detach().to(device="cpu", dtype=torch.float32).clone()
        for k, v in net.state_dict().items()
    }

    # Frozen R2 teacher (encoder + quantize on clean faces)
    teacher = FrozenR2Teacher(net).to(device).eval()

    net = net.to(device)
    # EMA shadow state (always CPU float32, exact 497 keys)
    ema_state: Dict[str, torch.Tensor] = {k: v.clone() for k, v in r2_init_cpu.items()}

    # Wrap with native Spatial-w + Masked-AdaIN forward
    wrapper = R3SpatialCodeFormerWrapper(
        net,
        w_in=float(args.w_in),
        w_out=float(args.w_out),
        adain_alpha=float(args.adain_alpha),
        feather_ksize=3,
        ste_scale=0.0 if args.detach_quant else float(args.ste_scale),
        grad_checkpoint=bool(args.grad_checkpoint),
    )
    use_dp = device.type == "cuda" and torch.cuda.device_count() > 1 and not args.no_dataparallel
    run_model: nn.Module = nn.DataParallel(wrapper) if use_dp else wrapper

    # 2. Load dataset (Filipino 4x vs SEA 1x + gender-balanced sampling)
    has_manifest = bool(
        args.data_dir
        and ((Path(args.data_dir) / "manifest.json").is_file() or (Path(args.data_dir) / "split_manifest.json").is_file())
    )
    if args.smoke_test and not has_manifest:
        all_syn = make_synthetic_smoke_records(n_samples=max(4, int(args.batch_size) + 2), seed=int(args.seed))
        train_recs = [r for r in all_syn if r["split"] == "train"]
        val_recs = [r for r in all_syn if r["split"] == "val"][:1]
    else:
        data_dir = Path(args.data_dir)
        train_recs = load_manifest_records(data_dir, split="train")
        val_recs = load_manifest_records(data_dir, split="val")
        if not train_recs:
            raise RuntimeError(f"No training images found in {data_dir / 'manifest.json'}")
        if not val_recs:
            val_recs = train_recs[: max(1, min(8, len(train_recs)))]

    train_ds = FilipinoCohortDataset(
        train_recs,
        is_train=True,
        img_size=512,
        seed=int(args.seed),
        degrade_prob=float(args.degrade_prob),
        gender_balance=not bool(getattr(args, "no_gender_balance", False)),
    )
    val_ds = FilipinoCohortDataset(
        val_recs,
        is_train=False,
        img_size=512,
        seed=int(args.seed) + 999,
        degrade_prob=0.0,
        gender_balance=False,
    )

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(train_ds.weights, dtype=torch.double),
        num_samples=max(len(train_ds), int(args.batch_size) * int(args.grad_accum) * 2),
        replacement=True,
    )
    num_workers = int(args.num_workers)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(int(args.batch_size), max(1, len(val_ds))),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Losses & AMP
    perceptual_fn = MultiScalePerceptualLoss(
        device=device,
        allow_pretrained=(not args.no_pretrained_perceptual and not args.smoke_test),
    )
    anat_w512 = build_anatomy_weight_map(512, 512, device=device, dtype=torch.float32, boost=0.5)
    anat_w16 = build_anatomy_weight_map(16, 16, device=device, dtype=torch.float32, boost=0.5)
    face_ell512 = build_face_ellipse_mask(512, 512, device=device, dtype=torch.float32)
    use_amp = bool(args.amp) and device.type == "cuda"
    grad_accum = max(1, int(args.grad_accum))

    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_ckpt_path = out_dir / "codeformer_completion_r3_ph_best.pth"
    latest_ckpt_path = out_dir / "codeformer_completion_r3_ph_latest.pth"

    train_iter = iter(train_loader)
    started = time.monotonic()

    def _next_batch() -> Dict[str, Any]:
        nonlocal train_iter
        try:
            return next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            return next(train_iter)

    def _run_phase(
        phase_name: str,
        stage_mode: str,
        phase_steps: int,
        phase_lr: float,
        phase_min_lr: float,
        phase_trust_coef: float,
        *,
        code_only: bool = False,
        randomize_regime: bool = False,
        lr_transformer_scale: float = 0.1,
        step_offset: int = 0,
        track_best_global: bool = True,
    ) -> Tuple[float, Optional[Dict[str, torch.Tensor]]]:
        nonlocal best_val_loss
        if phase_steps <= 0:
            return float("inf"), None

        param_groups, trainable_params, trainable_names = configure_trainable_parameters(
            net,
            lr_main=float(phase_lr),
            lr_late_decoder=float(args.late_decoder_lr),
            unfreeze_late_decoder=bool(args.unfreeze_late_decoder) and stage_mode == "joint",
            stage=stage_mode,
            lr_transformer_scale=float(lr_transformer_scale),
        )
        frozen_keys = {n for n, p in net.named_parameters() if not p.requires_grad}
        named_trainable = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        trainable_params = [p for _, p in named_trainable]
        anchor_tensors = [r2_init_cpu[n].to(device) for n, _ in named_trainable]
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_amp)

        warmup_steps = min(100, max(1, phase_steps // 10)) if phase_steps >= 10 else 0
        val_every = int(args.val_every) if args.val_every > 0 else max(1, phase_steps // 4)
        save_every = int(args.save_every) if args.save_every > 0 else val_every
        phase_best_loss = float("inf")
        phase_best_ema: Optional[Dict[str, torch.Tensor]] = None

        print(
            f"[R4-PH:{phase_name}] start stage={stage_mode} code_only={code_only} "
            f"rand_regime={randomize_regime} device={device} dp={use_dp} amp={use_amp} "
            f"steps={phase_steps} bs={args.batch_size}x{grad_accum} lr={phase_lr:.2e} "
            f"trainable={len(trainable_names)} frozen={len(frozen_keys)} perceptual={perceptual_fn.backend}",
            flush=True,
        )

        run_model.train()
        for local_step in range(1, phase_steps + 1):
            g_step = step_offset + local_step
            for pg in optimizer.param_groups:
                base_lr = float(pg["base_lr"])
                scale_ratio = base_lr / max(1e-12, float(phase_lr))
                pg["lr"] = cosine_lr(base_lr, float(phase_min_lr) * scale_ratio, local_step, phase_steps, warmup_steps)

            optimizer.zero_grad(set_to_none=True)
            step_metrics: Dict[str, float] = {}
            chosen_regime_name = "code_only" if code_only else ("fixed" if not randomize_regime else "")

            for _ in range(grad_accum):
                batch = _next_batch()
                x_in = batch["x_in"].to(device, non_blocking=True)
                clean512 = batch["clean512"].to(device, non_blocking=True)
                mask512 = batch["mask512"].to(device, non_blocking=True)
                bs = int(x_in.shape[0])

                if randomize_regime and not code_only:
                    rp, chosen_regime_name = sample_stage3_regime_params(bs, regime_rng, device)
                else:
                    rp = None

                target_codes, target_latent = teacher(clean512 * 2.0 - 1.0)
                amp_ctx = torch.amp.autocast("cuda", enabled=use_amp)
                with amp_ctx:
                    raw512, logits, lq_feat = run_model(x_in, mask512, rp, code_only)
                    if code_only:
                        comp_loss, m = compute_stage2_code_loss(
                            logits,
                            lq_feat,
                            target_codes,
                            target_latent,
                            mask512,
                            anat_w16,
                            w_token_ce=1.0,
                            w_latent_mse=0.50,
                        )
                    else:
                        w_ce_eff = 0.35 if (stage_mode == "stage3" and float(lr_transformer_scale) > 0.0) else (0.0 if stage_mode == "stage3" else 1.0)
                        w_lat_eff = 0.0 if stage_mode == "stage3" else 0.25
                        w_grad_eff = 0.30 if stage_mode == "stage3" else 0.25
                        comp_loss, m = compute_r3_composite_loss(
                            raw512,
                            logits,
                            lq_feat,
                            target_codes,
                            target_latent,
                            clean512,
                            mask512,
                            perceptual_fn,
                            anat_w512,
                            anat_w16,
                            face_ell512,
                            w_token_ce=w_ce_eff,
                            w_latent_mse=w_lat_eff,
                            w_grad_l1=w_grad_eff,
                        )
                    trust_loss = anchor_trust_region_penalty(
                        trainable_params,
                        anchor_tensors,
                        coef=float(phase_trust_coef),
                    )
                    loss = (comp_loss + trust_loss) / float(grad_accum)

                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Non-finite training loss at {phase_name} step {local_step}: {m}")

                if use_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                m["loss_trust"] = float(trust_loss.detach().item())
                for k, v in m.items():
                    step_metrics[k] = step_metrics.get(k, 0.0) + v / float(grad_accum)

            if use_amp:
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(args.grad_clip)).item())
                scaler.step(optimizer)
                scaler.update()
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(args.grad_clip)).item())
                optimizer.step()

            # Bit-exact EMA update skipping all frozen parameters
            update_ema_state(ema_state, net, decay=float(args.ema_decay), frozen_keys=frozen_keys)

            if local_step == 1 or local_step % max(1, int(args.log_every)) == 0 or local_step == phase_steps:
                elapsed = time.monotonic() - started
                print(
                    f"[R4-PH:{phase_name}] step={local_step}/{phase_steps} (g={g_step}) "
                    f"reg={chosen_regime_name} lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"loss={step_metrics['loss_total']:.4f} ce={step_metrics['loss_ce']:.4f} "
                    f"holeL1={step_metrics['loss_hole_l1']:.4f} lab={step_metrics['loss_lab_chroma']:.4f} "
                    f"acc16={step_metrics['hole_top1_acc']:.3f} gnorm={grad_norm:.3f} t={elapsed:.1f}s",
                    flush=True,
                )

            if local_step % val_every == 0 or local_step == phase_steps:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                live_backup = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                net.load_state_dict({k: v.to(device) for k, v in ema_state.items()}, strict=True)

                grid_path = out_dir / f"val_grid_step_{g_step:05d}.png"
                if code_only:
                    val_m = run_validation(
                        run_model,
                        teacher,
                        val_loader,
                        perceptual_fn,
                        anat_w512,
                        anat_w16,
                        face_ell512,
                        device,
                        use_amp,
                        grid_out_path=None,
                        code_only=True,
                    )
                    val_score = float(val_m.get("hole_ce", val_m.get("loss_total", step_metrics["loss_total"])))
                    val_extra: Dict[str, Any] = {}
                elif randomize_regime:
                    # Validate BOTH Pass 1 (base_w1) AND Pass 2/3 (large_sw_adain)
                    val_w1 = run_validation(
                        run_model,
                        teacher,
                        val_loader,
                        perceptual_fn,
                        anat_w512,
                        anat_w16,
                        face_ell512,
                        device,
                        use_amp,
                        grid_out_path=grid_path,
                        regime_tuple=(1.0, 1.0, 1.0, 0.0),
                        code_only=False,
                    )
                    val_sw = run_validation(
                        run_model,
                        teacher,
                        val_loader,
                        perceptual_fn,
                        anat_w512,
                        anat_w16,
                        face_ell512,
                        device,
                        use_amp,
                        grid_out_path=None,
                        regime_tuple=(0.45, 0.30, 0.15, 0.55),
                        code_only=False,
                    )
                    val_m = val_w1
                    val_extra = {"val_base_w1": val_w1, "val_large_sw": val_sw}
                    val_score = 0.55 * float(val_w1.get("loss_total", 99.0)) + 0.45 * float(val_sw.get("loss_total", 99.0))
                    print(
                        f"  [VAL:{phase_name} g={g_step}] base_w1(loss={val_w1.get('loss_total',0):.4f}, "
                        f"holeL1={val_w1.get('loss_hole_l1',0):.4f}, maxBG_lip={val_w1.get('mouth_max_b_minus_g',0):.1f}) | "
                        f"large_sw(loss={val_sw.get('loss_total',0):.4f}, holeL1={val_sw.get('loss_hole_l1',0):.4f}, "
                        f"maxBG_lip={val_sw.get('mouth_max_b_minus_g',0):.1f}) | comb={val_score:.4f}",
                        flush=True,
                    )
                else:
                    val_m = run_validation(
                        run_model,
                        teacher,
                        val_loader,
                        perceptual_fn,
                        anat_w512,
                        anat_w16,
                        face_ell512,
                        device,
                        use_amp,
                        grid_out_path=grid_path,
                        code_only=False,
                    )
                    val_score = float(val_m.get("loss_total", step_metrics["loss_total"]))
                    val_extra = {}

                net.load_state_dict({k: v.to(device) for k, v in live_backup.items()}, strict=True)
                del live_backup
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                rec_entry = {
                    "phase": phase_name,
                    "step": g_step,
                    "phase_step": local_step,
                    "elapsed_sec": round(time.monotonic() - started, 2),
                    "train": step_metrics,
                    "val": val_m,
                    "val_score": val_score,
                    **val_extra,
                }
                history.append(rec_entry)
                (out_dir / "val_metrics.json").write_text(
                    json.dumps({"history": history, "perceptual_backend": perceptual_fn.backend}, indent=2),
                    encoding="utf-8",
                )
                if val_score < phase_best_loss:
                    phase_best_loss = val_score
                    if code_only:
                        phase_best_ema = {k: v.clone() for k, v in ema_state.items()}
                if track_best_global and val_score < best_val_loss:
                    best_val_loss = val_score
                    export_r3_checkpoint(ema_state, best_ckpt_path, expected_keys=expected_keys, compute_sha=False)

            if local_step % save_every == 0 and local_step < phase_steps:
                export_r3_checkpoint(ema_state, out_dir / f"step_{g_step:05d}.pth", expected_keys=expected_keys, compute_sha=False)
                export_r3_checkpoint(ema_state, latest_ckpt_path, expected_keys=expected_keys, compute_sha=False)

        del optimizer, scaler, anchor_tensors
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return phase_best_loss, phase_best_ema

    if bool(getattr(args, "two_stage", False)):
        s2_steps = int(args.stage2_steps)
        s3_steps = int(args.stage3_steps)
        total_steps = s2_steps + s3_steps

        # Stage-II: Codebook prediction (encoder + ft_layers + idx_pred_layer)
        _, best_s2_ema = _run_phase(
            "stage2_code",
            "stage2",
            s2_steps,
            float(args.stage2_lr),
            max(1e-7, float(args.stage2_lr) * 0.1),
            float(args.stage2_trust_coef),
            code_only=True,
            randomize_regime=False,
            step_offset=0,
            track_best_global=(s3_steps <= 0),
        )
        if best_s2_ema is not None:
            ema_state = best_s2_ema
        net.load_state_dict({k: v.to(device) for k, v in ema_state.items()}, strict=True)
        export_r3_checkpoint(ema_state, out_dir / "stage2_code_ema.pth", expected_keys=expected_keys, compute_sha=False)

        # Stage-III: Multi-regime SFT fusion co-adaptation (fuse_convs_dict + 0.1x transformer, frozen encoder+VQGAN)
        _run_phase(
            "stage3_sft",
            "stage3",
            s3_steps,
            float(args.stage3_lr),
            max(1e-7, float(args.stage3_lr) * 0.1),
            float(args.stage3_trust_coef),
            code_only=False,
            randomize_regime=True,
            lr_transformer_scale=float(args.stage3_transformer_lr_scale),
            step_offset=s2_steps,
            track_best_global=True,
        )
    else:
        total_steps = int(args.steps)
        _run_phase(
            "joint",
            "joint",
            total_steps,
            float(args.lr),
            float(args.min_lr),
            float(args.trust_coef),
            code_only=False,
            randomize_regime=bool(getattr(args, "randomize_regime", False)),
            step_offset=0,
            track_best_global=True,
        )

    # Hard verification: all 165 quantize.* + generator.* tensors must be bit-exact (max_abs_diff == 0.0)
    n_vqgan, vqgan_max_diff = compute_frozen_vqgan_max_abs_diff(r2_init_cpu, ema_state)
    if (bool(getattr(args, "two_stage", False)) or not bool(args.unfreeze_late_decoder)) and vqgan_max_diff != 0.0:
        raise RuntimeError(
            f"Frozen VQGAN drift detected across {n_vqgan} tensors: max_abs_diff={vqgan_max_diff}"
        )

    n_keys, logical_sha = export_r3_checkpoint(ema_state, latest_ckpt_path, expected_keys=expected_keys, compute_sha=True)
    if not best_ckpt_path.is_file():
        export_r3_checkpoint(ema_state, best_ckpt_path, expected_keys=expected_keys, compute_sha=False)

    summary = {
        "steps": total_steps,
        "two_stage": bool(getattr(args, "two_stage", False)),
        "device": str(device),
        "dataparallel": use_dp,
        "amp": use_amp,
        "perceptual_backend": perceptual_fn.backend,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "exported_tensors": n_keys,
        "frozen_vqgan_tensors": n_vqgan,
        "frozen_vqgan_max_abs_diff": vqgan_max_diff,
        "logical_sha256": logical_sha,
        "latest_checkpoint": str(latest_ckpt_path),
        "best_checkpoint": str(best_ckpt_path),
        "best_val_loss": best_val_loss,
        "elapsed_sec": round(time.monotonic() - started, 2),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train R3/R4-PH Filipino CodeFormer Completion Checkpoint")
    p.add_argument("--data-dir", type=str, default="scratch/friday-benchmark/filipino_cohort")
    p.add_argument(
        "--init-weights",
        type=str,
        default="integrated_app/models/completion/codeformer_completion_r2.pth",
    )
    p.add_argument("--arch-dir", type=str, default="")
    p.add_argument("--output-dir", type=str, default="scratch/friday-benchmark/r3_ph_run")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--amp", action="store_true", help="Enable CUDA mixed-precision AMP")
    p.add_argument("--no-dataparallel", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing (RTX 3050 4GB)")
    p.add_argument("--two-stage", action="store_true", help="Run decoupled Stage-II (code) -> Stage-III (multi-regime SFT)")
    p.add_argument("--stage2-steps", type=int, default=1000)
    p.add_argument("--stage3-steps", type=int, default=1600)
    p.add_argument("--stage2-lr", type=float, default=2e-5)
    p.add_argument("--stage3-lr", type=float, default=1.5e-5)
    p.add_argument("--stage3-transformer-lr-scale", type=float, default=0.1)
    p.add_argument("--stage2-trust-coef", type=float, default=3e-5)
    p.add_argument("--stage3-trust-coef", type=float, default=5e-5)
    p.add_argument("--randomize-regime", action="store_true", help="Randomize Stage-III inference regimes in joint mode")
    p.add_argument("--no-gender-balance", action="store_true", help="Disable 50/50 female/male cohort balancing")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--late-decoder-lr", type=float, default=1e-6)
    p.add_argument("--unfreeze-late-decoder", action="store_true")
    p.add_argument("--trust-coef", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-in", type=float, default=0.0)
    p.add_argument("--w-out", type=float, default=1.0)
    p.add_argument("--adain-alpha", type=float, default=0.55)
    p.add_argument("--ste-scale", type=float, default=0.25)
    p.add_argument("--detach-quant", action="store_true")
    p.add_argument("--degrade-prob", type=float, default=0.70)
    p.add_argument("--no-pretrained-perceptual", action="store_true")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="Fast CPU/synthetic dry-run verification")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = train_r3_filipino(args)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
