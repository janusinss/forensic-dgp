#!/usr/bin/env python3
"""Train Covering Detector V3.2 (ResUNetV2, width=24 Stage-2 Polish) on Kaggle 2xT4 or CPU.

Zero validation/test leakage:
  - Uses ONLY `split == "train"` from `detector_supported_review_v3` (133 real masks,
    with optional group-disjoint 18-image internal real-val split for Phase A selection,
    folded back in for Phase B full-real-train SWA finish).
  - Uses ONLY BiSeNet+OFIQ clean-face-verified real hard negatives from `--hard-neg-dir`
    (`split == "train"` ~1,050 / `split == "val_internal"` ~150, subject-disjoint).
  - Uses ONLY `train_filipino` + `train_sea` from `filipino_cohort` with V3.1 rebalanced
    synthetic occlusion + glare + CCTV augmentation suite:
      * strong_lens_reflection (9%): opaque glare blob=1, transparent lens=0
      * dark_shadow_neg (15%) >= 2.14x dark_shadow_black_mask (7%)
      * stacked_cctv (9%): cap rendered visually, target strictly 0 for y < 68
      * camo_balaclava (10%): clamped tightly inside face ROI (y >= 72, x in [44..212])
  - Warm-starts ResUNetV2(width=24) from prod `covering_detector_segmenter_v1.pth`
    with selective frozen-V2 teacher KL anchor (T=2.0, active strictly where V2 agrees
    with GT) + L2-SP encoder tether, differential LR (1.5e-4 enc / 4.0e-4 dec),
    Phase A EMA (ep 1..34) + Phase B SWA w/ update_bn (ep 35..40) + WiSE-FT export.
  - Internal checkpoint selection (`SelectScore`) uses ONLY real_val_internal +
    hard_neg_val + syn_val; `v3_validation` (25) and `v3_test` (7) stay 100% untouched.

Portable checkpoint contract (exact mirror of integrated_app/implementation/covering_detector.py):
  format='covering-segmenter-portable-v2', arch='resunet-v2', size=256, width=24,
  finite CPU float32 tensors, <= 15 MB FP32, < 120 ms CPU at 256x256.

Usage:
  Fuzz + CPU smoke test:
    python scripts/train_covering_detector_v3_kaggle.py --fuzz-seeds 300 --cpu-smoke-test
  Promotion gate (read-only evaluation):
    python scripts/train_covering_detector_v3_kaggle.py --evaluate-gate <ckpt.pth> --v3-dir dataset/detector_supported_review_v3
  Train V3.1 on Kaggle 2xT4:
    python scripts/train_covering_detector_v3_kaggle.py --v3-dir <v3_train> --hard-neg-dir <hn> --cohort-dir <cohort> --init-checkpoint <v2_prod_init.pth> --out-dir /kaggle/working/out
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]

# Hard promotion gates (10/10 PASS required before production swap)
GATE_THRESHOLDS: Dict[str, Any] = {
    "max_checkpoint_bytes": 15_000_000,       # 15 MB FP32 ceiling
    "max_cpu_median_ms": 120.0,               # <120 ms CPU at 256x256
    "min_v3_validation_macro_iou": 0.82,      # v3_validation (25)
    "min_v3_test_macro_iou": 0.81,            # v3_test (7)
    "max_review_zip_fp": 0,                   # 0/20 review-zip FP
    "max_ss14_fp": 0,                         # 0/4 control_01..04 FP
    "min_masked_03_coverage": 0.50,           # masked_03 camo >= 50%
    "min_masked_04_coverage": 0.50,           # masked_04 dark-shadow black >= 50%
    "min_masked_05_coverage": 0.50,           # masked_05 stacked >= 50%
}

# Record tuple: (image_path, mask_path, valid_path_or_None, is_hard_negative, sample_tag, image_rel)
RealRecord = Tuple[Path, Path, Optional[Path], bool, str, str]
# Real hard-negative tuple: (image_path, valid_path_or_None, stratum)
HardNegRecord = Tuple[Path, Optional[Path], str]

_ENC_PREFIXES = ("stem.", "enc1.", "enc2.", "enc3.", "enc4.")


# ---------------------------------------------------------------------------
# Guarded RNG helpers (never crash with ValueError: lo >= hi)
# ---------------------------------------------------------------------------
def _rint(rng: np.random.Generator, lo: int, hi: int) -> int:
    lo_i, hi_i = int(lo), int(hi)
    if hi_i <= lo_i:
        return lo_i
    return int(rng.integers(lo_i, hi_i))


def _rfloat(rng: np.random.Generator, lo: float, hi: float) -> float:
    lo_f, hi_f = float(lo), float(hi)
    if hi_f <= lo_f:
        return lo_f
    return float(rng.uniform(lo_f, hi_f))


def _clip_uint8(arr: np.ndarray) -> np.ndarray:
    arr_f = arr.astype(np.float32, copy=False)
    if not bool(np.isfinite(arr_f).all()):
        arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(arr_f, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Portable ResUNetV2 Architecture (exact mirror of covering_detector.py)
# ---------------------------------------------------------------------------
class ResBlockV2(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class ResUNetV2(nn.Module):
    """Multi-scale ResUNet with ASPP context (width=24 -> 6.37 MB FP32, ~65-94 ms CPU)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 1, width: int = 24):
        super().__init__()
        w = int(width)
        self.width = w
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w, 3, 2, 1, bias=False),
            nn.BatchNorm2d(w),
            nn.SiLU(inplace=True),
        )
        self.enc1 = ResBlockV2(w, w, 1)          # 128x128
        self.enc2 = ResBlockV2(w, w * 2, 2)      # 64x64
        self.enc3 = ResBlockV2(w * 2, w * 4, 2)  # 32x32
        self.enc4 = ResBlockV2(w * 4, w * 8, 2)  # 16x16
        self.aspp1 = nn.Sequential(
            nn.Conv2d(w * 8, w * 4, 1, bias=False),
            nn.BatchNorm2d(w * 4),
            nn.SiLU(inplace=True),
        )
        self.aspp2 = nn.Sequential(
            nn.Conv2d(w * 8, w * 4, 3, 1, 2, dilation=2, bias=False),
            nn.BatchNorm2d(w * 4),
            nn.SiLU(inplace=True),
        )
        self.aspp3 = nn.Sequential(
            nn.Conv2d(w * 8, w * 4, 3, 1, 4, dilation=4, bias=False),
            nn.BatchNorm2d(w * 4),
            nn.SiLU(inplace=True),
        )
        self.mid_proj = nn.Sequential(
            nn.Conv2d(w * 12, w * 8, 1, bias=False),
            nn.BatchNorm2d(w * 8),
            nn.SiLU(inplace=True),
        )
        self.dec3 = ResBlockV2(w * 12, w * 4)
        self.dec2 = ResBlockV2(w * 6, w * 2)
        self.dec1 = ResBlockV2(w * 3, w)
        self.head = nn.Sequential(
            nn.Conv2d(w + in_ch, w, 3, 1, 1, bias=False),
            nn.BatchNorm2d(w),
            nn.SiLU(inplace=True),
            nn.Conv2d(w, out_ch, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(self.stem(x))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        m = self.mid_proj(torch.cat([self.aspp1(s4), self.aspp2(s4), self.aspp3(s4)], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(m, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        up = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([up, x], dim=1))


class ModelEMA:
    """Exponential Moving Average with step warmup over raw float weights."""

    def __init__(self, model: nn.Module, decay: float = 0.992):
        raw = model.module if hasattr(model, "module") else model
        self.decay = float(decay)
        self.steps = 0
        self.ema = copy.deepcopy(raw).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        raw = model.module if hasattr(model, "module") else model
        d = min(self.decay, (1.0 + float(self.steps)) / (10.0 + float(self.steps)))
        self.steps += 1
        msd = raw.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(v.device, dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src.to(v.device))


# ---------------------------------------------------------------------------
# Shading, Texture & V3.1 Hard-Occlusion + Glare Synthesizers (256x256 RGB)
# ---------------------------------------------------------------------------
_FACE_OVAL_MASK: Optional[np.ndarray] = None


def _get_face_oval_mask() -> np.ndarray:
    global _FACE_OVAL_MASK
    if _FACE_OVAL_MASK is None:
        yy, xx = np.mgrid[:256, :256]
        _FACE_OVAL_MASK = ((((xx - 128.0) / 80.0) ** 2 + ((yy - 138.0) / 96.0) ** 2) <= 1.0).astype(np.uint8)
    return _FACE_OVAL_MASK


def _apply_shading(patch: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    ang = _rfloat(rng, 0.0, 2.0 * math.pi)
    grad = ((xx - 128.0) * math.cos(ang) + (yy - 128.0) * math.sin(ang)) / 128.0
    amp = _rfloat(rng, 0.05, 0.22)
    noise = rng.normal(0.0, _rfloat(rng, 1.0, 5.0), size=(h, w, 1)).astype(np.float32)
    shaded = patch.astype(np.float32) * (1.0 + amp * grad[..., None]) + noise
    return _clip_uint8(shaded)


def _blend_patch(img: np.ndarray, patch: np.ndarray, mask: np.ndarray, sigma: float = 0.75) -> np.ndarray:
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), max(0.3, float(sigma)))[..., None]
    out = img.astype(np.float32) * (1.0 - alpha) + patch.astype(np.float32) * alpha
    return _clip_uint8(out)


def _generate_camo_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    mode = _rint(rng, 0, 4)
    if mode == 0:
        palettes = [
            [(34, 42, 26), (76, 82, 48), (112, 92, 62), (24, 26, 20)],
            [(46, 52, 58), (92, 96, 102), (140, 144, 148), (22, 24, 28)],
            [(95, 82, 56), (138, 120, 86), (68, 56, 38), (44, 38, 28)],
        ]
        pal = palettes[_rint(rng, 0, len(palettes))]
        canvas = np.full((h, w, 3), pal[0], dtype=np.uint8)
        for _ in range(_rint(rng, 28, 62)):
            col = pal[_rint(rng, 0, len(pal))]
            cx, cy = _rint(rng, 0, w), _rint(rng, 0, h)
            rx, ry = _rint(rng, 8, 34), _rint(rng, 6, 24)
            ang = _rfloat(rng, 0.0, 180.0)
            cv2.ellipse(canvas, (cx, cy), (rx, ry), ang, 0, 360, col, -1)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8)
    elif mode == 1:
        grid = _rint(rng, 10, 28)
        small = rng.integers(0, 4, size=(grid, grid))
        pal = np.array([
            [_rint(rng, 22, 55), _rint(rng, 28, 60), _rint(rng, 20, 48)],
            [_rint(rng, 60, 105), _rint(rng, 70, 112), _rint(rng, 45, 78)],
            [_rint(rng, 105, 150), _rint(rng, 98, 138), _rint(rng, 68, 102)],
            [_rint(rng, 18, 38), _rint(rng, 18, 36), _rint(rng, 18, 36)],
        ], dtype=np.uint8)
        canvas = cv2.resize(pal[small], (w, h), interpolation=cv2.INTER_NEAREST)
    elif mode == 2:
        base_col = np.array([_rint(rng, 25, 110), _rint(rng, 25, 110), _rint(rng, 25, 110)], dtype=np.uint8)
        alt_col = np.array([_rint(rng, 110, 215), _rint(rng, 110, 215), _rint(rng, 110, 215)], dtype=np.uint8)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        freq = _rfloat(rng, 0.14, 0.42)
        ang = _rfloat(rng, 0.0, math.pi)
        wave = np.sin((xx * math.cos(ang) + yy * math.sin(ang)) * freq)
        sel = (wave > _rfloat(rng, -0.25, 0.25))[..., None]
        canvas = np.where(sel, alt_col, base_col).astype(np.uint8)
    else:
        base = np.full((h, w, 3), [_rint(rng, 28, 120), _rint(rng, 30, 120), _rint(rng, 28, 115)], dtype=np.float32)
        low = cv2.resize(rng.normal(0.0, 28.0, size=(16, 16, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        weave_y = np.sin(np.arange(h, dtype=np.float32) * _rfloat(rng, 0.8, 1.8))[:, None, None] * _rfloat(rng, 4.0, 12.0)
        canvas = _clip_uint8(base + low + weave_y)
    return canvas


def _draw_clear_glasses_with_geom(
    img: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    allow_frameless: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int, int, int]]]:
    """Draw clear glasses; returns (img, mask, lens_interior_u8, [(cx,ey,iw,ih,use_rect)])."""
    out = img.copy()
    rim_mask = np.zeros((256, 256), dtype=np.uint8)
    ey = _rint(rng, 102, 118)
    lx = _rint(rng, 88, 102)
    rx = _rint(rng, 154, 168)
    rw = _rint(rng, 19, 27)
    rh = _rint(rng, 13, 20)
    thick = _rint(rng, 2, 4)
    frameless = allow_frameless and (rng.random() < 0.25)
    col_val = _rint(rng, 12, 65) if not frameless else _rint(rng, 140, 205)
    frame_col = (
        int(np.clip(col_val + _rint(rng, -8, 12), 0, 255)),
        int(np.clip(col_val + _rint(rng, -8, 8), 0, 255)),
        int(np.clip(col_val + _rint(rng, -8, 8), 0, 255)),
    )
    use_rect = rng.random() < 0.55
    draw_thick = 1 if frameless else thick
    for cx in (lx, rx):
        if use_rect:
            cv2.rectangle(out, (cx - rw, ey - rh), (cx + rw, ey + rh), frame_col, thickness=draw_thick, lineType=cv2.LINE_AA)
            if not frameless:
                cv2.rectangle(rim_mask, (cx - rw, ey - rh), (cx + rw, ey + rh), 1, thickness=thick)
        else:
            cv2.ellipse(out, (cx, ey), (rw, rh), 0, 0, 360, frame_col, thickness=draw_thick, lineType=cv2.LINE_AA)
            if not frameless:
                cv2.ellipse(rim_mask, (cx, ey), (rw, rh), 0, 0, 360, 1, thickness=thick)
    cv2.line(out, (lx + rw, ey - _rint(rng, 1, 5)), (rx - rw, ey - _rint(rng, 1, 5)), frame_col, thickness=draw_thick, lineType=cv2.LINE_AA)
    if not frameless:
        cv2.line(rim_mask, (lx + rw, ey - 2), (rx - rw, ey - 2), 1, thickness=thick)
    cv2.line(out, (max(0, lx - rw - 16), ey - 2), (lx - rw, ey - 2), frame_col, thickness=max(1, draw_thick - 1))
    cv2.line(out, (rx + rw, ey - 2), (min(255, rx + rw + 16), ey - 2), frame_col, thickness=max(1, draw_thick - 1))

    lens_interior = np.zeros((256, 256), dtype=np.uint8)
    lens_geom: List[Tuple[int, int, int, int, int]] = []
    iw = max(5, rw - thick - 1)
    ih = max(5, rh - thick - 1)
    for cx in (lx, rx):
        if use_rect:
            cv2.rectangle(lens_interior, (cx - iw, ey - ih), (cx + iw, ey + ih), 1, thickness=-1)
        else:
            cv2.ellipse(lens_interior, (cx, ey), (iw, ih), 0, 0, 360, 1, thickness=-1)
        lens_geom.append((cx, ey, iw, ih, 1 if use_rect else 0))

    lens_b = lens_interior > 0
    tint_alpha = _rfloat(rng, 0.03, 0.12)
    tint_col = np.array([_rint(rng, 190, 245), _rint(rng, 195, 245), _rint(rng, 200, 250)], dtype=np.float32)
    out[lens_b] = np.clip(out[lens_b].astype(np.float32) * (1.0 - tint_alpha) + tint_col * tint_alpha, 0, 255).astype(np.uint8)
    combined = np.clip(mask | (rim_mask & (1 - lens_interior)), 0, 1).astype(np.uint8)
    return out, combined, lens_interior, lens_geom


def _draw_clear_glasses(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    out, combined, _, _ = _draw_clear_glasses_with_geom(img, mask, rng, allow_frameless=True)
    return out, combined


def _draw_kn95_or_surgical_mask(
    img: np.ndarray,
    rng: np.random.Generator,
    *,
    allow_glasses: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KN95, surgical, or patterned/beige/olive cloth mask with folds, tilt, and optional ear straps."""
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    fp_focus = np.zeros((256, 256), dtype=np.uint8)
    cx = _rint(rng, 118, 139)
    is_kn95 = rng.random() < 0.50
    if is_kn95:
        peak_y = _rint(rng, 114, 132)
        cheek_y = _rint(rng, 130, 148)
        jaw_y = _rint(rng, 178, 198)
        chin_y = _rint(rng, 202, 226)
        hw = _rint(rng, 45, 62)
        pts = np.array([
            [cx, peak_y],
            [cx + int(hw * 0.48), cheek_y],
            [cx + hw, cheek_y + _rint(rng, 12, 24)],
            [cx + int(hw * 0.85), jaw_y],
            [cx, chin_y],
            [cx - int(hw * 0.85), jaw_y],
            [cx - hw, cheek_y + _rint(rng, 12, 24)],
            [cx - int(hw * 0.48), cheek_y],
        ], dtype=np.float32)
    else:
        top_y = _rint(rng, 124, 144)
        bot_y = _rint(rng, 196, 224)
        hw = _rint(rng, 46, 64)
        pts = np.array([
            [cx - hw, top_y + _rint(rng, 4, 12)],
            [cx, top_y],
            [cx + hw, top_y + _rint(rng, 4, 12)],
            [cx + int(hw * 0.92), bot_y - _rint(rng, 10, 20)],
            [cx, bot_y],
            [cx - int(hw * 0.92), bot_y - _rint(rng, 10, 20)],
        ], dtype=np.float32)

    # Slight rotation / tilt for off-center real-world poses
    tilt_deg = _rfloat(rng, -9.0, 9.0)
    ang_r = math.radians(tilt_deg)
    piv = np.array([float(cx), float(pts[:, 1].mean())], dtype=np.float32)
    d = pts - piv
    rot = np.array([[math.cos(ang_r), -math.sin(ang_r)], [math.sin(ang_r), math.cos(ang_r)]], dtype=np.float32)
    pts_i = np.rint(d @ rot.T + piv).astype(np.int32)
    pts_i[:, 0] = np.clip(pts_i[:, 0], 14, 242)
    pts_i[:, 1] = np.clip(pts_i[:, 1], 80, 248)
    cv2.fillPoly(m, [pts_i], 1)

    pal_roll = rng.random()
    if pal_roll < 0.25:
        # White / off-white
        base = np.array([_rint(rng, 218, 250), _rint(rng, 215, 248), _rint(rng, 205, 245)], dtype=np.uint8)
        patch = np.full((256, 256, 3), base, dtype=np.uint8)
    elif pal_roll < 0.42:
        # Surgical blue
        base = np.array([_rint(rng, 130, 185), _rint(rng, 185, 225), _rint(rng, 215, 250)], dtype=np.uint8)
        patch = np.full((256, 256, 3), base, dtype=np.uint8)
    elif pal_roll < 0.65:
        # Black / charcoal
        v = _rint(rng, 12, 62)
        base = np.array([v, v, min(255, v + _rint(rng, 0, 8))], dtype=np.uint8)
        patch = np.full((256, 256, 3), base, dtype=np.uint8)
    elif pal_roll < 0.80:
        # Beige / tan / olive cloth
        tones = [
            (_rint(rng, 170, 212), _rint(rng, 148, 188), _rint(rng, 118, 156)),
            (_rint(rng, 75, 112), _rint(rng, 88, 124), _rint(rng, 58, 86)),
            (_rint(rng, 118, 156), _rint(rng, 118, 152), _rint(rng, 116, 150)),
        ]
        base = np.array(tones[_rint(rng, 0, len(tones))], dtype=np.uint8)
        patch = np.full((256, 256, 3), base, dtype=np.uint8)
    else:
        # Patterned / plaid cloth texture
        patch = _generate_camo_texture(256, 256, rng)
        base = np.array([100, 100, 100], dtype=np.uint8)

    if is_kn95:
        cv2.line(patch, tuple(pts_i[0].tolist()), tuple(pts_i[4].tolist()), tuple(max(0, int(c) - 26) for c in base), 1, cv2.LINE_AA)
    else:
        y_lo = int(pts_i[:, 1].min()) + 12
        y_hi = int(pts_i[:, 1].max()) - 8
        step = _rint(rng, 10, 16)
        for py in range(y_lo, max(y_lo + 1, y_hi), step):
            cv2.line(patch, (max(0, cx - 64), py), (min(255, cx + 64), py), tuple(max(0, int(c) - 18) for c in base), 1)
    patch = _apply_shading(patch, m, rng)
    out = _blend_patch(out, patch, m, sigma=0.7)

    # Optional ear straps (drawn visually, thin 1-2px)
    if rng.random() < 0.45:
        strap_col = (225, 225, 225) if float(base.mean()) > 120 else (35, 35, 38)
        cv2.line(out, (max(4, cx - 50), _rint(rng, 134, 152)), (max(2, cx - 84), _rint(rng, 112, 134)), strap_col, _rint(rng, 1, 3), cv2.LINE_AA)
        cv2.line(out, (min(251, cx + 50), _rint(rng, 134, 152)), (min(253, cx + 84), _rint(rng, 112, 134)), strap_col, _rint(rng, 1, 3), cv2.LINE_AA)

    if allow_glasses and rng.random() < 0.28:
        out, m, lens_i, _ = _draw_clear_glasses_with_geom(out, m, rng, allow_frameless=True)
        fp_focus = (lens_i & (1 - m)).astype(np.uint8)
    return out, m, fp_focus


def _draw_strong_lens_reflection(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upgrade V3.2 (14%): Clear glasses + soft milky/blue-white/cyan glare or single-lens crescent.

    Target=1 strictly on glare region (300-2400 px; 300-900 px for single-lens crescent/quadrant),
    transparent lens interior strictly 0 (returned in fp_focus).
    70% glare-only (small <2500px masks), 30% paired with lower mask.
    """
    m = np.zeros((256, 256), dtype=np.uint8)
    out = img.copy()
    if rng.random() < 0.30:
        out, m, _ = _draw_kn95_or_surgical_mask(out, rng, allow_glasses=False)

    out, m, lens_interior, lens_geom = _draw_clear_glasses_with_geom(out, m, rng, allow_frameless=True)
    glare_shape_map = np.zeros((256, 256), dtype=np.float32)

    style_roll = _rint(rng, 0, 5)  # 3 & 4 include crescent/quadrant + soft milky wash
    is_crescent = style_roll == 3
    both_lenses = False if is_crescent else (rng.random() < 0.45)
    chosen_lenses = lens_geom if both_lenses else [lens_geom[_rint(rng, 0, len(lens_geom))]]

    for cx, ey, iw, ih, _ in chosen_lenses:
        style = style_roll if is_crescent else _rint(rng, 0, 5)
        canvas = np.zeros((256, 256), dtype=np.float32)
        if style == 0:
            # Milky/opaque oval reflection blob covering ~35-80% of lens
            gx = cx + _rint(rng, -max(1, iw // 4), max(2, iw // 4 + 1))
            gy = ey + _rint(rng, -max(1, ih // 4), max(2, ih // 4 + 1))
            rw = max(5, int(round(iw * _rfloat(rng, 0.48, 0.90))))
            rh = max(4, int(round(ih * _rfloat(rng, 0.48, 0.90))))
            cv2.ellipse(canvas, (gx, gy), (rw, rh), _rfloat(rng, -25.0, 25.0), 0, 360, 1.0, -1)
        elif style == 1:
            # Diagonal window/screen streak across lens
            ang = _rfloat(rng, -40.0, 40.0)
            w_s = max(6, int(round(iw * _rfloat(rng, 0.40, 0.85))))
            h_s = max(5, int(round(ih * _rfloat(rng, 0.85, 1.45))))
            box = cv2.boxPoints(((float(cx + _rint(rng, -4, 5)), float(ey + _rint(rng, -3, 4))), (float(w_s), float(h_s)), ang)).astype(np.int32)
            cv2.fillPoly(canvas, [box], 1.0)
        elif style == 2:
            # Dual bright patch cluster (overhead tube + monitor reflection)
            for _ in range(2):
                gx = cx + _rint(rng, -max(1, iw // 2), max(2, iw // 2 + 1))
                gy = ey + _rint(rng, -max(1, ih // 2), max(2, ih // 2 + 1))
                rw = max(4, int(round(iw * _rfloat(rng, 0.34, 0.65))))
                rh = max(3, int(round(ih * _rfloat(rng, 0.34, 0.65))))
                cv2.ellipse(canvas, (gx, gy), (rw, rh), _rfloat(rng, -30.0, 30.0), 0, 360, 1.0, -1)
        elif style == 3:
            # Single-lens upper-quadrant / crescent partial glare (20-50% of one lens)
            side = -1 if rng.random() < 0.5 else 1
            gx = cx + side * _rint(rng, 1, max(2, iw // 3 + 1))
            gy = ey - _rint(rng, max(1, ih // 5), max(2, ih // 2 + 1))
            rw = max(6, int(round(iw * _rfloat(rng, 0.65, 1.05))))
            rh = max(5, int(round(ih * _rfloat(rng, 0.55, 0.90))))
            cv2.ellipse(canvas, (gx, gy), (rw, rh), _rfloat(rng, -22.0, 22.0), 0, 360, 1.0, -1)
            # Optionally carve inner lower crescent so rest of lens stays clear
            if rng.random() < 0.55:
                cut = np.zeros((256, 256), dtype=np.float32)
                cy_cut = ey + _rint(rng, max(1, ih // 4), max(2, ih // 2 + 2))
                cv2.ellipse(cut, (cx - side * _rint(rng, 0, max(1, iw // 4)), cy_cut), (max(5, int(round(iw * 0.72))), max(4, int(round(ih * 0.65)))), 0, 0, 360, 1.0, -1)
                canvas = np.clip(canvas - cut, 0.0, 1.0)
            else:
                # Upper-quadrant cutoff so lower lens stays transparent
                y_cut = min(255, max(0, ey + _rint(rng, 0, max(1, ih // 3))))
                canvas[y_cut:, :] = 0.0
        else:
            # Soft milky specular wash covering ~40-75% of lens
            gx = cx + _rint(rng, -max(1, iw // 4), max(2, iw // 4 + 1))
            gy = ey + _rint(rng, -max(1, ih // 3), max(2, ih // 5 + 1))
            rw = max(6, int(round(iw * _rfloat(rng, 0.62, 1.05))))
            rh = max(5, int(round(ih * _rfloat(rng, 0.55, 0.95))))
            cv2.ellipse(canvas, (gx, gy), (rw, rh), _rfloat(rng, -18.0, 18.0), 0, 360, 1.0, -1)

        sigma = _rfloat(rng, 1.8, 3.6) if style in (3, 4) else _rfloat(rng, 0.9, 2.2)
        ksize = 7 if sigma >= 1.8 else 5
        soft = cv2.GaussianBlur(canvas, (ksize, ksize), sigma)
        s_max = float(soft.max())
        if s_max > 1e-4:
            soft = soft / s_max
        # Keep glare strictly inside transparent lens interior
        single_lens = np.zeros((256, 256), dtype=np.float32)
        cv2.ellipse(single_lens, (cx, ey), (iw, ih), 0, 0, 360, 1.0, -1)
        glare_shape_map = np.maximum(glare_shape_map, soft * single_lens)

    # Bound glare mask area strictly inside lens_interior (300..900 px for crescent, 300..2400 px otherwise)
    glare_mask = ((glare_shape_map >= 0.40) & (lens_interior > 0)).astype(np.uint8)
    g_area = int(glare_mask.sum())
    if g_area < 300 and len(lens_geom) > 0:
        cx0, ey0, iw0, ih0, _ = chosen_lenses[0]
        extra = np.zeros((256, 256), dtype=np.float32)
        if is_crescent:
            cv2.ellipse(extra, (cx0, max(0, ey0 - ih0 // 4)), (max(6, iw0), max(5, int(round(ih0 * 0.78)))), 0, 0, 360, 1.0, -1)
            extra = cv2.GaussianBlur(extra, (5, 5), 1.4)
        else:
            cv2.ellipse(extra, (cx0, ey0), (max(6, iw0 - 1), max(5, ih0 - 1)), 0, 0, 360, 1.0, -1)
            extra = cv2.GaussianBlur(extra, (3, 3), 0.7)
        e_max = float(extra.max())
        if e_max > 1e-4:
            extra = extra / e_max
        extra = extra * (lens_interior > 0).astype(np.float32)
        glare_shape_map = np.maximum(glare_shape_map, extra)
        glare_mask = ((glare_shape_map >= 0.40) & (lens_interior > 0)).astype(np.uint8)
    max_glare_px = 900 if is_crescent else 2400
    for _ in range(4):
        if int(glare_mask.sum()) <= max_glare_px:
            break
        glare_mask = (cv2.erode(glare_mask, np.ones((3, 3), dtype=np.uint8)) > 0).astype(np.uint8)
        glare_shape_map = glare_shape_map * glare_mask.astype(np.float32)

    # Soft milky / blue-white / cyan specular wash matching real lens glare optics
    col_roll = rng.random()
    if col_roll < 0.75:
        glare_col = np.array([
            _rint(rng, 175, 236),
            _rint(rng, 200, 249),
            _rint(rng, 225, 256),
        ], dtype=np.float32)
    else:
        v = _rint(rng, 215, 250)
        glare_col = np.array([
            min(255, v + _rint(rng, -8, 6)),
            min(255, v + _rint(rng, -4, 6)),
            min(255, v + _rint(rng, 0, 10)),
        ], dtype=np.float32)

    peak_alpha = _rfloat(rng, 0.50, 0.85)
    alpha3 = np.clip(glare_shape_map * peak_alpha, 0.0, 0.85)[..., None]
    out = _clip_uint8(out.astype(np.float32) * (1.0 - alpha3) + glare_col * alpha3)
    combined_mask = np.clip(m | glare_mask, 0, 1).astype(np.uint8)
    fp_focus = ((lens_interior > 0) & (combined_mask == 0)).astype(np.uint8)
    return out, combined_mask, fp_focus


def _count_eye_lens_bright_px(img: np.ndarray) -> int:
    """Count saturated white / blue-white glare pixels inside aligned eye-lens band y=82..140, x=64..192."""
    band = img[82:140, 64:192]
    r = band[..., 0]
    g = band[..., 1]
    b = band[..., 2]
    bright = ((r >= 200) & (g >= 210) & (b >= 215)) | ((r >= 220) & (g >= 220) & (b >= 220))
    return int(bright.sum())


def _apply_real_glasses_glare(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paint realistic soft blue-white/white specular glare inside 1 or both aligned eye-lens regions (350..1400 px)."""
    out = img.copy()
    left_band = np.zeros((256, 256), dtype=np.uint8)
    right_band = np.zeros((256, 256), dtype=np.uint8)
    # Real FFHQ/Asian aligned glasses lens centers sit around y=118..124 (lenses span y=103..139, x=64..114 / 142..192)
    cy_l = _rint(rng, 118, 125)
    cv2.ellipse(left_band, (89, cy_l), (25, 18), 0, 0, 360, 1, -1)
    cv2.ellipse(right_band, (167, cy_l), (25, 18), 0, 0, 360, 1, -1)
    y0 = max(100, cy_l - 19)
    y1 = min(144, cy_l + 20)
    left_band[:y0, :] = 0
    left_band[y1:, :] = 0
    left_band[:, :64] = 0
    left_band[:, 115:] = 0
    right_band[:y0, :] = 0
    right_band[y1:, :] = 0
    right_band[:, :142] = 0
    right_band[:, 193:] = 0
    both_bands = (left_band | right_band).astype(np.uint8)

    both_lenses = rng.random() < 0.45
    if both_lenses:
        chosen = [(89, cy_l, left_band), (167, cy_l, right_band)]
    else:
        chosen = [(89, cy_l, left_band)] if rng.random() < 0.5 else [(167, cy_l, right_band)]

    shape_map = np.zeros((256, 256), dtype=np.float32)
    for cx, cy, lmask in chosen:
        canvas = np.zeros((256, 256), dtype=np.float32)
        style = _rint(rng, 0, 3)
        if style == 0:
            gx = cx + _rint(rng, -5, 6)
            gy = cy + _rint(rng, -4, 4)
            rw = _rint(rng, 12, 20)
            rh = _rint(rng, 8, 14)
            cv2.ellipse(canvas, (gx, gy), (rw, rh), _rfloat(rng, -24.0, 24.0), 0, 360, 1.0, -1)
        elif style == 1:
            # Upper-lens crescent / sky-window reflection
            gx = cx + _rint(rng, -4, 5)
            gy = cy - _rint(rng, 2, 7)
            cv2.ellipse(canvas, (gx, gy), (_rint(rng, 15, 22), _rint(rng, 9, 14)), _rfloat(rng, -18.0, 18.0), 0, 360, 1.0, -1)
            canvas[cy + _rint(rng, 2, 7):, :] = 0.0
        else:
            # Diagonal specular streak across lens
            box = cv2.boxPoints(((float(cx + _rint(rng, -3, 4)), float(cy + _rint(rng, -2, 3))), (float(_rint(rng, 14, 24)), float(_rint(rng, 20, 32))), _rfloat(rng, -38.0, 38.0))).astype(np.int32)
            cv2.fillPoly(canvas, [box], 1.0)
        soft = cv2.GaussianBlur(canvas, (7, 7), _rfloat(rng, 1.6, 3.2))
        s_max = float(soft.max())
        if s_max > 1e-4:
            soft = soft / s_max
        shape_map = np.maximum(shape_map, soft * lmask.astype(np.float32))

    glare_mask = ((shape_map >= 0.40) & (both_bands > 0)).astype(np.uint8)
    # Enforce realistic 350..1400 px area strictly inside the eye-lens bands
    if int(glare_mask.sum()) < 350:
        cx0, cy0, lm0 = chosen[0]
        extra = np.zeros((256, 256), dtype=np.float32)
        cv2.ellipse(extra, (cx0, cy0), (16, 12), 0, 0, 360, 1.0, -1)
        extra = cv2.GaussianBlur(extra, (5, 5), 1.5)
        e_max = float(extra.max())
        if e_max > 1e-4:
            extra = extra / e_max
        shape_map = np.maximum(shape_map, extra * lm0.astype(np.float32))
        glare_mask = ((shape_map >= 0.40) & (both_bands > 0)).astype(np.uint8)
    for _ in range(5):
        if int(glare_mask.sum()) <= 1400:
            break
        glare_mask = (cv2.erode(glare_mask, np.ones((3, 3), dtype=np.uint8)) > 0).astype(np.uint8)
    shape_map = shape_map * both_bands.astype(np.float32)
    if int(glare_mask.sum()) > 0:
        edge_soft = cv2.GaussianBlur(glare_mask.astype(np.float32), (7, 7), 1.8)
        shape_map = np.maximum(np.minimum(shape_map, 0.35), edge_soft)

    if rng.random() < 0.72:
        glare_col = np.array([
            _rint(rng, 175, 236),
            _rint(rng, 200, 249),
            _rint(rng, 225, 256),
        ], dtype=np.float32)
    else:
        v = _rint(rng, 220, 252)
        glare_col = np.array([v, min(255, v + _rint(rng, -2, 4)), min(255, v + _rint(rng, 0, 6))], dtype=np.float32)

    peak_alpha = _rfloat(rng, 0.50, 0.85)
    alpha3 = np.clip(shape_map * peak_alpha, 0.0, 0.85)[..., None]
    out = _clip_uint8(out.astype(np.float32) * (1.0 - alpha3) + glare_col * alpha3)
    fp_focus = ((both_bands > 0) & (glare_mask == 0)).astype(np.uint8)
    return out, glare_mask, fp_focus


def _draw_camo_balaclava(img: np.ndarray, rng: np.random.Generator, *, tighten_roi: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Camo/patterned balaclava or neck gaiter; V3.1 clamps target tightly inside face ROI (y>=72, x in [44..212])."""
    m = np.zeros((256, 256), dtype=np.uint8)
    full_hood = rng.random() < 0.45
    top_y = _rint(rng, 118, 148)
    cx = _rint(rng, 120, 136)
    pts = np.array([
        [_rint(rng, 44, 62), top_y + _rint(rng, 0, 14)],
        [cx, top_y - _rint(rng, 0, 8)],
        [_rint(rng, 194, 212), top_y + _rint(rng, 0, 14)],
        [_rint(rng, 190, 212), _rint(rng, 216, 236)],
        [cx, _rint(rng, 224, 244)],
        [_rint(rng, 44, 66), _rint(rng, 216, 236)],
    ], dtype=np.int32)
    cv2.fillPoly(m, [pts], 1)

    if full_hood:
        cv2.ellipse(m, (cx, _rint(rng, 78, 92)), (_rint(rng, 76, 86), _rint(rng, 32, 44)), 0, 180, 360, 1, -1)
        cv2.rectangle(m, (max(44, cx - _rint(rng, 74, 84)), 72), (max(52, cx - _rint(rng, 54, 64)), 205), 1, -1)
        cv2.rectangle(m, (min(204, cx + _rint(rng, 54, 64)), 72), (min(212, cx + _rint(rng, 74, 84)), 205), 1, -1)
        slit_y0 = _rint(rng, 92, 106)
        slit_y1 = slit_y0 + _rint(rng, 22, 34)
        slit_x0 = max(48, cx - _rint(rng, 50, 62))
        slit_x1 = min(208, cx + _rint(rng, 50, 62))
        cv2.rectangle(m, (slit_x0, slit_y0), (slit_x1, slit_y1), 0, -1)

    tex = _generate_camo_texture(256, 256, rng)
    if rng.random() < 0.28:
        base = np.array([_rint(rng, 18, 48), _rint(rng, 22, 52), _rint(rng, 18, 42)], dtype=np.float32)
        tex = _clip_uint8(tex.astype(np.float32) * 0.35 + base * 0.65)
    for _ in range(_rint(rng, 1, 4)):
        y_fold = _rint(rng, 130, 224)
        cv2.line(
            tex,
            (_rint(rng, 44, 96), y_fold),
            (_rint(rng, 160, 212), y_fold + _rint(rng, -10, 11)),
            (_rint(rng, 5, 25), _rint(rng, 5, 25), _rint(rng, 5, 25)),
            _rint(rng, 1, 3),
            cv2.LINE_AA,
        )
    patch = _apply_shading(tex, m, rng)
    out = _blend_patch(img, patch, m, sigma=_rfloat(rng, 0.6, 1.1))

    if tighten_roi:
        roi = np.zeros((256, 256), dtype=np.uint8)
        roi[72:248, 44:213] = 1
        m = (m & roi).astype(np.uint8)
    return out, m


def _apply_dark_shadow_crush(img: np.ndarray, rng: np.random.Generator, heavy: bool = False, *, neg_hard: bool = False) -> np.ndarray:
    f = img.astype(np.float32) / 255.0
    yy, xx = np.mgrid[:256, :256].astype(np.float32)
    ang = _rfloat(rng, 0.0, 2.0 * math.pi)
    grad = ((xx - 128.0) * math.cos(ang) + (yy - 128.0) * math.sin(ang)) / 128.0
    if neg_hard:
        shadow_floor = _rfloat(rng, 0.10, 0.40)
        gamma = _rfloat(rng, 1.40, 2.80)
    else:
        shadow_floor = _rfloat(rng, 0.14, 0.42) if heavy else _rfloat(rng, 0.25, 0.62)
        gamma = _rfloat(rng, 1.45, 2.55) if heavy else _rfloat(rng, 1.25, 2.10)
    shadow_map = np.clip(shadow_floor + (1.0 - shadow_floor) * (grad * 0.5 + 0.5), shadow_floor, 1.0)[..., None]
    f = np.power(np.clip(f, 0.0, 1.0), gamma) * shadow_map

    if neg_hard and rng.random() < 0.45:
        # Optional lower-jaw beard-like darkening (NOT a mask -> trains 0 FP on dark beards!)
        jaw = np.zeros((256, 256), dtype=np.float32)
        cv2.ellipse(jaw, (_rint(rng, 118, 138), _rint(rng, 184, 204)), (_rint(rng, 44, 62), _rint(rng, 30, 44)), 0, 0, 360, 1.0, -1)
        jaw = cv2.GaussianBlur(jaw, (15, 15), 5.0)[..., None]
        jaw_gain = _rfloat(rng, 0.42, 0.72)
        f = f * (1.0 - jaw * (1.0 - jaw_gain))

    if neg_hard and rng.random() < 0.40:
        # Optional dark smoky eye-shadow contrast (NOT a mask -> trains 0 FP on makeup/control_04!)
        eye_sh = np.zeros((256, 256), dtype=np.float32)
        ey = _rint(rng, 102, 116)
        for ex in (_rint(rng, 88, 100), _rint(rng, 156, 168)):
            cv2.ellipse(eye_sh, (ex, ey), (_rint(rng, 18, 26), _rint(rng, 10, 16)), 0, 0, 360, 1.0, -1)
        eye_sh = cv2.GaussianBlur(eye_sh, (11, 11), 3.5)[..., None]
        eye_gain = _rfloat(rng, 0.38, 0.68)
        f = f * (1.0 - eye_sh * (1.0 - eye_gain))

    cast = np.array([
        _rfloat(rng, 0.88, 1.08),
        _rfloat(rng, 0.90, 1.08),
        _rfloat(rng, 0.90, 1.14),
    ], dtype=np.float32)
    noise = rng.normal(0.0, _rfloat(rng, 0.01, 0.045), size=f.shape).astype(np.float32)
    f = np.clip(f * cast + noise, 0.0, 1.0)
    return _clip_uint8(f * 255.0)


def _draw_dark_shadow_black_mask(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    cx = _rint(rng, 116, 140)
    top_y = _rint(rng, 118, 144)
    bot_y = _rint(rng, 204, 234)
    hw = _rint(rng, 46, 66)
    pts = np.array([
        [cx - hw, top_y + _rint(rng, 4, 14)],
        [cx, top_y],
        [cx + hw, top_y + _rint(rng, 4, 14)],
        [cx + int(hw * 0.90), bot_y - _rint(rng, 12, 24)],
        [cx, bot_y],
        [cx - int(hw * 0.90), bot_y - _rint(rng, 12, 24)],
    ], dtype=np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 44, 212)
    pts[:, 1] = np.clip(pts[:, 1], 80, 244)
    cv2.fillPoly(m, [pts], 1)

    v = _rint(rng, 6, 36)
    base = np.array([v, v, min(255, v + _rint(rng, 0, 6))], dtype=np.uint8)
    patch = np.full((256, 256, 3), base, dtype=np.uint8)
    cv2.line(patch, (cx, int(pts[1, 1])), (cx, int(pts[4, 1])), (max(0, v - 6), max(0, v - 6), max(0, v - 4)), 1, cv2.LINE_AA)
    patch = _apply_shading(patch, m, rng)
    out = _blend_patch(out, patch, m, sigma=_rfloat(rng, 0.7, 1.3))
    out = _apply_dark_shadow_crush(out, rng, heavy=True)
    return out, m


def _draw_cap_or_visor_visual_only(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """V3.1 cap-leak fix: draw baseball cap/visor + brow shadow visually WITHOUT marking mask=1."""
    out = img.copy()
    cap_m = np.zeros((256, 256), dtype=np.uint8)
    brim_y = _rint(rng, 52, 78)
    cx = _rint(rng, 118, 138)
    hw = _rint(rng, 78, 108)
    pts = np.array([
        [0, 0],
        [255, 0],
        [255, brim_y + _rint(rng, -6, 10)],
        [cx + hw, brim_y + _rint(rng, 2, 16)],
        [cx, brim_y + _rint(rng, 6, 18)],
        [cx - hw, brim_y + _rint(rng, 2, 16)],
        [0, brim_y + _rint(rng, -6, 10)],
    ], dtype=np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, 255)
    pts[:, 1] = np.clip(pts[:, 1], 0, 96)
    cv2.fillPoly(cap_m, [pts], 1)

    if rng.random() < 0.35:
        patch = _generate_camo_texture(256, 256, rng)
    else:
        v = _rint(rng, 10, 78)
        base = np.array([v, min(255, v + _rint(rng, 0, 12)), min(255, v + _rint(rng, 0, 18))], dtype=np.uint8)
        patch = np.full((256, 256, 3), base, dtype=np.uint8)
    patch = _apply_shading(patch, cap_m, rng)
    out = _blend_patch(out, patch, cap_m, sigma=0.9)

    yy = np.arange(256, dtype=np.float32)[:, None]
    sh_drop = np.clip((yy - float(brim_y)) / max(1.0, float(_rint(rng, 18, 38))), 0.0, 1.0)
    sh_gain = (0.55 + 0.45 * sh_drop)[..., None]
    under_mask = (yy >= float(brim_y)) & (yy <= float(brim_y + 42))
    out_f = np.where(under_mask[..., None], out.astype(np.float32) * sh_gain, out.astype(np.float32))
    return _clip_uint8(out_f)


def _draw_opaque_sunglasses(
    img: np.ndarray,
    rng: np.random.Generator,
    *,
    force_blue_mirror: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    ey = _rint(rng, 100, 118)
    lx = _rint(rng, 88, 102)
    rx = _rint(rng, 154, 168)
    rw = _rint(rng, 21, 29)
    rh = _rint(rng, 14, 21)
    for cx in (lx, rx):
        cv2.ellipse(m, (cx, ey), (rw, rh), 0, 0, 360, 1, thickness=-1)
    cv2.line(m, (lx + rw - 4, ey - 2), (rx - rw + 4, ey - 2), 1, thickness=_rint(rng, 4, 8))

    blue_mirror = force_blue_mirror or (rng.random() < 0.25)
    reflective = blue_mirror or (rng.random() < 0.50)
    if blue_mirror:
        base = np.array([_rint(rng, 32, 78), _rint(rng, 72, 138), _rint(rng, 135, 225)], dtype=np.uint8)
    elif reflective:
        base = np.array([_rint(rng, 50, 115), _rint(rng, 80, 150), _rint(rng, 40, 105)], dtype=np.uint8)
    else:
        v = _rint(rng, 8, 48)
        base = np.array([v, v, min(255, v + _rint(rng, 0, 10))], dtype=np.uint8)
    patch = _apply_shading(np.full((256, 256, 3), base, dtype=np.uint8), m, rng)

    if reflective:
        glare_tint = (
            (_rint(rng, 175, 232), _rint(rng, 212, 250), _rint(rng, 235, 256))
            if blue_mirror
            else (_rint(rng, 220, 255), _rint(rng, 230, 255), _rint(rng, 180, 245))
        )
        for cx in (lx, rx):
            gx = cx + _rint(rng, -6, 7)
            gy = ey + _rint(rng, -6, 5)
            cv2.ellipse(
                patch,
                (gx, gy),
                (_rint(rng, 8, 15), _rint(rng, 5, 10)),
                _rint(rng, -20, 21),
                0,
                360,
                glare_tint,
                -1,
            )
        # V3.1: reduced outer glare wing chance 40% -> 20% and tighter wings
        if rng.random() < 0.20:
            wing_side = -1 if rng.random() < 0.5 else 1
            wx0 = max(44, lx - rw - _rint(rng, 8, 18)) if wing_side < 0 else (rx + rw - 2)
            wx1 = (lx - rw + 2) if wing_side < 0 else min(212, rx + rw + _rint(rng, 8, 18))
            wy0 = max(72, ey - _rint(rng, 6, 12))
            wy1 = min(140, ey + _rint(rng, 6, 12))
            if wx1 > wx0 and wy1 > wy0:
                cv2.rectangle(m, (wx0, wy0), (wx1, wy1), 1, -1)
                cv2.rectangle(
                    patch,
                    (wx0, wy0),
                    (wx1, wy1),
                    (_rint(rng, 215, 255), _rint(rng, 225, 255), _rint(rng, 175, 235)),
                    -1,
                )
    out = _blend_patch(out, patch, m, sigma=0.8)
    return out, m


def _draw_stacked_cctv_occlusion(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """V3.2 target (masked_05): sunglasses (y=76..134) + tight lower balaclava (y=110..224).

    Includes 30% cool-blue/violet/olive/charcoal cloth balaclava with subtle shading preserving
    faint nose/lip contours through the fabric paired with dark/blue-mirrored sunglasses.
    Cap/visor is drawn visually (70% chance) but target cap_m is strictly 0 for y < 68
    and outside the face oval!
    """
    out = img.copy()
    m_low = np.zeros((256, 256), dtype=np.uint8)
    cx = _rint(rng, 120, 136)
    force_blue_mirror = False

    oval = _get_face_oval_mask()
    cool_roll = rng.random()
    if cool_roll < 0.30:
        # Cool-blue / violet / olive / charcoal tight face-conforming cloth balaclava (y=110..224)
        top_y = _rint(rng, 110, 130)
        pts = np.array([
            [_rint(rng, 48, 64), top_y + _rint(rng, 4, 14)],
            [cx, top_y],
            [_rint(rng, 192, 208), top_y + _rint(rng, 4, 14)],
            [_rint(rng, 188, 204), 214],
            [cx, 224],
            [_rint(rng, 52, 68), 214],
        ], dtype=np.int32)
        cv2.fillPoly(m_low, [pts], 1)
        low_roi = np.zeros((256, 256), dtype=np.uint8)
        low_roi[110:225, 44:213] = 1
        m_low = (m_low & low_roi & oval).astype(np.uint8)

        palettes = [
            (_rint(rng, 40, 86), _rint(rng, 62, 118), _rint(rng, 98, 162)),   # cool-blue
            (_rint(rng, 64, 110), _rint(rng, 50, 92), _rint(rng, 92, 150)),   # violet / indigo
            (_rint(rng, 60, 96), _rint(rng, 70, 108), _rint(rng, 46, 78)),    # olive
            (_rint(rng, 34, 68), _rint(rng, 38, 72), _rint(rng, 44, 82)),     # charcoal
        ]
        base = np.array(palettes[_rint(rng, 0, len(palettes))], dtype=np.float32)
        # Preserve faint nose/lip contours through stretched knit fabric via blurred face luma relief
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0, (5, 5), 1.4)
        mb = m_low > 0
        mean_g = float(gray[mb].mean()) if mb.any() else 0.5
        relief_gain = _rfloat(rng, 0.30, 0.65)
        relief = np.clip((gray - mean_g) * relief_gain, -0.28, 0.28)[..., None]
        weave = np.sin(np.arange(256, dtype=np.float32) * _rfloat(rng, 1.0, 2.0))[:, None, None] * _rfloat(rng, 1.5, 4.5)
        cloth = _clip_uint8(base[None, None, :] * (1.0 + relief) + weave)
        cloth = _apply_shading(cloth, m_low, rng)
        # Subtle opacity so fabric stretches tightly over underlying nose/lip contours
        fab_op = _rfloat(rng, 0.80, 0.94)
        alpha = (cv2.GaussianBlur(m_low.astype(np.float32), (3, 3), 0.75) * fab_op)[..., None]
        out = _clip_uint8(out.astype(np.float32) * (1.0 - alpha) + cloth.astype(np.float32) * alpha)
        force_blue_mirror = rng.random() < 0.50
    elif cool_roll < 0.54:
        # Lower-gaiter / chin-wrap with visible nose-tip/mouth gap (masked_05 geometry)
        top_y = _rint(rng, 152, 172)
        pts = np.array([
            [_rint(rng, 58, 74), top_y + _rint(rng, 0, 8)],
            [cx, top_y - _rint(rng, 0, 6)],
            [_rint(rng, 182, 198), top_y + _rint(rng, 0, 8)],
            [_rint(rng, 174, 190), 218],
            [cx, 224],
            [_rint(rng, 66, 82), 218],
        ], dtype=np.int32)
        cv2.fillPoly(m_low, [pts], 1)
        m_low = (m_low & oval).astype(np.uint8)
        if rng.random() < 0.55:
            tex = _generate_camo_texture(256, 256, rng)
        else:
            v = _rint(rng, 14, 58)
            tex = np.full((256, 256, 3), (v, v, min(255, v + 5)), dtype=np.uint8)
        patch = _apply_shading(tex, m_low, rng)
        out = _blend_patch(out, patch, m_low, sigma=0.8)
    else:
        r_roll = rng.random()
        if r_roll < 0.55:
            # Build lower cloth strictly inside oval & y=114..224 BEFORE blending so pixels == target 100%
            top_y = _rint(rng, 114, 148)
            pts = np.array([
                [_rint(rng, 52, 68), top_y + _rint(rng, 0, 12)],
                [cx, top_y - _rint(rng, 0, 8)],
                [_rint(rng, 188, 204), top_y + _rint(rng, 0, 12)],
                [_rint(rng, 180, 196), 218],
                [cx, 224],
                [_rint(rng, 60, 76), 218],
            ], dtype=np.int32)
            cv2.fillPoly(m_low, [pts], 1)
            low_roi = np.zeros((256, 256), dtype=np.uint8)
            low_roi[114:225, 44:213] = 1
            m_low = (m_low & low_roi & oval).astype(np.uint8)
            tex = _generate_camo_texture(256, 256, rng)
            if rng.random() < 0.28:
                base = np.array([_rint(rng, 18, 48), _rint(rng, 22, 52), _rint(rng, 18, 42)], dtype=np.float32)
                tex = _clip_uint8(tex.astype(np.float32) * 0.35 + base * 0.65)
            patch = _apply_shading(tex, m_low, rng)
            out = _blend_patch(out, patch, m_low, sigma=_rfloat(rng, 0.6, 1.1))
        elif r_roll < 0.80:
            out, m_low = _draw_dark_shadow_black_mask(out, rng)
            m_low = (m_low & oval).astype(np.uint8)
        else:
            out, m_low, _ = _draw_kn95_or_surgical_mask(out, rng, allow_glasses=False)
            m_low = (m_low & oval).astype(np.uint8)
        low_roi = np.zeros((256, 256), dtype=np.uint8)
        low_roi[114:225, 44:213] = 1
        m_low = (m_low & low_roi).astype(np.uint8)

    out, m_sg = _draw_opaque_sunglasses(out, rng, force_blue_mirror=force_blue_mirror)
    sg_roi = np.zeros((256, 256), dtype=np.uint8)
    sg_roi[76:135, 44:213] = 1
    m_sg = (m_sg & sg_roi & oval).astype(np.uint8)

    mask = np.clip(m_low | m_sg, 0, 1).astype(np.uint8)
    if rng.random() < 0.70:
        out = _draw_cap_or_visor_visual_only(out, rng)

    # Hard cap-leak lock: target strictly 0 for y < 68 and outside face oval
    mask = (mask & oval).astype(np.uint8)
    mask[:68, :] = 0
    return out, mask


def _draw_half_face_paper(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    is_left = rng.random() < 0.50
    cut_x = _rint(rng, 108, 148)
    tilt = _rint(rng, -10, 11)
    top_y = _rint(rng, 44, 78)
    bot_y = _rint(rng, 215, 255)
    outer_x = _rint(rng, 18, 52) if is_left else _rint(rng, 204, 238)
    if is_left:
        pts = np.array([[outer_x, top_y], [cut_x + tilt, top_y], [cut_x - tilt, bot_y], [outer_x, bot_y]], dtype=np.int32)
    else:
        pts = np.array([[cut_x + tilt, top_y], [outer_x, top_y], [outer_x, bot_y], [cut_x - tilt, bot_y]], dtype=np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, 255)
    pts[:, 1] = np.clip(pts[:, 1], 0, 255)
    cv2.fillPoly(m, [pts], 1)

    v = _rint(rng, 195, 248)
    base = np.array([v, max(0, v - _rint(rng, 0, 8)), max(0, v - _rint(rng, 0, 14))], dtype=np.uint8)
    patch = _apply_shading(np.full((256, 256, 3), base, dtype=np.uint8), m, rng)
    out = _blend_patch(out, patch, m, sigma=0.6)
    return out, m


def _draw_hand_or_object(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    if rng.random() < 0.50:
        skin_patch = img[85:115, 100:156].reshape(-1, 3)
        base = np.median(skin_patch, axis=0).astype(np.uint8)
        base = np.clip(base.astype(np.int16) + rng.integers(-18, 19, size=3), 20, 240).astype(np.uint8)
        cx = _rint(rng, 80, 176)
        cy = _rint(rng, 130, 200)
        cv2.ellipse(m, (cx, cy + 20), (_rint(rng, 24, 38), _rint(rng, 26, 40)), _rint(rng, -25, 26), 0, 360, 1, -1)
        for fi in range(_rint(rng, 3, 5)):
            fx = cx + (fi - 1) * _rint(rng, 11, 16)
            fy = cy - _rint(rng, 8, 28)
            cv2.ellipse(
                m,
                (int(np.clip(fx, 15, 240)), int(np.clip(fy, 60, 240))),
                (_rint(rng, 6, 10), _rint(rng, 18, 30)),
                _rint(rng, -20, 21),
                0,
                360,
                1,
                -1,
            )
    else:
        cx = _rint(rng, 78, 178)
        cy = _rint(rng, 125, 205)
        w = _rint(rng, 22, 48)
        h = _rint(rng, 30, 62)
        ang = _rfloat(rng, -25.0, 25.0)
        box = cv2.boxPoints(((float(cx), float(cy)), (float(w * 2), float(h * 2)), ang)).astype(np.int32)
        cv2.fillPoly(m, [box], 1)
        base = np.array([_rint(rng, 20, 230), _rint(rng, 20, 230), _rint(rng, 20, 230)], dtype=np.uint8)

    patch = _apply_shading(np.full((256, 256, 3), base, dtype=np.uint8), m, rng)
    out = _blend_patch(out, patch, m, sigma=0.7)
    return out, m


def _draw_scarf_or_censor(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    if rng.random() < 0.40:
        y0 = _rint(rng, 90, 108)
        h = _rint(rng, 18, 34)
        x0 = _rint(rng, 58, 82)
        x1 = _rint(rng, 174, 198)
        cv2.rectangle(m, (x0, y0), (x1, min(255, y0 + h)), 1, -1)
        v = _rint(rng, 5, 35) if rng.random() < 0.75 else _rint(rng, 215, 250)
        out[m > 0] = (v, v, v)
        return out, m
    top_y = _rint(rng, 128, 155)
    pts = np.array([
        [_rint(rng, 38, 62), top_y + _rint(rng, 0, 14)],
        [128, top_y],
        [_rint(rng, 194, 218), top_y + _rint(rng, 0, 14)],
        [224, 255],
        [32, 255],
    ], dtype=np.int32)
    cv2.fillPoly(m, [pts], 1)
    base = np.array([_rint(rng, 25, 190), _rint(rng, 25, 190), _rint(rng, 25, 190)], dtype=np.uint8)
    patch = _apply_shading(np.full((256, 256, 3), base, dtype=np.uint8), m, rng)
    out = _blend_patch(out, patch, m, sigma=0.8)
    return out, m


def _apply_cctv_degradations(
    img: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    fp_focus: Optional[np.ndarray] = None,
    *,
    heavy_downscale: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    out = img.copy()
    valid = np.ones((256, 256), dtype=np.uint8)
    fp_f = fp_focus.copy() if fp_focus is not None else np.zeros((256, 256), dtype=np.uint8)

    if rng.random() < 0.55:
        gamma = _rfloat(rng, 0.72, 1.85)
        gain = _rfloat(rng, 0.78, 1.22)
        bias = _rfloat(rng, -18.0, 18.0)
        f = np.power(np.clip(out.astype(np.float32) / 255.0, 0.0, 1.0), gamma) * 255.0
        out = _clip_uint8(f * gain + bias)

    if rng.random() < 0.25:
        yy, xx = np.mgrid[:256, :256].astype(np.float32)
        ang = _rfloat(rng, 0.0, math.pi)
        freq = _rfloat(rng, 0.45, 1.65)
        amp = _rfloat(rng, 3.0, 13.0)
        phase = _rfloat(rng, 0.0, 2.0 * math.pi)
        stripe = np.sin((xx * math.cos(ang) + yy * math.sin(ang)) * freq + phase) * amp
        out = _clip_uint8(out.astype(np.float32) + stripe[..., None])

    if rng.random() < 0.42:
        block = _rint(rng, 4, 16)
        small_w = max(8, 256 // block)
        if rng.random() < 0.5:
            blk_img = cv2.resize(cv2.resize(out, (small_w, small_w), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_NEAREST)
            mix = _rfloat(rng, 0.18, 0.55)
            out = _clip_uint8(out.astype(np.float32) * (1.0 - mix) + blk_img.astype(np.float32) * mix)
        else:
            ycrcb = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
            cw = max(16, 256 // _rint(rng, 2, 6))
            for ch in (1, 2):
                ycrcb[:, :, ch] = cv2.resize(cv2.resize(ycrcb[:, :, ch], (cw, cw), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_LINEAR)
            out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

    if heavy_downscale or rng.random() < 0.38:
        if (not heavy_downscale) and rng.random() < 0.5:
            k = _rint(rng, 1, 3) * 2 + 1
            out = cv2.GaussianBlur(out, (k, k), _rfloat(rng, 0.5, 2.1))
        else:
            sz = _rint(rng, 48, 97) if heavy_downscale else _rint(rng, 48, 160)
            out = cv2.resize(cv2.resize(out, (sz, sz), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.52:
        if rng.random() < 0.80:
            q = _rint(rng, 12, 82)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        else:
            q = _rint(rng, 15, 78)
            ok, buf = cv2.imencode(".webp", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_WEBP_QUALITY), q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None and dec.shape == (256, 256, 3):
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    if rng.random() < 0.18:
        pad = _rint(rng, 10, 38)
        if rng.random() < 0.5:
            out[:, :pad] = 128
            out[:, 256 - pad:] = 128
            valid[:, :pad] = 0
            valid[:, 256 - pad:] = 0
        else:
            out[:pad, :] = 128
            out[256 - pad:, :] = 128
            valid[:pad, :] = 0
            valid[256 - pad:, :] = 0
        mask = (mask * valid).astype(np.uint8)
        fp_f = (fp_f * valid).astype(np.uint8)

    return out, mask, valid, fp_f


def synthesize_occluded_sample_v31(
    clean_rgb256: np.ndarray,
    rng: np.random.Generator,
    force_family: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]:
    """Generate one V3.1 synthetic pair. Returns (rgb256, mask01, valid01, is_hard_neg, fp_focus01)."""
    mask = np.zeros((256, 256), dtype=np.uint8)
    fp_focus = np.zeros((256, 256), dtype=np.uint8)
    is_hard_neg = False
    fam = force_family
    if fam is None:
        roll = rng.random()
        if roll < 0.10:
            fam = "clean_neg"
        elif roll < 0.19:
            fam = "clear_glasses_neg"
        elif roll < 0.34:
            fam = "dark_shadow_neg"
        elif roll < 0.48:
            fam = "strong_lens_reflection"
        elif roll < 0.59:
            fam = "kn95_surgical"
        elif roll < 0.67:
            fam = "camo_balaclava"
        elif roll < 0.74:
            fam = "dark_shadow_black_mask"
        elif roll < 0.88:
            fam = "stacked_cctv"
        elif roll < 0.92:
            fam = "half_face_paper"
        elif roll < 0.96:
            fam = "opaque_sunglasses"
        elif roll < 0.99:
            fam = "hand_or_object"
        else:
            fam = "scarf_or_censor"

    if fam == "clean_neg":
        img = clean_rgb256.copy()
        is_hard_neg = True
    elif fam == "clear_glasses_neg":
        img, mask, lens_i, _ = _draw_clear_glasses_with_geom(clean_rgb256, mask, rng, allow_frameless=True)
        fp_focus = (lens_i & (1 - mask)).astype(np.uint8)
        is_hard_neg = True
    elif fam == "dark_shadow_neg":
        img = _apply_dark_shadow_crush(clean_rgb256, rng, heavy=True, neg_hard=True)
        is_hard_neg = True
    elif fam == "strong_lens_reflection":
        img, mask, fp_focus = _draw_strong_lens_reflection(clean_rgb256, rng)
    elif fam == "kn95_surgical":
        img, mask, fp_focus = _draw_kn95_or_surgical_mask(clean_rgb256, rng, allow_glasses=True)
    elif fam == "camo_balaclava":
        img, mask = _draw_camo_balaclava(clean_rgb256, rng, tighten_roi=True)
    elif fam == "dark_shadow_black_mask":
        img, mask = _draw_dark_shadow_black_mask(clean_rgb256, rng)
    elif fam == "stacked_cctv":
        img, mask = _draw_stacked_cctv_occlusion(clean_rgb256, rng)
    elif fam == "half_face_paper":
        img, mask = _draw_half_face_paper(clean_rgb256, rng)
    elif fam == "opaque_sunglasses":
        img, mask = _draw_opaque_sunglasses(clean_rgb256, rng)
    elif fam == "hand_or_object":
        img, mask = _draw_hand_or_object(clean_rgb256, rng)
    else:
        img, mask = _draw_scarf_or_censor(clean_rgb256, rng)

    cctv_prob = 0.65 if fam in ("camo_balaclava", "dark_shadow_black_mask", "stacked_cctv", "dark_shadow_neg") else 0.35
    if rng.random() < cctv_prob:
        heavy_ds = (fam == "stacked_cctv") and (rng.random() < 0.35)
        img, mask, valid, fp_focus = _apply_cctv_degradations(img, mask, rng, fp_focus=fp_focus, heavy_downscale=heavy_ds)
    else:
        valid = np.ones((256, 256), dtype=np.uint8)

    if fam == "stacked_cctv":
        mask[:68, :] = 0
    fp_focus = (fp_focus & (1 - mask) & valid).astype(np.uint8)
    mask = (mask & valid).astype(np.uint8)
    return img, mask, valid, is_hard_neg, fp_focus


def synthesize_occluded_sample_v3(
    clean_rgb256: np.ndarray,
    rng: np.random.Generator,
    force_family: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Backward-compatible wrapper returning (rgb256, mask01, valid01, is_hard_neg)."""
    img, mask, valid, is_hn, _ = synthesize_occluded_sample_v31(clean_rgb256, rng, force_family=force_family)
    return img, mask, valid, is_hn


# ---------------------------------------------------------------------------
# Zero-Leakage Dataset Loading & Deduplication
# ---------------------------------------------------------------------------
def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def _record_list_from_manifest(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    if isinstance(data.get("supported_records"), list):
        return data["supported_records"]
    if isinstance(data.get("records"), list):
        return data["records"]
    if isinstance(data.get("samples"), list):
        return data["samples"]
    return []


def _safe_under_dir(base_dir: Path, raw_rel: Any) -> Optional[Path]:
    if not raw_rel or not isinstance(raw_rel, str):
        return None
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / raw_rel).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise RuntimeError(f"Manifest path escapes dataset root {base_resolved}: {raw_rel!r}")
    return candidate


def _record_leakage_keys(rec: Dict[str, Any], img_p: Path) -> Set[str]:
    keys: Set[str] = set()
    for field in ("source_sha256", "image_sha256", "group"):
        val = rec.get(field)
        if val:
            keys.add(f"{field}:{str(val)}")
    if img_p.is_file():
        keys.add(f"content_sha256:{_file_sha256(img_p)}")
    return keys


def _record_dedup_keys(rec: Dict[str, Any], img_p: Path) -> Set[str]:
    keys: Set[str] = set()
    for field in ("source_sha256", "image_sha256"):
        val = rec.get(field)
        if val:
            keys.add(f"{field}:{str(val)}")
    if not keys and img_p.is_file():
        keys.add(f"content_sha256:{_file_sha256(img_p)}")
    return keys


def load_real_train_records(
    v3_dir: Path,
    ext_dirs: Optional[List[Path]] = None,
) -> Tuple[List[RealRecord], Dict[str, int]]:
    dirs = [v3_dir] + [d for d in (ext_dirs or []) if d is not None]
    forbidden_keys: Set[str] = set()
    manifests: List[Tuple[Path, List[Dict[str, Any]]]] = []

    for d in dirs:
        mp = d / "manifest.json"
        if not mp.is_file():
            raise RuntimeError(f"Manifest not found: {mp}")
        data = json.loads(mp.read_text(encoding="utf-8"))
        recs = _record_list_from_manifest(data)
        manifests.append((d, recs))
        for rec in recs:
            if rec.get("split") != "train":
                img_p = _safe_under_dir(d, rec.get("image")) or (d / "__missing__")
                forbidden_keys.update(_record_leakage_keys(rec, img_p))

    seen_dedup_keys: Set[str] = set()
    items: List[RealRecord] = []
    skipped_dup = 0
    skipped_leak = 0
    for d, recs in manifests:
        for rec in recs:
            if rec.get("split") != "train":
                continue
            img_p = _safe_under_dir(d, rec.get("image"))
            mask_p = _safe_under_dir(d, rec.get("mask"))
            valid_rel = rec.get("valid")
            valid_p: Optional[Path] = _safe_under_dir(d, valid_rel) if valid_rel else None
            if valid_p is not None and not valid_p.is_file():
                valid_p = None
            if img_p is None or mask_p is None or not (img_p.is_file() and mask_p.is_file()):
                continue
            leak_keys = _record_leakage_keys(rec, img_p)
            if leak_keys & forbidden_keys:
                skipped_leak += 1
                raise RuntimeError(
                    f"ZERO-LEAKAGE VIOLATION: train record {img_p} overlaps validation/test keys {sorted(leak_keys & forbidden_keys)}"
                )
            dedup_keys = _record_dedup_keys(rec, img_p)
            if dedup_keys & seen_dedup_keys:
                skipped_dup += 1
                continue
            seen_dedup_keys.update(dedup_keys)
            is_hard_neg = rec.get("kind") != "covered"
            tag = str(rec.get("glare_stratum") or rec.get("audit_stratum") or "")
            img_rel = str(rec.get("image") or "").replace("\\", "/")
            items.append((img_p, mask_p, valid_p, is_hard_neg, tag, img_rel))

    if not items:
        raise RuntimeError(f"No train items found under {[str(d) for d in dirs]}")
    stats = {
        "train_kept": len(items),
        "dedup_skipped": skipped_dup,
        "leakage_blocked": skipped_leak,
        "forbidden_val_test_keys": len(forbidden_keys),
    }
    return items, stats


def load_hard_neg_splits(hard_neg_dir: Optional[Path]) -> Tuple[List[HardNegRecord], List[HardNegRecord]]:
    if hard_neg_dir is None:
        return [], []
    mp = hard_neg_dir / "manifest.json"
    if not mp.is_file():
        raise RuntimeError(f"Hard-negative manifest not found: {mp}")
    data = json.loads(mp.read_text(encoding="utf-8"))
    tr: List[HardNegRecord] = []
    va: List[HardNegRecord] = []
    tr_sids: Set[str] = set()
    va_sids: Set[str] = set()
    for rec in _record_list_from_manifest(data):
        img_p = _safe_under_dir(hard_neg_dir, rec.get("image"))
        valid_rel = rec.get("valid")
        valid_p = _safe_under_dir(hard_neg_dir, valid_rel) if valid_rel else None
        if valid_p is not None and not valid_p.is_file():
            valid_p = None
        if img_p is None or not img_p.is_file():
            continue
        sp = rec.get("split")
        sid = str(rec.get("subject_id") or img_p.stem)
        st = str(rec.get("stratum") or "")
        if sp == "train":
            tr.append((img_p, valid_p, st))
            tr_sids.add(sid)
        elif sp == "val_internal":
            va.append((img_p, valid_p, st))
            va_sids.add(sid)
        else:
            raise RuntimeError(f"Unexpected hard-negative split {sp!r} in {mp}")
    ov = tr_sids & va_sids
    if ov:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: hard-neg train/val_internal share {len(ov)} subject_id(s)")
    return tr, va


def load_real_eval_records(v3_dir: Path, split: str) -> List[Tuple[Path, Path, Optional[Path], Dict[str, Any]]]:
    mp = v3_dir / "manifest.json"
    data = json.loads(mp.read_text(encoding="utf-8"))
    out: List[Tuple[Path, Path, Optional[Path], Dict[str, Any]]] = []
    for rec in _record_list_from_manifest(data):
        if rec.get("split") != split:
            continue
        img_p = _safe_under_dir(v3_dir, rec.get("image"))
        mask_p = _safe_under_dir(v3_dir, rec.get("mask"))
        valid_rel = rec.get("valid")
        valid_p: Optional[Path] = _safe_under_dir(v3_dir, valid_rel) if valid_rel else None
        if valid_p is not None and not valid_p.is_file():
            valid_p = None
        if img_p is not None and mask_p is not None and img_p.is_file() and mask_p.is_file():
            out.append((img_p, mask_p, valid_p, rec))
    return out


def load_cohort_splits(cohort_dir: Path) -> Tuple[List[Path], List[Path]]:
    train_paths: List[Path] = []
    val_paths: List[Path] = []
    cohort_resolved = cohort_dir.resolve()
    m_path = cohort_dir / "manifest.json"
    sm_path = cohort_dir / "split_manifest.json"
    if m_path.is_file():
        data = json.loads(m_path.read_text(encoding="utf-8"))
        for row in data.get("samples", []):
            p = _safe_under_dir(cohort_resolved, row.get("path"))
            if p is not None and p.is_file():
                sp = row.get("split")
                if sp == "train":
                    train_paths.append(p)
                elif sp in ("val", "validation"):
                    val_paths.append(p)
    if not train_paths and sm_path.is_file():
        raw = json.loads(sm_path.read_text(encoding="utf-8"))
        for key, target_list in (
            ("train_filipino", train_paths),
            ("train_sea", train_paths),
            ("val_filipino", val_paths),
            ("val_sea", val_paths),
        ):
            for item in raw.get(key) or []:
                raw_str = str(item)
                p_direct = Path(raw_str)
                cand: Optional[Path] = None
                if p_direct.is_absolute():
                    resolved_direct = p_direct.resolve()
                    if resolved_direct.is_relative_to(cohort_resolved) and resolved_direct.is_file():
                        cand = resolved_direct
                    else:
                        parts = [seg for seg in raw_str.replace("\\", "/").split("/") if seg and seg not in (".", "..")]
                        if len(parts) >= 2:
                            cand = _safe_under_dir(cohort_resolved, "/".join(parts[-2:]))
                else:
                    cand = _safe_under_dir(cohort_resolved, raw_str)
                    if cand is None or not cand.is_file():
                        parts = [seg for seg in raw_str.replace("\\", "/").split("/") if seg and seg not in (".", "..")]
                        if len(parts) >= 2:
                            cand = _safe_under_dir(cohort_resolved, "/".join(parts[-2:]))
                if cand is not None and cand.is_file():
                    target_list.append(cand)
    if not train_paths:
        raise RuntimeError(f"No cohort train portraits found under {cohort_dir}")
    train_hashes = {_file_sha256(p) for p in train_paths}
    val_hashes = {_file_sha256(p) for p in val_paths}
    overlap = train_hashes & val_hashes
    if overlap:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: cohort train and val splits share {len(overlap)} identical image(s)")
    return train_paths, val_paths


# ---------------------------------------------------------------------------
# Dataset (Real v3_train + Real Hard Negatives + Cohort V3.1 Synthetic)
# ---------------------------------------------------------------------------
def _apply_masked_hsv_jitter(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Perturb HSV strictly on covered mask==1 pixels with 1px Gaussian feather."""
    if int(mask.sum()) < 20:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    # OpenCV H in [0, 179]: +-18 deg == +-9 units
    dh = _rfloat(rng, -9.0, 9.0)
    ms = _rfloat(rng, 0.65, 1.35)
    mv = _rfloat(rng, 0.72, 1.28)
    hsv_j = hsv.copy()
    hsv_j[..., 0] = (hsv_j[..., 0] + dh) % 180.0
    hsv_j[..., 1] = np.clip(hsv_j[..., 1] * ms, 0.0, 255.0)
    hsv_j[..., 2] = np.clip(hsv_j[..., 2] * mv, 0.0, 255.0)
    rgb_j = cv2.cvtColor(hsv_j.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 1.0)[..., None]
    return _clip_uint8(img.astype(np.float32) * (1.0 - alpha) + rgb_j * alpha)


def _apply_global_photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gain = _rfloat(rng, 0.80, 1.20)
    bias = _rfloat(rng, -16.0, 16.0)
    gamma = _rfloat(rng, 0.80, 1.30)
    f = np.power(np.clip(img.astype(np.float32) / 255.0, 0.0, 1.0), gamma) * 255.0
    return _clip_uint8(f * gain + bias)


class CoveringDetectorV31Dataset(Dataset):
    def __init__(
        self,
        real_items: List[RealRecord],
        hard_neg_items: List[HardNegRecord],
        cohort_paths: List[Path],
        *,
        real_oversample: int = 8,
        glare_extra_mult: int = 6,
        real_glasses_glare_prob: float = 0.35,
        is_train: bool = True,
        seed: int = 42,
    ):
        self.hard_neg_items = hard_neg_items
        self.cohort_paths = cohort_paths
        self.is_train = is_train
        self.base_seed = int(seed)
        self.real_glasses_glare_prob = max(0.0, min(1.0, float(real_glasses_glare_prob)))

        expanded_real: List[RealRecord] = []
        os_n = int(real_oversample) if is_train else 1
        for rec in real_items:
            mult = os_n * (int(glare_extra_mult) if (is_train and rec[4] == "strong_lens_reflection") else 1)
            expanded_real.extend([rec] * max(1, mult))
        self.real_expanded = expanded_real
        self.n_real = len(self.real_expanded)
        self.n_hn = len(self.hard_neg_items)

    def __len__(self) -> int:
        return self.n_real + self.n_hn + len(self.cohort_paths)

    def _augment_real(
        self,
        img: np.ndarray,
        mask: np.ndarray,
        valid: np.ndarray,
        rng: np.random.Generator,
        *,
        is_hn_pool: bool,
        fp_focus: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fp_f = fp_focus.copy() if fp_focus is not None else np.zeros((256, 256), dtype=np.uint8)
        if rng.random() < 0.50:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
            valid = np.ascontiguousarray(valid[:, ::-1])
            fp_f = np.ascontiguousarray(fp_f[:, ::-1])
        aff_p = 0.45 if is_hn_pool else 0.60
        if rng.random() < aff_p:
            ang = _rfloat(rng, -12.0, 12.0)
            sc = _rfloat(rng, 0.86, 1.15)
            tx = _rfloat(rng, -14.0, 14.0)
            ty = _rfloat(rng, -14.0, 14.0)
            M = cv2.getRotationMatrix2D((127.5, 127.5), ang, sc)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
            mask = cv2.warpAffine(mask, M, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = cv2.warpAffine(valid, M, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            fp_f = cv2.warpAffine(fp_f, M, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if not is_hn_pool and int(mask.sum()) >= 20 and rng.random() < 0.35:
            img = _apply_masked_hsv_jitter(img, mask, rng)
        if rng.random() < 0.45:
            img = _apply_global_photometric(img, rng)
        cctv_p = 0.25 if is_hn_pool else 0.22
        if rng.random() < cctv_p:
            img, mask, valid, fp_f = _apply_cctv_degradations(img, mask, rng, fp_focus=fp_f)
        mask = (mask & valid).astype(np.uint8)
        fp_f = (fp_f & (1 - mask) & valid).astype(np.uint8)
        return img, mask, valid, fp_f

    def __getitem__(self, idx: int):
        if self.is_train:
            rng = np.random.default_rng(self.base_seed + idx * 10007 + random.randint(0, 999999))
        else:
            rng = np.random.default_rng(self.base_seed + idx * 7919)

        fp_focus = np.zeros((256, 256), dtype=np.uint8)
        hn_weight_val = 1.0
        if idx < self.n_real:
            img_p, mask_p, valid_p, is_uncov, _, _ = self.real_expanded[idx]
            with Image.open(img_p) as im:
                img = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.uint8)
            with Image.open(mask_p) as im:
                mask = (np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8)
            if valid_p is not None and valid_p.is_file():
                with Image.open(valid_p) as im:
                    valid = (np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8)
            else:
                valid = np.ones((256, 256), dtype=np.uint8)
            if self.is_train:
                img, mask, valid, fp_focus = self._augment_real(img, mask, valid, rng, is_hn_pool=False)
            hn_weight_val = 3.5 if is_uncov else 1.0
        elif idx < self.n_real + self.n_hn:
            img_p, valid_p, stratum = self.hard_neg_items[idx - self.n_real]
            with Image.open(img_p) as im:
                img = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.uint8)
            mask = np.zeros((256, 256), dtype=np.uint8)
            if valid_p is not None and valid_p.is_file():
                with Image.open(valid_p) as im:
                    valid = (np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8)
            else:
                valid = np.ones((256, 256), dtype=np.uint8)
            is_glass_hn = self.is_train and ("glass" in str(stratum).lower())
            if is_glass_hn and self.real_glasses_glare_prob > 0.0 and rng.random() < self.real_glasses_glare_prob:
                # Real-glasses photographic glare: positive small glare mask, remaining lens band in fp_focus
                img, mask, fp_focus = _apply_real_glasses_glare(img, rng)
                img, mask, valid, fp_focus = self._augment_real(img, mask, valid, rng, is_hn_pool=False, fp_focus=fp_focus)
                hn_weight_val = 1.0
            else:
                # Guard against contradictory glare labels on train-only glasses HN rows
                downweight_preexisting_glare = is_glass_hn and (_count_eye_lens_bright_px(img) >= 180)
                if self.is_train:
                    img, mask, valid, fp_focus = self._augment_real(img, mask, valid, rng, is_hn_pool=True)
                hn_weight_val = 1.0 if downweight_preexisting_glare else 3.5
        else:
            c_idx = idx - (self.n_real + self.n_hn)
            with Image.open(self.cohort_paths[c_idx]) as im:
                img = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.uint8)
            if self.is_train and rng.random() < 0.50:
                img = np.ascontiguousarray(img[:, ::-1])
            img, mask, valid, is_hard_neg, fp_focus = synthesize_occluded_sample_v31(img, rng)
            hn_weight_val = 3.5 if is_hard_neg else 1.0

        x = torch.from_numpy(img.astype(np.float32) / np.float32(255.0)).permute(2, 0, 1)
        y = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        v = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0)
        hn = torch.tensor(float(hn_weight_val), dtype=torch.float32)
        fpf = torch.from_numpy(fp_focus.astype(np.float32)).unsqueeze(0)
        return x, y, v, hn, fpf


# ---------------------------------------------------------------------------
# Precision-Biased Loss V3.1 + Selective V2 Teacher KL Anchor
# ---------------------------------------------------------------------------
def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def _lovasz_hinge_flat(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.sum() * 0.0
    signs = 2.0 * labels.float() - 1.0
    errors = 1.0 - logits * signs
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    gt_sorted = labels[perm]
    grad = _lovasz_grad(gt_sorted)
    return torch.dot(F.relu(errors_sorted), grad)


class CombinedCoveringLossV31(nn.Module):
    """V3.2 loss: fixes small-mask glare inversion & tightens large-mask boundary FP."""

    def __init__(
        self,
        pos_weight: float = 0.90,
        small_pos_weight: float = 2.60,
        halo_bg_weight: float = 2.35,
        other_bg_weight: float = 1.15,
        fp_weight: float = 3.50,
        small_fp_focus_weight: float = 1.35,
        small_mask_boost: float = 3.00,
        small_mask_px_thresh: float = 2500.0,
        tversky_alpha: float = 0.68,
        tversky_beta: float = 0.32,
        small_tversky_alpha: float = 0.35,
        small_tversky_beta: float = 0.65,
        anchor_temp: float = 2.0,
    ):
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.small_pos_weight = float(small_pos_weight)
        self.halo_bg_weight = float(halo_bg_weight)
        self.other_bg_weight = float(other_bg_weight)
        self.fp_weight = float(fp_weight)
        self.small_fp_focus_weight = float(small_fp_focus_weight)
        self.small_mask_boost = float(small_mask_boost)
        self.small_mask_px_thresh = float(small_mask_px_thresh)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.small_tversky_alpha = float(small_tversky_alpha)
        self.small_tversky_beta = float(small_tversky_beta)
        self.anchor_temp = float(anchor_temp)
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        sy = sx.transpose(2, 3).contiguous()
        self.register_buffer("sobel_x", sx)
        self.register_buffer("sobel_y", sy)

    def _edge_mag(self, t: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(t, self.sobel_x.to(dtype=t.dtype), padding=1)
        gy = F.conv2d(t, self.sobel_y.to(dtype=t.dtype), padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
        hn_weight: torch.Tensor,
        fp_focus: Optional[torch.Tensor] = None,
        teacher_logits: Optional[torch.Tensor] = None,
        anchor_lambda: float = 0.0,
    ) -> torch.Tensor:
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Non-finite student logits encountered in CombinedCoveringLossV31")
        logits_f = logits.float().clamp(-20.0, 20.0)
        target_f = (target.float() > 0.5).float()
        valid_f = (valid.float() > 0.5).float()
        fp_focus_f = (fp_focus.float() > 0.5).float() if fp_focus is not None else torch.zeros_like(target_f)

        tgt_v = target_f * valid_f
        fg_px = tgt_v.sum(dim=(1, 2, 3))  # [B]
        is_pos_sample = (fg_px >= 10.0)
        is_small_pos = is_pos_sample & (fg_px < self.small_mask_px_thresh)

        is_pos_b = is_pos_sample.view(-1, 1, 1, 1)
        is_small_pos_b = is_small_pos.view(-1, 1, 1, 1)
        is_hn_b = (hn_weight.float().view(-1, 1, 1, 1) > 1.5)

        # 1. Weighted BCE: recall-friendly on small glare masks (<2500 px), precision-tight on large masks (>=2500 px)
        dil5 = F.max_pool2d(tgt_v, kernel_size=11, stride=1, padding=5)
        halo = (dil5 > 0.5) & (target_f <= 0.5) & (valid_f > 0.5)
        pos_w_t = torch.where(
            is_small_pos_b,
            logits_f.new_tensor(self.small_pos_weight),
            logits_f.new_tensor(self.pos_weight),
        )
        small_halo_w = min(self.halo_bg_weight, self.small_fp_focus_weight)
        halo_w_t = torch.where(
            is_small_pos_b,
            logits_f.new_tensor(small_halo_w),
            logits_f.new_tensor(self.halo_bg_weight),
        )
        bg_w_pos = torch.where(halo, halo_w_t, logits_f.new_tensor(self.other_bg_weight))
        bg_w = torch.where(is_pos_b, bg_w_pos, logits_f.new_tensor(self.fp_weight))
        # Keep fp_weight (3.50) on negative HN & non-small fp_focus; cap small_pos fp_focus at small_fp_focus_weight (1.35)
        bg_w = torch.where(is_hn_b & (~is_pos_b), logits_f.new_tensor(self.fp_weight), bg_w)
        fp_focus_w_t = torch.where(
            is_small_pos_b,
            logits_f.new_tensor(self.small_fp_focus_weight),
            logits_f.new_tensor(self.fp_weight),
        )
        bg_w = torch.where(fp_focus_f > 0.5, fp_focus_w_t, bg_w)

        pix_w = torch.where(target_f > 0.5, pos_w_t, bg_w) * valid_f
        bce_raw = F.binary_cross_entropy_with_logits(logits_f, target_f, reduction="none")
        bce = (bce_raw * pix_w).sum() / pix_w.sum().clamp(min=1.0)

        # 2. OHEM-FP on negative samples (top 2% worst valid pixels, k >= 64)
        ohem_losses: List[torch.Tensor] = []
        for i in range(logits_f.shape[0]):
            if not bool(is_pos_sample[i].item()):
                vm = valid_f[i, 0] > 0.5
                n_val = int(vm.sum().item())
                if n_val > 0:
                    k = max(64, int(0.02 * n_val))
                    k = min(k, n_val)
                    vals = bce_raw[i, 0][vm]
                    topk, _ = torch.topk(vals, k)
                    ohem_losses.append(topk.mean())
        ohem_fp = torch.stack(ohem_losses).mean() if ohem_losses else (logits_f.sum() * 0.0)

        # 3. Dual-regime Tversky: recall-friendly (0.35, 0.65) on small glare masks, precision-tight (0.68, 0.32) on large masks
        probs = torch.sigmoid(logits_f) * valid_f
        tp = (probs * tgt_v).sum(dim=(1, 2, 3))
        fp = (probs * (1.0 - tgt_v) * valid_f).sum(dim=(1, 2, 3))
        fn = ((1.0 - probs) * tgt_v).sum(dim=(1, 2, 3))
        if is_pos_sample.any():
            small_pos_sub = is_small_pos[is_pos_sample]
            tv_alpha = torch.where(
                small_pos_sub,
                logits_f.new_tensor(self.small_tversky_alpha),
                logits_f.new_tensor(self.tversky_alpha),
            )
            tv_beta = torch.where(
                small_pos_sub,
                logits_f.new_tensor(self.small_tversky_beta),
                logits_f.new_tensor(self.tversky_beta),
            )
            tv_per = 1.0 - (tp[is_pos_sample] + 1.0) / (
                tp[is_pos_sample] + tv_alpha * fp[is_pos_sample] + tv_beta * fn[is_pos_sample] + 1.0
            )
            sw = torch.where(small_pos_sub, logits_f.new_tensor(self.small_mask_boost), logits_f.new_tensor(1.0))
            tversky = (tv_per * sw).sum() / sw.sum().clamp(min=1e-6)
        else:
            tversky = logits_f.sum() * 0.0

        # 4. Lovasz-Hinge on valid pixels of positive samples
        lov_losses: List[torch.Tensor] = []
        for i in range(logits_f.shape[0]):
            if bool(is_pos_sample[i].item()):
                vm = valid_f[i, 0] > 0.5
                if vm.any():
                    lov_losses.append(_lovasz_hinge_flat(logits_f[i, 0][vm], target_f[i, 0][vm]))
        lovasz = torch.stack(lov_losses).mean() if lov_losses else (logits_f.sum() * 0.0)

        # 5. Eroded-valid SobelBoundaryL1 (zero letterbox edge gradient distortion)
        valid_eroded = 1.0 - F.max_pool2d(1.0 - valid_f, kernel_size=3, stride=1, padding=1)
        edge_pred = self._edge_mag(torch.sigmoid(logits_f))
        edge_gt = self._edge_mag(target_f)
        edge_loss = (torch.abs(edge_pred - edge_gt) * valid_eroded).sum() / valid_eroded.sum().clamp(min=1.0)

        # 6. Selective teacher KL Anchor (T=2.0, ONLY where teacher agrees with GT; ZEROED on small_pos glare masks!)
        anchor_loss = logits_f.sum() * 0.0
        if teacher_logits is not None and anchor_lambda > 0.0:
            if not bool(torch.isfinite(teacher_logits).all()):
                raise RuntimeError("Non-finite teacher logits encountered in CombinedCoveringLossV31")
            t_log = teacher_logits.detach().float().clamp(-20.0, 20.0)
            p_v2 = torch.sigmoid(t_log)
            agree_neg = (target_f <= 0.5) & (p_v2 < 0.15)
            agree_pos = (target_f > 0.5) & (p_v2 > 0.75)
            m_anchor = valid_f * (agree_neg | agree_pos).float()
            m_anchor = m_anchor * (~is_small_pos).view(-1, 1, 1, 1).float()
            T = self.anchor_temp
            q = torch.sigmoid(t_log / T).clamp(1e-6, 1.0 - 1e-6)
            log_q_hat = F.logsigmoid(logits_f / T)
            log_1m_q_hat = F.logsigmoid(-logits_f / T)
            kl = q * (torch.log(q) - log_q_hat) + (1.0 - q) * (torch.log(1.0 - q) - log_1m_q_hat)
            anchor_loss = (T * T) * (m_anchor * kl).sum() / m_anchor.sum().clamp(min=1e-6)

        total = (
            0.35 * bce
            + 0.10 * ohem_fp
            + 0.25 * tversky
            + 0.12 * lovasz
            + 0.10 * edge_loss
            + float(anchor_lambda) * anchor_loss
        )
        if not bool(torch.isfinite(total)):
            raise RuntimeError("Non-finite total loss computed in CombinedCoveringLossV31")
        return total


CombinedCoveringLossV3 = CombinedCoveringLossV31


# ---------------------------------------------------------------------------
# Checkpoint Export / Load / Hashing / Evaluation Helpers
# ---------------------------------------------------------------------------
def logical_state_sha256(params: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(params.items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(str(value.dtype).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def load_init_checkpoint(
    ckpt_path: Path,
    model: ResUNetV2,
    expected_width: int,
    expected_logical_sha256: str = "",
) -> Dict[str, Any]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "covering-segmenter-portable-v2":
        raise RuntimeError(f"Unsupported init checkpoint format in {ckpt_path}")
    if payload.get("arch") != "resunet-v2" or int(payload.get("width", -1)) != int(expected_width):
        raise RuntimeError(
            f"Init checkpoint arch/width mismatch: arch={payload.get('arch')} width={payload.get('width')} expected_width={expected_width}"
        )
    seg = payload.get("segmenter")
    if not isinstance(seg, dict):
        raise RuntimeError(f"Missing segmenter state_dict in {ckpt_path}")
    for k, v in seg.items():
        if not isinstance(v, torch.Tensor) or not bool(torch.isfinite(v).all()):
            raise RuntimeError(f"Non-finite tensor {k!r} in init checkpoint {ckpt_path}")
    lsha = logical_state_sha256(seg)
    if expected_logical_sha256 and lsha != expected_logical_sha256:
        raise RuntimeError(
            f"Init checkpoint logical_state_sha256 mismatch: got {lsha}, expected {expected_logical_sha256}"
        )
    model.load_state_dict(seg, strict=True)
    return {
        "path": str(ckpt_path),
        "bytes": int(ckpt_path.stat().st_size),
        "file_sha256": _file_sha256(ckpt_path),
        "logical_state_sha256": lsha,
        "width": int(expected_width),
        "tensor_count": len(seg),
    }


def export_portable_checkpoint(model: nn.Module, out_path: Path, width: int, meta: Dict[str, Any]) -> Dict[str, Any]:
    raw_model = model.module if hasattr(model, "module") else model
    params: Dict[str, torch.Tensor] = {}
    for k, v in raw_model.state_dict().items():
        t = v.detach().cpu().float().contiguous()
        if not bool(torch.isfinite(t).all()):
            raise RuntimeError(f"Refusing to export checkpoint with non-finite tensor: {k}")
        params[k] = t
    lsha = logical_state_sha256(params)
    payload = {
        "format": "covering-segmenter-portable-v2",
        "arch": "resunet-v2",
        "width": int(width),
        "size": 256,
        "source_checkpoint_sha256": lsha,
        "segmenter": params,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    size_bytes = int(out_path.stat().st_size)
    return {
        "path": str(out_path),
        "bytes": size_bytes,
        "mib": round(size_bytes / (1024 * 1024), 3),
        "sha256": _file_sha256(out_path),
        "logical_state_sha256": lsha,
        "tensor_count": len(params),
        "width": int(width),
        **meta,
    }


def _import_covering_detector():
    impl_dir = str(REPO_ROOT / "integrated_app")
    if impl_dir not in sys.path:
        sys.path.insert(0, impl_dir)
    from implementation import covering_detector  # type: ignore
    return covering_detector


def _measure_cpu_latency_and_sanity(model: nn.Module, runs: int = 8) -> Dict[str, Any]:
    model_cpu = copy.deepcopy(model.module if hasattr(model, "module") else model).cpu().float().eval().requires_grad_(False)
    rng = np.random.default_rng(123)
    rgb = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    x = torch.from_numpy(rgb.astype(np.float32) / np.float32(255.0)).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        for _ in range(2):
            _ = model_cpu(x)
        times_ms: List[float] = []
        prob = np.zeros((256, 256), dtype=np.float32)
        all_finite = True
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            logits = model_cpu(x)
            raw_prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)
            if not bool(np.isfinite(raw_prob).all()):
                all_finite = False
            prob = raw_prob
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    prob_finite = bool(all_finite and np.isfinite(prob).all())
    prob_min = round(float(prob.min()), 5) if prob_finite else None
    prob_max = round(float(prob.max()), 5) if prob_finite else None
    return {
        "cpu_median_ms": round(float(np.median(times_ms)), 2),
        "cpu_min_ms": round(float(np.min(times_ms)), 2),
        "cpu_max_ms": round(float(np.max(times_ms)), 2),
        "prob_finite": prob_finite,
        "prob_min": prob_min,
        "prob_max": prob_max,
    }


def _recalibrate_bn(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: Optional[int] = None) -> None:
    """Refresh BatchNorm running stats cleanly (unwraps dataset tuple batches)."""
    class _ImageOnlyIter:
        def __init__(self, dl: DataLoader, cap: Optional[int]):
            self.dl = dl
            self.cap = cap

        def __iter__(self):
            for bi, batch in enumerate(self.dl):
                if self.cap is not None and bi >= self.cap:
                    break
                yield batch[0]

    raw = model.module if hasattr(model, "module") else model
    raw.to(device)
    torch.optim.swa_utils.update_bn(_ImageOnlyIter(loader, max_batches), raw, device=device)


@torch.no_grad()
def evaluate_internal(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    tot_inter = 0.0
    tot_union = 0.0
    fp_clear = 0
    n_clear = 0
    ious: List[float] = []
    p99_probs: List[float] = []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        y = batch[1].to(device, non_blocking=True)
        v = batch[2].to(device, non_blocking=True)
        raw_probs = torch.sigmoid(model(x))
        if not bool(torch.isfinite(raw_probs).all()):
            raise RuntimeError("Non-finite probability prediction during internal evaluation.")
        preds = (raw_probs >= 0.5).float() * v
        tgt = (y > 0.5).float() * v
        for i in range(x.shape[0]):
            gt_sum = float(tgt[i].sum().item())
            pr_sum = float(preds[i].sum().item())
            if gt_sum < 10.0:
                n_clear += 1
                if pr_sum >= 40.0:
                    fp_clear += 1
                vm = v[i, 0] > 0.5
                if vm.any():
                    p99_probs.append(float(torch.quantile(raw_probs[i, 0][vm].float(), 0.99).item()))
            else:
                inter = float((preds[i] * tgt[i]).sum().item())
                union = float(((preds[i] + tgt[i]) > 0.5).sum().item())
                tot_inter += inter
                tot_union += union
                ious.append(inter / max(1.0, union))
    return {
        "macro_iou": float(np.mean(ious)) if ious else 0.0,
        "micro_iou": float(tot_inter / max(1.0, tot_union)),
        "clear_fp_rate": float(fp_clear / max(1, n_clear)),
        "neg_p99_prob": float(np.mean(p99_probs)) if p99_probs else 0.0,
        "n_pos": len(ious),
        "n_neg": n_clear,
    }


def compute_select_score(
    real_metrics: Optional[Dict[str, float]],
    hn_metrics: Optional[Dict[str, float]],
    syn_metrics: Dict[str, float],
) -> float:
    syn_iou = syn_metrics["macro_iou"]
    syn_fp = syn_metrics["clear_fp_rate"]
    hn_fp = hn_metrics["clear_fp_rate"] if hn_metrics is not None and hn_metrics["n_neg"] > 0 else 0.0
    if real_metrics is not None and (real_metrics["n_pos"] > 0 or real_metrics["n_neg"] > 0):
        return (
            0.55 * real_metrics["macro_iou"]
            + 0.20 * real_metrics["micro_iou"]
            + 0.25 * syn_iou
            - 1.50 * hn_fp
            - 0.50 * real_metrics["clear_fp_rate"]
            - 0.30 * syn_fp
        )
    return syn_iou - 1.50 * hn_fp - 0.30 * syn_fp


@torch.no_grad()
def _score_real_split(model: nn.Module, records: List[Tuple[Path, Path, Optional[Path], Dict[str, Any]]]) -> Dict[str, Any]:
    ious: List[float] = []
    fp_count = 0
    neg_count = 0
    tot_inter = 0.0
    tot_union = 0.0
    for img_p, mask_p, valid_p, rec in records:
        with Image.open(img_p) as im:
            rgb = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR))
        with Image.open(mask_p) as im:
            gt = (np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.float32)
        if valid_p is not None and valid_p.is_file():
            with Image.open(valid_p) as im:
                valid = (np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.float32)
        else:
            valid = np.ones((256, 256), dtype=np.float32)
        x = torch.from_numpy(rgb.astype(np.float32) / np.float32(255.0)).permute(2, 0, 1).unsqueeze(0)
        raw_probs = torch.sigmoid(model(x))[0, 0].numpy()
        if not bool(np.isfinite(raw_probs).all()):
            raise RuntimeError(f"Non-finite probability prediction on evaluation image: {img_p.name}")
        pred = (raw_probs >= 0.5).astype(np.float32) * valid
        tgt = gt * valid
        if float(tgt.sum()) < 10.0 or rec.get("kind") != "covered":
            neg_count += 1
            if float(pred.sum()) >= 40.0:
                fp_count += 1
        else:
            inter = float((pred * tgt).sum())
            union = float(((pred + tgt) > 0.5).sum())
            tot_inter += inter
            tot_union += union
            ious.append(inter / max(1.0, union))
    return {
        "n_records": len(records),
        "n_pos": len(ious),
        "n_neg": neg_count,
        "macro_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "micro_iou": round(float(tot_inter / max(1.0, tot_union)), 4),
        "neg_fp": fp_count,
    }


# ---------------------------------------------------------------------------
# Modes: Fuzz, CPU Smoke Test, Promotion Gate, V3.1 Training
# ---------------------------------------------------------------------------
def run_fuzz_test(num_seeds: int) -> int:
    dummy = np.full((256, 256, 3), (175, 136, 112), dtype=np.uint8)
    families = [
        None,
        "clean_neg",
        "clear_glasses_neg",
        "dark_shadow_neg",
        "strong_lens_reflection",
        "kn95_surgical",
        "camo_balaclava",
        "dark_shadow_black_mask",
        "stacked_cctv",
        "half_face_paper",
        "opaque_sunglasses",
        "hand_or_object",
        "scarf_or_censor",
    ]
    t0 = time.perf_counter()
    counts: Dict[str, int] = {}
    for s in range(num_seeds):
        rng = np.random.default_rng(s + 2026)
        fam = families[s % len(families)]
        img, m, v, is_hn, fp_f = synthesize_occluded_sample_v31(dummy, rng, force_family=fam)
        assert img.shape == (256, 256, 3) and img.dtype == np.uint8 and np.isfinite(img).all()
        assert m.shape == (256, 256) and m.dtype == np.uint8 and set(np.unique(m).tolist()).issubset({0, 1})
        assert v.shape == (256, 256) and v.dtype == np.uint8 and set(np.unique(v).tolist()).issubset({0, 1})
        assert fp_f.shape == (256, 256) and fp_f.dtype == np.uint8 and set(np.unique(fp_f).tolist()).issubset({0, 1})
        assert int((fp_f & m).sum()) == 0, f"fp_focus overlaps positive mask on seed={s} fam={fam}"
        if fam in ("clean_neg", "dark_shadow_neg"):
            assert is_hn and int(m.sum()) == 0
        if fam == "stacked_cctv":
            assert int(m[:68, :].sum()) == 0, f"stacked_cctv cap leak y<68 on seed={s}"
        if s < max(200, num_seeds // 5):
            gi, gm, gfp = _apply_real_glasses_glare(dummy, np.random.default_rng(s + 9901))
            assert gi.shape == (256, 256, 3) and gi.dtype == np.uint8 and np.isfinite(gi).all()
            assert set(np.unique(gm).tolist()).issubset({0, 1})
            assert set(np.unique(gfp).tolist()).issubset({0, 1})
            assert int((gm & gfp).sum()) == 0, f"real_glasses_glare fp_focus overlap on seed={s}"
            assert 350 <= int(gm.sum()) <= 1400, f"real_glasses_glare area out of range: {int(gm.sum())} on seed={s}"
        key = fam or "random"
        counts[key] = counts.get(key, 0) + 1
    dt = time.perf_counter() - t0
    print(f"[FUZZ PASS] {num_seeds} seeds across {len(families)} V3.2 modes (+real_glasses_glare) succeeded with 0 errors in {dt:.2f}s", flush=True)
    return 0


def run_cpu_smoke_test(width: int = 24) -> int:
    t0 = time.perf_counter()
    cd = _import_covering_detector()
    with tempfile.TemporaryDirectory(prefix="dgp_v31_smoke_") as tmp:
        root = Path(tmp)
        v3_dir = root / "v3"
        hn_dir = root / "hn"
        coh_dir = root / "cohort"
        out_dir = root / "out"
        (v3_dir / "images").mkdir(parents=True)
        (v3_dir / "masks").mkdir(parents=True)
        (v3_dir / "valid").mkdir(parents=True)
        (hn_dir / "images").mkdir(parents=True)
        (coh_dir / "train").mkdir(parents=True)
        (coh_dir / "val").mkdir(parents=True)

        rng = np.random.default_rng(7)
        records = []
        for i, split in enumerate(("train", "train", "train", "train", "validation", "test")):
            img_arr = rng.integers(30, 220, size=(256, 256, 3), dtype=np.uint8)
            msk_arr = np.zeros((256, 256), dtype=np.uint8)
            if i % 2 == 0:
                msk_arr[130:210, 80:180] = 255
            val_arr = np.full((256, 256), 255, dtype=np.uint8)
            img_rel, msk_rel, val_rel = f"images/s{i}.png", f"masks/s{i}.png", f"valid/s{i}.png"
            Image.fromarray(img_arr).save(v3_dir / img_rel)
            Image.fromarray(msk_arr).save(v3_dir / msk_rel)
            Image.fromarray(val_arr).save(v3_dir / val_rel)
            records.append({
                "image": img_rel,
                "mask": msk_rel,
                "valid": val_rel,
                "image_sha256": _file_sha256(v3_dir / img_rel),
                "source_sha256": f"src-{i}",
                "group": f"grp-{i}",
                "split": split,
                "kind": "covered" if i % 2 == 0 else "uncovered",
                "glare_stratum": "strong_lens_reflection" if i == 0 else "no_added_glare",
            })
        (v3_dir / "manifest.json").write_text(json.dumps({"supported_records": records}), encoding="utf-8")

        hn_recs = []
        for i, sp in enumerate(("train", "train", "val_internal", "val_internal")):
            rel = f"images/h{i}.jpg"
            Image.fromarray(rng.integers(20, 180, size=(256, 256, 3), dtype=np.uint8)).save(hn_dir / rel)
            hn_recs.append({"image": rel, "valid": None, "subject_id": f"sub-{i}", "split": sp, "stratum": "ffhq_dark_shadow"})
        (hn_dir / "manifest.json").write_text(json.dumps({"records": hn_recs}), encoding="utf-8")

        coh_samples = []
        for i in range(4):
            rel = f"train/c{i}.png"
            Image.fromarray(rng.integers(40, 210, size=(256, 256, 3), dtype=np.uint8)).save(coh_dir / rel)
            coh_samples.append({"path": rel, "split": "train"})
        for i in range(2):
            rel = f"val/v{i}.png"
            Image.fromarray(rng.integers(40, 210, size=(256, 256, 3), dtype=np.uint8)).save(coh_dir / rel)
            coh_samples.append({"path": rel, "split": "val"})
        (coh_dir / "manifest.json").write_text(json.dumps({"samples": coh_samples}), encoding="utf-8")

        # Build synthetic portable V2 init checkpoint for warm-start + teacher anchor + WiSE-FT test
        init_model = ResUNetV2(in_ch=3, out_ch=1, width=width)
        init_path = root / "init_v2.pth"
        init_meta = export_portable_checkpoint(init_model, init_path, width=width, meta={"mode": "smoke_init"})

        real_all, data_stats = load_real_train_records(v3_dir)
        assert data_stats["train_kept"] == 4 and data_stats["forbidden_val_test_keys"] >= 4
        real_tr = real_all[:2]
        real_val = real_all[2:]
        hn_tr, hn_val = load_hard_neg_splits(hn_dir)
        coh_tr, coh_val = load_cohort_splits(coh_dir)

        # Verify real-glasses glare + bright-glare HN downweight guards
        glare_hn_path = hn_dir / "images/h_bright_glass.jpg"
        bright_arr = np.full((256, 256, 3), 80, dtype=np.uint8)
        bright_arr[90:120, 80:110] = (240, 245, 252)
        Image.fromarray(bright_arr).save(glare_hn_path)
        assert _count_eye_lens_bright_px(bright_arr) >= 180
        test_ds_glass = CoveringDetectorV31Dataset(
            [], [(glare_hn_path, None, "ffhq_clear_glasses")], [], real_oversample=1, real_glasses_glare_prob=0.0, is_train=True, seed=55
        )
        _, gy0, _, ghn0, _ = test_ds_glass[0]
        assert float(gy0.sum().item()) == 0.0 and float(ghn0.item()) == 1.0, "Bright glasses HN row must be downweighted to 1.0"
        test_ds_glare_syn = CoveringDetectorV31Dataset(
            [], [(glare_hn_path, None, "ffhq_clear_glasses")], [], real_oversample=1, real_glasses_glare_prob=1.0, is_train=True, seed=55
        )
        _, gy1, _, ghn1, gfpf1 = test_ds_glare_syn[0]
        assert float(ghn1.item()) == 1.0 and float((gy1 * gfpf1).sum().item()) == 0.0

        # Verify small_pos glare loss ignores teacher KL anchor while large_pos keeps precision-tight halo
        crit_test = CombinedCoveringLossV31()
        sl = torch.full((1, 1, 256, 256), -4.0, requires_grad=True)
        sy = torch.zeros((1, 1, 256, 256))
        sy[0, 0, 95:115, 80:105] = 1.0  # 500 px small glare mask
        sv = torch.ones((1, 1, 256, 256))
        shn = torch.tensor([1.0])
        sfpf = torch.zeros((1, 1, 256, 256))
        sfpf[0, 0, 90:120, 145:175] = 1.0
        tl_neg = torch.full((1, 1, 256, 256), -8.0)
        tl_pos = torch.full((1, 1, 256, 256), 8.0)
        l_a = crit_test(sl, sy, sv, shn, fp_focus=sfpf, teacher_logits=tl_neg, anchor_lambda=0.50)
        l_b = crit_test(sl, sy, sv, shn, fp_focus=sfpf, teacher_logits=tl_pos, anchor_lambda=0.50)
        assert torch.allclose(l_a, l_b, atol=1e-6), "is_small_pos must zero out teacher KL anchor!"

        train_ds = CoveringDetectorV31Dataset(real_tr, hn_tr, coh_tr, real_oversample=1, glare_extra_mult=6, real_glasses_glare_prob=0.35, is_train=True, seed=42)
        loader = DataLoader(train_ds, batch_size=2, shuffle=False, num_workers=0)
        real_val_loader = DataLoader(CoveringDetectorV31Dataset(real_val, [], [], real_oversample=1, is_train=False, seed=11), batch_size=2, num_workers=0)
        hn_val_loader = DataLoader(CoveringDetectorV31Dataset([], hn_val, [], is_train=False, seed=12), batch_size=2, num_workers=0)
        syn_val_loader = DataLoader(CoveringDetectorV31Dataset([], [], coh_val, is_train=False, seed=13), batch_size=2, num_workers=0)

        device = torch.device("cpu")
        model = ResUNetV2(in_ch=3, out_ch=1, width=width).to(device)
        load_init_checkpoint(init_path, model, expected_width=width, expected_logical_sha256=init_meta["logical_state_sha256"])
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        enc_snap = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith(_ENC_PREFIXES) and p.requires_grad}

        ema = ModelEMA(model, decay=0.992)
        criterion = CombinedCoveringLossV31().to(device)
        enc_params = [p for n, p in model.named_parameters() if n.startswith(_ENC_PREFIXES)]
        dec_params = [p for n, p in model.named_parameters() if not n.startswith(_ENC_PREFIXES)]
        opt = torch.optim.AdamW([{"params": enc_params, "lr": 1.5e-4}, {"params": dec_params, "lr": 4.0e-4}], weight_decay=2e-4)

        losses: List[float] = []
        model.train()
        for step, (x, y, v, hn, fpf) in enumerate(loader):
            if step >= 2:
                break
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_log = teacher(x)
            logits = model(x)
            loss = criterion(logits, y, v, hn, fp_focus=fpf, teacher_logits=t_log, anchor_lambda=0.10)
            l2sp = sum((p - enc_snap[n]).pow(2).sum() for n, p in model.named_parameters() if n in enc_snap)
            loss = loss + 0.5 * 1e-4 * l2sp
            assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            ema.update(model)
            losses.append(round(float(loss.item()), 5))

        # Test SelectScore + SWA update_bn + WiSE-FT interpolation
        rm = evaluate_internal(ema.ema, real_val_loader, device)
        hm = evaluate_internal(ema.ema, hn_val_loader, device)
        sm = evaluate_internal(ema.ema, syn_val_loader, device)
        sel_score = compute_select_score(rm, hm, sm)
        assert math.isfinite(sel_score)

        swa_model = copy.deepcopy(ema.ema).to(device)
        _recalibrate_bn(swa_model, loader, device, max_batches=2)
        wise_model = copy.deepcopy(swa_model).to(device)
        with torch.no_grad():
            t_sd = teacher.state_dict()
            for k, p in wise_model.state_dict().items():
                if p.dtype.is_floating_point and k in t_sd:
                    p.copy_(0.30 * t_sd[k].to(p.device, dtype=p.dtype) + 0.70 * p)
        _recalibrate_bn(wise_model, loader, device, max_batches=2)

        ckpt_path = out_dir / "covering_detector_segmenter_v31_wiseft.pth"
        info = export_portable_checkpoint(wise_model, ckpt_path, width=width, meta={"mode": "cpu_smoke_test"})
        assert info["bytes"] <= GATE_THRESHOLDS["max_checkpoint_bytes"], f"Checkpoint exceeds 15 MB ceiling: {info['bytes']}"

        reloaded = cd.load_segmenter_v2_unpinned(ckpt_path)
        dummy = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        prob = cd.predict_probability_from_model(reloaded, dummy)
        assert prob.shape == (256, 256) and prob.dtype == np.float32
        assert np.isfinite(prob).all() and float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
        bench = _measure_cpu_latency_and_sanity(reloaded, runs=7)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "status": "PASS",
        "width": int(width),
        "train_losses": losses,
        "select_score": round(sel_score, 4),
        "checkpoint_bytes": info["bytes"],
        "checkpoint_mib": info["mib"],
        "tensor_count": info["tensor_count"],
        "logical_state_sha256": info["logical_state_sha256"][:16],
        "zero_leakage_stats": data_stats,
        "reload_contract": "covering_detector.load_segmenter_v2_unpinned",
        "latency": bench,
        "elapsed_sec": elapsed,
    }
    print("[CPU SMOKE PASS] " + json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return 0


def run_evaluate_gate(
    ckpt_path: Path,
    v3_dir: Optional[Path] = None,
    metrics_json: Optional[Path] = None,
) -> int:
    if not ckpt_path.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    cd = _import_covering_detector()
    size_bytes = int(ckpt_path.stat().st_size)
    model = cd.load_segmenter_v2_unpinned(ckpt_path)
    bench = _measure_cpu_latency_and_sanity(model, runs=10)

    gates: Dict[str, Dict[str, Any]] = {
        "checkpoint_bytes_le_15mb": {
            "value": size_bytes,
            "threshold": f"<= {GATE_THRESHOLDS['max_checkpoint_bytes']}",
            "status": "PASS" if size_bytes <= GATE_THRESHOLDS["max_checkpoint_bytes"] else "FAIL",
        },
        "cpu_median_ms_lt_120": {
            "value": bench["cpu_median_ms"],
            "threshold": f"< {GATE_THRESHOLDS['max_cpu_median_ms']}",
            "status": "PASS" if bench["cpu_median_ms"] < GATE_THRESHOLDS["max_cpu_median_ms"] else "FAIL",
        },
        "finite_probabilities_0_1": {
            "value": bench["prob_finite"],
            "threshold": "True",
            "status": "PASS" if bench["prob_finite"] else "FAIL",
        },
    }

    if v3_dir is not None and (v3_dir / "manifest.json").is_file():
        val_res = _score_real_split(model, load_real_eval_records(v3_dir, "validation"))
        test_res = _score_real_split(model, load_real_eval_records(v3_dir, "test"))
        gates["v3_validation_macro_iou"] = {
            "value": val_res["macro_iou"],
            "details": val_res,
            "threshold": f">= {GATE_THRESHOLDS['min_v3_validation_macro_iou']}",
            "status": "PASS" if val_res["macro_iou"] >= GATE_THRESHOLDS["min_v3_validation_macro_iou"] else "FAIL",
        }
        gates["v3_test_macro_iou"] = {
            "value": test_res["macro_iou"],
            "details": test_res,
            "threshold": f">= {GATE_THRESHOLDS['min_v3_test_macro_iou']}",
            "status": "PASS" if test_res["macro_iou"] >= GATE_THRESHOLDS["min_v3_test_macro_iou"] else "FAIL",
        }
    else:
        gates["v3_validation_macro_iou"] = {"status": "PENDING_DATA", "threshold": f">= {GATE_THRESHOLDS['min_v3_validation_macro_iou']}"}
        gates["v3_test_macro_iou"] = {"status": "PENDING_DATA", "threshold": f">= {GATE_THRESHOLDS['min_v3_test_macro_iou']}"}

    ext: Dict[str, Any] = {}
    if metrics_json is not None and metrics_json.is_file():
        ext = json.loads(metrics_json.read_text(encoding="utf-8"))

    for key, thr_key, op in (
        ("review_zip_fp", "max_review_zip_fp", "le"),
        ("ss14_fp", "max_ss14_fp", "le"),
        ("masked_03_coverage", "min_masked_03_coverage", "ge"),
        ("masked_04_coverage", "min_masked_04_coverage", "ge"),
        ("masked_05_coverage", "min_masked_05_coverage", "ge"),
    ):
        thr = GATE_THRESHOLDS[thr_key]
        if key in ext:
            val = ext[key]
            valid_num = isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
            ok = valid_num and ((float(val) <= thr) if op == "le" else (float(val) >= thr))
            safe_val = float(val) if valid_num else repr(val)
            gates[key] = {"value": safe_val, "threshold": f"{'<=' if op == 'le' else '>='} {thr}", "status": "PASS" if ok else "FAIL"}
        else:
            gates[key] = {"status": "PENDING_DATA", "threshold": f"{'<=' if op == 'le' else '>='} {thr}"}

    any_fail = any(g["status"] == "FAIL" for g in gates.values())
    all_pass = all(g["status"] == "PASS" for g in gates.values())
    report = {
        "checkpoint": str(ckpt_path),
        "bytes": size_bytes,
        "mib": round(size_bytes / (1024 * 1024), 3),
        "overall": "PASS" if all_pass else ("FAIL" if any_fail else "PARTIAL_PENDING_DATA"),
        "gates": gates,
    }
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return 1 if any_fail else 0


def _build_phase_a_lr(epoch: int, phase_a_epochs: int, warmup_epochs: int, base_lr: float, min_lr: float) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        frac = 0.1 + 0.9 * (float(epoch - 1) / float(max(1, warmup_epochs - 1))) if warmup_epochs > 1 else 1.0
        return base_lr * frac
    prog = float(epoch - warmup_epochs) / float(max(1, phase_a_epochs - warmup_epochs))
    prog = max(0.0, min(1.0, prog))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _build_anchor_lambda(epoch: int, total_epochs: int, start_w: float, end_w: float) -> float:
    if total_epochs <= 1:
        return float(start_w)
    t = max(0.0, min(1.0, float(epoch - 1) / float(total_epochs - 1)))
    return float(start_w + (end_w - start_w) * t)


def _split_internal_real_val(
    real_all: List[RealRecord],
    internal_val_json: Optional[Path],
) -> Tuple[List[RealRecord], List[RealRecord]]:
    if internal_val_json is None or not internal_val_json.is_file():
        return real_all, []
    meta = json.loads(internal_val_json.read_text(encoding="utf-8"))
    val_set = {str(s).replace("\\", "/") for s in (meta.get("val_internal_images") or [])}
    tr, va = [], []
    for rec in real_all:
        if rec[5] in val_set:
            va.append(rec)
        else:
            tr.append(rec)
    if not tr:
        raise RuntimeError("Internal real-val split left 0 training records")
    return tr, va


def train(args: argparse.Namespace) -> int:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    ext_dirs: List[Path] = []
    if args.ext_dir is not None:
        ext_dirs.append(args.ext_dir)
    if args.hard_pos_dir is not None:
        ext_dirs.append(args.hard_pos_dir)

    real_all, data_stats = load_real_train_records(args.v3_dir, ext_dirs=ext_dirs)
    iv_json = args.internal_val_json if args.internal_val_json is not None else (args.v3_dir / "internal_val_split.json")
    real_phase_a, real_val_internal = _split_internal_real_val(real_all, iv_json if iv_json.is_file() else None)
    hn_train, hn_val = load_hard_neg_splits(args.hard_neg_dir)
    cohort_train, cohort_val = load_cohort_splits(args.cohort_dir)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    train_ds_a = CoveringDetectorV31Dataset(
        real_phase_a,
        hn_train,
        cohort_train,
        real_oversample=args.real_oversample,
        glare_extra_mult=args.glare_extra_mult,
        real_glasses_glare_prob=args.real_glasses_glare_prob,
        is_train=True,
        seed=args.seed,
    )
    train_ds_full = CoveringDetectorV31Dataset(
        real_all,
        hn_train,
        cohort_train,
        real_oversample=args.real_oversample,
        glare_extra_mult=args.glare_extra_mult,
        real_glasses_glare_prob=args.real_glasses_glare_prob,
        is_train=True,
        seed=args.seed + 500,
    )
    real_val_ds = CoveringDetectorV31Dataset(real_val_internal, [], [], real_oversample=1, is_train=False, seed=args.seed + 701)
    hn_val_ds = CoveringDetectorV31Dataset([], hn_val, [], is_train=False, seed=args.seed + 702)
    syn_val_ds = CoveringDetectorV31Dataset([], [], cohort_val, is_train=False, seed=args.seed + 777)

    train_loader_a = DataLoader(
        train_ds_a, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=use_cuda, drop_last=len(train_ds_a) >= args.batch_size,
    )
    train_loader_full = DataLoader(
        train_ds_full, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=use_cuda, drop_last=len(train_ds_full) >= args.batch_size,
    )
    bn_loader_full = DataLoader(
        train_ds_full, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=use_cuda,
    )
    real_val_loader = DataLoader(real_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_cuda) if real_val_internal else None
    hn_val_loader = DataLoader(hn_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_cuda) if hn_val else None
    syn_val_loader = DataLoader(syn_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_cuda)

    print(
        f"[DATA] real_all={len(real_all)} real_phaseA={len(real_phase_a)} real_val_int={len(real_val_internal)} "
        f"hn_train={len(hn_train)} hn_val={len(hn_val)} cohort_train={len(cohort_train)} cohort_val={len(cohort_val)} "
        f"epochA_len={len(train_ds_a)} epochB_len={len(train_ds_full)} forbidden_vt_keys={data_stats['forbidden_val_test_keys']}",
        flush=True,
    )

    base_model = ResUNetV2(in_ch=3, out_ch=1, width=args.width).to(device)
    init_meta: Optional[Dict[str, Any]] = None
    teacher_model: Optional[nn.Module] = None
    enc_init_params: Dict[str, torch.Tensor] = {}
    v2_state_cpu: Optional[Dict[str, torch.Tensor]] = None

    if args.init_checkpoint is not None:
        init_meta = load_init_checkpoint(
            args.init_checkpoint,
            base_model,
            expected_width=args.width,
            expected_logical_sha256=args.expected_init_logical_sha256,
        )
        print(f"[INIT] Warm-started from {args.init_checkpoint} logical_sha={init_meta['logical_state_sha256'][:16]}", flush=True)
        v2_state_cpu = {k: v.detach().cpu().float().clone() for k, v in base_model.state_dict().items()}
        if args.anchor_weight_start > 0.0 or args.anchor_weight_end > 0.0:
            t_raw = copy.deepcopy(base_model).to(device).eval()
            for p in t_raw.parameters():
                p.requires_grad_(False)
            teacher_model = nn.DataParallel(t_raw) if torch.cuda.device_count() > 1 else t_raw
        if args.l2sp_lambda > 0.0:
            enc_init_params = {
                name: param.detach().clone().to(device)
                for name, param in base_model.named_parameters()
                if name.startswith(_ENC_PREFIXES) and param.requires_grad
            }

    n_params = sum(p.numel() for p in base_model.parameters())
    print(
        f"[MODEL] ResUNetV2(width={args.width}) params={n_params:,} ({n_params*4/1e6:.2f} MB FP32) "
        f"device={device} gpus={torch.cuda.device_count()} amp={use_cuda} swa_start={args.swa_start_epoch}",
        flush=True,
    )

    model: nn.Module = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model
    ema = ModelEMA(base_model, decay=args.ema_decay)
    criterion = CombinedCoveringLossV31(
        pos_weight=args.pos_weight,
        small_pos_weight=args.small_pos_weight,
        halo_bg_weight=args.halo_bg_weight,
        fp_weight=args.fp_weight,
        small_fp_focus_weight=args.small_fp_focus_weight,
        small_mask_boost=args.small_mask_boost,
        small_mask_px_thresh=args.small_mask_px_thresh,
        tversky_alpha=args.tversky_alpha,
        tversky_beta=args.tversky_beta,
        small_tversky_alpha=args.small_tversky_alpha,
        small_tversky_beta=args.small_tversky_beta,
    ).to(device)

    enc_params = [p for n, p in base_model.named_parameters() if n.startswith(_ENC_PREFIXES)]
    dec_params = [p for n, p in base_model.named_parameters() if not n.startswith(_ENC_PREFIXES)]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.enc_lr, "group_name": "enc"},
            {"params": dec_params, "lr": args.dec_lr, "group_name": "dec"},
        ],
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.out_dir / f"{args.out_prefix}_best.pth"
    swa_path = args.out_dir / f"{args.out_prefix}_swa.pth"
    wiseft_path = args.out_dir / f"{args.out_prefix}_wiseft.pth"
    resume_path = args.out_dir / "resume_state.pt"

    start_epoch = 1
    best_score = -1e9
    best_info: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    swa_sum: Optional[Dict[str, torch.Tensor]] = None
    swa_count = 0
    phase_a_end = max(1, min(args.epochs, args.swa_start_epoch - 1))

    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        base_model.load_state_dict(ckpt["model"])
        ema.ema.load_state_dict(ckpt["ema"])
        ema.steps = int(ckpt.get("ema_steps", 0))
        optimizer.load_state_dict(ckpt["optimizer"])
        if use_cuda and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        raw_best = ckpt.get("best_score", -1e9)
        best_score = float(raw_best) if isinstance(raw_best, (int, float)) and not isinstance(raw_best, bool) and math.isfinite(float(raw_best)) else -1e9
        history = list(ckpt.get("history", []))
        print(f"[RESUME] Resumed from {args.resume} at epoch {start_epoch} (best_score={best_score:.4f})", flush=True)

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        in_phase_b = epoch >= args.swa_start_epoch
        if in_phase_b:
            lr_enc = args.swa_enc_lr
            lr_dec = args.swa_dec_lr
            loader = train_loader_full
        else:
            lr_enc = _build_phase_a_lr(epoch, phase_a_end, args.warmup_epochs, args.enc_lr, args.enc_min_lr)
            lr_dec = _build_phase_a_lr(epoch, phase_a_end, args.warmup_epochs, args.dec_lr, args.dec_min_lr)
            loader = train_loader_a
        optimizer.param_groups[0]["lr"] = lr_enc
        optimizer.param_groups[1]["lr"] = lr_dec
        anchor_w = _build_anchor_lambda(epoch, args.epochs, args.anchor_weight_start, args.anchor_weight_end)

        model.train()
        loss_sum = 0.0
        steps = 0
        for x, y, v, hn, fpf in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            v = v.to(device, non_blocking=True)
            hn = hn.to(device, non_blocking=True)
            fpf = fpf.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            t_logits = None
            if teacher_model is not None and anchor_w > 0.0:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_cuda):
                    t_logits = teacher_model(x)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(x)
                loss = criterion(logits, y, v, hn, fp_focus=fpf, teacher_logits=t_logits, anchor_lambda=anchor_w)
                if enc_init_params and args.l2sp_lambda > 0.0:
                    l2sp = logits.sum() * 0.0
                    for name, param in base_model.named_parameters():
                        if name in enc_init_params:
                            l2sp = l2sp + (param.float() - enc_init_params[name].float()).pow(2).sum()
                    loss = loss + 0.5 * float(args.l2sp_lambda) * l2sp
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={steps}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(base_model)
            loss_sum += float(loss.item())
            steps += 1

        # Phase B uniform SWA weight accumulation
        if in_phase_b:
            cur_sd = {k: val.detach().cpu().float() for k, val in base_model.state_dict().items()}
            if swa_sum is None:
                swa_sum = {k: val.clone() for k, val in cur_sd.items()}
            else:
                for k, val in cur_sd.items():
                    if swa_sum[k].dtype.is_floating_point:
                        swa_sum[k].add_(val)
                    else:
                        swa_sum[k].copy_(val)
            swa_count += 1

        ema_eval_model = ema.ema.to(device)
        if not in_phase_b:
            rm_raw = evaluate_internal(model, real_val_loader, device) if real_val_loader is not None else None
            rm_ema = evaluate_internal(ema_eval_model, real_val_loader, device) if real_val_loader is not None else None
        else:
            rm_raw = rm_ema = None  # real_val_internal folded into Phase B train

        hm_raw = evaluate_internal(model, hn_val_loader, device) if hn_val_loader is not None else None
        hm_ema = evaluate_internal(ema_eval_model, hn_val_loader, device) if hn_val_loader is not None else None
        sm_raw = evaluate_internal(model, syn_val_loader, device)
        sm_ema = evaluate_internal(ema_eval_model, syn_val_loader, device)

        score_raw = compute_select_score(rm_raw, hm_raw, sm_raw)
        score_ema = compute_select_score(rm_ema, hm_ema, sm_ema)
        use_ema = score_ema >= score_raw
        rm_b = rm_ema if use_ema else rm_raw
        hm_b = hm_ema if use_ema else hm_raw
        sm_b = sm_ema if use_ema else sm_raw
        score = max(score_raw, score_ema)

        row = {
            "epoch": epoch,
            "phase": "B_swa" if in_phase_b else "A_ema",
            "train_loss": round(loss_sum / max(1, steps), 4),
            "select_score": round(score, 4),
            "real_macro_iou": round(rm_b["macro_iou"], 4) if rm_b is not None else None,
            "real_micro_iou": round(rm_b["micro_iou"], 4) if rm_b is not None else None,
            "real_neg_fp_rate": round(rm_b["clear_fp_rate"], 4) if rm_b is not None else None,
            "hn_fp_rate": round(hm_b["clear_fp_rate"], 4) if hm_b is not None else None,
            "hn_p99_prob": round(hm_b["neg_p99_prob"], 4) if hm_b is not None else None,
            "syn_macro_iou": round(sm_b["macro_iou"], 4),
            "syn_clear_fp_rate": round(sm_b["clear_fp_rate"], 4),
            "picked": "ema" if use_ema else "raw",
            "lr_enc": round(lr_enc, 7),
            "lr_dec": round(lr_dec, 7),
            "anchor_w": round(anchor_w, 4),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        history.append(row)
        print(
            f"[EP {epoch:02d}/{args.epochs} {row['phase']}] loss={row['train_loss']:.4f} sel={row['select_score']:.4f} "
            f"real_iou={row['real_macro_iou']} hn_fp={row['hn_fp_rate']} syn_iou={row['syn_macro_iou']:.4f} "
            f"({row['picked']}) t={row['elapsed_sec']}s",
            flush=True,
        )

        if not in_phase_b and score > best_score:
            best_score = score
            winner = ema.ema if use_ema else base_model
            best_info = export_portable_checkpoint(
                winner,
                best_path,
                width=args.width,
                meta={
                    "role": "best_phase_a",
                    "best_epoch": epoch,
                    "picked": row["picked"],
                    "select_score": round(score, 4),
                    "real_val_internal": rm_b,
                    "hard_neg_val": hm_b,
                    "syn_val": sm_b,
                    "init_meta": init_meta,
                    "data_stats": data_stats,
                    "gate_thresholds": GATE_THRESHOLDS,
                },
            )

        (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf-8")
        torch.save(
            {
                "epoch": epoch,
                "model": {k: v.detach().cpu() for k, v in base_model.state_dict().items()},
                "ema": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                "ema_steps": ema.steps,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if use_cuda else {},
                "best_score": best_score,
                "history": history,
            },
            resume_path,
        )

    # Ensure best_path exists even if swa_start_epoch == 1
    if not best_path.is_file():
        best_info = export_portable_checkpoint(ema.ema, best_path, width=args.width, meta={"role": "best_fallback"})

    # Finalize Phase B SWA + 1 pass update_bn
    swa_model = ResUNetV2(in_ch=3, out_ch=1, width=args.width).to(device)
    if swa_sum is not None and swa_count > 0:
        avg_sd = {}
        for k, v in swa_sum.items():
            if v.dtype.is_floating_point:
                avg_sd[k] = (v / float(swa_count)).to(dtype=swa_model.state_dict()[k].dtype)
            else:
                avg_sd[k] = v.to(dtype=swa_model.state_dict()[k].dtype)
        swa_model.load_state_dict(avg_sd, strict=True)
    else:
        swa_model.load_state_dict(ema.ema.state_dict(), strict=True)
    print(f"[SWA] Running 1 update_bn pass over full train loader (swa_count={swa_count})...", flush=True)
    _recalibrate_bn(swa_model, bn_loader_full, device)
    hm_swa = evaluate_internal(swa_model, hn_val_loader, device) if hn_val_loader is not None else None
    sm_swa = evaluate_internal(swa_model, syn_val_loader, device)
    swa_info = export_portable_checkpoint(
        swa_model,
        swa_path,
        width=args.width,
        meta={
            "role": "full_train_swa",
            "swa_epochs": swa_count,
            "hard_neg_val": hm_swa,
            "syn_val": sm_swa,
            "init_meta": init_meta,
            "data_stats": data_stats,
        },
    )

    # WiSE-FT weight-space interpolation: (1 - alpha) * V2_init + alpha * SWA + 1 update_bn pass
    alpha = float(args.wise_ft_alpha)
    anchor_sd = v2_state_cpu
    anchor_label = args.init_checkpoint.stem if args.init_checkpoint is not None else "init_ckpt"
    if anchor_sd is None:
        best_loaded = torch.load(best_path, map_location="cpu", weights_only=True)
        anchor_sd = {k: v.float() for k, v in best_loaded["segmenter"].items()}
        anchor_label = "best_phase_a"

    wise_model = ResUNetV2(in_ch=3, out_ch=1, width=args.width).to(device)
    swa_cpu_sd = {k: v.detach().cpu().float() for k, v in swa_model.state_dict().items()}
    interp_sd = {}
    for k, swa_t in swa_cpu_sd.items():
        if swa_t.dtype.is_floating_point and k in anchor_sd:
            interp_sd[k] = ((1.0 - alpha) * anchor_sd[k] + alpha * swa_t).to(dtype=wise_model.state_dict()[k].dtype)
        else:
            interp_sd[k] = swa_t.to(dtype=wise_model.state_dict()[k].dtype)
    wise_model.load_state_dict(interp_sd, strict=True)
    print(f"[WiSE-FT] Interpolating {(1.0-alpha):.2f}*{anchor_label} + {alpha:.2f}*SWA + update_bn...", flush=True)
    _recalibrate_bn(wise_model, bn_loader_full, device)
    hm_wise = evaluate_internal(wise_model, hn_val_loader, device) if hn_val_loader is not None else None
    sm_wise = evaluate_internal(wise_model, syn_val_loader, device)
    wise_info = export_portable_checkpoint(
        wise_model,
        wiseft_path,
        width=args.width,
        meta={
            "role": f"wise_ft_{alpha:.2f}",
            "anchor_source": anchor_label,
            "alpha": alpha,
            "hard_neg_val": hm_wise,
            "syn_val": sm_wise,
            "init_meta": init_meta,
            "data_stats": data_stats,
        },
    )

    summary = {
        "best_phase_a": best_info,
        "full_swa": swa_info,
        "wise_ft": wise_info,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    (args.out_dir / "best_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[DONE] Saved best/swa/wiseft checkpoints to {args.out_dir} in {summary['elapsed_sec']}s", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Covering Detector V3.1 (ResUNetV2-w24 warm-start) Kaggle 2xT4 trainer & promotion gate")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--fuzz-seeds", type=int, default=0)
    parser.add_argument("--evaluate-gate", type=Path, default=None)
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--v3-dir", type=Path, default=None)
    parser.add_argument("--hard-neg-dir", type=Path, default=None)
    parser.add_argument("--internal-val-json", type=Path, default=None)
    parser.add_argument("--ext-dir", type=Path, default=None)
    parser.add_argument("--hard-pos-dir", type=Path, default=None)
    parser.add_argument("--cohort-dir", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--expected-init-logical-sha256", type=str, default="")
    parser.add_argument("--out-dir", type=Path, default=Path("out_v31"))
    parser.add_argument("--out-prefix", type=str, default="covering_detector_segmenter_v31")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--swa-start-epoch", type=int, default=35)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--real-oversample", type=int, default=8)
    parser.add_argument("--glare-extra-mult", type=int, default=6)
    parser.add_argument("--real-glasses-glare-prob", type=float, default=0.35)
    parser.add_argument("--pos-weight", type=float, default=0.90)
    parser.add_argument("--small-pos-weight", type=float, default=2.60)
    parser.add_argument("--halo-bg-weight", type=float, default=2.35)
    parser.add_argument("--fp-weight", type=float, default=3.50)
    parser.add_argument("--small-fp-focus-weight", type=float, default=1.35)
    parser.add_argument("--small-mask-boost", type=float, default=3.00)
    parser.add_argument("--small-mask-px-thresh", type=float, default=2500.0)
    parser.add_argument("--tversky-alpha", type=float, default=0.68)
    parser.add_argument("--tversky-beta", type=float, default=0.32)
    parser.add_argument("--small-tversky-alpha", type=float, default=0.35)
    parser.add_argument("--small-tversky-beta", type=float, default=0.65)
    parser.add_argument("--enc-lr", type=float, default=1.5e-4)
    parser.add_argument("--dec-lr", type=float, default=4.0e-4)
    parser.add_argument("--enc-min-lr", type=float, default=8e-6)
    parser.add_argument("--dec-min-lr", type=float, default=2e-5)
    parser.add_argument("--swa-enc-lr", type=float, default=1.2e-5)
    parser.add_argument("--swa-dec-lr", type=float, default=3.0e-5)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--grad-clip", type=float, default=1.5)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--anchor-weight-start", type=float, default=0.10)
    parser.add_argument("--anchor-weight-end", type=float, default=0.04)
    parser.add_argument("--l2sp-lambda", type=float, default=1e-4)
    parser.add_argument("--wise-ft-alpha", type=float, default=0.70)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.fuzz_seeds > 0:
        rc = run_fuzz_test(args.fuzz_seeds)
        if not args.cpu_smoke_test and args.evaluate_gate is None and args.v3_dir is None:
            return rc
    if args.cpu_smoke_test:
        return run_cpu_smoke_test(width=args.width)
    if args.evaluate_gate is not None:
        return run_evaluate_gate(args.evaluate_gate, v3_dir=args.v3_dir, metrics_json=args.metrics_json)
    if args.v3_dir is None or args.cohort_dir is None:
        raise SystemExit("Provide --v3-dir and --cohort-dir (or --cpu-smoke-test / --fuzz-seeds / --evaluate-gate).")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
