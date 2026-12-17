#!/usr/bin/env python3
"""Train covering_detector_segmenter_v2 (Multi-Scale ResUNetV2) on 2x Tesla T4 or CPU.

Zero validation/test leakage:
  - Uses ONLY `split == "train"` from `dataset/detector_supported_review_v3` (133 real masks, 5x oversampled).
  - Uses ONLY `train_filipino` + `train_sea` from `filipino_cohort` (1,149 portraits) with realistic
    multi-family occlusion synthesis + hard-negative uncovered & clear-glasses controls.
  - Evaluates internal checkpoint selection on `val_filipino` + `val_sea` synthetic multi-family suite
    (leaving `detector_supported_review_v3` validation=25 & test=7 100% untouched!).

Loss:
  BCEWithLogits (pos_weight=1.2, hard-negative 1.5x weight on empty/clear-lens pixels)
  + Soft Dice + Lovasz-Hinge + Sobel Boundary L1 Loss.

Usage:
  Fuzz test locally:
    venv\\Scripts\\python.exe scripts/train_covering_detector_v2.py --fuzz-seeds 1200
  Train on Kaggle 2x T4:
    python train_covering_detector_v2.py --v3-dir /kaggle/working/v3 --cohort-dir /kaggle/working/cohort --out-dir /kaggle/working/out --epochs 45 --batch-size 32
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Guarded RNG helpers (Learned Invariant: never crash with ValueError lo >= hi)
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
    """Multi-scale ResUNet with ASPP context (<= 11 MB FP32, < 65 ms CPU at 256x256)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 1, width: int = 20):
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


# ---------------------------------------------------------------------------
# Realistic Multi-Family Occlusion Synthesizer (256x256 FFHQ-aligned portraits)
# ---------------------------------------------------------------------------
def _apply_shading(patch: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add gentle directional lighting gradient + micro-texture to synthetic occluders."""
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    ang = _rfloat(rng, 0.0, 2.0 * math.pi)
    grad = ((xx - 128.0) * math.cos(ang) + (yy - 128.0) * math.sin(ang)) / 128.0
    amp = _rfloat(rng, 0.05, 0.18)
    noise = rng.normal(0.0, _rfloat(rng, 1.0, 4.5), size=(h, w, 1)).astype(np.float32)
    shaded = patch.astype(np.float32) * (1.0 + amp * grad[..., None]) + noise
    return np.clip(shaded, 0.0, 255.0).astype(np.uint8)


def _draw_clear_glasses(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Draw realistic clear prescription glasses: thin dark rim target=1, lens interior strictly 0!"""
    out = img.copy()
    rim_mask = np.zeros((256, 256), dtype=np.uint8)
    ey = _rint(rng, 102, 118)
    lx = _rint(rng, 88, 102)
    rx = _rint(rng, 154, 168)
    rw = _rint(rng, 19, 27)
    rh = _rint(rng, 13, 20)
    thick = _rint(rng, 2, 4)
    col_val = _rint(rng, 12, 65)
    frame_col = (
        int(np.clip(col_val + _rint(rng, -8, 12), 0, 255)),
        int(np.clip(col_val + _rint(rng, -8, 8), 0, 255)),
        int(np.clip(col_val + _rint(rng, -8, 8), 0, 255)),
    )
    use_rect = rng.random() < 0.55
    for cx in (lx, rx):
        if use_rect:
            cv2.rectangle(out, (cx - rw, ey - rh), (cx + rw, ey + rh), frame_col, thickness=thick, lineType=cv2.LINE_AA)
            cv2.rectangle(rim_mask, (cx - rw, ey - rh), (cx + rw, ey + rh), 1, thickness=thick)
        else:
            cv2.ellipse(out, (cx, ey), (rw, rh), 0, 0, 360, frame_col, thickness=thick, lineType=cv2.LINE_AA)
            cv2.ellipse(rim_mask, (cx, ey), (rw, rh), 0, 0, 360, 1, thickness=thick)
    # Bridge & temples
    cv2.line(out, (lx + rw, ey - _rint(rng, 1, 5)), (rx - rw, ey - _rint(rng, 1, 5)), frame_col, thickness=thick, lineType=cv2.LINE_AA)
    cv2.line(rim_mask, (lx + rw, ey - 2), (rx - rw, ey - 2), 1, thickness=thick)
    cv2.line(out, (max(0, lx - rw - 16), ey - 2), (lx - rw, ey - 2), frame_col, thickness=max(1, thick - 1))
    cv2.line(out, (rx + rw, ey - 2), (min(255, rx + rw + 16), ey - 2), frame_col, thickness=max(1, thick - 1))
    # Subtle clear-lens tint (strictly NOT added to mask — lens interior target = 0!)
    lens_interior = np.zeros((256, 256), dtype=np.uint8)
    for cx in (lx, rx):
        cv2.ellipse(lens_interior, (cx, ey), (max(4, rw - thick - 1), max(4, rh - thick - 1)), 0, 0, 360, 1, thickness=-1)
    lens_b = lens_interior > 0
    tint_alpha = _rfloat(rng, 0.03, 0.12)
    tint_col = np.array([_rint(rng, 190, 245), _rint(rng, 195, 245), _rint(rng, 200, 250)], dtype=np.float32)
    out[lens_b] = np.clip(out[lens_b].astype(np.float32) * (1.0 - tint_alpha) + tint_col * tint_alpha, 0, 255).astype(np.uint8)
    # Enforce lens interior strictly 0 in target mask (only thin rim is 1)
    combined = np.clip(mask | (rim_mask & (1 - lens_interior)), 0, 1).astype(np.uint8)
    return out, combined


def _draw_kn95_or_surgical_mask(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Draw KN95 (with high triangular nose-bridge peak) or surgical/black cloth mask."""
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    cx = _rint(rng, 120, 137)
    is_kn95 = rng.random() < 0.55
    if is_kn95:
        peak_y = _rint(rng, 114, 130)
        cheek_y = _rint(rng, 130, 146)
        jaw_y = _rint(rng, 178, 198)
        chin_y = _rint(rng, 202, 226)
        hw = _rint(rng, 46, 62)
        pts = np.array([
            [cx, peak_y],
            [cx + int(hw * 0.48), cheek_y],
            [cx + hw, cheek_y + _rint(rng, 12, 24)],
            [cx + int(hw * 0.85), jaw_y],
            [cx, chin_y],
            [cx - int(hw * 0.85), jaw_y],
            [cx - hw, cheek_y + _rint(rng, 12, 24)],
            [cx - int(hw * 0.48), cheek_y],
        ], dtype=np.int32)
    else:
        top_y = _rint(rng, 124, 142)
        bot_y = _rint(rng, 196, 224)
        hw = _rint(rng, 48, 64)
        pts = np.array([
            [cx - hw, top_y + _rint(rng, 4, 12)],
            [cx, top_y],
            [cx + hw, top_y + _rint(rng, 4, 12)],
            [cx + int(hw * 0.92), bot_y - _rint(rng, 10, 20)],
            [cx, bot_y],
            [cx - int(hw * 0.92), bot_y - _rint(rng, 10, 20)],
        ], dtype=np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 10, 245)
    pts[:, 1] = np.clip(pts[:, 1], 80, 250)
    cv2.fillPoly(m, [pts], 1)

    # Mask palette: warm/cool white KN95, surgical light blue, black/charcoal, gray, colored
    pal_roll = rng.random()
    if pal_roll < 0.38:
        base = np.array([_rint(rng, 218, 250), _rint(rng, 215, 248), _rint(rng, 205, 245)], dtype=np.uint8)
    elif pal_roll < 0.62:
        base = np.array([_rint(rng, 130, 185), _rint(rng, 185, 225), _rint(rng, 215, 250)], dtype=np.uint8)
    elif pal_roll < 0.85:
        v = _rint(rng, 18, 68)
        base = np.array([v, v, min(255, v + _rint(rng, 0, 8))], dtype=np.uint8)
    else:
        base = np.array([_rint(rng, 60, 220), _rint(rng, 60, 220), _rint(rng, 60, 220)], dtype=np.uint8)

    patch = np.full((256, 256, 3), base, dtype=np.uint8)
    # Add center KN95 crease or horizontal surgical pleats
    if is_kn95:
        cv2.line(patch, (cx, int(pts[0, 1])), (cx, int(pts[4, 1])), tuple(max(0, int(c) - 26) for c in base), 1, cv2.LINE_AA)
    else:
        for py in range(int(pts[1, 1]) + 12, int(pts[4, 1]) - 8, _rint(rng, 10, 16)):
            cv2.line(patch, (cx - 60, py), (cx + 60, py), tuple(max(0, int(c) - 18) for c in base), 1)
    patch = _apply_shading(patch, m, rng)

    # Soft anti-aliased edge blend
    alpha = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.7)[..., None]
    out = np.clip(out.astype(np.float32) * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    # Optionally pair KN95 with clear glasses (30% chance)
    if rng.random() < 0.30:
        out, m = _draw_clear_glasses(out, m, rng)
    return out, m


def _draw_half_face_paper(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Straight-edge unilateral half-face white/cream/gray paper sheet."""
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    is_left = rng.random() < 0.50
    cut_x = _rint(rng, 108, 148)
    tilt = _rint(rng, -10, 11)
    top_y = _rint(rng, 44, 78)
    bot_y = _rint(rng, 215, 255)
    outer_x = _rint(rng, 18, 52) if is_left else _rint(rng, 204, 238)
    if is_left:
        pts = np.array([
            [outer_x, top_y],
            [cut_x + tilt, top_y],
            [cut_x - tilt, bot_y],
            [outer_x, bot_y],
        ], dtype=np.int32)
    else:
        pts = np.array([
            [cut_x + tilt, top_y],
            [outer_x, top_y],
            [outer_x, bot_y],
            [cut_x - tilt, bot_y],
        ], dtype=np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, 255)
    pts[:, 1] = np.clip(pts[:, 1], 0, 255)
    cv2.fillPoly(m, [pts], 1)

    v = _rint(rng, 195, 248)
    base = np.array([v, max(0, v - _rint(rng, 0, 8)), max(0, v - _rint(rng, 0, 14))], dtype=np.uint8)
    patch = _apply_shading(np.full((256, 256, 3), base, dtype=np.uint8), m, rng)
    alpha = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.6)[..., None]
    out = np.clip(out.astype(np.float32) * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return out, m


def _draw_opaque_sunglasses(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Opaque dark or reflective gold/green mirrored sunglasses with optional temple glare wings."""
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    ey = _rint(rng, 100, 118)
    lx = _rint(rng, 88, 102)
    rx = _rint(rng, 154, 168)
    rw = _rint(rng, 21, 30)
    rh = _rint(rng, 14, 22)
    for cx in (lx, rx):
        cv2.ellipse(m, (cx, ey), (rw, rh), 0, 0, 360, 1, thickness=-1)
    cv2.line(m, (lx + rw - 4, ey - 2), (rx - rw + 4, ey - 2), 1, thickness=_rint(rng, 4, 8))

    reflective = rng.random() < 0.45
    if reflective:
        # Gold/green chromatic mirrored sunglasses
        base = np.array([_rint(rng, 55, 110), _rint(rng, 85, 145), _rint(rng, 40, 95)], dtype=np.uint8)
    else:
        v = _rint(rng, 12, 48)
        base = np.array([v, v, min(255, v + _rint(rng, 0, 10))], dtype=np.uint8)
    patch = _apply_shading(np.full((256, 256, 3), base, dtype=np.uint8), m, rng)

    if reflective:
        # Add bright specular highlight blobs inside lenses
        for cx in (lx, rx):
            gx = cx + _rint(rng, -6, 7)
            gy = ey + _rint(rng, -6, 5)
            cv2.ellipse(patch, (gx, gy), (_rint(rng, 8, 16), _rint(rng, 5, 11)), _rint(rng, -20, 21), 0, 360,
                        (_rint(rng, 225, 255), _rint(rng, 235, 255), _rint(rng, 185, 240)), -1)
        # Optional horizontal temple glare wing (35% chance)
        if rng.random() < 0.35:
            wing_side = -1 if rng.random() < 0.5 else 1
            wx0 = max(4, lx - rw - _rint(rng, 18, 38)) if wing_side < 0 else (rx + rw - 2)
            wx1 = (lx - rw + 2) if wing_side < 0 else min(252, rx + rw + _rint(rng, 18, 38))
            wy0 = max(65, ey - _rint(rng, 8, 15))
            wy1 = min(145, ey + _rint(rng, 8, 16))
            cv2.rectangle(m, (wx0, wy0), (wx1, wy1), 1, -1)
            cv2.rectangle(patch, (wx0, wy0), (wx1, wy1), (_rint(rng, 220, 255), _rint(rng, 230, 255), _rint(rng, 175, 235)), -1)

    alpha = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.8)[..., None]
    out = np.clip(out.astype(np.float32) * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return out, m


def _draw_hand_or_object(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Synthetic hand/fingers/phone/microphone occluding cheek, mouth, or eye."""
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    kind = rng.random()
    if kind < 0.50:
        # Multi-finger hand polygon (skin-like tone sampled from image cheek/forehead)
        skin_patch = img[85:115, 100:156].reshape(-1, 3)
        base = np.median(skin_patch, axis=0).astype(np.uint8)
        base = np.clip(base.astype(np.int16) + rng.integers(-18, 19, size=3), 20, 240).astype(np.uint8)
        cx = _rint(rng, 80, 176)
        cy = _rint(rng, 130, 200)
        cv2.ellipse(m, (cx, cy + 20), (_rint(rng, 24, 38), _rint(rng, 26, 40)), _rint(rng, -25, 26), 0, 360, 1, -1)
        for fi in range(_rint(rng, 3, 5)):
            fx = cx + (fi - 1) * _rint(rng, 11, 16)
            fy = cy - _rint(rng, 8, 28)
            cv2.ellipse(m, (int(np.clip(fx, 15, 240)), int(np.clip(fy, 60, 240))),
                        (_rint(rng, 6, 10), _rint(rng, 18, 30)), _rint(rng, -20, 21), 0, 360, 1, -1)
    else:
        # Phone / cup / microphone / irregular foreign object
        cx = _rint(rng, 78, 178)
        cy = _rint(rng, 125, 205)
        w = _rint(rng, 22, 48)
        h = _rint(rng, 30, 62)
        ang = _rfloat(rng, -25.0, 25.0)
        box = cv2.boxPoints(((float(cx), float(cy)), (float(w * 2), float(h * 2)), ang)).astype(np.int32)
        cv2.fillPoly(m, [box], 1)
        base = np.array([_rint(rng, 20, 230), _rint(rng, 20, 230), _rint(rng, 20, 230)], dtype=np.uint8)

    patch = _apply_shading(np.full((256, 256, 3), base, dtype=np.uint8), m, rng)
    alpha = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.7)[..., None]
    out = np.clip(out.astype(np.float32) * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return out, m


def _draw_scarf_or_censor(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Scarf / balaclava wrap or crisp rectangular censor bar."""
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    if rng.random() < 0.40:
        # Censor bar over eyes
        y0 = _rint(rng, 90, 108)
        h = _rint(rng, 18, 34)
        x0 = _rint(rng, 58, 82)
        x1 = _rint(rng, 174, 198)
        cv2.rectangle(m, (x0, y0), (x1, min(255, y0 + h)), 1, -1)
        v = _rint(rng, 5, 35) if rng.random() < 0.75 else _rint(rng, 215, 250)
        out[m > 0] = (v, v, v)
        return out, m
    # Lower-face knit scarf / balaclava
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
    alpha = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.8)[..., None]
    out = np.clip(out.astype(np.float32) * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return out, m


def _apply_camera_degradations(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply realistic CCTV blur, JPEG compression, lighting shift, and optional #808080 letterbox."""
    out = img.copy()
    valid = np.ones((256, 256), dtype=np.uint8)
    # Photometric jitter
    if rng.random() < 0.45:
        gain = _rfloat(rng, 0.82, 1.18)
        bias = _rfloat(rng, -16.0, 16.0)
        out = np.clip(out.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    # Gaussian / downscale blur (CCTV simulation)
    if rng.random() < 0.30:
        if rng.random() < 0.5:
            k = _rint(rng, 1, 3) * 2 + 1
            out = cv2.GaussianBlur(out, (k, k), _rfloat(rng, 0.5, 1.8))
        else:
            sz = _rint(rng, 64, 160)
            out = cv2.resize(cv2.resize(out, (sz, sz), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_LINEAR)
    # JPEG compression
    if rng.random() < 0.40:
        q = _rint(rng, 20, 86)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    # Optional #808080 letterbox strips (matching prepare_crop / isolated face output)
    if rng.random() < 0.18:
        pad = _rint(rng, 10, 38)
        if rng.random() < 0.5:
            out[:, :pad] = 128
            out[:, 256 - pad:] = 128
            valid[:, :pad] = 0
            valid[:, 256 - pad:] = 0
            mask = mask * valid
        else:
            out[:pad, :] = 128
            out[256 - pad:, :] = 128
            valid[:pad, :] = 0
            valid[256 - pad:, :] = 0
            mask = mask * valid
    return out, mask, valid


def synthesize_occluded_sample(clean_rgb256: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Generate one synthetic training/val pair. Returns (rgb256, mask01, valid01, is_hard_negative)."""
    roll = rng.random()
    mask = np.zeros((256, 256), dtype=np.uint8)
    is_hard_neg = False
    if roll < 0.14:
        # Hard negative: clean uncovered portrait (target = 0)
        img = clean_rgb256.copy()
        is_hard_neg = True
    elif roll < 0.22:
        # Hard negative: clear prescription glasses (lens interior = 0, thin rim = 1)
        img, mask = _draw_clear_glasses(clean_rgb256, mask, rng)
        is_hard_neg = True
    elif roll < 0.47:
        img, mask = _draw_kn95_or_surgical_mask(clean_rgb256, rng)
    elif roll < 0.62:
        img, mask = _draw_half_face_paper(clean_rgb256, rng)
    elif roll < 0.77:
        img, mask = _draw_opaque_sunglasses(clean_rgb256, rng)
    elif roll < 0.90:
        img, mask = _draw_hand_or_object(clean_rgb256, rng)
    else:
        if rng.random() < 0.45:
            # Compound: sunglasses + KN95 mask
            img, m1 = _draw_kn95_or_surgical_mask(clean_rgb256, rng)
            img, m2 = _draw_opaque_sunglasses(img, rng)
            mask = np.clip(m1 | m2, 0, 1).astype(np.uint8)
        else:
            img, mask = _draw_scarf_or_censor(clean_rgb256, rng)
    img, mask, valid = _apply_camera_degradations(img, mask, rng)
    return img, mask, valid, is_hard_neg


# ---------------------------------------------------------------------------
# Dataset & Loss Functions (BCE + SoftDice + Lovasz-Hinge + Sobel Boundary)
# ---------------------------------------------------------------------------
class CoveringDetectorV2Dataset(Dataset):
    def __init__(
        self,
        real_items: List[Tuple[Path, Path, Path, bool]],
        cohort_paths: List[Path],
        *,
        real_oversample: int = 5,
        is_train: bool = True,
        seed: int = 42,
    ):
        self.real_items = real_items
        self.cohort_paths = cohort_paths
        self.real_oversample = int(real_oversample) if is_train else 1
        self.is_train = is_train
        self.base_seed = int(seed)
        self.n_real_expanded = len(real_items) * self.real_oversample

    def __len__(self) -> int:
        return self.n_real_expanded + len(self.cohort_paths)

    def _augment_pair(
        self, img: np.ndarray, mask: np.ndarray, valid: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if rng.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
            valid = np.ascontiguousarray(valid[:, ::-1])
        if rng.random() < 0.55:
            ang = _rfloat(rng, -9.0, 9.0)
            sc = _rfloat(rng, 0.93, 1.07)
            tx = _rfloat(rng, -12.0, 12.0)
            ty = _rfloat(rng, -12.0, 12.0)
            M = cv2.getRotationMatrix2D((127.5, 127.5), ang, sc)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
            mask = cv2.warpAffine(mask, M, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = cv2.warpAffine(valid, M, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if rng.random() < 0.35:
            gain = _rfloat(rng, 0.85, 1.15)
            bias = _rfloat(rng, -12.0, 12.0)
            img = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        return img, mask, valid

    def __getitem__(self, idx: int):
        if self.is_train:
            rng = np.random.default_rng(self.base_seed + idx * 10007 + random.randint(0, 999999))
        else:
            rng = np.random.default_rng(self.base_seed + idx * 7919)

        if idx < self.n_real_expanded:
            img_p, mask_p, valid_p, is_uncov = self.real_items[idx % len(self.real_items)]
            img = np.asarray(Image.open(img_p).convert("RGB").resize((256, 256), Image.BILINEAR))
            mask = (np.asarray(Image.open(mask_p).convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8)
            valid = (np.asarray(Image.open(valid_p).convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8)
            if self.is_train:
                img, mask, valid = self._augment_pair(img, mask, valid, rng)
            is_hard_neg = is_uncov
        else:
            c_idx = idx - self.n_real_expanded
            img = np.asarray(Image.open(self.cohort_paths[c_idx]).convert("RGB").resize((256, 256), Image.BILINEAR))
            if self.is_train and rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
            img, mask, valid, is_hard_neg = synthesize_occluded_sample(img, rng)

        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        y = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        v = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0)
        hn = torch.tensor(1.5 if is_hard_neg else 1.0, dtype=torch.float32)
        return x, y, v, hn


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


class CombinedCoveringLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        sy = sx.transpose(2, 3).contiguous()
        self.register_buffer("sobel_x", sx)
        self.register_buffer("sobel_y", sy)

    def _edge_mag(self, t: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(t, self.sobel_x, padding=1)
        gy = F.conv2d(t, self.sobel_y, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, hn_weight: torch.Tensor) -> torch.Tensor:
        # 1. Masked BCE with hard-negative weighting
        pos_w = torch.where(target > 0.5, torch.tensor(1.15, device=logits.device), torch.tensor(1.0, device=logits.device))
        bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * pos_w * valid
        w_sample = hn_weight.view(-1, 1, 1, 1)
        bce = (bce_map * w_sample).sum() / (valid * w_sample).sum().clamp(min=1.0)

        # 2. Soft Dice (per-sample on positive targets)
        probs = torch.sigmoid(logits) * valid
        tgt = target * valid
        inter = (probs * tgt).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + tgt.sum(dim=(1, 2, 3))
        has_fg = tgt.sum(dim=(1, 2, 3)) > 10.0
        if has_fg.any():
            dice = (1.0 - (2.0 * inter[has_fg] + 1.0) / (denom[has_fg] + 1.0)).mean()
        else:
            dice = logits.sum() * 0.0

        # 3. Lovasz-Hinge (sample average on valid pixels)
        lov_losses = []
        for i in range(logits.shape[0]):
            vm = valid[i, 0] > 0.5
            if vm.any():
                lov_losses.append(_lovasz_hinge_flat(logits[i, 0][vm], target[i, 0][vm]))
        lovasz = torch.stack(lov_losses).mean() if lov_losses else (logits.sum() * 0.0)

        # 4. Sobel Boundary Loss
        edge_pred = self._edge_mag(torch.sigmoid(logits))
        edge_gt = self._edge_mag(target)
        edge_loss = (torch.abs(edge_pred - edge_gt) * valid).sum() / valid.sum().clamp(min=1.0)

        return 0.40 * bce + 0.30 * dice + 0.15 * lovasz + 0.15 * edge_loss


# ---------------------------------------------------------------------------
# Data loading & Fuzz test
# ---------------------------------------------------------------------------
def load_real_v3_train(v3_dir: Path) -> List[Tuple[Path, Path, Path, bool]]:
    manifest = json.loads((v3_dir / "manifest.json").read_text(encoding="utf-8"))
    items = []
    for rec in manifest["supported_records"]:
        # STRICT ZERO LEAKAGE: ONLY train split!
        if rec.get("split") != "train":
            continue
        img_p = v3_dir / rec["image"]
        mask_p = v3_dir / rec["mask"]
        valid_p = v3_dir / rec["valid"]
        if img_p.is_file() and mask_p.is_file() and valid_p.is_file():
            items.append((img_p, mask_p, valid_p, rec.get("kind") != "covered"))
    if not items:
        raise RuntimeError(f"No v3 train items found under {v3_dir}")
    return items


def load_cohort_splits(cohort_dir: Path) -> Tuple[List[Path], List[Path]]:
    """Load portable train/val portrait paths from manifest.json or split_manifest.json."""
    train_paths: List[Path] = []
    val_paths: List[Path] = []
    m_path = cohort_dir / "manifest.json"
    sm_path = cohort_dir / "split_manifest.json"
    if m_path.is_file():
        data = json.loads(m_path.read_text(encoding="utf-8"))
        for row in data.get("samples", []):
            p = cohort_dir / row["path"]
            if p.is_file():
                if row.get("split") == "train":
                    train_paths.append(p)
                else:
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
                p = Path(item)
                if not p.is_file():
                    parts = str(item).replace("\\", "/").split("/")
                    p = cohort_dir / "/".join(parts[-2:])
                if p.is_file():
                    target_list.append(p)
    if not train_paths:
        raise RuntimeError(f"No cohort train portraits found under {cohort_dir}")
    return train_paths, val_paths


def run_fuzz_test(num_seeds: int) -> None:
    dummy = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)
    t0 = time.perf_counter()
    for s in range(num_seeds):
        rng = np.random.default_rng(s + 1000)
        img, m, v, _ = synthesize_occluded_sample(dummy, rng)
        assert img.shape == (256, 256, 3) and img.dtype == np.uint8
        assert m.shape == (256, 256) and m.dtype == np.uint8 and set(np.unique(m).tolist()).issubset({0, 1})
        assert v.shape == (256, 256) and v.dtype == np.uint8 and set(np.unique(v).tolist()).issubset({0, 1})
    dt = time.perf_counter() - t0
    print(f"[FUZZ PASS] {num_seeds} seeds succeeded with 0 errors in {dt:.2f}s", flush=True)


def logical_state_sha256(params: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(params.items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(str(value.dtype).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate_internal(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    tot_inter = 0.0
    tot_union = 0.0
    fp_clear = 0
    n_clear = 0
    ious = []
    for x, y, v, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        v = v.to(device, non_blocking=True)
        probs = torch.sigmoid(model(x))
        preds = (probs >= 0.5).float() * v
        tgt = (y > 0.5).float() * v
        for i in range(x.shape[0]):
            gt_sum = float(tgt[i].sum().item())
            pr_sum = float(preds[i].sum().item())
            if gt_sum < 10.0:
                n_clear += 1
                if pr_sum >= 40.0:
                    fp_clear += 1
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
    }


def export_portable_checkpoint(model: nn.Module, out_path: Path, width: int, meta: Dict[str, Any]) -> Dict[str, Any]:
    raw_model = model.module if hasattr(model, "module") else model
    params = {k: v.detach().cpu().float().contiguous() for k, v in raw_model.state_dict().items()}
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
    h = hashlib.sha256()
    with out_path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(blk)
    info = {
        "path": str(out_path),
        "bytes": int(out_path.stat().st_size),
        "sha256": h.hexdigest(),
        "logical_state_sha256": lsha,
        "tensor_count": len(params),
        "width": int(width),
        **meta,
    }
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fuzz-seeds", type=int, default=0)
    parser.add_argument("--v3-dir", type=Path, default=None)
    parser.add_argument("--cohort-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.fuzz_seeds > 0:
        run_fuzz_test(args.fuzz_seeds)
        if args.v3_dir is None:
            return 0

    if args.v3_dir is None or args.cohort_dir is None:
        raise SystemExit("Provide --v3-dir and --cohort-dir (or --fuzz-seeds).")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    real_train = load_real_v3_train(args.v3_dir)
    cohort_train, cohort_val = load_cohort_splits(args.cohort_dir)
    print(
        f"[DATA] v3_train={len(real_train)} (5x oversampled={len(real_train)*5}), "
        f"cohort_train={len(cohort_train)}, cohort_val={len(cohort_val)}",
        flush=True,
    )

    train_ds = CoveringDetectorV2Dataset(real_train, cohort_train, real_oversample=5, is_train=True, seed=args.seed)
    val_ds = CoveringDetectorV2Dataset([], cohort_val, real_oversample=1, is_train=False, seed=args.seed + 777)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(), drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = ResUNetV2(in_ch=3, out_ch=1, width=args.width).to(device)
    n_params = sum(p.numel() for p in base_model.parameters())
    print(f"[MODEL] ResUNetV2(width={args.width}) params={n_params:,} ({n_params*4/1e6:.2f} MB FP32) device={device} gpus={torch.cuda.device_count()}", flush=True)

    model: nn.Module = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model
    criterion = CombinedCoveringLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        steps = 0
        for x, y, v, hn in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            v = v.to(device, non_blocking=True)
            hn = hn.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(x)
                loss = criterion(logits, y, v, hn)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()

        val_metrics = evaluate_internal(model, val_loader, device)
        score = val_metrics["macro_iou"] - 0.25 * val_metrics["clear_fp_rate"]
        row = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(1, steps), 4),
            "val_macro_iou": round(val_metrics["macro_iou"], 4),
            "val_micro_iou": round(val_metrics["micro_iou"], 4),
            "val_clear_fp_rate": round(val_metrics["clear_fp_rate"], 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        history.append(row)
        print(
            f"[EP {epoch:02d}/{args.epochs}] loss={row['train_loss']:.4f} "
            f"val_iou={row['val_macro_iou']:.4f} micro={row['val_micro_iou']:.4f} "
            f"clear_fp={row['val_clear_fp_rate']:.3f} t={row['elapsed_sec']}s",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_info = export_portable_checkpoint(
                model,
                args.out_dir / "covering_detector_segmenter_v2.pth",
                width=args.width,
                meta={"best_epoch": epoch, "best_val": val_metrics},
            )
            (args.out_dir / "best_summary.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")

    (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[DONE] Best score={best_score:.4f} saved to {args.out_dir / 'covering_detector_segmenter_v2.pth'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
