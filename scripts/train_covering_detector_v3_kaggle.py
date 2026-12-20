#!/usr/bin/env python3
"""Train Covering Detector V3 (ResUNetV2, width=32) on Kaggle 2xT4 or CPU.

Zero validation/test leakage:
  - Uses ONLY `split == "train"` from `detector_supported_review_v3` (133 real masks,
    5x oversampled) plus optional `detector_training_extension_v2` / `--hard-pos-dir`
    (deduplicated by source_sha256 / image_sha256 / group, asserting zero collision
    with any validation/test record).
  - Uses ONLY `train_filipino` + `train_sea` from `filipino_cohort` with synthetic
    multi-family CCTV hard-occlusion augmentation + hard-negative controls:
      * masked_03 target: camo / patterned balaclavas & knit gaiters
      * masked_04 target: black cloth mask in crushed dark shadow
      * masked_05 target: stacked sunglasses + balaclava + cap/visor
      * CCTV camera degradations: H.264/HEVC-style macroblocks, low-light gamma
        crush, chroma subsampling, screen moire/scanlines, JPEG, blur, #808080 pad
      * Hard negatives (1.5x weight): clean uncovered, clear glasses (lens=0, rim=1),
        and dark-skin/heavy-shadow uncovered controls
  - Internal checkpoint selection evaluates on `val_filipino` + `val_sea` synthetic
    suite; `v3_validation` (25) and `v3_test` (7) stay 100% untouched during training.

Portable checkpoint contract (exact mirror of integrated_app/implementation/covering_detector.py):
  format='covering-segmenter-portable-v2', arch='resunet-v2', size=256, width=32,
  finite CPU float32 tensors, <= 15 MB FP32, < 120 ms CPU at 256x256.

Usage:
  Smoke test (CPU, <30s):
    python scripts/train_covering_detector_v3_kaggle.py --cpu-smoke-test
  Fuzz test new CCTV augmentations:
    python scripts/train_covering_detector_v3_kaggle.py --fuzz-seeds 300
  Promotion gate (read-only evaluation):
    python scripts/train_covering_detector_v3_kaggle.py --evaluate-gate <ckpt.pth> --v3-dir dataset/detector_supported_review_v3
  Train on Kaggle 2xT4:
    python scripts/train_covering_detector_v3_kaggle.py --v3-dir /kaggle/input/forensic-dgp-detector-v3-train --cohort-dir /kaggle/input/forensic-dgp-filipino-cohort --out-dir /kaggle/working/out --width 32 --epochs 55 --batch-size 32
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

# Hard promotion gates (match scratch/research-kaggle-training.md)
GATE_THRESHOLDS: Dict[str, Any] = {
    "max_checkpoint_bytes": 15_000_000,       # 15 MB FP32 ceiling
    "max_cpu_median_ms": 120.0,               # <120 ms CPU at 256x256
    "min_v3_validation_macro_iou": 0.82,      # v3_validation (25)
    "min_v3_test_macro_iou": 0.81,            # v3_test (7)
    "max_review_zip_fp": 0,                   # 0/20 review-zip FP
    "max_ss14_fp": 0,                         # 0/4 SS1-4 FP
    "min_masked_03_coverage": 0.50,           # masked_03 camo >= 50%
    "min_masked_04_coverage": 0.50,           # masked_04 dark-shadow black >= 50%
    "min_masked_05_coverage": 0.50,           # masked_05 stacked >= 50%
}

# Record tuple: (image_path, mask_path, valid_path_or_None, is_hard_negative, sample_tag)
RealRecord = Tuple[Path, Path, Optional[Path], bool, str]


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
    """Multi-scale ResUNet with ASPP context (width=32 -> ~11.26 MB FP32, <120 ms CPU)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 1, width: int = 32):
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
    """Exponential Moving Average over raw float weights (BatchNorm buffers copied)."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        raw = model.module if hasattr(model, "module") else model
        self.decay = float(decay)
        self.ema = copy.deepcopy(raw).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        raw = model.module if hasattr(model, "module") else model
        d = self.decay
        msd = raw.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(v.device, dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src.to(v.device))


# ---------------------------------------------------------------------------
# Shading, Texture & V3 Hard-Occlusion Synthesizers (256x256 RGB)
# ---------------------------------------------------------------------------
def _apply_shading(patch: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add directional lighting gradient + micro-texture to synthetic occluders."""
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    ang = _rfloat(rng, 0.0, 2.0 * math.pi)
    grad = ((xx - 128.0) * math.cos(ang) + (yy - 128.0) * math.sin(ang)) / 128.0
    amp = _rfloat(rng, 0.05, 0.22)
    noise = rng.normal(0.0, _rfloat(rng, 1.0, 5.0), size=(h, w, 1)).astype(np.float32)
    shaded = patch.astype(np.float32) * (1.0 + amp * grad[..., None]) + noise
    return np.clip(np.nan_to_num(shaded, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0).astype(np.uint8)


def _blend_patch(img: np.ndarray, patch: np.ndarray, mask: np.ndarray, sigma: float = 0.75) -> np.ndarray:
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), max(0.3, float(sigma)))[..., None]
    out = img.astype(np.float32) * (1.0 - alpha) + patch.astype(np.float32) * alpha
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0).astype(np.uint8)


def _generate_camo_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Generate woodland, urban/digital, striped, or speckled patterned cloth texture."""
    mode = _rint(rng, 0, 4)
    if mode == 0:
        # Woodland / olive-brown-black camo blobs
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
        # Digital pixelated camo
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
        # High-contrast diagonal/horizontal fabric pattern (paisley/stripe/plaid)
        base_col = np.array([_rint(rng, 25, 110), _rint(rng, 25, 110), _rint(rng, 25, 110)], dtype=np.uint8)
        alt_col = np.array([_rint(rng, 110, 215), _rint(rng, 110, 215), _rint(rng, 110, 215)], dtype=np.uint8)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        freq = _rfloat(rng, 0.14, 0.42)
        ang = _rfloat(rng, 0.0, math.pi)
        wave = np.sin((xx * math.cos(ang) + yy * math.sin(ang)) * freq)
        sel = (wave > _rfloat(rng, -0.25, 0.25))[..., None]
        canvas = np.where(sel, alt_col, base_col).astype(np.uint8)
    else:
        # Multi-frequency knit / mottled gaiter texture
        base = np.full((h, w, 3), [_rint(rng, 28, 120), _rint(rng, 30, 120), _rint(rng, 28, 115)], dtype=np.float32)
        low = cv2.resize(rng.normal(0.0, 28.0, size=(16, 16, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        weave_y = np.sin(np.arange(h, dtype=np.float32) * _rfloat(rng, 0.8, 1.8))[:, None, None] * _rfloat(rng, 4.0, 12.0)
        canvas = np.clip(base + low + weave_y, 0.0, 255.0).astype(np.uint8)
    return canvas


def _draw_clear_glasses(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Clear prescription glasses: thin dark rim target=1, lens interior strictly 0."""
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
    cv2.line(out, (lx + rw, ey - _rint(rng, 1, 5)), (rx - rw, ey - _rint(rng, 1, 5)), frame_col, thickness=thick, lineType=cv2.LINE_AA)
    cv2.line(rim_mask, (lx + rw, ey - 2), (rx - rw, ey - 2), 1, thickness=thick)
    cv2.line(out, (max(0, lx - rw - 16), ey - 2), (lx - rw, ey - 2), frame_col, thickness=max(1, thick - 1))
    cv2.line(out, (rx + rw, ey - 2), (min(255, rx + rw + 16), ey - 2), frame_col, thickness=max(1, thick - 1))

    lens_interior = np.zeros((256, 256), dtype=np.uint8)
    for cx in (lx, rx):
        cv2.ellipse(lens_interior, (cx, ey), (max(4, rw - thick - 1), max(4, rh - thick - 1)), 0, 0, 360, 1, thickness=-1)
    lens_b = lens_interior > 0
    tint_alpha = _rfloat(rng, 0.03, 0.12)
    tint_col = np.array([_rint(rng, 190, 245), _rint(rng, 195, 245), _rint(rng, 200, 250)], dtype=np.float32)
    out[lens_b] = np.clip(out[lens_b].astype(np.float32) * (1.0 - tint_alpha) + tint_col * tint_alpha, 0, 255).astype(np.uint8)
    combined = np.clip(mask | (rim_mask & (1 - lens_interior)), 0, 1).astype(np.uint8)
    return out, combined


def _draw_kn95_or_surgical_mask(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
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

    pal_roll = rng.random()
    if pal_roll < 0.34:
        base = np.array([_rint(rng, 218, 250), _rint(rng, 215, 248), _rint(rng, 205, 245)], dtype=np.uint8)
    elif pal_roll < 0.56:
        base = np.array([_rint(rng, 130, 185), _rint(rng, 185, 225), _rint(rng, 215, 250)], dtype=np.uint8)
    elif pal_roll < 0.85:
        v = _rint(rng, 12, 62)
        base = np.array([v, v, min(255, v + _rint(rng, 0, 8))], dtype=np.uint8)
    else:
        base = np.array([_rint(rng, 55, 220), _rint(rng, 55, 220), _rint(rng, 55, 220)], dtype=np.uint8)

    patch = np.full((256, 256, 3), base, dtype=np.uint8)
    if is_kn95:
        cv2.line(patch, (cx, int(pts[0, 1])), (cx, int(pts[4, 1])), tuple(max(0, int(c) - 26) for c in base), 1, cv2.LINE_AA)
    else:
        for py in range(int(pts[1, 1]) + 12, int(pts[4, 1]) - 8, _rint(rng, 10, 16)):
            cv2.line(patch, (cx - 60, py), (cx + 60, py), tuple(max(0, int(c) - 18) for c in base), 1)
    patch = _apply_shading(patch, m, rng)
    out = _blend_patch(out, patch, m, sigma=0.7)
    if rng.random() < 0.28:
        out, m = _draw_clear_glasses(out, m, rng)
    return out, m


def _draw_camo_balaclava(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """V3 target (masked_03): camo/patterned balaclava or neck gaiter covering lower/full face."""
    m = np.zeros((256, 256), dtype=np.uint8)
    full_hood = rng.random() < 0.50
    top_y = _rint(rng, 114, 146)
    cx = _rint(rng, 118, 138)
    pts = np.array([
        [_rint(rng, 22, 52), top_y + _rint(rng, 0, 16)],
        [cx, top_y - _rint(rng, 0, 10)],
        [_rint(rng, 204, 234), top_y + _rint(rng, 0, 16)],
        [_rint(rng, 215, 248), 255],
        [_rint(rng, 8, 42), 255],
    ], dtype=np.int32)
    cv2.fillPoly(m, [pts], 1)

    if full_hood:
        # Wrap upper hood over forehead and sides, leaving a realistic eye slit open
        cv2.ellipse(m, (cx, _rint(rng, 68, 86)), (_rint(rng, 92, 112), _rint(rng, 52, 72)), 0, 180, 360, 1, -1)
        # Side cheeks/ears wrapped
        cv2.rectangle(m, (max(0, cx - _rint(rng, 98, 114)), _rint(rng, 52, 78)), (max(8, cx - _rint(rng, 58, 72)), 210), 1, -1)
        cv2.rectangle(m, (min(248, cx + _rint(rng, 58, 72)), _rint(rng, 52, 78)), (min(255, cx + _rint(rng, 98, 114)), 210), 1, -1)
        # Carve out eye slit so eyes remain uncovered unless sunglasses are stacked later
        slit_y0 = _rint(rng, 90, 104)
        slit_y1 = slit_y0 + _rint(rng, 22, 36)
        slit_x0 = max(10, cx - _rint(rng, 52, 68))
        slit_x1 = min(246, cx + _rint(rng, 52, 68))
        cv2.rectangle(m, (slit_x0, slit_y0), (slit_x1, slit_y1), 0, -1)

    # Occasional nose/chin fold shadows
    tex = _generate_camo_texture(256, 256, rng)
    if rng.random() < 0.28:
        # Solid dark olive / tactical charcoal balaclava variant
        base = np.array([_rint(rng, 18, 48), _rint(rng, 22, 52), _rint(rng, 18, 42)], dtype=np.float32)
        tex = np.clip(tex.astype(np.float32) * 0.35 + base * 0.65, 0.0, 255.0).astype(np.uint8)
    for _ in range(_rint(rng, 1, 4)):
        y_fold = _rint(rng, 130, 235)
        cv2.line(tex, (_rint(rng, 20, 90), y_fold), (_rint(rng, 160, 236), y_fold + _rint(rng, -12, 13)),
                 (_rint(rng, 5, 25), _rint(rng, 5, 25), _rint(rng, 5, 25)), _rint(rng, 1, 3), cv2.LINE_AA)
    patch = _apply_shading(tex, m, rng)
    out = _blend_patch(img, patch, m, sigma=_rfloat(rng, 0.6, 1.1))
    return out, m


def _draw_dark_shadow_black_mask(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """V3 target (masked_04): black cloth mask inside crushed dark-shadow illumination."""
    out = img.copy()
    m = np.zeros((256, 256), dtype=np.uint8)
    cx = _rint(rng, 114, 142)
    top_y = _rint(rng, 116, 144)
    bot_y = _rint(rng, 204, 238)
    hw = _rint(rng, 48, 70)
    pts = np.array([
        [cx - hw, top_y + _rint(rng, 4, 14)],
        [cx, top_y],
        [cx + hw, top_y + _rint(rng, 4, 14)],
        [cx + int(hw * 0.90), bot_y - _rint(rng, 12, 24)],
        [cx, bot_y],
        [cx - int(hw * 0.90), bot_y - _rint(rng, 12, 24)],
    ], dtype=np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 4, 251)
    pts[:, 1] = np.clip(pts[:, 1], 80, 252)
    cv2.fillPoly(m, [pts], 1)

    # Very dark charcoal/matte-black cloth with subtle fabric grain & seam line
    v = _rint(rng, 4, 34)
    base = np.array([v, v, min(255, v + _rint(rng, 0, 6))], dtype=np.uint8)
    patch = np.full((256, 256, 3), base, dtype=np.uint8)
    cv2.line(patch, (cx, int(pts[1, 1])), (cx, int(pts[4, 1])), (max(0, v - 5), max(0, v - 5), max(0, v - 4)), 1, cv2.LINE_AA)
    patch = _apply_shading(patch, m, rng)
    out = _blend_patch(out, patch, m, sigma=_rfloat(rng, 0.7, 1.4))

    # Crush shadow strongly across lower/side face so skin and mask share near-zero luminance
    out = _apply_dark_shadow_crush(out, rng, heavy=True)
    return out, m


def _apply_dark_shadow_crush(img: np.ndarray, rng: np.random.Generator, heavy: bool = False) -> np.ndarray:
    """Apply realistic CCTV directional shadow crush + low-light gamma + sensor grain."""
    f = img.astype(np.float32) / 255.0
    yy, xx = np.mgrid[:256, :256].astype(np.float32)
    ang = _rfloat(rng, 0.0, 2.0 * math.pi)
    grad = ((xx - 128.0) * math.cos(ang) + (yy - 128.0) * math.sin(ang)) / 128.0
    shadow_floor = _rfloat(rng, 0.14, 0.42) if heavy else _rfloat(rng, 0.25, 0.62)
    shadow_map = np.clip(shadow_floor + (1.0 - shadow_floor) * (grad * 0.5 + 0.5), shadow_floor, 1.0)[..., None]
    gamma = _rfloat(rng, 1.45, 2.55) if heavy else _rfloat(rng, 1.25, 2.10)
    f = np.power(np.clip(f, 0.0, 1.0), gamma) * shadow_map
    # Subtle low-light chroma shift (blue/green surveillance cast) + shot noise
    cast = np.array([
        _rfloat(rng, 0.88, 1.08),
        _rfloat(rng, 0.90, 1.08),
        _rfloat(rng, 0.90, 1.14),
    ], dtype=np.float32)
    noise = rng.normal(0.0, _rfloat(rng, 0.01, 0.045), size=f.shape).astype(np.float32)
    f = np.clip(f * cast + noise, 0.0, 1.0)
    return (f * 255.0).astype(np.uint8)


def _draw_cap_or_visor(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Baseball cap / helmet visor covering forehead/top-rim and casting brow shadow."""
    out = img.copy()
    cap_m = np.zeros((256, 256), dtype=np.uint8)
    brim_y = _rint(rng, 58, 90)
    cx = _rint(rng, 118, 138)
    hw = _rint(rng, 78, 108)
    pts = np.array([
        [0, 0],
        [255, 0],
        [255, brim_y + _rint(rng, -6, 12)],
        [cx + hw, brim_y + _rint(rng, 2, 18)],
        [cx, brim_y + _rint(rng, 8, 22)],
        [cx - hw, brim_y + _rint(rng, 2, 18)],
        [0, brim_y + _rint(rng, -6, 12)],
    ], dtype=np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, 255)
    pts[:, 1] = np.clip(pts[:, 1], 0, 120)
    cv2.fillPoly(cap_m, [pts], 1)

    if rng.random() < 0.35:
        patch = _generate_camo_texture(256, 256, rng)
    else:
        v = _rint(rng, 10, 78)
        base = np.array([v, min(255, v + _rint(rng, 0, 12)), min(255, v + _rint(rng, 0, 18))], dtype=np.uint8)
        patch = np.full((256, 256, 3), base, dtype=np.uint8)
    patch = _apply_shading(patch, cap_m, rng)
    out = _blend_patch(out, patch, cap_m, sigma=0.9)

    # Cast realistic brim shadow immediately beneath visor (NOT added to mask!)
    yy = np.arange(256, dtype=np.float32)[:, None]
    sh_drop = np.clip((yy - float(brim_y)) / max(1.0, float(_rint(rng, 18, 38))), 0.0, 1.0)
    sh_gain = (0.55 + 0.45 * sh_drop)[..., None]
    under_mask = (yy >= float(brim_y)) & (yy <= float(brim_y + 42))
    out_f = out.astype(np.float32)
    out_f = np.where(under_mask[..., None], out_f * sh_gain, out_f)
    out = np.clip(out_f, 0.0, 255.0).astype(np.uint8)

    combined = np.clip(mask | cap_m, 0, 1).astype(np.uint8)
    return out, combined


def _draw_stacked_cctv_occlusion(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """V3 target (masked_05): stacked balaclava/mask + opaque/reflective sunglasses + cap/visor."""
    if rng.random() < 0.65:
        out, m1 = _draw_camo_balaclava(img, rng)
    elif rng.random() < 0.55:
        out, m1 = _draw_dark_shadow_black_mask(img, rng)
    else:
        out, m1 = _draw_kn95_or_surgical_mask(img, rng)
    out, m2 = _draw_opaque_sunglasses(out, rng)
    mask = np.clip(m1 | m2, 0, 1).astype(np.uint8)
    if rng.random() < 0.72:
        out, mask = _draw_cap_or_visor(out, mask, rng)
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


def _draw_opaque_sunglasses(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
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

    reflective = rng.random() < 0.50
    if reflective:
        base = np.array([_rint(rng, 50, 115), _rint(rng, 80, 150), _rint(rng, 40, 105)], dtype=np.uint8)
    else:
        v = _rint(rng, 8, 48)
        base = np.array([v, v, min(255, v + _rint(rng, 0, 10))], dtype=np.uint8)
    patch = _apply_shading(np.full((256, 256, 3), base, dtype=np.uint8), m, rng)

    if reflective:
        for cx in (lx, rx):
            gx = cx + _rint(rng, -6, 7)
            gy = ey + _rint(rng, -6, 5)
            cv2.ellipse(
                patch,
                (gx, gy),
                (_rint(rng, 8, 16), _rint(rng, 5, 11)),
                _rint(rng, -20, 21),
                0,
                360,
                (_rint(rng, 220, 255), _rint(rng, 230, 255), _rint(rng, 180, 245)),
                -1,
            )
        if rng.random() < 0.40:
            wing_side = -1 if rng.random() < 0.5 else 1
            wx0 = max(4, lx - rw - _rint(rng, 18, 38)) if wing_side < 0 else (rx + rw - 2)
            wx1 = (lx - rw + 2) if wing_side < 0 else min(252, rx + rw + _rint(rng, 18, 38))
            wy0 = max(65, ey - _rint(rng, 8, 15))
            wy1 = min(145, ey + _rint(rng, 8, 16))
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
    img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """H.264/HEVC-style macroblocks, gamma jitter, moire/scanlines, JPEG/blur, #808080 letterbox."""
    out = img.copy()
    valid = np.ones((256, 256), dtype=np.uint8)

    # 1. Gamma + gain/bias jitter (low-light surveillance dynamics)
    if rng.random() < 0.55:
        gamma = _rfloat(rng, 0.72, 1.85)
        gain = _rfloat(rng, 0.78, 1.22)
        bias = _rfloat(rng, -18.0, 18.0)
        f = np.power(np.clip(out.astype(np.float32) / 255.0, 0.0, 1.0), gamma) * 255.0
        out = np.clip(f * gain + bias, 0.0, 255.0).astype(np.uint8)

    # 2. Screen moire / scanline banding (camera-recording-monitor CCTV captures)
    if rng.random() < 0.25:
        yy, xx = np.mgrid[:256, :256].astype(np.float32)
        ang = _rfloat(rng, 0.0, math.pi)
        freq = _rfloat(rng, 0.45, 1.65)
        amp = _rfloat(rng, 3.0, 13.0)
        phase = _rfloat(rng, 0.0, 2.0 * math.pi)
        stripe = np.sin((xx * math.cos(ang) + yy * math.sin(ang)) * freq + phase) * amp
        out = np.clip(out.astype(np.float32) + stripe[..., None], 0.0, 255.0).astype(np.uint8)

    # 3. H.264/HEVC-like macroblock quantization & chroma subsampling simulation
    if rng.random() < 0.42:
        block = _rint(rng, 4, 16)
        small_w = max(8, 256 // block)
        if rng.random() < 0.5:
            # Coarse luma/chroma blockiness mixed with original to mimic bitrate starvation
            blk_img = cv2.resize(cv2.resize(out, (small_w, small_w), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_NEAREST)
            mix = _rfloat(rng, 0.18, 0.55)
            out = np.clip(out.astype(np.float32) * (1.0 - mix) + blk_img.astype(np.float32) * mix, 0.0, 255.0).astype(np.uint8)
        else:
            # YCrCb 4:2:0 heavy chroma bleed
            ycrcb = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
            cw = max(16, 256 // _rint(rng, 2, 6))
            for ch in (1, 2):
                ycrcb[:, :, ch] = cv2.resize(cv2.resize(ycrcb[:, :, ch], (cw, cw), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_LINEAR)
            out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

    # 4. Gaussian / downscale blur
    if rng.random() < 0.38:
        if rng.random() < 0.5:
            k = _rint(rng, 1, 3) * 2 + 1
            out = cv2.GaussianBlur(out, (k, k), _rfloat(rng, 0.5, 2.1))
        else:
            sz = _rint(rng, 48, 160)
            out = cv2.resize(cv2.resize(out, (sz, sz), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_LINEAR)

    # 5. Low-bitrate JPEG (or WebP fallback) compression artifacts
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

    # 6. Optional #808080 letterbox strips (mask & valid both zeroed)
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

    return out, mask, valid


def synthesize_occluded_sample_v3(
    clean_rgb256: np.ndarray,
    rng: np.random.Generator,
    force_family: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Generate one V3 synthetic pair. Returns (rgb256, mask01, valid01, is_hard_negative)."""
    mask = np.zeros((256, 256), dtype=np.uint8)
    is_hard_neg = False
    fam = force_family
    if fam is None:
        roll = rng.random()
        if roll < 0.11:
            fam = "clean_neg"
        elif roll < 0.17:
            fam = "clear_glasses_neg"
        elif roll < 0.24:
            fam = "dark_shadow_neg"
        elif roll < 0.38:
            fam = "kn95_surgical"
        elif roll < 0.54:
            fam = "camo_balaclava"
        elif roll < 0.68:
            fam = "dark_shadow_black_mask"
        elif roll < 0.81:
            fam = "stacked_cctv"
        elif roll < 0.88:
            fam = "half_face_paper"
        elif roll < 0.94:
            fam = "opaque_sunglasses"
        elif roll < 0.97:
            fam = "hand_or_object"
        else:
            fam = "scarf_or_censor"

    if fam == "clean_neg":
        img = clean_rgb256.copy()
        is_hard_neg = True
    elif fam == "clear_glasses_neg":
        img, mask = _draw_clear_glasses(clean_rgb256, mask, rng)
        is_hard_neg = True
    elif fam == "dark_shadow_neg":
        img = _apply_dark_shadow_crush(clean_rgb256, rng, heavy=rng.random() < 0.55)
        is_hard_neg = True
    elif fam == "kn95_surgical":
        img, mask = _draw_kn95_or_surgical_mask(clean_rgb256, rng)
    elif fam == "camo_balaclava":
        img, mask = _draw_camo_balaclava(clean_rgb256, rng)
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

    img, mask, valid = _apply_cctv_degradations(img, mask, rng)
    return img, mask, valid, is_hard_neg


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
    """Confine manifest-supplied paths strictly inside base_dir (CWE-22 guard)."""
    if not raw_rel or not isinstance(raw_rel, str):
        return None
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / raw_rel).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise RuntimeError(f"Manifest path escapes dataset root {base_resolved}: {raw_rel!r}")
    return candidate


def _record_leakage_keys(rec: Dict[str, Any], img_p: Path) -> Set[str]:
    """Keys checked against validation/test to enforce strict zero leakage."""
    keys: Set[str] = set()
    for field in ("source_sha256", "image_sha256", "group"):
        val = rec.get(field)
        if val:
            keys.add(f"{field}:{str(val)}")
    if img_p.is_file():
        keys.add(f"content_sha256:{_file_sha256(img_p)}")
    return keys


def _record_dedup_keys(rec: Dict[str, Any], img_p: Path) -> Set[str]:
    """Keys used to deduplicate train records without collapsing cohort group tags."""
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
    """Load strictly split=='train' records with deduplication & zero val/test leakage check."""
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
            # STRICT ZERO LEAKAGE: only train split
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
            items.append((img_p, mask_p, valid_p, is_hard_neg, str(rec.get("audit_stratum") or "")))

    if not items:
        raise RuntimeError(f"No train items found under {[str(d) for d in dirs]}")
    stats = {
        "train_kept": len(items),
        "dedup_skipped": skipped_dup,
        "leakage_blocked": skipped_leak,
        "forbidden_val_test_keys": len(forbidden_keys),
    }
    return items, stats


def load_real_eval_records(v3_dir: Path, split: str) -> List[Tuple[Path, Path, Optional[Path], Dict[str, Any]]]:
    """Read-only loader for --evaluate-gate ONLY (never called by training loop)."""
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
# Dataset & Loss Functions (BCE + SoftDice + Lovasz-Hinge + Sobel Boundary)
# ---------------------------------------------------------------------------
class CoveringDetectorV3Dataset(Dataset):
    def __init__(
        self,
        real_items: List[RealRecord],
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
        if rng.random() < 0.60:
            ang = _rfloat(rng, -10.0, 10.0)
            sc = _rfloat(rng, 0.91, 1.09)
            tx = _rfloat(rng, -14.0, 14.0)
            ty = _rfloat(rng, -14.0, 14.0)
            M = cv2.getRotationMatrix2D((127.5, 127.5), ang, sc)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
            mask = cv2.warpAffine(mask, M, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = cv2.warpAffine(valid, M, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if rng.random() < 0.48:
            img, mask, valid = _apply_cctv_degradations(img, mask, rng)
        return img, mask, valid

    def __getitem__(self, idx: int):
        if self.is_train:
            rng = np.random.default_rng(self.base_seed + idx * 10007 + random.randint(0, 999999))
        else:
            rng = np.random.default_rng(self.base_seed + idx * 7919)

        if idx < self.n_real_expanded:
            img_p, mask_p, valid_p, is_uncov, _ = self.real_items[idx % len(self.real_items)]
            with Image.open(img_p) as im:
                img = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR))
            with Image.open(mask_p) as im:
                mask = (np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8)
            if valid_p is not None and valid_p.is_file():
                with Image.open(valid_p) as im:
                    valid = (np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8)
            else:
                valid = np.ones((256, 256), dtype=np.uint8)
            if self.is_train:
                img, mask, valid = self._augment_pair(img, mask, valid, rng)
            is_hard_neg = is_uncov
        else:
            c_idx = idx - self.n_real_expanded
            with Image.open(self.cohort_paths[c_idx]) as im:
                img = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR))
            if self.is_train and rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
            img, mask, valid, is_hard_neg = synthesize_occluded_sample_v3(img, rng)

        x = torch.from_numpy(img.astype(np.float32) / np.float32(255.0)).permute(2, 0, 1)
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


class CombinedCoveringLossV3(nn.Module):
    def __init__(self, pos_weight: float = 1.2):
        super().__init__()
        self.pos_weight = float(pos_weight)
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        sy = sx.transpose(2, 3).contiguous()
        self.register_buffer("sobel_x", sx)
        self.register_buffer("sobel_y", sy)

    def _edge_mag(self, t: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(t, self.sobel_x.to(dtype=t.dtype), padding=1)
        gy = F.conv2d(t, self.sobel_y.to(dtype=t.dtype), padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, hn_weight: torch.Tensor) -> torch.Tensor:
        logits_f = torch.nan_to_num(logits.float(), nan=0.0, posinf=20.0, neginf=-20.0)
        target_f = target.float()
        valid_f = valid.float()
        pos_w = torch.where(target_f > 0.5, logits_f.new_tensor(self.pos_weight), logits_f.new_tensor(1.0))
        bce_map = F.binary_cross_entropy_with_logits(logits_f, target_f, reduction="none") * pos_w * valid_f
        w_sample = hn_weight.float().view(-1, 1, 1, 1)
        bce = (bce_map * w_sample).sum() / (valid_f * w_sample).sum().clamp(min=1.0)

        probs = torch.sigmoid(logits_f) * valid_f
        tgt = target_f * valid_f
        inter = (probs * tgt).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + tgt.sum(dim=(1, 2, 3))
        has_fg = tgt.sum(dim=(1, 2, 3)) > 10.0
        dice = (1.0 - (2.0 * inter[has_fg] + 1.0) / (denom[has_fg] + 1.0)).mean() if has_fg.any() else (logits_f.sum() * 0.0)

        lov_losses = []
        for i in range(logits_f.shape[0]):
            vm = valid_f[i, 0] > 0.5
            if vm.any():
                lov_losses.append(_lovasz_hinge_flat(logits_f[i, 0][vm], target_f[i, 0][vm]))
        lovasz = torch.stack(lov_losses).mean() if lov_losses else (logits_f.sum() * 0.0)

        edge_pred = self._edge_mag(torch.sigmoid(logits_f))
        edge_gt = self._edge_mag(target_f)
        edge_loss = (torch.abs(edge_pred - edge_gt) * valid_f).sum() / valid_f.sum().clamp(min=1.0)

        total = 0.40 * bce + 0.30 * dice + 0.15 * lovasz + 0.15 * edge_loss
        return torch.nan_to_num(total, nan=0.0, posinf=10.0, neginf=0.0)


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


def export_portable_checkpoint(model: nn.Module, out_path: Path, width: int, meta: Dict[str, Any]) -> Dict[str, Any]:
    raw_model = model.module if hasattr(model, "module") else model
    params = {k: torch.nan_to_num(v.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0).contiguous()
              for k, v in raw_model.state_dict().items()}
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
    model_cpu = model.cpu().float().eval().requires_grad_(False)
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


@torch.no_grad()
def evaluate_internal(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    tot_inter = 0.0
    tot_union = 0.0
    fp_clear = 0
    n_clear = 0
    ious: List[float] = []
    for x, y, v, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        v = v.to(device, non_blocking=True)
        raw_probs = torch.sigmoid(model(x))
        if not bool(torch.isfinite(raw_probs).all()):
            raise RuntimeError("Non-finite probability prediction during internal evaluation.")
        probs = raw_probs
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
        probs = raw_probs
        pred = (probs >= 0.5).astype(np.float32) * valid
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
# Modes: Fuzz, CPU Smoke Test, Promotion Gate, Training
# ---------------------------------------------------------------------------
def run_fuzz_test(num_seeds: int) -> int:
    dummy = np.full((256, 256, 3), (175, 136, 112), dtype=np.uint8)
    families = [
        None,
        "clean_neg",
        "clear_glasses_neg",
        "dark_shadow_neg",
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
        img, m, v, is_hn = synthesize_occluded_sample_v3(dummy, rng, force_family=fam)
        assert img.shape == (256, 256, 3) and img.dtype == np.uint8
        assert np.isfinite(img).all()
        assert m.shape == (256, 256) and m.dtype == np.uint8 and set(np.unique(m).tolist()).issubset({0, 1})
        assert v.shape == (256, 256) and v.dtype == np.uint8 and set(np.unique(v).tolist()).issubset({0, 1})
        if fam in ("clean_neg", "dark_shadow_neg"):
            assert is_hn and int(m.sum()) == 0
        key = fam or "random"
        counts[key] = counts.get(key, 0) + 1
    dt = time.perf_counter() - t0
    print(f"[FUZZ PASS] {num_seeds} seeds across {len(families)} modes succeeded with 0 errors in {dt:.2f}s", flush=True)
    return 0


def run_cpu_smoke_test(width: int = 32) -> int:
    t0 = time.perf_counter()
    cd = _import_covering_detector()
    with tempfile.TemporaryDirectory(prefix="dgp_v3_smoke_") as tmp:
        root = Path(tmp)
        v3_dir = root / "v3"
        coh_dir = root / "cohort"
        out_dir = root / "out"
        (v3_dir / "images").mkdir(parents=True)
        (v3_dir / "masks").mkdir(parents=True)
        (v3_dir / "valid").mkdir(parents=True)
        (coh_dir / "train").mkdir(parents=True)

        rng = np.random.default_rng(7)
        records = []
        for i, split in enumerate(("train", "train", "validation", "test")):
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
            })
        (v3_dir / "manifest.json").write_text(json.dumps({"supported_records": records}), encoding="utf-8")

        coh_samples = []
        for i in range(4):
            img_arr = rng.integers(40, 210, size=(256, 256, 3), dtype=np.uint8)
            rel = f"train/c{i}.png"
            Image.fromarray(img_arr).save(coh_dir / rel)
            coh_samples.append({"path": rel, "split": "train"})
        (coh_dir / "manifest.json").write_text(json.dumps({"samples": coh_samples}), encoding="utf-8")

        real_train, data_stats = load_real_train_records(v3_dir)
        assert data_stats["train_kept"] == 2 and data_stats["forbidden_val_test_keys"] >= 4
        coh_train, _ = load_cohort_splits(coh_dir)

        ds = CoveringDetectorV3Dataset(real_train, coh_train, real_oversample=1, is_train=True, seed=42)
        loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)

        device = torch.device("cpu")
        model = ResUNetV2(in_ch=3, out_ch=1, width=width).to(device)
        ema = ModelEMA(model, decay=0.99)
        criterion = CombinedCoveringLossV3().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        losses: List[float] = []
        model.train()
        for step, (x, y, v, hn) in enumerate(loader):
            if step >= 2:
                break
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y, v, hn)
            assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss}"
            loss.backward()
            opt.step()
            ema.update(model)
            losses.append(round(float(loss.item()), 5))

        ckpt_path = out_dir / "covering_detector_segmenter_v3_smoke.pth"
        info = export_portable_checkpoint(ema.ema, ckpt_path, width=width, meta={"mode": "cpu_smoke_test"})
        assert info["bytes"] <= GATE_THRESHOLDS["max_checkpoint_bytes"], (
            f"Checkpoint exceeds 15 MB ceiling: {info['bytes']} bytes"
        )

        # Reload using production unpinned loader contract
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
        "checkpoint_bytes": info["bytes"],
        "checkpoint_mib": info["mib"],
        "tensor_count": info["tensor_count"],
        "logical_state_sha256": info["logical_state_sha256"][:16],
        "zero_leakage_stats": data_stats,
        "reload_contract": "covering_detector.load_segmenter_v2_unpinned",
        "latency": bench,
        "elapsed_sec": elapsed,
    }
    print("[CPU SMOKE PASS] " + json.dumps(summary, indent=2), flush=True)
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


def _build_lr(epoch: int, total_epochs: int, warmup_epochs: int, base_lr: float, min_lr: float) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return base_lr * (float(epoch) / float(max(1, warmup_epochs)))
    prog = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    prog = max(0.0, min(1.0, prog))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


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

    real_train, data_stats = load_real_train_records(args.v3_dir, ext_dirs=ext_dirs)
    cohort_train, cohort_val = load_cohort_splits(args.cohort_dir)
    print(
        f"[DATA] real_train={len(real_train)} ({args.real_oversample}x={len(real_train)*args.real_oversample}) "
        f"dedup_skipped={data_stats['dedup_skipped']} forbidden_val_test_keys={data_stats['forbidden_val_test_keys']} "
        f"cohort_train={len(cohort_train)} cohort_val={len(cohort_val)}",
        flush=True,
    )

    train_ds = CoveringDetectorV3Dataset(
        real_train, cohort_train, real_oversample=args.real_oversample, is_train=True, seed=args.seed
    )
    val_ds = CoveringDetectorV3Dataset(
        [], cohort_val, real_oversample=1, is_train=False, seed=args.seed + 777
    )
    use_cuda = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
    )

    device = torch.device("cuda" if use_cuda else "cpu")
    base_model = ResUNetV2(in_ch=3, out_ch=1, width=args.width).to(device)
    n_params = sum(p.numel() for p in base_model.parameters())
    print(
        f"[MODEL] ResUNetV2(width={args.width}) params={n_params:,} ({n_params*4/1e6:.2f} MB FP32) "
        f"device={device} gpus={torch.cuda.device_count()} amp={use_cuda}",
        flush=True,
    )

    model: nn.Module = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model
    ema = ModelEMA(base_model, decay=args.ema_decay)
    criterion = CombinedCoveringLossV3(pos_weight=1.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = args.out_dir / "resume_state.pt"
    start_epoch = 1
    best_score = -1.0
    history: List[Dict[str, Any]] = []

    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        raw = model.module if hasattr(model, "module") else model
        raw.load_state_dict(ckpt["model"])
        ema.ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if use_cuda and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        raw_best = ckpt.get("best_score", -1.0)
        best_score = (
            float(raw_best)
            if isinstance(raw_best, (int, float)) and not isinstance(raw_best, bool) and math.isfinite(float(raw_best))
            else -1.0
        )
        history = list(ckpt.get("history", []))
        print(f"[RESUME] Resumed from {args.resume} at epoch {start_epoch} (best_score={best_score:.4f})", flush=True)

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        lr_now = _build_lr(epoch, args.epochs, args.warmup_epochs, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        model.train()
        loss_sum = 0.0
        steps = 0
        for x, y, v, hn in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            v = v.to(device, non_blocking=True)
            hn = hn.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(x)
                loss = criterion(logits, y, v, hn)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            loss_sum += float(loss.item())
            steps += 1

        ema_eval_model = ema.ema.to(device)
        val_raw = evaluate_internal(model, val_loader, device)
        val_ema = evaluate_internal(ema_eval_model, val_loader, device)
        score_raw = val_raw["macro_iou"] - 0.30 * val_raw["clear_fp_rate"]
        score_ema = val_ema["macro_iou"] - 0.30 * val_ema["clear_fp_rate"]
        use_ema = score_ema >= score_raw
        val_best = val_ema if use_ema else val_raw
        score = max(score_raw, score_ema)

        row = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(1, steps), 4),
            "val_macro_iou": round(val_best["macro_iou"], 4),
            "val_micro_iou": round(val_best["micro_iou"], 4),
            "val_clear_fp_rate": round(val_best["clear_fp_rate"], 4),
            "picked": "ema" if use_ema else "raw",
            "lr": round(lr_now, 6),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        history.append(row)
        print(
            f"[EP {epoch:02d}/{args.epochs}] loss={row['train_loss']:.4f} "
            f"val_iou={row['val_macro_iou']:.4f} micro={row['val_micro_iou']:.4f} "
            f"clear_fp={row['val_clear_fp_rate']:.3f} ({row['picked']}) lr={row['lr']:.6f} t={row['elapsed_sec']}s",
            flush=True,
        )

        if score > best_score:
            best_score = score
            winner = ema.ema if use_ema else model
            best_info = export_portable_checkpoint(
                winner,
                args.out_dir / "covering_detector_segmenter_v3.pth",
                width=args.width,
                meta={
                    "best_epoch": epoch,
                    "picked": row["picked"],
                    "best_val": val_best,
                    "data_stats": data_stats,
                    "gate_thresholds": GATE_THRESHOLDS,
                },
            )
            (args.out_dir / "best_summary.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")

        raw_state = (model.module if hasattr(model, "module") else model).state_dict()
        torch.save(
            {
                "epoch": epoch,
                "model": {k: v.detach().cpu() for k, v in raw_state.items()},
                "ema": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if use_cuda else {},
                "best_score": best_score,
                "history": history,
            },
            resume_path,
        )

    (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[DONE] Best score={best_score:.4f} saved to {args.out_dir / 'covering_detector_segmenter_v3.pth'}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Covering Detector V3 (ResUNetV2-w32) Kaggle 2xT4 trainer & promotion gate")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--fuzz-seeds", type=int, default=0)
    parser.add_argument("--evaluate-gate", type=Path, default=None)
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional JSON with review_zip_fp, ss14_fp, masked_03/04/05_coverage")
    parser.add_argument("--v3-dir", type=Path, default=None)
    parser.add_argument("--ext-dir", type=Path, default=None, help="Optional detector_training_extension_v2 dir (train split only, deduped)")
    parser.add_argument("--hard-pos-dir", type=Path, default=None, help="Optional future hard-positive train manifest dir")
    parser.add_argument("--cohort-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("out_v3"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--real-oversample", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--ema-decay", type=float, default=0.995)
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
