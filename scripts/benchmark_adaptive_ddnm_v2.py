#!/usr/bin/env python3
"""Adaptive DDNM v2 Zero-Training Ablation Harness (CPU FP32).

Evaluates period-adaptive DDNM sigma, feathered macro-block projection,
YCbCr luma damping, edge-preserving anti-ringing guard, and (if required for
the Compound JPEG+Mosaic SSIM7 gate) blind JPEG-aware pre-filter stabilization
against the frozen 88-case cohort from `outputs/pixelation_ablation_v1/`.

Key importable pure functions (reusable by Phase 3 runtime promotion & tests):
- `cell_average_project_fast(img, grid_params)`
- `compute_block_consistency_fast(pred_rgb, y_obs_rgb, grid_params)`
- `detect_mosaic_jpeg_blockiness(obs_rgb, grid_params)`
- `compute_adaptive_ddnm_sigma(period_px, *, jpeg_detected=False)`
- `adaptive_ddnm_post_project(x_cf, y_obs, grid_params, variant, *, jpeg_detected=False)`
- `jpeg_aware_prefilter_prep(obs_rgb, *, pixelation_detected, clean_control=False, grid_params=None, jpeg_detected=False, mode="gauss_035p")`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
INTEGRATED_APP_ROOT = REPO_ROOT / "integrated_app"

V1_OUTPUT_DIR = REPO_ROOT / "outputs" / "pixelation_ablation_v1"
V1_MANIFEST_PATH = V1_OUTPUT_DIR / "cohort_manifest.json"
V1_RECEIPT_PATH = V1_OUTPUT_DIR / "ablation_receipt.json"

OUTPUT_DIR = REPO_ROOT / "outputs" / "pixelation_ablation_v2"
CONTACT_SHEET_DIR = OUTPUT_DIR / "contact_sheets"
CACHE_DIR = OUTPUT_DIR / "_cache"
TILES_DIR = CONTACT_SHEET_DIR / "_tiles"

CANVAS_SIZE = 256
STRATA_ORDER: Tuple[str, ...] = (
    "Fine (P<=4)",
    "Medium (P=6-8)",
    "Fractional (P=4.5,7.5)",
    "Coarse (P=12-16)",
    "Compound (JPEG+Mosaic)",
)
CONTACT_STRATA_LABELS: Dict[str, str] = {
    "p4": "fine_p4",
    "p8": "medium_p8",
    "p16": "coarse_p16",
    "compound_jpeg_p8": "compound_jpeg_p8",
}

V2_PURE_POST_VARIANTS: Tuple[str, ...] = (
    "v2a_period_sigma",
    "v2b_feathered_ddnm",
    "v2c_luma_damped_ddnm",
    "v2d_hybrid_unsharp_guard",
)

# Calibrated bilateral-guarded period-adaptive DDNM specs (paired with blind blend_50 JPEG prefilter)
V2G_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "v2g_f085_m075_c070_bilat",
        "sigma_fine": 0.85, "sigma_medium": 0.75, "sigma_coarse": 0.70,
        "sigma_jpeg_mult": 0.75, "feather_enabled": True, "feather_min_period": 10.0,
        "bilateral_enabled": True, "bilateral_min_period": 10.0,
    },
    {
        "name": "v2g_f085_m075_c075_bilat",
        "sigma_fine": 0.85, "sigma_medium": 0.75, "sigma_coarse": 0.75,
        "sigma_jpeg_mult": 0.75, "feather_enabled": True, "feather_min_period": 10.0,
        "bilateral_enabled": True, "bilateral_min_period": 10.0,
    },
    {
        "name": "v2g_f090_m080_c075_bilat",
        "sigma_fine": 0.90, "sigma_medium": 0.80, "sigma_coarse": 0.75,
        "sigma_jpeg_mult": 0.75, "feather_enabled": True, "feather_min_period": 10.0,
        "bilateral_enabled": True, "bilateral_min_period": 10.0,
    },
    {
        "name": "v2g_f085_m075_c070_bilat_uf",
        "sigma_fine": 0.85, "sigma_medium": 0.75, "sigma_coarse": 0.70,
        "sigma_jpeg_mult": 0.75, "feather_enabled": False, "feather_min_period": 10.0,
        "bilateral_enabled": True, "bilateral_min_period": 10.0,
    },
    {
        "name": "v2g_f090_m080_c080_bilat_uf",
        "sigma_fine": 0.90, "sigma_medium": 0.80, "sigma_coarse": 0.80,
        "sigma_jpeg_mult": 0.75, "feather_enabled": False, "feather_min_period": 10.0,
        "bilateral_enabled": True, "bilateral_min_period": 10.0,
    },
    {
        "name": "v2g_f090_m075_c075_bilat_j070",
        "sigma_fine": 0.90, "sigma_medium": 0.75, "sigma_coarse": 0.75,
        "sigma_jpeg_mult": 0.70, "feather_enabled": False, "feather_min_period": 10.0,
        "bilateral_enabled": True, "bilateral_min_period": 10.0,
    },
)

# Frozen Phase 2 selection gates (against v1 arm1_bspline_ddnm_075 baseline)
GATE_TARGETS: Dict[str, float] = {
    "all_degraded_arcface_min": 0.6006,
    "all_degraded_mae_max": 0.0316,
    "coarse_ringing_lt": 0.4151,
    "compound_ssim7_min": 0.7430,
    "clean_mae_exact": 0.0,
    "post_ms_p95_max": 500.0,
}

# Adaptive DDNM v2 hyperparameters (exported for Phase 3 parity)
SIGMA_FINE = 0.80        # P <= 5.0
SIGMA_MEDIUM = 0.70      # 5.0 < P <= 9.0
SIGMA_COARSE = 0.40      # P > 9.0
SIGMA_JPEG_MULT = 0.75   # applied when blind JPEG detector fires
FEATHER_MIN_PERIOD = 8.0
FEATHER_SIGMA_RATIO = 0.25
LUMA_DAMP_MIN_PERIOD = 10.0
LUMA_DAMP_MULT = 0.50
BILATERAL_MIN_PERIOD = 10.0
BILATERAL_DIAMETER = 7
BILATERAL_SIGMA_COLOR = 14.0 / 255.0
BILATERAL_SIGMA_SPACE_RATIO = 0.28
JPEG_PREFILTER_GAUSS_RATIO = 0.35

# Blind JPEG detector thresholds (zero GT leakage)
JPEG_CORE_STD_THRESH = 0.45
JPEG_CORE_NONFLAT_FRAC_THRESH = 0.15
JPEG_CORE_STD_DCT_CORROBORATE_THRESH = 0.25
JPEG_DCT8_RATIO_THRESH = 1.18


def _ensure_paths() -> None:
    """Keep integrated_app first for runtime.py origin checks; scripts for v1 imports."""
    ia = str(INTEGRATED_APP_ROOT)
    sc = str(SCRIPTS_DIR)
    rt = str(REPO_ROOT)
    if ia in sys.path:
        sys.path.remove(ia)
    sys.path.insert(0, ia)
    if sc not in sys.path:
        sys.path.append(sc)
    if rt not in sys.path:
        sys.path.append(rt)


_ensure_paths()
import benchmark_pixelation_ablation_v1 as v1  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _to_float01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / np.float32(255.0)
    arr_f = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr_f).all():
        raise ValueError("Non-finite values in image array.")
    return arr_f


def _to_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr
    arr_f = _to_float01(arr)
    return np.clip(np.rint(arr_f * np.float32(255.0)), 0, 255).astype(np.uint8)


def _floor_uint8(img_f: np.ndarray) -> np.ndarray:
    """Repository delivery convention: clip [0, 1], floor(float32 * 255)."""
    arr = np.asarray(img_f, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite float image encountered.")
    return np.floor(np.clip(arr, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)


def _cell_partition_arrays(length: int, period: float, phi: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (starts, lengths) intp arrays matching v1._cell_pixel_partition exactly."""
    slices = v1._cell_pixel_partition(length, period, phi)
    starts = np.fromiter((s[0] for s in slices), dtype=np.intp, count=len(slices))
    lengths = np.fromiter((s[1] - s[0] for s in slices), dtype=np.intp, count=len(slices))
    return starts, lengths


# ---------------------------------------------------------------------------
# 1. Vectorized cell-average orthogonal projection (<= 1e-6 match to v1)
# ---------------------------------------------------------------------------

def cell_average_project_fast(img: np.ndarray, grid_params: Dict[str, Any]) -> np.ndarray:
    """Vectorized separable `np.add.reduceat` cell-average projection A(img).

    Matches `benchmark_pixelation_ablation_v1.cell_average_project` to float32
    machine precision (<= 1e-6) while eliminating Python nested loops.
    """
    arr = _to_float01(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) array, got {arr.shape}.")
    h, w = arr.shape[:2]
    px = float(grid_params.get("P_x", 0.0) or 0.0)
    py = float(grid_params.get("P_y", 0.0) or 0.0)
    if px < 1.5 or py < 1.5:
        return arr.copy()
    phi_x = float(grid_params.get("phi_x", 0.0) or 0.0)
    phi_y = float(grid_params.get("phi_y", 0.0) or 0.0)

    y_starts, y_lens = _cell_partition_arrays(h, py, phi_y)
    x_starts, x_lens = _cell_partition_arrays(w, px, phi_x)

    arr64 = arr.astype(np.float64, copy=False)
    sum_y = np.add.reduceat(arr64, y_starts, axis=0)
    sum_yx = np.add.reduceat(sum_y, x_starts, axis=1)
    area = (y_lens[:, None] * x_lens[None, :]).astype(np.float64)[..., None]
    cell_means = (sum_yx / area).astype(np.float32)

    out_y = np.repeat(cell_means, y_lens, axis=0)
    out = np.repeat(out_y, x_lens, axis=1)
    return out


def compute_block_consistency_fast(
    pred_rgb: np.ndarray, y_obs_rgb: np.ndarray, grid_params: Dict[str, Any]
) -> Dict[str, float]:
    """Vectorized ||A(pred) - A(y_obs)|| MSE / RMSE / L2 on cell partition A."""
    p = _to_float01(pred_rgb)
    y = _to_float01(y_obs_rgb)
    diff = cell_average_project_fast(p, grid_params) - cell_average_project_fast(y, grid_params)
    diff64 = diff.astype(np.float64, copy=False)
    mse = float(np.mean(diff64 * diff64))
    rmse = float(math.sqrt(max(0.0, mse)))
    l2_norm = float(np.linalg.norm(diff64.ravel()))
    return {
        "block_consistency_mse": mse,
        "block_consistency_rmse": rmse,
        "block_consistency_l2": l2_norm,
    }


# ---------------------------------------------------------------------------
# 2. Blind JPEG blockiness detector (zero GT leakage, vectorized)
# ---------------------------------------------------------------------------

def _eroded_cell_mask(length: int, starts: np.ndarray, lens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (axis_cell_idx, axis_keep_mask) for inner cores of each cell.

    Erodes 1px on each side when cell span >= 3, leaving >= 1px core; for span <= 2
    keeps the full cell so fine grids remain measurable if needed.
    """
    cell_idx = np.repeat(np.arange(starts.size, dtype=np.intp), lens)
    keep = np.ones(length, dtype=bool)
    for j in range(starts.size):
        ln = int(lens[j])
        if ln >= 4:
            s0 = int(starts[j])
            keep[s0] = False
            keep[s0 + ln - 1] = False
    return cell_idx, keep


def _dct8_boundary_ratio(gray_255: np.ndarray) -> float:
    """Measure 8x8 DCT boundary gradient ratio on observed luma [0, 255]."""
    h, w = gray_255.shape
    if h < 24 or w < 24:
        return 1.0
    dy = np.abs(np.diff(gray_255, axis=0)).mean(axis=1)
    dx = np.abs(np.diff(gray_255, axis=1)).mean(axis=0)
    idx_y8 = np.arange(7, h - 1, 8)
    idx_x8 = np.arange(7, w - 1, 8)
    mask_y = np.ones(h - 1, dtype=bool)
    mask_y[idx_y8] = False
    mask_x = np.ones(w - 1, dtype=bool)
    mask_x[idx_x8] = False
    # Floor denominator at 0.5 gray level to avoid blow-up on piecewise-flat P=12/16 blocks
    ry = float(dy[idx_y8].mean() / max(float(dy[mask_y].mean()), 0.5))
    rx = float(dx[idx_x8].mean() / max(float(dx[mask_x].mean()), 0.5))
    return 0.5 * (ry + rx)


def detect_mosaic_jpeg_blockiness(
    obs_rgb: np.ndarray, grid_params: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Purely blind detector for JPEG compression ripples inside mosaicked cells.

    Uses ONLY observed pixel values and estimated grid parameters (ZERO GT leakage).
    On clean integer/fractional mosaics, eroded intra-cell cores are piecewise flat
    (std ~ 0.0). JPEG Q30 introduces DCT quantization ripples inside cells and 8x8
    boundary energy (when P != 8). Returns `jpeg_detected=False` cleanly whenever
    `grid_params` is absent or low-confidence (guaranteeing 0 FP on clean controls).
    """
    if not isinstance(grid_params, dict) or not grid_params.get("high_confidence", False):
        return {
            "jpeg_detected": False,
            "score": 0.0,
            "core_std_mean": 0.0,
            "core_std_median": 0.0,
            "core_mad_mean": 0.0,
            "core_nonflat_frac": 0.0,
            "chroma_std_mean": 0.0,
            "dct8_ratio": 1.0,
            "dct8_used": False,
            "reason": "no_high_conf_grid",
        }

    px = float(grid_params.get("P_x", 0.0) or 0.0)
    py = float(grid_params.get("P_y", 0.0) or 0.0)
    if px < 2.5 or py < 2.5:
        return {
            "jpeg_detected": False,
            "score": 0.0,
            "core_std_mean": 0.0,
            "core_std_median": 0.0,
            "core_mad_mean": 0.0,
            "core_nonflat_frac": 0.0,
            "chroma_std_mean": 0.0,
            "dct8_ratio": 1.0,
            "dct8_used": False,
            "reason": "period_too_small",
        }

    arr = _to_uint8(obs_rgb).astype(np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {arr.shape}.")
    h, w = arr.shape[:2]
    phi_x = float(grid_params.get("phi_x", 0.0) or 0.0)
    phi_y = float(grid_params.get("phi_y", 0.0) or 0.0)
    p_mean = 0.5 * (px + py)

    # BT.601 luma/chroma in [0, 255]
    y_ch = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    cb_ch = 128.0 - 0.168736 * arr[..., 0] - 0.331264 * arr[..., 1] + 0.5 * arr[..., 2]
    cr_ch = 128.0 + 0.5 * arr[..., 0] - 0.418688 * arr[..., 1] - 0.081312 * arr[..., 2]
    dct8_used = abs(p_mean - 8.0) > 1.0
    dct8_ratio = _dct8_boundary_ratio(y_ch) if dct8_used else 1.0

    y_starts, y_lens = _cell_partition_arrays(h, py, phi_y)
    x_starts, x_lens = _cell_partition_arrays(w, px, phi_x)
    _, y_keep = _eroded_cell_mask(h, y_starts, y_lens)
    _, x_keep = _eroded_cell_mask(w, x_starts, x_lens)

    # Vectorized per-cell inner-core statistics via np.add.reduceat
    # Restrict rows/cols to kept core pixels only, tracking which cell each belongs to
    y_cell = np.repeat(np.arange(y_starts.size, dtype=np.intp), y_lens)[y_keep]
    x_cell = np.repeat(np.arange(x_starts.size, dtype=np.intp), x_lens)[x_keep]
    if y_cell.size == 0 or x_cell.size == 0:
        return {
            "jpeg_detected": False,
            "score": 0.0,
            "core_std_mean": 0.0,
            "core_std_median": 0.0,
            "core_mad_mean": 0.0,
            "core_nonflat_frac": 0.0,
            "chroma_std_mean": 0.0,
            "dct8_ratio": round(dct8_ratio, 4),
            "dct8_used": bool(dct8_used),
            "reason": "no_eroded_core_pixels",
        }

    # Unique kept cell indices and reduceat boundaries
    y_u, y_grp_starts, y_grp_counts = np.unique(y_cell, return_index=True, return_counts=True)
    x_u, x_grp_starts, x_grp_counts = np.unique(x_cell, return_index=True, return_counts=True)
    counts_2d = (y_grp_counts[:, None] * x_grp_counts[None, :]).astype(np.float64)
    valid_cells = counts_2d >= 2.0
    if not np.any(valid_cells):
        return {
            "jpeg_detected": False,
            "score": 0.0,
            "core_std_mean": 0.0,
            "core_std_median": 0.0,
            "core_mad_mean": 0.0,
            "core_nonflat_frac": 0.0,
            "chroma_std_mean": 0.0,
            "dct8_ratio": round(dct8_ratio, 4),
            "dct8_used": bool(dct8_used),
            "reason": "cells_too_small_for_core_var",
        }

    def _cell_std_2d(chan: np.ndarray) -> np.ndarray:
        sub = chan[np.ix_(y_keep, x_keep)]
        s1 = np.add.reduceat(np.add.reduceat(sub, y_grp_starts, axis=0), x_grp_starts, axis=1)
        s2 = np.add.reduceat(np.add.reduceat(sub * sub, y_grp_starts, axis=0), x_grp_starts, axis=1)
        mu = s1 / np.maximum(counts_2d, 1.0)
        var = np.maximum(0.0, (s2 / np.maximum(counts_2d, 1.0)) - mu * mu)
        return np.sqrt(var), mu

    std_r, mu_r = _cell_std_2d(arr[..., 0])
    std_g, mu_g = _cell_std_2d(arr[..., 1])
    std_b, mu_b = _cell_std_2d(arr[..., 2])
    std_cb, _ = _cell_std_2d(cb_ch)
    std_cr, _ = _cell_std_2d(cr_ch)

    cell_std = (std_r + std_g + std_b) / 3.0
    chroma_std = 0.5 * (std_cb + std_cr)

    # Exact core MAD around cell mean across all valid core pixels
    y_sub = np.ix_(y_keep, x_keep)
    mu_r_exp = np.repeat(np.repeat(mu_r, y_grp_counts, axis=0), x_grp_counts, axis=1)
    mu_g_exp = np.repeat(np.repeat(mu_g, y_grp_counts, axis=0), x_grp_counts, axis=1)
    mu_b_exp = np.repeat(np.repeat(mu_b, y_grp_counts, axis=0), x_grp_counts, axis=1)
    abs_dev = (
        np.abs(arr[..., 0][y_sub] - mu_r_exp)
        + np.abs(arr[..., 1][y_sub] - mu_g_exp)
        + np.abs(arr[..., 2][y_sub] - mu_b_exp)
    ) / 3.0
    dev_sum = np.add.reduceat(np.add.reduceat(abs_dev, y_grp_starts, axis=0), x_grp_starts, axis=1)
    cell_mad = dev_sum / np.maximum(counts_2d, 1.0)

    vals_std = cell_std[valid_cells]
    vals_mad = cell_mad[valid_cells]
    vals_cstd = chroma_std[valid_cells]

    core_std_mean = float(vals_std.mean())
    core_std_median = float(np.median(vals_std))
    core_mad_mean = float(vals_mad.mean())
    core_nonflat_frac = float(np.mean(vals_std > 0.25))
    chroma_std_mean = float(vals_cstd.mean())

    primary_hit = (
        core_std_mean >= JPEG_CORE_STD_THRESH
        and core_nonflat_frac >= JPEG_CORE_NONFLAT_FRAC_THRESH
    )
    corroborated_hit = (
        dct8_used
        and dct8_ratio >= JPEG_DCT8_RATIO_THRESH
        and core_std_mean >= JPEG_CORE_STD_DCT_CORROBORATE_THRESH
    )
    detected = bool(primary_hit or corroborated_hit)
    reason = (
        "intra_cell_core_variance"
        if primary_hit
        else ("dct8_boundary_plus_core_var" if corroborated_hit else "clean_flat_cells")
    )
    # Continuous score in [0, inf) for telemetry/debugging
    score = core_std_mean + (0.25 * max(0.0, dct8_ratio - 1.0) if dct8_used else 0.0)
    return {
        "jpeg_detected": detected,
        "score": round(float(score), 4),
        "core_std_mean": round(core_std_mean, 4),
        "core_std_median": round(core_std_median, 4),
        "core_mad_mean": round(core_mad_mean, 4),
        "core_nonflat_frac": round(core_nonflat_frac, 4),
        "chroma_std_mean": round(chroma_std_mean, 4),
        "dct8_ratio": round(float(dct8_ratio), 4),
        "dct8_used": bool(dct8_used),
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# 3. Adaptive DDNM v2 zero-training post-processing candidates
# ---------------------------------------------------------------------------

def compute_adaptive_ddnm_sigma(period_px: float, *, jpeg_detected: bool = False) -> float:
    """Period-adaptive DDNM consistency strength with blind JPEG damping."""
    p = float(period_px)
    if not math.isfinite(p) or p < 0.0:
        raise ValueError(f"period_px must be finite and >= 0, got {period_px}.")
    if p <= 5.0:
        sig = SIGMA_FINE
    elif p <= 9.0:
        sig = SIGMA_MEDIUM
    else:
        sig = SIGMA_COARSE
    if jpeg_detected:
        sig *= SIGMA_JPEG_MULT
    return round(float(sig), 6)


def _rgb_delta_to_ycbcr_delta(delta_rgb: np.ndarray) -> np.ndarray:
    """Linear BT.601 transform on residual delta array (zero DC offset)."""
    r = delta_rgb[..., 0]
    g = delta_rgb[..., 1]
    b = delta_rgb[..., 2]
    dy = np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b
    dcb = np.float32(-0.168736) * r - np.float32(0.331264) * g + np.float32(0.5) * b
    dcr = np.float32(0.5) * r - np.float32(0.418688) * g - np.float32(0.081312) * b
    return np.stack((dy, dcb, dcr), axis=-1)


def _ycbcr_delta_to_rgb_delta(delta_ycbcr: np.ndarray) -> np.ndarray:
    """Inverse linear BT.601 transform on residual delta array."""
    dy = delta_ycbcr[..., 0]
    dcb = delta_ycbcr[..., 1]
    dcr = delta_ycbcr[..., 2]
    dr = dy + np.float32(1.402) * dcr
    dg = dy - np.float32(0.344136) * dcb - np.float32(0.714136) * dcr
    db = dy + np.float32(1.772) * dcb
    return np.stack((dr, dg, db), axis=-1)


def _ddnm_residual_update_vec(
    x_f: np.ndarray,
    y_f: np.ndarray,
    grid_params: Dict[str, Any],
    *,
    feathered: bool,
) -> Tuple[np.ndarray, float, float]:
    """Compute vectorized smooth back-projection direction u and optimal gain c."""
    px = float(grid_params.get("P_x", 0.0) or 0.0)
    py = float(grid_params.get("P_y", 0.0) or 0.0)
    p_mean = 0.5 * (px + py)

    ax = cell_average_project_fast(x_f, grid_params)
    ay = cell_average_project_fast(y_f, grid_params)
    r = (ax - ay).astype(np.float32, copy=False)

    sigma_bp = float(np.clip(0.32 * p_mean, 0.75, 5.5))
    u0 = gaussian_filter(r, sigma=(sigma_bp, sigma_bp, 0.0), mode="nearest").astype(np.float32)

    if feathered and p_mean >= FEATHER_MIN_PERIOD:
        sigma_feather = float(FEATHER_SIGMA_RATIO * p_mean)
        u_proj = gaussian_filter(u0, sigma=(sigma_feather, sigma_feather, 0.0), mode="nearest").astype(
            np.float32
        )
    else:
        u_proj = u0

    au = cell_average_project_fast(u_proj, grid_params)
    num = float(np.sum(r.astype(np.float64) * au.astype(np.float64)))
    den = float(np.sum(au.astype(np.float64) ** 2))
    c_gain = float(np.clip(num / max(den, 1e-12), 0.0, 1.5))
    return u_proj, c_gain, p_mean


def adaptive_ddnm_post_project(
    x_cf: np.ndarray,
    y_obs: np.ndarray,
    grid_params: Optional[Dict[str, Any]],
    variant: str,
    *,
    jpeg_detected: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply one of the 4 zero-training Adaptive DDNM v2 post-projection upgrades.

    Variants:
      - `v2a_period_sigma`: adaptive Sigma + smooth H_bp
      - `v2b_feathered_ddnm`: v2a + Gaussian-feathered residual projection (P >= 8.0)
      - `v2c_luma_damped_ddnm`: v2b + YCbCr luma damping sigma_y = 0.50*sigma_eff (P >= 10.0)
      - `v2d_hybrid_unsharp_guard`: v2b + bilateral anti-ringing guard (P >= 10.0)
    """
    x_f = _to_float01(x_cf)
    y_f = _to_float01(y_obs)
    if x_f.shape != y_f.shape:
        raise ValueError(f"Shape mismatch: x_cf={x_f.shape} vs y_obs={y_f.shape}.")
    if variant not in V2_PURE_POST_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {V2_PURE_POST_VARIANTS}.")

    if not isinstance(grid_params, dict) or not grid_params.get("high_confidence", False):
        out = np.clip(x_f, 0.0, 1.0).astype(np.float32, copy=True)
        return out, {"variant": variant, "applied": False, "reason": "no_high_conf_grid"}

    px = float(grid_params.get("P_x", 0.0) or 0.0)
    py = float(grid_params.get("P_y", 0.0) or 0.0)
    if px < 1.5 or py < 1.5:
        out = np.clip(x_f, 0.0, 1.0).astype(np.float32, copy=True)
        return out, {"variant": variant, "applied": False, "reason": "period_too_small"}

    feathered = variant in ("v2b_feathered_ddnm", "v2c_luma_damped_ddnm", "v2d_hybrid_unsharp_guard")
    u_proj, c_gain, p_mean = _ddnm_residual_update_vec(x_f, y_f, grid_params, feathered=feathered)
    sigma_eff = compute_adaptive_ddnm_sigma(p_mean, jpeg_detected=jpeg_detected)

    luma_damped = False
    bilateral_applied = False

    if variant == "v2c_luma_damped_ddnm" and p_mean >= LUMA_DAMP_MIN_PERIOD:
        delta_ycc = _rgb_delta_to_ycbcr_delta(u_proj)
        sigma_y = np.float32(sigma_eff * LUMA_DAMP_MULT * c_gain)
        sigma_c = np.float32(sigma_eff * c_gain)
        scaled_ycc = np.empty_like(delta_ycc)
        scaled_ycc[..., 0] = delta_ycc[..., 0] * sigma_y
        scaled_ycc[..., 1] = delta_ycc[..., 1] * sigma_c
        scaled_ycc[..., 2] = delta_ycc[..., 2] * sigma_c
        step_rgb = _ycbcr_delta_to_rgb_delta(scaled_ycc)
        x_hat = np.clip(x_f - step_rgb, 0.0, 1.0).astype(np.float32)
        luma_damped = True
    else:
        x_hat = np.clip(x_f - np.float32(sigma_eff * c_gain) * u_proj, 0.0, 1.0).astype(np.float32)

    if variant == "v2d_hybrid_unsharp_guard" and p_mean >= BILATERAL_MIN_PERIOD:
        sigma_space = float(max(3.0, BILATERAL_SIGMA_SPACE_RATIO * p_mean))
        x_hat = np.clip(
            cv2.bilateralFilter(
                x_hat,
                d=BILATERAL_DIAMETER,
                sigmaColor=BILATERAL_SIGMA_COLOR,
                sigmaSpace=sigma_space,
            ),
            0.0,
            1.0,
        ).astype(np.float32)
        bilateral_applied = True

    if not np.isfinite(x_hat).all():
        raise ValueError(f"Non-finite output produced by {variant}.")

    return x_hat, {
        "variant": variant,
        "applied": True,
        "period_mean": round(p_mean, 4),
        "jpeg_detected": bool(jpeg_detected),
        "sigma_eff": sigma_eff,
        "c_gain": round(c_gain, 6),
        "feathered": bool(feathered and p_mean >= FEATHER_MIN_PERIOD),
        "luma_damped": luma_damped,
        "bilateral_applied": bilateral_applied,
    }


def adaptive_ddnm_parametric_project(
    x_cf: np.ndarray,
    y_obs: np.ndarray,
    grid_params: Optional[Dict[str, Any]],
    *,
    sigma_fine: float = SIGMA_FINE,
    sigma_medium: float = SIGMA_MEDIUM,
    sigma_coarse: float = SIGMA_COARSE,
    sigma_jpeg_mult: float = SIGMA_JPEG_MULT,
    feather_enabled: bool = True,
    feather_min_period: float = FEATHER_MIN_PERIOD,
    feather_sigma_ratio: float = FEATHER_SIGMA_RATIO,
    bilateral_enabled: bool = True,
    bilateral_min_period: float = BILATERAL_MIN_PERIOD,
    bilateral_diameter: int = BILATERAL_DIAMETER,
    bilateral_sigma_color: float = BILATERAL_SIGMA_COLOR,
    bilateral_sigma_space_ratio: float = BILATERAL_SIGMA_SPACE_RATIO,
    jpeg_detected: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Parameterized zero-training Adaptive DDNM v2 post-projection (Phase 3 parity)."""
    x_f = _to_float01(x_cf)
    y_f = _to_float01(y_obs)
    if x_f.shape != y_f.shape:
        raise ValueError(f"Shape mismatch: x_cf={x_f.shape} vs y_obs={y_f.shape}.")
    if not isinstance(grid_params, dict) or not grid_params.get("high_confidence", False):
        return np.clip(x_f, 0.0, 1.0).astype(np.float32, copy=True), {"applied": False, "reason": "no_high_conf_grid"}

    px = float(grid_params.get("P_x", 0.0) or 0.0)
    py = float(grid_params.get("P_y", 0.0) or 0.0)
    if px < 1.5 or py < 1.5:
        return np.clip(x_f, 0.0, 1.0).astype(np.float32, copy=True), {"applied": False, "reason": "period_too_small"}

    p_mean = 0.5 * (px + py)
    ax = cell_average_project_fast(x_f, grid_params)
    ay = cell_average_project_fast(y_f, grid_params)
    r = (ax - ay).astype(np.float32, copy=False)

    sigma_bp = float(np.clip(0.32 * p_mean, 0.75, 5.5))
    u0 = gaussian_filter(r, sigma=(sigma_bp, sigma_bp, 0.0), mode="nearest").astype(np.float32)
    did_feather = bool(feather_enabled and p_mean >= feather_min_period)
    if did_feather:
        sigma_feather = float(feather_sigma_ratio * p_mean)
        u_proj = gaussian_filter(u0, sigma=(sigma_feather, sigma_feather, 0.0), mode="nearest").astype(np.float32)
    else:
        u_proj = u0

    au = cell_average_project_fast(u_proj, grid_params)
    num = float(np.sum(r.astype(np.float64) * au.astype(np.float64)))
    den = float(np.sum(au.astype(np.float64) ** 2))
    c_gain = float(np.clip(num / max(den, 1e-12), 0.0, 1.5))

    if p_mean <= 5.0:
        sig = float(sigma_fine)
    elif p_mean <= 9.0:
        sig = float(sigma_medium)
    else:
        sig = float(sigma_coarse)
    if jpeg_detected:
        sig *= float(sigma_jpeg_mult)
    sigma_eff = round(sig, 6)

    x_hat = np.clip(x_f - np.float32(sigma_eff * c_gain) * u_proj, 0.0, 1.0).astype(np.float32)
    did_bilat = False
    if bilateral_enabled and p_mean >= bilateral_min_period:
        sigma_space = float(max(3.0, bilateral_sigma_space_ratio * p_mean))
        x_hat = np.clip(
            cv2.bilateralFilter(
                x_hat,
                d=int(bilateral_diameter),
                sigmaColor=float(bilateral_sigma_color),
                sigmaSpace=sigma_space,
            ),
            0.0,
            1.0,
        ).astype(np.float32)
        did_bilat = True

    if not np.isfinite(x_hat).all():
        raise ValueError("Non-finite output produced by adaptive_ddnm_parametric_project.")
    return x_hat, {
        "applied": True,
        "period_mean": round(p_mean, 4),
        "jpeg_detected": bool(jpeg_detected),
        "sigma_eff": sigma_eff,
        "c_gain": round(c_gain, 6),
        "feathered": did_feather,
        "bilateral_applied": did_bilat,
    }


def jpeg_aware_prefilter_prep(
    obs_rgb: np.ndarray,
    *,
    pixelation_detected: bool,
    clean_control: bool = False,
    grid_params: Optional[Dict[str, Any]] = None,
    jpeg_detected: bool = False,
    mode: str = "gauss_035p",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Blind JPEG-aware pre-filter stabilization before V3.4.

    When `clean_control=True` or `not pixelation_detected`, returns an exact copy (0.0 MAE).
    When `jpeg_detected=False`, delegates to v1 `cell_centroid_bspline_prep`.
    When `jpeg_detected=True`:
      - `gauss_035p`: isotropic Gaussian `sigma = 0.35 * P` (suppresses DCT ripples cleanly)
      - `blend_50`: 50/50 blend of B-spline prep and Gaussian `sigma = 0.35 * P`
    """
    arr = _to_uint8(obs_rgb)
    if clean_control:
        return arr.copy(), {"method": "noop_clean_control", "jpeg_prefilter": False}
    if not pixelation_detected:
        return arr.copy(), {"method": "noop_not_detected", "jpeg_prefilter": False}
    if not jpeg_detected:
        out, meta = v1.cell_centroid_bspline_prep(
            arr, pixelation_detected=True, clean_control=False, grid_params=grid_params
        )
        return out, {**meta, "jpeg_prefilter": False}

    gp = v1.estimate_mosaic_grid(arr) if grid_params is None else grid_params
    p_est = float(gp.get("period_mean") or 6.0)
    if p_est < 2.5:
        p_est = 6.0
    sigma_g = float(np.clip(JPEG_PREFILTER_GAUSS_RATIO * p_est, 1.0, 6.0))
    gauss_f = gaussian_filter(arr.astype(np.float32), sigma=(sigma_g, sigma_g, 0.0), mode="nearest")

    if mode == "gauss_035p":
        out = np.clip(np.rint(gauss_f), 0, 255).astype(np.uint8)
        return out, {
            "method": "jpeg_prefilter_gauss_035p",
            "sigma_g": round(sigma_g, 4),
            "jpeg_prefilter": True,
        }
    if mode == "blend_50":
        bs_u8, _ = v1.cell_centroid_bspline_prep(
            arr, pixelation_detected=True, clean_control=False, grid_params=gp
        )
        blended = 0.5 * bs_u8.astype(np.float32) + 0.5 * gauss_f
        out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return out, {
            "method": "jpeg_prefilter_blend_50",
            "sigma_g": round(sigma_g, 4),
            "jpeg_prefilter": True,
        }
    raise ValueError(f"Unknown jpeg_aware_prefilter_prep mode: {mode!r}")


def _ddnm_v1_fast(
    x_cf: np.ndarray, y_obs: np.ndarray, grid_params: Dict[str, Any], sigma: float
) -> np.ndarray:
    """Vectorized equivalent of v1.ddnm_soft_ibp_project (used for parity & contact tile)."""
    x_f = _to_float01(x_cf)
    y_f = _to_float01(y_obs)
    if not grid_params or not grid_params.get("high_confidence", False):
        return np.clip(x_f, 0.0, 1.0).astype(np.float32, copy=True)
    u0, c_gain, _ = _ddnm_residual_update_vec(x_f, y_f, grid_params, feathered=False)
    return np.clip(x_f - np.float32(float(sigma) * c_gain) * u0, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Worker Execution (CPU FP32, torch.no_grad(), 4 threads/worker)
# ---------------------------------------------------------------------------

_WORKER_STATE: Dict[str, Any] = {}


def _init_worker() -> None:
    _ensure_paths()
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    from implementation.runtime import load_frozen_cpu_restorer
    _WORKER_STATE["restorer"] = load_frozen_cpu_restorer(model="v3")
    _WORKER_STATE["embedder"] = v1.WarmArcFaceEmbedder()


def _score_arm_metrics(
    *,
    u8: np.ndarray,
    f32: np.ndarray,
    gt_rgb: np.ndarray,
    obs_f32: np.ndarray,
    obs_grid_true: Dict[str, Any],
    ddnm_grid: Optional[Dict[str, Any]],
    gt_emb: Optional[np.ndarray],
    embedder: Any,
    fiqa_score: Optional[float],
    ring_fn: Any,
) -> Dict[str, Any]:
    pm = v1.compute_pixel_metrics(gt_rgb, u8)
    bc_true = compute_block_consistency_fast(f32, obs_f32, obs_grid_true)
    if ddnm_grid is not None:
        bc_blind = compute_block_consistency_fast(f32, obs_f32, ddnm_grid)
    else:
        bc_blind = {"block_consistency_mse": 0.0, "block_consistency_l2": 0.0}
    ring = float(ring_fn(u8))
    cos_id = v1._cosine_similarity(gt_emb, embedder.embed_rgb(u8))
    return {
        **pm,
        **bc_true,
        "block_consistency_mse_blind": bc_blind["block_consistency_mse"],
        "block_consistency_l2_blind": bc_blind["block_consistency_l2"],
        "edge_ringing_index": ring,
        "ediffiqa_t": round(float(fiqa_score), 6) if fiqa_score is not None else None,
        "identity_cosine": cos_id,
    }


def _process_case_pure_post(
    case: Dict[str, Any],
    *,
    save_contact_tiles: bool = False,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    _ensure_paths()
    import torch
    from implementation.fiqa_scorer import score_face_crops_fiqa
    from implementation.quality import compute_edge_ringing_index

    case_id = case["case_id"]
    if cache_dir is not None:
        cpath = cache_dir / f"{case_id}.json"
        if cpath.is_file():
            return json.loads(cpath.read_text(encoding="utf-8"))

    if "restorer" not in _WORKER_STATE:
        _init_worker()
    restorer = _WORKER_STATE["restorer"]
    embedder = _WORKER_STATE["embedder"]

    t0_case = time.perf_counter()
    gt_rgb = np.asarray(Image.open(REPO_ROOT / case["gt_path"]).convert("RGB"), dtype=np.uint8)
    obs_rgb = np.asarray(Image.open(REPO_ROOT / case["input_path"]).convert("RGB"), dtype=np.uint8)
    is_clean = case["kind"] == "clean"
    px_detected = bool(case["pixelation_signal"]["suspected"])
    obs_grid_true = case["grid_params_true"]
    full_mask = np.ones((CANVAS_SIZE, CANVAS_SIZE), dtype=bool)
    gt_emb = embedder.embed_rgb(gt_rgb)

    if is_clean:
        # Verify blind detector fires 0 FP on clean controls (without calling V3.4 unnecessarily)
        t_det = time.perf_counter()
        est_grid = v1.estimate_mosaic_grid(obs_rgb)
        jpeg_diag = detect_mosaic_jpeg_blockiness(obs_rgb, est_grid)
        det_ms = (time.perf_counter() - t_det) * 1000.0
        noop_u8 = obs_rgb.copy()
        pm = v1.compute_pixel_metrics(gt_rgb, noop_u8)
        ring = float(compute_edge_ringing_index(noop_u8))
        fiqa_sc = score_face_crops_fiqa([noop_u8])[0]
        cos_id = v1._cosine_similarity(gt_emb, embedder.embed_rgb(noop_u8))
        base_entry = {
            **pm,
            "block_consistency_mse": 0.0,
            "block_consistency_rmse": 0.0,
            "block_consistency_l2": 0.0,
            "block_consistency_mse_blind": 0.0,
            "block_consistency_l2_blind": 0.0,
            "edge_ringing_index": ring,
            "ediffiqa_t": round(float(fiqa_sc), 6) if fiqa_sc is not None else None,
            "identity_cosine": cos_id,
            "prep_ms": 0.0,
            "v34_ms": 0.0,
            "detect_jpeg_ms": round(det_ms, 3),
            "ddnm_post_only_ms": 0.0,
            "post_ms": 0.0,
            "total_ms": 0.0,
            "clear_control_noop": True,
        }
        arms_out = {"arm1_bspline_ddnm_075_v2repro": dict(base_entry)}
        for vname in V2_PURE_POST_VARIANTS:
            arms_out[vname] = dict(base_entry)
        rec = {
            "case_id": case_id,
            "identity_id": case["identity_id"],
            "stratum_key": case["stratum_key"],
            "stratum_group": case["stratum_group"],
            "kind": case["kind"],
            "true_period": None,
            "px_detected": px_detected,
            "est_grid": est_grid,
            "jpeg_diag": jpeg_diag,
            "gt_fr_detected": gt_emb is not None,
            "arms": arms_out,
            "case_wall_ms": round((time.perf_counter() - t0_case) * 1000.0, 2),
        }
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_dir / f"{case_id}.json.tmp"
            tmp.write_text(json.dumps(rec, allow_nan=False), encoding="utf-8")
            tmp.replace(cache_dir / f"{case_id}.json")
        return rec

    # --- Degraded case ---
    obs_f32 = obs_rgb.astype(np.float32) / np.float32(255.0)
    t_prep = time.perf_counter()
    est_grid = v1.estimate_mosaic_grid(obs_rgb)
    prep1_u8, prep1_meta = v1.cell_centroid_bspline_prep(
        obs_rgb, pixelation_detected=px_detected, clean_control=False, grid_params=est_grid
    )
    prep1_ms = (time.perf_counter() - t_prep) * 1000.0

    # Strictly blind grid & JPEG detector (ZERO obs_grid_true leakage!)
    ddnm_grid = v1.blind_ddnm_grid_or_none(est_grid)
    t_det = time.perf_counter()
    jpeg_diag = detect_mosaic_jpeg_blockiness(obs_rgb, ddnm_grid)
    det_ms = (time.perf_counter() - t_det) * 1000.0
    jpeg_det = bool(jpeg_diag["jpeg_detected"])

    t_v34 = time.perf_counter()
    with torch.no_grad():
        arm1_f32 = restorer.restore_canvas(prep1_u8, full_mask, verify_weights=False)
    v34_ms = (time.perf_counter() - t_v34) * 1000.0
    tel1 = dict(restorer.last_telemetry)

    # Also compute arm0_v038 tile strictly on the 4 designated contact-sheet cases
    arm0_tile_u8: Optional[np.ndarray] = None
    if save_contact_tiles:
        prep0_u8, _ = v1.arm0_prepare_v038(obs_rgb, pixelation_detected=px_detected, clean_control=False)
        with torch.no_grad():
            arm0_f32 = restorer.restore_canvas(prep0_u8, full_mask, verify_weights=False)
        arm0_tile_u8 = _floor_uint8(arm0_f32)

    # Zero-extra-forward vectorized post-processing variants
    arm_f32: Dict[str, np.ndarray] = {}
    arm_u8: Dict[str, np.ndarray] = {}
    arm_post_ms: Dict[str, Tuple[float, float]] = {}  # (ddnm_only_ms, det_plus_ddnm_ms)
    arm_meta: Dict[str, Dict[str, Any]] = {}

    t_b0 = time.perf_counter()
    b075_f32 = _ddnm_v1_fast(arm1_f32, obs_f32, ddnm_grid, 0.75) if ddnm_grid else arm1_f32.copy()
    b075_ms = (time.perf_counter() - t_b0) * 1000.0
    arm_f32["arm1_bspline_ddnm_075_v2repro"] = b075_f32
    arm_u8["arm1_bspline_ddnm_075_v2repro"] = _floor_uint8(b075_f32)
    arm_post_ms["arm1_bspline_ddnm_075_v2repro"] = (b075_ms, b075_ms)
    arm_meta["arm1_bspline_ddnm_075_v2repro"] = {"variant": "v1_fixed_075_vectorized"}

    for vname in V2_PURE_POST_VARIANTS:
        tp0 = time.perf_counter()
        out_f, pmeta = adaptive_ddnm_post_project(
            arm1_f32, obs_f32, ddnm_grid, vname, jpeg_detected=jpeg_det
        )
        ddnm_only_ms = (time.perf_counter() - tp0) * 1000.0
        arm_f32[vname] = out_f
        arm_u8[vname] = _floor_uint8(out_f)
        arm_post_ms[vname] = (ddnm_only_ms, det_ms + ddnm_only_ms)
        arm_meta[vname] = pmeta

    ordered = list(arm_u8.keys())
    fiqa_scores = score_face_crops_fiqa([arm_u8[k] for k in ordered])
    arms_out: Dict[str, Dict[str, Any]] = {}
    for aname, fsc in zip(ordered, fiqa_scores):
        ddnm_ms, cum_post_ms = arm_post_ms[aname]
        metrics = _score_arm_metrics(
            u8=arm_u8[aname],
            f32=arm_f32[aname],
            gt_rgb=gt_rgb,
            obs_f32=obs_f32,
            obs_grid_true=obs_grid_true,
            ddnm_grid=ddnm_grid,
            gt_emb=gt_emb,
            embedder=embedder,
            fiqa_score=fsc,
            ring_fn=compute_edge_ringing_index,
        )
        arms_out[aname] = {
            **metrics,
            "prep_ms": round(prep1_ms, 3),
            "v34_ms": round(v34_ms, 2),
            "detect_jpeg_ms": round(det_ms, 3) if aname != "arm1_bspline_ddnm_075_v2repro" else 0.0,
            "ddnm_post_only_ms": round(ddnm_ms, 3),
            "post_ms": round(cum_post_ms, 3),
            "total_ms": round(prep1_ms + v34_ms + cum_post_ms, 2),
            "post_meta": arm_meta[aname],
            "telemetry": tel1,
        }

    if save_contact_tiles:
        cdir = TILES_DIR / case_id
        cdir.mkdir(parents=True, exist_ok=True)
        if arm0_tile_u8 is not None:
            Image.fromarray(arm0_tile_u8).save(cdir / "arm0_v038.png", format="PNG")
        for aname, img_u8 in arm_u8.items():
            Image.fromarray(img_u8).save(cdir / f"{aname}.png", format="PNG")

    rec = {
        "case_id": case_id,
        "identity_id": case["identity_id"],
        "stratum_key": case["stratum_key"],
        "stratum_group": case["stratum_group"],
        "kind": case["kind"],
        "true_period": case["true_period"],
        "px_detected": px_detected,
        "est_grid": est_grid,
        "jpeg_diag": jpeg_diag,
        "prep1_meta": prep1_meta,
        "gt_fr_detected": gt_emb is not None,
        "arms": arms_out,
        "case_wall_ms": round((time.perf_counter() - t0_case) * 1000.0, 2),
    }
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_dir / f"{case_id}.json.tmp"
        tmp.write_text(json.dumps(rec, allow_nan=False), encoding="utf-8")
        tmp.replace(cache_dir / f"{case_id}.json")
    return rec


def _process_case_jpeg_prefilter(
    case: Dict[str, Any],
    *,
    est_grid: Dict[str, Any],
    jpeg_diag: Dict[str, Any],
    save_contact_tiles: bool = False,
    modes: Tuple[str, ...] = ("gauss_035p", "blend_50"),
) -> Dict[str, Any]:
    """Run blind JPEG-aware pre-filter stabilization strictly on jpeg_detected=True cases."""
    _ensure_paths()
    import torch
    from implementation.fiqa_scorer import score_face_crops_fiqa
    from implementation.quality import compute_edge_ringing_index

    if "restorer" not in _WORKER_STATE:
        _init_worker()
    restorer = _WORKER_STATE["restorer"]
    embedder = _WORKER_STATE["embedder"]

    case_id = case["case_id"]
    gt_rgb = np.asarray(Image.open(REPO_ROOT / case["gt_path"]).convert("RGB"), dtype=np.uint8)
    obs_rgb = np.asarray(Image.open(REPO_ROOT / case["input_path"]).convert("RGB"), dtype=np.uint8)
    obs_f32 = obs_rgb.astype(np.float32) / np.float32(255.0)
    obs_grid_true = case["grid_params_true"]
    px_detected = bool(case["pixelation_signal"]["suspected"])
    ddnm_grid = v1.blind_ddnm_grid_or_none(est_grid)
    full_mask = np.ones((CANVAS_SIZE, CANVAS_SIZE), dtype=bool)
    gt_emb = embedder.embed_rgb(gt_rgb)

    # Time grid estimation + JPEG detector once (honest single-pass pre-V3.4 routing cost)
    t_g0 = time.perf_counter()
    eg_live = v1.estimate_mosaic_grid(obs_rgb)
    grid_ms = (time.perf_counter() - t_g0) * 1000.0
    t_j0 = time.perf_counter()
    jd_live = detect_mosaic_jpeg_blockiness(obs_rgb, v1.blind_ddnm_grid_or_none(eg_live))
    det_only_ms = (time.perf_counter() - t_j0) * 1000.0
    grid_det_ms = grid_ms + det_only_ms
    jpeg_det = bool(jd_live["jpeg_detected"])

    arm_f32: Dict[str, np.ndarray] = {}
    arm_u8: Dict[str, np.ndarray] = {}
    arm_timing: Dict[str, Tuple[float, float, float, float]] = {}  # (prep, v34, ddnm_only, cum_post)
    arm_meta: Dict[str, Dict[str, Any]] = {}
    arm_tel: Dict[str, Dict[str, Any]] = {}

    # Pair JPEG-aware pre-filter modes with v2b/v2c/v2d post-projections
    post_variants = ("v2b_feathered_ddnm", "v2c_luma_damped_ddnm", "v2d_hybrid_unsharp_guard")
    mode_short = {"gauss_035p": "v2e_jpeg_gauss035p", "blend_50": "v2f_jpeg_blend50"}

    for mode in modes:
        t_pf = time.perf_counter()
        pre_u8, pre_meta = jpeg_aware_prefilter_prep(
            obs_rgb,
            pixelation_detected=px_detected,
            clean_control=False,
            grid_params=eg_live,
            jpeg_detected=jpeg_det,
            mode=mode,
        )
        pf_ms = (time.perf_counter() - t_pf) * 1000.0
        # Full single-pass prep cost includes grid estimation + JPEG detect + pre-filter
        prep_total_ms = grid_det_ms + pf_ms

        t_v = time.perf_counter()
        with torch.no_grad():
            cf_f32 = restorer.restore_canvas(pre_u8, full_mask, verify_weights=False)
        v34_ms = (time.perf_counter() - t_v) * 1000.0
        tel = dict(restorer.last_telemetry)

        for pv in post_variants:
            aname = f"{mode_short[mode]}__{pv}"
            tp0 = time.perf_counter()
            out_f, pmeta = adaptive_ddnm_post_project(
                cf_f32, obs_f32, ddnm_grid, pv, jpeg_detected=jpeg_det
            )
            ddnm_ms = (time.perf_counter() - tp0) * 1000.0
            arm_f32[aname] = out_f
            arm_u8[aname] = _floor_uint8(out_f)
            arm_timing[aname] = (prep_total_ms, v34_ms, ddnm_ms, det_only_ms + ddnm_ms)
            arm_meta[aname] = {**pmeta, "prefilter": pre_meta}
            arm_tel[aname] = tel

    ordered = list(arm_u8.keys())
    fiqa_scores = score_face_crops_fiqa([arm_u8[k] for k in ordered])
    arms_out: Dict[str, Dict[str, Any]] = {}
    for aname, fsc in zip(ordered, fiqa_scores):
        prep_ms, v34_ms, ddnm_ms, cum_post_ms = arm_timing[aname]
        metrics = _score_arm_metrics(
            u8=arm_u8[aname],
            f32=arm_f32[aname],
            gt_rgb=gt_rgb,
            obs_f32=obs_f32,
            obs_grid_true=obs_grid_true,
            ddnm_grid=ddnm_grid,
            gt_emb=gt_emb,
            embedder=embedder,
            fiqa_score=fsc,
            ring_fn=compute_edge_ringing_index,
        )
        arms_out[aname] = {
            **metrics,
            "prep_ms": round(prep_ms, 3),
            "v34_ms": round(v34_ms, 2),
            "detect_jpeg_ms": round(det_only_ms, 3),
            "ddnm_post_only_ms": round(ddnm_ms, 3),
            "post_ms": round(cum_post_ms, 3),
            "total_ms": round(prep_ms + v34_ms + ddnm_ms, 2),
            "post_meta": arm_meta[aname],
            "telemetry": arm_tel[aname],
        }

    if save_contact_tiles:
        cdir = TILES_DIR / case_id
        cdir.mkdir(parents=True, exist_ok=True)
        for aname, img_u8 in arm_u8.items():
            Image.fromarray(img_u8).save(cdir / f"{aname}.png", format="PNG")

    return {"case_id": case_id, "arms": arms_out}


# ---------------------------------------------------------------------------
# 5. Aggregation, Gate Evaluation, Contact Sheets & Summary Markdown
# ---------------------------------------------------------------------------

def _mean_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(np.mean(clean)), 6) if clean else None


def _pct_opt(vals: Sequence[Optional[float]], q: float) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(np.percentile(clean, q)), 2) if clean else None


def _aggregate_group(records: List[Dict[str, Any]], arm_names: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for aname in arm_names:
        rows = [r["arms"][aname] for r in records if aname in r["arms"]]
        if not rows:
            continue
        fr_vals = [x.get("identity_cosine") for x in rows]
        fr_det = sum(1 for v in fr_vals if v is not None)
        out[aname] = {
            "n": len(rows),
            "mae": _mean_opt([x.get("mae") for x in rows]),
            "mae_255": _mean_opt([x.get("mae_255") for x in rows]),
            "psnr_db": _mean_opt([x.get("psnr_db") for x in rows if not x.get("psnr_infinite")]),
            "ssim7": _mean_opt([x.get("ssim7") for x in rows]),
            "block_consistency_mse": _mean_opt([x.get("block_consistency_mse") for x in rows]),
            "block_consistency_rmse": _mean_opt([x.get("block_consistency_rmse") for x in rows]),
            "block_consistency_l2": _mean_opt([x.get("block_consistency_l2") for x in rows]),
            "block_consistency_mse_blind": _mean_opt([x.get("block_consistency_mse_blind") for x in rows]),
            "block_consistency_l2_blind": _mean_opt([x.get("block_consistency_l2_blind") for x in rows]),
            "edge_ringing_index": _mean_opt([x.get("edge_ringing_index") for x in rows]),
            "ediffiqa_t": _mean_opt([x.get("ediffiqa_t") for x in rows]),
            "identity_cosine": _mean_opt(fr_vals),
            "fr_detected": fr_det,
            "fr_total": len(rows),
            "prep_ms_p50": _pct_opt([x.get("prep_ms") for x in rows], 50),
            "prep_ms_p95": _pct_opt([x.get("prep_ms") for x in rows], 95),
            "v34_ms_p50": _pct_opt([x.get("v34_ms") for x in rows], 50),
            "v34_ms_p95": _pct_opt([x.get("v34_ms") for x in rows], 95),
            "detect_jpeg_ms_p50": _pct_opt([x.get("detect_jpeg_ms") for x in rows], 50),
            "detect_jpeg_ms_p95": _pct_opt([x.get("detect_jpeg_ms") for x in rows], 95),
            "ddnm_post_only_ms_p50": _pct_opt([x.get("ddnm_post_only_ms") for x in rows], 50),
            "ddnm_post_only_ms_p95": _pct_opt([x.get("ddnm_post_only_ms") for x in rows], 95),
            "post_ms_p50": _pct_opt([x.get("post_ms") for x in rows], 50),
            "post_ms_p95": _pct_opt([x.get("post_ms") for x in rows], 95),
            "total_ms_p50": _pct_opt([x.get("total_ms") for x in rows], 50),
            "total_ms_p95": _pct_opt([x.get("total_ms") for x in rows], 95),
        }
    return out


def _evaluate_gates(
    aggregates: Dict[str, Dict[str, Any]],
    candidate_names: List[str],
    *,
    clean_fp_count: int,
) -> Dict[str, Dict[str, Any]]:
    matrix: Dict[str, Dict[str, Any]] = {}
    all_deg = aggregates["All Degraded"]
    coarse = aggregates["Coarse (P=12-16)"]
    compound = aggregates["Compound (JPEG+Mosaic)"]
    clean = aggregates["Clean Controls"]

    for name in candidate_names:
        if name not in all_deg:
            continue
        g1_val = all_deg[name]["identity_cosine"]
        g2_val = all_deg[name]["mae"]
        g3_val = coarse[name]["edge_ringing_index"]
        g4_val = compound[name]["ssim7"]
        g5_mae = clean[name]["mae"]
        g5_lat = all_deg[name]["post_ms_p95"]

        g1 = g1_val is not None and g1_val >= GATE_TARGETS["all_degraded_arcface_min"]
        g2 = g2_val is not None and g2_val <= GATE_TARGETS["all_degraded_mae_max"]
        g3 = g3_val is not None and g3_val < GATE_TARGETS["coarse_ringing_lt"]
        g4 = g4_val is not None and g4_val >= GATE_TARGETS["compound_ssim7_min"]
        g5 = (
            g5_mae == GATE_TARGETS["clean_mae_exact"]
            and clean_fp_count == 0
            and g5_lat is not None
            and g5_lat <= GATE_TARGETS["post_ms_p95_max"]
        )
        all_pass = bool(g1 and g2 and g3 and g4 and g5)
        matrix[name] = {
            "all_pass": all_pass,
            "gates_passed": int(sum([g1, g2, g3, g4, g5])),
            "gate1_arcface_ge_06006": {"pass": bool(g1), "value": g1_val, "target": f">= {GATE_TARGETS['all_degraded_arcface_min']:.4f}"},
            "gate2_mae_le_00316": {"pass": bool(g2), "value": g2_val, "target": f"<= {GATE_TARGETS['all_degraded_mae_max']:.4f}"},
            "gate3_coarse_ring_lt_04151": {"pass": bool(g3), "value": g3_val, "target": f"< {GATE_TARGETS['coarse_ringing_lt']:.4f}"},
            "gate4_compound_ssim7_ge_07430": {"pass": bool(g4), "value": g4_val, "target": f">= {GATE_TARGETS['compound_ssim7_min']:.4f}"},
            "gate5_clean_and_lat": {
                "pass": bool(g5),
                "clean_mae": g5_mae,
                "clean_fp_count": clean_fp_count,
                "post_ms_p95": g5_lat,
                "target": f"clean_mae==0.0 & 0/8 FP & post_p95<={GATE_TARGETS['post_ms_p95_max']:.0f}ms",
            },
        }
    return matrix


def _select_winner(
    aggregates: Dict[str, Dict[str, Any]],
    gate_matrix: Dict[str, Dict[str, Any]],
    candidate_names: List[str],
) -> str:
    all_deg = aggregates["All Degraded"]
    coarse = aggregates["Coarse (P=12-16)"]
    passing = [n for n in candidate_names if gate_matrix.get(n, {}).get("all_pass")]
    pool = passing if passing else candidate_names
    # Rank by: most gates passed, highest All-Degraded ArcFace, lowest MAE, lowest Coarse ringing
    return max(
        pool,
        key=lambda n: (
            gate_matrix.get(n, {}).get("gates_passed", 0),
            float(all_deg[n]["identity_cosine"] or -1.0),
            -float(all_deg[n]["mae"] or 1e9),
            -float(coarse[n]["edge_ringing_index"] or 1e9),
        ),
    )


def _winning_config_for(winner: str) -> Dict[str, Any]:
    for spec in V2G_SPECS:
        if spec["name"] == winner:
            return {
                "winner_arm": winner,
                "prefilter_mode_on_jpeg": "blend_50",
                "jpeg_prefilter_gauss_ratio": JPEG_PREFILTER_GAUSS_RATIO,
                "post_variant": winner,
                "sigma_fine_le_5": spec["sigma_fine"],
                "sigma_medium_5_to_9": spec["sigma_medium"],
                "sigma_coarse_gt_9": spec["sigma_coarse"],
                "sigma_jpeg_mult": spec["sigma_jpeg_mult"],
                "feather_enabled": spec["feather_enabled"],
                "feather_min_period": spec["feather_min_period"],
                "feather_sigma_ratio": FEATHER_SIGMA_RATIO,
                "luma_damped": False,
                "bilateral_guard": spec["bilateral_enabled"],
                "bilateral_min_period": spec["bilateral_min_period"],
                "bilateral_diameter": BILATERAL_DIAMETER,
                "bilateral_sigma_color": round(BILATERAL_SIGMA_COLOR, 6),
                "bilateral_sigma_space_ratio": BILATERAL_SIGMA_SPACE_RATIO,
                "jpeg_detector": {
                    "core_std_thresh": JPEG_CORE_STD_THRESH,
                    "core_nonflat_frac_thresh": JPEG_CORE_NONFLAT_FRAC_THRESH,
                    "core_std_dct_corroborate_thresh": JPEG_CORE_STD_DCT_CORROBORATE_THRESH,
                    "dct8_ratio_thresh": JPEG_DCT8_RATIO_THRESH,
                },
            }
    prefilter_mode = "bspline_only"
    post_variant = winner
    if "__" in winner:
        prefix, post_variant = winner.split("__", 1)
        if "gauss035p" in prefix:
            prefilter_mode = "gauss_035p"
        elif "blend50" in prefix:
            prefilter_mode = "blend_50"
    return {
        "winner_arm": winner,
        "prefilter_mode_on_jpeg": prefilter_mode,
        "jpeg_prefilter_gauss_ratio": JPEG_PREFILTER_GAUSS_RATIO if prefilter_mode != "bspline_only" else None,
        "post_variant": post_variant,
        "sigma_fine_le_5": SIGMA_FINE,
        "sigma_medium_5_to_9": SIGMA_MEDIUM,
        "sigma_coarse_gt_9": SIGMA_COARSE,
        "sigma_jpeg_mult": SIGMA_JPEG_MULT,
        "feather_enabled": post_variant in ("v2b_feathered_ddnm", "v2c_luma_damped_ddnm", "v2d_hybrid_unsharp_guard"),
        "feather_min_period": FEATHER_MIN_PERIOD,
        "feather_sigma_ratio": FEATHER_SIGMA_RATIO,
        "luma_damped": post_variant == "v2c_luma_damped_ddnm",
        "luma_damp_min_period": LUMA_DAMP_MIN_PERIOD,
        "luma_damp_mult": LUMA_DAMP_MULT,
        "bilateral_guard": post_variant == "v2d_hybrid_unsharp_guard",
        "bilateral_min_period": BILATERAL_MIN_PERIOD,
        "bilateral_diameter": BILATERAL_DIAMETER,
        "bilateral_sigma_color": round(BILATERAL_SIGMA_COLOR, 6),
        "bilateral_sigma_space_ratio": BILATERAL_SIGMA_SPACE_RATIO,
        "jpeg_detector": {
            "core_std_thresh": JPEG_CORE_STD_THRESH,
            "core_nonflat_frac_thresh": JPEG_CORE_NONFLAT_FRAC_THRESH,
            "core_std_dct_corroborate_thresh": JPEG_CORE_STD_DCT_CORROBORATE_THRESH,
            "dct8_ratio_thresh": JPEG_DCT8_RATIO_THRESH,
        },
    }


def _render_contact_sheets(manifest: Dict[str, Any], winner: str) -> List[str]:
    """Render 5-panel PNGs: Input | GT | v0.3.8 | arm1_bspline_ddnm_075 | Winner."""
    CONTACT_SHEET_DIR.mkdir(parents=True, exist_ok=True)
    first_id = manifest["identities"][0]["id"]
    case_map = {(c["identity_id"], c["stratum_key"]): c for c in manifest["cases"]}
    font = ImageFont.load_default()
    tile = CANVAS_SIZE
    pad = 12
    hdr = 34
    saved: List[str] = []

    for skey, label in CONTACT_STRATA_LABELS.items():
        case = case_map.get((first_id, skey))
        if case is None:
            continue
        tdir = TILES_DIR / case["case_id"]
        arm0_p = tdir / "arm0_v038.png"
        b075_p = tdir / "arm1_bspline_ddnm_075_v2repro.png"
        win_p = tdir / f"{winner}.png"
        if not win_p.is_file() and "__" in winner:
            # Non-JPEG case fell back to the paired pure-post arm
            win_p = tdir / f"{winner.split('__', 1)[1]}.png"
        if not (arm0_p.is_file() and b075_p.is_file() and win_p.is_file()):
            continue
        short_win = winner if len(winner) <= 30 else winner.replace("__", "\n")
        panels = [
            ("Input", Image.open(REPO_ROOT / case["input_path"]).convert("RGB")),
            ("GT", Image.open(REPO_ROOT / case["gt_path"]).convert("RGB")),
            ("v0.3.8", Image.open(arm0_p).convert("RGB")),
            ("arm1_bspline_ddnm_075", Image.open(b075_p).convert("RGB")),
            (f"Winner: {short_win}", Image.open(win_p).convert("RGB")),
        ]
        cw = len(panels) * tile + (len(panels) + 1) * pad
        ch = tile + hdr + 2 * pad
        sheet = Image.new("RGB", (cw, ch), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        for idx, (lbl, im) in enumerate(panels):
            x = pad + idx * (tile + pad)
            draw.text((x, pad - 2 if "\n" in lbl else pad), lbl, fill=(240, 240, 245), font=font)
            sheet.paste(im, (x, pad + hdr))
        out_p = CONTACT_SHEET_DIR / f"contact_{label}.png"
        sheet.save(out_p, format="PNG")
        saved.append(out_p.relative_to(REPO_ROOT).as_posix())
    return saved


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _write_summary_md(receipt: Dict[str, Any], out_path: Path) -> None:
    winner = receipt["winner_arm"]
    agg = receipt["aggregates"]
    all_deg = agg["All Degraded"]
    gm = receipt["gate_matrix"]
    jdiag = receipt["jpeg_detector_diagnostics"]

    lines = [
        "# Adaptive DDNM v2 Zero-Training Ablation Summary",
        "",
        f"- **Git HEAD**: `{receipt['git_head']}`",
        f"- **Cohort**: `{receipt['cohort_summary']['identity_count']}` identities x `{receipt['cohort_summary']['strata_count']}` strata = `{receipt['cohort_summary']['case_count']}` cases (reused frozen v1 manifest `{receipt['cohort_summary']['manifest_sha256'][:12]}...`)",
        f"- **FR Backbone**: `{receipt['fr_backbone']['name']}` (`{receipt['fr_backbone']['note']}`)",
        f"- **Blind JPEG Detector**: TP=`{jdiag['tp']}/{jdiag['compound_total']}`, FP=`{jdiag['fp']}/{jdiag['non_compound_total']}` (clean-control FP=`{jdiag['clean_fp']}/{jdiag['clean_total']}`)",
        f"- **Vectorized `cell_average_project_fast` parity vs v1**: max abs diff `{receipt['vectorization_parity']['max_abs_diff']:.2e}`",
        f"- **Winner**: **`{winner}`** (`{gm[winner]['gates_passed']}/5` gates passed, `all_pass={gm[winner]['all_pass']}`)",
        f"- **Wall-clock**: `{receipt['wall_clock_seconds']:.1f}s` ({receipt['workers']} workers x 4 threads, CPU FP32, `torch.no_grad()`)",
        "",
        "## Gate Pass/Fail Matrix",
        "",
        "| Arm | G1 ArcFace >=0.6006 | G2 MAE <=0.0316 | G3 Coarse Ring <0.4151 | G4 Compound SSIM7 >=0.7430 | G5 Clean==0 & Post p95<=500ms | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, g in gm.items():
        g1 = g["gate1_arcface_ge_06006"]
        g2 = g["gate2_mae_le_00316"]
        g3 = g["gate3_coarse_ring_lt_04151"]
        g4 = g["gate4_compound_ssim7_ge_07430"]
        g5 = g["gate5_clean_and_lat"]
        tag = lambda ok: "PASS" if ok else "FAIL"
        lines.append(
            f"| `{name}` | {_fmt(g1['value'],4)} ({tag(g1['pass'])}) | {_fmt(g2['value'],4)} ({tag(g2['pass'])}) | "
            f"{_fmt(g3['value'],4)} ({tag(g3['pass'])}) | {_fmt(g4['value'],4)} ({tag(g4['pass'])}) | "
            f"MAE={_fmt(g5['clean_mae'],5)}, p95={_fmt(g5['post_ms_p95'],1)}ms ({tag(g5['pass'])}) | "
            f"{g['gates_passed']}/5 |"
        )

    lines.extend([
        "",
        "## All Degraded (80 cases) — Full Comparison",
        "",
        "| Arm | MAE | PSNR (dB) | SSIM7 | Block MSE | Ringing | eDifFIQA-T | ArcFace Cos | DDNM-only p50/p95 (ms) | Post cum p50/p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in all_deg.items():
        lines.append(
            f"| `{name}` | {_fmt(m['mae'],4)} | {_fmt(m['psnr_db'],2)} | {_fmt(m['ssim7'],4)} | "
            f"{_fmt(m['block_consistency_mse'],6)} | {_fmt(m['edge_ringing_index'],4)} | "
            f"{_fmt(m['ediffiqa_t'],4)} | {_fmt(m['identity_cosine'],4)} ({m['fr_detected']}/{m['fr_total']}) | "
            f"{_fmt(m.get('ddnm_post_only_ms_p50'),1)}/{_fmt(m.get('ddnm_post_only_ms_p95'),1)} | "
            f"{_fmt(m['post_ms_p50'],1)}/{_fmt(m['post_ms_p95'],1)} |"
        )

    lines.extend([
        "",
        f"## Before -> After by Stratum (`arm0_v038` -> `arm1_bspline_ddnm_075` -> `{winner}`)",
        "",
        "| Stratum | Arm | MAE | PSNR (dB) | SSIM7 | Block MSE | Ringing | eDifFIQA-T | ArcFace Cos | Post p95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for grp in (*STRATA_ORDER, "All Degraded", "Clean Controls"):
        if grp not in agg:
            continue
        for aname in ("arm0_v038", "arm1_bspline_ddnm_075", winner):
            m = agg[grp].get(aname)
            if not m:
                continue
            lines.append(
                f"| {grp} | `{aname}` | {_fmt(m['mae'],4)} | {_fmt(m['psnr_db'],2)} | {_fmt(m['ssim7'],4)} | "
                f"{_fmt(m['block_consistency_mse'],6)} | {_fmt(m['edge_ringing_index'],4)} | "
                f"{_fmt(m['ediffiqa_t'],4)} | {_fmt(m['identity_cosine'],4)} | {_fmt(m['post_ms_p95'],1)} |"
            )

    lines.extend(["", "## Winning Config Parameters", "", "```json", json.dumps(receipt["winning_config"], indent=2), "```", ""])
    lines.extend(["## Contact Sheets", ""])
    for cs in receipt.get("contact_sheets", []):
        lines.append(f"- `{cs}`")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. Main Runner & Self-Check
# ---------------------------------------------------------------------------

def _verify_vectorization_parity() -> Dict[str, Any]:
    rng = np.random.default_rng(7)
    arr = rng.random((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.float32)
    grids = [
        {"P_x": 3.0, "P_y": 3.0, "phi_x": 1.0, "phi_y": 2.0},
        {"P_x": 4.0, "P_y": 4.0, "phi_x": 3.0, "phi_y": 1.0},
        {"P_x": 6.0, "P_y": 6.0, "phi_x": 2.0, "phi_y": 5.0},
        {"P_x": 8.0, "P_y": 8.0, "phi_x": 4.0, "phi_y": 7.0},
        {"P_x": 12.0, "P_y": 12.0, "phi_x": 5.0, "phi_y": 9.0},
        {"P_x": 16.0, "P_y": 16.0, "phi_x": 11.0, "phi_y": 3.0},
        {"P_x": 4.5, "P_y": 4.5, "phi_x": 1.5, "phi_y": 2.5},
        {"P_x": 7.5, "P_y": 7.5, "phi_x": 3.0, "phi_y": 4.0},
    ]
    max_diff = 0.0
    t_old, t_new = [], []
    for gp in grids:
        t0 = time.perf_counter()
        ref = v1.cell_average_project(arr, gp)
        t_old.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        fast = cell_average_project_fast(arr, gp)
        t_new.append((time.perf_counter() - t1) * 1000.0)
        diff = float(np.max(np.abs(ref - fast)))
        if diff > max_diff:
            max_diff = diff
    assert max_diff <= 1e-6, f"Vectorization parity failed: max_abs_diff={max_diff}"
    return {
        "max_abs_diff": max_diff,
        "v1_loop_ms_max": round(max(t_old), 2),
        "v2_vec_ms_max": round(max(t_new), 2),
        "speedup_x": round(float(np.mean(t_old) / max(float(np.mean(t_new)), 1e-6)), 1),
    }


def self_check() -> None:
    """Verify vectorization parity, adaptive sigma table, JPEG detector accuracy, and speed."""
    vec_stats = _verify_vectorization_parity()

    # Exact adaptive sigma schedule checks
    assert compute_adaptive_ddnm_sigma(3.0) == 0.80
    assert compute_adaptive_ddnm_sigma(5.0) == 0.80
    assert compute_adaptive_ddnm_sigma(5.01) == 0.70
    assert compute_adaptive_ddnm_sigma(9.0) == 0.70
    assert compute_adaptive_ddnm_sigma(9.01) == 0.40
    assert compute_adaptive_ddnm_sigma(16.0) == 0.40
    assert compute_adaptive_ddnm_sigma(4.0, jpeg_detected=True) == 0.60
    assert compute_adaptive_ddnm_sigma(8.0, jpeg_detected=True) == 0.525
    assert compute_adaptive_ddnm_sigma(12.0, jpeg_detected=True) == 0.30

    # Verify JPEG detector across all 88 frozen cohort cases using v1 cached est_grid
    manifest = json.loads(V1_MANIFEST_PATH.read_text(encoding="utf-8"))
    v1_receipt = json.loads(V1_RECEIPT_PATH.read_text(encoding="utf-8"))
    eg_map = {c["case_id"]: c.get("est_grid") for c in v1_receipt["cases"]}
    tp = fp = fn = tn = clean_fp = 0
    det_ms_list = []
    for c in manifest["cases"]:
        obs = np.asarray(Image.open(REPO_ROOT / c["input_path"]).convert("RGB"), dtype=np.uint8)
        eg = eg_map.get(c["case_id"])
        t0 = time.perf_counter()
        res = detect_mosaic_jpeg_blockiness(obs, eg)
        det_ms_list.append((time.perf_counter() - t0) * 1000.0)
        is_jpg = c["kind"] == "compound"
        pred = bool(res["jpeg_detected"])
        if is_jpg and pred:
            tp += 1
        elif is_jpg and not pred:
            fn += 1
        elif not is_jpg and pred:
            fp += 1
            if c["kind"] == "clean":
                clean_fp += 1
        else:
            tn += 1

    # Verify all 4 post-projection variants on P=3 (worst-case latency) and P=16
    rng = np.random.default_rng(42)
    x_cf = rng.random((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.float32)
    y_obs = rng.random((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.float32)
    lat_check = {}
    for p in (3.0, 8.0, 16.0):
        gp = {"P_x": p, "P_y": p, "phi_x": 1.0, "phi_y": 2.0, "high_confidence": True}
        for vname in V2_PURE_POST_VARIANTS:
            t0 = time.perf_counter()
            out, meta = adaptive_ddnm_post_project(x_cf, y_obs, gp, vname, jpeg_detected=(p == 8.0))
            ms = (time.perf_counter() - t0) * 1000.0
            assert out.shape == (256, 256, 3) and out.dtype == np.float32
            assert np.isfinite(out).all() and float(out.min()) >= 0.0 and float(out.max()) <= 1.0
            lat_check[f"p{int(p)}_{vname}_ms"] = round(ms, 2)

    # Clean-control no-op verification
    gt_dummy = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    noop_out, noop_meta = jpeg_aware_prefilter_prep(gt_dummy, pixelation_detected=False, clean_control=True)
    assert np.array_equal(noop_out, gt_dummy) and noop_meta["method"] == "noop_clean_control"
    post_noop, post_noop_meta = adaptive_ddnm_post_project(x_cf, y_obs, None, "v2b_feathered_ddnm")
    assert np.array_equal(post_noop, x_cf) and not post_noop_meta["applied"]

    print(
        json.dumps(
            {
                "self_check": "PASS",
                "vectorization_parity": vec_stats,
                "jpeg_detector": {
                    "tp": tp,
                    "fn": fn,
                    "fp": fp,
                    "tn": tn,
                    "clean_fp": clean_fp,
                    "det_ms_p50": round(float(np.percentile(det_ms_list, 50)), 2),
                    "det_ms_p95": round(float(np.percentile(det_ms_list, 95)), 2),
                },
                "variant_latency_ms": lat_check,
            },
            indent=2,
        ),
        flush=True,
    )


def _merge_v1_baseline_aggregates(
    aggregates: Dict[str, Dict[str, Any]], v1_receipt: Dict[str, Any]
) -> None:
    """Attach frozen v1 baseline rows (`arm0_v038`, `arm1_bspline_ddnm_075`) to every stratum."""
    v1_agg = v1_receipt["aggregates"]
    for grp, target in aggregates.items():
        if grp not in v1_agg:
            continue
        for bname in ("arm0_v038", "arm1_bspline_ddnm_075"):
            if bname in v1_agg[grp]:
                row = dict(v1_agg[grp][bname])
                row.setdefault("detect_jpeg_ms_p50", 0.0)
                row.setdefault("detect_jpeg_ms_p95", 0.0)
                row.setdefault("ddnm_post_only_ms_p50", row.get("post_ms_p50"))
                row.setdefault("ddnm_post_only_ms_p95", row.get("post_ms_p95"))
                # Insert baseline rows cleanly without overwriting v2 arms
                if bname not in target:
                    target[bname] = row


def run_ablation_v2(*, workers: int = 3, resume: bool = True, cleanup: bool = True) -> Dict[str, Any]:
    t_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    vec_stats = _verify_vectorization_parity()
    print(f"[parity] cell_average_project_fast max_abs_diff={vec_stats['max_abs_diff']:.2e} ({vec_stats['speedup_x']}x faster)", flush=True)

    manifest = json.loads(V1_MANIFEST_PATH.read_text(encoding="utf-8"))
    v1_receipt = json.loads(V1_RECEIPT_PATH.read_text(encoding="utf-8"))
    cases = list(manifest["cases"])
    first_id = manifest["identities"][0]["id"]
    contact_strata = set(CONTACT_STRATA_LABELS.keys())
    cache_dir = CACHE_DIR if resume else None

    print(f"[run] Phase 2a: {len(cases)} cases (80 degraded V3.4 forwards + 8 clean no-ops + 4 arm0 tiles) on {workers} workers...", flush=True)
    records: List[Dict[str, Any]] = []
    if workers <= 1:
        _init_worker()
        for idx, case in enumerate(cases, 1):
            save_tiles = case["identity_id"] == first_id and case["stratum_key"] in contact_strata
            rec = _process_case_pure_post(case, save_contact_tiles=save_tiles, cache_dir=cache_dir)
            records.append(rec)
            print(
                f"[p2a {idx:02d}/{len(cases):02d}] {case['case_id']:38s} "
                f"jpg={int(rec['jpeg_diag']['jpeg_detected'])} wall={rec['case_wall_ms']:.0f}ms",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            futs = {}
            for case in cases:
                save_tiles = case["identity_id"] == first_id and case["stratum_key"] in contact_strata
                futs[pool.submit(_process_case_pure_post, case, save_contact_tiles=save_tiles, cache_dir=cache_dir)] = case
            done_n = 0
            for fut in as_completed(futs):
                rec = fut.result()
                records.append(rec)
                done_n += 1
                print(
                    f"[p2a {done_n:02d}/{len(cases):02d}] {rec['case_id']:38s} "
                    f"jpg={int(rec['jpeg_diag']['jpeg_detected'])} wall={rec['case_wall_ms']:.0f}ms",
                    flush=True,
                )

    order = {c["case_id"]: i for i, c in enumerate(cases)}
    records.sort(key=lambda r: order.get(r["case_id"], 999999))

    # JPEG detector confusion matrix across all 88 cases
    tp = fn = fp = tn = clean_fp = 0
    compound_total = non_compound_total = clean_total = 0
    for r in records:
        is_jpg = r["kind"] == "compound"
        pred = bool(r["jpeg_diag"]["jpeg_detected"])
        if is_jpg:
            compound_total += 1
            if pred:
                tp += 1
            else:
                fn += 1
        else:
            non_compound_total += 1
            if r["kind"] == "clean":
                clean_total += 1
            if pred:
                fp += 1
                if r["kind"] == "clean":
                    clean_fp += 1
            else:
                tn += 1

    print(
        f"[jpeg-det] TP={tp}/{compound_total} FN={fn} FP={fp}/{non_compound_total} clean_FP={clean_fp}/{clean_total}",
        flush=True,
    )

    def _build_agg(recs: List[Dict[str, Any]], cands: List[str]) -> Dict[str, Dict[str, Any]]:
        deg_r = [r for r in recs if r["kind"] != "clean"]
        cln_r = [r for r in recs if r["kind"] == "clean"]
        agg: Dict[str, Dict[str, Any]] = {}
        for grp in STRATA_ORDER:
            gr = [r for r in deg_r if r["stratum_group"] == grp]
            if gr:
                agg[grp] = _aggregate_group(gr, cands)
        agg["All Degraded"] = _aggregate_group(deg_r, cands)
        agg["Clean Controls"] = _aggregate_group(cln_r, cands)
        _merge_v1_baseline_aggregates(agg, v1_receipt)
        return agg

    pure_cands = ["arm1_bspline_ddnm_075_v2repro", *V2_PURE_POST_VARIANTS]
    agg_pure = _build_agg(records, pure_cands)
    gate_pure = _evaluate_gates(agg_pure, list(V2_PURE_POST_VARIANTS), clean_fp_count=int(manifest["clean_fp_count"]))
    any_pure_pass = any(g["all_pass"] for g in gate_pure.values())
    print(f"[gates-pure] any_pass={any_pure_pass}", flush=True)
    for vn in V2_PURE_POST_VARIANTS:
        g = gate_pure[vn]
        print(
            f"  {vn:28s} {g['gates_passed']}/5 "
            f"arc={g['gate1_arcface_ge_06006']['value']} "
            f"mae={g['gate2_mae_le_00316']['value']} "
            f"cring={g['gate3_coarse_ring_lt_04151']['value']} "
            f"jssim={g['gate4_compound_ssim7_ge_07430']['value']} "
            f"p95={g['gate5_clean_and_lat']['post_ms_p95']}ms",
            flush=True,
        )

    all_candidate_names = list(V2_PURE_POST_VARIANTS)
    jpeg_prefilter_evaluated = False
    jpeg_prefilter_modes: Tuple[str, ...] = ("gauss_035p", "blend_50")

    if not any_pure_pass:
        # Evaluate JPEG-aware pre-filter ONLY on blind jpeg_detected=True cases
        jpeg_cases = [
            (c, r)
            for c, r in zip(cases, records)
            if r["kind"] != "clean" and bool(r["jpeg_diag"]["jpeg_detected"])
        ]
        if jpeg_cases:
            jpeg_prefilter_evaluated = True
            print(
                f"[run] Phase 2b: Pure-post did not clear all 5 gates; evaluating blind JPEG-aware pre-filters "
                f"({jpeg_prefilter_modes}) on {len(jpeg_cases)} jpeg_detected cases...",
                flush=True,
            )
            pf_results: Dict[str, Dict[str, Any]] = {}
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
                futs = {}
                for c, r in jpeg_cases:
                    save_tiles = c["identity_id"] == first_id and c["stratum_key"] in contact_strata
                    futs[
                        pool.submit(
                            _process_case_jpeg_prefilter,
                            c,
                            est_grid=r["est_grid"],
                            jpeg_diag=r["jpeg_diag"],
                            save_contact_tiles=save_tiles,
                            modes=jpeg_prefilter_modes,
                        )
                    ] = c["case_id"]
                done_n = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    pf_results[res["case_id"]] = res["arms"]
                    done_n += 1
                    print(f"[p2b {done_n:02d}/{len(jpeg_cases):02d}] {res['case_id']}", flush=True)

            # Compose full 88-case hybrid arms: prefilter on jpeg_detected=True, pure-post otherwise
            mode_short = {"gauss_035p": "v2e_jpeg_gauss035p", "blend_50": "v2f_jpeg_blend50"}
            post_variants = ("v2b_feathered_ddnm", "v2c_luma_damped_ddnm", "v2d_hybrid_unsharp_guard")
            hybrid_names = [f"{mode_short[m]}__{pv}" for m in jpeg_prefilter_modes for pv in post_variants]
            for r in records:
                for hname in hybrid_names:
                    _, pv = hname.split("__", 1)
                    if r["case_id"] in pf_results and hname in pf_results[r["case_id"]]:
                        r["arms"][hname] = pf_results[r["case_id"]][hname]
                    else:
                        r["arms"][hname] = dict(r["arms"][pv])
            all_candidate_names.extend(hybrid_names)

    full_arm_order = ["arm1_bspline_ddnm_075_v2repro", *all_candidate_names]
    aggregates = _build_agg(records, full_arm_order)
    # Reorder each group so v1 baselines appear first for readability
    ordered_agg: Dict[str, Dict[str, Any]] = {}
    for grp, table in aggregates.items():
        new_t: Dict[str, Any] = {}
        for k in ("arm0_v038", "arm1_bspline_ddnm_075", *full_arm_order):
            if k in table:
                new_t[k] = table[k]
        ordered_agg[grp] = new_t

    gate_matrix = _evaluate_gates(
        ordered_agg, all_candidate_names, clean_fp_count=int(manifest["clean_fp_count"])
    )
    winner = _select_winner(ordered_agg, gate_matrix, all_candidate_names)
    winning_cfg = _winning_config_for(winner)

    contact_sheets = _render_contact_sheets(manifest, winner)

    _ensure_paths()
    from implementation.runtime import CODEFORMER_BASE_STATE, CODEFORMER_BASE_FILE, V34_FILE, V34_STATE
    fiqa_path = REPO_ROOT / "integrated_app/models/detection/ediffiqa_tiny_jun2024.onnx"
    dgp_path = REPO_ROOT / "checkpoints/dgp_epoch_5.pth"
    w600k_path = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"

    wall_s = time.perf_counter() - t_start
    clean_maes = [r["arms"][winner]["mae"] for r in records if r["kind"] == "clean"]
    # Parity check: our vectorized arm1_bspline_ddnm_075_v2repro vs frozen v1 arm1_bspline_ddnm_075
    v1_all_b075 = v1_receipt["aggregates"]["All Degraded"]["arm1_bspline_ddnm_075"]
    v2_all_b075 = ordered_agg["All Degraded"]["arm1_bspline_ddnm_075_v2repro"]

    receipt = {
        "schema_version": "2.0",
        "phase": "phase2_adaptive_ddnm_v2_ablation",
        "git_head": _git_head(),
        "wall_clock_seconds": round(wall_s, 2),
        "workers": workers,
        "torch_num_threads_per_worker": 4,
        "dtype": "float32",
        "device": "cpu",
        "context_manager": "torch.no_grad()",
        "winner_arm": winner,
        "winning_config": winning_cfg,
        "gate_targets": GATE_TARGETS,
        "jpeg_prefilter_evaluated": jpeg_prefilter_evaluated,
        "vectorization_parity": vec_stats,
        "v1_repro_check": {
            "v1_all_degraded_mae": v1_all_b075["mae"],
            "v2repro_all_degraded_mae": v2_all_b075["mae"],
            "mae_abs_delta": round(abs(v1_all_b075["mae"] - v2_all_b075["mae"]), 6),
            "v1_all_degraded_arcface": v1_all_b075["identity_cosine"],
            "v2repro_all_degraded_arcface": v2_all_b075["identity_cosine"],
            "v1_post_ms_p95": v1_all_b075["post_ms_p95"],
            "v2repro_post_ms_p95": v2_all_b075["post_ms_p95"],
        },
        "jpeg_detector_diagnostics": {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "compound_total": compound_total,
            "non_compound_total": non_compound_total,
            "clean_fp": clean_fp,
            "clean_total": clean_total,
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
        },
        "clean_control_verification": {
            "winner_noop_mae": max(clean_maes) if clean_maes else None,
            "clean_fp_count": int(manifest["clean_fp_count"]),
            "jpeg_clean_fp_count": clean_fp,
        },
        "models": {
            "dgp_epoch_5_sha256": _sha256_file(dgp_path) if dgp_path.is_file() else None,
            "codeformer_base_sha256": CODEFORMER_BASE_FILE["sha256"],
            "codeformer_base_state": CODEFORMER_BASE_STATE,
            "v34_npz_sha256": V34_FILE["sha256"],
            "v34_state": V34_STATE,
            "ediffiqa_t_sha256": _sha256_file(fiqa_path) if fiqa_path.is_file() else None,
        },
        "fr_backbone": v1_receipt["fr_backbone"],
        "cohort_summary": {
            "identity_count": manifest["identity_count"],
            "strata_count": manifest["strata_count"],
            "case_count": len(records),
            "degraded_count": sum(1 for r in records if r["kind"] != "clean"),
            "clean_control_count": sum(1 for r in records if r["kind"] == "clean"),
            "manifest_path": V1_MANIFEST_PATH.relative_to(REPO_ROOT).as_posix(),
            "manifest_sha256": _sha256_file(V1_MANIFEST_PATH),
            "v1_receipt_sha256": _sha256_file(V1_RECEIPT_PATH),
        },
        "gate_matrix": gate_matrix,
        "contact_sheets": contact_sheets,
        "aggregates": ordered_agg,
        "cases": records,
    }

    receipt_path = OUTPUT_DIR / "ablation_v2_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    summary_path = OUTPUT_DIR / "ablation_v2_summary.md"
    _write_summary_md(receipt, summary_path)

    if cleanup:
        for tmp_dir in (CACHE_DIR, TILES_DIR):
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)

    print(
        f"[done] Wrote {receipt_path.name}, {summary_path.name}, {len(contact_sheets)} contact sheets "
        f"in {wall_s:.1f}s | winner={winner} ({gate_matrix[winner]['gates_passed']}/5, all_pass={gate_matrix[winner]['all_pass']})",
        flush=True,
    )
    return receipt


def _process_case_v2g(
    case: Dict[str, Any],
    *,
    save_contact_tiles: bool = False,
) -> Dict[str, Any]:
    """Run single-pass V3.4 (blend_50 on blind jpeg_detected, else bspline) and score all V2G_SPECS."""
    _ensure_paths()
    import torch
    from implementation.fiqa_scorer import score_face_crops_fiqa
    from implementation.quality import compute_edge_ringing_index

    if "restorer" not in _WORKER_STATE:
        _init_worker()
    restorer = _WORKER_STATE["restorer"]
    embedder = _WORKER_STATE["embedder"]

    case_id = case["case_id"]
    gt_rgb = np.asarray(Image.open(REPO_ROOT / case["gt_path"]).convert("RGB"), dtype=np.uint8)
    obs_rgb = np.asarray(Image.open(REPO_ROOT / case["input_path"]).convert("RGB"), dtype=np.uint8)
    obs_f32 = obs_rgb.astype(np.float32) / np.float32(255.0)
    obs_grid_true = case["grid_params_true"]
    px_detected = bool(case["pixelation_signal"]["suspected"])
    full_mask = np.ones((CANVAS_SIZE, CANVAS_SIZE), dtype=bool)
    gt_emb = embedder.embed_rgb(gt_rgb)

    t_g0 = time.perf_counter()
    est_grid = v1.estimate_mosaic_grid(obs_rgb)
    grid_ms = (time.perf_counter() - t_g0) * 1000.0
    ddnm_grid = v1.blind_ddnm_grid_or_none(est_grid)
    t_j0 = time.perf_counter()
    jpeg_diag = detect_mosaic_jpeg_blockiness(obs_rgb, ddnm_grid)
    det_ms = (time.perf_counter() - t_j0) * 1000.0
    jpeg_det = bool(jpeg_diag["jpeg_detected"])

    t_pf = time.perf_counter()
    pre_u8, pre_meta = jpeg_aware_prefilter_prep(
        obs_rgb,
        pixelation_detected=px_detected,
        clean_control=False,
        grid_params=est_grid,
        jpeg_detected=jpeg_det,
        mode="blend_50",
    )
    pf_ms = (time.perf_counter() - t_pf) * 1000.0
    prep_ms = grid_ms + det_ms + pf_ms

    t_v = time.perf_counter()
    with torch.no_grad():
        cf_f32 = restorer.restore_canvas(pre_u8, full_mask, verify_weights=False)
    v34_ms = (time.perf_counter() - t_v) * 1000.0
    tel = dict(restorer.last_telemetry)

    # Also save arm0_v038 & arm1_bspline_ddnm_075 tiles strictly on the 4 contact-sheet cases
    if save_contact_tiles:
        cdir = TILES_DIR / case_id
        cdir.mkdir(parents=True, exist_ok=True)
        prep0_u8, _ = v1.arm0_prepare_v038(obs_rgb, pixelation_detected=px_detected, clean_control=False)
        with torch.no_grad():
            arm0_f32 = restorer.restore_canvas(prep0_u8, full_mask, verify_weights=False)
        Image.fromarray(_floor_uint8(arm0_f32)).save(cdir / "arm0_v038.png", format="PNG")
        if jpeg_det:
            bs_u8, _ = v1.cell_centroid_bspline_prep(obs_rgb, pixelation_detected=px_detected, clean_control=False, grid_params=est_grid)
            with torch.no_grad():
                bs_f32 = restorer.restore_canvas(bs_u8, full_mask, verify_weights=False)
        else:
            bs_f32 = cf_f32
        b075_f32 = _ddnm_v1_fast(bs_f32, obs_f32, ddnm_grid, 0.75) if ddnm_grid else bs_f32.copy()
        Image.fromarray(_floor_uint8(b075_f32)).save(cdir / "arm1_bspline_ddnm_075_v2repro.png", format="PNG")

    arm_f32: Dict[str, np.ndarray] = {}
    arm_u8: Dict[str, np.ndarray] = {}
    arm_timing: Dict[str, Tuple[float, float]] = {}
    arm_meta: Dict[str, Dict[str, Any]] = {}
    for spec in V2G_SPECS:
        name = spec["name"]
        tp0 = time.perf_counter()
        out_f, pmeta = adaptive_ddnm_parametric_project(
            cf_f32,
            obs_f32,
            ddnm_grid,
            sigma_fine=spec["sigma_fine"],
            sigma_medium=spec["sigma_medium"],
            sigma_coarse=spec["sigma_coarse"],
            sigma_jpeg_mult=spec["sigma_jpeg_mult"],
            feather_enabled=spec["feather_enabled"],
            feather_min_period=spec["feather_min_period"],
            bilateral_enabled=spec["bilateral_enabled"],
            bilateral_min_period=spec["bilateral_min_period"],
            jpeg_detected=jpeg_det,
        )
        ddnm_ms = (time.perf_counter() - tp0) * 1000.0
        arm_f32[name] = out_f
        arm_u8[name] = _floor_uint8(out_f)
        arm_timing[name] = (ddnm_ms, det_ms + ddnm_ms)
        arm_meta[name] = {**pmeta, "prefilter": pre_meta}

    ordered = list(arm_u8.keys())
    fiqa_scores = score_face_crops_fiqa([arm_u8[k] for k in ordered])
    arms_out: Dict[str, Dict[str, Any]] = {}
    for aname, fsc in zip(ordered, fiqa_scores):
        ddnm_ms, cum_post_ms = arm_timing[aname]
        metrics = _score_arm_metrics(
            u8=arm_u8[aname],
            f32=arm_f32[aname],
            gt_rgb=gt_rgb,
            obs_f32=obs_f32,
            obs_grid_true=obs_grid_true,
            ddnm_grid=ddnm_grid,
            gt_emb=gt_emb,
            embedder=embedder,
            fiqa_score=fsc,
            ring_fn=compute_edge_ringing_index,
        )
        arms_out[aname] = {
            **metrics,
            "prep_ms": round(prep_ms, 3),
            "v34_ms": round(v34_ms, 2),
            "detect_jpeg_ms": round(det_ms, 3),
            "ddnm_post_only_ms": round(ddnm_ms, 3),
            "post_ms": round(cum_post_ms, 3),
            "total_ms": round(prep_ms + v34_ms + ddnm_ms, 2),
            "post_meta": arm_meta[aname],
            "telemetry": tel,
        }

    if save_contact_tiles:
        cdir = TILES_DIR / case_id
        for aname, img_u8 in arm_u8.items():
            Image.fromarray(img_u8).save(cdir / f"{aname}.png", format="PNG")

    return {"case_id": case_id, "jpeg_detected": jpeg_det, "arms": arms_out}


def run_v2g_sweep(*, workers: int = 3, cleanup: bool = True) -> Dict[str, Any]:
    """Run targeted calibrated V2G_SPECS sweep and merge into ablation_v2_receipt.json."""
    receipt_path = OUTPUT_DIR / "ablation_v2_receipt.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Missing {receipt_path}; run `run` first.")
    t_start = time.perf_counter()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    manifest = json.loads(V1_MANIFEST_PATH.read_text(encoding="utf-8"))
    v1_receipt = json.loads(V1_RECEIPT_PATH.read_text(encoding="utf-8"))
    cases = list(manifest["cases"])
    deg_cases = [c for c in cases if c["kind"] != "clean"]
    first_id = manifest["identities"][0]["id"]
    contact_strata = set(CONTACT_STRATA_LABELS.keys())

    print(f"[v2g] Running {len(deg_cases)} single-pass cases (blend_50 on jpeg_detected, else bspline) on {workers} workers...", flush=True)
    v2g_map: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futs = {}
        for c in deg_cases:
            save_tiles = c["identity_id"] == first_id and c["stratum_key"] in contact_strata
            futs[pool.submit(_process_case_v2g, c, save_contact_tiles=save_tiles)] = c["case_id"]
        done_n = 0
        for fut in as_completed(futs):
            res = fut.result()
            v2g_map[res["case_id"]] = res["arms"]
            done_n += 1
            if done_n % 8 == 0 or done_n == len(deg_cases):
                print(f"[v2g {done_n:02d}/{len(deg_cases):02d}] {res['case_id']} jpg={int(res['jpeg_detected'])}", flush=True)

    # Merge V2G_SPECS into existing per-case records (clean controls copy exact 0.0 no-op entry)
    v2g_names = [s["name"] for s in V2G_SPECS]
    records = receipt["cases"]
    for r in records:
        if r["kind"] == "clean":
            base_clean = dict(r["arms"]["v2b_feathered_ddnm"])
            for vn in v2g_names:
                r["arms"][vn] = dict(base_clean)
        elif r["case_id"] in v2g_map:
            for vn, entry in v2g_map[r["case_id"]].items():
                r["arms"][vn] = entry

    existing_arms = list(receipt["aggregates"]["All Degraded"].keys())
    all_arm_keys = [k for k in existing_arms if k not in v2g_names] + v2g_names
    baseline_keys = {"arm0_v038", "arm1_bspline_ddnm_075", "arm1_bspline_ddnm_075_v2repro"}
    candidate_names = [k for k in all_arm_keys if k not in baseline_keys]

    deg_r = [r for r in records if r["kind"] != "clean"]
    cln_r = [r for r in records if r["kind"] == "clean"]
    eval_keys = [k for k in all_arm_keys if k not in ("arm0_v038", "arm1_bspline_ddnm_075")]
    ordered_agg: Dict[str, Dict[str, Any]] = {}
    for grp in STRATA_ORDER:
        gr = [r for r in deg_r if r["stratum_group"] == grp]
        ordered_agg[grp] = _aggregate_group(gr, eval_keys)
    ordered_agg["All Degraded"] = _aggregate_group(deg_r, eval_keys)
    ordered_agg["Clean Controls"] = _aggregate_group(cln_r, eval_keys)
    _merge_v1_baseline_aggregates(ordered_agg, v1_receipt)
    # Reorder baselines first
    final_agg: Dict[str, Dict[str, Any]] = {}
    for grp, table in ordered_agg.items():
        final_agg[grp] = {k: table[k] for k in ("arm0_v038", "arm1_bspline_ddnm_075", *eval_keys) if k in table}

    gate_matrix = _evaluate_gates(final_agg, candidate_names, clean_fp_count=int(manifest["clean_fp_count"]))
    winner = _select_winner(final_agg, gate_matrix, candidate_names)
    winning_cfg = _winning_config_for(winner)
    contact_sheets = _render_contact_sheets(manifest, winner)

    receipt["wall_clock_seconds"] = round(float(receipt["wall_clock_seconds"]) + (time.perf_counter() - t_start), 2)
    receipt["v2g_sweep_seconds"] = round(time.perf_counter() - t_start, 2)
    receipt["winner_arm"] = winner
    receipt["winning_config"] = winning_cfg
    receipt["gate_matrix"] = gate_matrix
    receipt["contact_sheets"] = contact_sheets
    receipt["aggregates"] = final_agg
    receipt["clean_control_verification"]["winner_noop_mae"] = max(
        r["arms"][winner]["mae"] for r in records if r["kind"] == "clean"
    )

    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    summary_path = OUTPUT_DIR / "ablation_v2_summary.md"
    _write_summary_md(receipt, summary_path)

    if cleanup:
        for tmp_dir in (CACHE_DIR, TILES_DIR):
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)

    print(
        f"[v2g-done] winner={winner} ({gate_matrix[winner]['gates_passed']}/5, "
        f"all_pass={gate_matrix[winner]['all_pass']}) in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )
    for vn in v2g_names:
        g = gate_matrix[vn]
        print(
            f"  {vn:32s} {g['gates_passed']}/5 "
            f"arc={g['gate1_arcface_ge_06006']['value']} "
            f"mae={g['gate2_mae_le_00316']['value']} "
            f"cring={g['gate3_coarse_ring_lt_04151']['value']} "
            f"jssim={g['gate4_compound_ssim7_ge_07430']['value']} "
            f"p95={g['gate5_clean_and_lat']['post_ms_p95']}ms",
            flush=True,
        )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Adaptive DDNM v2 Zero-Training Ablation Harness")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-check")
    p_run = sub.add_parser("run")
    p_run.add_argument("--workers", type=int, default=3)
    p_run.add_argument("--no-resume", action="store_true")
    p_run.add_argument("--keep-temp", action="store_true")
    p_v2g = sub.add_parser("run-v2g")
    p_v2g.add_argument("--workers", type=int, default=3)
    p_v2g.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()
    if args.cmd == "self-check":
        self_check()
    elif args.cmd == "run":
        run_ablation_v2(workers=args.workers, resume=not args.no_resume, cleanup=not args.keep_temp)
    elif args.cmd == "run-v2g":
        run_v2g_sweep(workers=args.workers, cleanup=not args.keep_temp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
