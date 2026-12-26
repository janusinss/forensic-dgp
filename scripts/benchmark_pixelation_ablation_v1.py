#!/usr/bin/env python3
"""Pixelation Restoration Multi-Lever Ablation Harness (CPU FP32, v1).

Read-only evaluation against frozen CodeFormer V3.4 (`integrated_app/`).
Creates/updates artifacts strictly under `outputs/pixelation_ablation_v1/`.

Key importable primitives:
- `estimate_mosaic_grid(rgb)`
- `cell_centroid_bspline_prep(rgb, *, pixelation_detected, clean_control=False, grid_params=None)`
- `v34_ablation_hooks(restorer, *, w_scales=None, alpha_adain=None)`
- `cell_average_project(img, grid_params)`
- `ddnm_soft_ibp_project(x_cf, y_obs, grid_params, sigma)`
- `select_constrained_multi_objective(candidates, *, baseline_block_mse, ringing_cap=0.35)`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_APP_ROOT = REPO_ROOT / "integrated_app"
OUTPUT_DIR = REPO_ROOT / "outputs" / "pixelation_ablation_v1"
COHORT_DIR = OUTPUT_DIR / "cohort"
CONTACT_SHEET_DIR = OUTPUT_DIR / "contact_sheets"
CACHE_DIR = OUTPUT_DIR / "_case_cache"

FIXED_SEED = 20261226
CANVAS_SIZE = 256
SITES: Tuple[str, ...] = ("32", "64", "128", "256")
FORBIDDEN_FINAL_TOKENS: Tuple[str, ...] = (
    "chokepoint",
    "survface",
    "qmul",
    "reserved_evaluation",
    "final_holdout",
    "p1e_s1",
)

# Strata definitions: 11 cells per identity (10 degraded + 1 clean control)
STRATA_SPECS: Tuple[Dict[str, Any], ...] = (
    {"key": "p3", "group": "Fine (P<=4)", "kind": "integer", "period": 3.0, "jpeg_q": None},
    {"key": "p4", "group": "Fine (P<=4)", "kind": "integer", "period": 4.0, "jpeg_q": None},
    {"key": "p6", "group": "Medium (P=6-8)", "kind": "integer", "period": 6.0, "jpeg_q": None},
    {"key": "p8", "group": "Medium (P=6-8)", "kind": "integer", "period": 8.0, "jpeg_q": None},
    {"key": "p12", "group": "Coarse (P=12-16)", "kind": "integer", "period": 12.0, "jpeg_q": None},
    {"key": "p16", "group": "Coarse (P=12-16)", "kind": "integer", "period": 16.0, "jpeg_q": None},
    {"key": "frac_p4p5", "group": "Fractional (P=4.5,7.5)", "kind": "fractional", "period": 4.5, "jpeg_q": None},
    {"key": "frac_p7p5", "group": "Fractional (P=4.5,7.5)", "kind": "fractional", "period": 7.5, "jpeg_q": None},
    {"key": "compound_jpeg_p6", "group": "Compound (JPEG+Mosaic)", "kind": "compound", "period": 6.0, "jpeg_q": 30},
    {"key": "compound_jpeg_p8", "group": "Compound (JPEG+Mosaic)", "kind": "compound", "period": 8.0, "jpeg_q": 30},
    {"key": "clean_control", "group": "Clean Controls", "kind": "clean", "period": None, "jpeg_q": None},
)

W_SCALES_A: Dict[str, float] = {"32": 0.75, "64": 0.55, "128": 0.25, "256": 0.10}
W_SCALES_B: Dict[str, float] = {"32": 0.80, "64": 0.60, "128": 0.30, "256": 0.15}
DDNM_SIGMAS: Tuple[float, ...] = (0.50, 0.75, 1.00)
RINGING_CAP = 0.35

# Arms evaluated for every case
V34_ARMS: Tuple[Dict[str, Any], ...] = (
    {"name": "arm0_v038", "prep": "arm0", "w_scales": None, "alpha_adain": 1.0},
    {"name": "arm1_bspline", "prep": "arm1", "w_scales": None, "alpha_adain": 1.0},
    {"name": "arm2a_w_desc_a", "prep": "arm0", "w_scales": W_SCALES_A, "alpha_adain": 1.0},
    {"name": "arm2b_w_desc_b", "prep": "arm0", "w_scales": W_SCALES_B, "alpha_adain": 1.0},
    {"name": "arm3a_adain_060", "prep": "arm0", "w_scales": None, "alpha_adain": 0.60},
    {"name": "arm3b_adain_040", "prep": "arm0", "w_scales": None, "alpha_adain": 0.40},
    {"name": "arm5a_bspline_wa_a060", "prep": "arm1", "w_scales": W_SCALES_A, "alpha_adain": 0.60},
    {"name": "arm5b_bspline_wb_a060", "prep": "arm1", "w_scales": W_SCALES_B, "alpha_adain": 0.60},
    {"name": "arm5c_bspline_wa_a040", "prep": "arm1", "w_scales": W_SCALES_A, "alpha_adain": 0.40},
)


def _ensure_sys_path() -> None:
    """Place integrated_app first so runtime.py origin checks succeed."""
    ia = str(INTEGRATED_APP_ROOT)
    root = str(REPO_ROOT)
    if ia in sys.path:
        sys.path.remove(ia)
    sys.path.insert(0, ia)
    if root not in sys.path:
        sys.path.append(root)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_head_sha() -> str:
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
    arr_f = arr.astype(np.float32, copy=True)
    if not np.isfinite(arr_f).all():
        raise ValueError("Non-finite values in image array.")
    return arr_f


def _to_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.copy()
    arr_f = _to_float01(arr)
    return np.clip(np.rint(arr_f * np.float32(255.0)), 0, 255).astype(np.uint8)


def _floor_uint8_from_float01(img_f: np.ndarray) -> np.ndarray:
    """Match repository delivery convention: clip [0,1], floor(float32 * 255)."""
    arr = np.asarray(img_f, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite float image encountered.")
    return np.floor(np.clip(arr, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)


def _to_gray_255(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        g = arr.astype(np.float32)
        if arr.dtype != np.uint8 and float(g.max()) <= 1.5:
            g = g * np.float32(255.0)
        return g
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}.")
    arr_f = arr.astype(np.float32)
    if arr.dtype != np.uint8 and float(arr_f.max()) <= 1.5:
        arr_f = arr_f * np.float32(255.0)
    return (
        arr_f[..., 0] * np.float32(0.299)
        + arr_f[..., 1] * np.float32(0.587)
        + arr_f[..., 2] * np.float32(0.114)
    )


# ---------------------------------------------------------------------------
# Arm 1: Spectral + Sub-Pixel Phase Mosaic Grid Estimator & B-Spline Prep
# ---------------------------------------------------------------------------

def _score_axis_period_phase(
    profile: np.ndarray,
    period: float,
    baseline: float,
    phase_step: float = 0.25,
    phase_center: Optional[float] = None,
    phase_half_width: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Return (score, best_boundary_idx, contrast_ratio) for a 1D gradient profile.

    `best_boundary_idx` is the peak position `b` in `np.diff(gray)` (so the pixel
    boundary between blocks lies at `phi = (b + 1.0) % period`).
    """
    n = profile.size
    if period < 2.2 or n < max(12, int(math.ceil(period * 3))):
        return 0.0, 0.0, 1.0
    n_steps = int(n / period)
    if n_steps < 3:
        return 0.0, 0.0, 1.0
    max_idx = n - 1
    if phase_center is not None and phase_half_width is not None:
        phases = np.arange(
            phase_center - phase_half_width,
            phase_center + phase_half_width + 1e-9,
            phase_step,
            dtype=np.float64,
        ) % period
    else:
        phases = np.arange(0.0, period, phase_step, dtype=np.float64)
    if phases.size == 0:
        return 0.0, 0.0, 1.0

    # Centers of boundaries and interiors along the 1D gradient profile
    k = np.arange(n_steps, dtype=np.float64)[None, :]
    b_pos = phases[:, None] + period * k
    valid = b_pos[:, -1] <= max_idx
    if not np.any(valid):
        n_steps -= 1
        if n_steps < 3:
            return 0.0, 0.0, 1.0
        k = np.arange(n_steps, dtype=np.float64)[None, :]
        b_pos = phases[:, None] + period * k
        valid = b_pos[:, -1] <= max_idx
    if not np.any(valid):
        return 0.0, 0.0, 1.0
    phases = phases[valid]
    b_pos = b_pos[valid]

    def _interp(pos: np.ndarray) -> np.ndarray:
        pos_c = np.clip(pos, 0.0, float(max_idx))
        i0 = pos_c.astype(np.intp)
        frac = pos_c - i0
        i1 = np.minimum(i0 + 1, max_idx)
        return profile[i0] + frac * (profile[i1] - profile[i0])

    # For fractional/bilinear-blurred edges, allow 1-pixel peak neighborhood check
    e0 = _interp(b_pos)
    m_pos = (b_pos[:, 1:] + b_pos[:, :-1]) * 0.5
    m0 = _interp(m_pos)

    # Robust trimmed location estimator (resistant to single strong facial edge)
    def _robust_row_mean(vals: np.ndarray) -> np.ndarray:
        if vals.shape[1] >= 10:
            s = np.sort(vals, axis=1)
            trim = max(1, vals.shape[1] // 10)
            return s[:, trim:-trim].mean(axis=1)
        return np.median(vals, axis=1)

    e_val = _robust_row_mean(e0)
    m_val = _robust_row_mean(m0)

    # Also check quartiles when period >= 4 so harmonic vs staircase artifacts separate cleanly
    if period >= 4.0 and b_pos.shape[1] >= 2:
        q1 = _robust_row_mean(_interp(b_pos[:, :-1] + 0.25 * period))
        q3 = _robust_row_mean(_interp(b_pos[:, :-1] + 0.75 * period))
        int_val = np.maximum(m_val, 0.5 * (q1 + q3))
    else:
        int_val = m_val

    strength = e_val / baseline
    contrast = 1.0 + (e_val - int_val) / baseline
    scores = np.minimum(strength, contrast)
    best_i = int(np.argmax(scores))
    best_score = float(scores[best_i])
    best_b = float(phases[best_i] % period)
    denom_m = max(float(int_val[best_i]), 1e-4)
    contrast_ratio = float(e_val[best_i] / denom_m)
    return best_score, best_b, contrast_ratio


def _estimate_axis_grid(profile: np.ndarray) -> Dict[str, Any]:
    count = profile.size
    mean_val = float(profile.mean())
    if count < 16 or mean_val < 0.25:
        return {"period": 0.0, "phi": 0.0, "score": 0.0, "contrast_ratio": 1.0, "boundary_idx": 0.0}
    baseline = max(0.35, mean_val)
    prof64 = profile.astype(np.float64, copy=False)

    # 1. Spectral peak proposals
    fft_size = min(4096, max(512, 16 * count))
    win = np.hanning(count)
    spec = np.abs(np.fft.rfft((prof64 - mean_val) * win, n=fft_size))
    peaks = np.flatnonzero((spec[1:-1] > spec[:-2]) & (spec[1:-1] >= spec[2:])) + 1
    max_period = min(32.0, count / 4.0)
    peaks = peaks[(peaks >= fft_size / max_period) & (peaks <= fft_size / 2.5)]
    cand_periods: List[float] = []
    if peaks.size:
        top_peaks = peaks[np.argsort(spec[peaks])[::-1][:16]]
        for pk in top_peaks:
            for df in (-0.5, 0.0, 0.5):
                f = float(pk) + df
                if f > 0:
                    p = fft_size / f
                    if 2.5 <= p <= max_period:
                        cand_periods.append(p)
    # 2. Always include canonical integer & half-integer periods so sharp small grids never miss
    for p_int in range(3, min(25, count // 5) + 1):
        cand_periods.append(float(p_int))
    for p_half in (3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5):
        if p_half <= max_period:
            cand_periods.append(p_half)

    # Deduplicate near-identical periods
    cand_periods.sort()
    dedup: List[float] = []
    for p in cand_periods:
        if not dedup or p - dedup[-1] >= 0.08:
            dedup.append(p)

    scored: List[Tuple[float, float, float, float]] = []
    for p in dedup:
        step = 0.25 if p >= 5.0 else 0.15
        sc, b, cr = _score_axis_period_phase(prof64, p, baseline, phase_step=step)
        scored.append((sc, p, b, cr))

    if not scored:
        return {"period": 0.0, "phi": 0.0, "score": 0.0, "contrast_ratio": 1.0, "boundary_idx": 0.0}

    best_sc, best_p, best_b, best_cr = max(scored, key=lambda t: t[0])

    # 3. Prefer fundamental period over harmonics (e.g., avoid picking P=8 when true P=4)
    # Check candidate list AND explicit integer divisors best_p / m
    fundamental_candidates = [t for t in scored if t[0] >= max(1.75, best_sc * 0.72)]
    for m in (2, 3, 4):
        sub_p = best_p / m
        if sub_p >= 2.5:
            sc_s, b_s, cr_s = _score_axis_period_phase(prof64, sub_p, baseline, phase_step=0.1)
            if sc_s >= max(1.75, best_sc * 0.72):
                fundamental_candidates.append((sc_s, sub_p, b_s, cr_s))
    if fundamental_candidates:
        # Pick smallest supported period; tie-break by score
        fundamental_candidates.sort(key=lambda t: (round(t[1] * 2.0) / 2.0, -t[0]))
        chosen_p = fundamental_candidates[0][1]
        # Keep the highest-scoring candidate near chosen_p
        near = [t for t in fundamental_candidates if abs(t[1] - chosen_p) <= 0.35]
        best_sc, best_p, best_b, best_cr = max(near, key=lambda t: t[0])

    # 4. Fine sub-pixel period and phase refinement around best_p, best_b
    fine_ps = np.arange(max(2.5, best_p - 0.30), min(max_period, best_p + 0.30) + 1e-9, 0.025)
    refined = (best_sc, best_p, best_b, best_cr)
    for fp in fine_ps:
        sc_f, b_f, cr_f = _score_axis_period_phase(
            prof64,
            float(fp),
            baseline,
            phase_step=0.05,
            phase_center=best_b,
            phase_half_width=0.60,
        )
        if sc_f > refined[0]:
            refined = (sc_f, float(fp), b_f, cr_f)

    # Check if snapping to exact integer period gives equal/better score (within 1.5%)
    nearest_int = round(refined[1])
    if abs(refined[1] - nearest_int) <= 0.12 and nearest_int >= 3:
        sc_i, b_i, cr_i = _score_axis_period_phase(
            prof64,
            float(nearest_int),
            baseline,
            phase_step=0.05,
            phase_center=refined[2],
            phase_half_width=0.60,
        )
        if sc_i >= refined[0] * 0.985:
            # Also snap near-integer phase for exact integer mosaic grids
            nearest_b = round(b_i) % nearest_int
            sc_ib, _, cr_ib = _score_axis_period_phase(
                prof64,
                float(nearest_int),
                baseline,
                phase_step=0.05,
                phase_center=float(nearest_b),
                phase_half_width=0.0,
            )
            if abs(b_i - round(b_i)) <= 0.25 and sc_ib >= sc_i * 0.98:
                refined = (sc_ib, float(nearest_int), float(nearest_b), cr_ib)
            else:
                refined = (sc_i, float(nearest_int), b_i, cr_i)

    r_sc, r_p, r_b, r_cr = refined
    # Boundary index b in diff(gray) means pixel jump between index b and b+1 -> grid line at b+1
    phi = float((r_b + 1.0) % r_p)
    return {
        "period": round(float(r_p), 4),
        "phi": round(phi, 4),
        "score": round(float(r_sc), 4),
        "contrast_ratio": round(float(r_cr), 4),
        "boundary_idx": round(float(r_b), 4),
    }


def estimate_mosaic_grid(rgb: np.ndarray) -> Dict[str, Any]:
    """Estimate floating-point (P_x, P_y, phi_x, phi_y) and periodicity confidence."""
    gray = _to_gray_255(rgb)
    h, w = gray.shape
    if min(h, w) < 24 or float(gray.std()) < 5.0:
        return {
            "P_x": 0.0,
            "P_y": 0.0,
            "phi_x": 0.0,
            "phi_y": 0.0,
            "period_mean": 0.0,
            "score_x": 0.0,
            "score_y": 0.0,
            "confidence": 0.0,
            "high_confidence": False,
        }
    prof_y = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    prof_x = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    ay = _estimate_axis_grid(prof_y)
    ax = _estimate_axis_grid(prof_x)

    px, py = ax["period"], ay["period"]
    sx, sy = ax["score"], ay["score"]

    # Cross-axis harmonic check: if one axis locked onto an exact integer multiple (2x/3x/4x)
    # of the other axis's fundamental period, test the fundamental directly.
    if px >= 2.5 and py >= 2.5 and max(px, py) > 1.7 * min(px, py):
        ratio = max(px, py) / min(px, py)
        m_int = round(ratio)
        if m_int in (2, 3, 4) and abs(ratio - m_int) <= 0.08:
            if px > py:
                sub_p = py
                sc_s, b_s, cr_s = _score_axis_period_phase(
                    prof_x.astype(np.float64, copy=False), sub_p, max(0.35, float(prof_x.mean())), phase_step=0.05
                )
                if sc_s >= max(1.75, sx * 0.65):
                    px, sx = float(sub_p), float(sc_s)
                    ax = {"period": px, "phi": float((b_s + 1.0) % sub_p), "score": sx, "contrast_ratio": float(cr_s)}
            else:
                sub_p = px
                sc_s, b_s, cr_s = _score_axis_period_phase(
                    prof_y.astype(np.float64, copy=False), sub_p, max(0.35, float(prof_y.mean())), phase_step=0.05
                )
                if sc_s >= max(1.75, sy * 0.65):
                    py, sy = float(sub_p), float(sc_s)
                    ay = {"period": py, "phi": float((b_s + 1.0) % sub_p), "score": sy, "contrast_ratio": float(cr_s)}

    conf = min(sx, sy)
    high_conf = (
        conf >= 1.65
        and 2.5 <= px <= 32.0
        and 2.5 <= py <= 32.0
        and max(px, py) <= 1.8 * min(px, py)
    )
    # Extra guard against weak aliasing false positives
    if high_conf and conf < 2.2:
        if min(ax["contrast_ratio"], ay["contrast_ratio"]) < 1.30:
            high_conf = False

    return {
        "P_x": float(px),
        "P_y": float(py),
        "phi_x": float(ax["phi"]),
        "phi_y": float(ay["phi"]),
        "period_mean": round(0.5 * (px + py), 4) if (px > 0 and py > 0) else 0.0,
        "score_x": float(sx),
        "score_y": float(sy),
        "contrast_x": float(ax["contrast_ratio"]),
        "contrast_y": float(ay["contrast_ratio"]),
        "confidence": round(float(conf), 4),
        "high_confidence": bool(high_conf),
    }


def _grid_cell_edges(length: int, period: float, phi: float) -> Tuple[float, int]:
    """Return (origin_offset_<=0, num_cells) so cell j spans [o+j*P, o+(j+1)*P)."""
    if period <= 0.0:
        raise ValueError(f"Period must be positive, got {period}.")
    phi_mod = float(phi % period)
    origin = phi_mod - math.ceil(phi_mod / period) * period
    if origin <= -period + 1e-9:
        origin = 0.0
    n_cells = int(math.ceil((length - origin) / period))
    return float(origin), max(1, n_cells)


def _cell_pixel_partition(length: int, period: float, phi: float) -> List[Tuple[int, int]]:
    """Exact non-overlapping pixel slice partition covering [0, length) aligned to (period, phi)."""
    origin, n_cells = _grid_cell_edges(length, period, phi)
    slices: List[Tuple[int, int]] = []
    prev_end = 0
    for j in range(n_cells):
        raw_end = int(round(origin + (j + 1) * period))
        end = min(length, max(prev_end, raw_end))
        if j == n_cells - 1:
            end = length
        if end > prev_end:
            slices.append((prev_end, end))
            prev_end = end
    if prev_end < length:
        if slices:
            lo, _ = slices[-1]
            slices[-1] = (lo, length)
        else:
            slices.append((0, length))
    return slices


def cell_centroid_bspline_prep(
    rgb: np.ndarray,
    *,
    pixelation_detected: bool,
    clean_control: bool = False,
    grid_params: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Arm 1: Phase-aligned inner-core cell-centroid C^2 Cubic B-spline pre-conditioner.

    On `clean_control=True` or `not pixelation_detected`, returns an exact copy (0.0 MAE no-op).
    """
    arr = _to_uint8(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {arr.shape}.")
    if clean_control:
        return arr.copy(), {"method": "noop_clean_control", "high_confidence": False}
    if not pixelation_detected:
        return arr.copy(), {"method": "noop_not_detected", "high_confidence": False}

    gp = estimate_mosaic_grid(arr) if grid_params is None else dict(grid_params)
    h, w = arr.shape[:2]

    if gp.get("high_confidence", False) and gp.get("P_x", 0.0) >= 2.5 and gp.get("P_y", 0.0) >= 2.5:
        px = float(gp["P_x"])
        py = float(gp["P_y"])
        phi_x = float(gp["phi_x"])
        phi_y = float(gp["phi_y"])
        y0, ny = _grid_cell_edges(h, py, phi_y)
        x0, nx = _grid_cell_edges(w, px, phi_x)

        arr_f = arr.astype(np.float64)
        coarse = np.empty((ny, nx, 3), dtype=np.float64)
        for j in range(ny):
            ylo_f = y0 + j * py
            yhi_f = y0 + (j + 1) * py
            ylo = max(0, int(round(ylo_f)))
            yhi = min(h, int(round(yhi_f)))
            if yhi <= ylo:
                ylo = max(0, min(h - 1, int(math.floor(0.5 * (ylo_f + yhi_f)))))
                yhi = ylo + 1
            yspan = yhi - ylo
            ymarg = min(1, max(0, (yspan - 1) // 4)) if yspan >= 4 else 0
            ys_lo, ys_hi = ylo + ymarg, yhi - ymarg
            if ys_hi <= ys_lo:
                ys_lo, ys_hi = ylo, yhi

            for i in range(nx):
                xlo_f = x0 + i * px
                xhi_f = x0 + (i + 1) * px
                xlo = max(0, int(round(xlo_f)))
                xhi = min(w, int(round(xhi_f)))
                if xhi <= xlo:
                    xlo = max(0, min(w - 1, int(math.floor(0.5 * (xlo_f + xhi_f)))))
                    xhi = xlo + 1
                xspan = xhi - xlo
                xmarg = min(1, max(0, (xspan - 1) // 4)) if xspan >= 4 else 0
                xs_lo, xs_hi = xlo + xmarg, xhi - xmarg
                if xs_hi <= xs_lo:
                    xs_lo, xs_hi = xlo, xhi

                patch = arr_f[ys_lo:ys_hi, xs_lo:xs_hi].reshape(-1, 3)
                if patch.shape[0] >= 10:
                    # 10% trimmed mean per channel removes boundary JPEG/ringing outliers
                    s = np.sort(patch, axis=0)
                    trim = max(1, patch.shape[0] // 10)
                    coarse[j, i] = s[trim:-trim].mean(axis=0)
                else:
                    coarse[j, i] = patch.mean(axis=0)

        # Exact C^2 Cubic B-spline resampling aligned to pixel centers (zero spatial drift)
        row_coords = (np.arange(h, dtype=np.float64) + 0.5 - y0) / py - 0.5
        col_coords = (np.arange(w, dtype=np.float64) + 0.5 - x0) / px - 0.5
        grid_y, grid_x = np.meshgrid(row_coords, col_coords, indexing="ij")
        out = np.empty((h, w, 3), dtype=np.float64)
        for c in range(3):
            coeffs = spline_filter(coarse[:, :, c], order=3, mode="nearest")
            out[:, :, c] = map_coordinates(
                coeffs, [grid_y, grid_x], order=3, prefilter=False, mode="nearest"
            )
        out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
        return out_u8, {
            "method": "cell_centroid_bspline_c2",
            "grid": gp,
            "coarse_shape": [ny, nx],
            "high_confidence": True,
        }

    # Low-confidence fallback: period-matched Gaussian sigma(P) = 0.45 * P
    p_est = float(gp.get("period_mean") or 4.0)
    if p_est < 2.5:
        p_est = 4.0
    sigma = float(np.clip(0.45 * p_est, 1.1, 7.2))
    blurred = gaussian_filter(arr.astype(np.float32), sigma=(sigma, sigma, 0.0))
    out_u8 = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
    return out_u8, {
        "method": "fallback_gaussian_period_matched",
        "sigma": round(sigma, 4),
        "grid": gp,
        "high_confidence": False,
    }


# ---------------------------------------------------------------------------
# Arm 2 & 3: Read-only V3.4 Forward Pre-Hook Context Manager
# ---------------------------------------------------------------------------

@contextmanager
def v34_ablation_hooks(
    restorer: Any,
    *,
    w_scales: Optional[Dict[str, float]] = None,
    alpha_adain: Optional[float] = None,
) -> Iterator[None]:
    """Temporarily override Fuse_sft_block per-scale w and/or MaskedAdaIN alpha_adain.

    When `w_scales is None` and (`alpha_adain is None or alpha_adain == 1.0`),
    registers zero hooks so execution is bit-exact identical to stock V3.4.
    All handles are unconditionally removed in `finally`.
    """
    import torch

    handles: List[Any] = []
    try:
        if w_scales is not None:
            if set(w_scales.keys()) != set(SITES):
                raise ValueError(f"w_scales keys must be {SITES}, got {sorted(w_scales.keys())}.")
            for site in SITES:
                val = float(w_scales[site])
                if not math.isfinite(val) or val < 0.0 or val > 1.5:
                    raise ValueError(f"Invalid w_scales[{site!r}] = {val}.")
                mod = restorer.base.fuse_convs_dict[site]

                def _make_fuse_hook(w_val: float):
                    def _hook(_module, args):
                        if len(args) < 3:
                            raise RuntimeError("Expected Fuse_sft_block positional args (enc, dec, w).")
                        w_old = args[2]
                        if isinstance(w_old, torch.Tensor):
                            w_new = torch.full_like(w_old, w_val)
                        else:
                            w_new = torch.tensor(w_val, dtype=torch.float32)
                        return (args[0], args[1], w_new, *args[3:])
                    return _hook

                handles.append(mod.register_forward_pre_hook(_make_fuse_hook(val)))

        if alpha_adain is not None and float(alpha_adain) != 1.0:
            a_val = float(alpha_adain)
            if not math.isfinite(a_val) or a_val < 0.0 or a_val > 1.0:
                raise ValueError(f"Invalid alpha_adain = {a_val}.")
            adain_mod = restorer.v34.masked_adain

            def _adain_hook(_module, args):
                if len(args) < 4:
                    raise RuntimeError("Expected MaskedAdaIN positional args (q, lq, m16, alpha_adain).")
                a_old = args[3]
                a_new = torch.full_like(a_old, a_val) if isinstance(a_old, torch.Tensor) else a_val
                return (args[0], args[1], args[2], a_new, *args[4:])

            handles.append(adain_mod.register_forward_pre_hook(_adain_hook))

        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Arm 4: Cell-Average Forward Operator A and One-Shot DDNM / Soft IBP
# ---------------------------------------------------------------------------

def cell_average_project(img: np.ndarray, grid_params: Dict[str, Any]) -> np.ndarray:
    """Exact piecewise-constant cell-average orthogonal projection A(img)."""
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
    y_slices = _cell_pixel_partition(h, py, phi_y)
    x_slices = _cell_pixel_partition(w, px, phi_x)
    out = np.empty_like(arr, dtype=np.float32)
    for y0, y1 in y_slices:
        for x0, x1 in x_slices:
            out[y0:y1, x0:x1] = arr[y0:y1, x0:x1].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    return out


def compute_block_consistency(
    pred_rgb: np.ndarray, y_obs_rgb: np.ndarray, grid_params: Dict[str, Any]
) -> Dict[str, float]:
    """Compute ||A(pred) - A(y_obs)|| MSE and L2 (RMSE) on exact cell partition A."""
    p = _to_float01(pred_rgb)
    y = _to_float01(y_obs_rgb)
    diff = cell_average_project(p, grid_params) - cell_average_project(y, grid_params)
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    l2 = float(math.sqrt(max(0.0, mse)))
    l2_norm = float(np.linalg.norm(diff.astype(np.float64).ravel()))
    return {
        "block_consistency_mse": mse,
        "block_consistency_rmse": l2,
        "block_consistency_l2": l2_norm,
    }


def blind_ddnm_grid_or_none(est_grid: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return estimated grid for blind DDNM only when high_confidence is True; else None."""
    if not isinstance(est_grid, dict) or not est_grid.get("high_confidence"):
        return None
    return est_grid


def ddnm_soft_ibp_project(
    x_cf: np.ndarray,
    y_obs: np.ndarray,
    grid_params: Dict[str, Any],
    sigma: float,
) -> np.ndarray:
    """One-Shot DDNM / Soft Iterative Back-Projection data-consistency update.

    Operates in float32 [0, 1]:
        r = A(x_cf) - A(y_obs)
        u_0 = H_bp(r)                  # smooth Gaussian back-projection (ringing-free, SPD)
        c = clip(<r, A(u_0)> / max(||A(u_0)||^2, 1e-12), 0.0, 1.5)
        x_hat = clip(x_cf - sigma * c * u_0, 0.0, 1.0)
    """
    x_f = _to_float01(x_cf)
    y_f = _to_float01(y_obs)
    if x_f.shape != y_f.shape:
        raise ValueError(f"Shape mismatch: x_cf={x_f.shape} vs y_obs={y_f.shape}.")
    sig = float(sigma)
    if not math.isfinite(sig) or sig < 0.0:
        raise ValueError(f"sigma must be finite and >= 0, got {sig}.")
    if sig == 0.0:
        return np.clip(x_f, 0.0, 1.0).astype(np.float32, copy=True)

    px = float(grid_params.get("P_x", 0.0) or 0.0)
    py = float(grid_params.get("P_y", 0.0) or 0.0)
    if px < 1.5 or py < 1.5:
        return np.clip(x_f, 0.0, 1.0).astype(np.float32, copy=True)

    ax = cell_average_project(x_f, grid_params)
    ay = cell_average_project(y_f, grid_params)
    r = (ax - ay).astype(np.float32)

    p_mean = 0.5 * (px + py)
    sigma_bp = float(np.clip(0.32 * p_mean, 0.75, 5.5))
    u0 = gaussian_filter(r, sigma=(sigma_bp, sigma_bp, 0.0), mode="nearest").astype(np.float32)
    au0 = cell_average_project(u0, grid_params)

    num = float(np.sum(r.astype(np.float64) * au0.astype(np.float64)))
    den = float(np.sum(au0.astype(np.float64) ** 2))
    c_gain = float(np.clip(num / max(den, 1e-12), 0.0, 1.5))

    x_hat = np.clip(x_f - np.float32(sig * c_gain) * u0, 0.0, 1.0).astype(np.float32)
    if not np.isfinite(x_hat).all():
        raise ValueError("Non-finite value produced by ddnm_soft_ibp_project.")
    return x_hat


# ---------------------------------------------------------------------------
# Arm 6: Constrained Multi-Objective Auto Selector
# ---------------------------------------------------------------------------

def select_constrained_multi_objective(
    candidates: Sequence[Dict[str, Any]],
    *,
    baseline_block_mse: float,
    ringing_cap: float = RINGING_CAP,
) -> Dict[str, Any]:
    """Select best candidate passing hard ringing & block-consistency gates.

    Hard gates:
      1. edge_ringing_index <= ringing_cap
      2. block_consistency_mse <= baseline_block_mse
    Tie-breaker among passing candidates: maximize eDifFIQA-T strictly.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty.")

    def _fiqa(c: Dict[str, Any]) -> float:
        v = c.get("ediffiqa_t")
        if v is None or not math.isfinite(float(v)):
            return -1e9
        return float(v)

    def _bmse(c: Dict[str, Any]) -> float:
        return float(c["block_consistency_mse"])

    def _ring(c: Dict[str, Any]) -> float:
        return float(c["edge_ringing_index"])

    tol = 1e-12
    passing_both = [
        c for c in candidates
        if _ring(c) <= ringing_cap + tol and _bmse(c) <= baseline_block_mse + tol
    ]
    if passing_both:
        best = max(
            passing_both,
            key=lambda c: (_fiqa(c), -_bmse(c), -_ring(c), str(c.get("name", ""))),
        )
        return {**best, "selection_reason": "passed_both_max_fiqa"}

    passing_ring = [c for c in candidates if _ring(c) <= ringing_cap + tol]
    if passing_ring:
        best = min(
            passing_ring,
            key=lambda c: (_bmse(c), -_fiqa(c), _ring(c), str(c.get("name", ""))),
        )
        return {**best, "selection_reason": "fallback_ringing_only_min_bmse"}

    best = min(
        candidates,
        key=lambda c: (_ring(c), _bmse(c), -_fiqa(c), str(c.get("name", ""))),
    )
    return {**best, "selection_reason": "fallback_min_ringing"}


# ---------------------------------------------------------------------------
# Metrics (exact SSIM7 matching losses_v3.py / adviser_three_model_comparison.py)
# ---------------------------------------------------------------------------

def compute_pixel_metrics(reference_rgb: np.ndarray, delivered_rgb: np.ndarray) -> Dict[str, Any]:
    """Compute MAE, MSE, PSNR (dB), and exact 7x7 uniform box-filter SSIM."""
    a = _to_uint8(reference_rgb).astype(np.float64) / 255.0
    b = _to_uint8(delivered_rgb).astype(np.float64) / 255.0
    err = a - b
    mae = float(np.abs(err).mean())
    mse = float(np.mean(err ** 2))

    def _box7(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, -1, (7, 7), normalize=True)[3:-3, 3:-3]

    mu_a = _box7(a)
    mu_b = _box7(b)
    var_a = np.maximum(0.0, _box7(a * a) - mu_a * mu_a)
    var_b = np.maximum(0.0, _box7(b * b) - mu_b * mu_b)
    cov = _box7(a * b) - mu_a * mu_b
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / (
        (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    )
    return {
        "mae": round(mae, 6),
        "mae_255": round(mae * 255.0, 4),
        "mse": round(mse, 8),
        "psnr_db": round(float(-10.0 * math.log10(mse)), 4) if mse > 0.0 else None,
        "psnr_infinite": mse == 0.0,
        "ssim7": round(float(ssim.mean()), 6),
    }


def _cosine_similarity(e1: Optional[np.ndarray], e2: Optional[np.ndarray]) -> Optional[float]:
    if e1 is None or e2 is None:
        return None
    n1 = float(np.linalg.norm(e1))
    n2 = float(np.linalg.norm(e2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return None
    val = float(np.dot(e1, e2) / (n1 * n2))
    return round(val, 6) if math.isfinite(val) else None


class WarmArcFaceEmbedder:
    """Warm InsightFace buffalo_l (w600k_r50.onnx) embedder operating directly on RGB uint8."""

    def __init__(self) -> None:
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(256, 256))

    def embed_rgb(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        bgr = cv2.cvtColor(_to_uint8(rgb), cv2.COLOR_RGB2BGR)
        for scale in (1, 2):
            im = bgr if scale == 1 else cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(im, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
            faces = self.app.get(padded)
            if faces:
                f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                e = np.asarray(f.normed_embedding, dtype=np.float32)
                n = float(np.linalg.norm(e))
                if n > 1e-9 and np.isfinite(e).all():
                    return e / n
        return None


# ---------------------------------------------------------------------------
# Phase 2: Synthetic Cohort Construction (11 strata x 8 clean DEV identities)
# ---------------------------------------------------------------------------

def apply_synthetic_mosaic(
    gt_rgb: np.ndarray,
    *,
    kind: str,
    period: Optional[float],
    phi_x: float,
    phi_y: float,
    jpeg_quality: Optional[int] = None,
) -> np.ndarray:
    """Deterministic mosaic generator matching all 4 benchmark strata."""
    src = _to_uint8(gt_rgb)
    if kind == "clean":
        return src.copy()

    h, w = src.shape[:2]
    assert period is not None and period > 1.0
    if kind in ("integer", "compound"):
        p_f = float(period)
        y_slices = _cell_pixel_partition(h, p_f, float(phi_y))
        x_slices = _cell_pixel_partition(w, p_f, float(phi_x))
        out = np.empty_like(src)
        for y0, y1 in y_slices:
            for x0, x1 in x_slices:
                out[y0:y1, x0:x1] = np.clip(
                    np.rint(src[y0:y1, x0:x1].mean(axis=(0, 1), dtype=np.float64)), 0, 255
                ).astype(np.uint8)
    elif kind == "fractional":
        # Exact non-integer box grid with genuine phase shift (phi_x, phi_y) on an
        # oversampled reflected canvas, then nearest-neighbor expand + bilinear warp to (h, w).
        p_f = float(period)
        phi_x_m = float(phi_x) % p_f
        phi_y_m = float(phi_y) % p_f
        x_start = phi_x_m - p_f if phi_x_m > 1e-6 else 0.0
        y_start = phi_y_m - p_f if phi_y_m > 1e-6 else 0.0
        n_x = int(math.ceil((w - x_start) / p_f))
        n_y = int(math.ceil((h - y_start) / p_f))

        x_lo = int(math.floor(x_start))
        y_lo = int(math.floor(y_start))
        x_hi = int(math.ceil(x_start + n_x * p_f))
        y_hi = int(math.ceil(y_start + n_y * p_f))
        pad_l = max(0, -x_lo)
        pad_t = max(0, -y_lo)
        pad_r = max(0, x_hi - w)
        pad_b = max(0, y_hi - h)
        padded = cv2.copyMakeBorder(
            src, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101
        )
        ph, pw = padded.shape[:2]

        # Exact cell means aligned to (x_start, y_start)
        cells = np.empty((n_y, n_x, 3), dtype=np.float32)
        for j in range(n_y):
            cy0 = max(0, min(ph - 1, int(round(y_start + j * p_f)) + pad_t))
            cy1 = max(cy0 + 1, min(ph, int(round(y_start + (j + 1) * p_f)) + pad_t))
            for i in range(n_x):
                cx0 = max(0, min(pw - 1, int(round(x_start + i * p_f)) + pad_l))
                cx1 = max(cx0 + 1, min(pw, int(round(x_start + (i + 1) * p_f)) + pad_l))
                cells[j, i] = padded[cy0:cy1, cx0:cx1].mean(axis=(0, 1), dtype=np.float64)

        ups = max(2, int(round(p_f * 2.0)))  # exact integer 9 for P=4.5, 15 for P=7.5
        cells_u8 = np.clip(np.rint(cells), 0, 255).astype(np.uint8)
        mosaic_nn = cv2.resize(
            cells_u8, (n_x * ups, n_y * ups), interpolation=cv2.INTER_NEAREST
        )
        sx = ups / p_f
        sy = ups / p_f
        M = np.array(
            [
                [sx, 0.0, -x_start * sx + 0.5 * sx - 0.5],
                [0.0, sy, -y_start * sy + 0.5 * sy - 0.5],
            ],
            dtype=np.float64,
        )
        out = cv2.warpAffine(
            mosaic_nn,
            M,
            (w, h),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        raise ValueError(f"Unknown stratum kind: {kind}")

    if jpeg_quality is not None:
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, format="JPEG", quality=int(jpeg_quality), subsampling=2)
        buf.seek(0)
        out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8).copy()
    return out


def _face_aligned_256(rgb: np.ndarray, fa: Any, margin: float = 1.55) -> Optional[np.ndarray]:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    faces = fa.get(bgr)
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    x1, y1, x2, y2 = f.bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    s = max(x2 - x1, y2 - y1) * margin
    side = int(round(s))
    x0, y0 = int(round(cx - 0.5 * s)), int(round(cy - 0.5 * s))
    h, w = rgb.shape[:2]
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x0 + side - w), max(0, y0 + side - h)
    im = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else rgb
    sq = im[y0 + pt : y0 + pt + side, x0 + pl : x0 + pl + side]
    interp = cv2.INTER_AREA if sq.shape[0] > CANVAS_SIZE else cv2.INTER_CUBIC
    return cv2.resize(sq, (CANVAS_SIZE, CANVAS_SIZE), interpolation=interp)


def _center_square_256(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    sq = rgb[y0 : y0 + s, x0 : x0 + s]
    interp = cv2.INTER_AREA if sq.shape[0] > CANVAS_SIZE else cv2.INTER_CUBIC
    return cv2.resize(sq, (CANVAS_SIZE, CANVAS_SIZE), interpolation=interp)


def _check_no_forbidden_tokens(ident: str, rel_path: str) -> None:
    low = f"{ident} {rel_path}".lower()
    for tok in FORBIDDEN_FINAL_TOKENS:
        if tok in low:
            raise ValueError(f"FINAL split contamination token {tok!r} detected in {ident} ({rel_path}).")


def build_cohort(
    *,
    output_dir: Path = OUTPUT_DIR,
    target_identities: int = 8,
    seed: int = FIXED_SEED,
) -> Dict[str, Any]:
    """Select >=8 genuine clean-control DEV/monitor identities and generate 88 pinned PNGs."""
    _ensure_sys_path()
    from implementation.automatic_preparation import pixelation_signal
    from implementation.v34_probe import is_clean_control_probe, probe_batch

    rng = np.random.default_rng(seed)
    cohort_dir = output_dir / "cohort"
    cohort_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = cohort_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Load InsightFace once for face-aligned crops of high-res test_images portraits
    fa = WarmArcFaceEmbedder().app

    candidates: List[Dict[str, Any]] = []

    # 1. High-resolution native portraits from test_images/face 1..5 - default.jpg
    for i in range(1, 6):
        p = REPO_ROOT / f"test_images/face {i} - default.jpg"
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        _check_no_forbidden_tokens(f"test_face_{i}_default", rel)
        raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        crop = _face_aligned_256(raw, fa, margin=1.50)
        if crop is None:
            crop = _center_square_256(raw)
        candidates.append({
            "id": f"test_face_{i}_default",
            "source_path": rel,
            "source_sha256": sha256_file(p),
            "source_size": [int(raw.shape[1]), int(raw.shape[0])],
            "namespace": "test_images_clean_portrait",
            "prep_note": "InsightFace face-aligned square crop (margin=1.50) resized via INTER_AREA to 256x256",
            "rgb256": crop,
            "priority": 0,
        })

    # 1b. High-resolution clean studio/portrait controls from test_images/internet_samples/restoration/clean_*.jpg
    for p in sorted((REPO_ROOT / "test_images/internet_samples/restoration").glob("clean_*.jpg")):
        ident = p.stem
        rel = p.relative_to(REPO_ROOT).as_posix()
        _check_no_forbidden_tokens(ident, rel)
        raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        if min(raw.shape[:2]) < CANVAS_SIZE:
            continue
        crop = _face_aligned_256(raw, fa, margin=1.50)
        if crop is None:
            crop = _center_square_256(raw)
        candidates.append({
            "id": ident,
            "source_path": rel,
            "source_sha256": sha256_file(p),
            "source_size": [int(raw.shape[1]), int(raw.shape[0])],
            "namespace": "test_images_internet_clean_control",
            "prep_note": "Clean Wikimedia portrait control; InsightFace face-aligned square crop (margin=1.50) resized via INTER_AREA to 256x256",
            "rgb256": crop,
            "priority": 0,
        })

    # 2. Canonical DEV-Legacy-48 DEFAULT_MONITOR_V2_IDS from dataset/thumbnails128x128/
    data_recon_path = output_dir / "data_recon.json"
    monitor_ids = [
        "ffhq_08698", "ffhq_02147", "ffhq_05179", "ffhq_08949",
        "ffhq_11039", "ffhq_11154", "ffhq_08064", "ffhq_08094",
    ]
    for mid in monitor_ids:
        num = mid.split("_", 1)[1]
        p = REPO_ROOT / f"dataset/thumbnails128x128/{num}.png"
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        _check_no_forbidden_tokens(mid, rel)
        raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        crop = cv2.resize(raw, (CANVAS_SIZE, CANVAS_SIZE), interpolation=cv2.INTER_CUBIC)
        candidates.append({
            "id": mid,
            "source_path": rel,
            "source_sha256": sha256_file(p),
            "source_size": [int(raw.shape[1]), int(raw.shape[0])],
            "namespace": "monitor_v2_ffhq_dev_legacy_48",
            "prep_note": "Canonical DEFAULT_MONITOR_V2_IDS (DEV-Legacy-48) resized 128->256 via INTER_CUBIC",
            "rgb256": crop,
            "priority": 1,
        })

    # 3. Also inspect additional non-TRAIN/non-FINAL FFHQ thumbnails (indices 00000..00199)
    #    ONLY if needed to reach 8 identities with alpha_clean == 1.0!
    extra_ffhq_paths = sorted((REPO_ROOT / "dataset/thumbnails128x128").glob("*.png"))[:250]
    seen_ids = {c["id"] for c in candidates}
    for p in extra_ffhq_paths:
        fid = f"ffhq_{p.stem}"
        if fid in seen_ids:
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        _check_no_forbidden_tokens(fid, rel)
        raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        crop = cv2.resize(raw, (CANVAS_SIZE, CANVAS_SIZE), interpolation=cv2.INTER_CUBIC)
        candidates.append({
            "id": fid,
            "source_path": rel,
            "source_sha256": sha256_file(p),
            "source_size": [int(raw.shape[1]), int(raw.shape[0])],
            "namespace": "ffhq_thumbnails128_probe_pool",
            "prep_note": "FFHQ 128x128 clean portrait resized 128->256 via INTER_CUBIC (namespace isolated from FINAL CCTV)",
            "rgb256": crop,
            "priority": 2,
        })

    # Score all candidates with V3.4 probe_batch + pixelation_signal
    print(f"[cohort] Probing {len(candidates)} candidate references...", flush=True)
    rgbs = [c["rgb256"] for c in candidates]
    probes: List[Dict[str, float]] = []
    bs = 32
    for start in range(0, len(rgbs), bs):
        batch_out = probe_batch(rgbs[start : start + bs])
        if batch_out is None:
            raise RuntimeError("v34_probe.probe_batch returned None; fail-closed.")
        probes.extend(batch_out)

    for cand, pr in zip(candidates, probes):
        ps = pixelation_signal(cand["rgb256"], (0, 0, CANVAS_SIZE, CANVAS_SIZE))
        cand["probe"] = pr
        cand["pixelation_signal"] = ps
        cand["is_clean_control_probe"] = bool(is_clean_control_probe(pr))
        cand["clean_pass_px"] = not bool(ps["suspected"])

    # Selection policy:
    # 1. Require clean_pass_px == True (zero false-positive pixelation triggers).
    # 2. Prefer genuine alpha_clean >= 0.99 & is_clean_control_probe == True (priority order).
    # 3. Ensure unique IDs AND unique source SHA-256 AND unique 256x256 RGB8 SHA-256.
    strict_clean = [
        c for c in candidates
        if c["clean_pass_px"] and c["probe"]["alpha_clean"] >= 0.99 and c["is_clean_control_probe"]
    ]
    strict_clean.sort(key=lambda c: (c["priority"], -c["probe"]["p_clean"], c["pixelation_signal"]["score"]))

    selected: List[Dict[str, Any]] = []
    used_ids = set()
    used_src_sha = set()
    used_rgb_sha = set()

    def _try_add(c: Dict[str, Any], tier_label: str) -> bool:
        rgb_sha = sha256_bytes(c["rgb256"].tobytes())
        if c["id"] in used_ids or c["source_sha256"] in used_src_sha or rgb_sha in used_rgb_sha:
            return False
        c["rgb256_sha256"] = rgb_sha
        c["selection_tier"] = tier_label
        selected.append(c)
        used_ids.add(c["id"])
        used_src_sha.add(c["source_sha256"])
        used_rgb_sha.add(rgb_sha)
        return True

    for c in strict_clean:
        if len(selected) >= target_identities:
            break
        _try_add(c, "strict_alpha_clean_1.0")

    # Fallback ONLY if fewer than target_identities strict alpha_clean=1.0 exist in pool
    if len(selected) < target_identities:
        fallback = [c for c in candidates if c["clean_pass_px"]]
        fallback.sort(key=lambda c: (c["priority"], -c["probe"]["alpha_clean"], -c["probe"]["p_clean"]))
        for c in fallback:
            if len(selected) >= target_identities:
                break
            _try_add(c, "fallback_px_clean_only")

    if len(selected) < target_identities:
        raise RuntimeError(f"Only found {len(selected)} clean candidates; need {target_identities}.")

    # Persist GT PNGs and generate 88 synthetic cohort cases
    identities_meta: List[Dict[str, Any]] = []
    cases: List[Dict[str, Any]] = []
    for id_idx, cand in enumerate(selected):
        ident = cand["id"]
        gt_path = gt_dir / f"{ident}.png"
        Image.fromarray(cand["rgb256"]).save(gt_path, format="PNG")
        gt_file_sha = sha256_file(gt_path)
        identities_meta.append({
            "index": id_idx,
            "id": ident,
            "namespace": cand["namespace"],
            "source_path": cand["source_path"],
            "source_sha256": cand["source_sha256"],
            "source_size": cand["source_size"],
            "prep_note": cand["prep_note"],
            "gt_png_path": gt_path.relative_to(REPO_ROOT).as_posix(),
            "gt_png_sha256": gt_file_sha,
            "gt_rgb8_sha256": cand["rgb256_sha256"],
            "selection_tier": cand["selection_tier"],
            "v34_probe_clean": cand["probe"],
            "is_clean_control_probe": cand["is_clean_control_probe"],
            "pixelation_signal": cand["pixelation_signal"],
        })
        print(
            f"[cohort] ID {id_idx}: {ident:22s} tier={cand['selection_tier']:22s} "
            f"p_clean={cand['probe']['p_clean']:.4f} a_clean={cand['probe']['alpha_clean']:.4f} "
            f"px_susp={cand['pixelation_signal']['suspected']} ({cand['pixelation_signal']['score']:.3f})",
            flush=True,
        )

        for spec in STRATA_SPECS:
            skey = spec["key"]
            kind = spec["kind"]
            period = spec["period"]
            jpeg_q = spec["jpeg_q"]
            if kind == "clean":
                phi_x, phi_y = 0.0, 0.0
            elif kind in ("integer", "compound"):
                p_int = int(round(period))
                # Deterministic non-zero phase offsets phi_x, phi_y in [1, P-1]
                phi_x = float(rng.integers(1, p_int))
                phi_y = float(rng.integers(1, p_int))
            elif kind == "fractional":
                # Deterministic non-zero fractional phase offset
                phi_x = float(rng.integers(1, max(2, int(math.floor(period)))))
                phi_y = float(rng.integers(1, max(2, int(math.floor(period)))))
            else:
                raise ValueError(f"Unhandled kind {kind}")

            obs_rgb = apply_synthetic_mosaic(
                cand["rgb256"],
                kind=kind,
                period=period,
                phi_x=phi_x,
                phi_y=phi_y,
                jpeg_quality=jpeg_q,
            )
            case_id = f"{ident}__{skey}"
            obs_path = cohort_dir / f"{case_id}.png"
            Image.fromarray(obs_rgb).save(obs_path, format="PNG")
            obs_ps = pixelation_signal(obs_rgb, (0, 0, CANVAS_SIZE, CANVAS_SIZE))
            cases.append({
                "case_id": case_id,
                "identity_id": ident,
                "identity_index": id_idx,
                "stratum_key": skey,
                "stratum_group": spec["group"],
                "kind": kind,
                "true_period": period,
                "true_phi_x": phi_x,
                "true_phi_y": phi_y,
                "jpeg_quality": jpeg_q,
                "gt_path": gt_path.relative_to(REPO_ROOT).as_posix(),
                "gt_sha256": gt_file_sha,
                "input_path": obs_path.relative_to(REPO_ROOT).as_posix(),
                "input_sha256": sha256_file(obs_path),
                "input_rgb8_sha256": sha256_bytes(obs_rgb.tobytes()),
                "pixelation_signal": obs_ps,
                "grid_params_true": (
                    {"P_x": float(period), "P_y": float(period), "phi_x": phi_x, "phi_y": phi_y}
                    if period is not None
                    else {"P_x": 0.0, "P_y": 0.0, "phi_x": 0.0, "phi_y": 0.0}
                ),
            })

    # Verify strict zero-overlap invariants
    assert len(identities_meta) == target_identities
    assert len({m["id"] for m in identities_meta}) == target_identities
    assert len({m["source_sha256"] for m in identities_meta}) == target_identities
    assert len({m["gt_rgb8_sha256"] for m in identities_meta}) == target_identities
    assert len(cases) == target_identities * len(STRATA_SPECS)

    clean_fp_count = sum(
        1 for c in cases if c["kind"] == "clean" and bool(c["pixelation_signal"]["suspected"])
    )
    alpha_clean_exact_count = sum(
        1 for m in identities_meta if float(m["v34_probe_clean"]["alpha_clean"]) >= 0.99
    )

    selected_namespaces = sorted({m["namespace"] for m in identities_meta})
    namespace_counts = {ns: sum(1 for m in identities_meta if m["namespace"] == ns) for ns in selected_namespaces}
    selected_sources = sorted({m["source_path"] for m in identities_meta})
    ns_desc = ", ".join(f"{ns} (n={namespace_counts[ns]})" for ns in selected_namespaces)
    exclusion_note = (
        f"All {len(identities_meta)} identities originate strictly from selected namespaces: {ns_desc}. "
        f"Source files: {', '.join(selected_sources)}. "
        "Zero files from dataset/cctv_chokepoint_raw_v1/ or dataset/cctv_survface_raw/; "
        "zero forbidden FINAL split tokens matched."
    )
    if any("ffhq" in ns for ns in selected_namespaces):
        exclusion_note += (
            " Historical split.json is absent locally so FFHQ pool items are "
            "source-namespace-isolated from FINAL CCTV rather than machine-verified against TRAIN vs VAL split.json."
        )

    manifest = {
        "schema_version": "1.0",
        "phase": "phase2_cohort_construction",
        "seed": seed,
        "git_head": git_head_sha(),
        "canvas_size": CANVAS_SIZE,
        "identity_count": len(identities_meta),
        "strata_count": len(STRATA_SPECS),
        "case_count": len(cases),
        "clean_fp_count": clean_fp_count,
        "alpha_clean_ge_099_count": alpha_clean_exact_count,
        "final_exclusion_proof": {
            "forbidden_tokens_checked": list(FORBIDDEN_FINAL_TOKENS),
            "forbidden_token_hits": 0,
            "unique_ids": len({m["id"] for m in identities_meta}),
            "unique_source_sha256": len({m["source_sha256"] for m in identities_meta}),
            "unique_gt_rgb8_sha256": len({m["gt_rgb8_sha256"] for m in identities_meta}),
            "namespaces": selected_namespaces,
            "namespace_counts": namespace_counts,
            "note": exclusion_note,
        },
        "data_recon_present": data_recon_path.is_file(),
        "identities": identities_meta,
        "cases": cases,
    }
    manifest_path = output_dir / "cohort_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[cohort] Wrote {manifest_path} ({len(cases)} cases, clean_fp={clean_fp_count}, "
        f"alpha_clean>=0.99={alpha_clean_exact_count}/{len(identities_meta)})",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Split-stage exact cached V3.4 execution (bit-exact with v34_ablation_hooks)
# ---------------------------------------------------------------------------

def _v34_encode_stage(restorer: Any, canvas_u8: np.ndarray, obs_bool: np.ndarray) -> Dict[str, Any]:
    """Run Stages 1–5 of PreConditionedCodeFormerV34.forward once per (case, prep)."""
    import torch
    import torch.nn.functional as F
    from implementation.architecture_v34 import replicate_pad_observed_torch

    v34 = restorer.v34
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        inp_t = torch.from_numpy(canvas_u8.transpose(2, 0, 1).copy()).to(dtype=torch.float32)[None] / 255.0
        obs_t = torch.from_numpy(obs_bool.astype(np.float32))[None, None]
        b = inp_t.shape[0]
        x_pad_256 = replicate_pad_observed_torch(inp_t, obs_t)
        deg_out = v34.v3["deg_encoder"](x_pad_256, obs_t)
        z_deg = deg_out["z_deg"]
        obs_mask_16 = deg_out["observed_mask_16"]
        x_photo_256, _ = v34.v3["photo_net"](x_pad_256, deg_out["f4"], z_deg, deg_out["g_photo"])
        x_pre_256 = v34.v3["pre_net"](x_photo_256, obs_t, z_deg, deg_out["g_pre"])

        x_pre_512 = F.interpolate(x_pre_256, size=(512, 512), mode="bilinear", align_corners=False) * 2.0 - 1.0
        enc_feat_dict: Dict[str, Any] = {}
        x = x_pre_512
        for i, block in enumerate(v34.base.encoder.blocks):
            x = block(x)
            if i in v34._enc_out_indices:
                enc_feat_dict[str(x.shape[-1])] = x
        lq_feat_16 = x

        pos_emb = v34.base.position_emb.unsqueeze(1).repeat(1, b, 1)
        query_emb = v34.base.feat_emb(lq_feat_16.flatten(2).permute(2, 0, 1))
        for layer in v34.base.ft_layers:
            query_emb = layer(query_emb, query_pos=pos_emb)
        code_logits = v34.base.idx_pred_layer(query_emb).permute(1, 0, 2)

        soft_one_hot = F.softmax(code_logits, dim=2)
        _, top_idx = torch.topk(soft_one_hot, 1, dim=2)
        quant_feat_base = v34.base.quantize.get_codebook_feat(top_idx, shape=[b, 16, 16, 256]).detach()

    return {
        "x_pad_256": x_pad_256,
        "deg_out": deg_out,
        "obs_mask_16": obs_mask_16,
        "lq_feat_16": lq_feat_16,
        "enc_feat_dict": enc_feat_dict,
        "quant_feat_base": quant_feat_base,
    }


def _v34_decode_stage(
    restorer: Any,
    cached: Dict[str, Any],
    *,
    w_scales: Optional[Dict[str, float]] = None,
    alpha_adain: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run Stages 6–7 from cached encoder/transformer state (exact match to hooks)."""
    import torch
    import torch.nn.functional as F

    v34 = restorer.v34
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        x_pad_256 = cached["x_pad_256"]
        b = x_pad_256.shape[0]
        deg_out = cached["deg_out"]
        obs_mask_16 = cached["obs_mask_16"]
        lq_feat_16 = cached["lq_feat_16"]
        enc_feat_dict = cached["enc_feat_dict"]

        a_t = torch.full((b, 1, 1, 1), float(alpha_adain), device=x_pad_256.device, dtype=lq_feat_16.dtype)
        quant_feat = v34.masked_adain(cached["quant_feat_base"], lq_feat_16, obs_mask_16, a_t)

        x_dec = quant_feat
        w_scalar = deg_out["w_pred"].view(b, 1, 1, 1).to(dtype=x_dec.dtype)
        for i, block in enumerate(v34.base.generator.blocks):
            x_dec = block(x_dec)
            if i in v34._gen_fuse_map:
                site = v34._gen_fuse_map[i]
                if w_scales is not None:
                    w_site = torch.full_like(w_scalar, float(w_scales[site]))
                else:
                    w_site = w_scalar
                x_dec = v34.base.fuse_convs_dict[site](enc_feat_dict[site], x_dec, w_site)

        y_512 = ((x_dec + 1.0) * 0.5).clamp(0.0, 1.0)
        dec_256 = F.interpolate(
            y_512.float(), size=(256, 256), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0).to(dtype=y_512.dtype)
        alpha_clean = deg_out["alpha_clean"].view(b, 1, 1, 1).to(dtype=dec_256.dtype)
        y_256 = ((1.0 - alpha_clean) * dec_256 + alpha_clean * x_pad_256).clamp(0.0, 1.0)
        out_np = y_256[0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32, copy=True)

    if out_np.shape != (256, 256, 3) or not np.isfinite(out_np).all():
        raise ValueError("Invalid V3.4 decoded output.")
    telemetry = {
        "w_pred": round(float(deg_out["w_pred"].detach().cpu().item()), 6),
        "g_photo": round(float(deg_out["g_photo"].detach().cpu().item()), 6),
        "g_pre": round(float(deg_out["g_pre"].detach().cpu().item()), 6),
        "p_clean": round(float(deg_out["p_clean"].detach().cpu().item()), 6),
        "alpha_clean": round(float(deg_out["alpha_clean"].detach().cpu().item()), 6),
    }
    return out_np, telemetry


# ---------------------------------------------------------------------------
# Arm 0 baseline preparation (exact v0.3.8 uniform isotropic Gaussian)
# ---------------------------------------------------------------------------

def arm0_prepare_v038(
    obs_rgb: np.ndarray, *, pixelation_detected: bool, clean_control: bool
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Current v0.3.8 Auto Mode uniform isotropic Gaussian prep."""
    if clean_control or not pixelation_detected:
        return obs_rgb.copy(), {"method": "noop_clean_control", "radius_at256": 0.0}
    from implementation.automatic_preparation import apply_uniform_crop_gaussian, choose_pixelation_radius

    full_mask = np.ones(obs_rgb.shape[:2], dtype=bool)
    strength = choose_pixelation_radius(Image.fromarray(obs_rgb), full_mask)
    radius_256 = float(strength["selected_radius_at256"])
    radius_native = radius_256 * max(obs_rgb.shape[:2]) / 256.0
    prepped = apply_uniform_crop_gaussian(obs_rgb, radius_native)
    return prepped, {
        "method": "v038_uniform_gaussian",
        "radius_at256": radius_256,
        "radius_native": round(radius_native, 4),
        "basis": strength.get("basis"),
    }


# ---------------------------------------------------------------------------
# Per-case worker (runs in-process or inside ProcessPoolExecutor worker)
# ---------------------------------------------------------------------------

_WORKER_STATE: Dict[str, Any] = {}


def _init_worker() -> None:
    _ensure_sys_path()
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    from implementation.runtime import load_frozen_cpu_restorer
    _WORKER_STATE["restorer"] = load_frozen_cpu_restorer(model="v3")
    _WORKER_STATE["embedder"] = WarmArcFaceEmbedder()


def _process_single_case(
    case: Dict[str, Any],
    *,
    save_images_for_contact: bool = False,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    _ensure_sys_path()
    import torch
    from implementation.fiqa_scorer import score_face_crops_fiqa
    from implementation.quality import compute_edge_ringing_index

    if "restorer" not in _WORKER_STATE:
        _init_worker()
    restorer = _WORKER_STATE["restorer"]
    embedder: WarmArcFaceEmbedder = _WORKER_STATE["embedder"]

    case_id = case["case_id"]
    if cache_dir is not None:
        cache_path = cache_dir / f"{case_id}.json"
        if cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8"))

    t_case_start = time.perf_counter()
    gt_rgb = np.asarray(Image.open(REPO_ROOT / case["gt_path"]).convert("RGB"), dtype=np.uint8)
    obs_rgb = np.asarray(Image.open(REPO_ROOT / case["input_path"]).convert("RGB"), dtype=np.uint8)
    is_clean = case["kind"] == "clean"
    px_detected = bool(case["pixelation_signal"]["suspected"])
    obs_grid_true = case["grid_params_true"]
    obs_full_mask = np.ones((CANVAS_SIZE, CANVAS_SIZE), dtype=bool)

    gt_emb = embedder.embed_rgb(gt_rgb)
    arms_out: Dict[str, Dict[str, Any]] = {}
    arm_imgs_u8: Dict[str, np.ndarray] = {}
    arm_imgs_f32: Dict[str, np.ndarray] = {}

    if is_clean:
        # Verify stock V3.4 directly on untouched clean control with torch.no_grad()
        t_v0 = time.perf_counter()
        with torch.no_grad():
            v34_clean_f = restorer.restore_canvas(obs_rgb, obs_full_mask, verify_weights=False)
        v34_clean_ms = (time.perf_counter() - t_v0) * 1000.0
        tel_clean = dict(restorer.last_telemetry)
        v34_clean_u8 = _floor_uint8_from_float01(v34_clean_f)
        v34_raw_mae = float(np.abs(v34_clean_f - obs_rgb.astype(np.float32) / 255.0).mean())

        # Clear-control fast-path no-op (exact input copy -> 0.00000 MAE)
        noop_u8 = obs_rgb.copy()
        noop_f = noop_u8.astype(np.float32) / np.float32(255.0)
        base_pm = compute_pixel_metrics(gt_rgb, noop_u8)
        base_ring = float(compute_edge_ringing_index(noop_u8))
        base_fiqa = score_face_crops_fiqa([noop_u8])[0]
        base_cos = _cosine_similarity(gt_emb, embedder.embed_rgb(noop_u8))

        all_arm_names = [a["name"] for a in V34_ARMS] + [
            "arm4a_ddnm_050", "arm4b_ddnm_075", "arm4c_ddnm_100",
            "arm1_bspline_ddnm_050", "arm1_bspline_ddnm_075", "arm1_bspline_ddnm_100",
            "arm5a_bspline_wa_a060_ddnm_050", "arm5a_bspline_wa_a060_ddnm_075", "arm5a_bspline_wa_a060_ddnm_100",
            "arm5b_bspline_wb_a060_ddnm_050", "arm5b_bspline_wb_a060_ddnm_075", "arm5b_bspline_wb_a060_ddnm_100",
            "arm5c_bspline_wa_a040_ddnm_050", "arm5c_bspline_wa_a040_ddnm_075", "arm5c_bspline_wa_a040_ddnm_100",
            "arm6_auto_selector",
        ]
        for aname in all_arm_names:
            arms_out[aname] = {
                **base_pm,
                "block_consistency_mse": 0.0,
                "block_consistency_rmse": 0.0,
                "block_consistency_l2": 0.0,
                "block_consistency_mse_blind": 0.0,
                "block_consistency_l2_blind": 0.0,
                "edge_ringing_index": base_ring,
                "ediffiqa_t": round(float(base_fiqa), 6) if base_fiqa is not None else None,
                "identity_cosine": base_cos,
                "prep_ms": 0.0,
                "v34_ms": round(v34_clean_ms, 2) if aname == "arm0_v038" else 0.0,
                "post_ms": 0.0,
                "total_ms": round(v34_clean_ms, 2) if aname == "arm0_v038" else 0.0,
                "clear_control_noop": True,
                "v34_raw_clean_mae": round(v34_raw_mae, 6) if aname == "arm0_v038" else None,
                "telemetry": tel_clean if aname == "arm0_v038" else None,
            }
            if aname == "arm6_auto_selector":
                arms_out[aname]["selected_arm"] = "noop_clean_control"
                arms_out[aname]["selection_reason"] = "clean_control_fast_path"
                arms_out[aname]["selected_arm_prep_ms"] = 0.0
                arms_out[aname]["selected_arm_v34_ms"] = 0.0
                arms_out[aname]["selected_arm_post_ms"] = 0.0
                arms_out[aname]["selected_arm_total_ms"] = 0.0
        rec = {
            "case_id": case_id,
            "identity_id": case["identity_id"],
            "stratum_key": case["stratum_key"],
            "stratum_group": case["stratum_group"],
            "kind": case["kind"],
            "true_period": None,
            "px_detected": px_detected,
            "gt_fr_detected": gt_emb is not None,
            "v34_raw_clean_mae": round(v34_raw_mae, 6),
            "v34_raw_clean_floor_mae": compute_pixel_metrics(gt_rgb, v34_clean_u8)["mae"],
            "v34_clean_alpha": tel_clean.get("alpha_clean"),
            "v34_clean_p_clean": None,
            "arms": arms_out,
            "case_wall_ms": round((time.perf_counter() - t_case_start) * 1000.0, 2),
        }
        if cache_dir is not None:
            tmp = cache_dir / f"{case_id}.json.tmp"
            tmp.write_text(json.dumps(rec, allow_nan=False), encoding="utf-8")
            tmp.replace(cache_dir / f"{case_id}.json")
        return rec

    # --- Degraded case ---
    # 1. Prep Arm 0 (v0.3.8 uniform Gaussian)
    t0 = time.perf_counter()
    prep0_u8, prep0_meta = arm0_prepare_v038(obs_rgb, pixelation_detected=px_detected, clean_control=False)
    prep0_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Prep Arm 1 (cell-centroid B-spline; estimate grid directly on observed mosaic)
    t1 = time.perf_counter()
    est_grid = estimate_mosaic_grid(obs_rgb)
    prep1_u8, prep1_meta = cell_centroid_bspline_prep(
        obs_rgb, pixelation_detected=px_detected, clean_control=False, grid_params=est_grid
    )
    prep1_ms = (time.perf_counter() - t1) * 1000.0

    # Strict blind inference: never fall back to obs_grid_true when est_grid is low confidence.
    ddnm_grid = blind_ddnm_grid_or_none(est_grid)
    ddnm_skipped_low_conf = ddnm_grid is None

    # 3. Cached V3.4 encode stages (1 per prep -> bit-exact identical to full forward w/ hooks!)
    t_e0 = time.perf_counter()
    enc0 = _v34_encode_stage(restorer, prep0_u8, obs_full_mask)
    enc0_ms = (time.perf_counter() - t_e0) * 1000.0

    t_e1 = time.perf_counter()
    enc1 = _v34_encode_stage(restorer, prep1_u8, obs_full_mask)
    enc1_ms = (time.perf_counter() - t_e1) * 1000.0

    # 4. Run all 9 V3.4 decode arms
    timings: Dict[str, Tuple[float, float, float]] = {}
    decode_ms_map: Dict[str, float] = {}
    telemetries: Dict[str, Dict[str, float]] = {}
    for spec in V34_ARMS:
        aname = spec["name"]
        is_p0 = spec["prep"] == "arm0"
        enc = enc0 if is_p0 else enc1
        p_ms = prep0_ms if is_p0 else prep1_ms
        e_ms = enc0_ms if is_p0 else enc1_ms
        td0 = time.perf_counter()
        out_f32, tel = _v34_decode_stage(
            restorer, enc, w_scales=spec["w_scales"], alpha_adain=spec["alpha_adain"]
        )
        d_ms = (time.perf_counter() - td0) * 1000.0
        decode_ms_map[aname] = d_ms
        arm_imgs_f32[aname] = out_f32
        arm_imgs_u8[aname] = _floor_uint8_from_float01(out_f32)
        timings[aname] = (p_ms, e_ms + d_ms, 0.0)
        telemetries[aname] = tel

    # 5. Zero-extra-forward DDNM / Soft IBP sweeps on top of arm0, arm1, and arm5{a,b,c}
    obs_f32 = obs_rgb.astype(np.float32) / np.float32(255.0)
    ddnm_sources = [
        ("arm0_v038", "arm4", ("a", "b", "c")),
        ("arm1_bspline", "arm1_bspline_ddnm", ("050", "075", "100")),
        ("arm5a_bspline_wa_a060", "arm5a_bspline_wa_a060_ddnm", ("050", "075", "100")),
        ("arm5b_bspline_wb_a060", "arm5b_bspline_wb_a060_ddnm", ("050", "075", "100")),
        ("arm5c_bspline_wa_a040", "arm5c_bspline_wa_a040_ddnm", ("050", "075", "100")),
    ]
    for src_name, dst_prefix, labels in ddnm_sources:
        src_f32 = arm_imgs_f32[src_name]
        p_ms, v_ms, _ = timings[src_name]
        for sig, lbl in zip(DDNM_SIGMAS, labels):
            dname = f"arm4{lbl}_ddnm_{int(round(sig*100)):03d}" if dst_prefix == "arm4" else f"{dst_prefix}_{lbl}"
            if ddnm_grid is None:
                proj_f32 = src_f32.copy()
                post_ms = 0.0
            else:
                tp0 = time.perf_counter()
                proj_f32 = ddnm_soft_ibp_project(src_f32, obs_f32, ddnm_grid, sig)
                post_ms = (time.perf_counter() - tp0) * 1000.0
            arm_imgs_f32[dname] = proj_f32
            arm_imgs_u8[dname] = _floor_uint8_from_float01(proj_f32)
            timings[dname] = (p_ms, v_ms, post_ms)
            tel_d = dict(telemetries[src_name])
            if ddnm_skipped_low_conf:
                tel_d["ddnm_skipped_low_conf"] = True
            telemetries[dname] = tel_d

    # 6. Batched eDifFIQA-T scoring + per-arm metrics (separate offline GT-grid vs blind est-grid)
    ordered_names = list(arm_imgs_u8.keys())
    sel_pool_names = [
        "arm0_v038", "arm1_bspline",
        "arm1_bspline_ddnm_050", "arm1_bspline_ddnm_075", "arm1_bspline_ddnm_100",
        "arm4a_ddnm_050", "arm4b_ddnm_075", "arm4c_ddnm_100",
        "arm5a_bspline_wa_a060", "arm5b_bspline_wb_a060", "arm5c_bspline_wa_a040",
        "arm5a_bspline_wa_a060_ddnm_050", "arm5a_bspline_wa_a060_ddnm_075", "arm5a_bspline_wa_a060_ddnm_100",
        "arm5b_bspline_wb_a060_ddnm_050", "arm5b_bspline_wb_a060_ddnm_075", "arm5b_bspline_wb_a060_ddnm_100",
        "arm5c_bspline_wa_a040_ddnm_050", "arm5c_bspline_wa_a040_ddnm_075", "arm5c_bspline_wa_a040_ddnm_100",
    ]
    sel_pool_set = set(sel_pool_names)

    t_fiqa0 = time.perf_counter()
    fiqa_scores = score_face_crops_fiqa([arm_imgs_u8[k] for k in ordered_names])
    fiqa_all_ms = (time.perf_counter() - t_fiqa0) * 1000.0
    # Proportional FIQA batch cost strictly for sel_pool_names
    sel_fiqa_ms = fiqa_all_ms * (sum(1 for k in ordered_names if k in sel_pool_set) / max(1, len(ordered_names)))
    sel_scoring_ms = sel_fiqa_ms

    for aname, f_sc in zip(ordered_names, fiqa_scores):
        u8 = arm_imgs_u8[aname]
        f32 = arm_imgs_f32[aname]
        pm = compute_pixel_metrics(gt_rgb, u8)
        # Offline reporting metric on true cohort grid (NEVER passed to arm6_auto_selector)
        bc = compute_block_consistency(f32, obs_f32, obs_grid_true)
        # Blind selector metric on estimated grid only (zero GT leakage)
        t_sel_m = time.perf_counter()
        if ddnm_grid is not None:
            bc_blind = compute_block_consistency(f32, obs_f32, ddnm_grid)
        else:
            bc_blind = {"block_consistency_mse": 0.0, "block_consistency_l2": 0.0}
        ring = float(compute_edge_ringing_index(u8))
        if aname in sel_pool_set:
            sel_scoring_ms += (time.perf_counter() - t_sel_m) * 1000.0
        cos_id = _cosine_similarity(gt_emb, embedder.embed_rgb(u8))
        p_ms, v_ms, post_ms = timings[aname]
        arms_out[aname] = {
            **pm,
            **bc,
            "block_consistency_mse_blind": bc_blind["block_consistency_mse"],
            "block_consistency_l2_blind": bc_blind["block_consistency_l2"],
            "edge_ringing_index": ring,
            "ediffiqa_t": round(float(f_sc), 6) if f_sc is not None else None,
            "identity_cosine": cos_id,
            "prep_ms": round(p_ms, 2),
            "v34_ms": round(v_ms, 2),
            "post_ms": round(post_ms, 2),
            "total_ms": round(p_ms + v_ms + post_ms, 2),
            "telemetry": telemetries[aname],
        }

    # 7. Arm 6: Constrained Multi-Objective Auto Selector (strictly blind — uses est_grid only!)
    t_sel_call = time.perf_counter()
    sel_candidates = [
        {
            "name": n,
            "edge_ringing_index": arms_out[n]["edge_ringing_index"],
            "block_consistency_mse": arms_out[n]["block_consistency_mse_blind"],
            "ediffiqa_t": arms_out[n]["ediffiqa_t"],
        }
        for n in sel_pool_names
        if n in arms_out
    ]
    chosen = select_constrained_multi_objective(
        sel_candidates,
        baseline_block_mse=arms_out["arm0_v038"]["block_consistency_mse_blind"],
        ringing_cap=RINGING_CAP,
    )
    sel_scoring_ms += (time.perf_counter() - t_sel_call) * 1000.0
    chosen_name = chosen["name"]

    # Honest cumulative multi-arm selector pool latency vs winning-arm single-pass latency
    unique_sel_v34_arms = (
        "arm0_v038",
        "arm1_bspline",
        "arm5a_bspline_wa_a060",
        "arm5b_bspline_wb_a060",
        "arm5c_bspline_wa_a040",
    )
    cum_prep_ms = prep0_ms + prep1_ms
    cum_v34_ms = enc0_ms + enc1_ms + sum(decode_ms_map[a] for a in unique_sel_v34_arms if a in decode_ms_map)
    cum_ddnm_ms = sum(timings[n][2] for n in sel_pool_names if n in timings)
    cum_post_ms = cum_ddnm_ms + sel_scoring_ms
    cum_total_ms = cum_prep_ms + cum_v34_ms + cum_post_ms

    arms_out["arm6_auto_selector"] = {
        **arms_out[chosen_name],
        "prep_ms": round(cum_prep_ms, 2),
        "v34_ms": round(cum_v34_ms, 2),
        "post_ms": round(cum_post_ms, 2),
        "total_ms": round(cum_total_ms, 2),
        "selected_arm_prep_ms": arms_out[chosen_name]["prep_ms"],
        "selected_arm_v34_ms": arms_out[chosen_name]["v34_ms"],
        "selected_arm_post_ms": arms_out[chosen_name]["post_ms"],
        "selected_arm_total_ms": arms_out[chosen_name]["total_ms"],
        "selected_arm": chosen_name,
        "selection_reason": chosen["selection_reason"],
    }

    # Optionally save PNGs for contact sheets on first identity or designated strata
    if save_images_for_contact:
        cdir = CONTACT_SHEET_DIR / "_tiles" / case_id
        cdir.mkdir(parents=True, exist_ok=True)
        for aname, u8 in arm_imgs_u8.items():
            Image.fromarray(u8).save(cdir / f"{aname}.png", format="PNG")

    rec = {
        "case_id": case_id,
        "identity_id": case["identity_id"],
        "stratum_key": case["stratum_key"],
        "stratum_group": case["stratum_group"],
        "kind": case["kind"],
        "true_period": case["true_period"],
        "true_phi_x": case["true_phi_x"],
        "true_phi_y": case["true_phi_y"],
        "px_detected": px_detected,
        "prep0_meta": prep0_meta,
        "prep1_meta": prep1_meta,
        "est_grid": est_grid,
        "gt_fr_detected": gt_emb is not None,
        "arms": arms_out,
        "case_wall_ms": round((time.perf_counter() - t_case_start) * 1000.0, 2),
    }

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_dir / f"{case_id}.json.tmp"
        tmp.write_text(json.dumps(rec, allow_nan=False), encoding="utf-8")
        tmp.replace(cache_dir / f"{case_id}.json")
    return rec


# ---------------------------------------------------------------------------
# Aggregation, Summary Markdown & Contact Sheets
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
        entry = {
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
            "post_ms_p50": _pct_opt([x.get("post_ms") for x in rows], 50),
            "post_ms_p95": _pct_opt([x.get("post_ms") for x in rows], 95),
            "total_ms_p50": _pct_opt([x.get("total_ms") for x in rows], 50),
            "total_ms_p95": _pct_opt([x.get("total_ms") for x in rows], 95),
        }
        if aname == "arm6_auto_selector":
            entry["selected_arm_prep_ms_p50"] = _pct_opt([x.get("selected_arm_prep_ms") for x in rows], 50)
            entry["selected_arm_prep_ms_p95"] = _pct_opt([x.get("selected_arm_prep_ms") for x in rows], 95)
            entry["selected_arm_v34_ms_p50"] = _pct_opt([x.get("selected_arm_v34_ms") for x in rows], 50)
            entry["selected_arm_v34_ms_p95"] = _pct_opt([x.get("selected_arm_v34_ms") for x in rows], 95)
            entry["selected_arm_post_ms_p50"] = _pct_opt([x.get("selected_arm_post_ms") for x in rows], 50)
            entry["selected_arm_post_ms_p95"] = _pct_opt([x.get("selected_arm_post_ms") for x in rows], 95)
            entry["selected_arm_total_ms_p50"] = _pct_opt([x.get("selected_arm_total_ms") for x in rows], 50)
            entry["selected_arm_total_ms_p95"] = _pct_opt([x.get("selected_arm_total_ms") for x in rows], 95)
        out[aname] = entry
    return out


def _identify_best_combined(all_degraded_agg: Dict[str, Dict[str, Any]]) -> str:
    combined_cands = [
        k for k in all_degraded_agg
        if (k.startswith("arm5") or k.startswith("arm1_bspline_ddnm"))
        and all_degraded_agg[k].get("mae") is not None
    ]
    if not combined_cands:
        return "arm0_v038"
    # Rank by ringing-safe (<=0.35), then lowest MAE, breaking ties with higher SSIM7 / identity cosine
    safe = [k for k in combined_cands if (all_degraded_agg[k]["edge_ringing_index"] or 0.0) <= RINGING_CAP]
    pool = safe if safe else combined_cands
    return min(
        pool,
        key=lambda k: (
            all_degraded_agg[k]["mae"],
            -(all_degraded_agg[k]["ssim7"] or 0.0),
            -(all_degraded_agg[k]["identity_cosine"] or -1.0),
        ),
    )


def _render_contact_sheets(
    cohort_manifest: Dict[str, Any],
    best_combined: str,
    target_strata: Sequence[str] = ("p4", "p8", "p16", "compound_jpeg_p8"),
) -> List[str]:
    CONTACT_SHEET_DIR.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    first_id = cohort_manifest["identities"][0]["id"]
    case_map = {(c["identity_id"], c["stratum_key"]): c for c in cohort_manifest["cases"]}
    font = ImageFont.load_default()
    label_map = {
        "p4": "fine_p4",
        "p8": "medium_p8",
        "p16": "coarse_p16",
        "compound_jpeg_p8": "compound_jpeg_p8",
    }
    tile = CANVAS_SIZE
    pad = 12
    hdr = 34
    for skey in target_strata:
        case = case_map.get((first_id, skey))
        if case is None:
            continue
        tdir = CONTACT_SHEET_DIR / "_tiles" / case["case_id"]
        arm0_p = tdir / "arm0_v038.png"
        best_p = tdir / f"{best_combined}.png"
        if not (arm0_p.is_file() and best_p.is_file()):
            continue
        panels = [
            ("Input", Image.open(REPO_ROOT / case["input_path"]).convert("RGB")),
            ("GT", Image.open(REPO_ROOT / case["gt_path"]).convert("RGB")),
            ("Arm 0 v0.3.8", Image.open(arm0_p).convert("RGB")),
            (f"Best Combined ({best_combined})", Image.open(best_p).convert("RGB")),
        ]
        cw = len(panels) * tile + (len(panels) + 1) * pad
        ch = tile + hdr + 2 * pad
        sheet = Image.new("RGB", (cw, ch), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        for idx, (lbl, im) in enumerate(panels):
            x = pad + idx * (tile + pad)
            draw.text((x, pad), lbl, fill=(240, 240, 245), font=font)
            sheet.paste(im, (x, pad + hdr))
        out_name = f"contact_{label_map.get(skey, skey)}.png"
        out_p = CONTACT_SHEET_DIR / out_name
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
    best_c = receipt["best_combined_arm"]
    agg = receipt["aggregates"]
    all_deg = agg["All Degraded"]
    lines = [
        "# Pixelation Restoration Multi-Lever Ablation Summary (v1)",
        "",
        f"- **Git HEAD**: `{receipt['git_head']}`",
        f"- **Cohort**: `{receipt['cohort_summary']['identity_count']}` clean DEV/monitor identities x `{receipt['cohort_summary']['strata_count']}` strata = `{receipt['cohort_summary']['case_count']}` cases",
        f"- **FR Backbone**: `{receipt['fr_backbone']['name']}` (`{receipt['fr_backbone']['note']}`)",
        f"- **Runtime**: CPU FP32, `torch.set_num_threads(4)`, `torch.no_grad()`, wall-clock `{receipt['wall_clock_seconds']:.1f}s`",
        f"- **Clean-control exact no-op MAE**: `{receipt['clean_control_verification']['arm0_noop_mae']:.5f}` | **Clean FP count**: `{receipt['clean_control_verification']['clean_fp_count']}` | **Raw V3.4 clean MAE (mean)**: `{receipt['clean_control_verification']['v34_raw_clean_mae_mean']}`",
        f"- **Best Combined Arm**: `{best_c}`",
        "",
        "## All Degraded (80 cases) — Full Arm Leaderboard",
        "",
        "| Arm | MAE | PSNR (dB) | SSIM7 | Block MSE | Ringing | eDifFIQA-T | ArcFace Cos | Prep p50/p95 (ms) | V3.4 p50/p95 (ms) | Post p50/p95 (ms) | Total p50/p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aname, m in all_deg.items():
        lines.append(
            f"| `{aname}` | {_fmt(m['mae'],4)} | {_fmt(m['psnr_db'],2)} | {_fmt(m['ssim7'],4)} | "
            f"{_fmt(m['block_consistency_mse'],6)} | {_fmt(m['edge_ringing_index'],4)} | "
            f"{_fmt(m['ediffiqa_t'],4)} | {_fmt(m['identity_cosine'],4)} ({m['fr_detected']}/{m['fr_total']}) | "
            f"{_fmt(m['prep_ms_p50'],1)}/{_fmt(m['prep_ms_p95'],1)} | "
            f"{_fmt(m['v34_ms_p50'],0)}/{_fmt(m['v34_ms_p95'],0)} | "
            f"{_fmt(m['post_ms_p50'],1)}/{_fmt(m['post_ms_p95'],1)} | "
            f"{_fmt(m['total_ms_p50'],0)}/{_fmt(m['total_ms_p95'],0)} |"
        )

    lines.extend(["", "## Before -> After by Stratum (`arm0_v038` -> `" + best_c + "` & `arm6_auto_selector`)", ""])
    lines.append("| Stratum | Arm | MAE | PSNR (dB) | SSIM7 | Block MSE | Ringing | eDifFIQA-T | ArcFace Cos |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for grp in (
        "Fine (P<=4)",
        "Medium (P=6-8)",
        "Fractional (P=4.5,7.5)",
        "Coarse (P=12-16)",
        "Compound (JPEG+Mosaic)",
        "All Degraded",
        "Clean Controls",
    ):
        if grp not in agg:
            continue
        for aname in ("arm0_v038", "arm1_bspline", best_c, "arm6_auto_selector"):
            m = agg[grp].get(aname)
            if not m:
                continue
            lines.append(
                f"| {grp} | `{aname}` | {_fmt(m['mae'],4)} | {_fmt(m['psnr_db'],2)} | {_fmt(m['ssim7'],4)} | "
                f"{_fmt(m['block_consistency_mse'],6)} | {_fmt(m['edge_ringing_index'],4)} | "
                f"{_fmt(m['ediffiqa_t'],4)} | {_fmt(m['identity_cosine'],4)} |"
            )

    lines.extend([
        "",
        "## Arm 6 Selector Latency & Blind Gating Note",
        "",
        f"- **Blind gating**: `{receipt.get('selector_pool_accounting', {}).get('gating_metric', 'n/a')}`",
        f"- **Latency accounting**: {receipt.get('selector_pool_accounting', {}).get('timing_note', '')}",
        f"- **Winning single-pass latency (`selected_arm_total_ms` p50/p95)**: `{_fmt(agg['All Degraded'].get('arm6_auto_selector', {}).get('selected_arm_total_ms_p50'), 0)}/{_fmt(agg['All Degraded'].get('arm6_auto_selector', {}).get('selected_arm_total_ms_p95'), 0)} ms`",
        "",
        "## Arm 6 Selector Choices (All Degraded)",
        "",
        "```json",
        json.dumps(receipt.get("arm6_selection_histogram", {}), indent=2),
        "```",
        "",
        "## Contact Sheets",
        "",
    ])
    for cs in receipt.get("contact_sheets", []):
        lines.append(f"- `{cs}`")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 4 Runner & Self-Check
# ---------------------------------------------------------------------------

def run_ablation(
    *,
    output_dir: Path = OUTPUT_DIR,
    workers: int = 3,
    limit: Optional[int] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    manifest_path = output_dir / "cohort_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing cohort manifest: {manifest_path}. Run build-cohort first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = list(manifest["cases"])
    if limit is not None:
        cases = cases[: int(limit)]

    first_id = manifest["identities"][0]["id"]
    contact_strata = {"p4", "p8", "p16", "compound_jpeg_p8"}
    cache_dir = (output_dir / "_case_cache") if resume else None

    t_start = time.perf_counter()
    records: List[Dict[str, Any]] = []
    if workers <= 1 or len(cases) <= 1:
        _init_worker()
        for idx, case in enumerate(cases, 1):
            save_tiles = (case["identity_id"] == first_id and case["stratum_key"] in contact_strata)
            rec = _process_single_case(case, save_images_for_contact=save_tiles, cache_dir=cache_dir)
            records.append(rec)
            print(
                f"[run {idx:02d}/{len(cases):02d}] {case['case_id']:38s} "
                f"arm0_mae={rec['arms']['arm0_v038']['mae']:.4f} "
                f"arm1_mae={rec['arms']['arm1_bspline']['mae']:.4f} "
                f"wall={rec['case_wall_ms']:.0f}ms",
                flush=True,
            )
    else:
        print(f"[run] Launching {workers} CPU FP32 workers (4 threads each) for {len(cases)} cases...", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            futs = {}
            for case in cases:
                save_tiles = (case["identity_id"] == first_id and case["stratum_key"] in contact_strata)
                fut = pool.submit(_process_single_case, case, save_images_for_contact=save_tiles, cache_dir=cache_dir)
                futs[fut] = case
            done_n = 0
            for fut in as_completed(futs):
                case = futs[fut]
                rec = fut.result()
                records.append(rec)
                done_n += 1
                print(
                    f"[run {done_n:02d}/{len(cases):02d}] {case['case_id']:38s} "
                    f"arm0_mae={rec['arms']['arm0_v038']['mae']:.4f} "
                    f"arm1_mae={rec['arms']['arm1_bspline']['mae']:.4f} "
                    f"wall={rec['case_wall_ms']:.0f}ms",
                    flush=True,
                )

    # Preserve canonical manifest ordering
    order = {c["case_id"]: i for i, c in enumerate(manifest["cases"])}
    records.sort(key=lambda r: order.get(r["case_id"], 999999))

    arm_names = list(records[0]["arms"].keys()) if records else []
    degraded_recs = [r for r in records if r["kind"] != "clean"]
    clean_recs = [r for r in records if r["kind"] == "clean"]

    strata_order = [
        "Fine (P<=4)",
        "Medium (P=6-8)",
        "Fractional (P=4.5,7.5)",
        "Coarse (P=12-16)",
        "Compound (JPEG+Mosaic)",
    ]
    aggregates: Dict[str, Dict[str, Any]] = {}
    for grp in strata_order:
        grp_recs = [r for r in degraded_recs if r["stratum_group"] == grp]
        if grp_recs:
            aggregates[grp] = _aggregate_group(grp_recs, arm_names)
    aggregates["All Degraded"] = _aggregate_group(degraded_recs, arm_names)
    if clean_recs:
        aggregates["Clean Controls"] = _aggregate_group(clean_recs, arm_names)

    best_combined = _identify_best_combined(aggregates["All Degraded"])
    contact_sheets = _render_contact_sheets(manifest, best_combined)

    # Selector histogram
    hist: Dict[str, int] = {}
    for r in degraded_recs:
        sel = r["arms"]["arm6_auto_selector"].get("selected_arm", "unknown")
        hist[sel] = hist.get(sel, 0) + 1

    # Model SHA-256 verification
    _ensure_sys_path()
    from implementation.runtime import CODEFORMER_BASE_FILE, V34_FILE, V34_STATE, CODEFORMER_BASE_STATE
    fiqa_path = REPO_ROOT / "integrated_app/models/detection/ediffiqa_tiny_jun2024.onnx"
    dgp_path = REPO_ROOT / "checkpoints/dgp_epoch_5.pth"
    w600k_path = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"

    wall_s = time.perf_counter() - t_start
    clean_noop_maes = [r["arms"]["arm0_v038"]["mae"] for r in clean_recs]
    raw_clean_maes = [r.get("v34_raw_clean_mae") for r in clean_recs if r.get("v34_raw_clean_mae") is not None]

    # Check grid estimation accuracy on degraded cases
    grid_errs = []
    for r in degraded_recs:
        eg = r.get("est_grid") or {}
        tp = r.get("true_period")
        if tp and eg.get("high_confidence"):
            est_p = 0.5 * (eg["P_x"] + eg["P_y"])
            grid_errs.append(abs(est_p - float(tp)))

    receipt = {
        "schema_version": "1.0",
        "phase": "phase4_ablation_receipt",
        "git_head": git_head_sha(),
        "wall_clock_seconds": round(wall_s, 2),
        "workers": workers,
        "torch_num_threads_per_worker": 4,
        "dtype": "float32",
        "device": "cpu",
        "context_manager": "torch.no_grad()",
        "best_combined_arm": best_combined,
        "ringing_cap": RINGING_CAP,
        "models": {
            "dgp_epoch_5_sha256": sha256_file(dgp_path) if dgp_path.is_file() else None,
            "codeformer_base_sha256": CODEFORMER_BASE_FILE["sha256"],
            "codeformer_base_state": CODEFORMER_BASE_STATE,
            "v34_npz_sha256": V34_FILE["sha256"],
            "v34_state": V34_STATE,
            "ediffiqa_t_sha256": sha256_file(fiqa_path) if fiqa_path.is_file() else None,
        },
        "fr_backbone": {
            "name": "insightface_buffalo_l_w600k_r50",
            "path": str(w600k_path),
            "sha256": sha256_file(w600k_path) if w600k_path.is_file() else None,
            "adaface_installed": False,
            "note": "Only InsightFace buffalo_l ArcFace (w600k_r50.onnx) is installed locally; no AdaFace weights on disk.",
        },
        "cohort_summary": {
            "identity_count": manifest["identity_count"],
            "strata_count": manifest["strata_count"],
            "case_count": len(records),
            "degraded_count": len(degraded_recs),
            "clean_control_count": len(clean_recs),
            "manifest_sha256": sha256_file(manifest_path),
        },
        "clean_control_verification": {
            "arm0_noop_mae": max(clean_noop_maes) if clean_noop_maes else None,
            "clean_fp_count": int(manifest["clean_fp_count"]),
            "v34_raw_clean_mae_mean": _mean_opt(raw_clean_maes),
            "v34_raw_clean_mae_max": round(max(raw_clean_maes), 6) if raw_clean_maes else None,
        },
        "grid_estimation_diagnostics": {
            "high_confidence_degraded_count": len(grid_errs),
            "degraded_total": len(degraded_recs),
            "period_mae_px": round(float(np.mean(grid_errs)), 4) if grid_errs else None,
            "period_within_0p5px_rate": round(float(np.mean([e <= 0.5 for e in grid_errs])), 4) if grid_errs else None,
        },
        "arm6_selection_histogram": hist,
        "selector_pool_accounting": {
            "gating_metric": "block_consistency_mse_blind (estimated grid via blind_ddnm_grid_or_none(est_grid); zero obs_grid_true leakage)",
            "offline_metric": "block_consistency_mse (true cohort grid, reporting only)",
            "timing_note": "arm6_auto_selector prep_ms/v34_ms/post_ms/total_ms report cumulative pool evaluation cost (2 preps + 2 encodes + 5 unique decodes + 15 DDNM projections + 20-arm FIQA/ringing/blind-BMSE/selector scoring); winning single-pass latency is reported separately under selected_arm_*_ms.",
            "arm6_selected_arm_total_ms_p50": aggregates["All Degraded"].get("arm6_auto_selector", {}).get("selected_arm_total_ms_p50"),
            "arm6_selected_arm_total_ms_p95": aggregates["All Degraded"].get("arm6_auto_selector", {}).get("selected_arm_total_ms_p95"),
        },
        "contact_sheets": contact_sheets,
        "aggregates": aggregates,
        "cases": records,
    }

    receipt_path = output_dir / "ablation_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    summary_path = output_dir / "ablation_summary.md"
    _write_summary_md(receipt, summary_path)
    print(f"[done] Wrote {receipt_path} and {summary_path} in {wall_s:.1f}s | best_combined={best_combined}", flush=True)
    return receipt


def self_check() -> None:
    """Fast invariant verification: hook vs split-stage equivalence, DDNM monotonicity, clean no-op."""
    _ensure_sys_path()
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    from implementation.runtime import load_frozen_cpu_restorer

    restorer = load_frozen_cpu_restorer(model="v3")
    rng = np.random.default_rng(123)
    gt = rng.integers(30, 220, size=(256, 256, 3), dtype=np.uint8)
    obs = apply_synthetic_mosaic(gt, kind="integer", period=8.0, phi_x=3.0, phi_y=5.0)
    mask = np.ones((256, 256), dtype=bool)

    # 1. Stock hook no-op vs stock forward
    with torch.no_grad():
        stock_out = restorer.restore_canvas(obs, mask, verify_weights=False)
        with v34_ablation_hooks(restorer, w_scales=None, alpha_adain=1.0):
            hook_noop_out = restorer.restore_canvas(obs, mask, verify_weights=False)
        assert float(np.max(np.abs(stock_out - hook_noop_out))) == 0.0, "Hook no-op drifted!"

        # 2. Split-stage vs hooked forward equivalence for combined W_A + alpha_adain=0.60
        enc = _v34_encode_stage(restorer, obs, mask)
        split_out, _ = _v34_decode_stage(restorer, enc, w_scales=W_SCALES_A, alpha_adain=0.60)
        with v34_ablation_hooks(restorer, w_scales=W_SCALES_A, alpha_adain=0.60):
            hook_out = restorer.restore_canvas(obs, mask, verify_weights=False)
        max_diff = float(np.max(np.abs(split_out - hook_out)))
        assert max_diff < 1e-6, f"Split-stage vs hooked diff too high: {max_diff}"

    # 3. Verify hook cleanup left zero lingering pre-hooks
    for site in SITES:
        assert len(restorer.base.fuse_convs_dict[site]._forward_pre_hooks) == 0
    assert len(restorer.v34.masked_adain._forward_pre_hooks) == 0

    # 4. Verify DDNM monotonicity
    gp = {"P_x": 8.0, "P_y": 8.0, "phi_x": 3.0, "phi_y": 5.0}
    y_f = obs.astype(np.float32) / 255.0
    mses = [
        compute_block_consistency(ddnm_soft_ibp_project(stock_out, y_f, gp, s), y_f, gp)["block_consistency_mse"]
        for s in (0.0, 0.50, 0.75, 1.00)
    ]
    assert all(mses[i] > mses[i + 1] for i in range(3)), f"DDNM not strictly monotonic: {mses}"

    # 5. Clean-control no-op
    out_clean, meta_clean = cell_centroid_bspline_prep(gt, pixelation_detected=False, clean_control=True)
    assert np.array_equal(out_clean, gt) and meta_clean["method"] == "noop_clean_control"

    print(
        json.dumps({
            "self_check": "PASS",
            "hook_noop_max_diff": 0.0,
            "split_vs_hook_max_diff": max_diff,
            "ddnm_mses": mses,
        }),
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Pixelation Restoration Multi-Lever Ablation Harness v1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bc = sub.add_parser("build-cohort")
    p_bc.add_argument("--target-identities", type=int, default=8)
    p_bc.add_argument("--seed", type=int, default=FIXED_SEED)

    p_run = sub.add_parser("run")
    p_run.add_argument("--workers", type=int, default=3)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--no-resume", action="store_true")

    p_all = sub.add_parser("all")
    p_all.add_argument("--workers", type=int, default=3)
    p_all.add_argument("--seed", type=int, default=FIXED_SEED)
    p_all.add_argument("--no-resume", action="store_true")

    sub.add_parser("self-check")

    args = parser.parse_args()
    if args.cmd == "build-cohort":
        build_cohort(target_identities=args.target_identities, seed=args.seed)
    elif args.cmd == "run":
        run_ablation(workers=args.workers, limit=args.limit, resume=not args.no_resume)
    elif args.cmd == "all":
        build_cohort(seed=args.seed)
        run_ablation(workers=args.workers, resume=not args.no_resume)
    elif args.cmd == "self-check":
        self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
