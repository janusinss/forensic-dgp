"""Conservative suppression of strongly periodic horizontal scanlines, vertical LCD moire, and spatial comb.

Uses an adaptive 2D-FFT Multi-Harmonic Wedge Notch (M2) strictly gated by local 1D spectral
peak prominence, on-axis vs. off-axis 2D SNR, spectral power, and 4-quadrant spatial uniformity
so normal CCTV/portrait frames receive 0.0% pixel edits. Active image content is isolated from
neutral-128 letterbox sidebars and reflect-padded before 2D-FFT filtering to prevent border ringing.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from scipy import fft
from scipy.ndimage import binary_dilation, gaussian_filter1d, median_filter

from .preparation import png, sha


def _spectrum(samples, axis):
    length = samples.shape[axis]
    window = np.hanning(length).astype(np.float32)
    shape = [1, 1]
    shape[axis] = length
    high = samples - gaussian_filter1d(samples, 2, axis=axis)
    power = np.abs(fft.rfft(high * window.reshape(shape), axis=axis)) ** 2
    return fft.rfftfreq(length), power / np.sum(window ** 2)


def _bt601_luma(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) to float32 BT.601 luma."""
    arr = rgb.astype(np.float32)
    return arr[..., 0] * np.float32(0.299) + arr[..., 1] * np.float32(0.587) + arr[..., 2] * np.float32(0.114)


def _active_content_bounds(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """Return ``(y0, y1, x0, x1)`` excluding outer neutral-128 letterbox sidebars.

    Prevents sharp letterbox step transitions from introducing FFT border ringing while
    leaving genuine white/dark studio backgrounds completely untouched.
    """
    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        return 0, h, 0, w
    near_128 = np.abs(rgb.astype(np.int16) - 128).max(axis=2) <= 12
    col_pad = (near_128.mean(axis=0) >= 0.90) & (rgb.astype(np.float32).std(axis=(0, 2)) <= 4.5)
    row_pad = (near_128.mean(axis=1) >= 0.90) & (rgb.astype(np.float32).std(axis=(1, 2)) <= 4.5)

    x0, x1 = 0, w
    while x0 < x1 and col_pad[x0]:
        x0 += 1
    while x1 > x0 and col_pad[x1 - 1]:
        x1 -= 1

    y0, y1 = 0, h
    while y0 < y1 and row_pad[y0]:
        y0 += 1
    while y1 > y0 and row_pad[y1 - 1]:
        y1 -= 1

    if (y1 - y0) < 32 or (x1 - x0) < 32:
        return 0, h, 0, w
    return y0, y1, x0, x1


def _detect_axis_periodic_stripes(source: np.ndarray, orientation: str = 'vertical') -> dict | None:
    """Strict 2D-FFT spectral-prominence + 4-quadrant uniformity periodic stripe detector.

    - ``orientation='vertical'`` detects vertical LCD monitor-recapture stripes (oscillating along x).
    - ``orientation='horizontal'`` detects horizontal scanlines (oscillating along y) via transpose.

    Immune to blurred/upscaled CCTV 1/f^4 rolloff slopes, digital OSD timestamps ('4:15 AM'),
    letterbox sidebars, and localized scene edges (doorways, hair, window frames).
    """
    if not isinstance(source, np.ndarray) or source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
        return None
    y0, y1, x0, x1 = _active_content_bounds(source)
    active = source[y0:y1, x0:x1]
    im = np.ascontiguousarray(active.swapaxes(0, 1)) if orientation == 'horizontal' else active
    h, w = im.shape[:2]
    if min(h, w) < 64:
        return None

    # Exclude 10% outer border margins to stay immune to OSD overlays and frame edges.
    ym = max(4, int(round(0.10 * h)))
    xm = max(4, int(round(0.10 * w)))
    core = im[ym : h - ym, xm : w - xm] if (h - 2 * ym) >= 48 and (w - 2 * xm) >= 48 else im
    gray = _bt601_luma(core)
    ch, cw = gray.shape

    hp = gray - cv2.GaussianBlur(gray, (0, 0), sigmaX=max(5.0, cw * 0.07), sigmaY=max(5.0, ch * 0.07))
    win = np.outer(np.hanning(ch).astype(np.float32), np.hanning(cw).astype(np.float32))
    spec2d = np.abs(fft.fftshift(fft.fft2(hp * win))) ** 2 / float(np.sum(win ** 2) + 1e-8)

    fy = fft.fftshift(fft.fftfreq(ch))
    fx = fft.fftshift(fft.fftfreq(cw))

    fx_mask = (fx >= 0.08) & (fx <= 0.45)
    fy_axis = np.abs(fy) <= 0.032
    fy_ref = (np.abs(fy) >= 0.07) & (np.abs(fy) <= 0.25)
    if not (fx_mask.any() and fy_axis.any() and fy_ref.any()):
        return None

    axis_prof = spec2d[fy_axis][:, fx_mask].mean(axis=0)
    ref_prof = spec2d[fy_ref][:, fx_mask].mean(axis=0)
    fx_vals = fx[fx_mask]

    snr_2d = axis_prof / np.maximum(ref_prof, 0.40)

    # Local 1D spectral peak prominence along stripe-frequency axis.
    log_ax = np.log1p(axis_prof)
    k = max(9, int(len(axis_prof) * 0.22) | 1)
    base_fx = median_filter(log_ax, size=k, mode='nearest')
    prom_fx = axis_prof / np.maximum(np.expm1(base_fx), 1.0)

    cand = (axis_prof >= 400.0) & (snr_2d >= 20.0)
    if not np.any(cand):
        return None

    score = np.where(cand, prom_fx * np.log1p(snr_2d), -1.0)
    best_idx = int(np.argmax(score))
    f_peak = float(fx_vals[best_idx])
    peak_power = float(axis_prof[best_idx])
    peak_snr = float(snr_2d[best_idx])
    peak_prom = float(prom_fx[best_idx])

    if peak_prom < 5.5 or peak_snr < 40.0 or peak_power < 500.0:
        return None

    # Spatial uniformity check across all 4 quadrants at the detected peak frequency.
    q_snrs = []
    for qy in (slice(0, ch // 2), slice(ch // 2, ch)):
        for qx in (slice(0, cw // 2), slice(cw // 2, cw)):
            q = hp[qy, qx]
            qh, qw = q.shape
            if min(qh, qw) < 20:
                q_snrs.append(0.0)
                continue
            qwin = np.outer(np.hanning(qh).astype(np.float32), np.hanning(qw).astype(np.float32))
            qs = np.abs(fft.fftshift(fft.fft2(q * qwin))) ** 2 / float(np.sum(qwin ** 2) + 1e-8)
            qfy = fft.fftshift(fft.fftfreq(qh))
            qfx = fft.fftshift(fft.fftfreq(qw))
            qm = (np.abs(qfy) <= 0.045)[:, None] & (np.abs(qfx - f_peak) <= 0.045)[None, :]
            qr = ((np.abs(qfy) >= 0.08) & (np.abs(qfy) <= 0.25))[:, None] & (np.abs(qfx - f_peak) <= 0.045)[None, :]
            qe = float(qs[qm].mean()) / max(0.5, float(qs[qr].mean())) if (qm.any() and qr.any()) else 0.0
            q_snrs.append(qe)
    q_strong = sum(1 for v in q_snrs if v >= 12.0)
    q_min = float(min(q_snrs)) if q_snrs else 0.0
    if q_strong < 3 or q_min < 10.0:
        return None

    # Check whether a strong fundamental exists at f_peak / 2 (e.g. when 2nd harmonic wins prominence).
    f_fund = f_peak
    if f_peak >= 0.18:
        half_mask = (fx_vals >= f_peak * 0.40) & (fx_vals <= f_peak * 0.60)
        if np.any(half_mask):
            sub_idx = np.flatnonzero(half_mask)
            best_sub = sub_idx[int(np.argmax(axis_prof[sub_idx]))]
            if snr_2d[best_sub] >= 25.0 and axis_prof[best_sub] >= 400.0:
                f_fund = float(fx_vals[best_sub])

    # Include perspective-broadened sidebands & harmonics in the active notch band.
    active_bins = (snr_2d >= 6.0) & (axis_prof >= 20.0)
    active_fx = fx_vals[active_bins]
    f_min = float(min(f_fund, active_fx.min())) if active_fx.size else f_fund
    f_max = float(max(f_peak, active_fx.max())) if active_fx.size else f_peak

    centers = [round(f_fund, 5)]
    if abs(f_peak - f_fund) >= 0.025:
        centers.append(round(f_peak, 5))
    elif f_fund * 2.0 <= 0.47:
        h2_mask = np.abs(fx_vals - 2.0 * f_fund) <= 0.025
        if np.any(h2_mask):
            h2_idx = np.flatnonzero(h2_mask)
            best_h2 = h2_idx[int(np.argmax(axis_prof[h2_idx]))]
            if snr_2d[best_h2] >= 10.0 and axis_prof[best_h2] >= 40.0:
                centers.append(round(float(fx_vals[best_h2]), 5))

    return {
        'orientation': orientation,
        'frequencies_cycles_per_pixel': centers,
        'spacing_native_pixels': round(float(1.0 / max(1e-4, f_fund)), 2),
        'f0': round(f_fund, 4),
        'f_peak': round(f_peak, 4),
        'f_band': [round(f_min, 4), round(f_max, 4)],
        'peak_prom': round(peak_prom, 2),
        'peak_snr': round(peak_snr, 1),
        'peak_power': round(peak_power, 1),
        'quadrant_snrs': [round(v, 1) for v in q_snrs],
        'active_content_bounds': [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
    }


def _apply_fft2d_wedge_notch_active(source: np.ndarray, report: dict, orientation: str = 'vertical') -> np.ndarray:
    """Apply M2 Adaptive 2D-FFT Multi-Harmonic Wedge Notch strictly to active image content.

    Excludes neutral-128 letterbox sidebars and reflect-pads active content before 2D-FFT
    filtering in YCrCb so letterbox borders never ring and stay bit-exact.
    """
    y0, y1, x0, x1 = _active_content_bounds(source)
    active = source[y0:y1, x0:x1]
    work = np.ascontiguousarray(active.swapaxes(0, 1)) if orientation == 'horizontal' else active
    h, w = work.shape[:2]
    pad_y, pad_x = min(48, h - 1), min(48, w - 1)
    ycrcb = cv2.cvtColor(work, cv2.COLOR_RGB2YCrCb).astype(np.float32)

    ph, pw = h + 2 * pad_y, w + 2 * pad_x
    fy = fft.fftfreq(ph)[:, None].astype(np.float32)
    fx = fft.fftfreq(pw)[None, :].astype(np.float32)
    abs_fx = np.abs(fx)
    abs_fy = np.abs(fy)

    f_band = report.get('f_band')
    f0 = float(report.get('f0', report['frequencies_cycles_per_pixel'][0]))
    if isinstance(f_band, (list, tuple)) and len(f_band) == 2:
        f_lo = max(0.055, float(f_band[0]) - 0.020)
        f_hi = min(0.47, max(float(f_band[1]) + 0.045, f0 * 2.40))
    else:
        f_lo = max(0.055, f0 - 0.025)
        f_hi = min(0.47, max(f0 + 0.045, f0 * 2.40))

    fx_rise = 1.0 / (1.0 + np.exp(-(abs_fx - f_lo) / 0.012))
    fx_fall = 1.0 / (1.0 + np.exp((abs_fx - f_hi) / 0.015))
    fx_band = (fx_rise * fx_fall).astype(np.float32)

    # Mild perspective-tilt wedge (|fy| width grows gently with |fx| to handle angled/curved LCDs).
    fy_sigma = np.float32(0.018) + np.float32(0.14) * abs_fx
    fy_gauss = np.exp(-0.5 * (abs_fy / fy_sigma) ** 2).astype(np.float32)
    notch = np.float32(1.0) - np.float32(0.97) * (fx_band * fy_gauss)
    chroma_notch = np.float32(0.06) + np.float32(0.94) * notch

    filtered_ycrcb = np.empty_like(ycrcb)
    for c in range(3):
        padded = np.pad(ycrcb[..., c], ((pad_y, pad_y), (pad_x, pad_x)), mode='reflect')
        spec = fft.fft2(padded)
        mask = notch if c == 0 else chroma_notch
        filt = np.real(fft.ifft2(spec * mask)).astype(np.float32)
        filtered_ycrcb[..., c] = filt[pad_y : pad_y + h, pad_x : pad_x + w]

    cleaned_work = cv2.cvtColor(np.clip(np.rint(filtered_ycrcb), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)
    cleaned_active = np.ascontiguousarray(cleaned_work.swapaxes(0, 1)) if orientation == 'horizontal' else cleaned_work

    out = source.copy()
    out[y0:y1, x0:x1] = cleaned_active
    return out


def detect_scanlines(source):
    """Require a narrow vertical-frequency peak across several image strips (horizontal scanlines)."""
    h_rep = _detect_axis_periodic_stripes(source, orientation='horizontal')
    if h_rep is not None:
        return h_rep
    gray = np.asarray(Image.fromarray(source).convert('L'), dtype=np.float32)
    height, width = gray.shape
    if min(height, width) < 64:
        return None
    # Subsample across the stripes without resampling their vertical spacing.
    fy, columns = _spectrum(gray[:, ::max(1, width // 192)], axis=0)
    fx, rows = _spectrum(gray[::max(1, height // 192)], axis=1)
    vertical = columns.mean(axis=1)
    horizontal = rows.mean(axis=0)
    band = fy >= .12
    peak_index = np.flatnonzero(band)[np.argmax(vertical[band])]
    frequency = fy[peak_index]
    if frequency < .135 or vertical[peak_index] < 2:
        return None
    peak_band = np.abs(fy - frequency) <= .014
    perpendicular_band = np.abs(fx - frequency) <= .014
    peak_ratio = vertical[peak_index] / max(.001, np.median(vertical[band]))
    concentration = vertical[peak_band & band].sum() / max(.001, vertical[band].sum())
    directional_ratio = vertical[peak_band].mean() / max(.001, horizontal[perpendicular_band].mean())
    if peak_ratio < 30 or concentration < .48 or directional_ratio < 6:
        return None
    support = 0
    for strip in np.array_split(columns, 6, axis=1):
        profile = strip.mean(axis=1)
        if (profile[peak_index] >= 12 * max(.001, np.median(profile[band])) and
                profile[peak_band & band].sum() >= .30 * profile[band].sum()):
            support += 1
    if support < 3:
        return None
    centers = [float(frequency)]
    harmonic = 2 * frequency
    if harmonic <= .5:
        near = np.flatnonzero(np.abs(fy - harmonic) <= .01)
        if near.size:
            best = near[np.argmax(vertical[near])]
            if vertical[best] >= max(1., 12 * np.median(vertical[band])):
                centers.append(float(fy[best]))
    return {'orientation': 'horizontal', 'frequencies_cycles_per_pixel': centers,
            'spacing_native_pixels': round(float(1 / frequency), 2),
            'peak_ratio': round(float(peak_ratio), 2), 'band_energy_fraction': round(float(concentration), 4),
            'directional_ratio': round(float(directional_ratio), 2), 'supporting_strips': support}


def prepare_scanlines(source):
    """Suppress periodic horizontal scanlines via M2 2D-FFT wedge notch (with narrow 1D fallback)."""
    report = detect_scanlines(source)
    if report is None:
        return None, None
    height, width = source.shape[:2]
    if 'f_band' in report:
        output = _apply_fft2d_wedge_notch_active(source, report, orientation='horizontal')
        policy = 'horizontal-scanline-fft2d-wedge-v2'
    else:
        pad = min(64, height - 1)
        frequencies = fft.rfftfreq(height + 2 * pad)
        bandwidth = .012
        response = np.ones(frequencies.shape, np.float32)
        for center in report['frequencies_cycles_per_pixel']:
            response *= 1 - .98 * np.exp(-.5 * ((frequencies - center) / bandwidth) ** 2)
        output = source.copy()
        for left in range(0, width, 128):
            block = source[:, left:left + 128].astype(np.float32)
            padded = np.pad(block, ((pad, pad), (0, 0), (0, 0)), mode='reflect')
            filtered = fft.irfft(fft.rfft(padded, axis=0) * response[:, None, None], n=len(padded), axis=0)
            output[:, left:left + 128] = np.clip(np.rint(filtered[pad:pad + height]), 0, 255).astype(np.uint8)
        policy = 'horizontal-scanline-notch-v1'
    changed = int(np.any(output != source, axis=2).sum())
    if not changed:
        return None, None
    report.update(
        policy=policy,
        method='2d_fft_wedge_notch' if policy.endswith('v2') else '1d_rfft_notch',
        classification_is_approximate=True,
        native_size=[width, height],
        changed_native_pixels=changed,
    )
    return output, report


def _spatial_comb_energy(luma: np.ndarray) -> np.ndarray:
    """Compute intra-field comb metric M_comb(x, y) suppressing smooth slopes via vertical span."""
    comb = np.zeros_like(luma, dtype=np.float32)
    if luma.shape[0] < 3:
        return comb
    cross = (luma[1:-1, :] - luma[:-2, :]) * (luma[1:-1, :] - luma[2:, :])
    v_diff = ((luma[2:, :] - luma[:-2, :]) ** 2) * np.float32(0.25)
    comb[1:-1, :] = np.maximum(np.float32(0.0), cross - v_diff)
    return comb


def _ela_deinterlace(rgb: np.ndarray, mask_alpha: np.ndarray) -> np.ndarray:
    """Apply 5-tap directional Edge-Directed Line Average (d in {-2..2}) weighted by `mask_alpha`."""
    height, width = rgb.shape[:2]
    if height < 5 or width < 7 or not np.any(mask_alpha > 0.0):
        return rgb.copy()
    rgb_f = rgb.astype(np.float32)
    luma = _bt601_luma(rgb)
    padded_y = np.pad(luma, ((1, 1), (3, 3)), mode='edge')
    padded_rgb = np.pad(rgb_f, ((1, 1), (3, 3), (0, 0)), mode='edge')

    best_cost = np.full((height, width), np.inf, dtype=np.float32)
    best_interp = np.zeros_like(rgb_f)
    for d in (-2, -1, 0, 1, 2):
        cost = np.zeros((height, width), dtype=np.float32)
        for k in (-1, 0, 1):
            top = padded_y[0:height, 3 + k - d : 3 + k - d + width]
            bot = padded_y[2:height + 2, 3 + k + d : 3 + k + d + width]
            cost += np.abs(top - bot)
        cost += abs(d) * np.float32(0.5)
        better = cost < best_cost
        interp = np.float32(0.5) * (
            padded_rgb[0:height, 3 - d : 3 - d + width] + padded_rgb[2:height + 2, 3 + d : 3 + d + width]
        )
        best_cost = np.where(better, cost, best_cost)
        best_interp = np.where(better[..., None], interp, best_interp)

    ela_3tap = np.float32(0.5) * rgb_f + np.float32(0.5) * best_interp
    alpha = np.clip(mask_alpha.astype(np.float32), 0.0, 1.0)[..., None]
    out = rgb_f * (np.float32(1.0) - alpha) + ela_3tap * alpha
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _chroma_comb_cleanup(rgb: np.ndarray, edge_weight: np.ndarray) -> np.ndarray:
    """Apply YCbCr Cr/Cb vertical [0.25, 0.5, 0.25] + bilateral filtering along `edge_weight`."""
    if min(rgb.shape[:2]) < 3 or not np.any(edge_weight > 0.0):
        return rgb.copy()
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    weight = np.clip(edge_weight.astype(np.float32), 0.0, 1.0)
    for idx in (1, 2):
        ch = ycrcb[..., idx]
        padded = np.pad(ch, ((1, 1), (0, 0)), mode='edge')
        v3 = np.float32(0.25) * padded[:-2, :] + np.float32(0.50) * padded[1:-1, :] + np.float32(0.25) * padded[2:, :]
        bi = cv2.bilateralFilter(v3, d=5, sigmaColor=14.0, sigmaSpace=2.5)
        ycrcb[..., idx] = ch * (np.float32(1.0) - weight) + bi * weight
    return cv2.cvtColor(np.clip(np.rint(ycrcb), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)


def clean_residual_scanline_comb(
    cleaned: np.ndarray,
    source: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Suppress residual scanline comb and chroma fringes with masked 5-tap ELA + YCbCr cleanup."""
    if not isinstance(cleaned, np.ndarray) or cleaned.ndim != 3 or cleaned.shape[2] != 3 or cleaned.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB image array of shape (H, W, 3).')
    if min(cleaned.shape[:2]) < 5 or cleaned.shape[1] < 7:
        return cleaned.copy(), {'comb_ela_masked_pixels': 0, 'chroma_cleanup_pixels': 0, 'changed_native_pixels': 0}

    m_comb = _spatial_comb_energy(_bt601_luma(cleaned))
    comb_alpha = np.clip((m_comb - np.float32(12.0)) / np.float32(48.0), 0.0, 1.0).astype(np.float32)
    comb_alpha = cv2.dilate(comb_alpha, np.ones((3, 1), np.uint8))

    out = _ela_deinterlace(cleaned, comb_alpha)
    if source is not None and isinstance(source, np.ndarray) and source.shape == cleaned.shape:
        notch_diff = np.abs(cleaned.astype(np.float32) - source.astype(np.float32)).max(axis=2)
        chroma_w = np.clip(np.maximum(comb_alpha, notch_diff / np.float32(18.0)), 0.0, 1.0).astype(np.float32)
        ref = source
    else:
        chroma_w = comb_alpha
        ref = cleaned

    out = _chroma_comb_cleanup(out, chroma_w)
    info = {
        'comb_ela_masked_pixels': int((comb_alpha > 0.05).sum()),
        'chroma_cleanup_pixels': int((chroma_w > 0.05).sum()),
        'changed_native_pixels': int(np.any(out != ref, axis=2).sum()),
    }
    return out, info


def detect_and_clean_spatial_comb(
    source: np.ndarray,
    force: bool = False,
) -> tuple[np.ndarray | None, dict | None, dict]:
    """Detect localized spatial intra-field combing and clean via masked 5-tap ELA + chroma suppression."""
    if not isinstance(source, np.ndarray) or source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
        return None, None, {}
    if min(source.shape[:2]) < 32:
        return None, None, {}

    luma = _bt601_luma(source)
    m_comb = _spatial_comb_energy(luma)
    residual = np.zeros_like(luma)
    residual[1:-1, :] = luma[1:-1, :] - np.float32(0.5) * (luma[:-2, :] + luma[2:, :])
    alt = np.zeros_like(luma)
    alt[1:-2, :] = np.maximum(-(residual[1:-2, :] * residual[2:-1, :]), -(residual[1:-2, :] * residual[:-3, :]))

    comb_mask = (m_comb > 20.0) & (alt > 8.0)
    frac = float(comb_mask.mean())
    run3_mask = comb_mask[:, :-2] & comb_mask[:, 1:-1] & comb_mask[:, 2:]
    run3_frac = float(run3_mask.mean())
    run5_mask = (
        comb_mask[:, :-4]
        & comb_mask[:, 1:-3]
        & comb_mask[:, 2:-2]
        & comb_mask[:, 3:-1]
        & comb_mask[:, 4:]
    )
    run5_frac = float(run5_mask.mean())
    m_before_mean = float(m_comb[1:-1].mean())
    if not force and (
        m_before_mean < 10.0
        or run3_frac < 0.018
        or (min(source.shape[:2]) >= 256 and run5_frac < 0.010)
    ):
        return None, None, {}
    if not force:
        h_s, w_s = luma.shape
        cy0, cy1 = int(h_s * 0.25), int(h_s * 0.75)
        cx0, cx1 = int(w_s * 0.25), int(w_s * 0.75)
        if cy1 > cy0 + 8 and cx1 > cx0 + 8:
            center_m_comb = float(m_comb[cy0:cy1, cx0:cx1].mean())
            center_run3 = float(run3_mask[cy0:cy1, max(0, cx0):min(run3_mask.shape[1], cx1)].mean())
            center_lap = cv2.Laplacian(luma[cy0:cy1, cx0:cx1], cv2.CV_32F)
            if center_m_comb < 1.5 and center_run3 < 0.002 and float(np.var(center_lap)) < 12.0:
                return None, None, {}

    alpha = np.clip((m_comb - np.float32(12.0)) / np.float32(48.0), 0.0, 1.0).astype(np.float32)
    alpha *= binary_dilation(comb_mask, iterations=1).astype(np.float32)
    out = _ela_deinterlace(source, alpha)
    out = _chroma_comb_cleanup(out, np.clip(alpha * np.float32(1.2), 0.0, 1.0))
    if np.array_equal(out, source):
        return None, None, {}

    m_after_mean = float(_spatial_comb_energy(_bt601_luma(out))[1:-1].mean())
    if not force and m_after_mean > 0.75 * m_before_mean:
        return None, None, {}

    out_png = png(out)
    report = {
        'policy': 'spatial-comb-ela-v1',
        'spacing_native_pixels': 2.0,
        'comb_fraction': round(frac, 4),
        'run3_fraction': round(run3_frac, 4),
        'm_comb_before': round(m_before_mean, 3),
        'm_comb_after': round(m_after_mean, 3),
        'changed_native_pixels': int(np.any(out != source, axis=2).sum()),
        'full_image_sha256': sha(out_png),
    }
    return out, report, {'spatial-comb-cleaned.png': out_png}


def _resolve_face_box_bounds(
    face_box: tuple[int, int, int, int] | list[int] | None,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    if face_box is None or not isinstance(face_box, (tuple, list)) or len(face_box) != 4:
        return None
    try:
        fx, fy, fw, fh = (float(v) for v in face_box)
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite((fx, fy, fw, fh))) or fw < 8.0 or fh < 8.0:
        return None
    fx0 = max(0, min(width, int(round(fx))))
    fy0 = max(0, min(height, int(round(fy))))
    fx1 = max(fx0, min(width, int(round(fx + fw))))
    fy1 = max(fy0, min(height, int(round(fy + fh))))
    if (fx1 - fx0) < 8 or (fy1 - fy0) < 8:
        return None
    return fx0, fy0, fx1, fy1


def _detect_aperiodic_vertical_streaks(
    source: np.ndarray,
    *,
    face_box: tuple[int, int, int, int] | list[int] | None = None,
) -> dict | None:
    """Detect aperiodic vertical column bars/streaks across multi-scale widths kw=(9, 21) with >=6x directional dominance."""
    height, width = source.shape[:2]
    if min(height, width) < 64:
        return None
    luma = _bt601_luma(source)

    y0, y1 = int(height * 0.08), int(height * 0.92)
    x0, x1 = int(width * 0.08), int(width * 0.92)
    if y1 - y0 < 32 or x1 - x0 < 32:
        return None

    fb = _resolve_face_box_bounds(face_box, width, height)
    if fb is not None:
        face_x0, face_y0, face_x1, face_y1 = fb
    else:
        face_x0, face_x1 = int(width * 0.15), int(width * 0.85)
        face_y0, face_y1 = y0, y1
    for kw in (9, 21):
        med_h = median_filter(luma, size=(1, kw), mode='nearest')
        res_h = luma - med_h
        med_v = median_filter(luma, size=(kw, 1), mode='nearest')
        res_v = luma - med_v

        half = kw // 2
        flank_gap = max(2, kw // 5)
        margin = half if kw > 9 else 2

        col_slice = res_h[y0:y1, :]
        col_med = np.median(col_slice, axis=0)
        col_abs = np.abs(col_med)
        v_cols: list[int] = []
        v_energy = 0.0
        for x in range(margin, width - margin):
            mag = float(col_abs[x])
            if mag < 8.0:
                continue
            sign = 1.0 if col_med[x] > 0.0 else -1.0
            col_vec = col_slice[:, x]
            aligned = col_vec * sign
            consistency = float((aligned >= max(4.5, 0.45 * mag)).mean())
            v_rough = float(np.median(np.abs(np.diff(col_vec))))
            if kw > 9:
                # Wide bars must be bilateral ridges/troughs (not monotonic facial/hair step edges).
                if consistency < 0.65 or v_rough > 0.40 * mag:
                    continue
                col_raw = luma[y0:y1, x]
                left_flank = np.median(luma[y0:y1, x - half : x - flank_gap], axis=1)
                right_flank = np.median(luma[y0:y1, x + flank_gap + 1 : x + half + 1], axis=1)
                dl = float(np.median((col_raw - left_flank) * sign))
                dr = float(np.median((col_raw - right_flank) * sign))
                if dl < max(6.0, 0.50 * mag) or dr < max(6.0, 0.50 * mag):
                    continue
            elif consistency < 0.52 or v_rough > 0.55 * mag:
                continue
            if fb is not None:
                if not (face_x0 <= x < face_x1):
                    continue
                face_aligned = res_h[face_y0:face_y1, x] * sign
                face_cont = float((face_aligned >= max(4.5, 0.45 * mag)).mean())
                if face_cont < 0.45:
                    continue
            v_cols.append(x)
            v_energy += mag

        if not v_cols or len(v_cols) > int(0.35 * width):
            continue
        facial_cols = [x for x in v_cols if face_x0 <= x < face_x1]
        if not facial_cols:
            continue

        row_slice = res_v[:, x0:x1]
        row_med = np.median(row_slice, axis=1)
        row_abs = np.abs(row_med)
        h_energy = 0.0
        for y in range(margin, height - margin):
            mag = float(row_abs[y])
            if mag < 8.0:
                continue
            sign = 1.0 if row_med[y] > 0.0 else -1.0
            row_vec = row_slice[y, :]
            aligned = row_vec * sign
            consistency = float((aligned >= max(4.5, 0.45 * mag)).mean())
            h_rough = float(np.median(np.abs(np.diff(row_vec))))
            if kw > 9:
                if consistency < 0.65 or h_rough > 0.40 * mag:
                    continue
                row_raw = luma[y, x0:x1]
                top_flank = np.median(luma[y - half : y - flank_gap, x0:x1], axis=0)
                bot_flank = np.median(luma[y + flank_gap + 1 : y + half + 1, x0:x1], axis=0)
                dt = float(np.median((row_raw - top_flank) * sign))
                db = float(np.median((row_raw - bot_flank) * sign))
                if dt < max(6.0, 0.50 * mag) or db < max(6.0, 0.50 * mag):
                    continue
            elif consistency < 0.52 or h_rough > 0.55 * mag:
                continue
            h_energy += mag

        directional_ratio = v_energy / max(0.001, h_energy)
        if directional_ratio < 6.0:
            continue

        return {
            'mode': 'aperiodic',
            'spacing_native_pixels': None,
            'kernel_width': kw,
            'streak_columns': v_cols,
            'facial_band_columns': len(facial_cols),
            'directional_ratio': round(float(min(9999.99, directional_ratio)), 2),
            'median_offset_max': round(float(max(col_abs[x] for x in v_cols)), 2),
            'streak_fraction': round(float(len(v_cols) / max(1, width)), 4),
        }
    return None


def detect_vertical_streaks(
    source: np.ndarray,
    *,
    face_box: tuple[int, int, int, int] | list[int] | None = None,
) -> dict | None:
    """Detect periodic column banding (axis=1, horizontal/vertical >= 6) or aperiodic vertical streaks."""
    if not isinstance(source, np.ndarray) or source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
        return None
    gray = np.asarray(Image.fromarray(source).convert('L'), dtype=np.float32)
    height, width = gray.shape
    if min(height, width) < 64:
        return None

    fy, columns = _spectrum(gray[:, ::max(1, width // 192)], axis=0)
    row_step = max(1, height // 192)
    fx, rows = _spectrum(gray[::row_step], axis=1)
    vertical = columns.mean(axis=1)
    horizontal = rows.mean(axis=0)
    band = fx >= .06
    peak_index = np.flatnonzero(band)[np.argmax(horizontal[band])]
    frequency = fx[peak_index]
    if frequency >= .07 and horizontal[peak_index] >= 2:
        peak_band = np.abs(fx - frequency) <= .014
        perpendicular_band = np.abs(fy - frequency) <= .014
        peak_ratio = horizontal[peak_index] / max(.001, np.median(horizontal[band]))
        concentration = horizontal[peak_band & band].sum() / max(.001, horizontal[band].sum())
        directional_ratio = horizontal[peak_band].mean() / max(.001, vertical[perpendicular_band].mean())
        if peak_ratio >= 30 and concentration >= .45 and directional_ratio >= 6.0:
            # Check native 1-row-lag phase coherence & tilt (<= 6 deg) at `frequency` so
            # diagonal periodic textures (e.g., tilted hair waves) and row-incoherent noise
            # are not misclassified as vertical streaks, independent of image height.
            window = np.hanning(width).astype(np.float32)
            basis = window * np.exp(-2j * np.pi * float(frequency) * np.arange(width, dtype=np.float64))
            if row_step == 1:
                z_all = (gray - gaussian_filter1d(gray, 2, axis=1)) @ basis
                z0, z1 = z_all[:-1], z_all[1:]
            else:
                y_idx = np.arange(0, height - 1, row_step)
                r0 = gray[y_idx]
                r1 = gray[y_idx + 1]
                z0 = (r0 - gaussian_filter1d(r0, 2, axis=1)) @ basis
                z1 = (r1 - gaussian_filter1d(r1, 2, axis=1)) @ basis
            cross = z1 * np.conj(z0)
            cross_mag = np.abs(z1) * np.abs(z0)
            support = 0
            coherence_vals = []
            tilt_vals = []
            for strip, c_strip, m_strip in zip(
                np.array_split(rows, 6, axis=0),
                np.array_split(cross, 6, axis=0),
                np.array_split(cross_mag, 6, axis=0),
            ):
                profile = strip.mean(axis=0)
                if (
                    profile[peak_index] >= 12 * max(.001, np.median(profile[band]))
                    and profile[peak_band & band].sum() >= .30 * profile[band].sum()
                    and c_strip.size >= 3
                ):
                    denom = float(m_strip.mean())
                    if denom <= 1e-6:
                        continue
                    c_mean = complex(c_strip.mean())
                    coherence = abs(c_mean) / denom
                    tilt_deg = abs(float(np.rad2deg(np.arctan2(np.angle(c_mean), 2.0 * np.pi * float(frequency)))))
                    if coherence >= 0.55 and tilt_deg <= 6.0:
                        support += 1
                        coherence_vals.append(coherence)
                        tilt_vals.append(tilt_deg)
            if support >= 3:
                centers = [float(frequency)]
                for mult in (2, 3):
                    harmonic = mult * frequency
                    if harmonic <= .5:
                        near = np.flatnonzero(np.abs(fx - harmonic) <= .01)
                        if near.size:
                            best = near[np.argmax(horizontal[near])]
                            if horizontal[best] >= max(1., 12 * np.median(horizontal[band])):
                                centers.append(float(fx[best]))
                return {
                    'mode': 'periodic',
                    'frequencies_cycles_per_pixel': centers,
                    'spacing_native_pixels': round(float(1 / frequency), 2),
                    'peak_ratio': round(float(peak_ratio), 2),
                    'band_energy_fraction': round(float(concentration), 4),
                    'directional_ratio': round(float(directional_ratio), 2),
                    'supporting_strips': support,
                    'vertical_phase_coherence': round(float(np.median(coherence_vals)), 4),
                    'estimated_tilt_deg': round(float(np.median(tilt_vals)), 2),
                }

    return _detect_aperiodic_vertical_streaks(source, face_box=face_box)


def prepare_vertical_streaks(
    source: np.ndarray,
    *,
    face_box: tuple[int, int, int, int] | list[int] | None = None,
) -> tuple[np.ndarray | None, dict | None]:
    """Suppress detected periodic or aperiodic vertical streaks along columns with horizontal 5-tap ELA."""
    report = detect_vertical_streaks(source, face_box=face_box)
    if report is None:
        return None, None
    height, width = source.shape[:2]

    if report.get('mode') == 'periodic':
        pad = min(64, width - 1)
        frequencies = fft.rfftfreq(width + 2 * pad)
        bandwidth = .012
        response = np.ones(frequencies.shape, np.float32)
        for center in report['frequencies_cycles_per_pixel']:
            sigma = min(bandwidth, max(0.006, 0.14 * float(center)))
            response *= 1 - .98 * np.exp(-.5 * ((frequencies - center) / sigma) ** 2)
        notched = source.copy()
        for top in range(0, height, 128):
            block = source[top:top + 128, :].astype(np.float32)
            padded = np.pad(block, ((0, 0), (pad, pad), (0, 0)), mode='reflect')
            filtered = fft.irfft(fft.rfft(padded, axis=1) * response[None, :, None], n=padded.shape[1], axis=1)
            notched[top:top + 128, :] = np.clip(np.rint(filtered[:, pad:pad + width]), 0, 255).astype(np.uint8)

        # Horizontal residual comb suppression via transposed 5-tap ELA + chroma cleanup.
        luma_t = _bt601_luma(notched).T
        m_comb_t = _spatial_comb_energy(luma_t)
        comb_alpha_t = np.clip((m_comb_t - np.float32(12.0)) / np.float32(48.0), 0.0, 1.0).astype(np.float32)
        comb_alpha_t = cv2.dilate(comb_alpha_t, np.ones((3, 1), np.uint8))
        out_t = _ela_deinterlace(notched.transpose(1, 0, 2), comb_alpha_t)
        notch_diff_t = np.abs(notched.astype(np.float32) - source.astype(np.float32)).max(axis=2).T
        chroma_w_t = np.clip(np.maximum(comb_alpha_t, notch_diff_t / np.float32(18.0)), 0.0, 1.0).astype(np.float32)
        out_t = _chroma_comb_cleanup(out_t, chroma_w_t)
        output = out_t.transpose(1, 0, 2).copy()

        changed = int(np.any(output != source, axis=2).sum())
        if not changed:
            return None, None
        report.update(
            policy='vertical-streak-notch-v1',
            classification_is_approximate=True,
            native_size=[width, height],
            notch_sigma_cycles_per_pixel=bandwidth,
            comb_ela_masked_pixels=int((comb_alpha_t > 0.05).sum()),
            chroma_cleanup_pixels=int((chroma_w_t > 0.05).sum()),
            changed_native_pixels=changed,
        )
        return output, report

    # Aperiodic vertical streak cleanup: column-median-offset removal + horizontal 5-tap ELA.
    cols = report.get('streak_columns') or []
    if not cols:
        return None, None
    rgb_f = source.astype(np.float32)
    kw = int(report.get('kernel_width', 9))
    med_rgb = median_filter(rgb_f, size=(1, kw, 1), mode='nearest')
    res_rgb = rgb_f - med_rgb
    luma_res = _bt601_luma(source) - _bt601_luma(np.clip(np.rint(med_rgb), 0, 255).astype(np.uint8))
    y0, y1 = int(height * 0.08), int(height * 0.92)

    work = rgb_f.copy()
    streak_mask = np.zeros((height, width), dtype=np.float32)
    for x in cols:
        offset_c = np.median(res_rgb[y0:y1, x, :], axis=0)
        luma_off = float(np.median(luma_res[y0:y1, x]))
        mag = abs(luma_off)
        if mag < 1e-3:
            continue
        sign = 1.0 if luma_off > 0.0 else -1.0
        aligned = luma_res[:, x] * sign
        support_y = np.clip((aligned - np.float32(2.0)) / np.float32(max(4.0, 0.55 * mag)), 0.0, 1.0)
        work[:, x, :] -= offset_c[None, :] * support_y[:, None]
        streak_mask[:, x] = np.maximum(streak_mask[:, x], support_y)

    work_u8 = np.clip(np.rint(work), 0, 255).astype(np.uint8)
    # Apply horizontal 5-tap ELA along streak columns and 1px horizontal neighbors to clean residual bars.
    ela_alpha = cv2.dilate(streak_mask, np.ones((1, 3), np.uint8))
    m_comb_t = _spatial_comb_energy(_bt601_luma(work_u8).T)
    comb_boost = np.clip((m_comb_t.T - np.float32(10.0)) / np.float32(40.0), 0.0, 1.0).astype(np.float32)
    ela_alpha = np.clip(np.maximum(ela_alpha * np.float32(0.55), ela_alpha * comb_boost), 0.0, 1.0).astype(np.float32)
    out_t = _ela_deinterlace(work_u8.transpose(1, 0, 2), ela_alpha.T)
    out_t = _chroma_comb_cleanup(out_t, np.clip(ela_alpha.T * np.float32(1.1), 0.0, 1.0))
    output = out_t.transpose(1, 0, 2).copy()

    changed = int(np.any(output != source, axis=2).sum())
    if not changed:
        return None, None
    report.update(
        policy='vertical-streak-aperiodic-v1',
        spacing_native_pixels=None,
        classification_is_approximate=True,
        native_size=[width, height],
        comb_ela_masked_pixels=int((ela_alpha > 0.05).sum()),
        changed_native_pixels=changed,
    )
    return output, report


def detect_vertical_moire(source: np.ndarray) -> dict | None:
    """Detect strong periodic vertical LCD/monitor-recapture moire stripes (0-FP 2D-FFT prominence gate)."""
    return _detect_axis_periodic_stripes(source, orientation='vertical')


def prepare_vertical_moire(source: np.ndarray) -> tuple[np.ndarray | None, dict | None]:
    """Suppress periodic vertical monitor-recapture moire via M2 Adaptive 2D-FFT Multi-Harmonic Wedge Notch."""
    report = detect_vertical_moire(source)
    if report is None:
        return None, None
    height, width = source.shape[:2]
    out = _apply_fft2d_wedge_notch_active(source, report, orientation='vertical')
    changed = int(np.any(out != source, axis=2).sum())
    if not changed:
        return None, None
    report.update(
        policy='vertical-moire-fft2d-wedge-v2',
        method='2d_fft_wedge_notch',
        classification_is_approximate=True,
        native_size=[width, height],
        changed_native_pixels=changed,
    )
    return out, report


def detect_periodic_lines(source: np.ndarray) -> dict | None:
    """Detect either periodic vertical LCD stripes or periodic horizontal scanlines for Step 2 pre-check."""
    v_rep = detect_vertical_moire(source)
    h_rep = _detect_axis_periodic_stripes(source, orientation='horizontal')
    if v_rep is None and h_rep is None:
        # Preserve fallback compatibility for narrow horizontal scanline signatures.
        h_fallback = detect_scanlines(source)
        if h_fallback is None:
            return None
        return {
            'filter_type': 'horizontal_scanlines',
            'orientation': 'horizontal',
            'filter_label': 'Periodic horizontal scanlines',
            'method_label': 'Adaptive 2D-FFT Wedge Notch',
            'badge_text': 'Periodic horizontal scanlines removed via Adaptive 2D-FFT Wedge Notch',
            'report': h_fallback,
        }
    if v_rep is not None and h_rep is not None:
        chosen_is_v = float(v_rep.get('peak_power', 0.0)) >= float(h_rep.get('peak_power', 0.0))
    else:
        chosen_is_v = v_rep is not None
    if chosen_is_v:
        return {
            'filter_type': 'vertical_moire',
            'orientation': 'vertical',
            'filter_label': 'Periodic vertical LCD stripes',
            'method_label': 'Adaptive 2D-FFT Wedge Notch',
            'badge_text': 'Periodic vertical LCD stripes removed via Adaptive 2D-FFT Wedge Notch',
            'report': v_rep,
        }
    return {
        'filter_type': 'horizontal_scanlines',
        'orientation': 'horizontal',
        'filter_label': 'Periodic horizontal scanlines',
        'method_label': 'Adaptive 2D-FFT Wedge Notch',
        'badge_text': 'Periodic horizontal scanlines removed via Adaptive 2D-FFT Wedge Notch',
        'report': h_rep,
    }


def prepare_periodic_lines(source: np.ndarray) -> tuple[np.ndarray | None, dict | None]:
    """Detect and remove periodic vertical LCD stripes or horizontal scanlines via M2 2D-FFT Wedge Notch."""
    det = detect_periodic_lines(source)
    if det is None:
        return None, None
    if det['filter_type'] == 'vertical_moire':
        out, rep = prepare_vertical_moire(source)
    else:
        out, rep = prepare_scanlines(source)
        if out is not None and rep is not None:
            out, comb_info = clean_residual_scanline_comb(out, source=source)
            rep = {**rep, **comb_info}
    if out is None or rep is None:
        return None, None
    return out, {**det, 'report': rep}
