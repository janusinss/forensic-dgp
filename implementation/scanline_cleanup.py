"""Conservative suppression of strongly periodic horizontal scanlines and spatial interlacing comb."""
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


def detect_scanlines(source):
    """Require a narrow vertical-frequency peak across several image strips."""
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
    return {'frequencies_cycles_per_pixel': centers, 'spacing_native_pixels': round(float(1 / frequency), 2),
            'peak_ratio': round(float(peak_ratio), 2), 'band_energy_fraction': round(float(concentration), 4),
            'directional_ratio': round(float(directional_ratio), 2), 'supporting_strips': support}


def prepare_scanlines(source):
    """Suppress the detected bands while retaining the source dimensions."""
    report = detect_scanlines(source)
    if report is None:
        return None, None
    height, width = source.shape[:2]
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
    changed = int(np.any(output != source, axis=2).sum())
    if not changed:
        return None, None
    report.update(policy='horizontal-scanline-notch-v1', classification_is_approximate=True,
                  native_size=[width, height], notch_sigma_cycles_per_pixel=bandwidth, changed_native_pixels=changed)
    return output, report


def _bt601_luma(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) to float32 BT.601 luma."""
    arr = rgb.astype(np.float32)
    return arr[..., 0] * np.float32(0.299) + arr[..., 1] * np.float32(0.587) + arr[..., 2] * np.float32(0.114)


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
    """Suppress residual scanline comb and chroma fringes with masked 5-tap ELA + YCbCr cleanup.

    Replaces unconditional isotropic Gaussian post-blurring after `prepare_scanlines`
    so sharp facial structure is preserved while residual comb edges and color
    fringes are suppressed.
    """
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
        # Guard against background height-chart ruler ticks at the crop edges when
        # the central face region is smooth/blurred with near-zero comb energy.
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


def _detect_aperiodic_vertical_streaks(source: np.ndarray) -> dict | None:
    """Detect aperiodic vertical column bars/streaks across multi-scale widths kw=(9, 21) with >=6x directional dominance."""
    height, width = source.shape[:2]
    if min(height, width) < 64:
        return None
    luma = _bt601_luma(source)

    y0, y1 = int(height * 0.08), int(height * 0.92)
    x0, x1 = int(width * 0.08), int(width * 0.92)
    if y1 - y0 < 32 or x1 - x0 < 32:
        return None

    face_x0, face_x1 = int(width * 0.15), int(width * 0.85)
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


def detect_vertical_streaks(source: np.ndarray) -> dict | None:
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

    return _detect_aperiodic_vertical_streaks(source)


def prepare_vertical_streaks(source: np.ndarray) -> tuple[np.ndarray | None, dict | None]:
    """Suppress detected periodic or aperiodic vertical streaks along columns with horizontal 5-tap ELA."""
    report = detect_vertical_streaks(source)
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
