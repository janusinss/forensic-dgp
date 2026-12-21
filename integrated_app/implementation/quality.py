"""Retained input-only restoration suggestion and native-scale noise estimation."""
from __future__ import annotations

import math

import cv2
import numpy as np

_IMMERKAER_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
NATIVE_Y_NOISE_THRESHOLD = 4.0
NATIVE_CHROMA_NOISE_THRESHOLD = 4.5


def native_ycrcb_noise_sigma(
    rgb: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Estimate native-resolution Immerkær MAD noise sigma on (Y, Cr, Cb) without upsampling.

    Args:
        rgb: Native uint8 (or float [0, 255]) RGB array of shape (H, W, 3).
        mask: Optional exclusion mask matching ``quality_signals`` (non-zero = excluded).

    Returns:
        Finite ``(sigma_y, sigma_cr, sigma_cb)`` tuple in 0..255 luma/chroma units.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return (0.0, 0.0, 0.0)
    height, width = arr.shape[:2]
    if min(height, width) < 8:
        return (0.0, 0.0, 0.0)

    if arr.dtype != np.uint8:
        arr_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    else:
        arr_u8 = arr
    ycrcb = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)

    if mask is None:
        support = np.ones((height, width), dtype=bool)
    else:
        excl = (np.asarray(mask) > 0).astype(np.uint8)
        if excl.shape[:2] != (height, width):
            return (0.0, 0.0, 0.0)
        support = cv2.erode(1 - excl, np.ones((7, 7), np.uint8)).astype(bool)

    support[:3] = False
    support[-3:] = False
    support[:, :3] = False
    support[:, -3:] = False
    if int(support.sum()) < 256:
        support = np.ones((height, width), dtype=bool)
        if min(height, width) > 8:
            support[:3] = False
            support[-3:] = False
            support[:, :3] = False
            support[:, -3:] = False

    sigmas: list[float] = []
    denom = 6.0 * 0.67448975
    for ch_idx in range(3):
        ch = ycrcb[..., ch_idx]
        low = cv2.GaussianBlur(ch, (7, 7), 1.5)
        grad = np.hypot(cv2.Sobel(low, cv2.CV_32F, 1, 0), cv2.Sobel(low, cv2.CV_32F, 0, 1))
        thresh = float(np.percentile(grad[support], 35))
        flat = support & (grad <= thresh)
        if not bool(flat.any()):
            flat = support
        resp = cv2.filter2D(ch, cv2.CV_32F, _IMMERKAER_KERNEL, borderType=cv2.BORDER_REPLICATE)
        val = float(np.median(np.abs(resp[flat])) / denom)
        sigmas.append(round(val, 3) if math.isfinite(val) and val >= 0.0 else 0.0)
    return (sigmas[0], sigmas[1], sigmas[2])


def compute_edge_ringing_index(
    rgb: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Measure non-monotonic edge halo overshoot & high-frequency radial energy (clean <0.35, USM >0.65)."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return 0.0
    h, w = arr.shape[:2]
    if min(h, w) < 16:
        return 0.0
    if arr.dtype == np.uint8:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        arr_f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if float(arr_f.max()) <= 1.5 and float(arr_f.min()) >= -0.05:
            arr_f = arr_f * np.float32(255.0)
        gray = (
            arr_f[..., 0] * np.float32(0.299)
            + arr_f[..., 1] * np.float32(0.587)
            + arr_f[..., 2] * np.float32(0.114)
        )

    if valid_mask is not None:
        vm = np.asarray(valid_mask)
        if vm.shape[:2] != (h, w):
            vm = cv2.resize(vm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        mask = vm > 0
    else:
        mask = np.ones((h, w), dtype=bool)
    mask[:3] = False
    mask[-3:] = False
    mask[:, :3] = False
    mask[:, -3:] = False
    if int(mask.sum()) < 256:
        mask = np.ones((h, w), dtype=bool)
        mask[:3] = False
        mask[-3:] = False
        mask[:, :3] = False
        mask[:, -3:] = False

    smooth = cv2.GaussianBlur(gray, (0, 0), 1.6)
    g_low = np.hypot(
        cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3),
    )
    grad = np.hypot(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )

    g_p90 = float(np.percentile(grad[mask], 90))
    if g_p90 >= 12.0:
        edge_band = mask & (grad >= g_p90)
    else:
        g_pos = grad[mask & (grad >= 12.0)]
        if g_pos.size < 16:
            return 0.0
        edge_band = mask & (grad >= float(np.percentile(g_pos, 50)))

    collar = (cv2.dilate(edge_band.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~edge_band) & mask
    if int(collar.sum()) < 16:
        return 0.0

    k5 = np.ones((5, 5), np.uint8)
    s_hi = cv2.dilate(smooth, k5)
    s_lo = cv2.erode(smooth, k5)
    overshoot = np.maximum(np.float32(0.0), gray - s_hi) + np.maximum(np.float32(0.0), s_lo - gray)
    base_step = max(8.0, float(np.median(g_low[edge_band])) / 4.0)
    ov_p90 = float(np.percentile(overshoot[collar], 90)) / base_step
    ov_p98 = float(np.percentile(overshoot[collar], 98)) / base_step
    ov_eff = 0.5 * ov_p90 + 0.5 * max(0.0, ov_p98 - 0.30)

    # High-frequency radial FFT ratio on valid region (masked pixels filled with valid mean).
    s = min(h, w, 256)
    if bool(mask.all()):
        gray_fft = gray
    else:
        fill_val = float(gray[mask].mean())
        gray_fft = np.where(mask, gray, np.float32(fill_val))
    g_sq = cv2.resize(gray_fft, (s, s), interpolation=cv2.INTER_AREA)
    win = np.outer(np.hanning(s).astype(np.float32), np.hanning(s).astype(np.float32))
    mag = np.abs(np.fft.fftshift(np.fft.fft2((g_sq - float(g_sq.mean())) * win))) ** 2
    yy, xx = np.mgrid[:s, :s]
    r = np.hypot(yy - s / 2.0, xx - s / 2.0) / float(s)
    hf_mask = (r >= 0.22) & (r <= 0.45)
    mf_mask = (r >= 0.05) & (r < 0.20)
    if bool(hf_mask.any()) and bool(mf_mask.any()):
        hf_energy = float(mag[hf_mask].mean())
        mf_energy = max(1e-6, float(mag[mf_mask].mean()))
        hf_ratio = float(math.sqrt(max(0.0, hf_energy / mf_energy)))
    else:
        hf_ratio = 0.0

    score = 0.50 * ov_eff + 1.50 * max(0.0, hf_ratio - 0.17)
    return round(score, 4) if math.isfinite(score) and score >= 0.0 else 0.0


def quality_signals(square_rgb, square_mask, native_rgb=None, exclude_mask=None):
    """Exact retained face_workflow.quality_signals math, without its Torch import."""
    rgb = cv2.resize(square_rgb, (256, 256), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(square_mask, (256, 256), interpolation=cv2.INTER_NEAREST)
    pad_bin = (mask > 0).astype(np.uint8)
    pad_support = cv2.erode(1 - pad_bin, np.ones((9, 9), np.uint8)).astype(bool)
    pad_support[:4] = False
    pad_support[-4:] = False
    pad_support[:, :4] = False
    pad_support[:, -4:] = False

    support = pad_support
    used_exclude_mask = False
    if exclude_mask is not None:
        excl = np.asarray(exclude_mask)
        if excl.ndim >= 2:
            if excl.ndim == 3:
                excl = excl[..., 0]
            if excl.shape[:2] != (256, 256):
                excl = cv2.resize(excl.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
            excl_bin = (excl > 0).astype(np.uint8)
            combined_invalid = np.clip(pad_bin | excl_bin, 0, 1).astype(np.uint8)
            excl_support = cv2.erode(1 - combined_invalid, np.ones((9, 9), np.uint8)).astype(bool)
            excl_support[:4] = False
            excl_support[-4:] = False
            excl_support[:, :4] = False
            excl_support[:, -4:] = False
            if int(excl_support.sum()) >= 256:
                support = excl_support
                used_exclude_mask = True

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    min_pixels = 256 if used_exclude_mask else 512
    enough = int(support.sum()) >= min_pixels
    if not enough:
        return {'blur_variance': None, 'noise_sigma_255': None, 'edge_ringing_index': None,
                'suggest_restoration': False,
                'reason': 'Too little visible area for the automatic quality signal; choose an override.',
                'visible_signal_pixels': int(support.sum()), 'blur_threshold': 24, 'noise_threshold': 8}
    smoothed = cv2.GaussianBlur(gray, (3, 3), .6)
    blur = float(cv2.Laplacian(smoothed, cv2.CV_32F)[support].var())
    low = cv2.GaussianBlur(gray, (7, 7), 1.5)
    gradient = np.hypot(cv2.Sobel(low, cv2.CV_32F, 1, 0), cv2.Sobel(low, cv2.CV_32F, 0, 1))
    flat = support & (gradient <= np.percentile(gradient[support], 35))
    response = cv2.filter2D(gray, cv2.CV_32F, _IMMERKAER_KERNEL)
    noise = float(np.median(np.abs(response[flat])) / (6 * .67448975))
    ringing = compute_edge_ringing_index(rgb, valid_mask=support)
    reasons = []
    if blur < 24:
        reasons.append('blur signal')
    if noise >= 8:
        reasons.append('noise signal')
    result = {'blur_variance': blur, 'noise_sigma_255': noise, 'edge_ringing_index': ringing,
              'suggest_restoration': bool(reasons),
              'reason': ', '.join(reasons) if reasons else 'Visible detail does not trigger restoration.',
              'visible_signal_pixels': int(support.sum()), 'blur_threshold': 24, 'noise_threshold': 8}
    if native_rgb is not None:
        native_excl = None
        if used_exclude_mask and exclude_mask is not None:
            ex_arr = np.asarray(exclude_mask)
            if ex_arr.ndim == 3:
                ex_arr = ex_arr[..., 0]
            if ex_arr.ndim == 2:
                nh, nw = np.asarray(native_rgb).shape[:2]
                if ex_arr.shape[:2] == (nh, nw) and nh != nw:
                    native_excl = (ex_arr > 0).astype(np.uint8)
                else:
                    from .runtime import unpad_mask_to_native

                    native_excl = unpad_mask_to_native(ex_arr, (nh, nw)).astype(np.uint8)
        sig_y, sig_cr, sig_cb = native_ycrcb_noise_sigma(native_rgb, mask=native_excl)
        gate_fired = (sig_y >= NATIVE_Y_NOISE_THRESHOLD) or (
            max(sig_cr, sig_cb) >= NATIVE_CHROMA_NOISE_THRESHOLD
        )
        if gate_fired and 'noise signal' not in reasons:
            reasons.append('noise signal')
            result['suggest_restoration'] = True
            result['reason'] = ', '.join(reasons)
        result['sigma_y_cr_cb'] = [sig_y, sig_cr, sig_cb]
        result['noise_sigma_native'] = round(max(sig_y, 0.85 * max(sig_cr, sig_cb)), 3)
        result['noise_gate_triggered'] = bool(gate_fired)
    return result

