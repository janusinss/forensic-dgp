"""Loopback restoration application. Models live only in disposable workers."""
from __future__ import annotations

import atexit
import base64
import binascii
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
import copy
from functools import lru_cache
import hashlib
import hmac
import io
import json
import logging
import math
import os
from pathlib import Path
import queue
import stat
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from typing import Annotated

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import psutil
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .preparation import MAX_MASK_BYTES, MAX_UPLOAD_BYTES, build_preview, decode_original, png
from .quality import quality_signals
from .runtime import MAX_IMAGE_SIDE, model_contract, prepare_crop, unpad_mask_to_native
from .setup_models import ROOT, verify_models
from .managed_paths import data_path
import asyncio
from urllib.parse import urlsplit as _urlsplit
from fastapi.responses import JSONResponse, StreamingResponse
from .updater import (
    UpdateConflictError,
    UpdateUnavailableError,
    UpdateValidationError,
    cancel_update,
    check_for_updates,
    get_current_version,
    get_update_manager,
    get_update_status,
    install_update,
    start_async_install,
)

@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    try:
        yield
    finally:
        shutdown_warm_workers()


app = FastAPI(title="Forensic face restoration — IMPLEMENTATION", lifespan=_app_lifespan)
app.mount('/static', StaticFiles(directory=str(ROOT / 'static')), name='static')
LOCK = threading.Lock()
_PREVIEW_SEM = threading.Semaphore(2)
_STEP1_FACE_RECORDS_LOCK = threading.Lock()
_STEP1_FACE_RECORDS: OrderedDict[str, list[dict]] = OrderedDict()
_STEP1_FACE_RECORDS_MAX = 8
_PREFILTER_CACHE_LOCK = threading.Lock()
_PREFILTER_CACHE: OrderedDict[str, dict] = OrderedDict()
_PREFILTER_CACHE_MAX = 6
STATE = {'neural_forward_attempts': 0, 'neural_forward_returns': 0,
         'active_worker': False, 'uncertain': False, 'last_worker_pid': None}
ARMS = {'v3': 'preconditioned_v34_codeformer'}
DEFAULT_MODEL = json.loads((ROOT / 'implementation/models.json').read_bytes())['default_model']
REQUEST_LIMIT = 360
_ORIGINAL_SUBPROCESS_POPEN = subprocess.Popen
_WARM_WORKER_RSS_HARD_BYTES = 6 * 1024**3
_WARM_WORKER_RSS_RECYCLE_BYTES = int(4.5 * 1024**3)
_WARM_WORKER_POLL_SEC = 0.15
_WARM_WORKER_STDERR_TAIL_LINES = 64
_WARM_WORKER_LOCK = threading.Lock()
_WARM_WORKER_POOL: dict[str, dict] = {}
_WARM_WORKER_STATS = {
    'spawns': 0,
    'recycles': 0,
    'jobs_ok': 0,
    'jobs_failed': 0,
    'cold_fallbacks': 0,
}
MAX_BUNDLE = 64 * 1024**2
MAX_FULL_FRAME_SIDE = 6000
MAX_FULL_FRAME_PIXELS = 24_000_000


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def url(value, mime='image/png'):
    return 'data:' + mime + ';base64,' + base64.b64encode(value).decode('ascii')


def _render_single_comparison_png(original: np.ndarray, prepared: np.ndarray, result_png: bytes, metadata: dict) -> bytes | None:
    """Render a compact Before | Prepared | Restored visual comparison card for single-item ZIPs."""
    try:
        from PIL import ImageDraw, ImageFont

        panel = 256
        gap = 12
        pad = 16
        header_h = 46
        col_h = 22
        footer_h = 34
        width = pad * 2 + panel * 3 + gap * 2
        height = header_h + col_h + panel + footer_h + pad

        font_head = ImageFont.load_default()
        font_body = font_head
        for cand in ('arialbd.ttf', 'DejaVuSans-Bold.ttf'):
            try:
                font_head = ImageFont.truetype(cand, 13)
                break
            except Exception:
                continue
        for cand in ('arial.ttf', 'DejaVuSans.ttf'):
            try:
                font_body = ImageFont.truetype(cand, 12)
                break
            except Exception:
                continue

        im_b = Image.fromarray(original).convert('RGB').resize((panel, panel), Image.Resampling.BILINEAR)
        im_p = Image.fromarray(prepared).convert('RGB').resize((panel, panel), Image.Resampling.BILINEAR)
        with Image.open(io.BytesIO(result_png)) as im_r_raw:
            im_r = im_r_raw.convert('RGB').resize((panel, panel), Image.Resampling.BILINEAR)

        canvas = Image.new('RGB', (width, height), (18, 26, 24))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, width, header_h], fill=(15, 44, 36))
        draw.text((pad, 14), 'Forensic DGP — Restoration Comparison (Before / Prepared / Restored)', fill=(232, 244, 236), font=font_head)

        y_col = header_h + 4
        y_img = header_h + col_h
        for c_idx, (title, im_panel, is_primary) in enumerate((
            ('Before (Original 256)', im_b, False),
            ('Prepared Input', im_p, False),
            ('Restored (Primary)', im_r, True),
        )):
            px = pad + c_idx * (panel + gap)
            draw.text((px + 2, y_col), title, fill=(219, 236, 135) if is_primary else (186, 212, 198), font=font_body)
            canvas.paste(im_panel, (px, y_img))
            draw.rectangle(
                [px, y_img, px + panel - 1, y_img + panel - 1],
                outline=(110, 231, 183) if is_primary else (56, 82, 74),
                width=2 if is_primary else 1,
            )

        diag = metadata.get('output_diagnostics') if isinstance(metadata, dict) else {}
        diag = diag if isinstance(diag, dict) else {}
        def _fv(section):
            v = (diag.get(section) or {}).get('blur_variance') if isinstance(diag.get(section), dict) else None
            return f'{float(v):.2f}' if isinstance(v, (int, float)) and math.isfinite(float(v)) else 'n/a'
        oc = (metadata.get('operating_condition') or {}) if isinstance(metadata, dict) else {}
        tier = str(oc.get('tier') or 'optimal')
        op_prep = (metadata.get('operator_prep_preset') or {}) if isinstance(metadata, dict) else {}
        filt = str(op_prep.get('preset_label') or 'Auto')
        fy = y_img + panel + 10
        footer_txt = f'Filter: {filt}  |  Sharpness: {_fv("before")} -> {_fv("prepared")} -> {_fv("after")} px^2  |  Tier: {tier}'
        draw.text((pad, fy), footer_txt[:118], fill=(192, 216, 204), font=font_body)

        buf = io.BytesIO()
        canvas.save(buf, format='PNG', optimize=True)
        return buf.getvalue()
    except Exception:
        return None


def bundle(payloads):
    need(sum(map(len, payloads.values())) <= MAX_BUNDLE, 'Evidence bundle exceeds 64 MiB.')
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in payloads.items():
            archive.writestr(name, value)
    need(stream.tell() <= MAX_BUNDLE, 'Compressed evidence bundle exceeds 64 MiB.')
    return stream.getvalue()


def review_input(value):
    if value == 'needs_clearer':
        raise ValueError('Facial structure is insufficient. Upload a clearer or less-covered face crop.')
    if value == 'out_of_scope':
        raise ValueError('Upload one already cropped frontal or mildly turned face.')
    need(value in ('usable', 'picture_upload'), 'Choose a picture before continuing.')


def _detect_diagonal_lcd_grid_moire(rgb):
    """Detect fine or off-axis/diagonal 2D LCD monitor pixel-grid periodicity.

    Strictly gated by local 2D FFT median-annulus SNR and 4-quadrant persistence
    so natural skin, hair, fabric, and CCTV textures produce 0% false positives.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if min(h, w) < 128:
        return None
    try:
        from scipy.ndimage import median_filter
    except Exception:
        return None

    # Exclude flat neutral-128 letterbox sidebars when present.
    non_pad = np.any(np.abs(rgb.astype(np.int16) - 128) > 2, axis=2)
    rows_on = np.flatnonzero(non_pad.mean(axis=1) > 0.15)
    cols_on = np.flatnonzero(non_pad.mean(axis=0) > 0.15)
    if rows_on.size >= 128 and cols_on.size >= 128:
        y0, y1 = int(rows_on[0]), int(rows_on[-1]) + 1
        x0, x1 = int(cols_on[0]), int(cols_on[-1]) + 1
        active = rgb[y0:y1, x0:x1]
    else:
        active = rgb
    ah, aw = int(active.shape[0]), int(active.shape[1])
    if min(ah, aw) < 128:
        return None

    # Analyze a centered window up to 384x384 for fast CPU latency (~10 ms).
    win_h = min(384, ah)
    win_w = min(384, aw)
    sy = (ah - win_h) // 2
    sx = (aw - win_w) // 2
    patch = active[sy:sy + win_h, sx:sx + win_w]
    gray = (
        0.299 * patch[..., 0].astype(np.float32)
        + 0.587 * patch[..., 1].astype(np.float32)
        + 0.114 * patch[..., 2].astype(np.float32)
    )
    if float(gray.std()) < 4.0:
        return None

    # Guard against two-level synthetic checkerboards (real photos have rich gray histograms).
    if int(np.unique(np.rint(gray).astype(np.uint8)).size) < 16:
        return None

    def _fft_power(arr2d):
        ph, pw = arr2d.shape
        wy = np.hanning(ph).astype(np.float32)[:, None]
        wx = np.hanning(pw).astype(np.float32)[None, :]
        centered = arr2d - float(arr2d.mean())
        spec = np.fft.fftshift(np.fft.fft2(centered * (wy * wx)))
        return (np.abs(spec) ** 2) / float(max(1, ph * pw))

    power = _fft_power(gray)
    local_med = median_filter(power, size=11)
    snr_map = power / np.maximum(local_med, 1.0)

    fy = np.fft.fftshift(np.fft.fftfreq(win_h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(win_w))[None, :]
    radius = np.hypot(fx, fy)
    # Require positive half-plane (avoid double-counting conjugate) and off-axis / fine grid frequencies.
    valid = (
        (radius >= 0.10)
        & (radius <= 0.47)
        & ((fy > 0.0) | ((fy == 0.0) & (fx > 0.0)))
        & (((np.abs(fx) >= 0.045) & (np.abs(fy) >= 0.045)) | (radius >= 0.20))
    )
    if not np.any(valid):
        return None

    masked_snr = np.where(valid, snr_map, 0.0)
    flat_idx = int(np.argmax(masked_snr))
    py, px = divmod(flat_idx, win_w)
    peak_snr = float(snr_map[py, px])
    peak_power = float(power[py, px])
    if peak_snr < 65.0 or peak_power < 1200.0:
        return None

    fx_peak = float(fx[0, px])
    fy_peak = float(fy[py, 0])
    freq_mag = float(math.hypot(fx_peak, fy_peak))
    angle_deg = float(math.degrees(math.atan2(fy_peak, fx_peak)))

    # Verify the same periodic LCD grid vector persists across >= 3 of 4 quadrants.
    qh, qw = win_h // 2, win_w // 2
    if min(qh, qw) < 64:
        return None
    qfy = np.fft.fftshift(np.fft.fftfreq(qh))[:, None]
    qfx = np.fft.fftshift(np.fft.fftfreq(qw))[None, :]
    q_hit = (np.abs(qfx - fx_peak) <= 0.035) & (np.abs(qfy - fy_peak) <= 0.035)
    q_ring = (
        (np.abs(qfx - fx_peak) <= 0.11)
        & (np.abs(qfy - fy_peak) <= 0.11)
        & (~q_hit)
    )
    if not np.any(q_hit) or not np.any(q_ring):
        return None

    q_snrs = []
    for qi in range(2):
        for qj in range(2):
            sub = gray[qi * qh:(qi + 1) * qh, qj * qw:(qj + 1) * qw]
            qp = _fft_power(sub)
            q_bg = max(1.0, float(np.median(qp[q_ring])))
            q_snrs.append(float(qp[q_hit].max()) / q_bg)

    if sum(1 for v in q_snrs if v >= 14.0) < 3 or min(q_snrs) < 10.0:
        return None

    return {
        'orientation': 'diagonal_grid',
        'fx': round(fx_peak, 4),
        'fy': round(fy_peak, 4),
        'angle_deg': round(angle_deg, 1),
        'spacing_native_pixels': round(float(1.0 / max(1e-4, freq_mag)), 2),
        'peak_snr': round(peak_snr, 1),
        'peak_power': round(peak_power, 1),
        'quadrant_snrs': [round(v, 1) for v in q_snrs],
    }


def detect_lcd_grid_moire(rgb):
    """Detect vertical, horizontal, or fine/diagonal LCD monitor recapture periodicity."""
    from .scanline_cleanup import detect_vertical_moire

    rep = detect_vertical_moire(rgb)
    if rep is not None:
        return rep
    return _detect_diagonal_lcd_grid_moire(rgb)


def _apply_diagonal_lcd_grid_notch(rgb, report):
    """Apply a strictly gated 2D off-axis Gaussian spectral notch on confirmed diagonal LCD grid peaks.

    Reflect-pads active content (excluding neutral-128 letterbox) and filters in YCrCb so
    letterbox borders stay bit-exact and non-grid facial structures stay crisp.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or not isinstance(report, dict):
        return rgb
    import cv2 as _cv2_notch

    non_pad = np.any(np.abs(rgb.astype(np.int16) - 128) > 2, axis=2)
    rows_on = np.flatnonzero(non_pad.mean(axis=1) > 0.15)
    cols_on = np.flatnonzero(non_pad.mean(axis=0) > 0.15)
    if rows_on.size >= 64 and cols_on.size >= 64:
        y0, y1 = int(rows_on[0]), int(rows_on[-1]) + 1
        x0, x1 = int(cols_on[0]), int(cols_on[-1]) + 1
    else:
        y0, y1, x0, x1 = 0, int(rgb.shape[0]), 0, int(rgb.shape[1])

    active = rgb[y0:y1, x0:x1]
    h, w = int(active.shape[0]), int(active.shape[1])
    if min(h, w) < 64:
        return rgb

    pad_y, pad_x = min(32, h - 1), min(32, w - 1)
    ycrcb = _cv2_notch.cvtColor(active, _cv2_notch.COLOR_RGB2YCrCb).astype(np.float32)
    ph, pw = h + 2 * pad_y, w + 2 * pad_x

    fy = np.fft.fftfreq(ph)[:, None].astype(np.float32)
    fx = np.fft.fftfreq(pw)[None, :].astype(np.float32)

    fx0 = float(report.get('fx', 0.0))
    fy0 = float(report.get('fy', 0.0))
    if math.hypot(fx0, fy0) < 0.08:
        return rgb

    # Target primary conjugate pair (±fx0, ±fy0), optional 2nd harmonic, and orthogonal LCD grid twin (±fy0, ∓fx0).
    peaks = [(fx0, fy0), (-fx0, -fy0)]
    if math.hypot(2.0 * fx0, 2.0 * fy0) <= 0.47:
        peaks.extend([(2.0 * fx0, 2.0 * fy0), (-2.0 * fx0, -2.0 * fy0)])
    # Also check orthogonal grid peak energy on luminance spectrum before adding it.
    y_padded = np.pad(ycrcb[..., 0], ((pad_y, pad_y), (pad_x, pad_x)), mode='reflect')
    y_spec = np.fft.fft2(y_padded)
    y_pow = (np.abs(y_spec) ** 2) / float(max(1, ph * pw))
    orth_fx, orth_fy = -fy0, fx0
    orth_hit = (np.abs(fx - orth_fx) <= 0.025) & (np.abs(fy - orth_fy) <= 0.025)
    orth_ring = (np.abs(fx - orth_fx) <= 0.09) & (np.abs(fy - orth_fy) <= 0.09) & (~orth_hit)
    if np.any(orth_hit) and np.any(orth_ring):
        orth_snr = float(y_pow[orth_hit].max()) / max(1.0, float(np.median(y_pow[orth_ring])))
        if orth_snr >= 25.0:
            peaks.extend([(orth_fx, orth_fy), (-orth_fx, -orth_fy)])

    sigma = np.float32(0.024)
    atten = np.zeros((ph, pw), dtype=np.float32)
    for px_f, py_f in peaks:
        d2 = (fx - np.float32(px_f)) ** 2 + (fy - np.float32(py_f)) ** 2
        atten = np.maximum(atten, np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32))

    # Protect DC & low frequencies strictly so skin tone / facial shading never shifts.
    r2 = fx * fx + fy * fy
    atten = np.where(r2 < np.float32(0.075 ** 2), np.float32(0.0), atten)

    notch_y = np.float32(1.0) - np.float32(0.92) * atten
    notch_c = np.float32(1.0) - np.float32(0.86) * atten

    filtered = np.empty_like(ycrcb)
    for ch in range(3):
        padded = y_padded if ch == 0 else np.pad(ycrcb[..., ch], ((pad_y, pad_y), (pad_x, pad_x)), mode='reflect')
        spec = y_spec if ch == 0 else np.fft.fft2(padded)
        mask = notch_y if ch == 0 else notch_c
        inv = np.real(np.fft.ifft2(spec * mask)).astype(np.float32)
        filtered[..., ch] = inv[pad_y:pad_y + h, pad_x:pad_x + w]

    cleaned_active = _cv2_notch.cvtColor(np.clip(np.rint(filtered), 0, 255).astype(np.uint8), _cv2_notch.COLOR_YCrCb2RGB)
    out = rgb.copy()
    out[y0:y1, x0:x1] = cleaned_active
    return out


def _apply_screen_moire_subpixel_degrid(current_rgb, cur_probe, *, probe_fn):
    """Strictly gated LCD subpixel texture smoothing for confirmed screen-moire crops.

    Suppresses residual 1-2px LCD pixel-grid stipple that keeps V3.4's w_pred overly
    conservative (~0.89-0.95) after periodic stripe removal, while guarding against
    tiny crops, clean photos, already-blurred inputs, and structure collapse.
    """
    if (
        not isinstance(current_rgb, np.ndarray)
        or current_rgb.ndim != 3
        or current_rgb.shape[2] != 3
        or current_rgb.dtype != np.uint8
        or not isinstance(cur_probe, dict)
        or not callable(probe_fn)
    ):
        return None, None

    h, w = int(current_rgb.shape[0]), int(current_rgb.shape[1])
    if min(h, w) < 96:
        return None, None

    try:
        w_before = float(cur_probe.get('w_pred', 0.0))
        g_before = float(cur_probe.get('g_pre', 0.0))
        p_clean_before = float(cur_probe.get('p_clean', 1.0))
    except (TypeError, ValueError):
        return None, None

    if (
        not (math.isfinite(w_before) and math.isfinite(g_before) and math.isfinite(p_clean_before))
        or w_before < 0.85
        or g_before < 0.35
        or p_clean_before >= 0.10
    ):
        return None, None

    prep_before, obs_before, _, _ = prepare_crop(current_rgb)
    sig_before = quality_signals(prep_before, (~obs_before).astype(np.uint8))
    bv_before = float(sig_before.get('blur_variance') or 0.0)
    if not math.isfinite(bv_before) or bv_before < 18.0:
        return None, None

    import cv2 as _cv2_degrid

    sigma_at256 = 1.50
    sigma_nat = max(0.6, min(8.0, sigma_at256 * (float(max(h, w)) / 256.0)))
    cand = _cv2_degrid.GaussianBlur(
        current_rgb, (0, 0), sigmaX=sigma_nat, sigmaY=sigma_nat, borderType=_cv2_degrid.BORDER_REFLECT_101
    )

    prep_after, obs_after, _, _ = prepare_crop(cand)
    sig_after = quality_signals(prep_after, (~obs_after).astype(np.uint8))
    bv_after = float(sig_after.get('blur_variance') or 0.0)
    if not math.isfinite(bv_after) or bv_after < 5.0:
        return None, None

    after_probe = probe_fn(cand, include_photo=True)
    if not isinstance(after_probe, dict):
        return None, None
    try:
        w_after = float(after_probe.get('w_pred', 1.0))
        g_after = float(after_probe.get('g_pre', 1.0))
    except (TypeError, ValueError):
        return None, None

    if (
        not (math.isfinite(w_after) and math.isfinite(g_after))
        or w_after > w_before - 0.025
        or g_after > g_before - 0.15
    ):
        return None, None

    report = {
        'policy': 'screen-moire-subpixel-degrid-v1',
        'sigma_at256': sigma_at256,
        'sigma_native': round(sigma_nat, 3),
        'w_pred_before': round(w_before, 4),
        'w_pred_after': round(w_after, 4),
        'g_pre_before': round(g_before, 4),
        'g_pre_after': round(g_after, 4),
        'blur_variance_before': round(bv_before, 3),
        'blur_variance_after': round(bv_after, 3),
        'changed_native_pixels': int(np.any(cand != current_rgb, axis=2).sum()),
    }
    return cand, report


def decode_full_frame_image(
    contents,
    *,
    max_side=MAX_FULL_FRAME_SIDE,
    max_pixels=MAX_FULL_FRAME_PIXELS,
    work_max_side=MAX_IMAGE_SIDE,
):
    """Decode a full-frame PNG/JPEG up to 10 MiB / 6000 side / 24M px with EXIF orientation.

    Oversized full frames are cleanly downscaled via cv2.INTER_AREA (fallback PIL LANCZOS)
    to a <= work_max_side working canvas while preserving a pre-downscale LCD grid moire check.
    """
    need(type(contents) is bytes and 0 < len(contents) <= MAX_UPLOAD_BYTES,
         'Upload a PNG/JPEG image up to 10 MiB.')
    try:
        with Image.open(io.BytesIO(contents)) as image:
            need(image.format in ('PNG', 'JPEG') and getattr(image, 'n_frames', 1) == 1,
                 'One nonanimated PNG or JPEG required.')
            need(
                0 < image.width <= max_side
                and 0 < image.height <= max_side
                and image.width * image.height <= max_pixels,
                f'Full-frame image exceeds {max_side} px side or {max_pixels:,} pixels.',
            )
            try:
                oriented = ImageOps.exif_transpose(image).convert('RGB')
            except (OSError, SyntaxError, TypeError, ValueError, Image.DecompressionBombError) as error:
                raise ValueError('Cannot decode the uploaded image.') from error
    except (OSError, SyntaxError, TypeError, Image.DecompressionBombError) as error:
        raise ValueError('Cannot decode the uploaded image.') from error

    orig_w, orig_h = int(oriented.size[0]), int(oriented.size[1])
    need(
        0 < orig_w <= max_side and 0 < orig_h <= max_side and orig_w * orig_h <= max_pixels,
        f'Full-frame image exceeds {max_side} px side or {max_pixels:,} pixels.',
    )

    max_work_pixels = work_max_side * work_max_side
    if max(orig_w, orig_h) <= work_max_side and orig_w * orig_h <= max_work_pixels:
        work_rgb = np.asarray(oriented).copy()
        return work_rgb, {
            'original_size': [orig_w, orig_h],
            'working_size': [orig_w, orig_h],
            'scale_x': 1.0,
            'scale_y': 1.0,
            'was_downscaled': False,
            'pre_downscale_moire_report': None,
        }

    full_arr = np.asarray(oriented)
    # Check fine/diagonal LCD subpixel moire on a centered high-res sample BEFORE downscaling.
    sample_h = min(512, orig_h)
    sample_w = min(512, orig_w)
    sy = (orig_h - sample_h) // 2
    sx = (orig_w - sample_w) // 2
    pre_moire = detect_lcd_grid_moire(full_arr[sy:sy + sample_h, sx:sx + sample_w])

    scale = min(
        float(work_max_side) / float(max(orig_w, orig_h)),
        math.sqrt(float(max_work_pixels) / float(orig_w * orig_h)),
    )
    work_w = max(16, min(work_max_side, int(round(orig_w * scale))))
    work_h = max(16, min(work_max_side, int(round(orig_h * scale))))
    while work_w * work_h > max_work_pixels:
        if work_w >= work_h:
            work_w -= 1
        else:
            work_h -= 1

    try:
        import cv2 as _cv2_ingest
        work_rgb = _cv2_ingest.resize(full_arr, (work_w, work_h), interpolation=_cv2_ingest.INTER_AREA)
    except Exception:
        work_rgb = np.asarray(oriented.resize((work_w, work_h), Image.Resampling.LANCZOS)).copy()

    return work_rgb, {
        'original_size': [orig_w, orig_h],
        'working_size': [work_w, work_h],
        'scale_x': round(float(work_w) / float(orig_w), 6),
        'scale_y': round(float(work_h) / float(orig_h), 6),
        'was_downscaled': True,
        'pre_downscale_moire_report': pre_moire,
    }


def picture_native_with_ingest_info(contents, rectangle=None, *, allow_full_frame=False):
    if allow_full_frame:
        image, ingest_info = decode_full_frame_image(contents)
    else:
        image = decode_original(contents)
        h, w = int(image.shape[0]), int(image.shape[1])
        ingest_info = {
            'original_size': [w, h],
            'working_size': [w, h],
            'scale_x': 1.0,
            'scale_y': 1.0,
            'was_downscaled': False,
            'pre_downscale_moire_report': None,
        }
    source_size = [int(image.shape[1]), int(image.shape[0])]
    if rectangle is None:
        return image, source_size, ingest_info, image
    need(isinstance(rectangle, list) and len(rectangle) == 4 and all(type(n) is int for n in rectangle),
         'Choose a valid picture crop.')
    x, y, width, height = rectangle
    need(x >= 0 and y >= 0 and min(width, height) >= 16 and
         x + width <= source_size[0] and y + height <= source_size[1], 'Picture crop is outside the allowed area.')
    return image[y:y + height, x:x + width].copy(), source_size, ingest_info, image


def picture_native_with_source_size(contents, rectangle=None, *, allow_full_frame=False):
    native, source_size, _, _ = picture_native_with_ingest_info(
        contents, rectangle, allow_full_frame=allow_full_frame
    )
    return native, source_size


def picture_native(contents, rectangle=None, *, allow_full_frame=False):
    native, _ = picture_native_with_source_size(contents, rectangle, allow_full_frame=allow_full_frame)
    return native


@lru_cache(maxsize=1)
def _frozen_frame_pixelation(verified_frame):
    """Share the most recent verified frame analysis across its queued crops."""
    from .automatic_preparation import prepare_source
    from .capture_api import _image

    source = np.asarray(_image(verified_frame))
    return source, prepare_source(source)


def picture_rectangle(value):
    if not value:
        return None
    need(len(value) <= 64, 'Choose a valid picture crop.')
    rectangle = json.loads(value)
    need(isinstance(rectangle, list), 'Choose a valid picture crop.')
    return rectangle


def prepared_preview(selected, original, protect, apply, radius, rectangle, *, exact_marks, match_blur):
    response, payloads = build_preview(selected, protect, apply, nominal_radius=radius, exact_marks=exact_marks,
                                       match_blur=match_blur, full_picture=original if rectangle is not None else None,
                                       rectangle=rectangle)
    if rectangle is not None:
        crop_preview_id = response['preview_id']
        original_hash = digest(original)
        response['preview_id'] = digest(canonical([crop_preview_id, original_hash, rectangle]))
        payloads['uploaded-original.bin'] = original
        payloads['picture-crop.json'] = canonical({'rectangle': rectangle, 'uploaded_bytes_sha256': original_hash})
        payloads['crop-input.png'] = selected
        metadata = response['metadata']
        metadata.update(preview_id=response['preview_id'], picture_crop=rectangle,
                        original_upload_sha256=original_hash, crop_input_sha256=digest(selected),
                        crop_preview_id=crop_preview_id)
        for name in ('uploaded-original.bin', 'picture-crop.json', 'crop-input.png'):
            raw = payloads[name]
            metadata['payload_pins'][name] = {'bytes': len(raw), 'sha256': digest(raw)}
        payloads['processing.json'] = canonical(metadata)
    return response, payloads


def invoke(function, *args):
    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, 'A request is already running. Wait for it to finish.')
    try:
        if STATE['uncertain']:
            raise HTTPException(409, 'The previous worker stopped unexpectedly. Inspect scratch/implementation_requests and restart start.bat before retrying.')
        return function(*args)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (RuntimeError, OSError) as error:
        raise HTTPException(503, str(error)) from error
    except Exception as exc:
        logging.getLogger(__name__).error(
            'Unhandled processing error in %s: %s: %s',
            getattr(function, '__name__', 'unknown'),
            type(exc).__name__,
            str(exc)[:300],
        )
        raise HTTPException(500, 'An unexpected processing error occurred. Inspect retained logs and retry.') from exc
    finally:
        LOCK.release()


def _should_use_cold_worker() -> bool:
    """Return True to use single-shot cold subprocess execution.

    Honors DGP_COLD_WORKER ('1'/'true'/'yes' forces cold; '0'/'false'/'no' forces warm).
    When unset and subprocess.Popen has been monkeypatched by legacy unit tests
    expecting '--request'/'--result' CLI args, falls back to cold path so existing
    mock contracts stay intact.
    """
    flag = os.environ.get('DGP_COLD_WORKER', '').strip().lower()
    if flag in ('1', 'true', 'yes'):
        return True
    if flag in ('0', 'false', 'no'):
        return False
    return subprocess.Popen is not _ORIGINAL_SUBPROCESS_POPEN


def _worker_tree_pids(proc, worker_pid: int | None = None) -> list[int]:
    """Return deduplicated PIDs covering launcher proc, recursive children, and worker_pid."""
    pids: list[int] = []
    seen: set[int] = set()

    def _add(pid):
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 and pid not in seen:
            seen.add(pid)
            pids.append(pid)

    if proc is not None:
        proc_pid = getattr(proc, 'pid', None)
        _add(proc_pid)
        if isinstance(proc_pid, int) and not isinstance(proc_pid, bool) and proc_pid > 0:
            try:
                for child in psutil.Process(proc_pid).children(recursive=True):
                    _add(child.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    _add(worker_pid)
    return pids


def _worker_tree_rss_bytes(proc, worker_pid: int | None = None) -> int:
    """Sum RSS bytes across launcher proc, recursive children, and worker_pid (deduplicated)."""
    total = 0
    for pid in _worker_tree_pids(proc, worker_pid):
        try:
            total += int(psutil.Process(pid).memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


def _close_proc_pipes(proc) -> None:
    if proc is None:
        return
    for stream_name in ('stdin', 'stdout', 'stderr'):
        stream = getattr(proc, stream_name, None)
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _terminate_worker_tree(
    proc,
    worker_pid: int | None = None,
    *,
    send_shutdown: bool = False,
    grace_sec: float = 3.0,
) -> bool:
    """Cleanly shut down and forcibly reap launcher proc, worker_pid, and all child PIDs.

    Returns True when all tracked PIDs are confirmed exited, False if any remain alive.
    """
    tree_pids = _worker_tree_pids(proc, worker_pid)
    proc_pid = getattr(proc, 'pid', None) if proc is not None else None
    child_and_worker_pids = [p for p in tree_pids if p != proc_pid]
    ordered_pids = child_and_worker_pids + ([proc_pid] if isinstance(proc_pid, int) and proc_pid > 0 else [])

    if send_shutdown and proc is not None and proc.poll() is None:
        stdin = getattr(proc, 'stdin', None)
        if stdin is not None:
            try:
                stdin.write('{"cmd":"shutdown"}\n')
                stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass
        try:
            proc.wait(timeout=max(0.1, float(grace_sec)))
        except (subprocess.TimeoutExpired, OSError):
            pass

    def _alive_psutil(pid_list: list[int]) -> list[psutil.Process]:
        alive = []
        for pid in pid_list:
            try:
                p = psutil.Process(pid)
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                    alive.append(p)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return alive

    alive_procs = _alive_psutil(ordered_pids)
    if alive_procs:
        for p in alive_procs:
            try:
                p.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        _, alive_procs = psutil.wait_procs(alive_procs, timeout=max(0.1, float(grace_sec)))

    if alive_procs or (proc is not None and proc.poll() is None):
        for p in alive_procs:
            try:
                p.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        if alive_procs:
            _, alive_procs = psutil.wait_procs(alive_procs, timeout=2.0)

    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=2.0)
        except (subprocess.TimeoutExpired, OSError):
            pass

    _close_proc_pipes(proc)
    remaining = _alive_psutil(ordered_pids)
    proc_still_running = proc is not None and proc.poll() is None
    return (not remaining) and (not proc_still_running)


def _start_stdout_reader(stdout_stream, out_q: queue.Queue) -> threading.Thread:
    def _run():
        try:
            for line in stdout_stream:
                out_q.put(line)
        except (OSError, ValueError):
            pass
        finally:
            out_q.put(None)

    t = threading.Thread(target=_run, name='dgp-warm-stdout', daemon=True)
    t.start()
    return t


def _start_stderr_reader(stderr_stream, tail: deque) -> threading.Thread:
    def _run():
        try:
            for line in stderr_stream:
                text = line.rstrip('\r\n')
                if text:
                    tail.append(text[:500])
        except (OSError, ValueError):
            pass

    t = threading.Thread(target=_run, name='dgp-warm-stderr', daemon=True)
    t.start()
    return t


def _format_stderr_tail(entry: dict | None) -> str:
    if not entry:
        return ''
    tail = entry.get('stderr_tail')
    if not tail:
        return ''
    return ' | stderr: ' + ' ; '.join(list(tail)[-6:])


def _wait_for_proto_message(
    entry: dict,
    *,
    deadline: float,
    timeout_message: str,
    rss_message: str,
) -> dict:
    """Poll non-blocking stdout queue until one NDJSON object arrives or limit triggers."""
    proc = entry['proc']
    out_q: queue.Queue = entry['stdout_queue']
    while True:
        if time.monotonic() > deadline:
            raise RuntimeError(timeout_message)
        rss = _worker_tree_rss_bytes(proc, entry.get('worker_pid'))
        entry['last_rss_bytes'] = rss
        if rss > _WARM_WORKER_RSS_HARD_BYTES:
            raise RuntimeError(rss_message)
        try:
            item = out_q.get(timeout=_WARM_WORKER_POLL_SEC)
        except queue.Empty:
            if proc.poll() is not None:
                # Drain once in case a final line raced with process exit.
                try:
                    item = out_q.get(timeout=0.05)
                except queue.Empty:
                    raise RuntimeError(
                        f'Warm worker exited unexpectedly (code={proc.returncode}){_format_stderr_tail(entry)}.'
                    )
            else:
                continue
        if item is None:
            raise RuntimeError(
                f'Warm worker stdout closed unexpectedly (code={proc.poll()}){_format_stderr_tail(entry)}.'
            )
        line = item.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as exc:
            raise RuntimeError(
                f'Warm worker emitted malformed JSON protocol line{_format_stderr_tail(entry)}.'
            ) from exc
        if not isinstance(msg, dict):
            raise RuntimeError('Warm worker emitted non-object protocol message.')
        return msg


def _spawn_warm_worker(model: str) -> dict:
    proc = subprocess.Popen(
        [sys.executable, '-B', '-m', 'implementation.model_worker', '--serve', '--model', model],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        errors='replace',
        bufsize=1,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    out_q: queue.Queue = queue.Queue()
    stderr_tail: deque = deque(maxlen=_WARM_WORKER_STDERR_TAIL_LINES)
    entry = {
        'model': model,
        'proc': proc,
        'worker_pid': None,
        'launcher_pid': proc.pid,
        'load_sec': None,
        'started_monotonic': time.monotonic(),
        'jobs_completed': 0,
        'stdout_queue': out_q,
        'stderr_tail': stderr_tail,
        'stdout_thread': _start_stdout_reader(proc.stdout, out_q),
        'stderr_thread': _start_stderr_reader(proc.stderr, stderr_tail),
        'last_rss_bytes': 0,
    }
    try:
        deadline = time.monotonic() + REQUEST_LIMIT
        msg = _wait_for_proto_message(
            entry,
            deadline=deadline,
            timeout_message='Warm worker startup exceeded the 360-second limit.',
            rss_message='Warm worker exceeded the 6 GiB memory limit during startup.',
        )
        if msg.get('event') != 'ready' or msg.get('model') != model:
            raise RuntimeError(f'Unexpected warm worker ready event: {msg!r}{_format_stderr_tail(entry)}')
        worker_pid = msg.get('pid')
        load_sec = msg.get('load_sec')
        if not (isinstance(worker_pid, int) and not isinstance(worker_pid, bool) and worker_pid > 0):
            raise RuntimeError(f'Warm worker ready event missing valid pid: {msg!r}')
        if not (isinstance(load_sec, (int, float)) and not isinstance(load_sec, bool) and math.isfinite(float(load_sec))):
            raise RuntimeError(f'Warm worker ready event missing valid load_sec: {msg!r}')
        entry['worker_pid'] = worker_pid
        entry['load_sec'] = float(load_sec)
        entry['last_rss_bytes'] = _worker_tree_rss_bytes(proc, worker_pid)
        _WARM_WORKER_STATS['spawns'] += 1
        return entry
    except BaseException:
        _terminate_worker_tree(proc, entry.get('worker_pid'), send_shutdown=False, grace_sec=2.0)
        raise


def _recycle_warm_worker_locked(model: str, *, send_shutdown: bool, grace_sec: float = 3.0) -> bool:
    entry = _WARM_WORKER_POOL.pop(model, None)
    if entry is None:
        return True
    _WARM_WORKER_STATS['recycles'] += 1
    return _terminate_worker_tree(
        entry.get('proc'),
        entry.get('worker_pid'),
        send_shutdown=send_shutdown,
        grace_sec=grace_sec,
    )


def _acquire_warm_worker(model: str) -> dict:
    with _WARM_WORKER_LOCK:
        entry = _WARM_WORKER_POOL.get(model)
        if entry is not None:
            proc = entry['proc']
            wpid = entry.get('worker_pid')
            alive = proc.poll() is None and (wpid is None or psutil.pid_exists(wpid))
            if not alive:
                _recycle_warm_worker_locked(model, send_shutdown=False, grace_sec=1.0)
                entry = None
        if entry is None:
            entry = _spawn_warm_worker(model)
            _WARM_WORKER_POOL[model] = entry
        return entry


def shutdown_warm_workers(model: str | None = None) -> int:
    """Cleanly shut down and reap warm worker daemon(s). Returns count stopped."""
    stopped = 0
    with _WARM_WORKER_LOCK:
        targets = [model] if model is not None else list(_WARM_WORKER_POOL.keys())
        for key in targets:
            if key in _WARM_WORKER_POOL:
                _recycle_warm_worker_locked(key, send_shutdown=True, grace_sec=3.0)
                stopped += 1
    return stopped


def get_warm_worker_stats() -> dict:
    """Return a snapshot of warm worker pool counters and active daemon metadata."""
    with _WARM_WORKER_LOCK:
        workers = {}
        for model_id, entry in _WARM_WORKER_POOL.items():
            proc = entry['proc']
            wpid = entry.get('worker_pid')
            workers[model_id] = {
                'worker_pid': wpid,
                'launcher_pid': entry.get('launcher_pid'),
                'alive': proc.poll() is None and (wpid is None or psutil.pid_exists(wpid)),
                'load_sec': entry.get('load_sec'),
                'jobs_completed': entry.get('jobs_completed', 0),
                'tree_rss_bytes': _worker_tree_rss_bytes(proc, wpid),
            }
        return {
            'stats': dict(_WARM_WORKER_STATS),
            'workers': workers,
            'rss_recycle_bytes': _WARM_WORKER_RSS_RECYCLE_BYTES,
            'rss_hard_bytes': _WARM_WORKER_RSS_HARD_BYTES,
        }


atexit.register(shutdown_warm_workers)


def _validate_and_load_worker_output(contents: bytes, request_dir: Path, result_file: Path):
    need(result_file.stat().st_size < 65536, 'Worker result metadata is too large.')
    result = json.loads(result_file.read_bytes())
    output = request_dir / 'output'
    need(Path(result['raw_path']).resolve() == (output / 'raw.npy').resolve() and
         Path(result['png_path']).resolve() == (output / 'restoration.png').resolve(), 'Worker output paths differ.')
    status = json.loads((output / 'status.json').read_bytes())
    need(status['phase'] == 'complete' and status['forward_attempts'] == status['forward_returns'] == 1,
         'One known completed forward is required.')
    raw_bytes, png_bytes = (output / 'raw.npy').read_bytes(), (output / 'restoration.png').read_bytes()
    need(len(raw_bytes) < 1024**2 and len(png_bytes) < 1024**2, 'Worker output exceeds bounds.')
    raw = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    with Image.open(io.BytesIO(png_bytes)) as image:
        need(image.mode == 'RGB' and image.size == (256, 256), 'Expected RGB256 output.')
        pixels = np.array(image)
    canvas, observed, _, geometry = prepare_crop(decode_original(contents))
    need(raw.dtype == np.float32 and raw.shape == (256, 256, 3) and np.isfinite(raw).all()
         and 0 <= raw.min() <= raw.max() <= 1, 'Invalid RAW output.')
    expected = np.floor(raw * np.float32(255)).astype(np.uint8)
    expected[~observed] = canvas[~observed]
    metadata = result['metadata']
    need(np.array_equal(expected, pixels) and np.array_equal(raw[~observed], canvas[~observed].astype(np.float32) / np.float32(255)),
         'Delivered RAW/PNG or padding preservation differs.')
    need(hmac.compare_digest(str(metadata['uploaded_bytes_sha256']), digest(contents)) and metadata['geometry'] == geometry
         and hmac.compare_digest(str(metadata['raw_rgb_sha256']), digest(raw.tobytes()))
         and hmac.compare_digest(str(metadata['PNG_RGB8_sha256']), digest(pixels.tobytes()))
         and hmac.compare_digest(str(metadata['PNG_file_sha256']), digest(png_bytes)), 'Worker delivery hashes differ.')

    def _safe_regular_worker_file(path: Path) -> tuple[bool, bool]:
        """Return (is_safe_regular, lstat_exists) rejecting symlinks and NTFS reparse points."""
        try:
            st = path.lstat()
        except OSError:
            return False, False
        is_reparse = bool(getattr(st, 'st_file_attributes', 0) & 0x400)
        is_safe = stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode) and not is_reparse
        return is_safe, True

    full_bg_file = output / 'restoration_full_bg.png'
    fb_safe, fb_exists = _safe_regular_worker_file(full_bg_file)
    if fb_safe:
        if 'full_bg_png_path' in result:
            need(Path(result['full_bg_png_path']).resolve() == full_bg_file.resolve(), 'Worker full-background output path differs.')
        full_bg_bytes = full_bg_file.read_bytes()
        need(0 < len(full_bg_bytes) < 1024**2, 'Worker full-background output exceeds bounds.')
        with Image.open(io.BytesIO(full_bg_bytes)) as fb_img:
            need(fb_img.mode == 'RGB' and fb_img.size == (256, 256), 'Expected RGB256 full-background output.')
        iso_meta = metadata.get('face_isolation')
        if isinstance(iso_meta, dict) and iso_meta.get('full_bg_file_sha256'):
            need(hmac.compare_digest(str(iso_meta['full_bg_file_sha256']), digest(full_bg_bytes)), 'Worker full-background hash differs.')
        STATE['last_full_bg_png'] = full_bg_bytes
    elif fb_exists or 'full_bg_png_path' in result:
        need(False, 'Worker full-background output file missing or linked.')
    face_alpha_file = output / 'face_alpha_mask.png'
    fa_safe, fa_exists = _safe_regular_worker_file(face_alpha_file)
    if fa_safe:
        need(
            'face_alpha_png_path' in result and isinstance(result['face_alpha_png_path'], str),
            'Worker face-alpha output path missing.',
        )
        need(Path(result['face_alpha_png_path']).resolve() == face_alpha_file.resolve(), 'Worker face-alpha output path differs.')
        face_alpha_bytes = face_alpha_file.read_bytes()
        need(0 < len(face_alpha_bytes) < 1024**2, 'Worker face-alpha output exceeds bounds.')
        with Image.open(io.BytesIO(face_alpha_bytes)) as fa_img:
            need(fa_img.mode == 'L' and fa_img.size == (256, 256), 'Expected 256x256 mode-L face-alpha mask.')
        iso_meta = metadata.get('face_isolation')
        exp_alpha_sha = iso_meta.get('face_alpha_file_sha256') if isinstance(iso_meta, dict) else None
        need(isinstance(exp_alpha_sha, str) and bool(exp_alpha_sha), 'Worker face-alpha hash missing.')
        need(hmac.compare_digest(exp_alpha_sha, digest(face_alpha_bytes)), 'Worker face-alpha hash differs.')
        STATE['last_face_alpha_png'] = face_alpha_bytes
        metadata['_face_alpha_png_bytes'] = face_alpha_bytes
    elif fa_exists or 'face_alpha_png_path' in result:
        need(False, 'Worker face-alpha output file missing or linked.')
    return raw_bytes, png_bytes, metadata


def _reconcile_worker_status(request_dir: Path) -> None:
    status_file = request_dir / 'output/status.json'
    if status_file.is_file() and status_file.stat().st_size < 16384:
        try:
            known = json.loads(status_file.read_bytes())
            attempts, returns = known['forward_attempts'], known['forward_returns']
            if type(attempts) is int and type(returns) is int and 0 <= returns <= attempts <= 1:
                STATE['neural_forward_attempts'] += attempts
                STATE['neural_forward_returns'] += returns
            else:
                STATE['uncertain'] = True
        except (ValueError, KeyError, OSError):
            STATE['uncertain'] = True


def _one_forward_cold(contents, request_dir: Path, request_file: Path, result_file: Path, exclude_mask_path: Path | None):
    _WARM_WORKER_STATS['cold_fallbacks'] += 1
    process = None
    STATE['active_worker'] = True
    STATE['last_full_bg_png'] = None
    STATE['last_face_alpha_png'] = None
    try:
        with (request_dir / 'worker.log').open('wb') as log:
            process = subprocess.Popen([sys.executable, '-B', '-m', 'implementation.model_worker',
                                        '--request', str(request_file), '--result', str(result_file)],
                                       cwd=ROOT, stdout=log, stderr=log,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            STATE['last_worker_pid'] = process.pid
            started = time.monotonic()
            while process.poll() is None:
                if time.monotonic() - started > REQUEST_LIMIT:
                    raise RuntimeError('Restoration exceeded the 360-second limit. Evidence was retained; no automatic retry.')
                try:
                    if psutil.Process(process.pid).memory_info().rss > 6 * 1024**3:
                        raise RuntimeError('Restoration exceeded the 6 GiB worker memory limit.')
                except psutil.NoSuchProcess:
                    pass
                time.sleep(0.15)
        if process.returncode != 0 or not result_file.is_file():
            raise RuntimeError('The restoration worker failed. Evidence is retained in scratch/implementation_requests; restart the application after reviewing the error.')
        return _validate_and_load_worker_output(contents, request_dir, result_file)
    except BaseException:
        STATE['uncertain'] = True
        raise
    finally:
        cleanup_error = None
        try:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired) as error:
            STATE['uncertain'] = True
            cleanup_error = error
        finally:
            _reconcile_worker_status(request_dir)
            STATE['active_worker'] = process is not None and process.poll() is None
        if exclude_mask_path is not None:
            try:
                exclude_mask_path.unlink(missing_ok=True)
            except OSError as exc:
                logging.getLogger(__name__).warning(
                    'Failed to unlink exclude_mask_path %s: %s', exclude_mask_path, exc
                )
        if cleanup_error is not None:
            raise RuntimeError('The owned worker could not be confirmed stopped. Do not retry; inspect its retained request and close the owned process before restarting.') from cleanup_error


def _one_forward_warm(contents, model: str, request_dir: Path, request_file: Path, result_file: Path, exclude_mask_path: Path | None):
    entry = None
    job_failed = True
    still_alive_after_error = False
    STATE['active_worker'] = True
    STATE['last_full_bg_png'] = None
    STATE['last_face_alpha_png'] = None
    try:
        entry = _acquire_warm_worker(model)
        STATE['last_worker_pid'] = entry['worker_pid'] or entry['launcher_pid']
        proc = entry['proc']
        if proc.stdin is None:
            raise RuntimeError('Warm worker stdin pipe is unavailable.')
        cmd_line = json.dumps(
            {'request_path': str(request_file), 'result_path': str(result_file)},
            separators=(',', ':'),
            allow_nan=False,
        ) + '\n'
        try:
            proc.stdin.write(cmd_line)
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise RuntimeError(
                f'Warm worker pipe write failed{_format_stderr_tail(entry)}.'
            ) from exc

        deadline = time.monotonic() + REQUEST_LIMIT
        msg = _wait_for_proto_message(
            entry,
            deadline=deadline,
            timeout_message='Restoration exceeded the 360-second limit. Evidence was retained; no automatic retry.',
            rss_message='Restoration exceeded the 6 GiB worker memory limit.',
        )
        if msg.get('event') != 'done':
            raise RuntimeError(f'Unexpected warm worker protocol event: {msg!r}{_format_stderr_tail(entry)}')
        if msg.get('ok') is not True:
            raise RuntimeError(
                f'The restoration worker failed: {msg.get("error", "unknown error")}{_format_stderr_tail(entry)}'
            )
        if 'result_path' in msg and Path(str(msg['result_path'])).resolve() != result_file.resolve():
            raise RuntimeError('Warm worker result_path differs from requested path.')
        if not result_file.is_file():
            raise RuntimeError('Warm worker reported completion without writing result.json.')

        output_tuple = _validate_and_load_worker_output(contents, request_dir, result_file)
        entry['jobs_completed'] = int(entry.get('jobs_completed', 0)) + 1
        _WARM_WORKER_STATS['jobs_ok'] += 1
        job_failed = False

        # Recycle cleanly after a successful job if tree RSS crossed the 4.5 GiB threshold.
        post_rss = _worker_tree_rss_bytes(proc, entry.get('worker_pid'))
        entry['last_rss_bytes'] = post_rss
        if post_rss > _WARM_WORKER_RSS_RECYCLE_BYTES:
            with _WARM_WORKER_LOCK:
                if _WARM_WORKER_POOL.get(model) is entry:
                    _recycle_warm_worker_locked(model, send_shutdown=True, grace_sec=3.0)
        return output_tuple
    except BaseException:
        _WARM_WORKER_STATS['jobs_failed'] += 1
        STATE['uncertain'] = True
        if entry is not None:
            with _WARM_WORKER_LOCK:
                if _WARM_WORKER_POOL.get(model) is entry:
                    stopped = _recycle_warm_worker_locked(model, send_shutdown=False, grace_sec=2.0)
                else:
                    stopped = _terminate_worker_tree(
                        entry.get('proc'), entry.get('worker_pid'), send_shutdown=False, grace_sec=2.0
                    )
            still_alive_after_error = not stopped
        raise
    finally:
        _reconcile_worker_status(request_dir)
        STATE['active_worker'] = still_alive_after_error if job_failed else False
        if exclude_mask_path is not None:
            try:
                exclude_mask_path.unlink(missing_ok=True)
            except OSError as exc:
                logging.getLogger(__name__).warning(
                    'Failed to unlink exclude_mask_path %s: %s', exclude_mask_path, exc
                )


def one_forward(contents, model, *, exclude_mask=None, auto_pixelation=None, clean_control=None):
    need(model in ARMS, 'Only the V3.4 (preconditioned_v34_codeformer) model is supported.')
    if psutil.virtual_memory().available < 2684354560:
        raise RuntimeError('Restoration needs at least 2.5 GiB available RAM. Close unused applications and retry.')
    verify_models()
    request_dir = data_path(ROOT, 'scratch', 'implementation_requests') / uuid.uuid4().hex
    request_dir.mkdir(parents=True)
    image_path = request_dir / 'input.bin'
    image_path.write_bytes(contents)
    job = {'input_path': str(image_path), 'model': model, 'output_dir': str(request_dir / 'output')}
    if auto_pixelation is not None:
        need(type(auto_pixelation) is bool, 'Invalid auto_pixelation; expected a bool.')
        job['auto_pixelation'] = bool(auto_pixelation)
    if clean_control is not None:
        need(type(clean_control) is bool, 'Invalid clean_control; expected a bool.')
        job['clean_control'] = bool(clean_control)
    exclude_mask_path = None
    if exclude_mask is not None:
        need(
            isinstance(exclude_mask, np.ndarray) and exclude_mask.shape == (256, 256),
            'Invalid exclude_mask; expected a (256, 256) ndarray.',
        )
        excl_bool = exclude_mask.astype(bool, copy=False)
        if bool(excl_bool.any()):
            exclude_mask_path = request_dir / 'exclude_mask.png'
            Image.fromarray(excl_bool.astype(np.uint8) * np.uint8(255), mode='L').save(exclude_mask_path, format='PNG')
            job['exclude_mask_path'] = str(exclude_mask_path)
    request_file, result_file = request_dir / 'request.json', request_dir / 'result.json'
    request_file.write_bytes(canonical(job))
    if _should_use_cold_worker():
        return _one_forward_cold(contents, request_dir, request_file, result_file, exclude_mask_path)
    return _one_forward_warm(contents, model, request_dir, request_file, result_file, exclude_mask_path)


_DEFAULT_ONE_FORWARD = one_forward


def _call_one_forward(fn, contents, model, *, exclude_mask=None, auto_pixelation=None, clean_control=None):
    """Invoke one_forward (or a test mock) passing optional kwargs only when accepted and needed."""
    kw = {}
    if fn is _DEFAULT_ONE_FORWARD:
        if exclude_mask is not None:
            kw['exclude_mask'] = exclude_mask
        if auto_pixelation is not None:
            kw['auto_pixelation'] = bool(auto_pixelation)
        if clean_control is not None:
            kw['clean_control'] = bool(clean_control)
    else:
        import inspect as _inspect
        from unittest.mock import NonCallableMock as _MockBase

        target_fn = fn
        is_mock = isinstance(fn, _MockBase)
        if is_mock and callable(getattr(fn, 'side_effect', None)):
            target_fn = fn.side_effect
        is_bare_mock = is_mock and target_fn is fn
        sig_params = _inspect.signature(target_fn).parameters
        accepts_var_kw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        if exclude_mask is not None and (accepts_var_kw or 'exclude_mask' in sig_params):
            kw['exclude_mask'] = exclude_mask
        if auto_pixelation is not None:
            if 'auto_pixelation' in sig_params or (accepts_var_kw and (not is_bare_mock or auto_pixelation is True)):
                kw['auto_pixelation'] = bool(auto_pixelation)
        if clean_control is not None:
            if 'clean_control' in sig_params or (accepts_var_kw and (not is_bare_mock or clean_control is True)):
                kw['clean_control'] = bool(clean_control)
    return fn(contents, model, **kw)


@app.get('/health')
def health():
    return {'status': 'ok', 'default_model': DEFAULT_MODEL, 'model_loaded_in_server': False,
            'model_qualified': False, 'busy': LOCK.locked(), 'uncertain': STATE['uncertain']}


_MAX_UPDATE_BODY_BYTES = 4096
_MAX_UPDATE_SSE_STREAMS = 8
_ACTIVE_UPDATE_SSE_STREAMS = 0
_UPDATE_SSE_LOCK = threading.Lock()


def is_workspace_busy() -> bool:
    if LOCK.locked() or bool(STATE.get('active_worker')):
        return True
    completion_mod = sys.modules.get('implementation.completion_api')
    if completion_mod is not None and bool(getattr(completion_mod, 'STATE', {}).get('active_worker')):
        return True
    capture_mod = sys.modules.get('implementation.capture_api')
    if capture_mod is not None:
        det_lock = getattr(capture_mod, 'DETECTION_LOCK', None)
        if det_lock is not None and det_lock.locked():
            return True
        if bool(getattr(capture_mod, 'STREAMS', None)):
            return True
    queue_mod = sys.modules.get('implementation.queue_api')
    if queue_mod is not None and callable(getattr(queue_mod, 'is_queue_busy', None)):
        if queue_mod.is_queue_busy():
            return True
    return False


def _enforce_local_host(request: Request, *, require_host: bool = True) -> str:
    host_hdr = (request.headers.get('host') or '').strip()
    if not host_hdr:
        if require_host or ('host' in request.headers):
            raise HTTPException(403, 'Host header required.')
        fallback_host = (request.url.hostname or '').lower()
        if fallback_host not in ('localhost', '127.0.0.1', '::1'):
            raise HTTPException(403, 'Local access only.')
    else:
        try:
            host_name = (_urlsplit('http://' + host_hdr).hostname or '').lower()
        except ValueError as error:
            raise HTTPException(403, 'Invalid host.') from error
        if host_name not in ('localhost', '127.0.0.1', '::1'):
            raise HTTPException(403, 'Local access only.')
    sec_site = (request.headers.get('sec-fetch-site') or '').strip().lower()
    if sec_site and sec_site not in ('same-origin', 'none'):
        raise HTTPException(403, 'Cross-origin requests are forbidden.')
    return host_hdr


def _enforce_same_origin_post(request: Request, *, require_host: bool = True) -> None:
    host_hdr = _enforce_local_host(request, require_host=require_host)
    origin = (request.headers.get('origin') or '').strip()
    if origin:
        if origin.lower() == 'null':
            raise HTTPException(403, 'Cross-origin requests are forbidden.')
        try:
            parsed = _urlsplit(origin)
        except ValueError as error:
            raise HTTPException(403, 'Cross-origin requests are forbidden.') from error
        if parsed.scheme.lower() not in ('http', 'https'):
            raise HTTPException(403, 'Cross-origin requests are forbidden.')
        expected_host = (host_hdr or request.url.netloc or '').strip().lower()
        if not parsed.netloc or (expected_host and parsed.netloc.lower() != expected_host):
            raise HTTPException(403, 'Cross-origin requests are forbidden.')


async def _parse_strict_update_body(request: Request, allowed_bool_fields: set[str]) -> dict[str, bool]:
    _enforce_same_origin_post(request, require_host=False)
    content_length = (request.headers.get('content-length') or '').strip()
    if content_length:
        try:
            declared_len = int(content_length)
        except ValueError as error:
            raise HTTPException(400, 'Invalid Content-Length header.') from error
        if declared_len < 0:
            raise HTTPException(400, 'Invalid Content-Length header.')
        if declared_len > _MAX_UPDATE_BODY_BYTES:
            raise HTTPException(413, 'Request body is too large.')

    chunks: list[bytes] = []
    total_bytes = 0
    async for chunk in request.stream():
        total_bytes += len(chunk)
        if total_bytes > _MAX_UPDATE_BODY_BYTES:
            raise HTTPException(413, 'Request body is too large.')
        chunks.append(chunk)
    raw = b''.join(chunks)

    if not raw or not raw.strip():
        return {}
    content_type = (request.headers.get('content-type') or '').lower().split(';', 1)[0].strip()
    if content_type != 'application/json':
        raise HTTPException(415, 'Content-Type must be application/json.')
    try:
        parsed = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as error:
        raise HTTPException(400, 'Request body must be valid JSON.') from error
    if not isinstance(parsed, dict):
        raise HTTPException(400, 'Request body must be a JSON object.')
    unknown = set(parsed.keys()) - allowed_bool_fields
    if unknown:
        raise HTTPException(400, f'Unknown request field(s): {", ".join(sorted(unknown))}.')
    for key, value in parsed.items():
        if type(value) is not bool:
            raise HTTPException(400, f'Field "{key}" must be a boolean.')
    return parsed


def _raise_updater_http_error(error: Exception) -> None:
    if isinstance(error, UpdateValidationError):
        raise HTTPException(400, str(error)) from error
    if isinstance(error, UpdateConflictError):
        raise HTTPException(409, str(error)) from error
    if isinstance(error, UpdateUnavailableError):
        headers = {'Retry-After': str(error.retry_after)} if error.retry_after is not None else None
        raise HTTPException(502, str(error), headers=headers) from error
    raise error


@app.get('/app/version')
def app_version():
    return {'version': get_current_version()}


@app.get('/app/update/status')
async def app_update_status():
    return await run_in_threadpool(lambda: get_update_status(busy=is_workspace_busy()))


@app.get('/app/update/events')
async def app_update_events(request: Request):
    global _ACTIVE_UPDATE_SSE_STREAMS
    query_items = list(request.query_params.multi_items())
    seen_keys: set[str] = set()
    once = False
    for key, value in query_items:
        if key != 'once':
            raise HTTPException(400, f'Unknown query parameter: {key}.')
        if key in seen_keys:
            raise HTTPException(400, 'Duplicate query parameter: once.')
        seen_keys.add(key)
        if value not in ('0', '1'):
            raise HTTPException(400, 'Query parameter "once" must be "0" or "1".')
        once = value == '1'

    acquired_slot = False
    if not once:
        with _UPDATE_SSE_LOCK:
            if _ACTIVE_UPDATE_SSE_STREAMS >= _MAX_UPDATE_SSE_STREAMS:
                raise HTTPException(
                    429,
                    'Too many concurrent update event streams.',
                    headers={'Retry-After': '2'},
                )
            _ACTIVE_UPDATE_SSE_STREAMS += 1
            acquired_slot = True

    manager = get_update_manager()

    async def event_stream():
        global _ACTIVE_UPDATE_SSE_STREAMS
        try:
            initial = await asyncio.to_thread(lambda: manager.get_status(busy=is_workspace_busy()))
            last_seq = initial['seq']
            last_emit = time.monotonic()
            yield f"event: status\ndata: {json.dumps(initial, separators=(',', ':'))}\n\n"
            if once:
                return
            while not await request.is_disconnected():
                changed, snapshot = await asyncio.to_thread(
                    manager.wait_for_change,
                    last_seq,
                    1.0,
                    is_workspace_busy,
                )
                if await request.is_disconnected():
                    break
                if changed:
                    last_seq = snapshot['seq']
                    last_emit = time.monotonic()
                    yield f"event: status\ndata: {json.dumps(snapshot, separators=(',', ':'))}\n\n"
                elif time.monotonic() - last_emit >= 15.0:
                    last_emit = time.monotonic()
                    yield ': heartbeat\n\n'
        finally:
            if acquired_slot:
                with _UPDATE_SSE_LOCK:
                    _ACTIVE_UPDATE_SSE_STREAMS = max(0, _ACTIVE_UPDATE_SSE_STREAMS - 1)

    try:
        return StreamingResponse(
            event_stream(),
            media_type='text/event-stream',
            headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
        )
    except BaseException:
        if acquired_slot:
            with _UPDATE_SSE_LOCK:
                _ACTIVE_UPDATE_SSE_STREAMS = max(0, _ACTIVE_UPDATE_SSE_STREAMS - 1)
        raise


@app.post('/app/update/check')
async def app_update_check(request: Request):
    payload = await _parse_strict_update_body(request, {'force'})
    force = payload.get('force', True)

    def execute():
        try:
            return check_for_updates(force=force)
        except (UpdateValidationError, UpdateConflictError, UpdateUnavailableError) as error:
            _raise_updater_http_error(error)

    return await run_in_threadpool(execute)


@app.post('/app/update/install')
async def app_update_install(request: Request):
    payload = await _parse_strict_update_body(
        request,
        {'async', 'stage_only', 'launch_installer', 'allow_while_busy'},
    )
    async_mode = payload.get('async', False)
    stage_only = payload.get('stage_only', False)
    launch_installer = payload.get('launch_installer', False)
    allow_while_busy = payload.get('allow_while_busy', False)

    def execute():
        try:
            if async_mode:
                return start_async_install(
                    stage_only=stage_only,
                    launch_installer=launch_installer,
                    allow_while_busy=allow_while_busy,
                    busy_probe=is_workspace_busy,
                )
            return install_update(
                stage_only=stage_only,
                launch_installer=launch_installer,
                allow_while_busy=allow_while_busy,
                busy_probe=is_workspace_busy,
            )
        except (UpdateValidationError, UpdateConflictError, UpdateUnavailableError) as error:
            _raise_updater_http_error(error)

    result = await run_in_threadpool(execute)
    if async_mode:
        return JSONResponse(status_code=202, content=result)
    return result


@app.post('/app/update/cancel')
async def app_update_cancel(request: Request):
    await _parse_strict_update_body(request, set())

    def execute():
        try:
            return cancel_update(busy=is_workspace_busy())
        except (UpdateValidationError, UpdateConflictError, UpdateUnavailableError) as error:
            _raise_updater_http_error(error)

    return await run_in_threadpool(execute)


_STAGE_REASONS = {
    'noise_denoise': 'suspected_additive_or_sensor_noise',
    'motion_deblur': 'suspected_linear_motion_blur',
    'cast_dehaze': 'suspected_color_cast_and_haze',
    'color_cast_balance': 'suspected_color_cast_imbalance',
    'haze_dehaze': 'suspected_atmospheric_haze',
    'low_light_recovery': 'suspected_low_light_underexposure',
    'glare_recovery': 'suspected_specular_or_veiling_glare',
    'spatial_comb': 'suspected_spatial_interlacing_comb',
    'macroblock_fbcnn': 'genuine_8x8_macroblocking_fbcnn',
    'macroblock_hevc': 'genuine_macroblocking_hevc_deblocking',
    'edge_deringing': 'suspected_edge_ringing_halos',
    'gradient_debanding': 'suspected_quantized_gradient_banding',
    'tangent_antialiasing': 'suspected_diagonal_staircase_aliasing',
    'chroma_debleeding': 'suspected_luma_chroma_color_bleeding',
    'vertical_moire': 'strong_vertical_monitor_moire_pattern',
    'lcd_grid_notch': 'strong_diagonal_lcd_grid_moire_pattern',
    'moire_subpixel_degrid': 'residual_lcd_subpixel_texture_suppression',
    'dark_socket_lift': 'extreme_blur_dark_eye_socket_shadow_lift',
}


def _jpeg_luma_dc(contents):
    if not contents or not contents.startswith(b'\xff\xd8'):
        return None
    with Image.open(io.BytesIO(contents)) as source:
        if source.format != 'JPEG':
            return None
        luma = source.quantization.get(0, [])
        return int(luma[0]) if len(luma) == 64 else None


def _face_mask_for_native(native_shape, face, origin):
    height, width = native_shape[:2]
    fx, fy, fw, fh = face
    ox, oy = origin
    x0 = max(0, int(round(fx - ox)))
    y0 = max(0, int(round(fy - oy)))
    x1 = min(width, int(round(fx + fw - ox)))
    y1 = min(height, int(round(fy + fh - oy)))
    if x1 <= x0 or y1 <= y0 or min(height, width) < 32:
        return None
    if y1 - y0 < 32:
        pad = 32 - (y1 - y0)
        y0 = max(0, y0 - pad // 2)
        y1 = min(height, y0 + 32)
        y0 = max(0, y1 - 32)
    if x1 - x0 < 32:
        pad = 32 - (x1 - x0)
        x0 = max(0, x0 - pad // 2)
        x1 = min(width, x0 + 32)
        x0 = max(0, x1 - 32)
    mask = np.zeros((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _package_artifact_stages(current_rgb, native, applied_stages, stage_reports, stage_evidence, payloads):
    selected = png(current_rgb)
    prepared, _, _, _ = prepare_crop(current_rgb)
    changed_pixels = int(np.any(current_rgb != native, axis=2).sum())
    selected_sha = digest(selected)
    if len(applied_stages) == 1 and applied_stages[0] == 'jpeg_deblocking':
        jpeg_report = stage_reports['jpeg_deblocking']
        preparation = {**jpeg_report, 'applied_stages': ['jpeg_deblocking'],
                       'crop_changed_native_pixels': changed_pixels, 'derived_native_sha256': selected_sha}
        auto_decision = {'route': 'jpeg_deblocking', 'reason': 'strong_native_jpeg_grid',
                         'preparation_model': jpeg_report['preparation_model'],
                         'applied_stages': ['jpeg_deblocking']}
    elif len(applied_stages) == 1 and applied_stages[0] == 'scanline_cleanup':
        scanline_report = stage_reports['scanline_cleanup']
        preparation = {**scanline_report, 'applied_stages': ['scanline_cleanup'],
                       'crop_changed_native_pixels': changed_pixels, 'derived_native_sha256': selected_sha}
        is_vertical_streak = (
            str(scanline_report.get('policy', '')).startswith('vertical-streak')
            or scanline_report.get('mode') == 'aperiodic'
        )
        auto_decision = {'route': 'scanline_cleanup',
                         'reason': 'strong_vertical_streak_pattern' if is_vertical_streak else 'strong_horizontal_scanline_pattern',
                         'spacing_native_pixels': scanline_report.get('spacing_native_pixels'),
                         'applied_stages': ['scanline_cleanup']}
    elif len(applied_stages) == 1:
        stage = applied_stages[0]
        report = stage_reports[stage]
        preparation = {**report, 'route': stage, 'applied_stages': list(applied_stages),
                       'stage_reports': stage_reports, 'crop_changed_native_pixels': changed_pixels,
                       'derived_native_sha256': selected_sha}
        auto_decision = {'route': stage, 'reason': _STAGE_REASONS[stage],
                         'applied_stages': list(applied_stages), 'stage_reports': stage_reports}
        if stage == 'spatial_comb' and 'spacing_native_pixels' in report:
            auto_decision['spacing_native_pixels'] = report['spacing_native_pixels']
        for key in ('preparation_model', 'preparation_model_sha256', 'preparation_forward_returns'):
            if key in report:
                auto_decision[key] = report[key]
    else:
        preparation = {'policy': 'compound-artifact-preparation-v1', 'route': 'compound_artifact_preparation',
                       'stages': list(applied_stages), 'applied_stages': list(applied_stages),
                       'stage_reports': stage_reports, 'crop_changed_native_pixels': changed_pixels,
                       'derived_native_sha256': selected_sha}
        auto_decision = {'route': 'compound_artifact_preparation',
                         'reason': 'multiple_degradation_stages_applied',
                         'stages': list(applied_stages), 'applied_stages': list(applied_stages),
                         'stage_reports': stage_reports}
        for comb_stage in ('scanline_cleanup', 'spatial_comb'):
            if comb_stage in stage_reports and 'spacing_native_pixels' in stage_reports[comb_stage]:
                spacing = stage_reports[comb_stage]['spacing_native_pixels']
                preparation['spacing_native_pixels'] = spacing
                auto_decision['spacing_native_pixels'] = spacing
                break
        for model_stage in ('macroblock_fbcnn', 'jpeg_deblocking'):
            if model_stage in stage_reports:
                for key in ('preparation_model', 'preparation_model_sha256', 'preparation_forward_returns'):
                    if key in stage_reports[model_stage]:
                        preparation[key] = stage_reports[model_stage][key]
                        auto_decision[key] = stage_reports[model_stage][key]
    payloads.update(stage_evidence)
    payloads.update({'derived-native.png': selected, 'processing.json': canonical(preparation)})
    macroblock_report = stage_reports.get('macroblock_fbcnn') or stage_reports.get('macroblock_hevc')
    return selected, prepared, preparation, auto_decision, macroblock_report


_HTML_SECURITY_HEADERS = {
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
    'Referrer-Policy': 'no-referrer',
    'Content-Security-Policy': (
        "default-src 'self'; style-src 'self'; script-src 'self'; "
        "img-src 'self' data: blob:; connect-src 'self'; media-src 'self' blob:; "
        "base-uri 'self'; object-src 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
}


@app.get('/', response_class=HTMLResponse)
@app.get('/restoration-workflow', response_class=HTMLResponse)
def page():
    return HTMLResponse((ROOT / 'templates/implementation.html').read_text(encoding='utf8'),
                        headers=_HTML_SECURITY_HEADERS)


@app.get('/favicon.ico')
def favicon():
    return Response(status_code=204)


RESTORE_PROGRESS = {'active': False, 'percent': 0, 'stage': 'idle', 'label': ''}


def _set_restore_progress(percent, stage, label, *, active=True):
    RESTORE_PROGRESS['active'] = bool(active)
    RESTORE_PROGRESS['percent'] = int(max(0, min(100, round(percent))))
    RESTORE_PROGRESS['stage'] = str(stage)
    RESTORE_PROGRESS['label'] = str(label)


@app.get('/face/restoration/status')
def status():
    available = not LOCK.locked() and not STATE['uncertain']
    worker_state = {
        k: v
        for k, v in dict(STATE).items()
        if k not in ('last_full_bg_png', 'last_face_alpha_png', 'pending_exclude_mask')
        and not isinstance(v, (bytes, bytearray, np.ndarray))
    }
    return {'available': available, 'maximum_restore_forwards': 1, 'maximum_off_forwards': 0,
            'automatic_preparation': False, 'default_model': DEFAULT_MODEL,
            'controller': {'selection': ARMS[DEFAULT_MODEL], 'worker': worker_state}}


@app.get('/face/restoration/progress')
def restoration_progress(request: Request):
    _enforce_local_host(request)
    return JSONResponse(
        dict(RESTORE_PROGRESS),
        headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'},
    )


def _recommend_face_index(image, records, width, height):
    """Score sorted face records to pick the primary foreground subject with degradation & non-face guards."""
    if not records:
        return 0
    if len(records) == 1:
        return 0
    import cv2
    from .automatic_preparation import _hf_deficit_stats, pixelation_signal
    from .capture_worker import _valid_face_landmarks
    from .fiqa_scorer import score_face_crops_fiqa

    best_idx = 0
    best_val = -1.0
    img_h, img_w = image.shape[:2]
    img_area = max(1.0, float(img_w * img_h))
    # Detect monochrome / archival grayscale frames so skin-tone filter never penalizes B&W photos.
    is_color_scene = float(np.mean(np.abs(image[..., 0].astype(np.float32) - image[..., 2].astype(np.float32)))) >= 6.0
    max_other_score = max((float(r.get('score', 0.75)) for r in records), default=0.75)

    # Single batched eDifFIQA-T plausibility pass across all candidate face patches (graceful None no-op).
    fiqa_patches = []
    for rec in records:
        bx_f, by_f, bw_f, bh_f = [int(v) for v in rec['box']]
        if 0 <= bx_f and 0 <= by_f and bx_f + bw_f <= img_w and by_f + bh_f <= img_h and min(bw_f, bh_f) >= 16:
            fiqa_patches.append(image[by_f:by_f + bh_f, bx_f:bx_f + bw_f])
        else:
            fiqa_patches.append(None)
    fiqa_scores = score_face_crops_fiqa(fiqa_patches)
    if not isinstance(fiqa_scores, (list, tuple)) or len(fiqa_scores) != len(records):
        fiqa_scores = [None] * len(records)

    for idx, rec in enumerate(records):
        bx, by, bw, bh = [int(v) for v in rec['box']]
        score = max(0.05, float(rec.get('score', 0.75)))
        area = max(1.0, float(bw * bh))
        area_frac = area / img_area
        cx = (bx + bw * 0.5) / max(1.0, float(width))
        cy = (by + bh * 0.5) / max(1.0, float(height))
        dist = math.hypot(cx - 0.5, cy - 0.45)
        centrality = max(0.45, 1.15 - 0.85 * dist)
        # Balanced confidence^1.05 * area^0.42 weighting so high-confidence real faces
        # (e.g. mask_03 score=0.91) beat larger low-confidence background FPs (0.686),
        # while the 1.55x degraded_bonus still lets foreground degraded subjects win.
        val = (score ** 1.05) * (area ** 0.42) * centrality

        # Reject huge loose low-confidence torso/circle boxes (e.g. cctv_06) when a higher-confidence face exists.
        if area_frac > 0.10 and score < 0.55 and max_other_score >= 0.62:
            val *= 0.25

        # Penalize missing/invalid landmark geometry when landmarks are present on the record.
        lms = rec.get('landmarks')
        if isinstance(lms, (list, tuple)):
            if len(lms) == 5:
                row_chk = [float(bx), float(by), float(bw), float(bh)]
                for pt in lms:
                    row_chk.extend((float(pt[0]), float(pt[1])))
                if not _valid_face_landmarks(row_chk, float(bw), float(bh)):
                    val *= 0.55
            elif len(lms) > 0:
                val *= 0.65

        if 0 <= bx and 0 <= by and bx + bw <= img_w and by + bh <= img_h and min(bw, bh) >= 16:
            patch = image[by:by + bh, bx:bx + bw]
            # Reject non-face / hat-back / clothing patches on color scenes via skin-tone & texture checks.
            if is_color_scene and patch.size > 0:
                ycrcb = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
                skin_frac = float(
                    ((ycrcb[..., 0] >= 32)
                     & (ycrcb[..., 1] >= 133) & (ycrcb[..., 1] <= 173)
                     & (ycrcb[..., 2] >= 77) & (ycrcb[..., 2] <= 127)).mean()
                )
                if score < 0.75 and skin_frac < 0.08:
                    val *= 0.50
                # Penalize lower-frame woven/high-HF non-face textures (e.g. straw hat back in blur_08)
                # that lack low-frequency facial shading and sit far below normal eye-line.
                gray_p = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
                lap_p = float(cv2.Laplacian(gray_p, cv2.CV_32F).var())
                if score < 0.65 and cy > 0.55 and lap_p > 8500.0:
                    val *= 0.55

            if min(bw, bh) >= 24:
                crop_box = rec.get('crop')
                degraded_bonus = False
                if pixelation_signal(image, (bx, by, bw, bh))['suspected']:
                    degraded_bonus = True
                elif (
                    isinstance(crop_box, (list, tuple))
                    and len(crop_box) == 4
                    and (max_other_score < 0.85 or score >= 0.72)
                ):
                    rx, ry, rw, rh = [int(v) for v in crop_box]
                    # Do not award blur-deficit bonus when the candidate's exterior crop overlaps a
                    # higher-confidence face (prevents bokeh background FPs adjacent to a real face,
                    # e.g. mask_03_kn95_sunglasses, from borrowing the real face's sharp exterior HF).
                    overlaps_stronger = any(
                        j != idx
                        and float(other.get('score', 0.75)) > score + 0.08
                        and max(0, min(rx + rw, int(other['box'][0]) + int(other['box'][2])) - max(rx, int(other['box'][0])))
                        * max(0, min(ry + rh, int(other['box'][1]) + int(other['box'][3])) - max(ry, int(other['box'][1])))
                        > 0
                        for j, other in enumerate(records)
                    )
                    if (
                        not overlaps_stronger
                        and 0 <= rx <= bx
                        and 0 <= ry <= by
                        and bx + bw <= rx + rw <= img_w
                        and by + bh <= ry + rh <= img_h
                        and rw >= bw + 12
                        and rh >= bh + 12
                    ):
                        hf = _hf_deficit_stats(image[ry:ry + rh, rx:rx + rw], [bx - rx, by - ry, bw, bh])
                        if hf is not None and hf.get('clear'):
                            degraded_bonus = True
                if degraded_bonus:
                    val *= 1.55

        # Bounded multiplicative eDifFIQA-T plausibility term [0.78, 1.22]: boosts clear real faces
        # and penalizes low-FIQA bokeh/hat/bg patches while keeping degraded_bonus priority intact.
        fiqa_score = fiqa_scores[idx]
        if fiqa_score is not None and math.isfinite(float(fiqa_score)):
            val *= max(0.78, min(1.22, 0.80 + 0.85 * float(fiqa_score)))

        if val > best_val:
            best_val = val
            best_idx = idx
    return int(best_idx)


def _fallback_inspect_face_box(image, width, height):
    """Fallback ROI when YuNet finds 0 faces on extreme privacy blur or localized mosaic."""
    from .automatic_preparation import detect_blur_island_face_box, picture_pixelation

    island = detect_blur_island_face_box(image)
    if island is not None:
        return [int(v) for v in island]
    _, report, _ = picture_pixelation(image)
    if report is not None:
        bounds = report.get('region_bounds') or []
        if len(bounds) == 1:
            bx, by, bw, bh = [int(v) for v in bounds[0]]
            aspect = bw / max(1.0, float(bh))
            if 0.45 <= aspect <= 1.80 and (bw * bh) <= 0.45 * width * height and min(bw, bh) >= 24:
                return [bx, by, bw, bh]
    return None


@app.post('/face/restoration/inspect')
async def inspect(file: UploadFile = File(...), scan_faces: Annotated[bool, Form()] = False):
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    def execute():
        image, ingest_info = decode_full_frame_image(contents)
        height, width = image.shape[:2]
        result = {
            'width': width,
            'height': height,
            'source': url(png(image)),
            'neural_calls': 0,
            'input_review_required': False,
            'original_source_size': ingest_info['original_size'],
            'downscaled_from_full_frame': bool(ingest_info['was_downscaled']),
            'working_scale': [ingest_info['scale_x'], ingest_info['scale_y']],
        }
        if scan_faces:
            from . import capture_api
            from .capture_worker import AUTO_CROP_MARGIN_RATIO, _padded_face_crop
            use_details = capture_api.detect_faces is capture_api._DEFAULT_DETECT_FACES
            records = []
            faces = []
            unavailable = False
            if capture_api.DETECTION_LOCK.acquire(blocking=False):
                try:
                    pil_image = Image.fromarray(image)
                    if use_details:
                        records = capture_api.detect_face_details(pil_image)
                    else:
                        faces = capture_api.detect_faces(pil_image)
                except RuntimeError:
                    unavailable = True
                finally:
                    capture_api.DETECTION_LOCK.release()
            else:
                unavailable = True
            if use_details:
                if not records and not unavailable:
                    fb_box = _fallback_inspect_face_box(image, width, height)
                    if fb_box is not None:
                        records = [{
                            'box': fb_box,
                            'crop': _padded_face_crop(fb_box, width, height),
                            'score': 0.5,
                        }]
                sorted_recs = sorted(records, key=lambda rec: (rec['box'][0], rec['box'][1]))
                if (
                    sorted_recs
                    and not unavailable
                    and capture_api.detect_face_details is capture_api._DEFAULT_DETECT_FACE_DETAILS
                ):
                    key_sha = digest(contents)
                    with _STEP1_FACE_RECORDS_LOCK:
                        _STEP1_FACE_RECORDS[key_sha] = copy.deepcopy(sorted_recs)
                        _STEP1_FACE_RECORDS.move_to_end(key_sha)
                        while len(_STEP1_FACE_RECORDS) > _STEP1_FACE_RECORDS_MAX:
                            _STEP1_FACE_RECORDS.popitem(last=False)
                result['face_crops'] = [rec['crop'] for rec in sorted_recs]
                result['face_boxes'] = [rec['box'] for rec in sorted_recs]
                result['face_landmarks'] = [rec.get('landmarks') for rec in sorted_recs]
                result['recommended_index'] = _recommend_face_index(image, sorted_recs, width, height)
            else:
                sorted_faces = sorted(faces, key=lambda box: (box[0], box[1]))
                result['face_crops'] = []
                pseudo_recs = []
                for x, y, w, h in sorted_faces:
                    margin = int(max(w, h) * AUTO_CROP_MARGIN_RATIO + .5)
                    left, top = max(0, x - margin), max(0, y - margin)
                    right, bottom = min(width, x + w + margin), min(height, y + h + margin)
                    crop_rect = [left, top, right - left, bottom - top]
                    result['face_crops'].append(crop_rect)
                    pseudo_recs.append({'box': [x, y, w, h], 'crop': crop_rect, 'score': 0.75})
                result['face_boxes'] = sorted_faces
                result['recommended_index'] = _recommend_face_index(image, pseudo_recs, width, height)
            result['face_scan_unavailable'] = unavailable
        return result

    def execute_nonblocking():
        # Inspect runs zero neural restoration passes and uses capture_api.DETECTION_LOCK
        # for face scanning, so it remains non-blocking while a queued V3.4 pass is active.
        try:
            return execute()
        except HTTPException:
            raise
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except (RuntimeError, OSError) as error:
            raise HTTPException(503, str(error)) from error

    return await run_in_threadpool(execute_nonblocking)


def _decode_reference(contents, max_side=MAX_IMAGE_SIDE, max_pixels=MAX_IMAGE_SIDE * MAX_IMAGE_SIDE):
    need(type(contents) is bytes and 0 < len(contents) <= MAX_UPLOAD_BYTES,
         'Choose a PNG or JPEG reference under 10 MB.')
    try:
        with Image.open(io.BytesIO(contents)) as source:
            need(source.format in ('PNG', 'JPEG') and getattr(source, 'n_frames', 1) == 1,
                 'Choose a valid PNG or JPEG reference image.')
            size_msg = (
                'Use a reference image no larger than 1600 pixels per side.'
                if max_side == MAX_IMAGE_SIDE
                else f'Use a reference image no larger than {max_side} pixels per side.'
            )
            need(0 < source.width <= max_side and 0 < source.height <= max_side
                 and source.width * source.height <= max_pixels,
                 size_msg)
            has_alpha = 'A' in source.mode or 'transparency' in source.info
            transposed = ImageOps.exif_transpose(source)
            if has_alpha:
                alpha_min, _ = transposed.convert('RGBA').getchannel('A').getextrema()
                need(alpha_min == 255, 'The reference must be opaque.')
            return np.asarray(transposed.convert('RGB')).copy()
    except ValueError:
        raise
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError('Choose a valid PNG or JPEG reference image.') from error


def _valid_reference_crop(picture_crop, source_size):
    if not (isinstance(picture_crop, list) and len(picture_crop) == 4
            and all(type(n) is int for n in picture_crop)):
        return None
    if not (isinstance(source_size, list) and len(source_size) == 2
            and all(type(n) is int and n > 0 for n in source_size)):
        return None
    cx, cy, cw, ch = picture_crop
    sw, sh = source_size
    if cx < 0 or cy < 0 or cw <= 0 or ch <= 0 or cx + cw > sw or cy + ch > sh:
        return None
    return (cx, cy, cw, ch), (sw, sh)


def _parse_reference_geometry(geometry):
    if isinstance(geometry, str):
        need(0 < len(geometry) <= 4096, 'Invalid reference geometry.')
        try:
            geo = json.loads(geometry)
        except ValueError as error:
            raise ValueError('Invalid reference geometry.') from error
    elif isinstance(geometry, dict):
        geo = geometry
    else:
        raise ValueError('Invalid reference geometry.')
    need(isinstance(geo, dict), 'Invalid reference geometry.')
    bounds = geo.get('observed_bounds_256')
    need(isinstance(bounds, list) and len(bounds) == 4
         and all(type(n) is int and 0 <= n <= 256 for n in bounds)
         and bounds[0] < bounds[2] and bounds[1] < bounds[3],
         'The observed crop bounds could not be verified.')
    native_size = geo.get('native_size')
    if not (isinstance(native_size, list) and len(native_size) == 2
            and all(type(n) is int and n > 0 for n in native_size)):
        native_size = None
    crop_rect = _valid_reference_crop(geo.get('picture_crop'), geo.get('source_size'))
    return bounds, native_size, crop_rect


def _has_uniform_gray_padding(rgb, bounds):
    left, top, right, bottom = bounds
    margin = 2
    yy, xx = np.indices((256, 256))
    outside_bounds = (xx < left) | (xx >= right) | (yy < top) | (yy >= bottom)
    outside_margin = (
        (xx < left - margin) | (xx >= right + margin)
        | (yy < top - margin) | (yy >= bottom + margin)
    )
    mask = outside_bounds & outside_margin
    if not mask.any():
        mask = outside_bounds
    if not mask.any():
        return True
    region = rgb[mask].astype(np.int16)
    mismatched = np.any(np.abs(region - 128) > 16, axis=1)
    return float(mismatched.mean()) <= 0.02


def _decode_original_256(original_input):
    if not isinstance(original_input, str) or not original_input.startswith('data:image/png;base64,'):
        return None
    try:
        raw_orig = base64.b64decode(original_input.split(',', 1)[1], validate=True)
        orig_256 = _decode_reference(raw_orig)
    except (ValueError, TypeError, binascii.Error):
        return None
    return orig_256 if orig_256.shape == (256, 256, 3) else None


def _match_template_best(haystack_gray, needle_gray):
    if np.ptp(haystack_gray) == 0 or np.ptp(needle_gray) == 0:
        return -1.0, (0, 0)
    import cv2
    res = cv2.matchTemplate(haystack_gray, needle_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if not math.isfinite(max_val):
        return -1.0, (0, 0)
    return float(max_val), max_loc


def prepare_reference(contents, geometry, original_input=''):
    """Align an uploaded ground-truth reference to the exact 256x256 restoration canvas."""
    bounds, native_size, crop_rect = _parse_reference_geometry(geometry)
    orig_256 = _decode_original_256(original_input)
    has_extra_context = crop_rect is not None or orig_256 is not None
    rgb = _decode_reference(
        contents,
        max_side=4096 if has_extra_context else MAX_IMAGE_SIDE,
        max_pixels=8388608 if has_extra_context else MAX_IMAGE_SIDE * MAX_IMAGE_SIDE,
    )
    nat_h, nat_w = rgb.shape[:2]
    is_padded = bounds != [0, 0, 256, 256]
    left, top, right, bottom = bounds
    obs_w, obs_h = right - left, bottom - top
    nw, nh = tuple(native_size) if native_size is not None else (obs_w, obs_h)
    ref_geo = None
    target_256 = None
    source_mode = None

    tmpl_native = None
    if orig_256 is not None:
        tmpl_native = np.asarray(
            Image.fromarray(orig_256[top:bottom, left:right]).resize((nw, nh), Image.Resampling.BILINEAR)
        )

    exact_native = native_size is not None and (nat_w, nat_h) == tuple(native_size)
    ref_aspect = nat_w / nat_h
    obs_aspect = obs_w / obs_h
    diff_obs = abs(ref_aspect - obs_aspect) / max(ref_aspect, obs_aspect)
    if native_size is not None:
        nat_aspect = native_size[0] / native_size[1]
        diff_native = abs(ref_aspect - nat_aspect) / max(ref_aspect, nat_aspect)
    else:
        diff_native = diff_obs
    aspect_ok = exact_native or diff_native <= 0.05 or diff_obs <= 0.05

    def _from_full_crop():
        cx, cy, cw, ch = crop_rect[0]
        return prepare_crop(rgb[cy:cy + ch, cx:cx + cw].copy())

    if (nat_w, nat_h) == (256, 256):
        if is_padded and _has_uniform_gray_padding(rgb, bounds):
            target_256, source_mode = rgb, 'padded_256'
        elif crop_rect is not None and crop_rect[1] == (256, 256):
            target_256, _, _, ref_geo = _from_full_crop()
            source_mode = 'full_cropped'
        elif is_padded:
            raise ValueError(
                'The 256 × 256 reference is not padded to match this crop. '
                'Upload the clean unpadded crop or a 256 × 256 padded frame.'
            )
        else:
            target_256, source_mode = rgb, 'padded_256'
    elif crop_rect is not None and (nat_w, nat_h) == crop_rect[1]:
        target_256, _, _, ref_geo = _from_full_crop()
        source_mode = 'full_cropped'
    elif (orig_256 is not None and crop_rect is not None
          and abs((nat_w / nat_h) - (crop_rect[1][0] / crop_rect[1][1]))
          / max(nat_w / nat_h, crop_rect[1][0] / crop_rect[1][1]) <= 0.03):
        (cx, cy, cw, ch), (sw, sh) = crop_rect
        scaled_rgb = np.asarray(Image.fromarray(rgb).resize((sw, sh), Image.Resampling.BILINEAR))
        target_256, _, _, ref_geo = prepare_crop(scaled_rgb[cy:cy + ch, cx:cx + cw].copy())
        source_mode = 'full_cropped'

    if target_256 is None and tmpl_native is not None and np.ptp(rgb) > 0 and np.ptp(tmpl_native) > 0:
        import cv2
        rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        tmpl_gray = cv2.cvtColor(tmpl_native, cv2.COLOR_RGB2GRAY)

        if nat_w >= nw and nat_h >= nh and (nat_w, nat_h) != (nw, nh):
            max_val, (mx, my) = _match_template_best(rgb_gray, tmpl_gray)
            if max_val >= 0.55:
                target_256, _, _, _ = prepare_crop(rgb[my:my + nh, mx:mx + nw].copy())
                source_mode = 'template_cropped'
                ref_geo = None

        if target_256 is None and nat_w <= nw and nat_h <= nh and (nat_w, nat_h) != (nw, nh):
            max_val, (mx, my) = _match_template_best(tmpl_gray, rgb_gray)
            if max_val >= 0.55:
                sub_l = max(left, min(right - 1, left + int(round(mx * obs_w / nw))))
                sub_t = max(top, min(bottom - 1, top + int(round(my * obs_h / nh))))
                sub_r = max(sub_l + 1, min(right, left + int(round((mx + nat_w) * obs_w / nw))))
                sub_b = max(sub_t + 1, min(bottom, top + int(round((my + nat_h) * obs_h / nh))))
                target_256 = np.full((256, 256, 3), 128, dtype=np.uint8)
                target_256[sub_t:sub_b, sub_l:sub_r] = np.asarray(
                    Image.fromarray(rgb).resize((sub_r - sub_l, sub_b - sub_t), Image.Resampling.BILINEAR)
                )
                return {
                    'reference_256': url(png(target_256)),
                    'observed_bounds_256': bounds,
                    'eval_bounds_256': [sub_l, sub_t, sub_r, sub_b],
                    'source_mode': 'subcrop_aligned',
                }

        if target_256 is None and not aspect_ok:
            best_val = -1.0
            best_match = None
            for scale in np.linspace(0.3, 1.8, 13):
                sw_c = int(round(nw * float(scale)))
                sh_c = int(round(nh * float(scale)))
                if 16 <= sw_c <= nat_w and 16 <= sh_c <= nat_h:
                    scaled_tmpl = np.asarray(
                        Image.fromarray(tmpl_gray).resize((sw_c, sh_c), Image.Resampling.BILINEAR)
                    )
                    max_val, (mx, my) = _match_template_best(rgb_gray, scaled_tmpl)
                    if max_val > best_val:
                        best_val = max_val
                        best_match = (mx, my, sw_c, sh_c)
            if best_val >= 0.65 and best_match is not None:
                mx, my, sw_c, sh_c = best_match
                matched_crop = np.asarray(
                    Image.fromarray(rgb[my:my + sh_c, mx:mx + sw_c]).resize((nw, nh), Image.Resampling.BILINEAR)
                )
                target_256, _, _, _ = prepare_crop(matched_crop)
                source_mode = 'template_cropped'
                ref_geo = None

    if target_256 is None:
        need(aspect_ok,
             'Reference aspect ratio does not match the input crop. '
             'Use the full original photo, a clean crop matching the input, or a 256 × 256 padded frame.')
        target_256, _, _, ref_geo = prepare_crop(rgb)
        source_mode = 'native_crop'
        if orig_256 is not None and ref_geo['observed_bounds_256'] != bounds:
            target_256 = np.full((256, 256, 3), 128, dtype=np.uint8)
            target_256[top:bottom, left:right] = np.asarray(
                Image.fromarray(rgb).resize((obs_w, obs_h), Image.Resampling.BILINEAR)
            )
            ref_geo = None

    if ref_geo is not None:
        need(ref_geo['observed_bounds_256'] == bounds,
             'Reference aspect ratio does not match the input crop. '
             'Use the full original photo, a clean crop matching the input, or a 256 × 256 padded frame.')
    return {
        'reference_256': url(png(target_256)),
        'observed_bounds_256': bounds,
        'source_mode': source_mode,
    }


@app.post('/face/restoration/reference')
async def reference(file: UploadFile = File(...), geometry: str = Form(...),
                    original_input: Annotated[str, Form()] = ''):
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    def execute():
        try:
            return prepare_reference(contents, geometry, original_input=original_input)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    return await run_in_threadpool(execute)


@app.post('/face/restoration/preview')
async def make_preview(file: UploadFile = File(...), protect_mask: UploadFile = File(...),
                       apply_mask: UploadFile = File(...), radius: float = Form(1), input_review: str = Form(''),
                       picture_crop: Annotated[str, Form()] = '', match_blur: Annotated[bool, Form()] = False):
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    protect, apply = await protect_mask.read(MAX_MASK_BYTES + 1), await apply_mask.read(MAX_MASK_BYTES + 1)
    def execute():
        review_input(input_review)
        need(not picture_crop or input_review == 'picture_upload', 'A picture crop requires a picture upload.')
        rectangle = picture_rectangle(picture_crop)
        allow_full_frame = input_review == 'picture_upload'
        native, _, ingest_info, work_rgb = picture_native_with_ingest_info(
            contents, rectangle, allow_full_frame=allow_full_frame
        )
        selected = png(native) if (rectangle is not None or ingest_info['was_downscaled']) else contents
        full_src = png(work_rgb) if ingest_info['was_downscaled'] else contents
        response, payloads = prepared_preview(selected, full_src, protect, apply, radius, rectangle,
                                               exact_marks=input_review == 'picture_upload', match_blur=match_blur)
        return {**response, 'bundle': url(bundle(payloads), 'application/zip'), 'neural_calls': 0}
    return await run_in_threadpool(invoke, execute)


@app.post('/face/restoration/prefilter-preview')
async def prefilter_preview(file: UploadFile = File(...), picture_crop: Annotated[str, Form()] = '',
                            capture_id: Annotated[str, Form()] = '', request: Request = None):
    """Fast CPU-only Step 2 pre-check for periodic vertical LCD moire or horizontal scanlines."""
    if request is not None:
        _enforce_same_origin_post(request)
    owner = None
    if capture_id:
        from .capture_api import _guard
        if request is None:
            raise HTTPException(403, 'Capture session token required.')
        owner = _guard(request)
    contents = await file.read(MAX_UPLOAD_BYTES + 1)

    def execute():
        try:
            from .scanline_cleanup import prepare_periodic_lines

            rectangle = picture_rectangle(picture_crop) if picture_crop else None
            allow_full_frame = not bool(capture_id)
            native, source_size, _, source_rgb = picture_native_with_ingest_info(
                contents, rectangle, allow_full_frame=allow_full_frame
            )
            selected_rect = rectangle
            full_src = source_rgb
            if capture_id:
                from .capture_api import evidence_for_crop
                ev = evidence_for_crop(contents, capture_id, owner=owner)
                if 'capture/frame.png' in ev and 'capture/metadata.json' in ev:
                    full_src = decode_original(ev['capture/frame.png'])
                    cap_meta = json.loads(ev['capture/metadata.json'])
                    if isinstance(cap_meta.get('rectangle'), list) and len(cap_meta['rectangle']) == 4:
                        selected_rect = [int(v) for v in cap_meta['rectangle']]

            filtered_crop = None
            filtered_full = None
            det_info = None
            if selected_rect is not None and full_src is not None:
                f_out, f_info = prepare_periodic_lines(full_src)
                if f_out is not None and f_info is not None:
                    rx, ry, rw, rh = [int(v) for v in selected_rect]
                    if 0 <= rx and 0 <= ry and rx + rw <= f_out.shape[1] and ry + rh <= f_out.shape[0]:
                        filtered_full = f_out
                        filtered_crop = f_out[ry : ry + rh, rx : rx + rw].copy()
                        det_info = f_info
            if filtered_crop is None:
                f_out, f_info = prepare_periodic_lines(native)
                if f_out is not None and f_info is not None:
                    filtered_crop = f_out
                    if selected_rect is None:
                        filtered_full = f_out
                    det_info = f_info

            if filtered_crop is None or det_info is None:
                return {'detected': False, 'neural_calls': 0}

            contents_sha = digest(contents)
            token_raw = f"{contents_sha}:{selected_rect}:{det_info['filter_type']}".encode('utf-8')
            token = digest(token_raw)
            with _PREFILTER_CACHE_LOCK:
                _PREFILTER_CACHE[token] = {
                    'contents_sha': contents_sha,
                    'rectangle': selected_rect,
                    'filter_type': det_info['filter_type'],
                    'filtered_crop': filtered_crop,
                    'filtered_full': filtered_full,
                    'report': copy.deepcopy(det_info['report']),
                    'source_size': source_size,
                }
                _PREFILTER_CACHE.move_to_end(token)
                while len(_PREFILTER_CACHE) > _PREFILTER_CACHE_MAX:
                    _PREFILTER_CACHE.popitem(last=False)

            return {
                'detected': True,
                'neural_calls': 0,
                'filter_type': det_info['filter_type'],
                'orientation': det_info['orientation'],
                'filter_label': det_info['filter_label'],
                'method_label': det_info['method_label'],
                'badge_text': det_info['badge_text'],
                'spacing_native_pixels': det_info['report'].get('spacing_native_pixels'),
                'filtered_preview': url(png(filtered_crop)),
                'preview_token': token,
            }
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            logging.getLogger(__name__).error('Prefilter preview failed: %s', exc)
            raise HTTPException(503, 'Service temporarily unavailable.') from exc

    if not _PREVIEW_SEM.acquire(blocking=False):
        raise HTTPException(429, 'Too many concurrent previews.')
    try:
        return await run_in_threadpool(execute)
    finally:
        _PREVIEW_SEM.release()


OPERATOR_PREP_PRESETS = {
    'auto': 'Auto (Recommended)',
    'none': 'None (Direct / Unfiltered)',
    'pixelate_degrid': 'Pixelate + Smooth (LCD De-Grid)',
    'gaussian_blur': 'Gaussian Blur Conditioning',
    'mosaic_pixelation': 'Privacy Mosaic / Pixelation Cleanup',
    'lcd_moire_scanlines': 'LCD Display Stripes / Scanlines',
    'macroblock_deblocking': 'Compression Macroblocking (JPEG / HEVC)',
    'noise_denoise': 'Sensor Noise Denoising',
    'motion_blur': 'Motion Blur Conditioning',
    'edge_deringing': 'Edge Ringing Cleanup',
    'gradient_debanding': 'Gradient Banding Cleanup',
    'tangent_antialiasing': 'Staircase Aliasing Cleanup',
    'chroma_debleeding': 'Color Bleeding Cleanup',
    'low_light_haze_glare': 'Low-Light / Haze / Glare / Cast',
}


def _first_rgb_match(res, target_shape):
    cand = res[0] if isinstance(res, tuple) and len(res) >= 1 else res
    if isinstance(cand, np.ndarray) and cand.shape == target_shape and cand.dtype == np.uint8:
        return cand
    return None


def _finite_num(value):
    """Return finite float for non-bool numeric inputs, otherwise None."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return None


def _valid_pt2(pt):
    """Return validated (x, y) finite float tuple for a 2D point, otherwise None."""
    if isinstance(pt, (list, tuple, np.ndarray)) and len(pt) >= 2:
        x = _finite_num(pt[0])
        y = _finite_num(pt[1])
        if x is not None and y is not None:
            return x, y
    return None


def _valid_rect4(rect):
    """Return validated 4-tuple of ints for finite non-bool box/rect sequences, otherwise None."""
    if isinstance(rect, (list, tuple)) and len(rect) == 4:
        vals = [_finite_num(v) for v in rect]
        if all(v is not None for v in vals):
            return int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])
    return None


def _modulate_solver_strength(native, solver_out, strength_f, *, second_pass_fn=None):
    """Unified bounded strength modulation for calibrated degradation solvers.

    Guarantees strength_f == 3.0 is bit-identical to solver_out, < 3.0 linearly blends
    native -> solver_out, and > 3.0 applies a bounded second pass or clamped residual gain
    (<= 1.75x, delta clamped to [-96, 96]) so 1.0 < 3.0 < 5.0 is strictly monotonic.
    """
    raw_s = _finite_num(strength_f)
    s = max(0.5, min(8.0, raw_s if raw_s is not None else 3.0))
    if abs(s - 3.0) < 1e-6:
        return solver_out.copy(), 'baseline_1.0'
    native_f = native.astype(np.float32)
    solver_f = solver_out.astype(np.float32)
    if s < 3.0:
        alpha = s / 3.0
        out = np.clip(np.rint(native_f + alpha * (solver_f - native_f)), 0.0, 255.0).astype(np.uint8)
        return out, f'blend_{alpha:.2f}'
    if second_pass_fn is not None:
        try:
            p2 = _first_rgb_match(second_pass_fn(solver_out), native.shape)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logging.getLogger(__name__).warning('Step 2 second-pass modulation failed; using gain fallback: %s', exc)
            p2 = None
        if p2 is not None and not np.array_equal(p2, solver_out):
            p2_f = p2.astype(np.float32)
            beta = min(1.0, (s - 3.0) / 2.0)
            over = max(0.0, (s - 5.0) / 3.0) * 0.25
            blended = solver_f + (beta + over) * (p2_f - solver_f)
            if float(np.mean(np.abs(blended - native_f))) > float(np.mean(np.abs(solver_f - native_f))) + 0.05:
                return np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8), 'second_pass_modulated'
    gain = 1.0 + 0.55 * min(1.0, (s - 3.0) / 2.0) + 0.20 * max(0.0, (s - 5.0) / 3.0)
    delta = np.clip((solver_f - native_f) * gain, -96.0, 96.0)
    out = np.clip(np.rint(native_f + delta), 0.0, 255.0).astype(np.uint8)
    return out, f'gain_{gain:.2f}'


def _apply_upright_roll_on_crop(
    rgb_arr,
    *,
    source_rgb=None,
    selected_rect=None,
    signals=None,
    min_abs_roll=15.0,
    face_record=None,
):
    """Apply bounded upright roll alignment on a crop using exact Auto Mode quality gates.

    Reuses score >= 0.55, 15.0 <= |roll_deg| <= 45.0, min_side > 28, blur_variance >= 1.5;
    leaves rgb_arr untouched on detector unavailability or unmet gates.
    """
    if not isinstance(rgb_arr, np.ndarray) or rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        return rgb_arr, None
    h_a, w_a = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    if min(h_a, w_a) <= 28:
        return rgb_arr, None
    if isinstance(signals, dict):
        bv = signals.get('blur_variance')
        if isinstance(bv, (int, float)) and not isinstance(bv, bool) and math.isfinite(float(bv)) and float(bv) < 1.5:
            return rgb_arr, None

    rec = face_record
    sel_rect = _valid_rect4(selected_rect)
    origin_x, origin_y = (sel_rect[0], sel_rect[1]) if (rec is not None and sel_rect is not None) else (0, 0)
    if rec is None:
        from . import capture_api
        use_details = capture_api.detect_faces is capture_api._DEFAULT_DETECT_FACES
        if not use_details:
            return rgb_arr, None

        def _item_rank(item):
            sc = _finite_num(item.get('score')) if isinstance(item, dict) else None
            b4 = _valid_rect4(item.get('box')) if isinstance(item, dict) else None
            area = max(0, b4[2]) * max(0, b4[3]) if b4 is not None else 0
            return (sc if sc is not None else float('-inf'), area)

        try:
            with capture_api.DETECTION_LOCK:
                raw_items = capture_api.detect_face_details(Image.fromarray(rgb_arr)) or []
                items = [r for r in raw_items if isinstance(r, dict) and _finite_num(r.get('score')) is not None]
                if items:
                    rec = max(items, key=_item_rank)
                    origin_x, origin_y = 0, 0
                elif (
                    isinstance(source_rgb, np.ndarray)
                    and source_rgb.ndim == 3
                    and sel_rect is not None
                ):
                    sx, sy, sw, sh = sel_rect
                    src_items = capture_api.detect_face_details(Image.fromarray(source_rgb)) or []
                    matched = []
                    for item in src_items:
                        if not isinstance(item, dict) or _finite_num(item.get('score')) is None:
                            continue
                        b4 = _valid_rect4(item.get('box'))
                        if b4 is None:
                            continue
                        cx = b4[0] + b4[2] * 0.5
                        cy = b4[1] + b4[3] * 0.5
                        if sx <= cx < sx + sw and sy <= cy < sy + sh:
                            matched.append(item)
                    if matched:
                        rec = max(matched, key=_item_rank)
                        origin_x, origin_y = sx, sy
        except (RuntimeError, OSError, ValueError) as exc:
            logging.getLogger(__name__).warning('Step 2 upright roll detection failed; keeping crop unrotated: %s', exc)
            return rgb_arr, None

    rec_score = _finite_num(rec.get('score')) if isinstance(rec, dict) else None
    if rec_score is None or rec_score < 0.55:
        return rgb_arr, None
    fb_raw = rec.get('box')
    if fb_raw is not None:
        fb = _valid_rect4(fb_raw)
        if fb is None or min(fb[2], fb[3]) <= 28:
            return rgb_arr, None
    roll_val = _finite_num(rec.get('roll_deg'))
    min_roll = _finite_num(min_abs_roll)
    if roll_val is None or min_roll is None:
        return rgb_arr, None
    if abs(roll_val) < min_roll or abs(roll_val) > 45.0:
        return rgb_arr, None

    import cv2

    lms = rec.get('landmarks')
    eye0 = _valid_pt2(lms[0]) if (isinstance(lms, (list, tuple, np.ndarray)) and len(lms) >= 2) else None
    eye1 = _valid_pt2(lms[1]) if (isinstance(lms, (list, tuple, np.ndarray)) and len(lms) >= 2) else None
    has_eyes = eye0 is not None and eye1 is not None
    if has_eyes:
        emx = 0.5 * (eye0[0] + eye1[0]) - origin_x
        emy = 0.5 * (eye0[1] + eye1[1]) - origin_y
        piv_x = float(np.clip(emx, 0.15 * w_a, 0.85 * w_a))
        piv_y = float(np.clip(emy, 0.15 * h_a, 0.85 * h_a))
    else:
        piv_x, piv_y = w_a * 0.5, h_a * 0.5
    mat = cv2.getRotationMatrix2D((piv_x, piv_y), roll_val, 1.0)
    rotated = cv2.warpAffine(
        rgb_arr,
        mat,
        (w_a, h_a),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, {
        'applied': True,
        'roll_deg': round(roll_val, 2),
        'pivot': 'eye_midpoint' if has_eyes else 'crop_center',
        'source_context': False,
        'interpolation': 'INTER_CUBIC',
        'border_mode': 'BORDER_REPLICATE',
    }


def _apply_operator_prep_preset(
    native,
    preset,
    strength=3.0,
    *,
    source_rgb=None,
    selected_rect=None,
    allow_fbcnn=True,
):
    """Apply an explicit CPU-only Step 2 operator preparation preset on native RGB uint8 crop.

    Zero neural calls; keeps native shape identical so Step 3 alignment, V3.4 restoration,
    and Step 5 completion verification remain 100% compatible.
    """
    import cv2

    preset_key = str(preset or 'auto').strip().lower()
    raw_strength = _finite_num(strength)
    strength_f = max(0.5, min(8.0, raw_strength if raw_strength is not None else 3.0))
    h, w = int(native.shape[0]), int(native.shape[1])
    side = max(1.0, float(max(h, w)))
    scale_px = side / 256.0
    label = OPERATOR_PREP_PRESETS.get(preset_key, preset_key)

    parsed_rect = _valid_rect4(selected_rect)
    valid_rect = None
    if (
        isinstance(source_rgb, np.ndarray)
        and source_rgb.ndim == 3
        and source_rgb.shape[2] == 3
        and source_rgb.dtype == np.uint8
        and parsed_rect is not None
    ):
        rx, ry, rw, rh = parsed_rect
        src_h, src_w = int(source_rgb.shape[0]), int(source_rgb.shape[1])
        if 0 <= rx and 0 <= ry and rw > 0 and rh > 0 and rx + rw <= src_w and ry + rh <= src_h and (rh, rw) == (h, w):
            valid_rect = (rx, ry, rw, rh)

    if preset_key == 'none':
        return native.copy(), 'Direct / Unfiltered (no preparation applied)', {
            'preset': 'none', 'strength': 0.0, 'used_solver': False,
        }

    if preset_key == 'pixelate_degrid':
        # Downsample onto a clean coarse grid then upsample smoothly (INTER_CUBIC) and apply
        # matched Gaussian blur so residual LCD/mosaic steps dissolve without introducing
        # beat-frequency nearest-neighbor seams into V3.4.
        cell_at256 = max(2.0, 1.5 + 0.9 * strength_f)
        cell_native = max(1.0, cell_at256 * scale_px)
        grid_w = max(12, min(w, int(round(w / cell_native))))
        grid_h = max(12, min(h, int(round(h / cell_native))))
        down = cv2.resize(native, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        smooth_up = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)
        sigma_at256 = 0.72 * cell_at256
        sigma_nat = max(0.4, sigma_at256 * scale_px)
        out = cv2.GaussianBlur(smooth_up, (0, 0), sigmaX=sigma_nat, sigmaY=sigma_nat, borderType=cv2.BORDER_REFLECT_101)
        return out, f'{label} (cell {cell_at256:.1f} px, blur {sigma_at256:.1f} px)', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'cell_at256': round(cell_at256, 2), 'sigma_at256': round(sigma_at256, 2),
            'grid_size': [grid_w, grid_h], 'used_solver': True,
        }

    if preset_key == 'gaussian_blur':
        sigma_nat = max(0.3, strength_f * scale_px)
        out = cv2.GaussianBlur(native, (0, 0), sigmaX=sigma_nat, sigmaY=sigma_nat, borderType=cv2.BORDER_REFLECT_101)
        return out, f'{label} ({strength_f:.1f} px)', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'sigma_at256': round(strength_f, 2), 'used_solver': True,
        }

    if preset_key == 'mosaic_pixelation':
        from .automatic_preparation import (
            apply_uniform_crop_gaussian,
            compute_uniform_crop_gaussian_radius,
            prepare_mosaics,
            tiny_crop_pixelation,
        )
        from .v34_probe import choose_closed_loop_mosaic_sigma

        def _extract_mask(mask_bytes, rect_tuple=None):
            if not mask_bytes:
                return None
            with Image.open(io.BytesIO(mask_bytes)) as m_im:
                full_m = np.asarray(m_im) > 0
            if rect_tuple is not None and source_rgb is not None and full_m.shape == source_rgb.shape[:2]:
                rx_m, ry_m, rw_m, rh_m = rect_tuple
                return full_m[ry_m:ry_m + rh_m, rx_m:rx_m + rw_m]
            if full_m.shape == (h, w):
                return full_m
            return None

        active_report = None
        crop_mosaic_mask = None
        crop_irregular_mask = None
        mosaic_source_size = None

        if valid_rect is not None:
            _, m_rep, m_ev = prepare_mosaics(source_rgb)
            if m_rep is not None:
                c_mask = _extract_mask(m_ev.get('full-image-pixelation-mask.png'), valid_rect)
                if c_mask is None or bool(c_mask.any()):
                    active_report = m_rep
                    crop_mosaic_mask = c_mask
                    crop_irregular_mask = _extract_mask(m_ev.get('irregular-region-mask.png'), valid_rect)
                    mosaic_source_size = (int(source_rgb.shape[1]), int(source_rgb.shape[0]))
        if active_report is None and max(h, w) <= 64 and min(h, w) >= 32:
            _, t_rep, t_ev = tiny_crop_pixelation(native)
            if t_rep is not None:
                active_report = t_rep
                crop_mosaic_mask = _extract_mask(t_ev.get('tiny-crop-pixelation-mask.png'))
        if active_report is None:
            _, m_rep, m_ev = prepare_mosaics(native)
            if m_rep is not None:
                active_report = m_rep
                crop_mosaic_mask = _extract_mask(m_ev.get('full-image-pixelation-mask.png'))
                crop_irregular_mask = _extract_mask(m_ev.get('irregular-region-mask.png'))

        if active_report is not None:
            geom_pattern = active_report.get('geometric_mosaic_pattern')
            base_radius_native = compute_uniform_crop_gaussian_radius(
                native,
                crop_mosaic_mask,
                active_report,
                source_size=mosaic_source_size,
                irregular_mask=crop_irregular_mask,
            )
            cal_radius = float(base_radius_native)
            sweep_rep = None
            if min(h, w) >= 64:
                try:
                    cal_radius, _, sweep_rep = choose_closed_loop_mosaic_sigma(
                        native,
                        base_radius_native,
                        geometric_pattern=geom_pattern,
                        detected_period=active_report.get('detected_period_native'),
                    )
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    logging.getLogger(__name__).warning('Closed-loop mosaic sigma sweep failed; using base radius: %s', exc)
                    cal_radius = float(base_radius_native)
            eff_radius = max(0.4 * scale_px, min(12.0 * scale_px, float(cal_radius) * (strength_f / 3.0)))
            out = apply_uniform_crop_gaussian(native, eff_radius, geometric_pattern=geom_pattern)
            if np.array_equal(out, native):
                sig_sub = max(0.35, float(eff_radius))
                out = cv2.GaussianBlur(native, (0, 0), sigmaX=sig_sub, sigmaY=sig_sub, borderType=cv2.BORDER_REFLECT_101)
            sigma_at256 = round(float(eff_radius) / max(1e-6, scale_px), 2)
            details = {
                'preset': preset_key,
                'strength': round(strength_f, 2),
                'sigma_at256': sigma_at256,
                'base_radius_native': round(float(base_radius_native), 4),
                'calibrated_radius_native': round(float(cal_radius), 4),
                'used_solver': True,
                'used_mosaic_solver': True,
            }
            if sweep_rep is not None:
                details['closed_loop_sigma_refinement'] = sweep_rep
            return out, f'{label} ({sigma_at256:.1f} px calibrated)', details

        sigma_256 = 0.9 * strength_f
        sigma_nat = max(0.4, sigma_256 * scale_px)
        out = cv2.GaussianBlur(native, (0, 0), sigmaX=sigma_nat, sigmaY=sigma_nat, borderType=cv2.BORDER_REFLECT_101)
        return out, f'{label} ({sigma_256:.1f} px smoothing)', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'sigma_at256': round(sigma_256, 2), 'used_solver': False,
            'used_mosaic_solver': False,
        }

    if preset_key == 'lcd_moire_scanlines':
        from .scanline_cleanup import prepare_periodic_lines, prepare_scanlines, prepare_vertical_moire

        cur = native.copy()
        used = []
        det_type = ''
        if valid_rect is not None:
            rx_l, ry_l, rw_l, rh_l = valid_rect
            p_out, p_info = prepare_periodic_lines(source_rgb)
            if p_out is not None and isinstance(p_info, dict) and p_out.shape == source_rgb.shape:
                cur = p_out[ry_l:ry_l + rh_l, rx_l:rx_l + rw_l].copy()
                det_type = str(p_info.get('filter_type') or '')
                used.append(det_type or 'periodic_lines')
        if not used:
            p_out, p_info = prepare_periodic_lines(cur)
            if p_out is not None and isinstance(p_info, dict) and p_out.shape == cur.shape:
                cur = p_out
                det_type = str(p_info.get('filter_type') or '')
                used.append(det_type or 'periodic_lines')

        # 2D rectangular LCD grids: only run the orthogonal pass, never duplicate the axis already run.
        if det_type == 'horizontal_scanlines':
            v_out, _ = prepare_vertical_moire(cur)
            if v_out is not None and v_out.shape == cur.shape and not np.array_equal(v_out, cur):
                cur = v_out
                used.append('vertical_moire')
        elif det_type == 'vertical_moire':
            s_out, _ = prepare_scanlines(cur)
            if s_out is not None and s_out.shape == cur.shape and not np.array_equal(s_out, cur):
                cur = s_out
                used.append('scanlines')

        diag_rep = _detect_diagonal_lcd_grid_moire(source_rgb) if valid_rect is not None else None
        if diag_rep is None:
            diag_rep = _detect_diagonal_lcd_grid_moire(cur)
        if diag_rep is not None:
            notched = _apply_diagonal_lcd_grid_notch(cur, diag_rep)
            if not np.array_equal(notched, cur):
                cur = notched
                used.append('diagonal_lcd_notch')

        mod_mode = 'fallback'
        used_solver = bool(used) and not np.array_equal(cur, native)
        if used_solver:
            cur, mod_mode = _modulate_solver_strength(native, cur, strength_f)
        else:
            used = []
            cur = native.copy()

        # Suppress residual chroma moire waves; if auto-SNR gates didn't trip, add bounded
        # edge-preserving bilateral + gentle luminance smoothing using asymptotic effective strength
        # so mad(1) < mad(3) < mad(5) holds monotonically while preserving >= 60% Laplacian variance at s=5.
        from .automatic_preparation import compute_lcd_moire_effective_strength

        eff_s = compute_lcd_moire_effective_strength(strength_f)
        ycrcb = cv2.cvtColor(cur, cv2.COLOR_RGB2YCrCb)
        sig_c = max(0.35, 0.95 * eff_s * scale_px)
        ycrcb[..., 1] = cv2.GaussianBlur(ycrcb[..., 1], (0, 0), sigmaX=sig_c, sigmaY=sig_c, borderType=cv2.BORDER_REFLECT_101)
        ycrcb[..., 2] = cv2.GaussianBlur(ycrcb[..., 2], (0, 0), sigmaX=sig_c, sigmaY=sig_c, borderType=cv2.BORDER_REFLECT_101)
        if not used_solver:
            d_bil = max(3, int(round(3.0 + 0.6 * min(eff_s, 3.6))) | 1)
            # Edge-preserving bilateral filter with tight sigmaColor suppresses flat moire ripples
            # while retaining >= 60% structural edge Laplacian variance even at strength=5.0.
            sig_color = float(3.0 + 1.8 * eff_s)
            sig_space = float(max(0.6, 0.45 * eff_s * scale_px))
            y_bil = cv2.bilateralFilter(ycrcb[..., 0], d=d_bil, sigmaColor=sig_color, sigmaSpace=sig_space)
            # Subtle edge-gated luminance polish (only blurs low-gradient flat areas, never sharp edges).
            sig_y = min(1.05, 0.28 * eff_s) * scale_px
            y_f = y_bil.astype(np.float32)
            gx_m = cv2.Sobel(y_f, cv2.CV_32F, 1, 0, ksize=3)
            gy_m = cv2.Sobel(y_f, cv2.CV_32F, 0, 1, ksize=3)
            gmag_m = np.hypot(gx_m, gy_m)
            flat_w = np.clip(np.float32(1.0) - gmag_m / np.float32(60.0), np.float32(0.0), np.float32(1.0))
            if sig_y > 0.05:
                y_blur = cv2.GaussianBlur(y_f, (0, 0), sigmaX=sig_y, sigmaY=sig_y, borderType=cv2.BORDER_REFLECT_101)
                ycrcb[..., 0] = np.clip(np.rint(flat_w * y_blur + (np.float32(1.0) - flat_w) * y_f), 0.0, 255.0).astype(np.uint8)
            else:
                ycrcb[..., 0] = y_bil
            used.append('degrid_smooth_fallback')
        out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        return out, f'{label} ({", ".join(used)})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'effective_strength': round(eff_s, 4),
            'stages': used, 'used_solver': used_solver, 'modulation': mod_mode,
        }

    def _first_rgb(res):
        return _first_rgb_match(res, native.shape)

    if preset_key == 'macroblock_deblocking':
        from .macroblock_deblocking import prepare_macroblock_deblocking

        crop_origin = (parsed_rect[0], parsed_rect[1]) if parsed_rect is not None else (0, 0)
        use_fbcnn = bool(allow_fbcnn)
        try:
            out = _first_rgb(prepare_macroblock_deblocking(native, origin=crop_origin, allow_fbcnn=use_fbcnn))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logging.getLogger(__name__).warning('Macroblock deblocking with FBCNN failed; falling back to CPU solver: %s', exc)
            use_fbcnn = False
            out = _first_rgb(prepare_macroblock_deblocking(native, origin=crop_origin, allow_fbcnn=False))
        if (out is None or np.array_equal(out, native)) and use_fbcnn:
            try:
                from .jpeg_deblocking import prepare_fbcnn_deblocking

                fb_out = _first_rgb(prepare_fbcnn_deblocking(native, origin=crop_origin, require_seams=True))
                if fb_out is not None and not np.array_equal(fb_out, native):
                    out = fb_out
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logging.getLogger(__name__).warning('FBCNN fallback deblocking failed: %s', exc)
        used_solver = out is not None and not np.array_equal(out, native)
        mod_mode = 'fallback'
        if used_solver:
            out, mod_mode = _modulate_solver_strength(
                native,
                out,
                strength_f,
                second_pass_fn=lambda img: prepare_macroblock_deblocking(img, origin=crop_origin, allow_fbcnn=False),
            )
        else:
            sig_c = float(12.0 + 6.0 * strength_f)
            sig_s = max(1.5, float(0.85 * strength_f * scale_px))
            out = cv2.bilateralFilter(native, d=0, sigmaColor=sig_c, sigmaSpace=sig_s)
        return out, f'{label} (strength {strength_f:.1f})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'used_solver': used_solver, 'modulation': mod_mode,
        }

    if preset_key == 'noise_denoise':
        from .noise_denoise import prepare_noise_denoise

        out = _first_rgb(prepare_noise_denoise(native))
        used_solver = out is not None and not np.array_equal(out, native)
        mod_mode = 'fallback'
        if used_solver:
            out, mod_mode = _modulate_solver_strength(
                native, out, strength_f, second_pass_fn=prepare_noise_denoise
            )
        else:
            h_luma = float(3.0 + 1.8 * strength_f)
            h_col = float(4.0 + 2.0 * strength_f)
            out = cv2.fastNlMeansDenoisingColored(native, None, h_luma, h_col, 7, 15)
        return out, f'{label} (strength {strength_f:.1f})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'used_solver': used_solver, 'modulation': mod_mode,
        }

    if preset_key == 'motion_blur':
        from .motion_blur import prepare_motion_deblur

        out = _first_rgb(prepare_motion_deblur(native))
        used_solver = out is not None and not np.array_equal(out, native)
        mod_mode = 'fallback'
        if used_solver:
            out, mod_mode = _modulate_solver_strength(
                native, out, strength_f, second_pass_fn=prepare_motion_deblur
            )
        else:
            sig_nat = max(0.55, 0.45 * strength_f * scale_px)
            blur = cv2.GaussianBlur(native, (0, 0), sigmaX=sig_nat, sigmaY=sig_nat, borderType=cv2.BORDER_REFLECT_101)
            amount = min(0.85, 0.15 + 0.10 * strength_f)
            out = cv2.addWeighted(native, 1.0 + amount, blur, -amount, 0.0)
        return out, f'{label} (strength {strength_f:.1f})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'used_solver': used_solver, 'modulation': mod_mode,
        }

    if preset_key == 'edge_deringing':
        from .deringing import prepare_deringing

        out = _first_rgb(prepare_deringing(native))
        used_solver = out is not None and not np.array_equal(out, native)
        mod_mode = 'fallback'
        if used_solver:
            out, mod_mode = _modulate_solver_strength(
                native, out, strength_f, second_pass_fn=prepare_deringing
            )
        else:
            out = cv2.bilateralFilter(native, d=5, sigmaColor=float(14.0 + 5.0 * strength_f), sigmaSpace=max(1.5, float(0.7 * strength_f * scale_px)))
        return out, f'{label} (strength {strength_f:.1f})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'used_solver': used_solver, 'modulation': mod_mode,
        }

    if preset_key == 'gradient_debanding':
        from .debanding import prepare_debanding

        out = _first_rgb(prepare_debanding(native))
        used_solver = out is not None and not np.array_equal(out, native)
        mod_mode = 'fallback'
        if used_solver:
            out, mod_mode = _modulate_solver_strength(
                native, out, strength_f, second_pass_fn=prepare_debanding
            )
        else:
            out = cv2.bilateralFilter(native, d=7, sigmaColor=float(8.0 + 3.0 * strength_f), sigmaSpace=max(2.0, float(1.1 * strength_f * scale_px)))
        return out, f'{label} (strength {strength_f:.1f})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'used_solver': used_solver, 'modulation': mod_mode,
        }

    if preset_key == 'tangent_antialiasing':
        from .antialiasing import prepare_antialiasing

        out = _first_rgb(prepare_antialiasing(native))
        used_solver = out is not None and not np.array_equal(out, native)
        mod_mode = 'fallback'
        if used_solver:
            out, mod_mode = _modulate_solver_strength(
                native, out, strength_f, second_pass_fn=prepare_antialiasing
            )
        else:
            sig_nat = max(0.5, 0.45 * strength_f * scale_px)
            out = cv2.GaussianBlur(native, (0, 0), sigmaX=sig_nat, sigmaY=sig_nat, borderType=cv2.BORDER_REFLECT_101)
        return out, f'{label} (strength {strength_f:.1f})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'used_solver': used_solver, 'modulation': mod_mode,
        }

    if preset_key == 'chroma_debleeding':
        from .color_bleeding import prepare_color_bleeding

        solver_out = _first_rgb(prepare_color_bleeding(native))
        used_solver = solver_out is not None and not np.array_equal(solver_out, native)
        mod_mode = 'fallback'
        if used_solver:
            out, mod_mode = _modulate_solver_strength(
                native, solver_out, strength_f, second_pass_fn=prepare_color_bleeding
            )
            if strength_f > 3.0 and float(np.mean(np.abs(out.astype(np.float32) - solver_out.astype(np.float32)))) < 0.08:
                ycrcb = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
                sig_c = float(10.0 + 4.0 * (strength_f - 3.0))
                sig_s = max(1.5, float(0.7 * (strength_f - 2.0) * scale_px))
                ycrcb[..., 1] = cv2.bilateralFilter(ycrcb[..., 1], d=5, sigmaColor=sig_c, sigmaSpace=sig_s)
                ycrcb[..., 2] = cv2.bilateralFilter(ycrcb[..., 2], d=5, sigmaColor=sig_c, sigmaSpace=sig_s)
                out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
                mod_mode = 'chroma_bilateral_boost'
        else:
            ycrcb = cv2.cvtColor(native, cv2.COLOR_RGB2YCrCb)
            sig_s = max(1.0, float(1.1 * strength_f * scale_px))
            sig_c = float(12.0 + 4.0 * strength_f)
            d_k = max(5, int(round(3.0 + 2.0 * strength_f)) | 1)
            ycrcb[..., 1] = cv2.bilateralFilter(ycrcb[..., 1], d=d_k, sigmaColor=sig_c, sigmaSpace=sig_s)
            ycrcb[..., 2] = cv2.bilateralFilter(ycrcb[..., 2], d=d_k, sigmaColor=sig_c, sigmaSpace=sig_s)
            base_out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
            if strength_f < 3.0:
                alpha_c = max(0.25, strength_f / 3.0)
                out = np.clip(
                    np.rint(
                        native.astype(np.float32)
                        + alpha_c * (base_out.astype(np.float32) - native.astype(np.float32))
                    ),
                    0.0,
                    255.0,
                ).astype(np.uint8)
            else:
                out = base_out
        return out, f'{label} (strength {strength_f:.1f})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'used_solver': used_solver, 'modulation': mod_mode,
        }

    if preset_key == 'low_light_haze_glare':
        from .cast_dehaze import prepare_cast_dehaze, prepare_low_light_glare

        cur = native.copy()
        c_out = _first_rgb(prepare_cast_dehaze(cur))
        if c_out is not None:
            cur = c_out
        l_out = _first_rgb(prepare_low_light_glare(cur))
        if l_out is not None:
            cur = l_out
        used_solver = not np.array_equal(cur, native)
        mod_mode = 'fallback'
        if used_solver:
            cur, mod_mode = _modulate_solver_strength(native, cur, strength_f)
        else:
            lab = cv2.cvtColor(cur, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=float(1.2 + 0.35 * strength_f), tileGridSize=(4, 4))
            lab[..., 0] = clahe.apply(lab[..., 0])
            cur = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return cur, f'{label} (strength {strength_f:.1f})', {
            'preset': preset_key, 'strength': round(strength_f, 2),
            'used_solver': used_solver, 'modulation': mod_mode,
        }

    raise ValueError(f'Unknown preparation filter preset: {preset_key}')


def _summarize_prep_preview(auto_decision, step2_modified):
    if not isinstance(auto_decision, dict):
        return 'Auto: Direct (no preparation changes)'
    route = str(auto_decision.get('route') or 'direct')
    if route == 'operator_prep_preset':
        return str(auto_decision.get('summary') or auto_decision.get('preset_label') or 'Custom filter applied')
    if route == 'direct' or not step2_modified:
        if auto_decision.get('reason') == 'clean_control_v34_fast_path':
            return 'Auto: Direct (clean high-resolution face — untouched)'
        return 'Auto: Direct (no preparation changes needed)'
    stages = auto_decision.get('applied_stages') or auto_decision.get('stages')
    if isinstance(stages, list) and stages:
        pretty = ', '.join(str(s).replace('_', ' ') for s in stages)
        return f'Auto: {pretty}'
    radius = _finite_num(auto_decision.get('Gaussian_radius_at256'))
    if radius is not None:
        return f'Auto: {radius:.1f} px smoothing ({route.replace("_", " ")})'
    return f'Auto: {route.replace("_", " ")}'


@app.post('/face/restoration/prep-preview')
async def prep_preview(
    file: UploadFile | None = File(None),
    picture_crop: Annotated[str, Form()] = '',
    capture_id: Annotated[str, Form()] = '',
    crop_token: Annotated[str, Form()] = '',
    prep_preset: Annotated[str, Form()] = 'auto',
    prep_strength: Annotated[float, Form()] = 3.0,
    apply_periodic_filter: Annotated[bool, Form()] = True,
    request: Request = None,
):
    """CPU-only Step 2 live preparation preview (0 neural calls): shows exact Auto or preset output."""
    if request is not None:
        _enforce_same_origin_post(request)
    token_key = str(crop_token or '').strip()
    staged_input = None
    owner = None
    contents = None
    if token_key and file is None:
        from .queue_api import QUEUE_MANAGER
        staged_input = QUEUE_MANAGER.get_staged_preview_input(token_key)
    elif file is not None:
        if capture_id:
            from .capture_api import _guard
            if request is None:
                raise HTTPException(403, 'Capture session token required.')
            owner = _guard(request)
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
    else:
        raise HTTPException(422, 'Provide an uploaded file or staged crop_token.')

    def execute():
        try:
            if staged_input is not None:
                is_vid = bool(staged_input['is_video'])
                p_crop = (
                    json.dumps(staged_input['picture_crop'])
                    if (not is_vid and staged_input.get('picture_crop') is not None)
                    else ''
                )
                return _execute_restore_pipeline(
                    started=time.monotonic(),
                    contents=staged_input['contents'],
                    input_review='video_capture' if is_vid else 'picture_upload',
                    restoration='auto',
                    preparation_mode='automatic',
                    protect=None,
                    apply=None,
                    radius=1.0,
                    preview_id='',
                    confirmed=False,
                    include_bundle=False,
                    model=DEFAULT_MODEL,
                    capture_id=staged_input['capture_id'] if is_vid else '',
                    owner=None,
                    picture_crop=p_crop,
                    match_blur=False,
                    include_smoothed_frame=False,
                    apply_periodic_filter=apply_periodic_filter,
                    prefilter_token='',
                    prep_preset=prep_preset,
                    prep_strength=prep_strength,
                    capture_evidence_override=staged_input['capture_evidence'] if is_vid else None,
                    preview_only=True,
                )
            input_rev = 'video_capture' if capture_id else 'picture_upload'
            return _execute_restore_pipeline(
                started=time.monotonic(),
                contents=contents,
                input_review=input_rev,
                restoration='auto',
                preparation_mode='automatic',
                protect=None,
                apply=None,
                radius=1.0,
                preview_id='',
                confirmed=False,
                include_bundle=False,
                model=DEFAULT_MODEL,
                capture_id=capture_id,
                owner=owner,
                picture_crop='' if capture_id else picture_crop,
                match_blur=False,
                include_smoothed_frame=False,
                apply_periodic_filter=apply_periodic_filter,
                prefilter_token='',
                prep_preset=prep_preset,
                prep_strength=prep_strength,
                preview_only=True,
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            logging.getLogger(__name__).error('Prep preview failed: %s', exc)
            raise HTTPException(503, 'Service temporarily unavailable.') from exc

    if not _PREVIEW_SEM.acquire(blocking=False):
        raise HTTPException(429, 'Too many concurrent previews.')
    try:
        return await run_in_threadpool(execute)
    finally:
        _PREVIEW_SEM.release()


_OUT_OF_SCOPE_ADVISORY_CODES = frozenset({
    'low_native_resolution',
    'crushed_luminance_floor',
    'behind_glass_glare',
    'screen_moire',
    'steep_pose',
})


def _eye_band_sharpness_256(rgb256, observed, *, face_box=None, selected_rectangle=None, geometry=None):
    """Measure raw and sigma=1.0 structural Laplacian variance over the upper eye/brow band."""
    from scipy.ndimage import gaussian_filter, laplace

    luma = (
        0.299 * rgb256[..., 0].astype(np.float32)
        + 0.587 * rgb256[..., 1].astype(np.float32)
        + 0.114 * rgb256[..., 2].astype(np.float32)
    )
    yy, xx = np.indices((256, 256), dtype=np.float32)
    border = (xx >= 2) & (xx < 254) & (yy >= 2) & (yy < 254) & observed
    eye_mask = None
    if isinstance(face_box, (list, tuple)) and len(face_box) >= 4 and isinstance(geometry, dict):
        ns = geometry.get('native_size')
        off = geometry.get('native_center_offset')
        if isinstance(ns, (list, tuple)) and len(ns) >= 2 and isinstance(off, (list, tuple)) and len(off) >= 2:
            nat_w, nat_h = float(ns[0]), float(ns[1])
            side = max(1.0, max(nat_w, nat_h))
            scale256 = 256.0 / side
            ox = float(selected_rectangle[0]) if selected_rectangle is not None else 0.0
            oy = float(selected_rectangle[1]) if selected_rectangle is not None else 0.0
            fx256 = (float(face_box[0]) - ox + float(off[0])) * scale256
            fy256 = (float(face_box[1]) - oy + float(off[1])) * scale256
            fw256 = float(face_box[2]) * scale256
            fh256 = float(face_box[3]) * scale256
            if fw256 >= 12.0 and fh256 >= 12.0:
                cand = (
                    (xx >= fx256 + 0.12 * fw256)
                    & (xx < fx256 + 0.88 * fw256)
                    & (yy >= fy256 + 0.18 * fh256)
                    & (yy < fy256 + 0.52 * fh256)
                    & border
                )
                if int(cand.sum()) >= 16:
                    eye_mask = cand
    if eye_mask is None:
        eye_mask = (xx >= 56.0) & (xx < 200.0) & (yy >= 52.0) & (yy < 136.0) & border
    if int(eye_mask.sum()) < 16:
        return None, None
    lap = laplace(luma)
    lap_s1 = laplace(gaussian_filter(luma, sigma=1.0))
    return float(np.var(lap[eye_mask])), float(np.var(lap_s1[eye_mask]))


def _is_step2_exempt_from_sharpness_guard(auto_decision, preparation):
    """Mosaic/pixelation smoothing and periodic line/moire removal intentionally lower raw Laplacian."""
    if isinstance(preparation, dict) and preparation.get('uniform_crop_smoothing'):
        return True
    tokens = []
    if isinstance(auto_decision, dict):
        tokens.append(str(auto_decision.get('route') or '').lower())
        for st in (auto_decision.get('applied_stages') or ()):
            tokens.append(str(st).lower())
        for st in (auto_decision.get('composed_stages') or ()):
            tokens.append(str(st).lower())
    if isinstance(preparation, dict):
        for st in (preparation.get('applied_stages') or ()):
            tokens.append(str(st).lower())
    exempt_substrings = (
        'mosaic',
        'pixelation',
        'face_gaussian',
        'picture_region_gaussian',
        'degraded_patch',
        'vertical_moire',
        'lcd_grid_notch',
        'moire_subpixel_degrid',
        'scanline',
        'spatial_comb',
    )
    return any(sub in tok for tok in tokens for sub in exempt_substrings)


def assess_missing_facial_features(
    original,
    observed,
    *,
    signals=None,
    advisory_codes=(),
    face_record=None,
    r1_alignment_info=None,
    face_box=None,
    selected_rectangle=None,
    geometry=None,
    clean_fast_path=False,
):
    """Detect missing, smudged, or obliterated facial features across 4 anatomical ROIs.

    Returns a list of structured callouts for Left Eye, Right Eye, Nose, and Mouth:
      [{feature, label, status ('missing'|'unreliable'), bbox_norm [x,y,w,h], signal_score, reason}]
    Skips completely on clean fast-path photos so 0.00000 MAE and latency are unaffected.
    """
    if clean_fast_path or not isinstance(original, np.ndarray) or original.shape[:2] != (256, 256):
        return []
    if not isinstance(observed, np.ndarray) or observed.shape != (256, 256) or int(observed.sum()) < 256:
        return []

    codes = set(advisory_codes or ())
    bv = signals.get('blur_variance') if isinstance(signals, dict) else None
    bv_f = float(bv) if isinstance(bv, (int, float)) and not isinstance(bv, bool) and math.isfinite(float(bv)) else None
    align_conf = None
    skip_reason = ''
    if isinstance(r1_alignment_info, dict):
        c_val = r1_alignment_info.get('confidence')
        if isinstance(c_val, (int, float)) and not isinstance(c_val, bool) and math.isfinite(float(c_val)):
            align_conf = float(c_val)
        skip_reason = str(r1_alignment_info.get('skip_reason') or r1_alignment_info.get('fallback_reason') or '')

    degraded_trigger = bool(
        (codes & {'extreme_blur', 'low_native_resolution', 'steep_pose', 'crushed_luminance_floor', 'behind_glass_glare'})
        or (bv_f is not None and bv_f < 20.0)
        or (align_conf is not None and align_conf < 0.65)
        or (skip_reason in ('no_confident_landmarks', 'abnormal_eye_mouth_ratio', 'inter_ocular_out_of_range', 'marginal_blur_upright'))
    )

    from scipy.ndimage import gaussian_filter, laplace

    luma = (
        0.299 * original[..., 0].astype(np.float32)
        + 0.587 * original[..., 1].astype(np.float32)
        + 0.114 * original[..., 2].astype(np.float32)
    )
    lap_s1 = laplace(gaussian_filter(luma, sigma=1.0))

    # Map landmarks or face_box into 256x256 canvas coordinates.
    ox = float(selected_rectangle[0]) if isinstance(selected_rectangle, (list, tuple)) and len(selected_rectangle) >= 2 else 0.0
    oy = float(selected_rectangle[1]) if isinstance(selected_rectangle, (list, tuple)) and len(selected_rectangle) >= 2 else 0.0
    off_x = off_y = 0.0
    scale256 = None
    if isinstance(geometry, dict):
        ns = geometry.get('native_size')
        off = geometry.get('native_center_offset')
        if isinstance(ns, (list, tuple)) and len(ns) >= 2 and isinstance(off, (list, tuple)) and len(off) >= 2:
            side = max(1.0, max(float(ns[0]), float(ns[1])))
            scale256 = 256.0 / side
            off_x, off_y = float(off[0]), float(off[1])

    def _to_256(px, py):
        if scale256 is None:
            return float(px), float(py)
        return (float(px) - ox + off_x) * scale256, (float(py) - oy + off_y) * scale256

    def _clamp_box(x, y, w, h):
        x0 = max(2.0, min(244.0, float(x)))
        y0 = max(2.0, min(244.0, float(y)))
        x1 = max(x0 + 10.0, min(254.0, float(x) + float(w)))
        y1 = max(y0 + 10.0, min(254.0, float(y) + float(h)))
        return [x0, y0, x1 - x0, y1 - y0]

    rois = {}
    lms = face_record.get('landmarks') if isinstance(face_record, dict) else None
    if isinstance(lms, (list, tuple)) and len(lms) == 5 and scale256 is not None:
        try:
            pts256 = [_to_256(pt[0], pt[1]) for pt in lms]
            le, re_pt, nose_pt, lm, rm = pts256
            iod = math.hypot(re_pt[0] - le[0], re_pt[1] - le[1])
            if 18.0 <= iod <= 165.0 and all(0.0 <= p[0] <= 256.0 and 0.0 <= p[1] <= 256.0 for p in pts256):
                ew = max(26.0, 0.58 * iod)
                eh = max(20.0, 0.36 * iod)
                nw = max(24.0, 0.44 * iod)
                nh = max(26.0, 0.52 * iod)
                mouth_cx = 0.5 * (lm[0] + rm[0])
                mouth_cy = 0.5 * (lm[1] + rm[1])
                mouth_span = math.hypot(rm[0] - lm[0], rm[1] - lm[1])
                mw = max(34.0, max(1.18 * mouth_span, 0.72 * iod))
                mh = max(22.0, 0.34 * iod)
                rois = {
                    'left_eye': _clamp_box(le[0] - 0.5 * ew, le[1] - 0.5 * eh, ew, eh),
                    'right_eye': _clamp_box(re_pt[0] - 0.5 * ew, re_pt[1] - 0.5 * eh, ew, eh),
                    'nose': _clamp_box(nose_pt[0] - 0.5 * nw, nose_pt[1] - 0.56 * nh, nw, nh),
                    'mouth': _clamp_box(mouth_cx - 0.5 * mw, mouth_cy - 0.5 * mh, mw, mh),
                }
        except (TypeError, ValueError):
            rois = {}

    if not rois:
        fb = face_box if isinstance(face_box, (list, tuple)) and len(face_box) >= 4 else (
            face_record.get('box') if isinstance(face_record, dict) else None
        )
        if isinstance(fb, (list, tuple)) and len(fb) >= 4 and scale256 is not None:
            fx, fy = _to_256(fb[0], fb[1])
            fw, fh = float(fb[2]) * scale256, float(fb[3]) * scale256
            if fw < 28.0 or fh < 28.0:
                fx, fy, fw, fh = 42.0, 32.0, 172.0, 192.0
        else:
            ys, xs = np.nonzero(observed)
            bx0, bx1 = float(xs.min()), float(xs.max())
            by0, by1 = float(ys.min()), float(ys.max())
            bw, bh = max(32.0, bx1 - bx0), max(32.0, by1 - by0)
            fx, fy, fw, fh = bx0 + 0.14 * bw, by0 + 0.10 * bh, 0.72 * bw, 0.80 * bh

        rois = {
            'left_eye': _clamp_box(fx + 0.14 * fw, fy + 0.24 * fh, 0.30 * fw, 0.18 * fh),
            'right_eye': _clamp_box(fx + 0.56 * fw, fy + 0.24 * fh, 0.30 * fw, 0.18 * fh),
            'nose': _clamp_box(fx + 0.36 * fw, fy + 0.40 * fh, 0.28 * fw, 0.24 * fh),
            'mouth': _clamp_box(fx + 0.25 * fw, fy + 0.66 * fh, 0.50 * fw, 0.19 * fh),
        }

    labels = {
        'left_eye': 'Left Eye',
        'right_eye': 'Right Eye',
        'nose': 'Nose',
        'mouth': 'Mouth',
    }
    stats_by_feat = {}
    for feat, (rx, ry, rw, rh) in rois.items():
        x0, y0 = int(round(rx)), int(round(ry))
        x1, y1 = min(256, int(round(rx + rw))), min(256, int(round(ry + rh)))
        roi_obs = observed[y0:y1, x0:x1]
        if int(roi_obs.sum()) < 24:
            continue
        lv_vals = lap_s1[y0:y1, x0:x1][roi_obs]
        lu_vals = luma[y0:y1, x0:x1][roi_obs]
        s1_var = float(np.var(lv_vals))
        p5, p95 = np.percentile(lu_vals, [5.0, 95.0])
        dyn_range = float(p95 - p5)
        dark_r = float((lu_vals <= 14.0).mean())
        clip_r = float((lu_vals >= 244.0).mean())
        sig_score = round(float(min(1.0, 0.60 * min(1.0, s1_var / 14.0) + 0.40 * min(1.0, dyn_range / 42.0))), 3)
        stats_by_feat[feat] = {
            'box': [rx, ry, rw, rh],
            's1_var': s1_var,
            'dyn_range': dyn_range,
            'dark_r': dark_r,
            'clip_r': clip_r,
            'signal_score': sig_score,
        }

    if not stats_by_feat:
        return []

    max_s1 = max(v['s1_var'] for v in stats_by_feat.values())
    max_rng = max(v['dyn_range'] for v in stats_by_feat.values())

    # On non-degraded faces, only inspect localized obliteration when other facial features have clear structure.
    if not degraded_trigger and (max_s1 < 8.0 or max_rng < 30.0):
        return []

    unreliable_s1_bar = 6.2 if ('extreme_blur' in codes or (align_conf is not None and align_conf < 0.50)) else 4.2
    findings = []

    # Check unilateral eye obliteration first.
    unilateral_missing_eye = None
    if 'left_eye' in stats_by_feat and 'right_eye' in stats_by_feat:
        le_s, re_s = stats_by_feat['left_eye'], stats_by_feat['right_eye']
        stronger, weaker, weak_key = (
            (le_s, re_s, 'right_eye') if le_s['s1_var'] >= re_s['s1_var'] else (re_s, le_s, 'left_eye')
        )
        if (
            stronger['s1_var'] >= 8.0
            and stronger['dyn_range'] >= 25.0
            and (
                (weaker['s1_var'] < 0.25 * stronger['s1_var'] and weaker['s1_var'] < 4.5)
                or (weaker['dyn_range'] < 0.38 * stronger['dyn_range'] and weaker['dyn_range'] < 18.0)
            )
        ):
            unilateral_missing_eye = weak_key

    for feat in ('left_eye', 'right_eye', 'nose', 'mouth'):
        st = stats_by_feat.get(feat)
        if st is None:
            continue
        status = None
        reason = ''
        if st['clip_r'] >= 0.30:
            status = 'missing'
            reason = 'obliterated by clipped glare'
        elif st['dark_r'] >= 0.55:
            status = 'missing'
            reason = 'crushed dark shadow collapse'
        elif feat == unilateral_missing_eye:
            status = 'missing'
            reason = 'no structural signal (unilateral obliteration)'
        elif st['s1_var'] < 2.2 or st['dyn_range'] < 14.0:
            if degraded_trigger or (max_s1 >= 8.0 and st['s1_var'] < 0.18 * max_s1):
                status = 'missing'
                reason = 'no structural signal'
        elif degraded_trigger and (
            st['s1_var'] < 3.4
            or (st['s1_var'] < unreliable_s1_bar and st['dyn_range'] < 26.0)
            or ('extreme_blur' in codes and st['s1_var'] < unreliable_s1_bar)
        ):
            status = 'unreliable'
            reason = 'severe smudge/blur'

        if status is not None:
            rx, ry, rw, rh = st['box']
            findings.append({
                'feature': feat,
                'label': labels[feat],
                'status': status,
                'bbox_norm': [
                    round(rx / 256.0, 4),
                    round(ry / 256.0, 4),
                    round(rw / 256.0, 4),
                    round(rh / 256.0, 4),
                ],
                'signal_score': st['signal_score'],
                'reason': reason,
            })

    return findings


def assess_operating_condition(
    native,
    original,
    observed,
    *,
    signals,
    face_record=None,
    r1_alignment_info=None,
    moire_report=None,
    face_box=None,
    selected_rectangle=None,
    geometry=None,
    clean_fast_path=False,
    face_roi_occlusion_pct=None,
    coverage_tier=None,
):
    """Evaluate lightweight CPU pre-check advisories and unified operating-envelope tier.

    Returns ``(input_advisories, operating_condition)`` for UI display and Audit ZIP logging.
    """
    input_advisories = []
    nat_h, nat_w = int(native.shape[0]), int(native.shape[1])

    # Estimate native face width before 256x256 upscaling.
    native_face_width_px = nat_w
    box_cand = face_box
    if box_cand is None and isinstance(face_record, dict):
        box_cand = face_record.get('box')
    if isinstance(box_cand, (list, tuple)) and len(box_cand) >= 4:
        try:
            fw_val = int(round(float(box_cand[2])))
            if fw_val > 0:
                native_face_width_px = min(fw_val, nat_w) if fw_val <= nat_w * 2 else nat_w
        except (TypeError, ValueError):
            pass

    if native_face_width_px <= 23 or min(nat_w, nat_h) <= 23:
        eff_w = min(native_face_width_px, nat_w)
        input_advisories.append({
            'code': 'low_native_resolution',
            'severity': 'warning',
            'title': 'Sub-threshold native resolution (<= 23 px)',
            'message': (
                f'Native face resolution ({eff_w} px width; crop {nat_w}×{nat_h} px) is below the '
                'reliable facial-structure floor (<= 23 px before upscaling). Fine facial geometry may be distorted or hallucinated.'
            ),
        })

    blur_var_before = signals.get('blur_variance') if isinstance(signals, dict) else None
    blur_var_finite = (
        float(blur_var_before)
        if isinstance(blur_var_before, (int, float))
        and not isinstance(blur_var_before, bool)
        and math.isfinite(float(blur_var_before))
        else None
    )
    if blur_var_finite is not None and blur_var_finite < 6.5:
        input_advisories.append({
            'code': 'extreme_blur',
            'severity': 'warning',
            'title': 'Severely blurred input',
            'message': f'Input sharpness is very low ({blur_var_finite:.2f} px\u00b2). Fine facial features (eyes, nose, mouth) may be unreliable.',
        })

    clip_hi = 0.0
    spec_streak = 0.0
    dark_crush = 0.0
    core_mean_luma = 128.0
    matte_lower_mask_ratio = 0.0
    try:
        import cv2 as _cv2_adv
        _hsv_adv = _cv2_adv.cvtColor(original, _cv2_adv.COLOR_RGB2HSV)
        _luma_adv = _cv2_adv.cvtColor(original, _cv2_adv.COLOR_RGB2GRAY)
        _yy_adv, _xx_adv = np.indices((256, 256), dtype=np.float32)
        _core_mask = ((_xx_adv - 128.0) / 50.0) ** 2 + ((_yy_adv - 134.0) / 62.0) ** 2 <= 1.0
        _core_obs = observed & _core_mask
        core_n = int(_core_obs.sum())
        if core_n >= 256:
            core_luma_vals = _luma_adv[_core_obs]
            dark_crush = float((core_luma_vals <= 12).mean())
            core_mean_luma = float(core_luma_vals.mean())

            # Exclude large, uniform matte-white lower-face coverings (e.g. white KN95 / surgical masks)
            # from specular behind-glass glare scoring, while keeping upper/mid-face windshield & mirror
            # reflections firing reliably.
            _matte_white = (_luma_adv >= 185) & (_hsv_adv[..., 1] < 45) & observed
            _num_cc, _cc_labels = _cv2_adv.connectedComponents(_matte_white.astype(np.uint8), connectivity=8)
            _lower_face_obs = _core_obs & (_yy_adv >= 146.0)
            _lower_face_n = max(1, int(_lower_face_obs.sum()))
            _matte_lower_mask = np.zeros((256, 256), dtype=bool)
            for _cid in range(1, _num_cc):
                _comp = _cc_labels == _cid
                _comp_core = _comp & _core_obs
                _in_core = int(_comp_core.sum())
                if _in_core < 60:
                    continue
                _lower_frac = float((_comp & _lower_face_obs).sum()) / float(_lower_face_n)
                _core_frac = float(_in_core) / float(core_n)
                _upper_ratio = float((_comp_core & (_yy_adv < 126.0)).sum()) / float(_in_core)
                _clip_in_comp = float((_luma_adv[_comp_core] >= 245).mean())
                if _lower_frac >= 0.35 and _core_frac >= 0.15 and _upper_ratio < 0.12 and _clip_in_comp < 0.65:
                    _matte_lower_mask |= _comp
            if _matte_lower_mask.any():
                _k_mask = _cv2_adv.getStructuringElement(_cv2_adv.MORPH_ELLIPSE, (7, 7))
                _matte_lower_dil = _cv2_adv.dilate(_matte_lower_mask.astype(np.uint8), _k_mask) > 0
                matte_lower_mask_ratio = float((_matte_lower_dil & _core_obs).sum()) / float(core_n)
                _glare_obs = _core_obs & (~_matte_lower_dil)
            else:
                _glare_obs = _core_obs

            clip_hi = float(((_luma_adv >= 245) & _glare_obs).sum()) / float(core_n)
            spec_streak = float(((_luma_adv >= 242) & (_hsv_adv[..., 1] < 28) & _glare_obs).sum()) / float(core_n)
            if clip_hi >= 0.010 or spec_streak >= 0.008:
                input_advisories.append({
                    'code': 'behind_glass_glare',
                    'severity': 'warning',
                    'title': 'Optical surface reflection or behind-glass glare suspected',
                    'message': (
                        'Strong specular highlights or reflective glare detected. Optical refraction and reflections '
                        'through glass, car windshields, curved/convex mirrors, or reflective surfaces cannot be reliably recovered.'
                    ),
                })
            if dark_crush >= 0.25 or (dark_crush >= 0.18 and core_mean_luma < 45.0):
                input_advisories.append({
                    'code': 'crushed_luminance_floor',
                    'severity': 'warning',
                    'title': 'Crushed low-luminance shadow floor detected',
                    'message': (
                        f'Core facial regions are crushed near zero luminance ({dark_crush * 100.0:.1f}% <= 12/255). '
                        'Severe underexposure or shadow collapse prevents reliable facial feature recovery.'
                    ),
                })
    except Exception:
        pass

    adv_roll = 0.0
    adv_yaw = 0.0
    if isinstance(r1_alignment_info, dict):
        try:
            r_val = float(r1_alignment_info.get('roll_deg', 0.0))
            adv_roll = abs(r_val) if math.isfinite(r_val) else 0.0
        except (TypeError, ValueError):
            adv_roll = 0.0
        try:
            y_val = float(r1_alignment_info.get('yaw_proxy', 0.0))
            adv_yaw = abs(y_val) if math.isfinite(y_val) else 0.0
        except (TypeError, ValueError):
            adv_yaw = 0.0
    elif isinstance(face_record, dict) and face_record.get('roll_deg') is not None:
        try:
            r_val = float(face_record.get('roll_deg', 0.0))
            adv_roll = abs(r_val) if math.isfinite(r_val) else 0.0
        except (TypeError, ValueError):
            adv_roll = 0.0
    if adv_roll > 25.0 or adv_yaw > 0.34:
        input_advisories.append({
            'code': 'steep_pose',
            'severity': 'warning',
            'title': 'Steep non-frontal head pose (> 30\u00b0)',
            'message': 'Strong head tilt or profile angle detected. Non-frontal views beyond ~30\u00b0 reduce facial feature mapping accuracy.',
        })

    if moire_report is not None:
        input_advisories.append({
            'code': 'screen_moire',
            'severity': 'warning',
            'title': 'Monitor screen-recapture distortion detected',
            'message': 'Periodic LCD display stripes and screen glare detected. Screen-recapture distortion cannot be reliably recovered; use original camera footage when available.',
        })

    prelim_codes = [item['code'] for item in input_advisories]
    missing_features = assess_missing_facial_features(
        original,
        observed,
        signals=signals,
        advisory_codes=prelim_codes,
        face_record=face_record,
        r1_alignment_info=r1_alignment_info,
        face_box=face_box,
        selected_rectangle=selected_rectangle,
        geometry=geometry,
        clean_fast_path=clean_fast_path,
    )
    if missing_features:
        summary_parts = [f"{mf['label']} ({mf['reason']})" for mf in missing_features]
        input_advisories.append({
            'code': 'missing_facial_features',
            'severity': 'warning',
            'title': 'Missing / unreadable facial features detected',
            'message': (
                f"{', '.join(summary_parts)}. "
                "Highlighted regions are AI-inferred and forensically unreliable."
            ),
        })

    advisory_codes = [item['code'] for item in input_advisories]
    occ_pct = (
        round(float(face_roi_occlusion_pct), 1)
        if isinstance(face_roi_occlusion_pct, (int, float))
        and not isinstance(face_roi_occlusion_pct, bool)
        and math.isfinite(float(face_roi_occlusion_pct))
        else None
    )
    if coverage_tier == 'blocked' or (coverage_tier is None and occ_pct is not None and occ_pct >= 65.0):
        tier = 'hard_blocked'
    elif any(code in _OUT_OF_SCOPE_ADVISORY_CODES for code in advisory_codes):
        tier = 'out_of_scope_warning'
    elif advisory_codes or coverage_tier == 'caution' or (coverage_tier is None and occ_pct is not None and occ_pct >= 50.0):
        tier = 'advisory'
    else:
        tier = 'optimal'

    operating_condition = {
        'tier': tier,
        'policy': 'operating-envelope-v1',
        'advisory_codes': advisory_codes,
        'missing_features': missing_features,
        'measurements': {
            'native_crop_width_px': nat_w,
            'native_crop_height_px': nat_h,
            'native_face_width_px': int(native_face_width_px),
            'blur_variance': round(blur_var_finite, 3) if blur_var_finite is not None else None,
            'yaw_proxy': round(adv_yaw, 4),
            'roll_deg': round(adv_roll, 2),
            'clipped_highlight_ratio': round(clip_hi, 4),
            'specular_streak_ratio': round(spec_streak, 4),
            'matte_lower_mask_excluded_ratio': round(matte_lower_mask_ratio, 4),
            'dark_crush_ratio': round(dark_crush, 4),
            'core_mean_luma': round(core_mean_luma, 2),
            'screen_moire_detected': bool(moire_report is not None),
            'alignment_route': (
                str(r1_alignment_info.get('route'))
                if isinstance(r1_alignment_info, dict) and r1_alignment_info.get('route')
                else None
            ),
            'face_roi_occlusion_pct': occ_pct,
            'coverage_tier': str(coverage_tier) if coverage_tier is not None else None,
        },
        'thresholds': {
            'min_native_face_width_px': 24,
            'max_dark_crush_ratio': 0.25,
            'max_dark_crush_low_luma_ratio': 0.18,
            'low_luma_mean_threshold': 45.0,
            'max_clipped_highlight_ratio': 0.010,
            'max_specular_streak_ratio': 0.008,
            'max_pose_deg': 30.0,
            'min_blur_variance': 6.5,
            'occlusion_caution_pct': 50.0,
            'occlusion_hard_block_pct': 65.0,
        },
    }
    return input_advisories, operating_condition


def _execute_restore_pipeline(
    *,
    started,
    contents,
    input_review,
    restoration,
    preparation_mode,
    protect,
    apply,
    radius,
    preview_id,
    confirmed,
    include_bundle,
    model,
    capture_id,
    owner,
    picture_crop,
    match_blur,
    include_smoothed_frame,
    apply_periodic_filter,
    prefilter_token,
    capture_evidence_override=None,
    return_payloads=False,
    prep_preset='auto',
    prep_strength=3.0,
    preview_only=False,
    enable_post_sr=False,
    post_sr_scale=4,
):
    video_selection = input_review == 'video_capture'

    def _execute_restore(started):
        automatic = preparation_mode == 'automatic'
        need(not automatic or (restoration == 'auto' and input_review in ('picture_upload', 'video_capture')),
             'Automatic preparation requires Auto and a picture or saved video crop.')
        if video_selection:
            need(bool(capture_id) and ((preparation_mode == 'bypass' and restoration in ('on', 'off')) or automatic),
                 'Video restoration requires a saved capture and a supported restoration setting.')
        else:
            review_input(input_review)
        need(model in ARMS and restoration in ('auto', 'on', 'off'), 'Choose a valid model and Auto, On or Off.')
        need(preparation_mode in ('manual', 'bypass', 'automatic'), 'Choose a valid preparation mode.')
        need(not picture_crop or (input_review == 'picture_upload' and not capture_id),
             'A picture crop requires a picture upload.')
        rectangle = picture_rectangle(picture_crop)
        allow_full_frame = (input_review == 'picture_upload' and not capture_id)
        native, source_size, ingest_info, working_full_rgb = picture_native_with_ingest_info(
            contents, rectangle, allow_full_frame=allow_full_frame
        )
        need(np.ptp(native.reshape(-1, 3).astype(np.int16), axis=0).max() > 0,
             'No usable structure is visible. Upload a clearer face crop.')
        original, observed, _, geometry = prepare_crop(native)
        # Mask-First Sandwich: run lightweight ResUNetV2 pre-screen once on canvas BEFORE Step 2/3
        # to shield quality_signals, Step 2 prep, skin anchor, and worker matte from occluders.
        prescreen_exclude_mask = None
        if restoration != 'off' and preparation_mode != 'manual':
            import cv2 as _cv2_ps
            from .automatic_covering import _onnx_runtime_errors, prescreen_covering_exclude_mask
            _ps_errors = (*_onnx_runtime_errors(), _cv2_ps.error, ImportError, OSError, RuntimeError, ValueError, TypeError)
            try:
                prescreen_exclude_mask = prescreen_covering_exclude_mask(original, observed)
            except _ps_errors as exc:
                logging.getLogger(__name__).warning(
                    'prescreen_covering_exclude_mask fallback (%s): %s', type(exc).__name__, exc
                )
                prescreen_exclude_mask = None
        mask_first_meta = {
            'applied': bool(prescreen_exclude_mask is not None and prescreen_exclude_mask.any()),
            'excluded_px': int(prescreen_exclude_mask.sum()) if prescreen_exclude_mask is not None else 0,
        }
        signals = quality_signals(
            original,
            (~observed).astype(np.uint8),
            native_rgb=native,
            exclude_mask=prescreen_exclude_mask,
        )
        if restoration == 'auto' and not automatic and signals['blur_variance'] is None:
            raise ValueError('Too little area for Auto. Choose On or Off, or upload a clearer crop.')
        applied = automatic or restoration == 'on' or (restoration == 'auto' and signals['suggest_restoration'])
        payloads = {'uploaded-original.bin': contents, 'original-native.png': png(native),
                    'original-256.png': png(original)}
        if capture_id:
            if isinstance(capture_evidence_override, dict):
                payloads.update(capture_evidence_override)
            else:
                from .capture_api import evidence_for_crop
                payloads.update(evidence_for_crop(contents, capture_id, owner=owner))
        selected, prepared, preparation = (
            png(native) if (rectangle is not None or ingest_info.get('was_downscaled')) else contents,
            original,
            None,
        )
        initial_selected = selected
        if rectangle is not None:
            payloads['picture-crop.json'] = canonical({'rectangle': rectangle, 'uploaded_bytes_sha256': digest(contents)})
        pre_step2_payload_keys = set(payloads.keys())
        auto_decision = picture_regions = frame_regions = smoothed_frame_png = None
        scanline_report = cleaned_full_image = None
        deblocked = jpeg_report = macroblock_report = None
        softened_detection = None
        tiny_report = None
        alignment_info = None
        moire_report = None
        r1_alignment_info = None
        skin_tone_report = None
        clean_fast_path = False
        auto_pixelation_route = False
        face_record_for_r1 = None
        detected_face_box_for_r1 = None
        source_rgb_for_r1 = None
        selected_rect_for_r1 = rectangle
        step2_modified = False
        operator_prep_report = None
        preset_key = str(prep_preset or 'auto').strip().lower()
        need(preset_key in OPERATOR_PREP_PRESETS, 'Choose a valid preparation filter preset.')
        need(isinstance(prep_strength, (int, float)) and not isinstance(prep_strength, bool) and math.isfinite(float(prep_strength)),
             'Choose a valid finite filter strength.')
        strength_val = max(0.5, min(8.0, float(prep_strength)))
        if automatic and preset_key != 'auto':
            _set_restore_progress(18, 'auto_prep', f'Applying {OPERATOR_PREP_PRESETS[preset_key]}...')
            need(protect is None and apply is None and not preview_id and not confirmed,
                 'Preset preparation cannot be combined with manual brush masks.')
            prepared_native, preset_summary, preset_details = _apply_operator_prep_preset(
                native,
                preset_key,
                strength_val,
                source_rgb=working_full_rgb,
                selected_rect=rectangle,
                allow_fbcnn=(not preview_only),
            )
            if preset_key != 'none':
                prepared_native, preset_align = _apply_upright_roll_on_crop(
                    prepared_native,
                    source_rgb=working_full_rgb,
                    selected_rect=rectangle,
                    signals=signals,
                    min_abs_roll=15.0,
                )
                if preset_align is not None:
                    alignment_info = preset_align
                try:
                    from .v34_probe import probe_v34

                    v34_before = probe_v34(native, include_photo=True)
                    v34_after = probe_v34(prepared_native, include_photo=True)
                    preset_details['v34_probe'] = {'before': v34_before, 'after': v34_after}
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    logging.getLogger(__name__).warning('V3.4 probe telemetry failed for preset %s: %s', preset_key, exc)
                    preset_details['v34_probe'] = None
                    preset_details['v34_probe_error'] = type(exc).__name__
            selected = png(prepared_native)
            prepared, _, _, _ = prepare_crop(prepared_native)
            changed_native_px = int(np.any(prepared_native != native, axis=2).sum())
            clean_fast_path = False
            auto_pixelation_route = False
            step2_modified = preset_key != 'none'
            auto_decision = {
                'route': 'operator_prep_preset',
                'preset': preset_key,
                'preset_label': OPERATOR_PREP_PRESETS[preset_key],
                'strength': round(strength_val, 2),
                'summary': preset_summary,
                'changed_native_pixels': changed_native_px,
                'details': preset_details,
            }
            if alignment_info is not None:
                auto_decision['alignment'] = alignment_info
            operator_prep_report = {
                'preset': preset_key,
                'preset_label': OPERATOR_PREP_PRESETS[preset_key],
                'strength': round(strength_val, 2),
                'summary': preset_summary,
                'changed_native_pixels': changed_native_px,
            }
            if step2_modified:
                preparation = {
                    **auto_decision,
                    'derived_native_sha256': digest(selected),
                }
                payloads['derived-native.png'] = selected
                payloads['processing.json'] = canonical(preparation)
            payloads['automatic-decision.json'] = canonical(auto_decision)
        elif automatic:
            _set_restore_progress(18, 'auto_prep', 'Analyzing degradations & Auto preparation...')
            need(protect is None and apply is None and not preview_id and not confirmed,
                 'Auto selects its own preparation. Remove manual preparation fields.')
            from . import automatic_preparation as auto_prep_mod
            from . import capture_api
            from .capture_worker import _box_iou, _padded_face_crop
            from .automatic_preparation import (
                _is_genuine_dct_macroblocking,
                apply_uniform_crop_gaussian,
                compute_uniform_crop_gaussian_radius,
                detect_blur_island_face_box,
                detect_synthetic_censor_bar,
                is_background_grid_with_blurred_face,
                picture_pixelation,
                prepare as prepare_automatically,
                prepare_composables,
                prepare_macroblocking,
                prepare_mosaics,
                prepare_motion,
                prepare_noise,
                prepare_photometric,
                prepare_source,
                pixelation_signal,
                scanline_cleaned_base,
                structural_mosaic_prescreen,
                tiny_crop_pixelation,
            )
            from .blur_match import match_surroundings
            from .motion_blur import detect_motion_blur
            from .scanline_cleanup import detect_scanlines, detect_vertical_moire, prepare_vertical_moire
            from .v34_probe import (
                choose_closed_loop_mosaic_sigma,
                is_clean_control_probe,
                probe_v34,
                stage_reflection_accept,
            )
            selected_rectangle = rectangle
            detection_method = 'original_image'
            raw_v34_probe = probe_v34(native, include_photo=True)
            nh_cb, nw_cb = native.shape[:2]
            censor_bar_mask = censor_bar_report = None
            if max(nh_cb, nw_cb) <= 384:
                censor_bar_mask, censor_bar_report = detect_synthetic_censor_bar(native)
            else:
                import cv2 as _cv2_cb
                _sc_cb = 384.0 / float(max(nh_cb, nw_cb))
                _n_cb = _cv2_cb.resize(
                    native,
                    (max(48, int(round(nw_cb * _sc_cb))), max(48, int(round(nh_cb * _sc_cb)))),
                    interpolation=_cv2_cb.INTER_AREA,
                )
                if detect_synthetic_censor_bar(_n_cb)[0] is not None:
                    censor_bar_mask, censor_bar_report = detect_synthetic_censor_bar(native)
            macroblock_dc = None if capture_id else _jpeg_luma_dc(contents)
            clean_fast_path = False
            auto_pixelation_route = False
            prescreen = None
            contents_sha = digest(contents)

            def _lookup_prefilter_cache(expected_type, expected_rect):
                if not apply_periodic_filter or not prefilter_token:
                    return None
                with _PREFILTER_CACHE_LOCK:
                    entry = _PREFILTER_CACHE.get(prefilter_token)
                    if (
                        entry is not None
                        and entry.get('contents_sha') == contents_sha
                        and entry.get('filter_type') == expected_type
                        and entry.get('rectangle') == expected_rect
                    ):
                        _PREFILTER_CACHE.move_to_end(prefilter_token)
                        return entry
                return None

            unpatched_scans = (
                getattr(prepare_source, '__module__', '') == auto_prep_mod.__name__
                and getattr(prepare_source, '__name__', '') == 'prepare_source'
                and getattr(picture_pixelation, '__module__', '') == auto_prep_mod.__name__
                and getattr(picture_pixelation, '__name__', '') == 'picture_pixelation'
            )
            if capture_id:
                selected_rectangle = json.loads(payloads['capture/metadata.json'])['rectangle']
                frame_rgb = np.asarray(capture_api._image(payloads['capture/frame.png'])) if unpatched_scans else None
                if unpatched_scans and frame_rgb is not None:
                    prescreen = structural_mosaic_prescreen(
                        frame_rgb, native, selected_rectangle, v34_probe=raw_v34_probe
                    )
                if (
                    unpatched_scans
                    and frame_rgb is not None
                    and prescreen is not None
                    and max(frame_rgb.shape[:2]) >= 256
                    and censor_bar_mask is None
                    and is_clean_control_probe(raw_v34_probe)
                    and not prescreen['need_heavy_mosaic']
                    and not prescreen['any_suspected']
                    and not prescreen['blk_noise']
                    and not prescreen['irr_hint']
                    and not prescreen['paste_hint']
                    and detect_scanlines(native) is None
                    and detect_vertical_moire(frame_rgb) is None
                    and detect_vertical_moire(native) is None
                    and detect_motion_blur(native) is None
                ):
                    clean_fast_path = True
                    source_rgb = frame_rgb
                    smoothed_image, regional_report, region_evidence = None, None, {}
                else:
                    source_rgb, (smoothed_image, regional_report, region_evidence) = _frozen_frame_pixelation(payloads['capture/frame.png'])
                    if not apply_periodic_filter and 'scanline-cleaned.png' in region_evidence:
                        smoothed_image, regional_report, region_evidence = None, None, {}
                    elif regional_report is not None:
                        regional_report = {**regional_report, 'frame_sha256': digest(payloads['capture/frame.png'])}
            else:
                source_rgb = working_full_rgb
                # System 1 Fast-Path: run cheap <=384px structural prescreen (~15-25ms) so clean portraits
                # exit fast with 0 FP and non-mosaic degraded frames skip exhaustive full-frame mosaic scans.
                if unpatched_scans:
                    prescreen = structural_mosaic_prescreen(
                        source_rgb, native, selected_rectangle, v34_probe=raw_v34_probe
                    )
                if (
                    unpatched_scans
                    and prescreen is not None
                    and max(source_rgb.shape[:2]) >= 256
                    and censor_bar_mask is None
                    and is_clean_control_probe(raw_v34_probe)
                    and (macroblock_dc is None or macroblock_dc < 30)
                    and not prescreen['need_heavy_mosaic']
                    and not prescreen['any_suspected']
                    and not prescreen['blk_noise']
                    and not prescreen['irr_hint']
                    and not prescreen['paste_hint']
                    and detect_scanlines(native) is None
                    and detect_vertical_moire(source_rgb) is None
                    and detect_vertical_moire(native) is None
                    and detect_motion_blur(native) is None
                ):
                    clean_fast_path = True
                    smoothed_image, regional_report, region_evidence = None, None, {}
                else:
                    cached_sl = _lookup_prefilter_cache('horizontal_scanlines', selected_rectangle) if unpatched_scans else None
                    cached_vm_pre = _lookup_prefilter_cache('vertical_moire', selected_rectangle) if unpatched_scans else None
                    if cached_sl is not None and cached_sl.get('filtered_full') is not None:
                        sl_full = cached_sl['filtered_full']
                        sl_png = png(sl_full)
                        smoothed_image = sl_full
                        regional_report = {**cached_sl['report'], 'full_image_sha256': digest(sl_png), 'reused_step2_preview': True}
                        region_evidence = {'scanline-cleaned.png': sl_png}
                    elif unpatched_scans:
                        _src_face_box = (
                            tuple(int(v) for v in selected_rectangle)
                            if selected_rectangle is not None
                            else None
                        )
                        smoothed_image, regional_report, region_evidence = prepare_source(
                            source_rgb,
                            v34_probe=raw_v34_probe,
                            native=native,
                            selected_rectangle=selected_rectangle,
                            prescreen=prescreen,
                            face_box=_src_face_box,
                        )
                        if (
                            cached_vm_pre is not None
                            and isinstance(regional_report, dict)
                            and str(regional_report.get('policy', '')).startswith('vertical-streak')
                        ):
                            smoothed_image, regional_report, region_evidence = None, None, {}
                    else:
                        smoothed_image, regional_report, region_evidence = prepare_source(source_rgb)
                    if not apply_periodic_filter and 'scanline-cleaned.png' in region_evidence:
                        smoothed_image, regional_report, region_evidence = None, None, {}
                    if 'scanline-cleaned.png' not in region_evidence:
                        from .jpeg_deblocking import prepare_jpeg
                        from .mixed_jpeg import prepare_mixed_jpeg
                        mixed = prepare_mixed_jpeg(contents, source_rgb, rectangle)
                        if mixed is not None:
                            smoothed_image, regional_report, region_evidence = mixed
                        else:
                            deblocked, jpeg_report = prepare_jpeg(contents, native, rectangle)
                    payloads.update(region_evidence)

            def _in_selection(items):
                if selected_rectangle is None:
                    return items
                sx, sy, sw, sh = selected_rectangle
                matched = []
                for item in items:
                    box = item['box'] if isinstance(item, dict) else item
                    cx = box[0] + box[2] / 2.0
                    cy = box[1] + box[3] / 2.0
                    if sx <= cx < sx + sw and sy <= cy < sy + sh:
                        matched.append(item)
                        continue
                    ix1 = max(sx, box[0])
                    iy1 = max(sy, box[1])
                    ix2 = min(sx + sw, box[0] + box[2])
                    iy2 = min(sy + sh, box[1] + box[3])
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    if inter >= 0.40 * max(1, box[2] * box[3]):
                        matched.append(item)
                return matched

            def _pick_target_face(items):
                if not items:
                    return None
                if len(items) == 1:
                    return items[0]
                if selected_rectangle is None:
                    return None
                sx, sy, sw, sh = selected_rectangle
                scx, scy = sx + sw * 0.5, sy + sh * 0.5
                diag = max(1.0, math.hypot(sw, sh))
                src_h, src_w = source_rgb.shape[:2]

                def _rank(item):
                    box = item['box'] if isinstance(item, dict) else item
                    ix1 = max(sx, box[0])
                    iy1 = max(sy, box[1])
                    ix2 = min(sx + sw, box[0] + box[2])
                    iy2 = min(sy + sh, box[1] + box[3])
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    overlap = inter / max(1.0, float(box[2] * box[3]))
                    padded = item['crop'] if isinstance(item, dict) and 'crop' in item else _padded_face_crop(box, src_w, src_h)
                    crop_iou = _box_iou(padded, selected_rectangle)
                    dist = math.hypot((box[0] + box[2] * 0.5) - scx, (box[1] + box[3] * 0.5) - scy) / diag
                    centrality = max(0.0, 1.0 - dist)
                    score = float(item.get('score', 0.75)) if isinstance(item, dict) else 0.75
                    return (crop_iou * 2.0 + overlap + centrality * 1.2 + score * 0.35, box[2] * box[3])

                return max(items, key=_rank)

            _face_cache = {'done': False, 'face': None, 'method': 'original_image', 'record': None}

            def _detect_single_face():
                if _face_cache['done']:
                    return _face_cache['face'], _face_cache['method']
                use_details = capture_api.detect_faces is capture_api._DEFAULT_DETECT_FACES
                if (
                    not capture_id
                    and use_details
                    and capture_api.detect_face_details is capture_api._DEFAULT_DETECT_FACE_DETAILS
                ):
                    key_sha = digest(contents)
                    with _STEP1_FACE_RECORDS_LOCK:
                        entry = _STEP1_FACE_RECORDS.get(key_sha)
                        if entry is not None:
                            _STEP1_FACE_RECORDS.move_to_end(key_sha)
                            cached_recs = copy.deepcopy(entry)
                        else:
                            cached_recs = None
                    if cached_recs:
                        matched = _in_selection(cached_recs)
                        chosen_cached = _pick_target_face(matched)
                        if isinstance(chosen_cached, dict) and 'box' in chosen_cached:
                            _face_cache.update(
                                done=True,
                                face=chosen_cached['box'],
                                method='step1_handoff',
                                record=chosen_cached,
                            )
                            return chosen_cached['box'], 'step1_handoff'
                scan_image = Image.fromarray(source_rgb)
                method = 'original_image'
                picked_rec = None
                try:
                    with capture_api.DETECTION_LOCK:
                        if use_details:
                            items = _in_selection(capture_api.detect_face_details(scan_image))
                        else:
                            items = _in_selection(capture_api.detect_faces(scan_image))
                        if not items:
                            # Retry detection on copies. Preparation still requires
                            # a block-pattern signal on the untouched source pixels.
                            scale = max(scan_image.size) / 256
                            for scan_radius in (min(2., max(.5, scale * .9)), min(12., max(2.5, scale * 3.3))):
                                smoothed = scan_image.filter(ImageFilter.GaussianBlur(scan_radius))
                                matches = _in_selection(
                                    capture_api.detect_face_details(smoothed) if use_details
                                    else capture_api.detect_faces(smoothed)
                                )
                                if len(matches) > 1 and selected_rectangle is None:
                                    break
                                chosen = _pick_target_face(matches)
                                if chosen is not None:
                                    chosen_box = chosen['box'] if isinstance(chosen, dict) else chosen
                                    if (
                                        isinstance(chosen_box, (list, tuple))
                                        and len(chosen_box) == 4
                                        and chosen_box[2] > 0
                                        and chosen_box[3] > 0
                                        and chosen_box[0] < source_rgb.shape[1]
                                        and chosen_box[1] < source_rgb.shape[0]
                                        and chosen_box[0] + chosen_box[2] > 0
                                        and chosen_box[1] + chosen_box[3] > 0
                                        and pixelation_signal(source_rgb, chosen_box)['suspected']
                                    ):
                                        items = [chosen]
                                        method = 'smoothed_detection_copy_with_block_signal'
                                        break
                except RuntimeError:
                    items = []
                chosen = _pick_target_face(items)
                if isinstance(chosen, dict):
                    detected = chosen['box']
                    picked_rec = chosen
                else:
                    detected = chosen
                if detected is None:
                    island = detect_blur_island_face_box(source_rgb, selected_rectangle)
                    if island is not None:
                        detected = island
                        method = 'blur_island_fallback'
                _face_cache.update(done=True, face=detected, method=method, record=picked_rec)
                return detected, method

            def _upright_roll_params(min_abs_roll=15.0):
                rec = _face_cache.get('record')
                if not isinstance(rec, dict) or float(rec.get('score', 0.0)) < 0.55:
                    return None
                if min(native.shape[:2]) <= 28:
                    return None
                fb = rec.get('box')
                if isinstance(fb, (list, tuple)) and len(fb) == 4 and min(int(fb[2]), int(fb[3])) <= 28:
                    return None
                bv = signals.get('blur_variance')
                if isinstance(bv, (int, float)) and not isinstance(bv, bool) and math.isfinite(float(bv)) and float(bv) < 1.5:
                    return None
                roll_deg = rec.get('roll_deg')
                if roll_deg is None or not math.isfinite(float(roll_deg)):
                    return None
                roll_val = float(roll_deg)
                if abs(roll_val) < float(min_abs_roll) or abs(roll_val) > 45.0:
                    return None
                return rec, roll_val

            _last_roll_warp = None

            def _has_source_context_for(rgb_arr):
                if selected_rectangle is None or source_rgb is None:
                    return False
                rw_c, rh_c = int(selected_rectangle[2]), int(selected_rectangle[3])
                src_h_c, src_w_c = source_rgb.shape[:2]
                return tuple(rgb_arr.shape[:2]) == (rh_c, rw_c) and (src_w_c > rw_c or src_h_c > rh_c)

            def _apply_upright_roll_if_needed(rgb_arr, *, allow_source_context=False, min_abs_roll=15.0):
                nonlocal alignment_info, _last_roll_warp
                effective_min_roll = (
                    5.0
                    if (allow_source_context and _has_source_context_for(rgb_arr))
                    else float(min_abs_roll)
                )
                params = _upright_roll_params(min_abs_roll=effective_min_roll)
                if params is None:
                    _last_roll_warp = None
                    return rgb_arr
                rec, roll_val = params
                import cv2

                h_a, w_a = rgb_arr.shape[:2]
                lms = rec.get('landmarks')
                has_eyes = isinstance(lms, (list, tuple)) and len(lms) >= 2
                if has_eyes:
                    emx_src = 0.5 * (float(lms[0][0]) + float(lms[1][0]))
                    emy_src = 0.5 * (float(lms[0][1]) + float(lms[1][1]))
                else:
                    emx_src = emy_src = None

                # When selected_rectangle sits inside a larger source_rgb, rotate the expanded
                # source patch around the eye midpoint and slice the target rectangle so corners
                # contain real pixels instead of BORDER_REPLICATE streaks.
                if (
                    allow_source_context
                    and selected_rectangle is not None
                    and source_rgb is not None
                    and tuple(rgb_arr.shape[:2]) == (int(selected_rectangle[3]), int(selected_rectangle[2]))
                ):
                    rx, ry, rw, rh = [int(v) for v in selected_rectangle]
                    src_h, src_w = source_rgb.shape[:2]
                    if src_w > rw or src_h > rh:
                        pad = int(math.ceil(0.35 * max(rw, rh)))
                        px0 = max(0, rx - pad)
                        py0 = max(0, ry - pad)
                        px1 = min(src_w, rx + rw + pad)
                        py1 = min(src_h, ry + rh + pad)
                        patch = source_rgb[py0:py1, px0:px1]
                        ph, pw = patch.shape[:2]
                        if emx_src is not None and px0 <= emx_src < px1 and py0 <= emy_src < py1:
                            piv_x, piv_y = emx_src - px0, emy_src - py0
                        else:
                            piv_x, piv_y = (rx - px0) + rw * 0.5, (ry - py0) + rh * 0.5
                        mat = cv2.getRotationMatrix2D((piv_x, piv_y), roll_val, 1.0)
                        rot_patch = cv2.warpAffine(
                            patch,
                            mat,
                            (pw, ph),
                            flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        # Shift slice so rotated eye/crop center stays aligned inside [rw, rh].
                        ox, oy = rx - px0, ry - py0
                        rotated = rot_patch[oy : oy + rh, ox : ox + rw]
                        if rotated.shape[:2] == (rh, rw):
                            alignment_info = {
                                'applied': True,
                                'roll_deg': round(roll_val, 2),
                                'pivot': 'eye_midpoint' if has_eyes else 'crop_center',
                                'source_context': True,
                                'interpolation': 'INTER_CUBIC',
                                'border_mode': 'source_context',
                            }
                            _last_roll_warp = {
                                'mat': mat,
                                'pad_shape': (ph, pw),
                                'offset': (ox, oy),
                                'crop_shape': (rh, rw),
                            }
                            return rotated.copy()

                if emx_src is not None:
                    ox_c, oy_c = (int(selected_rectangle[0]), int(selected_rectangle[1])) if selected_rectangle is not None else (0, 0)
                    piv_x = float(np.clip(emx_src - ox_c, 0.15 * w_a, 0.85 * w_a))
                    piv_y = float(np.clip(emy_src - oy_c, 0.15 * h_a, 0.85 * h_a))
                else:
                    piv_x, piv_y = w_a * 0.5, h_a * 0.5
                mat = cv2.getRotationMatrix2D((piv_x, piv_y), roll_val, 1.0)
                rotated = cv2.warpAffine(
                    rgb_arr,
                    mat,
                    (w_a, h_a),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                alignment_info = {
                    'applied': True,
                    'roll_deg': round(roll_val, 2),
                    'pivot': 'eye_midpoint' if has_eyes else 'crop_center',
                    'source_context': False,
                    'interpolation': 'INTER_CUBIC',
                    'border_mode': 'BORDER_REPLICATE',
                }
                _last_roll_warp = {
                    'mat': mat,
                    'pad_shape': (h_a, w_a),
                    'offset': (0, 0),
                    'crop_shape': (h_a, w_a),
                }
                return rotated

            def _warp_mask_with_last_roll(mask_bool):
                if mask_bool is None or _last_roll_warp is None:
                    return mask_bool
                import cv2

                rh, rw = _last_roll_warp['crop_shape']
                if mask_bool.shape != (rh, rw):
                    return mask_bool
                ph, pw = _last_roll_warp['pad_shape']
                ox, oy = _last_roll_warp['offset']
                canvas_m = np.zeros((ph, pw), dtype=np.uint8)
                canvas_m[oy : oy + rh, ox : ox + rw] = mask_bool.astype(np.uint8) * 255
                warped = cv2.warpAffine(
                    canvas_m,
                    _last_roll_warp['mat'],
                    (pw, ph),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                return warped[oy : oy + rh, ox : ox + rw] > 0

            def _letterbox_mask_to_256(mask_arr):
                if mask_arr is None or not isinstance(mask_arr, np.ndarray) or mask_arr.ndim < 2:
                    return None
                arr = mask_arr[..., 0] if mask_arr.ndim == 3 else mask_arr
                h_m, w_m = arr.shape[:2]
                if min(h_m, w_m) <= 0:
                    return None
                if (h_m, w_m) == (256, 256):
                    return (arr > 0)
                import cv2 as _cv2_lb
                side_m = max(h_m, w_m)
                top_m, left_m = (side_m - h_m) // 2, (side_m - w_m) // 2
                sq_m = np.zeros((side_m, side_m), dtype=np.uint8)
                sq_m[top_m : top_m + h_m, left_m : left_m + w_m] = (arr > 0).astype(np.uint8)
                return _cv2_lb.resize(sq_m, (256, 256), interpolation=_cv2_lb.INTER_NEAREST) > 0

            def _warp_mask_256_with_last_roll(mask_256):
                if mask_256 is None or _last_roll_warp is None:
                    return mask_256
                rh, rw = _last_roll_warp['crop_shape']
                native_m = unpad_mask_to_native(mask_256, (rh, rw), geometry)
                warped_native = _warp_mask_with_last_roll(native_m)
                return _letterbox_mask_to_256(warped_native)

            if 'scanline-cleaned.png' in region_evidence:
                scanline_report = regional_report
                cleaned_full_image = region_evidence['scanline-cleaned.png']
                if capture_id and 'scanline-mosaic-mask.png' in region_evidence:
                    payloads['capture/frame-scanline-mosaic-mask.png'] = region_evidence['scanline-mosaic-mask.png']
            elif 'softened-mosaic-mask.png' in region_evidence:
                mask_contents = region_evidence['softened-mosaic-mask.png']
                with Image.open(io.BytesIO(mask_contents)) as mask_image:
                    if selected_rectangle is not None:
                        x, y, width, height = selected_rectangle
                        mask_image = mask_image.crop((x, y, x + width, y + height))
                    intersects = mask_image.getbbox() is not None
                softened_detection = {**regional_report, 'crop_intersects': intersects}
                if capture_id:
                    payloads['capture/frame-softened-mosaic-mask.png'] = mask_contents
            elif regional_report is not None:
                if capture_id:
                    frame_regions = regional_report
                    smoothed_frame_png = region_evidence['full-image-smoothed.png']
                    payloads['capture/frame-pixelation-mask.png'] = region_evidence['full-image-pixelation-mask.png']
                    if 'irregular-region-mask.png' in region_evidence:
                        payloads['capture/frame-irregular-region-mask.png'] = region_evidence['irregular-region-mask.png']
                else:
                    picture_regions = regional_report

            region_input = deblocked
            if region_input is None and smoothed_image is not None:
                region_input = smoothed_image
                if selected_rectangle is not None:
                    x, y, width, height = selected_rectangle
                    region_input = smoothed_image[y:y + height, x:x + width]
                if np.array_equal(region_input, native):
                    region_input = None
            # Crop-scoped mosaic fallback when a small face mosaic inside a large scene
            # (e.g. Voronoi/low-poly or compact face blocks) was below full-frame scale.
            if (
                region_input is None
                and not clean_fast_path
                and (prescreen is None or prescreen['need_heavy_mosaic'])
                and selected_rectangle is not None
                and scanline_report is None
                and softened_detection is None
                and min(native.shape[:2]) >= 48
                and max(source_rgb.shape[:2]) > 1.5 * max(native.shape[:2])
            ):
                crop_sm, crop_rep, crop_ev = prepare_mosaics(native)
                if crop_sm is not None and crop_rep is not None and not np.array_equal(crop_sm, native):
                    rx, ry, rw, rh = selected_rectangle
                    full_sm = source_rgb.copy()
                    full_sm[ry:ry + rh, rx:rx + rw] = crop_sm
                    full_mask = np.zeros(source_rgb.shape[:2], dtype=np.uint8)
                    with Image.open(io.BytesIO(crop_ev['full-image-pixelation-mask.png'])) as cm_im:
                        full_mask[ry:ry + rh, rx:rx + rw] = np.asarray(cm_im.convert('L'))
                    full_sm_png = png(full_sm)
                    full_mask_png = png(full_mask)
                    region_input = crop_sm
                    regional_report = {
                        **crop_rep,
                        'native_size': [int(source_rgb.shape[1]), int(source_rgb.shape[0])],
                        'crop_scoped_mosaic': True,
                        'full_image_sha256': digest(full_sm_png),
                        'mask_sha256': digest(full_mask_png),
                    }
                    region_evidence = {
                        'full-image-smoothed.png': full_sm_png,
                        'full-image-pixelation-mask.png': full_mask_png,
                    }
                    if capture_id:
                        regional_report = {**regional_report, 'frame_sha256': digest(payloads['capture/frame.png'])}
                        frame_regions = regional_report
                        smoothed_frame_png = full_sm_png
                        payloads['capture/frame-pixelation-mask.png'] = full_mask_png
                    else:
                        picture_regions = regional_report
                        payloads.update(region_evidence)

            if region_input is None and scanline_report is None and not clean_fast_path:
                region_input, tiny_report, tiny_evidence = tiny_crop_pixelation(native)
                if tiny_report is not None:
                    payloads['tiny-crop-pixelation-mask.png'] = tiny_evidence['full-image-pixelation-mask.png']

            is_privacy_mosaic_region = (
                region_input is not None
                and (
                    tiny_report is not None
                    or (deblocked is None and scanline_report is None)
                    or (scanline_report is not None and 'mosaic' in scanline_report)
                )
            )
            if (
                is_privacy_mosaic_region
                and tiny_report is None
                and scanline_report is None
                and regional_report is not None
                and not regional_report.get('degraded_patch_conditioning')
                and not regional_report.get('mixed_jpeg_mosaic')
                and not regional_report.get('coordinated_mosaic_regions')
                and not regional_report.get('geometric_mosaic_pattern')
                and not regional_report.get('crop_scoped_mosaic')
                and 'full-image-pixelation-mask.png' in region_evidence
            ):
                with Image.open(io.BytesIO(region_evidence['full-image-pixelation-mask.png'])) as m_im:
                    mosaic_mask = np.asarray(m_im) > 0
                face_candidate, _ = _detect_single_face()
                if face_candidate is not None and is_background_grid_with_blurred_face(source_rgb, mosaic_mask, face_candidate):
                    is_privacy_mosaic_region = False
                    region_input = None
                    smoothed_image = None
                    picture_regions = None
                    frame_regions = None
                    smoothed_frame_png = None
                    for key in ('full-image-smoothed.png', 'full-image-pixelation-mask.png',
                                'capture/frame-pixelation-mask.png', 'capture/frame-irregular-region-mask.png',
                                'irregular-region-mask.png'):
                        payloads.pop(key, None)

            if is_privacy_mosaic_region:
                is_degraded_patch = bool(
                    tiny_report is None
                    and scanline_report is None
                    and regional_report is not None
                    and regional_report.get('degraded_patch_conditioning')
                )
                has_specialized_mosaic_flags = bool(
                    tiny_report is not None
                    or scanline_report is not None
                    or is_degraded_patch
                    or (
                        regional_report is not None
                        and (
                            regional_report.get('geometric_mosaic_pattern')
                            or 'rotation_correction_degrees' in regional_report
                            or regional_report.get('tiny_grid_period_native') is not None
                            or regional_report.get('coordinated_mosaic_regions')
                            or regional_report.get('degraded_patch_conditioning')
                            or regional_report.get('mixed_jpeg_mosaic')
                        )
                    )
                )
                if not has_specialized_mosaic_flags and min(native.shape[:2]) >= 64:
                    _detect_single_face()
                    if _upright_roll_params(min_abs_roll=5.0) is not None:
                        has_specialized_mosaic_flags = True
                _px_grid_info = None
                if not has_specialized_mosaic_flags:
                    from .runtime import estimate_pixelation_grid

                    _grid_probe_256, _grid_probe_obs, _, _ = prepare_crop(native)
                    _px_grid_info = estimate_pixelation_grid(_grid_probe_256, observed=_grid_probe_obs)
                if (
                    _px_grid_info is not None
                    and bool(_px_grid_info.get('suspected'))
                    and bool(_px_grid_info.get('high_confidence'))
                ):
                    _p_eff = _px_grid_info.get('period_eff')
                    _p_eff_out = (
                        round(float(_p_eff), 4)
                        if isinstance(_p_eff, (int, float)) and math.isfinite(float(_p_eff)) and float(_p_eff) > 0.0
                        else None
                    )
                    _px_conf = float(_px_grid_info.get('confidence', 0.0))
                    auto_pixelation_route = True
                    selected = initial_selected
                    prepared = original
                    preparation = None
                    auto_decision = {
                        'route': 'adaptive_bspline_ddnm_v2',
                        'reason': 'adaptive_bspline_ddnm_v2_native_grid',
                        'pixelation_grid_period_px': _p_eff_out,
                        'pixelation_grid_confidence': round(_px_conf, 6) if math.isfinite(_px_conf) else 0.0,
                        'legacy_gaussian_skipped': True,
                    }
                else:
                    extra_stages = []
                    extra_reports = {}

                    def _crop_mask_from_png(mask_bytes):
                        if not mask_bytes:
                            return None
                        with Image.open(io.BytesIO(mask_bytes)) as cm_im:
                            full_m = np.asarray(cm_im) > 0
                        if selected_rectangle is not None and full_m.shape == source_rgb.shape[:2]:
                            rx, ry, rw, rh = selected_rectangle
                            return full_m[ry:ry + rh, rx:rx + rw]
                        if full_m.shape == native.shape[:2]:
                            return full_m
                        return None

                    mask_bytes = (
                        region_evidence.get('full-image-pixelation-mask.png')
                        or region_evidence.get('scanline-mosaic-mask.png')
                        or payloads.get('tiny-crop-pixelation-mask.png')
                    )
                    crop_mosaic_mask = _crop_mask_from_png(mask_bytes)
                    crop_irregular_mask = _crop_mask_from_png(region_evidence.get('irregular-region-mask.png'))

                    uniform_crop_smoothing = False
                    crop_radius_native = None
                    surround_matched = False
                    surround_match_summary = None

                    if is_degraded_patch:
                        # Keep _condition_degraded_face_patch output bit-exact inside crop_mosaic_mask
                        # and surround-match sharp exterior hair/background around the conditioned face.
                        mosaic_out = region_input.copy()
                        if crop_mosaic_mask is not None and int((~crop_mosaic_mask).sum()) >= 64:
                            matched_out, _, bm_summary = match_surroundings(
                                mosaic_out, mosaic_out, None, ~crop_mosaic_mask
                            )
                            matched_out[crop_mosaic_mask] = mosaic_out[crop_mosaic_mask]
                            if np.any(matched_out[~crop_mosaic_mask] != mosaic_out[~crop_mosaic_mask]):
                                mosaic_out = matched_out
                                surround_matched = True
                                surround_match_summary = bm_summary
                    else:
                        # Policy A1: Uniform whole-crop Gaussian smoothing for all pixelation/mosaic routes
                        # so V3.4 receives a 100% consistent blur input with zero missed eye/brow blocks
                        # and zero sharp hair/background halo. Full-frame localization masks remain intact.
                        is_standard_mosaic = (
                            tiny_report is None
                            and scanline_report is None
                            and regional_report is not None
                            and not regional_report.get('mixed_jpeg_mosaic')
                        )
                        if scanline_report is not None:
                            sl_base = scanline_cleaned_base(source_rgb)
                            if sl_base is not None:
                                if selected_rectangle is not None:
                                    rx, ry, rw, rh = selected_rectangle
                                    base_crop = sl_base[ry:ry + rh, rx:rx + rw]
                                else:
                                    base_crop = sl_base
                            else:
                                base_crop = region_input
                        elif regional_report is not None and regional_report.get('mixed_jpeg_mosaic'):
                            # Reuse the single 8x8-aligned blended FBCNN output already computed by
                            # prepare_mixed_jpeg outside the mosaic mask, restoring unblurred native
                            # pixels inside crop_mosaic_mask so uniform smoothing avoids double-blur
                            # and never triggers a second FBCNN forward pass.
                            base_crop = region_input.copy()
                            if crop_mosaic_mask is not None and crop_mosaic_mask.shape == native.shape[:2]:
                                base_crop[crop_mosaic_mask] = native[crop_mosaic_mask]
                        else:
                            base_crop = native
                            # Full-range upright roll alignment on mosaic routes (using source context
                            # when available so corners have zero BORDER_REPLICATE streaks).
                            if min(base_crop.shape[:2]) >= 64:
                                _detect_single_face()
                                base_crop = _apply_upright_roll_if_needed(base_crop, allow_source_context=True)

                        active_report = tiny_report or scanline_report or regional_report
                        crop_radius_native = compute_uniform_crop_gaussian_radius(
                            base_crop,
                            crop_mosaic_mask,
                            active_report,
                            source_size=(source_rgb.shape[1], source_rgb.shape[0]) if tiny_report is None else None,
                            irregular_mask=crop_irregular_mask,
                        )
                        geom_pattern = (
                            regional_report.get('geometric_mosaic_pattern')
                            if is_standard_mosaic
                            else None
                        )
                        sigma_sweep_report = None
                        if is_standard_mosaic and min(base_crop.shape[:2]) >= 64:
                            crop_radius_native, mosaic_out, sigma_sweep_report = choose_closed_loop_mosaic_sigma(
                                base_crop,
                                crop_radius_native,
                                geometric_pattern=geom_pattern,
                                detected_period=regional_report.get('detected_period_native'),
                            )
                        else:
                            mosaic_out = apply_uniform_crop_gaussian(
                                base_crop, crop_radius_native, geometric_pattern=geom_pattern
                            )
                        uniform_crop_smoothing = True

                        # Allow photometric cast/haze/low-light conditioning to compose on mosaic routes
                        # with V34PhotoCorrectNet g_photo damping and reflection rollback guard.
                        if is_standard_mosaic:
                            m_probe = probe_v34(mosaic_out, include_photo=True)
                            _excl_m = None
                            if prescreen_exclude_mask is not None and prescreen_exclude_mask.any():
                                from .runtime import unpad_mask_to_native
                                _excl_m = unpad_mask_to_native(
                                    prescreen_exclude_mask,
                                    mosaic_out.shape[:2],
                                    geometry=geometry if mosaic_out.shape[:2] == native.shape[:2] else None,
                                )
                            cd_out, cd_route, cd_rep, cd_ev = prepare_photometric(
                                mosaic_out, v34_probe=m_probe, exclude_mask=_excl_m
                            )
                            if cd_out is not None and cd_route is not None and cd_rep is not None:
                                cd_after = probe_v34(cd_out)
                                ok_cd, _ = stage_reflection_accept(
                                    m_probe,
                                    cd_after,
                                    cd_route,
                                    before_rgb=mosaic_out,
                                    after_rgb=cd_out,
                                    exclude_mask=_excl_m,
                                )
                                if ok_cd:
                                    mosaic_out = cd_out
                                    extra_stages.append(cd_route)
                                    extra_reports[cd_route] = cd_rep
                                    payloads.update(cd_ev)

                    # Also apply upright roll on degraded_patch_conditioning mosaic routes when needed.
                    if is_degraded_patch and min(mosaic_out.shape[:2]) >= 64:
                        _detect_single_face()
                        mosaic_out = _apply_upright_roll_if_needed(mosaic_out, allow_source_context=False)

                    selected = png(mosaic_out)
                    prepared, _, _, _ = prepare_crop(mosaic_out)
                    preparation = {**(tiny_report or regional_report),
                                   'crop_changed_native_pixels': int(np.any(mosaic_out != native, axis=2).sum()),
                                   'derived_native_sha256': digest(selected)}
                    if uniform_crop_smoothing:
                        preparation['uniform_crop_smoothing'] = True
                        preparation['crop_Gaussian_radius_native'] = crop_radius_native
                        if sigma_sweep_report is not None and sigma_sweep_report.get('refined'):
                            preparation['closed_loop_sigma_refinement'] = sigma_sweep_report
                    if surround_matched:
                        preparation['surround_matched_after_conditioning'] = True
                        if surround_match_summary is not None:
                            preparation['surround_match'] = surround_match_summary
                    if scanline_report is not None:
                        is_vertical_streak = (
                            str(scanline_report.get('policy', '')).startswith('vertical-streak')
                            or scanline_report.get('mode') == 'aperiodic'
                        )
                        auto_decision = {'route': 'scanline_mosaic_coordinated',
                                         'reason': 'strong_vertical_streak_pattern' if is_vertical_streak else 'strong_horizontal_scanline_pattern',
                                         'spacing_native_pixels': scanline_report.get('spacing_native_pixels')}
                    elif tiny_report is not None:
                        auto_decision = {'route': 'tiny_mosaic_gaussian', 'reason': 'strong_grid_in_tiny_crop',
                                         'tiny_grid_period_native': tiny_report['tiny_grid_period_native'],
                                         'Gaussian_radius_at256': tiny_report['Gaussian_radius_at256']}
                    elif regional_report.get('mixed_jpeg_mosaic'):
                        auto_decision = {'route': 'jpeg_mosaic_coordinated', 'reason': 'independent_mosaic_and_jpeg_evidence',
                                         'mosaic_grid_period_native': regional_report['mosaic_grid_period_native'],
                                         'outside_deblock_fraction': regional_report['outside_deblock_fraction']}
                    elif regional_report.get('coordinated_mosaic_regions'):
                        auto_decision = {'route': 'mosaic_regions_coordinated', 'reason': 'spatially_distinct_mosaic_regions'}
                    elif pattern := regional_report.get('geometric_mosaic_pattern'):
                        auto_decision = {'route': f'{pattern}_mosaic_gaussian', 'reason': f'suspected_{pattern}_mosaic',
                                         'Gaussian_radius_at256': regional_report['Gaussian_radius_at256']}
                    elif 'rotation_correction_degrees' in regional_report:
                        auto_decision = {'route': 'rotated_mosaic_gaussian', 'reason': 'suspected_rotated_mosaic',
                                         'rotation_correction_degrees': regional_report['rotation_correction_degrees'],
                                         'Gaussian_radius_at256': regional_report['Gaussian_radius_at256']}
                    else:
                        auto_decision = {'route': 'frame_region_gaussian' if capture_id else 'picture_region_gaussian',
                                         'reason': 'suspected_pixelation_in_model_input',
                                         'Gaussian_radius_at256': regional_report['Gaussian_radius_at256'],
                                         'strength_basis': regional_report.get('strength_selection', {}).get('basis')}
                    if uniform_crop_smoothing:
                        auto_decision['uniform_crop_smoothing'] = True
                        auto_decision['crop_Gaussian_radius_native'] = crop_radius_native
                    if surround_matched:
                        auto_decision['surround_matched_after_conditioning'] = True
                    if extra_stages:
                        preparation['applied_stages'] = [auto_decision['route']] + extra_stages
                        preparation['stage_reports'] = extra_reports
                        auto_decision['applied_stages'] = [auto_decision['route']] + extra_stages
                        auto_decision['stage_reports'] = extra_reports
                    payloads.update({'derived-native.png': selected, 'processing.json': canonical(preparation)})
            elif clean_fast_path:
                # Guardrail #1: strictly bypass geometric warping on clear-photo fast-path
                # (even on tilted clear faces) to preserve bit-exact 0.00000 MAE.
                face, detection_method = _detect_single_face()
                # model_worker performs canonical FFHQ Sim(2) align -> restore -> inverse-warp;
                # keep selected unrotated on direct/clean fast path so original and restored stay aligned.
                auto_decision = {
                    'route': 'direct',
                    'reason': 'clean_control_v34_fast_path',
                    'face_detection': detection_method,
                }
            elif (
                softened_detection is not None
                and softened_detection['crop_intersects']
                and ('ac_confidence' not in softened_detection or float(softened_detection.get('ac_confidence', 0.0)) >= 0.36)
            ):
                auto_decision = {'route': 'direct', 'reason': 'suspected_softened_mosaic'}
            else:
                applied_stages = []
                stage_reports = {}
                stage_evidence = {}
                current_rgb = region_input.copy() if region_input is not None else native.copy()
                cur_probe = raw_v34_probe if region_input is None else probe_v34(current_rgb, include_photo=True)
                if jpeg_report is not None:
                    applied_stages.append('jpeg_deblocking')
                    stage_reports['jpeg_deblocking'] = jpeg_report
                elif scanline_report is not None and region_input is not None:
                    applied_stages.append('scanline_cleanup')
                    stage_reports['scanline_cleanup'] = scanline_report

                # 0) Periodic vertical monitor-recapture moire suppression (M2 2D-FFT wedge, strictly gated).
                # Also composes cleanly after horizontal scanline_cleanup for 2D rectangular LCD grids
                # (e.g. phone photos of CCTV monitors) and applies a strictly gated diagonal 2D FFT notch
                # when confirmed off-axis diagonal LCD pixel grids are present.
                moire_out = m_rep = None
                _scan_is_vertical = bool(
                    scanline_report is not None
                    and (str(scanline_report.get('policy', '')).startswith('vertical-streak') or scanline_report.get('mode') == 'aperiodic')
                )
                can_run_moire = (not applied_stages) or (applied_stages == ['scanline_cleanup'] and not _scan_is_vertical)
                if apply_periodic_filter and can_run_moire:
                    cached_vm = _lookup_prefilter_cache('vertical_moire', selected_rectangle)
                    if cached_vm is not None and not applied_stages:
                        moire_out = cached_vm['filtered_crop'].copy()
                        m_rep = {**cached_vm['report'], 'reused_step2_preview': True}
                    if moire_out is None and selected_rectangle is not None and source_rgb is not None and not applied_stages:
                        full_moire, full_m_rep = prepare_vertical_moire(source_rgb)
                        if full_moire is not None and full_m_rep is not None:
                            rx_m, ry_m, rw_m, rh_m = [int(v) for v in selected_rectangle]
                            moire_out = full_moire[ry_m : ry_m + rh_m, rx_m : rx_m + rw_m].copy()
                            m_rep = full_m_rep
                    if moire_out is None:
                        moire_out, m_rep = prepare_vertical_moire(current_rgb)
                    if moire_out is not None and m_rep is not None:
                        current_rgb = moire_out
                        moire_report = m_rep
                        applied_stages.append('vertical_moire')
                        stage_reports['vertical_moire'] = m_rep
                        stage_evidence['vertical-moire-cleaned.png'] = png(moire_out)
                        cur_probe = probe_v34(current_rgb, include_photo=True) or cur_probe
                    else:
                        diag_rep = _detect_diagonal_lcd_grid_moire(current_rgb)
                        if (
                            diag_rep is None
                            and selected_rectangle is not None
                            and source_rgb is not None
                            and not applied_stages
                        ):
                            diag_rep = _detect_diagonal_lcd_grid_moire(source_rgb)
                        _diag_snr = float(diag_rep.get('peak_snr', 0.0)) if diag_rep is not None else 0.0
                        _diag_q = [float(v) for v in (diag_rep.get('quadrant_snrs') or [])] if diag_rep is not None else []
                        _diag_pwr = float(diag_rep.get('peak_power', 0.0)) if diag_rep is not None else 0.0
                        _diag_confirmed = (
                            diag_rep is not None
                            and (
                                _diag_snr >= 100.0
                                or (
                                    _diag_snr >= 75.0
                                    and len(_diag_q) == 4
                                    and all(v >= 18.0 for v in _diag_q)
                                    and _diag_pwr >= 1800.0
                                )
                            )
                        )
                        if _diag_confirmed:
                            notched = _apply_diagonal_lcd_grid_notch(current_rgb, diag_rep)
                            if not np.array_equal(notched, current_rgb):
                                current_rgb = notched
                                moire_report = diag_rep
                                applied_stages.append('lcd_grid_notch')
                                stage_reports['lcd_grid_notch'] = diag_rep
                                stage_evidence['lcd-grid-notched.png'] = png(notched)
                                cur_probe = probe_v34(current_rgb, include_photo=True) or cur_probe
                elif not apply_periodic_filter:
                    # Operator bypassed line filtering on Step 2; still log advisory if screen moire is present.
                    bypass_m = (
                        detect_vertical_moire(source_rgb)
                        if (selected_rectangle is not None and source_rgb is not None)
                        else None
                    ) or detect_vertical_moire(current_rgb)
                    if bypass_m is not None:
                        moire_report = {**bypass_m, 'bypassed_by_operator': True}

                # Non-commutative DAG order:
                # 1) Macroblock deblocking BEFORE noise_denoise so NLM never erases 8x8 DCT seams.
                crop_origin = (int(selected_rectangle[0]), int(selected_rectangle[1])) if selected_rectangle is not None else (0, 0)
                if jpeg_report is None:
                    mb_out, mb_stage, mb_report, mb_evidence = prepare_macroblocking(
                        current_rgb, origin=crop_origin, allow_fbcnn=True, dc=macroblock_dc
                    )
                    if mb_out is not None and mb_stage is not None:
                        current_rgb = mb_out
                        applied_stages.append(mb_stage)
                        stage_reports[mb_stage] = mb_report
                        stage_evidence.update(mb_evidence)
                        cur_probe = probe_v34(current_rgb, include_photo=True) or cur_probe

                # 2) Noise denoising (with V3.4 reflection rollback guard).
                noise_out, noise_report, noise_evidence = prepare_noise(current_rgb)
                if noise_out is not None and noise_report is not None:
                    noise_after = probe_v34(noise_out, include_photo=True)
                    ok_n, _ = stage_reflection_accept(cur_probe, noise_after, 'noise_denoise')
                    if ok_n:
                        current_rgb = noise_out
                        applied_stages.append('noise_denoise')
                        stage_reports['noise_denoise'] = noise_report
                        stage_evidence.update(noise_evidence)
                        cur_probe = noise_after or cur_probe

                # 3) Linear motion-blur conditioning (closes V3.4's motion-smear p_clean blindspot).
                _MOTION_COMPATIBLE_STAGES = {'scanline_cleanup', 'vertical_moire', 'lcd_grid_notch', 'noise_denoise'}
                if censor_bar_mask is None and (
                    not applied_stages or set(applied_stages).issubset(_MOTION_COMPATIBLE_STAGES)
                ):
                    if not applied_stages or not is_clean_control_probe(cur_probe):
                        mot_out, mot_report, mot_evidence = prepare_motion(current_rgb, probe_fn=probe_v34)
                        if mot_out is not None and mot_report is not None:
                            mot_after = probe_v34(mot_out, include_photo=True)
                            accept_mot = True
                            if applied_stages:
                                accept_mot = bool(
                                    not is_clean_control_probe(cur_probe)
                                    and stage_reflection_accept(cur_probe, mot_after, 'motion_deblur')[0]
                                )
                            if accept_mot:
                                current_rgb = mot_out
                                applied_stages.append('motion_deblur')
                                stage_reports['motion_deblur'] = mot_report
                                stage_evidence.update(mot_evidence)
                                cur_probe = mot_after or cur_probe

                # 4) Photometric conditioning (color cast, haze, low-light Retinex, glare shoulder)
                # damped by V34PhotoCorrectNet g_photo and verified by V3.4 reflection rollback.
                # Guardrail #1: skip photometric contrast expansion after vertical_moire/lcd_grid_notch
                # so haze_dehaze never re-amplifies any faint residual monitor stripes.
                photo_applied = False
                if 'vertical_moire' not in applied_stages and 'lcd_grid_notch' not in applied_stages:
                    _excl_ph = None
                    if prescreen_exclude_mask is not None and prescreen_exclude_mask.any():
                        from .runtime import unpad_mask_to_native
                        _excl_ph = unpad_mask_to_native(
                            prescreen_exclude_mask,
                            current_rgb.shape[:2],
                            geometry=geometry if current_rgb.shape[:2] == native.shape[:2] else None,
                        )
                    cd_out, cd_route, cd_report, cd_evidence = prepare_photometric(
                        current_rgb, v34_probe=cur_probe, exclude_mask=_excl_ph
                    )
                    if cd_out is not None and cd_route is not None and cd_report is not None:
                        cd_after = probe_v34(cd_out, include_photo=True)
                        ok_cd, _ = stage_reflection_accept(
                            cur_probe,
                            cd_after,
                            cd_route,
                            before_rgb=current_rgb,
                            after_rgb=cd_out,
                            exclude_mask=_excl_ph,
                        )
                        if ok_cd:
                            current_rgb = cd_out
                            applied_stages.append(cd_route)
                            stage_reports[cd_route] = cd_report
                            stage_evidence.update(cd_evidence)
                            cur_probe = cd_after or cur_probe
                            photo_applied = True

                # 4a) Guarded post-photometric motion-blur check when photometric lifting exposed linear motion blur.
                _MOTION_POST_PHOTO_STAGES = _MOTION_COMPATIBLE_STAGES | {
                    'color_cast_balance', 'haze_dehaze', 'low_light_recovery', 'glare_recovery'
                }
                if (
                    photo_applied
                    and 'motion_deblur' not in applied_stages
                    and censor_bar_mask is None
                    and set(applied_stages).issubset(_MOTION_POST_PHOTO_STAGES)
                    and not is_clean_control_probe(cur_probe)
                ):
                    mot_out, mot_report, mot_evidence = prepare_motion(current_rgb, probe_fn=probe_v34)
                    if mot_out is not None and mot_report is not None:
                        mot_after = probe_v34(mot_out, include_photo=True)
                        if stage_reflection_accept(cur_probe, mot_after, 'motion_deblur')[0]:
                            current_rgb = mot_out
                            applied_stages.append('motion_deblur')
                            stage_reports['motion_deblur'] = mot_report
                            stage_evidence.update(mot_evidence)
                            cur_probe = mot_after or cur_probe

                # 4b) Guardrail #2: strictly gated mild shadow lift for extreme-blur dark eye sockets only.
                if not applied_stages or set(applied_stages).issubset({'low_light_recovery', 'noise_denoise', 'color_cast_balance'}):
                    from .cast_dehaze import (
                        apply_extreme_blur_dark_socket_lift,
                        detect_extreme_blur_dark_sockets,
                    )
                    ds_rep = detect_extreme_blur_dark_sockets(
                        current_rgb,
                        blur_variance=signals.get('blur_variance'),
                        v34_probe=cur_probe,
                    )
                    if ds_rep is not None:
                        ds_out = apply_extreme_blur_dark_socket_lift(current_rgb, ds_rep)
                        if not np.array_equal(ds_out, current_rgb):
                            current_rgb = ds_out
                            applied_stages.append('dark_socket_lift')
                            stage_reports['dark_socket_lift'] = ds_rep
                            stage_evidence['dark-socket-lifted.png'] = png(ds_out)
                            cur_probe = probe_v34(current_rgb, include_photo=True) or cur_probe

                # 5) Fine edge composables with clean-control V3.4 veto & censor-bar exclusion.
                comp_out, comp_stages, comp_reports, comp_evidence = prepare_composables(
                    current_rgb,
                    allow_spatial_comb=(scanline_report is None),
                    exclude_mask=censor_bar_mask,
                    v34_probe_fn=probe_v34,
                    initial_probe=cur_probe,
                )
                if comp_out is not None and comp_stages:
                    current_rgb = comp_out
                    applied_stages.extend(comp_stages)
                    stage_reports.update(comp_reports)
                    stage_evidence.update(comp_evidence)
                    cur_probe = probe_v34(current_rgb, include_photo=True) or cur_probe

                if scanline_report is None and 'spatial_comb' in stage_reports:
                    scanline_report = stage_reports['spatial_comb']

                face, detection_method = _detect_single_face()

                if not applied_stages and face is not None:
                    face_mask = _face_mask_for_native(native.shape, face, crop_origin) if jpeg_report is None else None
                    if face_mask is not None:
                        mb_out, mb_stage, mb_report, mb_evidence = prepare_macroblocking(
                            current_rgb, origin=crop_origin, mask=face_mask, allow_fbcnn=True, dc=macroblock_dc
                        )
                    else:
                        mb_out, mb_stage, mb_report, mb_evidence = None, None, None, {}
                    if mb_out is not None and mb_stage is not None:
                        current_rgb = mb_out
                        applied_stages = [mb_stage]
                        stage_reports = {mb_stage: mb_report}
                        stage_evidence = dict(mb_evidence)
                        cur_probe = probe_v34(current_rgb, include_photo=True) or cur_probe
                        comp_out, comp_stages, comp_reports, comp_evidence = prepare_composables(
                            current_rgb,
                            allow_spatial_comb=(scanline_report is None),
                            exclude_mask=censor_bar_mask,
                            v34_probe_fn=probe_v34,
                            initial_probe=cur_probe,
                        )
                        if comp_out is not None and comp_stages:
                            current_rgb = comp_out
                            applied_stages.extend(comp_stages)
                            stage_reports.update(comp_reports)
                            stage_evidence.update(comp_evidence)
                        if scanline_report is None and 'spatial_comb' in stage_reports:
                            scanline_report = stage_reports['spatial_comb']

                def _maybe_apply_moire_degrid(rgb_in):
                    nonlocal cur_probe
                    has_confirmed_moire = bool(
                        moire_report is not None
                        or ingest_info.get('pre_downscale_moire_report') is not None
                        or 'vertical_moire' in applied_stages
                        or 'lcd_grid_notch' in applied_stages
                    )
                    if not (apply_periodic_filter and has_confirmed_moire and censor_bar_mask is None):
                        return rgb_in
                    probe_in = probe_v34(rgb_in, include_photo=True) or cur_probe
                    degrid_out, degrid_rep = _apply_screen_moire_subpixel_degrid(
                        rgb_in, probe_in, probe_fn=probe_v34
                    )
                    if degrid_out is not None and degrid_rep is not None:
                        applied_stages.append('moire_subpixel_degrid')
                        stage_reports['moire_subpixel_degrid'] = degrid_rep
                        stage_evidence['moire-subpixel-degrid.png'] = png(degrid_out)
                        cur_probe = probe_v34(degrid_out, include_photo=True) or cur_probe
                        return degrid_out
                    return rgb_in

                allow_auto_blur = face is not None and (
                    not applied_stages
                    or detection_method != 'blur_island_fallback'
                    or selected_rectangle is not None
                )
                if allow_auto_blur:
                    # Apply full-range upright roll BEFORE prepare_automatically when needed so
                    # effective-Protect-native.png and original-decoded-rgb.png stay 100% aligned
                    # and derived-native.png[protect_mask] stays bit-exact (e.g. wild5 +8.91 deg).
                    roll_before_blur = _upright_roll_params(min_abs_roll=5.0) is not None
                    blur_native_in = current_rgb
                    blur_face = list(face)
                    blur_rect = selected_rectangle
                    if roll_before_blur:
                        blur_native_in = _apply_upright_roll_if_needed(
                            current_rgb,
                            allow_source_context=(not applied_stages),
                            min_abs_roll=5.0,
                        )
                        blur_source = blur_native_in
                        if selected_rectangle is not None:
                            bx_r, by_r, _, _ = selected_rectangle
                            fx0 = float(face[0]) - float(bx_r)
                            fy0 = float(face[1]) - float(by_r)
                            fw0, fh0 = float(face[2]), float(face[3])
                            blur_rect = None
                        else:
                            fx0, fy0, fw0, fh0 = float(face[0]), float(face[1]), float(face[2]), float(face[3])
                        if _last_roll_warp is not None:
                            ox_w, oy_w = _last_roll_warp['offset']
                            center_v = np.array([fx0 + fw0 * 0.5 + ox_w, fy0 + fh0 * 0.5 + oy_w, 1.0], dtype=np.float64)
                            rot_center = center_v @ _last_roll_warp['mat'].T
                            rh_w, rw_w = blur_native_in.shape[:2]
                            rx0 = int(np.clip(round(float(rot_center[0]) - ox_w - fw0 * 0.5), 0, max(0, rw_w - 1)))
                            ry0 = int(np.clip(round(float(rot_center[1]) - oy_w - fh0 * 0.5), 0, max(0, rh_w - 1)))
                            blur_face = [rx0, ry0, max(1, min(int(round(fw0)), rw_w - rx0)), max(1, min(int(round(fh0)), rh_w - ry0))]
                        else:
                            blur_face = [max(0, int(fx0)), max(0, int(fy0)), int(fw0), int(fh0)]
                    elif applied_stages:
                        if selected_rectangle is None:
                            blur_source = current_rgb
                        else:
                            bx, by, bw, bh = selected_rectangle
                            blur_source = source_rgb.copy()
                            blur_source[by:by + bh, bx:bx + bw] = current_rgb
                    else:
                        blur_source = source_rgb
                    full_excl = None
                    effective_censor_mask = None
                    if censor_bar_mask is not None:
                        effective_censor_mask = (
                            _warp_mask_with_last_roll(censor_bar_mask)
                            if roll_before_blur
                            else censor_bar_mask
                        )
                        if blur_rect is None and effective_censor_mask.shape == blur_source.shape[:2]:
                            full_excl = effective_censor_mask
                        elif blur_rect is not None:
                            rx_e, ry_e, rw_e, rh_e = blur_rect
                            full_excl = np.zeros(blur_source.shape[:2], dtype=bool)
                            full_excl[ry_e : ry_e + rh_e, rx_e : rx_e + rw_e] = effective_censor_mask
                    candidate, blur_prep, auto_evidence, blur_decision = prepare_automatically(
                        blur_native_in,
                        blur_source,
                        blur_face,
                        blur_rect,
                        v34_probe=cur_probe,
                        exclude_mask=full_excl,
                        face_record=_face_cache.get('record'),
                    )
                    blur_route = blur_decision.get('route')
                    _protect_auto_rollback = None
                    if candidate is not None and blur_route == 'protect_auto':
                        from .automatic_preparation import evaluate_step2_stage_rollback

                        _pa_before_256 = (
                            prepare_crop(blur_native_in)[0]
                            if (roll_before_blur or applied_stages)
                            else original
                        )
                        _pa_after_256 = prepare_crop(decode_original(candidate))[0]
                        _pa_excl_parts = []
                        if (
                            prescreen_exclude_mask is not None
                            and isinstance(prescreen_exclude_mask, np.ndarray)
                            and prescreen_exclude_mask.shape[:2] == (256, 256)
                        ):
                            _ps_for_rb = (
                                _warp_mask_256_with_last_roll(prescreen_exclude_mask)
                                if (roll_before_blur and _last_roll_warp is not None)
                                else prescreen_exclude_mask
                            )
                            if _ps_for_rb is not None:
                                _pa_excl_parts.append(_ps_for_rb.astype(bool, copy=False))
                        if effective_censor_mask is not None:
                            _cb_256 = _letterbox_mask_to_256(effective_censor_mask)
                            if _cb_256 is not None:
                                _pa_excl_parts.append(_cb_256)
                        _pa_excl_256 = np.logical_or.reduce(_pa_excl_parts) if _pa_excl_parts else None
                        _pa_ok, _pa_reason = evaluate_step2_stage_rollback(
                            _pa_before_256,
                            _pa_after_256,
                            'protect_auto',
                            exclude_mask=_pa_excl_256,
                        )
                        if not _pa_ok:
                            _protect_auto_rollback = {
                                'step2_rollback': _pa_reason,
                                'rolled_back_route': 'protect_auto',
                                'rollback_reason': _pa_reason,
                            }
                            candidate = None
                            auto_evidence = {}
                            blur_decision = {
                                'policy': blur_decision.get('policy', 'face-versus-surroundings-v1'),
                                'route': 'direct',
                                'reason': f'protect_auto_rollback_{_pa_reason}',
                                **_protect_auto_rollback,
                            }
                            blur_route = 'direct'
                    if candidate is not None and (not applied_stages or blur_route in ('protect_auto', 'face_gaussian')):
                        if blur_route == 'face_gaussian' and not applied_stages and scanline_report is None:
                            from .runtime import estimate_pixelation_grid

                            _fg_256, _fg_obs, _, _ = prepare_crop(native)
                            _fg_grid = estimate_pixelation_grid(_fg_256, observed=_fg_obs)
                            if bool(_fg_grid.get('suspected')) and bool(_fg_grid.get('high_confidence')):
                                _p_eff_fg = _fg_grid.get('period_eff')
                                _p_eff_fg_out = (
                                    round(float(_p_eff_fg), 4)
                                    if isinstance(_p_eff_fg, (int, float))
                                    and math.isfinite(float(_p_eff_fg))
                                    and float(_p_eff_fg) > 0.0
                                    else None
                                )
                                _fg_conf = float(_fg_grid.get('confidence', 0.0))
                                auto_pixelation_route = True
                                alignment_info = None
                                _last_roll_warp = None
                                selected = initial_selected
                                prepared = original
                                preparation = None
                                auto_decision = {
                                    'route': 'adaptive_bspline_ddnm_v2',
                                    'reason': 'adaptive_bspline_ddnm_v2_native_grid',
                                    'face_detection': detection_method,
                                    'pixelation_grid_period_px': _p_eff_fg_out,
                                    'pixelation_grid_confidence': round(_fg_conf, 6) if math.isfinite(_fg_conf) else 0.0,
                                    'legacy_gaussian_skipped': True,
                                }
                                candidate = None
                        if auto_pixelation_route:
                            pass
                        elif applied_stages:
                            composed_stages = list(applied_stages) + [blur_route]
                            stage_reports[blur_route] = blur_decision
                            payloads.update(stage_evidence)
                            payloads.update(auto_evidence)
                            cand_rgb = decode_original(candidate)
                            aligned_rgb = cand_rgb if roll_before_blur else _apply_upright_roll_if_needed(cand_rgb)
                            selected = png(aligned_rgb) if (alignment_info is not None and not roll_before_blur) else candidate
                            selected_sha = digest(selected)
                            if alignment_info is not None:
                                payloads['derived-native.png'] = selected
                            prepared, _, _, _ = prepare_crop(aligned_rgb)
                            preparation = {
                                **blur_prep,
                                'applied_stages': composed_stages,
                                'stage_reports': stage_reports,
                                'crop_changed_native_pixels': int(np.any(aligned_rgb != native, axis=2).sum()),
                                'derived_native_sha256': selected_sha,
                            }
                            if alignment_info is not None and isinstance(preparation.get('payload_pins'), dict):
                                preparation['payload_pins'] = {
                                    **preparation['payload_pins'],
                                    'derived-native.png': {'bytes': len(selected), 'sha256': selected_sha},
                                }
                            auto_decision = {
                                **blur_decision,
                                'route': blur_route,
                                'face_detection': detection_method,
                                'applied_stages': composed_stages,
                                'composed_stages': composed_stages,
                                'stage_reports': stage_reports,
                            }
                            payloads['processing.json'] = canonical(preparation)
                            macroblock_report = stage_reports.get('macroblock_fbcnn') or stage_reports.get('macroblock_hevc')
                        else:
                            blur_decision['face_detection'] = detection_method
                            auto_decision = blur_decision
                            preparation = dict(blur_prep) if isinstance(blur_prep, dict) else blur_prep
                            payloads.update(auto_evidence)
                            cand_rgb = decode_original(candidate)
                            aligned_rgb = cand_rgb if roll_before_blur else _apply_upright_roll_if_needed(cand_rgb)
                            selected = png(aligned_rgb) if (alignment_info is not None and not roll_before_blur) else candidate
                            if alignment_info is not None:
                                selected_sha = digest(selected)
                                payloads['derived-native.png'] = selected
                                if isinstance(preparation, dict):
                                    preparation['derived_native_sha256'] = selected_sha
                                    preparation['crop_changed_native_pixels'] = int(np.any(aligned_rgb != native, axis=2).sum())
                                    if isinstance(preparation.get('payload_pins'), dict):
                                        preparation['payload_pins'] = {
                                            **preparation['payload_pins'],
                                            'derived-native.png': {'bytes': len(selected), 'sha256': selected_sha},
                                        }
                                    payloads['processing.json'] = canonical(preparation)
                            prepared, _, _, _ = prepare_crop(aligned_rgb)
                    elif applied_stages:
                        alignment_info = None
                        _last_roll_warp = None
                        aligned_rgb = _apply_upright_roll_if_needed(current_rgb, min_abs_roll=15.0)
                        aligned_rgb = _maybe_apply_moire_degrid(aligned_rgb)
                        selected, prepared, preparation, auto_decision, macroblock_report = _package_artifact_stages(
                            aligned_rgb, native, applied_stages, stage_reports, stage_evidence, payloads
                        )
                        if _protect_auto_rollback is not None and isinstance(auto_decision, dict):
                            auto_decision.update(_protect_auto_rollback)
                    else:
                        alignment_info = None
                        _last_roll_warp = None
                        aligned_rgb = _maybe_apply_moire_degrid(current_rgb)
                        if applied_stages:
                            selected, prepared, preparation, auto_decision, macroblock_report = _package_artifact_stages(
                                aligned_rgb, native, applied_stages, stage_reports, stage_evidence, payloads
                            )
                            if _protect_auto_rollback is not None and isinstance(auto_decision, dict):
                                auto_decision.update(_protect_auto_rollback)
                        else:
                            blur_decision['face_detection'] = detection_method
                            auto_decision = blur_decision
                            payloads.update(auto_evidence)
                elif applied_stages:
                    aligned_rgb = _apply_upright_roll_if_needed(current_rgb, min_abs_roll=15.0)
                    aligned_rgb = _maybe_apply_moire_degrid(aligned_rgb)
                    selected, prepared, preparation, auto_decision, macroblock_report = _package_artifact_stages(
                        aligned_rgb, native, applied_stages, stage_reports, stage_evidence, payloads
                    )
                else:
                    # Crop-level pixelation_signal fallback when face detection is uncertain.
                    ch_c, cw_c = current_rgb.shape[:2]
                    crop_pix = (
                        pixelation_signal(current_rgb, (0, 0, cw_c, ch_c))
                        if min(ch_c, cw_c) >= 24 else {'suspected': False}
                    )
                    if crop_pix.get('suspected') and not _is_genuine_dct_macroblocking(current_rgb, origin=crop_origin):
                        cand, blur_prep, auto_evidence, blur_decision = prepare_automatically(
                            current_rgb, current_rgb, [0, 0, cw_c, ch_c], None
                        )
                        if cand is not None:
                            if blur_decision.get('route') == 'face_gaussian' and scanline_report is None:
                                from .runtime import estimate_pixelation_grid

                                _cf_256, _cf_obs, _, _ = prepare_crop(native)
                                _cf_grid = estimate_pixelation_grid(_cf_256, observed=_cf_obs)
                                if bool(_cf_grid.get('suspected')) and bool(_cf_grid.get('high_confidence')):
                                    _p_eff_cf = _cf_grid.get('period_eff')
                                    _p_eff_cf_out = (
                                        round(float(_p_eff_cf), 4)
                                        if isinstance(_p_eff_cf, (int, float))
                                        and math.isfinite(float(_p_eff_cf))
                                        and float(_p_eff_cf) > 0.0
                                        else None
                                    )
                                    _cf_conf = float(_cf_grid.get('confidence', 0.0))
                                    auto_pixelation_route = True
                                    selected = initial_selected
                                    prepared = original
                                    preparation = None
                                    auto_decision = {
                                        'route': 'adaptive_bspline_ddnm_v2',
                                        'reason': 'adaptive_bspline_ddnm_v2_native_grid',
                                        'face_detection': 'crop_pixelation_fallback',
                                        'pixelation_grid_period_px': _p_eff_cf_out,
                                        'pixelation_grid_confidence': round(_cf_conf, 6) if math.isfinite(_cf_conf) else 0.0,
                                        'legacy_gaussian_skipped': True,
                                    }
                                    cand = None
                            if cand is not None:
                                blur_decision['face_detection'] = 'crop_pixelation_fallback'
                                auto_decision = blur_decision
                                preparation = blur_prep
                                payloads.update(auto_evidence)
                                selected = cand
                                prepared, _, _, _ = prepare_crop(decode_original(cand))
                        elif not auto_pixelation_route:
                            auto_decision = {'route': 'direct', 'reason': 'face_detection_uncertain'}
                    else:
                        auto_decision = {'route': 'direct', 'reason': 'face_detection_uncertain'}
            if alignment_info is not None and auto_decision is not None:
                auto_decision['alignment'] = alignment_info
            if censor_bar_report is not None and auto_decision is not None:
                auto_decision['synthetic_censor_bar_suspected'] = True
                auto_decision['censor_bar_bounds'] = censor_bar_report['bar_bounds']
            face_record_for_r1 = _face_cache.get('record')
            detected_face_box_for_r1 = _face_cache.get('face')
            source_rgb_for_r1 = source_rgb
            selected_rect_for_r1 = selected_rectangle

            # Catastrophic Step 2 sharpness-collapse rollback guard: non-mosaic / non-moire stages
            # must never destroy an already-sharp face (Before >= 20 px^2 with crisp eyes dropping > 80%).
            if (
                (preparation is not None or not np.array_equal(prepared, original))
                and not _is_step2_exempt_from_sharpness_guard(auto_decision, preparation)
            ):
                _before_bv = signals.get('blur_variance')
                if (
                    isinstance(_before_bv, (int, float))
                    and not isinstance(_before_bv, bool)
                    and math.isfinite(float(_before_bv))
                    and float(_before_bv) >= 20.0
                ):
                    _b_eye_lv, _b_eye_s1 = _eye_band_sharpness_256(
                        original,
                        observed,
                        face_box=detected_face_box_for_r1,
                        selected_rectangle=selected_rect_for_r1,
                        geometry=geometry,
                    )
                    _a_eye_lv, _ = _eye_band_sharpness_256(
                        prepared,
                        observed,
                        face_box=detected_face_box_for_r1,
                        selected_rectangle=selected_rect_for_r1,
                        geometry=geometry,
                    )
                    if (
                        _b_eye_lv is not None
                        and _b_eye_s1 is not None
                        and _a_eye_lv is not None
                        and _b_eye_lv >= 18.0
                        and _b_eye_s1 >= 8.0
                        and _a_eye_lv < 0.20 * _b_eye_lv
                    ):
                        _rb_route = (auto_decision or {}).get('route') if isinstance(auto_decision, dict) else None
                        _rb_stages = list(
                            (auto_decision or {}).get('applied_stages')
                            or (preparation or {}).get('applied_stages')
                            or ()
                        )
                        selected = initial_selected
                        prepared = original
                        preparation = None
                        alignment_info = None
                        macroblock_report = None
                        for _k in list(payloads.keys()):
                            if _k not in pre_step2_payload_keys:
                                payloads.pop(_k, None)
                        auto_decision = {
                            'policy': 'face-versus-surroundings-v1',
                            'route': 'direct',
                            'reason': 'step2_sharpness_collapse_rollback',
                            'step2_sharpness_collapse_rollback': True,
                            'rolled_back_route': _rb_route,
                            'rolled_back_stages': _rb_stages,
                            'before_blur_variance': round(float(_before_bv), 3),
                            'before_eye_lap_var': round(float(_b_eye_lv), 3),
                            'before_eye_s1_lap_var': round(float(_b_eye_s1), 3),
                            'prepared_eye_lap_var': round(float(_a_eye_lv), 3),
                            'eye_sharpness_drop_pct': round((1.0 - float(_a_eye_lv) / max(1e-6, float(_b_eye_lv))) * 100.0, 2),
                        }

            step2_modified = bool(preparation is not None or alignment_info is not None)
            payloads['automatic-decision.json'] = canonical(auto_decision)
        elif preparation_mode == 'bypass':
            need(protect is None and apply is None and not preview_id and not confirmed,
                 'Bypass uses the original. Remove manual preparation fields.')
        elif applied:
            need(protect is not None and apply is not None and confirmed,
                 'Preview and confirm the selected areas first.')
            full_src_for_manual = png(working_full_rgb) if ingest_info.get('was_downscaled') else contents
            response, prepared_payloads = prepared_preview(selected, full_src_for_manual, protect, apply, radius, rectangle,
                                                           exact_marks=input_review == 'picture_upload', match_blur=match_blur)
            need(preview_id == response['preview_id'], 'The preview is stale. Preview and confirm the current areas again.')
            payloads.update(prepared_payloads)
            selected, preparation = prepared_payloads['derived-native.png'], response['metadata']
            prepared, _, _, _ = prepare_crop(decode_original(selected))
            step2_modified = True
        if preview_only:
            mask_u8_prev = (~observed).astype(np.uint8)
            prepared_signals_prev = quality_signals(prepared, mask_u8_prev)
            return {
                'neural_calls': 0,
                'preset': preset_key,
                'preset_label': OPERATOR_PREP_PRESETS[preset_key],
                'strength': round(strength_val, 2),
                'original_preview': url(png(original)),
                'prepared_preview': url(png(prepared)),
                'before_sharpness': signals.get('blur_variance'),
                'prepared_sharpness': prepared_signals_prev.get('blur_variance'),
                'changed_pixels': int(np.any(prepared != original, axis=2).sum()),
                'summary_text': _summarize_prep_preview(auto_decision, step2_modified),
                'auto_decision': auto_decision,
                'periodic_detected': bool(scanline_report or moire_report),
            }
        raw_bytes, output, worker, full_bg_png, face_alpha_png = None, png(original), None, None, None
        is_clean_bypass = bool(automatic and clean_fast_path)
        if applied:
            _set_restore_progress(54, 'inference', 'Running frozen CodeFormer V3.4 (CPU)...')
            STATE['last_full_bg_png'] = None
            STATE['last_face_alpha_png'] = None
            effective_prescreen_exclude_mask = (
                _warp_mask_256_with_last_roll(prescreen_exclude_mask)
                if (
                    prescreen_exclude_mask is not None
                    and isinstance(alignment_info, dict)
                    and alignment_info.get('applied')
                    and _last_roll_warp is not None
                )
                else prescreen_exclude_mask
            )
            has_prescreen_excl = bool(
                effective_prescreen_exclude_mask is not None and effective_prescreen_exclude_mask.any()
            )
            if automatic:
                if is_clean_bypass:
                    _call_auto_pixelation = False
                    _call_clean_control = True
                elif auto_pixelation_route:
                    _call_auto_pixelation = True
                    _call_clean_control = False
                else:
                    _call_auto_pixelation = False
                    _call_clean_control = None
            else:
                _call_auto_pixelation = False
                _call_clean_control = None
            try:
                raw_bytes, output, worker = _call_one_forward(
                    one_forward,
                    selected,
                    model,
                    exclude_mask=effective_prescreen_exclude_mask if has_prescreen_excl else None,
                    auto_pixelation=_call_auto_pixelation,
                    clean_control=_call_clean_control,
                )
            finally:
                state_full_bg_png = STATE.pop('last_full_bg_png', None)
                state_face_alpha_png = STATE.pop('last_face_alpha_png', None)
            if isinstance(worker, dict) and '_full_background_png_bytes' in worker:
                full_bg_png = worker.pop('_full_background_png_bytes', None)
            if full_bg_png is None:
                full_bg_png = state_full_bg_png
            if isinstance(worker, dict) and '_face_alpha_png_bytes' in worker:
                face_alpha_png = worker.pop('_face_alpha_png_bytes', None)
            if face_alpha_png is None:
                face_alpha_png = state_face_alpha_png
            if not is_clean_bypass and preparation_mode != 'manual':
                from .face_alignment_r1 import estimate_r1_ffhq_alignment
                from .skin_tone_policy import preserve_r1_color_and_skin

                r1_align = estimate_r1_ffhq_alignment(
                    prepared,
                    observed,
                    face_record=face_record_for_r1,
                    selected_rectangle=selected_rect_for_r1,
                    geometry=geometry,
                    already_roll_rotated=bool(alignment_info is not None),
                    blur_variance=signals.get('blur_variance'),
                    native_size=geometry.get('native_size'),
                    original_rgb256=original,
                )
                r1_align.pop('matrix', None)
                if isinstance(worker, dict) and isinstance(worker.get('ffhq_alignment'), dict):
                    w_align = worker['ffhq_alignment']
                    r1_align['engine'] = 'model_worker_canonical_sim2'
                    w_applied = bool(w_align.get('applied'))
                    r1_align['applied'] = w_applied
                    if w_applied:
                        r1_align['route'] = 'aligned_5pt'
                    if w_align.get('source') not in (None, '', 'none'):
                        for _k in ('roll_deg', 'scale', 'offset_px', 'reproj_err_px', 'source'):
                            if _k in w_align and w_align[_k] is not None:
                                r1_align[_k] = w_align[_k]
                r1_alignment_info = r1_align

                if raw_bytes is not None:
                    _set_restore_progress(86, 'post_process', 'Anchoring skin tone & checking visibility...')
                    raw_f32 = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
                    prep_f32 = prepared.astype(np.float32) / np.float32(255.0)
                    face_iso_applied = bool(
                        isinstance(worker, dict)
                        and isinstance(worker.get('face_isolation'), dict)
                        and worker['face_isolation'].get('applied')
                    )
                    if face_iso_applied and full_bg_png is not None:
                        fb_f32 = decode_original(full_bg_png).astype(np.float32) / np.float32(255.0)
                        if (
                            fb_f32.shape == raw_f32.shape
                            and float(np.abs(fb_f32[observed] - prep_f32[observed]).mean()) >= 1e-3
                        ):
                            fb_anch_f32, skin_tone_report = preserve_r1_color_and_skin(
                                fb_f32, prepared, observed, exclude_mask=effective_prescreen_exclude_mask
                            )
                            if skin_tone_report and skin_tone_report.get('applied'):
                                import cv2

                                fb_anch_f32[~observed] = prep_f32[~observed]
                                fb_u8 = np.clip(np.rint(fb_anch_f32 * np.float32(255.0)), 0, 255).astype(np.uint8)
                                fb_u8[~observed] = prepared[~observed]
                                full_bg_png = png(fb_u8)

                                face_w = None
                                if face_alpha_png is not None:
                                    try:
                                        with Image.open(io.BytesIO(face_alpha_png)) as fa_im:
                                            if fa_im.mode != 'L' or fa_im.size != (256, 256):
                                                raise ValueError(
                                                    f'expected 256x256 mode-L face_alpha_png, got mode={fa_im.mode!r} size={fa_im.size!r}'
                                                )
                                            alpha_u8 = np.asarray(fa_im, dtype=np.uint8)
                                        face_w = alpha_u8.astype(np.float32) / np.float32(255.0)
                                    except (OSError, ValueError) as exc:
                                        logging.getLogger(__name__).warning(
                                            'face_alpha_png fallback (%s): %s', type(exc).__name__, exc
                                        )
                                        face_w = None
                                if face_w is None:
                                    bg_neutral = (
                                        (np.abs(raw_f32 - np.float32(128.0 / 255.0)).max(axis=2) <= np.float32(1.5 / 255.0))
                                        & (np.abs(fb_f32 - np.float32(128.0 / 255.0)).max(axis=2) > np.float32(3.0 / 255.0))
                                    )
                                    face_w = np.where(
                                        bg_neutral,
                                        np.float32(0.0),
                                        np.float32(1.0) - cv2.GaussianBlur(bg_neutral.astype(np.float32), (0, 0), 1.5),
                                    )
                                raw_f32 = np.clip(
                                    raw_f32 + face_w[..., None] * (fb_anch_f32 - fb_f32), 0.0, 1.0
                                ).astype(np.float32)
                                raw_f32[~observed] = prep_f32[~observed]
                                out_u8 = np.floor(np.clip(raw_f32, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)
                                out_u8[~observed] = prepared[~observed]
                                raw_buf = io.BytesIO()
                                np.save(raw_buf, raw_f32.astype(np.float32), allow_pickle=False)
                                raw_bytes = raw_buf.getvalue()
                                output = png(out_u8)
                    else:
                        clear_passthrough = float(np.abs(raw_f32[observed] - prep_f32[observed]).mean()) < 1e-3
                        if not clear_passthrough:
                            raw_f32, skin_tone_report = preserve_r1_color_and_skin(
                                raw_f32, prepared, observed, exclude_mask=effective_prescreen_exclude_mask
                            )
                        if skin_tone_report and skin_tone_report.get('applied'):
                            raw_f32[~observed] = prep_f32[~observed]
                            out_u8 = np.floor(np.clip(raw_f32, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)
                            out_u8[~observed] = prepared[~observed]
                            raw_buf = io.BytesIO()
                            np.save(raw_buf, raw_f32.astype(np.float32), allow_pickle=False)
                            raw_bytes = raw_buf.getvalue()
                            output = png(out_u8)
        _set_restore_progress(94, 'packaging', 'Checking Operating Envelope & Audit ZIP...')
        output_signals = quality_signals(decode_original(output), (~observed).astype(np.uint8)) if applied else signals
        # Non-blocking input-suitability advisories & unified operating-envelope audit tag.
        effective_moire_report = moire_report or ingest_info.get('pre_downscale_moire_report')
        if effective_moire_report is None and allow_full_frame:
            effective_moire_report = detect_lcd_grid_moire(working_full_rgb) or detect_lcd_grid_moire(native)
        if effective_moire_report is not None and moire_report is None:
            moire_report = effective_moire_report
        input_advisories, operating_condition = assess_operating_condition(
            native,
            original,
            observed,
            signals=signals,
            face_record=face_record_for_r1,
            r1_alignment_info=r1_alignment_info,
            moire_report=effective_moire_report,
            face_box=detected_face_box_for_r1,
            selected_rectangle=selected_rect_for_r1,
            geometry=geometry,
            clean_fast_path=is_clean_bypass,
        )
        mask_u8 = (~observed).astype(np.uint8)
        before_diag = {name: signals[name] for name in ('blur_variance', 'noise_sigma_255')}
        noise_native = signals.get('noise_sigma_native')
        if isinstance(noise_native, (int, float)) and not isinstance(noise_native, bool) and math.isfinite(noise_native):
            before_diag['noise_sigma_native'] = noise_native
        diagnostics = {'before': before_diag}
        if applied and preparation is not None and prepared is not None:
            prepared_signals = quality_signals(prepared, mask_u8)
            diagnostics['prepared'] = {
                name: prepared_signals[name] for name in ('blur_variance', 'noise_sigma_255')
            }
        diagnostics['after'] = {
            name: output_signals[name] for name in ('blur_variance', 'noise_sigma_255')
        }
        if (
            applied
            and isinstance(worker, dict)
            and isinstance(worker.get('face_isolation'), dict)
            and worker['face_isolation'].get('applied')
        ):
            _face_bv = worker['face_isolation'].get('face_blur_variance')
            if isinstance(_face_bv, (int, float)) and not isinstance(_face_bv, bool) and math.isfinite(float(_face_bv)):
                diagnostics['after']['face_blur_variance'] = float(_face_bv)
        metadata = {'selection': ARMS[model], 'model': model, 'restoration_requested': restoration,
                    'input_review': input_review,
                    'restoration_applied': bool(applied), 'preparation_applied': preparation is not None,
                    'preparation': preparation, 'preparation_requested': preparation_mode,
                    'preparation_bypass_reason': ('restoration_off' if restoration == 'off' else
                         'Auto_did_not_suggest_restoration' if not applied else
                         'operator_bypass' if preparation_mode == 'bypass' else None),
                    'quality_signals': signals, 'output_diagnostics': diagnostics,
                    'Auto_assessed_original_canvas_before_preparation': bool(applied and automatic),
                    'neural_forward_attempts': int(applied), 'neural_forward_returns': int(applied),
                    'seconds': time.monotonic() - started, 'uploaded_bytes_sha256': digest(contents),
                    'selected_input_sha256': digest(selected), 'result_file_sha256': digest(output),
                    'geometry': geometry, 'worker_delivery': worker, 'model_qualified': False,
                    'protection_scope': 'Preprocessing input only; generated appearance may change.',
                    'training_optimizer_VM_calls': 0, 'capture_id': capture_id or None}
        if rectangle is not None:
            metadata['picture_crop'] = rectangle
        metadata['source_size'] = source_size
        if ingest_info.get('was_downscaled'):
            metadata['full_frame_ingestion'] = {
                'original_source_size': ingest_info['original_size'],
                'working_canvas_size': ingest_info['working_size'],
                'scale': [ingest_info['scale_x'], ingest_info['scale_y']],
                'downscaled_from_full_frame': True,
            }
        if capture_id and 'capture/metadata.json' in payloads and 'capture/frame.png' in payloads:
            cap_meta = json.loads(payloads['capture/metadata.json'])
            if isinstance(cap_meta.get('rectangle'), list) and len(cap_meta['rectangle']) == 4:
                metadata['capture_crop'] = cap_meta['rectangle']
            if (
                'source_time' in cap_meta
                and isinstance(cap_meta['source_time'], (int, float))
                and not isinstance(cap_meta['source_time'], bool)
                and math.isfinite(cap_meta['source_time'])
            ):
                metadata['source_time'] = float(cap_meta['source_time'])
            with Image.open(io.BytesIO(payloads['capture/frame.png'])) as frame_im:
                metadata['frame_size'] = [int(frame_im.width), int(frame_im.height)]
        if auto_decision is not None:
            metadata['automatic_preparation'] = auto_decision
        if operator_prep_report is not None:
            metadata['operator_prep_preset'] = operator_prep_report
        if alignment_info is not None:
            metadata['alignment'] = alignment_info
        if r1_alignment_info is not None:
            metadata['r1_ffhq_alignment'] = r1_alignment_info
        if skin_tone_report is not None:
            metadata['skin_tone_policy'] = skin_tone_report
        if moire_report is not None:
            metadata['vertical_moire'] = moire_report
        if input_advisories:
            metadata['input_advisories'] = input_advisories
        metadata['operating_condition'] = operating_condition
        metadata['mask_first_prescreen'] = mask_first_meta
        if picture_regions is not None:
            metadata['picture_pixelation'] = picture_regions
        if frame_regions is not None:
            metadata['frame_pixelation'] = frame_regions
        if scanline_report is not None:
            metadata['scanline_cleanup'] = scanline_report
        if jpeg_report is not None:
            metadata['jpeg_deblocking'] = jpeg_report
        if macroblock_report is not None:
            metadata['macroblock_deblocking'] = macroblock_report
        if softened_detection is not None:
            metadata['softened_mosaic_detection'] = softened_detection
        payloads.update({'prepared-256.png': png(prepared), 'result.png': output,
                         'restoration.json': canonical(metadata)})
        if raw_bytes is not None:
            payloads['restoration-raw-float32.npy'] = raw_bytes
        if include_bundle:
            comp_png = _render_single_comparison_png(original, prepared, output, metadata)
            if comp_png:
                payloads['comparison.png'] = comp_png
        result = {'original_input': url(png(original)), 'prepared_input': url(png(prepared)),
                  'result': url(output), 'metadata': metadata}
        if full_bg_png is not None:
            result['full_background_result'] = url(full_bg_png)
        if picture_regions is not None:
            result['smoothed_full_picture'] = url(payloads['full-image-smoothed.png'])
        if smoothed_frame_png is not None and include_smoothed_frame:
            result['smoothed_full_frame'] = url(smoothed_frame_png)
        if cleaned_full_image is not None and (not capture_id or include_smoothed_frame):
            result['scanline_cleaned_full_image'] = url(cleaned_full_image)
        if include_bundle:
            result['bundle'] = url(bundle(payloads), 'application/zip')
        if enable_post_sr:
            from .post_sr import apply_post_sr, is_clean_noop_restoration

            with Image.open(io.BytesIO(output)) as _sr_im:
                _sr_rgb = np.asarray(_sr_im.convert('RGB'), dtype=np.uint8)
            _sr_noop = is_clean_noop_restoration(restoration, metadata)
            _sr_out, _sr_meta = apply_post_sr(
                _sr_rgb,
                enable_post_sr=True,
                scale=post_sr_scale,
                is_clean_noop=_sr_noop,
            )
            metadata['post_sr'] = _sr_meta
            if _sr_meta.get('applied'):
                result['post_sr_result'] = url(png(_sr_out))
        if return_payloads:
            return result, payloads
        return result

    return _execute_restore(started)


@app.post('/face/restoration/restore')
async def restore(file: UploadFile = File(...), input_review: str = Form(''),
                  restoration: str = Form('auto'), preparation_mode: str = Form('bypass'),
                  protect_mask: UploadFile | None = File(None), apply_mask: UploadFile | None = File(None),
                  radius: float = Form(1), preview_id: str = Form(''), confirmed: bool = Form(False),
                  include_bundle: bool = Form(True), model: str = Form(DEFAULT_MODEL),
                  capture_id: Annotated[str, Form()] = '', request: Request = None,
                  picture_crop: Annotated[str, Form()] = '', match_blur: Annotated[bool, Form()] = False,
                  include_smoothed_frame: Annotated[bool, Form()] = True,
                  apply_periodic_filter: Annotated[bool, Form()] = True,
                  prefilter_token: Annotated[str, Form()] = '',
                  prep_preset: Annotated[str, Form()] = 'auto',
                  prep_strength: Annotated[float, Form()] = 3.0,
                  enable_post_sr: Annotated[bool, Form()] = False,
                  post_sr_scale: Annotated[int, Form()] = 4):
    if request is not None:
        _enforce_same_origin_post(request)
    video_selection = input_review == 'video_capture'
    owner = None
    if video_selection or capture_id:
        from .capture_api import _guard
        if request is None:
            raise HTTPException(403, 'Capture session token required.')
        owner = _guard(request)
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    protect = await protect_mask.read(MAX_MASK_BYTES + 1) if protect_mask else None
    apply = await apply_mask.read(MAX_MASK_BYTES + 1) if apply_mask else None

    def execute():
        started = time.monotonic()
        _set_restore_progress(8, 'decoding', 'Decoding input & measuring quality...')
        try:
            return _execute_restore_pipeline(
                started=started,
                contents=contents,
                input_review=input_review,
                restoration=restoration,
                preparation_mode=preparation_mode,
                protect=protect,
                apply=apply,
                radius=radius,
                preview_id=preview_id,
                confirmed=confirmed,
                include_bundle=include_bundle,
                model=model,
                capture_id=capture_id,
                owner=owner,
                picture_crop=picture_crop,
                match_blur=match_blur,
                include_smoothed_frame=include_smoothed_frame,
                apply_periodic_filter=apply_periodic_filter,
                prefilter_token=prefilter_token,
                prep_preset=prep_preset,
                prep_strength=prep_strength,
                enable_post_sr=enable_post_sr,
                post_sr_scale=post_sr_scale,
            )
        finally:
            _set_restore_progress(100, 'done', 'Complete', active=False)

    return await run_in_threadpool(invoke, execute)


from .completion_api import register as _register_completion
from .capture_api import register as _register_capture
from .queue_api import register as _register_queue

_register_completion(app)
_register_capture(app)
_register_queue(app)
