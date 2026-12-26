"""One isolated, frozen CPU forward. No model is constructed on import."""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time

from .runtime import MAX_IMAGE_BYTES, decode_crop, delivered_views, load_frozen_cpu_restorer, model_contract, need, prepare_crop

_FFHQ_5PT_256_TUPLE = (
    (96.49069, 119.97354),
    (159.45139, 120.09680),
    (128.31708, 157.00967),
    (100.63058, 185.70522),
    (156.54453, 185.57559),
)
_YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
_YUNET_BYTES_CACHE: bytes | None = None
_BISENET_VISIBLE_FACE_CLASSES = (1, 2, 3, 4, 5, 10, 11, 12, 13)
_BISENET_FEATURE_CLASSES = (2, 3, 4, 5, 10, 11, 12, 13)
_BISENET_GLASSES_CLASS = 6
_BISENET_EAR_CLASSES = (7, 8)
_BISENET_FACE_CLASSES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13)
_BISENET_HAIR_CLASS = 17
_BISENET_HAT_CLASS = 18
_BISENET_NON_FACE_CLASSES = (0, 14, 15, 16, 17, 18)
_BISENET_HEADWEAR_CLASSES = (_BISENET_HAIR_CLASS, _BISENET_HAT_CLASS)
_NEUTRAL_GRAY_FLOAT = 128.0 / 255.0
_BASE_FALLBACK_ERRORS: tuple[type[BaseException], ...] = (
    ImportError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    IndexError,
)


def _bounded_onnx_errors() -> tuple[type[BaseException], ...]:
    """Collect bounded fallback exceptions including cv2.error and ORT pybind11 errors."""
    errors: list[type[BaseException]] = list(_BASE_FALLBACK_ERRORS)
    try:
        import cv2

        cv2_err = getattr(cv2, "error", None)
        if isinstance(cv2_err, type) and issubclass(cv2_err, Exception) and cv2_err not in errors:
            errors.append(cv2_err)
    except _BASE_FALLBACK_ERRORS:
        pass
    try:
        from onnxruntime.capi import onnxruntime_pybind11_state as ort_state

        for obj in vars(ort_state).values():
            if (
                isinstance(obj, type)
                and issubclass(obj, Exception)
                and obj is not Exception
                and obj not in errors
            ):
                errors.append(obj)
    except _BASE_FALLBACK_ERRORS:
        pass
    return tuple(errors)


def _umeyama_similarity(src, dst):
    """Compute 2x3 similarity transform M mapping src -> dst via Umeyama least-squares."""
    import numpy as np

    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    if src_f.ndim != 2 or dst_f.ndim != 2 or src_f.shape != dst_f.shape or src_f.shape[1] != 2 or src_f.shape[0] < 2:
        return None
    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_c = src_f - src_mean
    dst_c = dst_f - dst_mean
    src_var = float((src_c ** 2).sum() / src_f.shape[0])
    if src_var < 1e-6 or not np.isfinite(src_var):
        return None
    cov = (dst_c.T @ src_c) / float(src_f.shape[0])
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(cov) < 0.0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float((s * d).sum() / src_var)
    if not np.isfinite(scale) or scale <= 1e-4:
        return None
    t = dst_mean - scale * (rot @ src_mean)
    mat = np.empty((2, 3), dtype=np.float32)
    mat[:, :2] = (scale * rot).astype(np.float32)
    mat[:, 2] = t.astype(np.float32)
    return mat if np.isfinite(mat).all() else None


def _load_yunet_bytes() -> bytes | None:
    """Load and SHA-256 verify the bundled YuNet face detector once."""
    global _YUNET_BYTES_CACHE
    if _YUNET_BYTES_CACHE is not None:
        return _YUNET_BYTES_CACHE
    path = Path(__file__).with_name("assets") / "face_detection_yunet_2023mar.onnx"
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(raw).hexdigest() != _YUNET_SHA256:
        return None
    _YUNET_BYTES_CACHE = raw
    return raw


def _detect_yunet_5pt_and_box(rgb):
    """Detect primary face 5-point landmarks and [x, y, w, h] bbox on RGB256 using bundled YuNet."""
    raw = _load_yunet_bytes()
    if raw is None:
        return None, None
    fallback_errors = _bounded_onnx_errors()
    try:
        import cv2
        import numpy as np

        if not hasattr(cv2, "FaceDetectorYN"):
            return None, None
        det = cv2.FaceDetectorYN.create("onnx", raw, b"", (256, 256), 0.35, 0.3, 50)
        _, faces = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    except fallback_errors:
        return None, None
    if faces is None or len(faces) == 0:
        return None, None
    best_pts = None
    best_box = None
    best_rank = -1.0
    for row in faces:
        bx, by, bw, bh = (float(row[k]) for k in range(4))
        score = float(row[14]) if len(row) >= 15 else 0.5
        if bw < 28.0 or bh < 28.0 or score < 0.45:
            continue
        pts = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
        if not np.isfinite(pts).all():
            continue
        le, re, _nose, lm, rm = pts
        d_eye = float(np.hypot(re[0] - le[0], re[1] - le[1]))
        emx, emy = 0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1])
        mmx, mmy = 0.5 * (lm[0] + rm[0]), 0.5 * (lm[1] + rm[1])
        d_em = float(np.hypot(mmx - emx, mmy - emy))
        if d_eye < 16.0 or d_em < 14.0 or d_em < 0.32 * d_eye or d_eye < 0.25 * d_em:
            continue
        dist_center = float(np.hypot((bx + 0.5 * bw) - 127.5, (by + 0.5 * bh) - 127.5))
        rank = score * (bw * bh) ** 0.35 / (1.0 + dist_center / 128.0)
        if rank > best_rank:
            best_rank = rank
            best_pts = pts
            best_box = (bx, by, bw, bh)
    return best_pts, best_box


def _detect_yunet_5pt(rgb):
    """Detect primary face 5-point landmarks on RGB256 using bundled YuNet."""
    pts, _ = _detect_yunet_5pt_and_box(rgb)
    return pts


_DEFAULT_DETECT_YUNET_5PT = _detect_yunet_5pt


def _detect_scrfd_5pt_and_box(rgb):
    """Detect primary face 5-point landmarks and [x, y, w, h] bbox on RGB256 using SCRFD-2.5GF."""
    fallback_errors = _bounded_onnx_errors()
    try:
        import cv2
        import numpy as np
        from . import scrfd_detector

        records = scrfd_detector.scan_scrfd_face_records(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    except fallback_errors:
        return None, None
    if not records:
        return None, None
    best_pts = None
    best_box = None
    best_rank = -1.0
    for rec in records:
        if not isinstance(rec, dict):
            continue
        box = rec.get("box")
        lms = rec.get("landmarks")
        score = float(rec.get("score", 0.0))
        if not (isinstance(box, (list, tuple)) and len(box) == 4 and isinstance(lms, (list, tuple)) and len(lms) == 5):
            continue
        bx, by, bw, bh = (float(v) for v in box)
        if bw < 24.0 or bh < 24.0 or score < 0.30:
            continue
        pts = np.asarray(lms, dtype=np.float32).reshape(5, 2)
        if not np.isfinite(pts).all():
            continue
        le, re, _nose, lm, rm = pts
        d_eye = float(np.hypot(re[0] - le[0], re[1] - le[1]))
        emx, emy = 0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1])
        mmx, mmy = 0.5 * (lm[0] + rm[0]), 0.5 * (lm[1] + rm[1])
        d_em = float(np.hypot(mmx - emx, mmy - emy))
        if d_eye < 14.0 or d_em < 12.0 or d_em < 0.30 * d_eye or d_eye < 0.25 * d_em:
            continue
        dist_center = float(np.hypot((bx + 0.5 * bw) - 127.5, (by + 0.5 * bh) - 127.5))
        rank = score * (bw * bh) ** 0.35 / (1.0 + dist_center / 128.0)
        if rank > best_rank:
            best_rank = rank
            best_pts = pts
            best_box = (bx, by, bw, bh)
    return best_pts, best_box


def _detect_landmarks_106_safe(rgb):
    """Run InsightFace 2d106det and extract 5-pt landmarks with bounded fallback."""
    fallback_errors = _bounded_onnx_errors()
    try:
        from . import automatic_covering

        pts106 = automatic_covering._run_landmarks_106(rgb)
        if pts106 is None:
            return None, None
        pts5 = automatic_covering.landmarks_5pt_from_106(pts106)
        return pts106, pts5
    except fallback_errors:
        return None, None


_DEFAULT_DETECT_LANDMARKS_106_SAFE = _detect_landmarks_106_safe


def _detect_landmarks_106_cropped_safe(rgb, bbox):
    """Run 2d106det on a 1.5*max(w,h) face-centered square crop and map landmarks back to 256x256."""
    if _detect_landmarks_106_safe is not _DEFAULT_DETECT_LANDMARKS_106_SAFE:
        return _detect_landmarks_106_safe(rgb)
    if bbox is None:
        return _detect_landmarks_106_safe(rgb)
    fallback_errors = _bounded_onnx_errors()
    try:
        import cv2
        import numpy as np
        from . import automatic_covering

        bx, by, bw, bh = (float(v) for v in bbox)
        side = max(48.0, 1.5 * max(bw, bh))
        cx = bx + 0.5 * bw
        cy = by + 0.5 * bh
        x0 = cx - 0.5 * side
        y0 = cy - 0.5 * side
        scale = 256.0 / side
        crop_mat = np.array(
            [[scale, 0.0, -x0 * scale], [0.0, scale, -y0 * scale]],
            dtype=np.float32,
        )
        crop_256 = cv2.warpAffine(
            rgb,
            crop_mat,
            (256, 256),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pts106_crop = automatic_covering._run_landmarks_106(crop_256)
        if pts106_crop is None:
            return None, None
        pts106 = np.empty_like(pts106_crop, dtype=np.float32)
        pts106[:, 0] = pts106_crop[:, 0] * np.float32(side / 256.0) + np.float32(x0)
        pts106[:, 1] = pts106_crop[:, 1] * np.float32(side / 256.0) + np.float32(y0)
        if not np.isfinite(pts106).all():
            return None, None
        pts5 = automatic_covering.landmarks_5pt_from_106(pts106)
        return pts106, pts5
    except fallback_errors:
        return None, None


def _replicate_fill_unobserved(canvas, observed):
    """Fill ~observed padding pixels from nearest observed pixel so gray bars never bleed during warp."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    if observed is None or observed.all() or not observed.any():
        return canvas
    indices = distance_transform_edt(~observed, return_distances=False, return_indices=True)
    return canvas[indices[0], indices[1]].copy()


def _yaw_vertical_similarity(pts5, dst_5pt):
    """Compute roll + eye-mid-to-mouth-mid vertical scale Sim(2) immune to 3/4-yaw horizontal foreshortening."""
    import numpy as np

    src = np.asarray(pts5, dtype=np.float64)
    dst = np.asarray(dst_5pt, dtype=np.float64)
    if src.shape != (5, 2) or dst.shape != (5, 2) or not np.isfinite(src).all():
        return None
    le, re, _nose, lm, rm = src
    eye_vec = re - le
    d_eye = float(np.hypot(eye_vec[0], eye_vec[1]))
    eye_mid = 0.5 * (le + re)
    mouth_mid = 0.5 * (lm + rm)
    d_em = float(np.linalg.norm(mouth_mid - eye_mid))
    if d_eye < 1e-3 or d_em < 1e-3:
        return None

    eye_mid_dst = 0.5 * (dst[0] + dst[1])
    mouth_mid_dst = 0.5 * (dst[3] + dst[4])
    d_em_dst = float(np.linalg.norm(mouth_mid_dst - eye_mid_dst))
    scale = d_em_dst / d_em
    if not np.isfinite(scale) or scale <= 1e-4:
        return None

    theta = -float(np.arctan2(eye_vec[1], eye_vec[0]))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    src_anchor = 0.5 * (eye_mid + mouth_mid)
    dst_anchor = 0.5 * (eye_mid_dst + mouth_mid_dst)
    t = dst_anchor - scale * (rot @ src_anchor)
    mat = np.empty((2, 3), dtype=np.float32)
    mat[:, :2] = (scale * rot).astype(np.float32)
    mat[:, 2] = t.astype(np.float32)
    return mat if np.isfinite(mat).all() else None


def _run_onnx_parsing_safe(rgb):
    """Run bundled BiSeNet parsing and OFIQ visible-face probability via automatic_covering._run_onnx_models."""
    fallback_errors = _bounded_onnx_errors()
    try:
        import numpy as np
        from . import automatic_covering

        res = automatic_covering._run_onnx_models(rgb)
        if res is None or not isinstance(res, tuple) or len(res) < 1:
            return None, None
        bprob = res[0]
        if not (isinstance(bprob, np.ndarray) and bprob.shape == (19, 256, 256)):
            return None, None
        bprob_clean = np.nan_to_num(bprob.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        px_clean = None
        if len(res) >= 2 and isinstance(res[1], np.ndarray) and res[1].shape == (256, 256):
            px_clean = np.nan_to_num(res[1].astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
            px_clean = np.clip(px_clean, np.float32(0.0), np.float32(1.0))
        return bprob_clean, px_clean
    except fallback_errors:
        return None, None


def _run_bisenet_safe(rgb):
    """Run bundled BiSeNet parsing via automatic_covering._run_onnx_models with bounded fallback."""
    bprob, _ = _run_onnx_parsing_safe(rgb)
    return bprob


_DEFAULT_RUN_BISENET_SAFE = _run_bisenet_safe


def _run_face_parsing_safe(rgb):
    """Return (bprob, px), honoring monkeypatches to _run_bisenet_safe."""
    if _run_bisenet_safe is not _DEFAULT_RUN_BISENET_SAFE:
        res = _run_bisenet_safe(rgb)
        if isinstance(res, tuple) and len(res) >= 2:
            return res[0], res[1]
        return res, None
    return _run_onnx_parsing_safe(rgb)


def _face_hull_safe(pts106, *, dilate_px: int = 2, forehead_lift: float = 0.29):
    """Build tight anatomical face hull from 106-pt landmarks with bounded fallback."""
    import numpy as np

    if pts106 is None:
        return np.zeros((256, 256), dtype=bool)
    fallback_errors = _bounded_onnx_errors()
    try:
        from . import automatic_covering

        hull = automatic_covering.face_hull_from_106(
            pts106,
            dilate_px=int(dilate_px),
            forehead_lift=float(forehead_lift),
        )
        if isinstance(hull, np.ndarray) and hull.shape == (256, 256):
            return hull.astype(bool, copy=False)
    except fallback_errors:
        pass
    return np.zeros((256, 256), dtype=bool)


def _fast_guided_filter_1ch(guide_f, src_f, r: int = 8, eps: float = 1e-2):
    """Closed-form single-channel Fast Guided Filter (pure NumPy + cv2.boxFilter)."""
    import cv2
    import numpy as np

    k = (2 * int(r) + 1, 2 * int(r) + 1)
    g = np.ascontiguousarray(guide_f, dtype=np.float32)
    p = np.ascontiguousarray(src_f, dtype=np.float32)
    mean_g = cv2.boxFilter(g, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    corr_g = cv2.boxFilter(g * g, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    corr_gp = cv2.boxFilter(g * p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    var_g = np.maximum(corr_g - mean_g * mean_g, np.float32(0.0))
    cov_gp = corr_gp - mean_g * mean_p
    a = cov_gp / (var_g + np.float32(eps))
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    return (mean_a * g + mean_b).astype(np.float32, copy=False)


def _fast_guided_filter_3ch(guide_rgb_f, src_f, r: int = 4, eps: float = 1e-3):
    """Closed-form 3-channel RGB/Lab Fast Guided Filter (He et al. TPAMI 2013, pure NumPy + cv2.boxFilter)."""
    import cv2
    import numpy as np

    k = (2 * int(r) + 1, 2 * int(r) + 1)
    guide = np.ascontiguousarray(guide_rgb_f, dtype=np.float32)
    p = np.ascontiguousarray(src_f, dtype=np.float32)
    ir = guide[..., 0]
    ig = guide[..., 1]
    ib = guide[..., 2]

    mean_r = cv2.boxFilter(ir, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_g = cv2.boxFilter(ig, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(ib, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)

    cov_rp = cv2.boxFilter(ir * p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_r * mean_p
    cov_gp = cv2.boxFilter(ig * p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_g * mean_p
    cov_bp = cv2.boxFilter(ib * p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_b * mean_p

    eps_f = np.float32(eps)
    var_rr = cv2.boxFilter(ir * ir, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_r * mean_r + eps_f
    var_rg = cv2.boxFilter(ir * ig, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_r * mean_g
    var_rb = cv2.boxFilter(ir * ib, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_r * mean_b
    var_gg = cv2.boxFilter(ig * ig, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_g * mean_g + eps_f
    var_gb = cv2.boxFilter(ig * ib, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_g * mean_b
    var_bb = cv2.boxFilter(ib * ib, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mean_b * mean_b + eps_f

    c00 = var_gg * var_bb - var_gb * var_gb
    c01 = var_gb * var_rb - var_rg * var_bb
    c02 = var_rg * var_gb - var_gg * var_rb
    c11 = var_rr * var_bb - var_rb * var_rb
    c12 = var_rg * var_rb - var_rr * var_gb
    c22 = var_rr * var_gg - var_rg * var_rg

    det = np.maximum(var_rr * c00 + var_rg * c01 + var_rb * c02, np.float32(1e-12))
    inv_det = np.float32(1.0) / det

    ar = (c00 * cov_rp + c01 * cov_gp + c02 * cov_bp) * inv_det
    ag = (c01 * cov_rp + c11 * cov_gp + c12 * cov_bp) * inv_det
    ab = (c02 * cov_rp + c12 * cov_gp + c22 * cov_bp) * inv_det
    b = mean_p - ar * mean_r - ag * mean_g - ab * mean_b

    mean_ar = cv2.boxFilter(ar, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_ag = cv2.boxFilter(ag, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_ab = cv2.boxFilter(ab, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_b_term = cv2.boxFilter(b, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    q = mean_ar * ir + mean_ag * ig + mean_ab * ib + mean_b_term
    return np.clip(q, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def _probe_v34_safe(rgb_u8):
    """Run cached V3.4 degradation probe lazily with bounded fallback."""
    fallback_errors = _bounded_onnx_errors()
    try:
        from . import v34_probe

        return v34_probe.probe_v34(rgb_u8)
    except fallback_errors:
        return None


def _damp_specular_glare_pre_v34(aligned_canvas, aligned_obs, pts106_aligned, probe):
    """Pre-V3.4 specular highlight & chromatic flare damping, strictly gated off on clean portraits."""
    import cv2
    import numpy as np

    if isinstance(probe, dict):
        p_clean = float(probe.get("p_clean", 0.0))
        blur = float(probe.get("blur", 0.0))
        exp = float(probe.get("exposure", 0.0))
        if p_clean >= 0.40 or (blur < 0.40 and exp < 0.18):
            return aligned_canvas, {"applied": False, "reason": "clean_or_mild_probe"}
    elif pts106_aligned is None:
        return aligned_canvas, {"applied": False, "reason": "no_probe_no_face"}

    obs = aligned_obs.astype(bool, copy=False)
    if int(obs.sum()) < 256:
        return aligned_canvas, {"applied": False, "reason": "insufficient_obs"}

    hsv = cv2.cvtColor(aligned_canvas, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab = cv2.cvtColor(aligned_canvas, cv2.COLOR_RGB2LAB).astype(np.float32)
    max_rgb = aligned_canvas.max(axis=2).astype(np.float32)

    # Specular achromatic hotspot mask (L > 228 or RGB >= 242).
    spec_rgb = np.clip((max_rgb - 232.0) / 18.0, 0.0, 1.0)
    spec_l = np.clip((lab[..., 0] - 226.0) / 22.0, 0.0, 1.0)
    spec_w = np.maximum(spec_rgb, spec_l) * obs.astype(np.float32)

    # Abnormal high-V chromatic yellow/green lens-flare bloom mask.
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_w = np.clip(1.0 - np.abs(H - 50.0) / 36.0, 0.0, 1.0)
    flare_w = hue_w * np.clip((V - 185.0) / 42.0, 0.0, 1.0) * np.clip((S - 36.0) / 50.0, 0.0, 1.0)
    flare_w *= obs.astype(np.float32)

    sat_px = int(((max_rgb >= 242.0) & obs).sum())
    flare_px = int((flare_w >= 0.25).sum())
    if sat_px < 60 and flare_px < 35:
        return aligned_canvas, {"applied": False, "reason": "no_glare_hotspots", "sat242_px": sat_px, "flare_px": flare_px}

    # Estimate local non-clipped surrounding face tone/chroma via normalized Gaussian blur.
    clean_w = (obs & (max_rgb < 232.0) & (flare_w < 0.25)).astype(np.float32)
    if float(clean_w.sum()) < 256.0:
        return aligned_canvas, {"applied": False, "reason": "no_clean_surround"}

    denom = cv2.GaussianBlur(clean_w, (0, 0), 11.0) + np.float32(1e-4)
    l_loc = cv2.GaussianBlur(lab[..., 0] * clean_w, (0, 0), 11.0) / denom
    a_loc = cv2.GaussianBlur(lab[..., 1] * clean_w, (0, 0), 11.0) / denom
    b_loc = cv2.GaussianBlur(lab[..., 2] * clean_w, (0, 0), 11.0) / denom

    spec_sm = cv2.GaussianBlur(spec_w, (0, 0), 1.4)
    flare_sm = cv2.GaussianBlur(flare_w, (0, 0), 1.6)

    L = lab[..., 0].copy()
    A = lab[..., 1].copy()
    B = lab[..., 2].copy()

    # Softly damp specular highlights toward local surround ceiling (prevents V3.4 255 spikes).
    l_target_spec = np.minimum(L, np.maximum(l_loc + 18.0, 206.0))
    w_s = np.clip(0.68 * spec_sm, 0.0, 0.80)
    L = L * (1.0 - w_s) + l_target_spec * w_s
    w_sc = np.clip(0.45 * spec_sm, 0.0, 0.60)
    A = A * (1.0 - w_sc) + a_loc * w_sc
    B = B * (1.0 - w_sc) + b_loc * w_sc

    # Strongly attenuate neon yellow/green lens-flare blooms toward local chroma & calm luminance.
    l_target_flare = np.minimum(L, np.maximum(l_loc + 14.0, 194.0))
    w_fl = np.clip(0.62 * flare_sm, 0.0, 0.78)
    w_fc = np.clip(0.75 * flare_sm, 0.0, 0.85)
    L = L * (1.0 - w_fl) + l_target_flare * w_fl
    A = A * (1.0 - w_fc) + a_loc * w_fc
    B = B * (1.0 - w_fc) + b_loc * w_fc

    lab_out = np.stack([np.clip(L, 0.0, 255.0), np.clip(A, 0.0, 255.0), np.clip(B, 0.0, 255.0)], axis=-1)
    out_u8 = cv2.cvtColor(np.clip(np.rint(lab_out), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    out_u8[~obs] = aligned_canvas[~obs]
    return out_u8, {
        "applied": True,
        "sat242_px_before": sat_px,
        "sat242_px_after": int(((out_u8.max(axis=2) >= 242) & obs).sum()),
        "flare_px": flare_px,
    }


def _enhance_visible_face_post_v34(raw_full_bg, alpha, seg, probe, telemetry):
    """Halo-free luminance-only CIELAB visibility lift strictly inside alpha > 0.02, gated off on clean portraits."""
    import cv2
    import numpy as np

    if alpha is None or not np.any(alpha > 0.02):
        return raw_full_bg, {"applied": False, "reason": "no_alpha"}

    # Strict clean-portrait no-harm veto: 0% change on crisp, well-exposed portraits.
    if isinstance(probe, dict):
        p_clean = float(probe.get("p_clean", 0.0))
        blur = float(probe.get("blur", 0.0))
        exp = float(probe.get("exposure", 0.0))
        noise = float(probe.get("noise", 0.0))
        if p_clean >= 0.70 or (blur < 0.25 and exp < 0.20 and noise < 0.25):
            return raw_full_bg, {"applied": False, "reason": "clean_probe_veto"}
    if isinstance(telemetry, dict) and float(telemetry.get("alpha_clean", 0.0)) >= 0.72:
        return raw_full_bg, {"applied": False, "reason": "clean_telemetry_veto"}

    u8 = np.clip(np.rint(raw_full_bg * np.float32(255.0)), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_orig = lab[..., 0]

    vis_mask = alpha > 0.50
    skin_mask = ((seg == 1) & vis_mask) if seg is not None else vis_mask
    if int(skin_mask.sum()) < 300:
        skin_mask = vis_mask
    if int(skin_mask.sum()) < 300:
        return raw_full_bg, {"applied": False, "reason": "insufficient_skin"}

    skin_l_vals = L_orig[skin_mask]
    skin_l_std = float(skin_l_vals.std())
    if skin_l_std < 3.0:
        return raw_full_bg, {"applied": False, "reason": "synthetic_flat_face"}

    skin_l_med = float(np.median(skin_l_vals))
    face_l_p5 = float(np.percentile(L_orig[vis_mask], 5))
    L = L_orig.copy()

    # 1) Anchor washed-out hazy black floor ONLY on genuinely foggy low-contrast faces (e.g. case_03),
    #    protecting eyes (seg in {4, 5}) so shadowed 3/4-yaw eyes never bleach into a harsh white slit.
    black_anchor_shift = 0.0
    if face_l_p5 > 78.0 and skin_l_std < 32.0 and skin_l_med > 142.0:
        black_anchor_shift = float(np.clip((face_l_p5 - 52.0) * 0.45, 0.0, 16.0))
        scale = 230.0 / max(170.0, 230.0 - black_anchor_shift)
        L_anchored = np.clip((L - black_anchor_shift) * scale, 0.0, 255.0)
        if seg is not None:
            eye_guard = cv2.dilate(np.isin(seg, (4, 5)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            L = np.where(eye_guard, L, L_anchored)
        else:
            L = L_anchored

    # 2) Halo-free Guided-Filter Retinex/HVI lift for dim / underexposed visible skin (skin_L < 134).
    skin_l_after_anchor = float(np.median(L[skin_mask]))
    l_norm = np.clip(L / np.float32(255.0), np.float32(0.0), np.float32(1.0))
    illum = _fast_guided_filter_1ch(l_norm, l_norm, r=16, eps=0.04)
    illum_safe = np.clip(illum, np.float32(0.14), np.float32(1.0))
    lift_gamma = 0.0
    if skin_l_after_anchor < 134.0:
        target_med = 136.0 if skin_l_after_anchor < 100.0 else 138.0
        ratio_in = max(0.16, skin_l_after_anchor / 255.0)
        ratio_tgt = min(0.62, target_med / 255.0)
        raw_gamma = 1.0 - (float(np.log(ratio_tgt)) / float(np.log(ratio_in)))
        lift_gamma = float(np.clip(raw_gamma, 0.08, 0.56))
        gain = np.power(illum_safe, -np.float32(lift_gamma))
        hi_t = np.clip((l_norm - np.float32(0.68)) / np.float32(0.24), np.float32(0.0), np.float32(1.0))
        hi_w = hi_t * hi_t * (np.float32(3.0) - np.float32(2.0) * hi_t)
        gain = np.float32(1.0) + (gain - np.float32(1.0)) * (np.float32(1.0) - hi_w)
        gain = np.clip(gain, np.float32(1.0), np.float32(2.25))
        L = np.clip(L * gain, 0.0, 255.0)
    elif skin_l_after_anchor < 152.0:
        # Subtle shadow-side local illumination equalization for uneven lighting without darkening midtones.
        shadow_w = np.clip((np.float32(0.42) - illum_safe) / np.float32(0.28), np.float32(0.0), np.float32(1.0))
        L = np.clip(L * (np.float32(1.0) + np.float32(0.14) * shadow_w), 0.0, 255.0)

    # 3) Soft-knee highlight compression above L > 224 (strictly damps >=235 specular hotspots
    #    without pulling well-lit skin medians in [130, 172] downward).
    knee = 224.0
    over = np.maximum(0.0, L - knee)
    if float(over.max()) > 0.5:
        L = np.where(L > knee, knee + (16.0 * over) / (16.0 + 0.90 * over), L)

    # 4) Subtle +18% unclipped mid-frequency facial clarity lift via edge-preserving Guided Filter base.
    l_base = _fast_guided_filter_1ch(L / np.float32(255.0), L / np.float32(255.0), r=5, eps=0.015) * np.float32(255.0)
    detail = L - l_base
    boost_map = np.full(L.shape, np.float32(0.18), dtype=np.float32)
    if seg is not None:
        feat_mask = np.isin(seg, _BISENET_FEATURE_CLASSES)
        boost_map = np.where(feat_mask, np.float32(0.24), boost_map)
    mid_guard = np.clip((L - 18.0) / 28.0, 0.0, 1.0) * np.clip((224.0 - L) / 28.0, 0.0, 1.0)
    L = np.clip(L + np.clip(detail * boost_map * mid_guard, -14.0, 14.0), 0.0, 255.0)

    lab_enh = lab.copy()
    lab_enh[..., 0] = L

    # Gently calm any residual radioactive yellow/green glare chroma inside eye/glasses zone.
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    res_flare = (
        np.clip(1.0 - np.abs(hsv[..., 0] - 50.0) / 34.0, 0.0, 1.0)
        * np.clip((hsv[..., 2] - 180.0) / 45.0, 0.0, 1.0)
        * np.clip((hsv[..., 1] - 42.0) / 50.0, 0.0, 1.0)
    )
    if float(res_flare.max()) > 0.08:
        res_flare = cv2.GaussianBlur(res_flare, (0, 0), 1.2)
        atten = np.clip(0.45 * res_flare, 0.0, 0.55)
        lab_enh[..., 1] = 128.0 + (lab_enh[..., 1] - 128.0) * (1.0 - atten)
        lab_enh[..., 2] = 128.0 + (lab_enh[..., 2] - 128.0) * (1.0 - atten)

    enh_u8 = cv2.cvtColor(np.clip(np.rint(lab_enh), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    enh_f = enh_u8.astype(np.float32) / np.float32(255.0)

    # Smooth RGB soft-knee ceiling above 232/255 inside visible face so >=245 glare blotches stay damped.
    ceil_knee = np.float32(232.0 / 255.0)
    over_rgb = np.maximum(np.float32(0.0), enh_f - ceil_knee)
    enh_f = np.where(
        enh_f > ceil_knee,
        ceil_knee + np.float32(10.0 / 255.0) * np.tanh(over_rgb / np.float32(22.0 / 255.0)),
        enh_f,
    )

    blend_w = np.where(alpha > np.float32(0.02), alpha, np.float32(0.0))[..., None]
    out_f = np.clip(blend_w * enh_f + (np.float32(1.0) - blend_w) * raw_full_bg, np.float32(0.0), np.float32(1.0)).astype(
        np.float32,
        copy=False,
    )
    return out_f, {
        "applied": True,
        "skin_l_med_before": round(skin_l_med, 2),
        "skin_l_med_after": round(float(np.median(L[skin_mask])), 2),
        "black_anchor_shift": round(black_anchor_shift, 2),
        "lift_gamma": round(lift_gamma, 3),
    }


def _prepare_ffhq_alignment(canvas, observed):
    """Estimate pose-aware Sim(2) alignment to canonical _FFHQ_5PT_256 with SCRFD/YuNet consensus and replicate pre-fill."""
    import cv2
    import numpy as np

    ffhq_5pt = np.asarray(_FFHQ_5PT_256_TUPLE, dtype=np.float32)

    # 1) Primary blur-robust 5-pt + bbox detection: SCRFD-2.5GF -> YuNet -> 2d106det fallback.
    canvas_det = _replicate_fill_unobserved(canvas, observed)
    primary_pts5, primary_box = _detect_scrfd_5pt_and_box(canvas_det)
    primary_source = "scrfd" if primary_pts5 is not None else "none"
    if primary_pts5 is None:
        if _detect_yunet_5pt is not _DEFAULT_DETECT_YUNET_5PT:
            primary_pts5 = _detect_yunet_5pt(canvas_det)
            primary_box = None
        else:
            primary_pts5, primary_box = _detect_yunet_5pt_and_box(canvas_det)
        if primary_pts5 is not None:
            primary_source = "yunet"

    pts106 = None
    pts5_106 = None
    rejected_2d106det = False
    if primary_pts5 is not None:
        # Run 2d106det strictly on a 1.5*max(w,h) face bbox crop (never uncropped on padded 256x256).
        pts106_cand, pts5_106_cand = _detect_landmarks_106_cropped_safe(canvas_det, primary_box)
        if pts106_cand is not None and pts5_106_cand is not None:
            roll_p = float(np.degrees(np.arctan2(primary_pts5[1, 1] - primary_pts5[0, 1], primary_pts5[1, 0] - primary_pts5[0, 0])))
            roll_106 = float(np.degrees(np.arctan2(pts5_106_cand[1, 1] - pts5_106_cand[0, 1], pts5_106_cand[1, 0] - pts5_106_cand[0, 0])))
            roll_diff = abs(((roll_106 - roll_p + 180.0) % 360.0) - 180.0)
            eye_mid_p = 0.5 * (primary_pts5[0] + primary_pts5[1])
            eye_mid_106 = 0.5 * (pts5_106_cand[0] + pts5_106_cand[1])
            eye_mid_drift = float(np.linalg.norm(eye_mid_106 - eye_mid_p))
            if roll_diff > 10.0 or eye_mid_drift > 18.0:
                rejected_2d106det = True
            else:
                pts106 = pts106_cand
                pts5_106 = pts5_106_cand
        pts5 = primary_pts5
        source = primary_source
    else:
        pts106, pts5_106 = _detect_landmarks_106_safe(canvas)
        pts5 = pts5_106
        source = "2d106det" if pts5 is not None else "none"

    info = {
        "applied": False,
        "source": source,
        "roll_deg": 0.0,
        "scale": 1.0,
        "offset_px": 0.0,
        "reproj_err_px": 0.0,
        "yaw_ratio": 0.0,
        "alignment_mode": "umeyama_5pt",
        "rejected_2d106det": rejected_2d106det,
    }
    if pts5 is None:
        return canvas, observed, None, pts106, info

    # 2) Compute roll-invariant 3/4-yaw ratio: |proj_eye_axis(nose - eye_mid)| / d_eye.
    le, re, nose = pts5[0].astype(np.float64), pts5[1].astype(np.float64), pts5[2].astype(np.float64)
    eye_vec = re - le
    d_eye = float(np.hypot(eye_vec[0], eye_vec[1]))
    eye_mid = 0.5 * (le + re)
    yaw_ratio = abs(float(np.dot(nose - eye_mid, eye_vec / max(1e-3, d_eye)))) / max(1e-3, d_eye)
    eye_roll_deg = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))
    info["yaw_ratio"] = round(yaw_ratio, 3)

    is_yaw_34 = yaw_ratio >= 0.16
    if is_yaw_34:
        info["alignment_mode"] = "yaw_vertical_sim2"
        if abs(eye_roll_deg) < 5.0:
            info["roll_deg"] = round(-eye_roll_deg, 2)
            info["bypass_reason"] = "yaw_near_upright"
            return canvas, observed, None, pts106, info
        mat = _yaw_vertical_similarity(pts5, ffhq_5pt)
    else:
        mat = _umeyama_similarity(pts5, ffhq_5pt)
    if mat is None:
        return canvas, observed, None, pts106, info

    scale = float(np.hypot(float(mat[0, 0]), float(mat[0, 1])))
    roll_deg = float(np.degrees(np.arctan2(float(mat[1, 0]), float(mat[0, 0]))))
    ones = np.ones((5, 1), dtype=np.float32)
    proj = (np.hstack([pts5.astype(np.float32), ones]) @ mat.T).astype(np.float32)
    reproj_err = float(np.linalg.norm(proj - ffhq_5pt, axis=1).mean())
    offset_px = float(np.linalg.norm(pts5.mean(axis=0) - ffhq_5pt.mean(axis=0)))
    info.update(
        roll_deg=round(roll_deg, 2),
        scale=round(scale, 4),
        offset_px=round(offset_px, 2),
        reproj_err_px=round(reproj_err, 2),
    )

    # 3) Pose & quality bypass gates: skip destructive double-cubic warp when already near-upright
    #    or when transform / reprojection is unreliable.
    if abs(roll_deg) < 5.0 and 0.80 <= scale <= 1.25 and offset_px <= 24.0:
        info["bypass_reason"] = "near_upright"
        return canvas, observed, None, pts106, info
    if reproj_err >= 11.5 or abs(roll_deg) > 55.0 or not (0.35 <= scale <= 2.8):
        info["bypass_reason"] = "transform_out_of_bounds"
        return canvas, observed, None, pts106, info

    aligned_obs = cv2.warpAffine(
        observed.astype(np.uint8),
        mat,
        (256, 256),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0
    if int(aligned_obs.sum()) < 256:
        info["bypass_reason"] = "insufficient_aligned_obs"
        return canvas, observed, None, pts106, info

    # 4) Tight-crop eye-boundary clip guard: skip alignment if warping pushes either eye
    #    within < 28 px of the observed boundary (prevents bright-wall clamping & far-eye collapse).
    obs_pad = np.pad(aligned_obs.astype(np.uint8), 1, mode="constant", constant_values=0)
    dist_obs = cv2.distanceTransform(obs_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
    eye_dists = []
    for k in (0, 1):
        ex = int(np.clip(round(float(proj[k, 0])), 0, 255))
        ey = int(np.clip(round(float(proj[k, 1])), 0, 255))
        eye_dists.append(float(dist_obs[ey, ex]))
    if min(eye_dists) < 28.0:
        info["bypass_reason"] = "tight_crop_eye_boundary"
        info["min_eye_edge_dist_px"] = round(min(eye_dists), 2)
        return canvas, observed, None, pts106, info

    # 5) Replicate-fill ~observed BEFORE warping with BORDER_REFLECT_101 so (128,128,128) gray bars never bleed in.
    aligned_canvas = cv2.warpAffine(
        canvas_det,
        mat,
        (256, 256),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    pts106_aligned = None
    if pts106 is not None:
        pts_h = np.hstack([pts106.astype(np.float32), np.ones((106, 1), dtype=np.float32)])
        pts106_aligned = (pts_h @ mat.T).astype(np.float32)

    info["applied"] = True
    return aligned_canvas, aligned_obs, mat, pts106_aligned, info


def _compute_visible_face_components(restored_u8, aligned_obs, pts106_fallback, landmark_source: str):
    """Compute visible-face-only binary mask, soft probability trimap, and telemetry (excluding outer hair/hat/flare/bg)."""
    import cv2
    import numpy as np
    from scipy.ndimage import binary_fill_holes

    bprob, px = _run_face_parsing_safe(restored_u8)
    if _detect_landmarks_106_safe is not _DEFAULT_DETECT_LANDMARKS_106_SAFE:
        pts106_restored, _ = _detect_landmarks_106_safe(restored_u8)
    else:
        _r_pts5, r_box = _detect_scrfd_5pt_and_box(restored_u8)
        if r_box is None:
            _, r_box = _detect_yunet_5pt_and_box(restored_u8)
        pts106_restored, _ = _detect_landmarks_106_cropped_safe(restored_u8, r_box)
    pts106 = pts106_restored if pts106_restored is not None else pts106_fallback

    if bprob is not None:
        seg = np.argmax(bprob, axis=0)
        bisenet_vis_raw = np.isin(seg, _BISENET_VISIBLE_FACE_CLASSES) & aligned_obs
        bisenet_face_pixels = int(np.isin(seg, _BISENET_FACE_CLASSES).sum() if aligned_obs.all() else (np.isin(seg, _BISENET_FACE_CLASSES) & aligned_obs).sum())
    else:
        seg = None
        bisenet_vis_raw = np.zeros((256, 256), dtype=bool)
        bisenet_face_pixels = 0

    # Synthetic/non-face guard: bypass isolation when neither 106-pt nor BiSeNet finds a face.
    if pts106 is None and bisenet_face_pixels < 100:
        return None, None, seg, px, {
            "applied": False,
            "reason": "no_valid_face",
            "bisenet_face_pixels": bisenet_face_pixels,
            "bisenet_hair_pixels": 0,
            "bisenet_hat_pixels": 0,
        }
    if bprob is None and pts106 is None:
        return None, None, seg, px, {
            "applied": False,
            "reason": "segmentation_unavailable",
            "bisenet_face_pixels": 0,
            "bisenet_hair_pixels": 0,
            "bisenet_hat_pixels": 0,
        }
    if landmark_source == "none" and pts106_restored is None and bisenet_face_pixels < 100:
        return None, None, seg, px, {
            "applied": False,
            "reason": "no_valid_face",
            "bisenet_face_pixels": bisenet_face_pixels,
            "bisenet_hair_pixels": 0,
            "bisenet_hat_pixels": 0,
        }

    hull_mask = _face_hull_safe(pts106, dilate_px=2, forehead_lift=0.29) & aligned_obs
    yy, xx = np.mgrid[:256, :256].astype(np.float32)

    has_106 = isinstance(pts106, np.ndarray) and pts106.shape == (106, 2) and bool(np.isfinite(pts106).all())
    if has_106:
        chin_y = float(pts106[0:33, 1].max())
        brow_y0 = float(min(pts106[43:52, 1].min(), pts106[97:106, 1].min()))
        jaw_x0 = float(pts106[0:33, 0].min())
        jaw_x1 = float(pts106[0:33, 0].max())
        nose_y = float(pts106[86, 1])
        le_x = float(pts106[38, 0])
        re_x = float(pts106[88, 0])
        eye_y_mid = 0.5 * (float(pts106[38, 1]) + float(pts106[88, 1]))
        eye_mid_x = 0.5 * (le_x + re_x)
        d_eye = max(16.0, abs(re_x - le_x))
    else:
        chin_y = float(np.nonzero(bisenet_vis_raw)[0].max()) if bisenet_vis_raw.any() else 210.0
        brow_y0 = 60.0
        jaw_x0, jaw_x1 = 48.0, 208.0
        nose_y = 148.0
        eye_y_mid = 120.0
        eye_mid_x, d_eye = 128.0, 62.0

    # 1) Visible facial skin + organs ({1,2,3,4,5,10,11,12,13}) anchored to the face hull.
    #    Let contiguous bald-forehead facial skin (bprob[1] >= 0.35, excluding bg/hair/hat) extend
    #    naturally to its crown without a flat horizontal forehead_lift clip.
    hat_soft_excl = (bprob[_BISENET_HAT_CLASS] > np.float32(0.28)) if bprob is not None else np.zeros((256, 256), dtype=bool)
    if bprob is not None and seg is not None:
        bald_crown_skin = (
            (bprob[1] >= np.float32(0.35))
            & ~np.isin(seg, (0, 14, 15, 16, 17, 18))
            & ~hat_soft_excl
            & (yy <= eye_y_mid)
            & (xx >= jaw_x0 - 8.0)
            & (xx <= jaw_x1 + 8.0)
            & aligned_obs
        )
        vis_face = (bisenet_vis_raw | bald_crown_skin) & ~hat_soft_excl
    else:
        vis_face = bisenet_vis_raw.copy()

    if hull_mask.any() and vis_face.any():
        k_reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
        vis_reach = (cv2.dilate(hull_mask.astype(np.uint8), k_reach) > 0) & (yy <= chin_y + 6.0)
        # Allow contiguous bald-forehead crown above the eyes inside the horizontal temple span.
        vis_reach |= (yy <= eye_y_mid) & (xx >= jaw_x0 - 8.0) & (xx <= jaw_x1 + 8.0)
        vis_cand = vis_face & vis_reach
        # Outside hull_mask, require confident visible-face support (px >= 0.35)
        # so dark-background wisps outside the jaw/temple cannot attach to the face silhouette.
        if px is not None:
            outside_low_conf = (~hull_mask) & (px < np.float32(0.35)) & (yy >= brow_y0)
            vis_cand &= ~outside_low_conf
        anchor = cv2.dilate(hull_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        num_l, labels = cv2.connectedComponents(vis_cand.astype(np.uint8), connectivity=8)
        kept = np.zeros((256, 256), dtype=bool)
        for lbl in range(1, num_l):
            comp = labels == lbl
            if np.any(comp & anchor):
                kept |= comp
        vis_face = kept

    # 2) Tight contiguous high-confidence ears ({7, 8}) directly attached to visible cheek skin,
    #    with no dark background/hair halo.
    ear_keep = np.zeros((256, 256), dtype=bool)
    if bprob is not None and seg is not None and vis_face.any():
        ear_prob = bprob[7] + bprob[8]
        ear_cand = np.isin(seg, _BISENET_EAR_CLASSES) & (ear_prob >= np.float32(0.60)) & aligned_obs
        if px is not None:
            ear_cand &= px >= np.float32(0.42)
        if hull_mask.any():
            k_ear = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
            ear_cand &= (cv2.dilate(hull_mask.astype(np.uint8), k_ear) > 0) & (yy <= chin_y + 2.0)
        if ear_cand.any():
            y_img = (
                0.299 * restored_u8[..., 0].astype(np.float32)
                + 0.587 * restored_u8[..., 1].astype(np.float32)
                + 0.114 * restored_u8[..., 2].astype(np.float32)
            )
            skin_mask = (seg == 1) & vis_face
            skin_y = float(np.median(y_img[skin_mask])) if skin_mask.any() else 120.0
            cheek_anchor = cv2.dilate(vis_face.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            num_l, labels = cv2.connectedComponents(ear_cand.astype(np.uint8), connectivity=8)
            for lbl in range(1, num_l):
                comp = labels == lbl
                if int(comp.sum()) < 16 or not np.any(comp & cheek_anchor):
                    continue
                if float(np.median(y_img[comp])) < max(36.0, 0.35 * skin_y):
                    continue
                ear_keep |= comp

    # 3) Hull-clipped eyewear (seg == 6): shear off horizontal lens-flare wings outside eye/brow/temple bounds.
    glasses_keep = np.zeros((256, 256), dtype=bool)
    flare_wing_sheared_px = 0
    if seg is not None:
        glasses_raw = (seg == _BISENET_GLASSES_CLASS) & aligned_obs
        if glasses_raw.any():
            if has_106 and hull_mask.any():
                eye_y_max = max(nose_y + 10.0, brow_y0 + 0.56 * max(20.0, chin_y - brow_y0))
                eye_box = (
                    (xx >= jaw_x0 - 2.0)
                    & (xx <= jaw_x1 + 2.0)
                    & (yy >= brow_y0 - 12.0)
                    & (yy <= eye_y_max)
                )
                glasses_allow = hull_mask & eye_box
                glasses_keep = glasses_raw & glasses_allow

                # Suppress outer chromatic flare blooms beyond temple landmarks when px < 0.35.
                if px is not None and glasses_keep.any():
                    hsv = cv2.cvtColor(restored_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
                    max_rgb = restored_u8.max(axis=2)
                    outer_temple = np.abs(xx - eye_mid_x) > (0.88 * d_eye)
                    flare_bloom = (
                        ((hsv[..., 2] >= 188.0) & (hsv[..., 1] >= 35.0) & (hsv[..., 0] >= 16.0) & (hsv[..., 0] <= 92.0))
                        | (max_rgb >= 240)
                    )
                    glasses_keep &= ~(outer_temple & (px < np.float32(0.35)) & flare_bloom)
            else:
                anchor_g = cv2.dilate(vis_face.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                glasses_keep = glasses_raw & anchor_g
            flare_wing_sheared_px = int((glasses_raw & ~glasses_keep).sum())

    # 4) Fix hull_mask peripheral non-face leakage while preserving central intra-face occluders
    #    (KN95 masks over nose/mouth/chin, half-face paper over face, hull-clipped eyewear).
    hull_keep = np.zeros((256, 256), dtype=bool)
    intra_occluder_core = np.zeros((256, 256), dtype=bool)
    perim_reject = np.zeros((256, 256), dtype=bool)
    if hull_mask.any():
        dist_in = cv2.distanceTransform(hull_mask.astype(np.uint8), cv2.DIST_L2, 5)
        perim_ring = hull_mask & (dist_in <= np.float32(11.0))
        inner_core = hull_mask & (dist_in > np.float32(11.0))

        if seg is not None:
            non_face_seg = np.isin(seg, _BISENET_NON_FACE_CLASSES)
            # Hats (18) and soft cap-brim shadows (bprob[18] > 0.28) are headwear: always reject inside hull_mask too.
            perim_reject |= hull_mask & ((seg == _BISENET_HAT_CLASS) | hat_soft_excl)
            # Above the eye midline, non-face bg/hair/hat/neck pixels inside hull_mask are forehead/hairline
            # overshoot from the convex polygon (not KN95 masks); keep only bright paper occluders if present.
            lab_u = cv2.cvtColor(restored_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
            chroma_u = np.hypot(lab_u[..., 1] - np.float32(128.0), lab_u[..., 2] - np.float32(128.0))
            bright_paper = (lab_u[..., 0] >= np.float32(175.0)) & (chroma_u <= np.float32(20.0))
            upper_non_face = hull_mask & (yy < eye_y_mid) & non_face_seg & ~(inner_core & bright_paper)
            perim_reject |= upper_non_face
            # Neck (14) inside jaw perimeter is never an intra-face occluder.
            perim_reject |= hull_mask & (dist_in <= np.float32(10.0)) & (seg == 14)

            # Only rescue genuine large intra-face non-skin occluders (>= 850 px overlapping central interior);
            # drop small (< 850 px) peripheral non-face tabs (mic/cabin/neck wedges) touching the hull border.
            occ_non_skin = hull_mask & np.isin(seg, (0, 14, 15, 16))
            if occ_non_skin.any():
                num_o, o_lbl = cv2.connectedComponents(occ_non_skin.astype(np.uint8), connectivity=8)
                for lbl in range(1, num_o):
                    comp = o_lbl == lbl
                    area = int(comp.sum())
                    touches_center = bool(np.any(comp & inner_core))
                    if area < 850 or not touches_center:
                        perim_reject |= comp

            if px is not None:
                # Reject peripheral bg/neck/cloth/hair/hat where OFIQ visible-face prob < 0.48.
                perim_reject |= perim_ring & non_face_seg & (px < np.float32(0.48))
                # Reject any connected component of bg/neck/necklace (0, 14, 15) with px < 0.48 touching perim_ring.
                bg_lowpx = hull_mask & np.isin(seg, (0, 14, 15)) & (px < np.float32(0.48))
                if bg_lowpx.any():
                    num_b, b_lbl = cv2.connectedComponents(bg_lowpx.astype(np.uint8), connectivity=8)
                    for lbl in range(1, num_b):
                        comp = b_lbl == lbl
                        if np.any(comp & perim_ring):
                            perim_reject |= comp
                # Reject hair encroaching along hairline/temples when px < 0.55.
                perim_reject |= hull_mask & (seg == _BISENET_HAIR_CLASS) & (px < np.float32(0.55))
                # Reject small (< 850 px) peripheral chromatic-green mic intrusions along the lower jaw/cheek border
                # even if BiSeNet mislabeled part of the mic as skin (never touch dark cheek shadows or eye/brow band).
                hsv_u = cv2.cvtColor(restored_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
                green_mic = (hsv_u[..., 0] >= 28.0) & (hsv_u[..., 0] <= 104.0) & (hsv_u[..., 1] >= 38.0)
                perim_intrusion = (
                    hull_mask
                    & (dist_in <= np.float32(16.0))
                    & (yy >= eye_y_mid + 12.0)
                    & (seg != _BISENET_GLASSES_CLASS)
                    & (px < np.float32(0.48))
                    & green_mic
                )
                border_band = hull_mask & (dist_in <= np.float32(3.5))
                if perim_intrusion.any():
                    num_p, p_lbl = cv2.connectedComponents(perim_intrusion.astype(np.uint8), connectivity=8)
                    for lbl in range(1, num_p):
                        comp = p_lbl == lbl
                        if np.any(comp & border_band) and int(comp.sum()) < 850:
                            perim_reject |= comp
                # Exclude outer bg/neck/hair/hat on the outermost 4px jaw rim.
                perim_reject |= hull_mask & (dist_in <= np.float32(4.0)) & np.isin(seg, (0, 14, 15, 17, 18))
            else:
                perim_reject |= perim_ring & non_face_seg
            hull_keep = hull_mask & ~perim_reject
            # Protect central intra-face occluders (e.g. KN95/paper/cloth inside inner_core) for Step 5.
            intra_occluder_core = inner_core & ~np.isin(seg, _BISENET_HEADWEAR_CLASSES) & ~perim_reject
        else:
            hull_keep = hull_mask.copy()
            intra_occluder_core = inner_core.copy()

    # 5) Combine visible-face-only support (NO outer hair 17 or hat 18 blobs in default isolation!).
    face_keep = (vis_face | ear_keep | glasses_keep | hull_keep) & aligned_obs
    if face_keep.any() and hull_mask.any():
        # Fill tiny interior holes strictly inside the face hull.
        filled = binary_fill_holes(face_keep) & hull_mask & aligned_obs
        face_keep |= filled
    if seg is not None:
        # Strictly exclude bg(0), neck(14), necklace(15), cloth(16), hair(17), hat(18) outside hull_mask,
        # soft hat brim shadows (bprob[18] > 0.28), and all rejected peripheral hull pixels inside hull_mask.
        face_keep &= ~(np.isin(seg, _BISENET_NON_FACE_CLASSES) & ~hull_mask)
        face_keep &= ~hat_soft_excl
        face_keep &= ~perim_reject

    # Light morphological closing along upper-forehead skin-vs-hair transitions to smooth sharp paper-cut bang notches
    # (never expanding into hat/bg).
    if face_keep.any() and seg is not None:
        k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        closed_upper = cv2.morphologyEx(face_keep.astype(np.uint8), cv2.MORPH_CLOSE, k_smooth) > 0
        upper_band = (yy < eye_y_mid) & aligned_obs & ~hat_soft_excl & (seg != 0) & (seg != _BISENET_HAT_CLASS)
        face_keep |= closed_upper & upper_band & hull_mask

    # Keep only the main face connected component(s) touching hull_mask (or largest component).
    if face_keep.any():
        num_c, c_lbl = cv2.connectedComponents(face_keep.astype(np.uint8), connectivity=8)
        if num_c > 2:
            if hull_mask.any():
                cleaned = np.zeros((256, 256), dtype=bool)
                for lbl in range(1, num_c):
                    comp = c_lbl == lbl
                    if np.any(comp & hull_mask):
                        cleaned |= comp
                if cleaned.any():
                    face_keep = cleaned
            else:
                areas = [int((c_lbl == lbl).sum()) for lbl in range(1, num_c)]
                face_keep = c_lbl == (1 + int(np.argmax(areas)))

    keep_px = int(face_keep.sum())
    if keep_px < 100:
        return None, None, seg, px, {
            "applied": False,
            "reason": "insufficient_face_pixels",
            "bisenet_face_pixels": bisenet_face_pixels,
            "bisenet_hair_pixels": 0,
            "bisenet_hat_pixels": 0,
        }
    keep_frac = float(keep_px) / 65536.0
    if keep_px < 4000 or keep_frac < 0.08:
        return None, None, seg, px, {
            "applied": False,
            "reason": "occluded_matte_collapse_fallback",
            "collapsed_face_keep_px": keep_px,
            "collapsed_face_keep_fraction": round(keep_frac, 4),
            "bisenet_face_pixels": bisenet_face_pixels,
            "bisenet_hair_pixels": 0,
            "bisenet_hat_pixels": 0,
        }

    # 6) Build continuous soft facial probability trimap for 3-channel Guided Filter Alpha Matting.
    if bprob is not None:
        p_soft = np.zeros((256, 256), dtype=np.float32)
        for cls_idx in _BISENET_VISIBLE_FACE_CLASSES:
            p_soft += bprob[cls_idx]
        if ear_keep.any():
            ear_halo = cv2.dilate(ear_keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            p_soft += (bprob[7] + bprob[8]) * ear_halo.astype(np.float32)
        if glasses_keep.any():
            gl_halo = cv2.dilate(glasses_keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            p_soft += bprob[_BISENET_GLASSES_CLASS] * gl_halo.astype(np.float32)
        p_soft = np.clip(p_soft, np.float32(0.0), np.float32(1.0))
        # Ensure protected intra-face occluders (KN95, paper) stay opaque inside the soft matte.
        if intra_occluder_core.any():
            p_soft = np.maximum(p_soft, intra_occluder_core.astype(np.float32))
        if hull_keep.any() and seg is not None:
            # Also keep central hull pixels that survived perimeter rejection at full confidence when occluded.
            central_occ = hull_keep & face_keep & ~np.isin(seg, _BISENET_VISIBLE_FACE_CLASSES)
            if central_occ.any():
                p_soft = np.maximum(p_soft, central_occ.astype(np.float32))
    else:
        p_soft = face_keep.astype(np.float32)

    # Zero out soft probability strictly outside a tight 1px shell around face_keep and on rejected pixels.
    tight_shell = (cv2.dilate(face_keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & aligned_obs & ~perim_reject & ~hat_soft_excl
    if seg is not None:
        tight_shell &= ~(seg == _BISENET_HAT_CLASS)
        tight_shell &= ~((seg == _BISENET_GLASSES_CLASS) & ~glasses_keep)
    p_soft = np.where(tight_shell, p_soft, np.float32(0.0)).astype(np.float32, copy=False)

    non_face_in_keep = int((face_keep & np.isin(seg, (0, 14, 15, 16))).sum()) if seg is not None else 0
    info = {
        "applied": True,
        "stage": "post_v34",
        "mode": "visible_face_only_guided_matte",
        "face_keep_fraction": round(float(face_keep.mean()), 4),
        "bisenet_face_pixels": bisenet_face_pixels,
        "bisenet_ear_pixels": int(ear_keep.sum()),
        "bisenet_glasses_pixels": int(glasses_keep.sum()),
        "bisenet_hair_pixels": 0,
        "bisenet_hat_pixels": 0,
        "flare_wing_sheared_px": flare_wing_sheared_px,
        "perim_rejected_px": int(perim_reject.sum()),
        "non_face_in_keep_px": non_face_in_keep,
        "ofiq_px_used": px is not None,
    }
    return face_keep, p_soft, seg, px, info


def _build_guided_alpha_matte(raw_full_bg, face_keep, p_soft, aligned_obs, *, seg=None, exclude_mask=None):
    """Run 3-channel RGB Fast Guided Filter (r=4, eps=1e-3) + smoothstep [0.22, 0.85] -> [0, 1] alpha matte."""
    import cv2
    import numpy as np

    q = _fast_guided_filter_3ch(raw_full_bg, p_soft, r=4, eps=1e-3)
    t = np.clip((q - np.float32(0.22)) / np.float32(0.85 - 0.22), np.float32(0.0), np.float32(1.0))
    alpha = (t * t * (np.float32(3.0) - np.float32(2.0) * t)).astype(np.float32, copy=False)

    # Zero far-field fog strictly outside 1px dilation of face_keep; keep solid facial core opaque.
    outer_cap = (cv2.dilate(face_keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & aligned_obs
    if seg is not None:
        outer_cap &= ~(seg == _BISENET_HAT_CLASS)
        outer_cap &= ~((seg == _BISENET_GLASSES_CLASS) & ~face_keep)
    if exclude_mask is not None:
        outer_cap &= ~exclude_mask
    alpha = np.where(outer_cap, alpha, np.float32(0.0))
    inner_solid = (cv2.erode(face_keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (p_soft >= np.float32(0.85))
    if exclude_mask is not None:
        inner_solid &= ~exclude_mask
    alpha = np.where(inner_solid, np.maximum(alpha, np.float32(0.995)), alpha)
    return np.clip(alpha, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def _build_face_keep_mask(restored_u8, aligned_obs, pts106_fallback, landmark_source: str):
    """Build post-V3.4 visible-face-only boolean mask preserving intra-face occluders and excluding outer hair/hat/flare/bg."""
    face_keep, _p_soft, _seg, _px, info = _compute_visible_face_components(
        restored_u8,
        aligned_obs,
        pts106_fallback,
        landmark_source,
    )
    return face_keep, info


def _write_status(output, phase, counters, error=None):
    """Persist the last known forward boundary even if the process is stopped."""
    value = {"phase": phase, **counters}
    if error is not None:
        value.update({"failed": True, "error_type": type(error).__name__, "error": str(error)[:1000]})
    target = output / "status.json"
    temporary = output / "status.json.tmp"
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)


_REQUIRED_REQUEST_KEYS = frozenset({"input_path", "model", "output_dir"})
_OPTIONAL_REQUEST_KEYS = frozenset({
    "exclude_mask_path",
    "deliver_512",
    "full_context_feather",
    "auto_pixelation",
    "clean_control",
})
_ALLOWED_REQUEST_KEYS = _REQUIRED_REQUEST_KEYS | _OPTIONAL_REQUEST_KEYS


def _load_exclude_mask(path_str: str):
    """Validate and load a regular non-symlink (256, 256) uint8 binary {0,1}/{0,255} exclude mask."""
    import numpy as np
    from PIL import Image

    excl_path = Path(path_str).absolute()
    excl_info = excl_path.lstat()
    need(
        stat.S_ISREG(excl_info.st_mode)
        and not stat.S_ISLNK(excl_info.st_mode)
        and not getattr(excl_info, "st_file_attributes", 0) & 1024
        and 0 < excl_info.st_size <= MAX_IMAGE_BYTES,
        "Bounded ordinary exclude_mask file required.",
    )
    if excl_path.suffix.lower() == ".npy":
        arr = np.load(excl_path, allow_pickle=False)
    else:
        with Image.open(excl_path) as im:
            need(
                im.format == "PNG" and im.mode == "L" and im.size == (256, 256),
                "256x256 mode-L PNG exclude_mask required.",
            )
            arr = np.asarray(im)
    need(
        isinstance(arr, np.ndarray) and arr.shape == (256, 256) and arr.dtype == np.uint8,
        "exclude_mask must be a (256, 256) uint8 array.",
    )
    is_bin_01 = bool(np.isin(arr, (0, 1)).all())
    is_bin_255 = bool(np.isin(arr, (0, 255)).all())
    need(is_bin_01 or is_bin_255, "exclude_mask must contain exclusive {0,1} or {0,255} binary values.")
    return arr > 0


def _configure_torch_threads(torch_mod) -> int:
    """Configure Torch CPU thread count from env, clamped to [1, 4]."""
    threads_raw = os.environ.get("DGP_TORCH_THREADS") or os.environ.get("OMP_NUM_THREADS")
    torch_threads = 4
    if threads_raw is not None:
        try:
            torch_threads = max(1, min(4, int(str(threads_raw).strip())))
        except (TypeError, ValueError):
            torch_threads = 4
    torch_mod.set_num_threads(torch_threads)
    return torch_threads


def _write_result_atomic(result_path: Path, result: dict) -> None:
    """Atomically persist result JSON using a temporary file and os.replace."""
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = result_path.with_name(result_path.name + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, result_path)
    except Exception:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass
        raise


def _emit_proto(proto_out, payload: dict) -> None:
    """Write one flushed NDJSON protocol line to the preserved stdout stream."""
    proto_out.write(json.dumps(payload, separators=(",", ":")) + "\n")
    proto_out.flush()


def run_request(request, *, warm_net=None):
    """Execute {input_path, model, output_dir, ...}; return RAW/PNG paths and metadata."""
    need(type(request) is dict, "Expected request dict.")
    req_keys = set(request)
    need(
        _REQUIRED_REQUEST_KEYS.issubset(req_keys) and req_keys.issubset(_ALLOWED_REQUEST_KEYS),
        "Expected input_path, model, output_dir and optional allowlisted keys only.",
    )
    need(
        all(isinstance(request[key], str) and request[key] for key in _REQUIRED_REQUEST_KEYS),
        "Required request values must be non-empty strings.",
    )
    if "exclude_mask_path" in request and request["exclude_mask_path"] is not None:
        need(
            isinstance(request["exclude_mask_path"], str) and bool(request["exclude_mask_path"]),
            "exclude_mask_path must be a non-empty string when provided.",
        )
    if "deliver_512" in request:
        need(type(request["deliver_512"]) is bool, "deliver_512 must be a bool.")
    if "full_context_feather" in request:
        need(type(request["full_context_feather"]) is bool, "full_context_feather must be a bool.")
    if "auto_pixelation" in request:
        need(type(request["auto_pixelation"]) is bool, "auto_pixelation must be a bool.")
    if "clean_control" in request and request["clean_control"] is not None:
        need(type(request["clean_control"]) is bool, "clean_control must be a bool or null.")
    contract = model_contract(request["model"])
    if warm_net is not None:
        provenance = getattr(warm_net, "provenance", None)
        if isinstance(provenance, dict) and provenance.get("model") is not None:
            need(provenance["model"] == request["model"], "Warm worker model mismatch.")
    output = Path(request["output_dir"]).absolute()
    output.mkdir(parents=True, exist_ok=True)
    need(output.is_dir() and not output.is_symlink(), "Ordinary output directory required.")
    phase = "loading"
    counters = {"forward_attempts": 0, "forward_returns": 0}
    _write_status(output, phase, counters)
    try:
        return _execute_request(request, contract, output, counters, warm_net=warm_net)
    except Exception as exc:
        status = json.loads((output / "status.json").read_text(encoding="utf-8"))
        _write_status(output, status["phase"], counters, error=exc)
        raise


def _execute_request(request, contract, output, counters, *, warm_net=None):
    source = Path(request["input_path"]).absolute()
    info = source.lstat()
    need(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)
         and not getattr(info, "st_file_attributes", 0) & 1024 and 0 < info.st_size <= MAX_IMAGE_BYTES,
         "Bounded ordinary input image required.")
    exclude_mask = None
    if request.get("exclude_mask_path") is not None:
        exclude_mask = _load_exclude_mask(request["exclude_mask_path"])
    deliver_512 = bool(request.get("deliver_512", False))
    full_context_feather = bool(request.get("full_context_feather", True))
    auto_pixelation = request.get("auto_pixelation", True)
    clean_control = request.get("clean_control", None)

    contents = source.read_bytes()
    rgb = decode_crop(contents)
    canvas, observed, _, geometry = prepare_crop(rgb)

    import inspect as _inspect
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from .runtime import (
        apply_adaptive_ddnm_projection,
        detect_pixelation_jpeg_blockiness,
        estimate_pixelation_grid,
        prepare_pixelation_bspline,
    )

    if warm_net is None:
        _configure_torch_threads(torch)
    started = time.monotonic()

    def _call_restore_canvas(net_obj, c_in, obs_in, *, verify_weights=False, auto_pix=False, clean_ctrl=None):
        sig_params = _inspect.signature(net_obj.restore_canvas).parameters
        accepts_var_kw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        kw = {}
        if accepts_var_kw or "verify_weights" in sig_params:
            kw["verify_weights"] = verify_weights
        if accepts_var_kw or "auto_pixelation" in sig_params:
            kw["auto_pixelation"] = auto_pix
        if accepts_var_kw or "clean_control" in sig_params:
            kw["clean_control"] = clean_ctrl
        return net_obj.restore_canvas(c_in, observed=obs_in, **kw)

    canvas_f = canvas.astype(np.float32) / np.float32(255.0)
    px_telemetry = {
        "pixelation_grid_period_px": None,
        "pixelation_grid_confidence": 0.0,
        "pixelation_prefilter": "none",
        "pixelation_ddnm_sigma": 0.0,
    }
    full_bg_path = None
    face_alpha_path = None
    png_512_path = None

    if clean_control is True:
        net = warm_net if warm_net is not None else load_frozen_cpu_restorer(request["model"])
        with torch.no_grad():
            if warm_net is not None:
                warm_net._validate_fast_invariants()
            counters["forward_attempts"] = 1
            _write_status(output, "forward_entered", counters)
            raw_full_bg = _call_restore_canvas(
                net,
                canvas,
                observed,
                verify_weights=False,
                auto_pix=True,
                clean_ctrl=True,
            )
            counters["forward_returns"] = 1
            if warm_net is not None:
                warm_net._validate_fast_invariants()
            _write_status(output, "forward_returned", counters)
        raw_full_bg = np.clip(raw_full_bg.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
        if not observed.all():
            raw_full_bg = raw_full_bg.copy()
            raw_full_bg[~observed] = canvas_f[~observed]
        px_telemetry["pixelation_prefilter"] = "clean_noop"
        align_info = {"applied": False, "source": "clean_control_fast_path"}
        glare_damp_info = {"applied": False, "reason": "clean_control_fast_path"}
        visibility_info = {"applied": False, "reason": "clean_control_fast_path"}
        isolation_info = {
            "applied": False,
            "reason": "clean_control_fast_path",
            "full_context_feather": full_context_feather,
        }
        raw_isolated = raw_full_bg.copy()
        raw, pixels = delivered_views(raw_isolated, canvas, observed)
        full_bg_path = output / "restoration_full_bg.png"
        with full_bg_path.open("xb") as stream:
            Image.fromarray(pixels).save(stream, format="PNG")
        isolation_info["full_bg_file_sha256"] = hashlib.sha256(full_bg_path.read_bytes()).hexdigest()
    else:
        grid_info = None
        jpeg_detected = False
        align_input_canvas = canvas
        if auto_pixelation:
            grid_info = estimate_pixelation_grid(canvas, observed=observed)
            px_conf = float(grid_info.get("confidence", 0.0))
            px_telemetry["pixelation_grid_confidence"] = round(px_conf, 6) if math.isfinite(px_conf) else 0.0
            if grid_info.get("suspected"):
                high_conf = bool(grid_info.get("high_confidence", False))
                if high_conf:
                    jpeg_detected = bool(
                        detect_pixelation_jpeg_blockiness(canvas, grid_info).get("jpeg_detected", False)
                    )
                align_input_canvas, prep_meta = prepare_pixelation_bspline(
                    canvas,
                    pixelation_detected=True,
                    clean_control=False,
                    grid_params=grid_info,
                    jpeg_detected=jpeg_detected,
                )
                _canvas_std = float(canvas[observed].std(axis=0).max())
                _prep_std = float(align_input_canvas[observed].std(axis=0).max())
                if _canvas_std >= 2.0 and (_prep_std < 1.0 or _prep_std < 0.08 * _canvas_std):
                    # Fail-closed guard: periodic 1-px impulse lattices collapse to flat under inner-core pooling.
                    grid_info = None
                    align_input_canvas = canvas
                    jpeg_detected = False
                    px_telemetry["pixelation_prefilter"] = "none"
                    px_telemetry["pixelation_grid_period_px"] = None
                    px_telemetry["pixelation_ddnm_sigma"] = 0.0
                else:
                    p_eff = grid_info.get("period_eff")
                    if isinstance(p_eff, (int, float)) and math.isfinite(float(p_eff)) and float(p_eff) > 0.0:
                        px_telemetry["pixelation_grid_period_px"] = round(float(p_eff), 4)
                    px_telemetry["pixelation_prefilter"] = str(prep_meta.get("prefilter", "none"))

        aligned_canvas, aligned_obs, align_mat, pts106_aligned, align_info = _prepare_ffhq_alignment(
            align_input_canvas, observed
        )
        # Probe the native unwarped RGB (never the Sim(2)-warped canvas, whose cubic interpolation inflates blur).
        v34_probe_info = _probe_v34_safe(rgb)
        pre_v34_canvas, glare_damp_info = _damp_specular_glare_pre_v34(
            aligned_canvas,
            aligned_obs,
            pts106_aligned,
            v34_probe_info,
        )

        net = warm_net if warm_net is not None else load_frozen_cpu_restorer(request["model"])
        with torch.no_grad():
            if warm_net is not None:
                warm_net._validate_fast_invariants()
            counters["forward_attempts"] = 1
            _write_status(output, "forward_entered", counters)
            # Cold isolated worker: load_frozen_cpu_restorer() completed full 859-tensor
            # canonical SHA-256 validate_invariants(). Warm daemon worker: startup completed
            # full validate_invariants() and we enforce _validate_fast_invariants() pre/post.
            # Run with auto_pixelation=False here so B-spline/DDNM never double-process.
            raw_aligned = _call_restore_canvas(
                net,
                pre_v34_canvas,
                aligned_obs,
                verify_weights=False,
                auto_pix=False,
                clean_ctrl=clean_control,
            )
            counters["forward_returns"] = 1
            if warm_net is not None:
                warm_net._validate_fast_invariants()
            _write_status(output, "forward_returned", counters)

        in_aligned = None
        if align_mat is not None:
            raw_unwarped = cv2.warpAffine(
                raw_aligned,
                align_mat,
                (256, 256),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            raw_unwarped = np.clip(raw_unwarped, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
            # Smooth distance-feathered interior ramp (>= 16 px inside aligned_obs & frame border)
            # eliminates hard rotated rectangular box seams across hair/background on inverse warp.
            obs_pad = np.pad(aligned_obs.astype(np.uint8), 1, mode="constant", constant_values=0)
            dist_in = cv2.distanceTransform(obs_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
            feather_px = np.float32(16.0)
            t_feath = np.clip((dist_in - np.float32(1.0)) / feather_px, np.float32(0.0), np.float32(1.0))
            aligned_feather = (t_feath * t_feath * (np.float32(3.0) - np.float32(2.0) * t_feath)).astype(np.float32)
            in_aligned = cv2.warpAffine(
                aligned_feather,
                align_mat,
                (256, 256),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            in_aligned = np.clip(in_aligned, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
            in_aligned_3 = in_aligned[..., None]
            raw_full_bg = np.clip(
                in_aligned_3 * raw_unwarped + (np.float32(1.0) - in_aligned_3) * canvas_f,
                np.float32(0.0),
                np.float32(1.0),
            ).astype(np.float32, copy=False)
        else:
            raw_unwarped = raw_aligned
            raw_full_bg = raw_unwarped

        if (
            auto_pixelation
            and grid_info is not None
            and grid_info.get("suspected")
            and grid_info.get("high_confidence")
        ):
            raw_full_bg, ddnm_sigma_used = apply_adaptive_ddnm_projection(
                raw_full_bg,
                canvas,
                grid_info,
                sigma=None,
                jpeg_detected=jpeg_detected,
                bilateral_guard=True,
            )
            raw_full_bg = np.clip(raw_full_bg.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
            if not observed.all():
                raw_full_bg = raw_full_bg.copy()
                raw_full_bg[~observed] = canvas_f[~observed]
            if exclude_mask is not None:
                raw_full_bg = raw_full_bg.copy()
                raw_full_bg[exclude_mask] = canvas_f[exclude_mask]
            if math.isfinite(float(ddnm_sigma_used)):
                px_telemetry["pixelation_ddnm_sigma"] = round(float(ddnm_sigma_used), 4)

        pts106_native = pts106_aligned
        if align_mat is not None and pts106_aligned is not None:
            inv_mat = cv2.invertAffineTransform(align_mat.astype(np.float32))
            pts_h = np.hstack([pts106_aligned.astype(np.float32), np.ones((pts106_aligned.shape[0], 1), dtype=np.float32)])
            pts106_native = (pts_h @ inv_mat.T).astype(np.float32)

        restored_native_u8 = np.clip(np.rint(raw_full_bg * np.float32(255.0)), 0, 255).astype(np.uint8)
        face_keep, p_soft, seg_native, _px_native, isolation_info = _compute_visible_face_components(
            restored_native_u8,
            observed,
            pts106_native,
            str(align_info.get("source", "none")),
        )

        visibility_info = {"applied": False, "reason": "no_face_isolation"}
        if face_keep is not None and p_soft is not None:
            # Never let exclude_mask create a hard step discontinuity inside restoration_full_bg.png
            # or collapse isolated visible face below 2,500 px.
            alpha_full_bg = _build_guided_alpha_matte(
                raw_full_bg,
                face_keep,
                p_soft,
                observed,
                seg=seg_native,
                exclude_mask=None,
            )
            effective_iso_exclude = (
                exclude_mask
                if (exclude_mask is not None and int((face_keep & ~exclude_mask & observed).sum()) >= 2500)
                else None
            )
            alpha = (
                _build_guided_alpha_matte(
                    raw_full_bg,
                    face_keep,
                    p_soft,
                    observed,
                    seg=seg_native,
                    exclude_mask=effective_iso_exclude,
                )
                if effective_iso_exclude is not None
                else alpha_full_bg
            )
            raw_full_bg_enh, visibility_info = _enhance_visible_face_post_v34(
                raw_full_bg,
                alpha_full_bg,
                seg_native,
                v34_probe_info,
                getattr(net, "last_telemetry", None),
            )
            alpha_3 = alpha[..., None]
            neutral = np.float32(_NEUTRAL_GRAY_FLOAT)
            raw_isolated = np.clip(
                alpha_3 * raw_full_bg_enh + (np.float32(1.0) - alpha_3) * neutral,
                np.float32(0.0),
                np.float32(1.0),
            ).astype(np.float32, copy=False)

            if full_context_feather:
                dist_out = cv2.distanceTransform((~face_keep).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
                t_ctx = np.clip((np.float32(20.0) - dist_out) / np.float32(16.0), np.float32(0.0), np.float32(1.0))
                w_ctx = (np.float32(0.5) - np.float32(0.5) * np.cos(np.float32(math.pi) * t_ctx)).astype(np.float32)
                w_ctx_3 = w_ctx[..., None]
                raw_full_bg_clean = np.clip(
                    w_ctx_3 * raw_full_bg_enh + (np.float32(1.0) - w_ctx_3) * canvas_f,
                    np.float32(0.0),
                    np.float32(1.0),
                ).astype(np.float32, copy=False)
            else:
                raw_full_bg_clean = raw_full_bg_enh

            _, pixels_full_bg = delivered_views(raw_full_bg_clean, canvas, observed, rounding="rint")
            face_inner = (cv2.erode(face_keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & observed
            face_eval_support = face_inner if int(face_inner.sum()) >= 400 else (face_keep & observed)
            if bool(face_eval_support.any()):
                gray_face = cv2.cvtColor(pixels_full_bg, cv2.COLOR_RGB2GRAY).astype(np.float32)
                face_bv = float(cv2.Laplacian(gray_face, cv2.CV_32F)[face_eval_support].var())
                if math.isfinite(face_bv):
                    isolation_info["face_blur_variance"] = round(face_bv, 2)
            full_bg_path = output / "restoration_full_bg.png"
            with full_bg_path.open("xb") as stream:
                Image.fromarray(pixels_full_bg).save(stream, format="PNG")
            isolation_info["full_bg_file_sha256"] = hashlib.sha256(full_bg_path.read_bytes()).hexdigest()
            isolation_info["full_context_feather"] = full_context_feather
            if exclude_mask is not None:
                isolation_info["exclude_mask_pixels"] = int(exclude_mask.sum())

            alpha_u8 = np.clip(np.rint(alpha * np.float32(255.0)), 0, 255).astype(np.uint8)
            face_alpha_path = output / "face_alpha_mask.png"
            with face_alpha_path.open("xb") as stream:
                Image.fromarray(alpha_u8, mode="L").save(stream, format="PNG")
            isolation_info["face_alpha_file_sha256"] = hashlib.sha256(face_alpha_path.read_bytes()).hexdigest()
            isolation_info["guided_matte"] = {"r": 4, "eps": 1e-3, "smoothstep": [0.22, 0.85]}
            if exclude_mask is not None:
                raw_isolated = raw_isolated.copy()
                raw_isolated[exclude_mask] = canvas_f[exclude_mask]
            if not observed.all():
                raw_isolated = raw_isolated.copy()
                raw_isolated[~observed] = canvas_f[~observed]
            raw, pixels = delivered_views(raw_isolated, canvas, observed)
        else:
            if exclude_mask is not None:
                raw_full_bg = raw_full_bg.copy()
                raw_full_bg[exclude_mask] = canvas_f[exclude_mask]
            if not observed.all():
                raw_full_bg = raw_full_bg.copy()
                raw_full_bg[~observed] = canvas_f[~observed]
            raw, pixels = delivered_views(raw_full_bg, canvas, observed)

        if deliver_512:
            y_512 = getattr(net, "last_y_512", None)
            if isinstance(y_512, np.ndarray) and y_512.shape == (512, 512, 3) and bool(np.isfinite(y_512).all()):
                y_512_f = np.clip(y_512.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
                canvas_512 = cv2.resize(canvas, (512, 512), interpolation=cv2.INTER_CUBIC)
                canvas_512_f = canvas_512.astype(np.float32) / np.float32(255.0)
                obs_512 = cv2.resize(observed.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                if align_mat is not None:
                    mat_512 = align_mat.astype(np.float32).copy()
                    mat_512[:, 2] *= np.float32(2.0)
                    y_512_unwarped = cv2.warpAffine(
                        y_512_f,
                        mat_512,
                        (512, 512),
                        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                    y_512_unwarped = np.clip(y_512_unwarped, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
                    in_512 = cv2.resize(in_aligned, (512, 512), interpolation=cv2.INTER_LINEAR)[..., None]
                    y_512_f = np.clip(
                        in_512 * y_512_unwarped + (np.float32(1.0) - in_512) * canvas_512_f,
                        np.float32(0.0),
                        np.float32(1.0),
                    ).astype(np.float32, copy=False)
                pixels_512 = np.clip(np.rint(y_512_f * np.float32(255.0)), 0, 255).astype(np.uint8)
                pixels_512[~obs_512] = canvas_512[~obs_512]
                png_512_path = output / "restoration_512.png"
                with png_512_path.open("xb") as stream:
                    Image.fromarray(pixels_512).save(stream, format="PNG")

    raw_path, png_path = output / "raw.npy", output / "restoration.png"
    with raw_path.open("xb") as stream:
        np.save(stream, raw, allow_pickle=False)
    with png_path.open("xb") as stream:
        Image.fromarray(pixels).save(stream, format="PNG")
    base_telemetry = dict(getattr(net, "last_telemetry", None) or {})
    metadata = {
        **contract, **base_telemetry, **px_telemetry, "geometry": geometry, "device": "cpu", "precision": "float32",
        "uploaded_bytes_sha256": hashlib.sha256(contents).hexdigest(),
        "raw_rgb_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "PNG_RGB8_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "PNG_file_sha256": hashlib.sha256(png_path.read_bytes()).hexdigest(),
        "forward_sites": list(getattr(net, "last_forward_sites", ())), "base_calls": getattr(net, "last_base_calls", 0),
        "ffhq_alignment": align_info,
        "face_isolation": isolation_info,
        "glare_damping": glare_damp_info,
        "visibility_enhancement": visibility_info,
        **counters,
        "outside_observed_support_RAW_and_PNG_match_input_exact": True,
        "RAW_float_definition": "Pre-Conditioned Frozen CodeFormer V3.4 RGB clipped to [0,1] at 256x256; before RGB8 floor quantization.",
        "seconds": time.monotonic() - started,
    }
    if png_512_path is not None:
        metadata["PNG_512_file_sha256"] = hashlib.sha256(png_512_path.read_bytes()).hexdigest()
    _write_status(output, "complete", counters)
    out_payload = {"raw_path": str(raw_path), "png_path": str(png_path), "metadata": metadata}
    if full_bg_path is not None:
        out_payload["full_bg_png_path"] = str(full_bg_path)
    if face_alpha_path is not None:
        out_payload["face_alpha_png_path"] = str(face_alpha_path)
    if png_512_path is not None:
        out_payload["png_512_path"] = str(png_512_path)
    return out_payload


def _serve_loop(served_model: str) -> int:
    """Run persistent NDJSON worker daemon serving a single frozen model instance."""
    proto_out = sys.stdout
    pid = os.getpid()
    with contextlib.redirect_stdout(sys.stderr):
        model_contract(served_model)
        import torch

        _configure_torch_threads(torch)
        load_started = time.monotonic()
        net = load_frozen_cpu_restorer(served_model)
        load_sec = time.monotonic() - load_started
        _emit_proto(
            proto_out,
            {"event": "ready", "pid": pid, "model": served_model, "load_sec": round(load_sec, 4)},
        )

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            job_started = time.monotonic()
            try:
                cmd_msg = json.loads(line)
                need(isinstance(cmd_msg, dict), "Expected JSON object command.")
                if "cmd" in cmd_msg:
                    need(cmd_msg == {"cmd": "shutdown"}, "Unsupported daemon command.")
                    _emit_proto(proto_out, {"event": "shutdown", "ok": True, "pid": pid})
                    return 0
                need(
                    set(cmd_msg) == {"request_path", "result_path"},
                    "Expected request_path and result_path keys.",
                )
                req_path_raw = cmd_msg["request_path"]
                res_path_raw = cmd_msg["result_path"]
                need(
                    isinstance(req_path_raw, str) and bool(req_path_raw)
                    and isinstance(res_path_raw, str) and bool(res_path_raw),
                    "request_path and result_path must be non-empty strings.",
                )
                req_path = Path(req_path_raw)
                res_path = Path(res_path_raw)
                req_info = req_path.lstat()
                need(
                    stat.S_ISREG(req_info.st_mode)
                    and not stat.S_ISLNK(req_info.st_mode)
                    and not getattr(req_info, "st_file_attributes", 0) & 1024
                    and 0 < req_info.st_size <= 16384,
                    "Bounded ordinary request JSON required.",
                )
                request = json.loads(req_path.read_text(encoding="utf-8"))
                need(isinstance(request, dict), "Expected request dict.")
                need(
                    request.get("model") == served_model,
                    f"Model mismatch: daemon serves {served_model!r}, got {request.get('model')!r}.",
                )
                result = run_request(request, warm_net=net)
                _write_result_atomic(res_path, result)
                elapsed = time.monotonic() - job_started
                _emit_proto(
                    proto_out,
                    {
                        "event": "done",
                        "ok": True,
                        "elapsed_sec": round(elapsed, 4),
                        "pid": pid,
                        "result_path": str(res_path),
                    },
                )
            except Exception as exc:
                elapsed = time.monotonic() - job_started
                _emit_proto(
                    proto_out,
                    {
                        "event": "done",
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_sec": round(elapsed, 4),
                        "pid": pid,
                    },
                )
            finally:
                if hasattr(net, "last_y_512"):
                    net.last_y_512 = None
                gc.collect()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Frozen CPU restoration worker (single-shot or persistent daemon).")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--model", type=str)
    args = parser.parse_args(argv)
    if args.serve:
        if args.request is not None or args.result is not None:
            parser.error("--serve is mutually exclusive with --request and --result.")
        if not args.model:
            parser.error("--serve requires --model.")
        return _serve_loop(args.model)
    if args.model is not None:
        parser.error("--model is only valid with --serve.")
    if args.request is None or args.result is None:
        parser.error("Single-shot mode requires both --request and --result.")
    need(0 < args.request.stat().st_size <= 16384, "Bounded request JSON required.")
    request = json.loads(args.request.read_text(encoding="utf-8"))
    result = run_request(request)
    _write_result_atomic(args.result, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
