"""Zero-training 5-point Umeyama FFHQ alignment and inverse un-warp for R1 restoration.

Keeps frozen CodeFormer / V3.4 weights and pinned architecture_v34.py untouched while
aligning off-center, scaled, or tilted face crops into canonical 5-point FFHQ coordinates
before a single neural forward, then inverse-warping back into the original crop frame.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


_FFHQ_5PT_256 = np.array(
    [
        [96.49069, 119.97354],
        [159.45139, 120.09680],
        [128.31708, 157.00967],
        [100.63058, 185.70522],
        [156.54453, 185.57559],
    ],
    dtype=np.float32,
)


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Compute 2x3 similarity transform M mapping src -> dst via Umeyama least-squares."""
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    if (
        src_f.ndim != 2
        or dst_f.ndim != 2
        or src_f.shape != dst_f.shape
        or src_f.shape[1] != 2
        or src_f.shape[0] < 2
    ):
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


def _compute_yaw_proxy(pts: np.ndarray) -> float:
    """Roll-invariant yaw asymmetry proxy from 5-pt landmarks [re, le, nose, rm, lm]."""
    re, le, nose = pts[0], pts[1], pts[2]
    eye_vec = le - re
    eye_dist = float(np.hypot(float(eye_vec[0]), float(eye_vec[1])))
    if eye_dist < 1e-3:
        return 0.0
    u_eye = eye_vec / eye_dist
    eye_mid = 0.5 * (re + le)
    proj = float(np.dot(nose - eye_mid, u_eye))
    return abs(proj) / eye_dist


def _map_record_landmarks_to_256(
    face_record: dict[str, Any] | None,
    selected_rectangle: list[int] | tuple[int, ...] | None,
    geometry: dict[str, Any] | None,
) -> tuple[np.ndarray, float] | None:
    """Project Step 1 SCRFD/YuNet 5-point landmarks from source coordinates into 256x256 canvas."""
    if not isinstance(face_record, dict) or not isinstance(geometry, dict):
        return None
    score = float(face_record.get("score", 0.0))
    if score < 0.55:
        return None
    lms = face_record.get("landmarks")
    if not isinstance(lms, (list, tuple)) or len(lms) != 5:
        return None
    native_size = geometry.get("native_size")
    offset = geometry.get("native_center_offset")
    if not (isinstance(native_size, (list, tuple)) and len(native_size) == 2):
        return None
    if not (isinstance(offset, (list, tuple)) and len(offset) == 2):
        return None
    nw, nh = int(native_size[0]), int(native_size[1])
    side = max(1, max(nw, nh))
    left, top = float(offset[0]), float(offset[1])
    scale = 256.0 / float(side)
    rx = float(selected_rectangle[0]) if selected_rectangle is not None else 0.0
    ry = float(selected_rectangle[1]) if selected_rectangle is not None else 0.0
    pts = np.asarray(lms, dtype=np.float32).reshape(5, 2)
    if not np.isfinite(pts).all():
        return None
    mapped = np.empty((5, 2), dtype=np.float32)
    mapped[:, 0] = (pts[:, 0] - rx + left) * scale
    mapped[:, 1] = (pts[:, 1] - ry + top) * scale
    # Basic geometric plausibility on 256x256 canvas.
    d_eye = float(np.hypot(float(mapped[1, 0] - mapped[0, 0]), float(mapped[1, 1] - mapped[0, 1])))
    if d_eye < 16.0 or d_eye > 200.0:
        return None
    if float(mapped[:, 0].min()) < -16.0 or float(mapped[:, 0].max()) > 272.0:
        return None
    if float(mapped[:, 1].min()) < -16.0 or float(mapped[:, 1].max()) > 272.0:
        return None
    return mapped, score


def _detect_landmarks_256_lazy(rgb256: np.ndarray) -> tuple[np.ndarray, float, str] | None:
    """Detect 5-point landmarks on 256x256 canvas lazily (2d106det -> YuNet)."""
    # Prefer YuNet first for fast, pure-OpenCV 5-point landmarks with a real confidence score,
    # falling back to 2d106det when YuNet misses (e.g. heavy blur or tilt).
    try:
        from .completion_runtime import _detect_yunet_landmarks_256

        det = _detect_yunet_landmarks_256(rgb256)
        if det is not None:
            pts, score = det
            if score >= 0.50:
                return pts, float(score), "yunet_256"
    except (ImportError, OSError, RuntimeError, ValueError, TypeError):
        pass

    try:
        from .automatic_covering import _run_landmarks_106, landmarks_5pt_from_106

        pts106 = _run_landmarks_106(rgb256)
        if pts106 is not None:
            pts5 = landmarks_5pt_from_106(pts106)
            if pts5 is not None and np.isfinite(pts5).all():
                d_eye = float(np.hypot(float(pts5[1, 0] - pts5[0, 0]), float(pts5[1, 1] - pts5[0, 1])))
                if 16.0 <= d_eye <= 200.0:
                    return pts5.astype(np.float32), 0.78, "2d106det_256"
    except (ImportError, OSError, RuntimeError, ValueError, TypeError):
        pass

    return None


def estimate_r1_ffhq_alignment(
    rgb256: np.ndarray,
    observed: np.ndarray,
    *,
    face_record: dict[str, Any] | None = None,
    selected_rectangle: list[int] | tuple[int, ...] | None = None,
    geometry: dict[str, Any] | None = None,
    already_roll_rotated: bool = False,
) -> dict[str, Any]:
    """Estimate safe 5-point Umeyama Sim(2) alignment to canonical FFHQ 256x256 coordinates.

    Returns a dictionary containing ``applied``, ``matrix`` (when applied), geometric
    diagnostics (``roll_deg``, ``scale``, ``offset_px``, ``reproj_err_px``, ``yaw_proxy``),
    and ``source``. Never alters pixels itself.
    """
    bypass: dict[str, Any] = {
        "applied": False,
        "roll_deg": 0.0,
        "scale": 1.0,
        "offset_px": 0.0,
        "reproj_err_px": 0.0,
        "yaw_proxy": 0.0,
        "source": "none",
    }
    if rgb256 is None or rgb256.shape != (256, 256, 3) or observed is None or observed.shape != (256, 256):
        return bypass

    pts: np.ndarray | None = None
    source_tag = "none"

    if not already_roll_rotated:
        mapped = _map_record_landmarks_to_256(face_record, selected_rectangle, geometry)
        if mapped is not None:
            pts, _ = mapped
            source_tag = "step1_record"

    if pts is None:
        det = _detect_landmarks_256_lazy(rgb256)
        if det is None:
            return bypass
        pts, _, source_tag = det

    # Require at least 4 of 5 landmarks inside the observed support region.
    inside = 0
    for idx in range(5):
        px = int(round(float(pts[idx, 0])))
        py = int(round(float(pts[idx, 1])))
        if 0 <= px < 256 and 0 <= py < 256 and bool(observed[py, px]):
            inside += 1
    if inside < 4:
        return bypass

    mat = _umeyama_similarity(pts, _FFHQ_5PT_256)
    if mat is None:
        return bypass

    scale = float(np.hypot(float(mat[0, 0]), float(mat[0, 1])))
    roll_deg = float(np.degrees(np.arctan2(float(mat[1, 0]), float(mat[0, 0]))))
    ones = np.ones((5, 1), dtype=np.float32)
    proj = (np.hstack([pts, ones]) @ mat.T).astype(np.float32)
    reproj_err = float(np.linalg.norm(proj - _FFHQ_5PT_256, axis=1).mean())
    offset_px = float(np.linalg.norm(pts.mean(axis=0) - _FFHQ_5PT_256.mean(axis=0)))
    yaw_proxy = _compute_yaw_proxy(pts)

    info: dict[str, Any] = {
        "applied": False,
        "roll_deg": round(roll_deg, 2),
        "scale": round(scale, 4),
        "offset_px": round(offset_px, 2),
        "reproj_err_px": round(reproj_err, 2),
        "yaw_proxy": round(yaw_proxy, 3),
        "source": source_tag,
    }

    # Safety bounds: reject extreme angles/scales or large reprojection residual.
    if abs(roll_deg) > 42.0 or not (0.65 <= scale <= 1.85) or reproj_err >= 9.0:
        info["skip_reason"] = "out_of_safety_bounds"
        return info

    # Canonical bypass: zero warp on already-canonical faces.
    if abs(roll_deg) < 2.5 and offset_px <= 5.0 and abs(scale - 1.0) <= 0.05:
        info["skip_reason"] = "already_canonical"
        return info

    info["applied"] = True
    info["matrix"] = mat
    return info


def _replicate_fill_unobserved(rgb256: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Replace neutral-128 letterbox bars outside ``observed`` with nearest-edge replicate fill."""
    if observed.all():
        return rgb256
    ys, xs = np.nonzero(observed)
    if ys.size == 0:
        return rgb256
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    filled = rgb256.copy()
    if x0 > 0:
        filled[y0 : y1 + 1, :x0] = filled[y0 : y1 + 1, x0 : x0 + 1]
    if x1 < 255:
        filled[y0 : y1 + 1, x1 + 1 :] = filled[y0 : y1 + 1, x1 : x1 + 1]
    if y0 > 0:
        filled[:y0, :] = filled[y0 : y0 + 1, :]
    if y1 < 255:
        filled[y1 + 1 :, :] = filled[y1 : y1 + 1, :]
    return filled


def warp_to_ffhq_256(
    rgb256: np.ndarray,
    observed: np.ndarray,
    mat: np.ndarray,
    *,
    source_rgb: np.ndarray | None = None,
    selected_rectangle: list[int] | tuple[int, ...] | None = None,
    geometry: dict[str, Any] | None = None,
    use_source_context: bool = False,
) -> np.ndarray:
    """Warp input into canonical 256x256 FFHQ geometry with zero gray-bar contamination."""
    scale = float(np.hypot(float(mat[0, 0]), float(mat[0, 1])))

    if (
        use_source_context
        and source_rgb is not None
        and selected_rectangle is not None
        and isinstance(geometry, dict)
        and isinstance(geometry.get("native_size"), (list, tuple))
        and isinstance(geometry.get("native_center_offset"), (list, tuple))
    ):
        nw, nh = int(geometry["native_size"][0]), int(geometry["native_size"][1])
        side = max(1, max(nw, nh))
        left, top = float(geometry["native_center_offset"][0]), float(geometry["native_center_offset"][1])
        s_n2c = 256.0 / float(side)
        rx, ry = float(selected_rectangle[0]), float(selected_rectangle[1])
        m_s2c = np.array(
            [
                [s_n2c, 0.0, s_n2c * (left - rx)],
                [0.0, s_n2c, s_n2c * (top - ry)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        m_ffhq = np.vstack([mat.astype(np.float64), [0.0, 0.0, 1.0]])
        m_total = (m_ffhq @ m_s2c)[:2].astype(np.float32)
        total_scale = float(np.hypot(float(m_total[0, 0]), float(m_total[0, 1])))
        interp = cv2.INTER_AREA if total_scale < 0.75 else cv2.INTER_CUBIC
        return cv2.warpAffine(
            source_rgb,
            m_total,
            (256, 256),
            flags=interp,
            borderMode=cv2.BORDER_REPLICATE,
        )

    clean_src = _replicate_fill_unobserved(rgb256, observed)
    interp = cv2.INTER_AREA if scale < 0.75 else cv2.INTER_CUBIC
    return cv2.warpAffine(
        clean_src,
        mat,
        (256, 256),
        flags=interp,
        borderMode=cv2.BORDER_REPLICATE,
    )


def unwarp_from_ffhq_256(
    restored_aligned_f32: np.ndarray,
    mat: np.ndarray,
    observed: np.ndarray,
    orig_canvas_u8: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-warp aligned restored float32 RGB back to original 256x256 crop coordinates.

    Feathers smoothly back to original canvas pixels along the warped-domain boundary so
    zoom-in alignment never leaves BORDER_REPLICATE streaks along hair, collar, or background.
    Preserves exact neutral-128 pixels outside ``observed`` and matches ``delivered_views``
    floor quantization parity.
    """
    unwarped = cv2.warpAffine(
        restored_aligned_f32.astype(np.float32, copy=False),
        mat,
        (256, 256),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    valid = cv2.warpAffine(
        np.ones((256, 256), dtype=np.float32),
        mat,
        (256, 256),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    inside_bin = (valid >= 0.98).astype(np.uint8)
    dist = cv2.distanceTransform(inside_bin, cv2.DIST_L2, 5).astype(np.float32)
    alpha = np.clip(dist / np.float32(10.0), 0.0, 1.0)
    alpha = alpha * alpha * (np.float32(3.0) - np.float32(2.0) * alpha)
    orig_f = orig_canvas_u8.astype(np.float32) / np.float32(255.0)
    blended = orig_f * (np.float32(1.0) - alpha[..., None]) + unwarped * alpha[..., None]

    raw = np.clip(blended, 0.0, 1.0).astype(np.float32)
    raw[~observed] = orig_f[~observed]
    pixels = np.floor(raw * np.float32(255.0)).astype(np.uint8)
    pixels[~observed] = orig_canvas_u8[~observed]
    return raw, pixels
