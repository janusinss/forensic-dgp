"""Zero-training 5-point Umeyama FFHQ alignment, roll-only marginal mode, and inverse un-warp for R1.

Keeps frozen CodeFormer / V3.4 weights and pinned architecture_v34.py untouched while
strictly gating alignment by detector confidence, native crop width, facial proportions,
and blur severity:
  - ``aligned_5pt``: full 5-pt Umeyama Sim(2) alignment on trustworthy crops.
  - ``roll_only``: center-preserving eye-leveling rotation on marginal blur (1.5..4.5 px^2)
    with noticeable tilt, avoiding zoom/translation cutout seams.
  - ``unaligned_fallback``: upfront skip on tiny (<= 28 px), extreme-blur (< 1.5 px^2),
    low-confidence, or proportion-violating crops (and rare post-restoration fallback if
    an aligned output fails lightweight structural/detector consistency verification).
"""
from __future__ import annotations

import logging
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

# Pre-Step-3 strict alignment gate constants.
MIN_NATIVE_WIDTH_PX = 28
MIN_PADDED_CROP_SIDE_PX = 44  # A 44px padded face crop holds a <=28px face box.
MIN_CONFIDENCE_STEP1 = 0.60
MIN_CONFIDENCE_YUNET = 0.58
SCALE_BOUNDS = (0.75, 1.35)
MAX_OFFSET_PX = 42.0
MAX_ROLL_DEG = 35.0
MAX_REPROJ_ERR_PX = 6.5
EXTREME_BLUR_VARIANCE = 1.85
MARGINAL_BLUR_VARIANCE = 4.5
MIN_ROLL_ONLY_DEG = 4.0
MAX_ROLL_ONLY_DEG = 28.0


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


def _validate_landmark_proportions(pts: np.ndarray) -> tuple[bool, str | None]:
    """Validate anatomical plausibility of 5-pt landmarks [re, le, nose, rm, lm] on 256 canvas."""
    if pts is None or pts.shape != (5, 2) or not np.isfinite(pts).all():
        return False, "invalid_landmarks"
    re, le, nose, rm, lm = pts[0], pts[1], pts[2], pts[3], pts[4]
    eye_vec = le - re
    d_eye = float(np.hypot(float(eye_vec[0]), float(eye_vec[1])))
    if d_eye < 30.0 or d_eye > 160.0:
        return False, "inter_ocular_out_of_range"
    # Eyes should not be horizontally inverted for normal <=35 deg head roll.
    if float(le[0] - re[0]) <= 0.45 * d_eye:
        return False, "inverted_eye_order"

    u_eye = eye_vec / d_eye
    # Image coordinates: +x right, +y down -> v_down points downward perpendicular to eye line.
    v_down = np.array([-u_eye[1], u_eye[0]], dtype=np.float32)
    eye_mid = 0.5 * (re + le)
    mouth_mid = 0.5 * (rm + lm)

    dy_nose = float(np.dot(nose - eye_mid, v_down))
    dy_mouth = float(np.dot(mouth_mid - eye_mid, v_down))
    nose_ratio = dy_nose / d_eye
    mouth_ratio = dy_mouth / d_eye
    if not (0.26 <= nose_ratio <= 0.95):
        return False, "abnormal_eye_nose_ratio"
    if not (0.65 <= mouth_ratio <= 1.55):
        return False, "abnormal_eye_mouth_ratio"
    if dy_nose >= dy_mouth - 0.14 * d_eye:
        return False, "collapsed_nose_mouth_triangle"

    mouth_vec = lm - rm
    d_mouth = float(np.hypot(float(mouth_vec[0]), float(mouth_vec[1])))
    if float(np.dot(mouth_vec, u_eye)) <= 0.35 * max(1.0, d_mouth):
        return False, "inverted_mouth_order"
    if not (0.40 <= (d_mouth / d_eye) <= 1.38):
        return False, "abnormal_mouth_eye_width_ratio"

    nose_horiz = abs(float(np.dot(nose - eye_mid, u_eye))) / d_eye
    if nose_horiz > 0.50:
        return False, "extreme_nose_asymmetry"

    return True, None


def _landmark_roi_blur_variance(rgb256: np.ndarray, pts: np.ndarray, observed: np.ndarray) -> float | None:
    """Measure Laplacian variance strictly inside the 5-point facial ROI (immune to sharp crop borders/OSD)."""
    if rgb256 is None or rgb256.shape != (256, 256, 3) or pts is None or pts.shape != (5, 2):
        return None
    d_eye = float(np.hypot(float(pts[1, 0] - pts[0, 0]), float(pts[1, 1] - pts[0, 1])))
    pad = max(12.0, 0.45 * d_eye)
    x0 = max(2, int(math.floor(float(pts[:, 0].min()) - pad)))
    y0 = max(2, int(math.floor(float(pts[:, 1].min()) - pad)))
    x1 = min(254, int(math.ceil(float(pts[:, 0].max()) + pad)))
    y1 = min(254, int(math.ceil(float(pts[:, 1].max()) + pad)))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    roi_obs = observed[y0:y1, x0:x1]
    if int(roi_obs.sum()) < 256:
        return None
    roi = rgb256[y0:y1, x0:x1].astype(np.float32)
    gray = roi[..., 0] * 0.299 + roi[..., 1] * 0.587 + roi[..., 2] * 0.114
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    inner = lap[2:-2, 2:-2]
    inner_obs = roi_obs[2:-2, 2:-2]
    if int(inner_obs.sum()) < 128:
        return None
    return float(np.var(inner[inner_obs]))


def _roll_only_matrix_256(roll_deg: float, pivot: tuple[float, float] = (128.0, 128.0)) -> np.ndarray:
    """Compute pure center-preserving 2x3 rotation matrix leveling eye roll without scaling."""
    # Positive roll_deg from eye line atan2(dy, dx) means viewer-right eye is lower -> rotate CCW (+roll_deg in OpenCV).
    return cv2.getRotationMatrix2D((float(pivot[0]), float(pivot[1])), float(roll_deg), 1.0).astype(np.float32)


def _valid_core_coverage(mat: np.ndarray, observed: np.ndarray) -> float:
    """Fraction of inner observed canvas covered cleanly by inverse-warped support."""
    valid = cv2.warpAffine(
        np.ones((256, 256), dtype=np.float32),
        mat,
        (256, 256),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    ys, xs = np.nonzero(observed)
    if ys.size < 64:
        return 0.0
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    cy0 = y0 + int(0.12 * (y1 - y0))
    cy1 = y1 - int(0.12 * (y1 - y0))
    cx0 = x0 + int(0.12 * (x1 - x0))
    cx1 = x1 - int(0.12 * (x1 - x0))
    core_obs = observed[cy0:cy1, cx0:cx1]
    if not core_obs.any():
        return 0.0
    return float((valid[cy0:cy1, cx0:cx1][core_obs] >= 0.98).mean())


def _map_record_landmarks_to_256(
    face_record: dict[str, Any] | None,
    selected_rectangle: list[int] | tuple[int, ...] | None,
    geometry: dict[str, Any] | None,
    min_confidence: float = MIN_CONFIDENCE_STEP1,
) -> tuple[np.ndarray, float] | None:
    """Project Step 1 SCRFD/YuNet 5-point landmarks from source coordinates into 256x256 canvas."""
    if not isinstance(face_record, dict) or not isinstance(geometry, dict):
        return None
    score = float(face_record.get("score", 0.0))
    if score < min_confidence:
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
    d_eye = float(np.hypot(float(mapped[1, 0] - mapped[0, 0]), float(mapped[1, 1] - mapped[0, 1])))
    if d_eye < 16.0 or d_eye > 200.0:
        return None
    if float(mapped[:, 0].min()) < -16.0 or float(mapped[:, 0].max()) > 272.0:
        return None
    if float(mapped[:, 1].min()) < -16.0 or float(mapped[:, 1].max()) > 272.0:
        return None
    return mapped, score


def _detect_landmarks_256_lazy(
    rgb256: np.ndarray,
    min_confidence: float = MIN_CONFIDENCE_YUNET,
) -> tuple[np.ndarray, float, str] | None:
    """Detect 5-point landmarks on 256x256 canvas lazily via YuNet with a real face confidence score."""
    try:
        from .completion_runtime import _detect_yunet_landmarks_256

        det = _detect_yunet_landmarks_256(rgb256)
        if det is not None:
            pts, score = det
            if score >= min_confidence:
                return pts, float(score), "yunet_256"
    except (ImportError, OSError, RuntimeError, ValueError, TypeError):
        pass

    return None


def _build_blur_detection_preview_256(rgb256: np.ndarray) -> np.ndarray:
    """Build detection-only CLAHE + unsharp (sigma=1.2, amount=0.9) preview; never fed to V3.4."""
    lab = cv2.cvtColor(rgb256, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    clahe_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)
    blurred = cv2.GaussianBlur(clahe_rgb, (0, 0), sigmaX=1.2, sigmaY=1.2)
    sharp = clahe_rgb + np.float32(0.9) * (clahe_rgb - blurred)
    return np.clip(np.rint(sharp), 0, 255).astype(np.uint8)


def _blur_rescue_landmark_bounds_ok(pts: np.ndarray) -> bool:
    """Enforce strict eye-distance (14 <= d_eye <= 145) and roll (|roll| <= 45 deg) sanity bounds."""
    if pts is None or pts.shape != (5, 2) or not np.isfinite(pts).all():
        return False
    eye_vec = pts[1] - pts[0]
    d_eye = float(np.hypot(float(eye_vec[0]), float(eye_vec[1])))
    if not (14.0 <= d_eye <= 145.0):
        return False
    roll_deg = float(np.degrees(np.arctan2(float(eye_vec[1]), float(eye_vec[0]))))
    if abs(roll_deg) > 45.0:
        return False
    if float(pts[:, 0].min()) < -16.0 or float(pts[:, 0].max()) > 272.0:
        return False
    if float(pts[:, 1].min()) < -16.0 or float(pts[:, 1].max()) > 272.0:
        return False
    return True


def _detect_landmarks_blur_rescue_256(
    rgb256: np.ndarray,
    min_confidence: float = MIN_CONFIDENCE_YUNET,
) -> tuple[np.ndarray, float, str] | None:
    """Bounded detection-only CLAHE+unsharp (sigma=1.2, amount=0.9) + 1.25x padded fallback for blurry crops."""
    try:
        preview = _build_blur_detection_preview_256(rgb256)
    except (cv2.error, ValueError, TypeError) as exc:
        logging.getLogger(__name__).warning(
            "_detect_landmarks_blur_rescue_256 preview fallback (%s): %s", type(exc).__name__, exc
        )
        return None

    # Pass 1: native-scale CLAHE+unsharp detection preview.
    det = _detect_landmarks_256_lazy(preview, min_confidence=min_confidence)
    if det is not None:
        pts, score, _ = det
        if _blur_rescue_landmark_bounds_ok(pts):
            return pts, float(score), "yunet_256_blur_rescue"

    # Pass 2: 1.25x replicate-padded detection view (320x320 -> 256x256), projecting landmarks back.
    pad = 32  # 256 + 2*32 = 320 = 1.25 * 256
    padded = cv2.copyMakeBorder(preview, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    padded_256 = cv2.resize(padded, (256, 256), interpolation=cv2.INTER_AREA)
    det_pad = _detect_landmarks_256_lazy(padded_256, min_confidence=min_confidence)
    if det_pad is not None:
        pts_pad, score_pad, _ = det_pad
        scale_back = np.float32((256.0 + 2.0 * pad) / 256.0)
        pts_native = pts_pad.astype(np.float32) * scale_back - np.float32(pad)
        if _blur_rescue_landmark_bounds_ok(pts_native):
            return pts_native, float(score_pad), "yunet_256_blur_rescue_pad125"

    return None


def _canvas_blur_variance(rgb256: np.ndarray, observed: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb256, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0.6), cv2.CV_32F)
    inner = observed.copy()
    inner[:4] = False
    inner[-4:] = False
    inner[:, :4] = False
    inner[:, -4:] = False
    if int(inner.sum()) < 64:
        inner = observed
    return float(np.var(lap[inner])) if bool(inner.any()) else 0.0


def estimate_r1_ffhq_alignment(
    rgb256: np.ndarray,
    observed: np.ndarray,
    *,
    face_record: dict[str, Any] | None = None,
    selected_rectangle: list[int] | tuple[int, ...] | None = None,
    geometry: dict[str, Any] | None = None,
    already_roll_rotated: bool = False,
    blur_variance: float | None = None,
    native_size: tuple[int, int] | list[int] | None = None,
    original_rgb256: np.ndarray | None = None,
) -> dict[str, Any]:
    """Estimate safe 5-point Umeyama Sim(2) or roll-only alignment to canonical FFHQ 256x256.

    Returns a dictionary containing ``applied``, ``route`` (``aligned_5pt`` | ``roll_only`` |
    ``unaligned_fallback``), ``matrix`` (when applied), geometric diagnostics, ``confidence``,
    and ``source``. Never alters pixels itself.
    """
    bypass: dict[str, Any] = {
        "applied": False,
        "route": "unaligned_fallback",
        "roll_deg": 0.0,
        "scale": 1.0,
        "offset_px": 0.0,
        "reproj_err_px": 0.0,
        "yaw_proxy": 0.0,
        "confidence": 0.0,
        "source": "none",
    }
    if rgb256 is None or rgb256.shape != (256, 256, 3) or observed is None or observed.shape != (256, 256):
        bypass["skip_reason"] = "invalid_canvas"
        return bypass

    # Pre-Step-3 Gate 1: Reject tiny native crops / tiny face boxes upfront.
    eff_native = native_size
    if eff_native is None and isinstance(geometry, dict):
        eff_native = geometry.get("native_size")
    has_face_box = (
        isinstance(face_record, dict)
        and isinstance(face_record.get("box"), (list, tuple))
        and len(face_record["box"]) == 4
    )
    if isinstance(eff_native, (list, tuple)) and len(eff_native) == 2:
        nw, nh = int(eff_native[0]), int(eff_native[1])
        min_req = MIN_NATIVE_WIDTH_PX if has_face_box else MIN_PADDED_CROP_SIDE_PX
        if min(nw, nh) <= min_req:
            bypass["skip_reason"] = "tiny_native_crop"
            bypass["native_min_side_px"] = int(min(nw, nh))
            return bypass
    if has_face_box:
        fb_w = int(face_record["box"][2])
        fb_h = int(face_record["box"][3])
        if min(fb_w, fb_h) <= MIN_NATIVE_WIDTH_PX:
            bypass["skip_reason"] = "tiny_native_face_box"
            bypass["native_face_width_px"] = fb_w
            return bypass

    blur_val = (
        float(blur_variance)
        if isinstance(blur_variance, (int, float))
        and not isinstance(blur_variance, bool)
        and math.isfinite(float(blur_variance))
        else None
    )

    # Pre-Step-3 Gate 2: Reject extreme blur upfront (< 1.5 px^2) where landmarks are noisy.
    if blur_val is not None and blur_val < EXTREME_BLUR_VARIANCE:
        bypass["skip_reason"] = "extreme_blur_unreliable_landmarks"
        bypass["blur_variance"] = round(blur_val, 3)
        return bypass

    pts: np.ndarray | None = None
    conf = 0.0
    source_tag = "none"

    if not already_roll_rotated:
        mapped = _map_record_landmarks_to_256(face_record, selected_rectangle, geometry)
        if mapped is not None:
            pts, conf = mapped
            source_tag = "step1_record"

    if pts is None:
        det = _detect_landmarks_256_lazy(rgb256)
        if det is not None:
            pts, conf, source_tag = det

    # Bounded detection-only blur rescue when primary detection fails or has implausible roll/reproj on blurry crops.
    est_blur = blur_val if blur_val is not None else _canvas_blur_variance(rgb256, observed)
    is_blurry_crop = est_blur < 35.0
    if pts is None and is_blurry_crop:
        rescue = _detect_landmarks_blur_rescue_256(rgb256)
        if rescue is not None:
            pts, conf, source_tag = rescue
    elif pts is not None and is_blurry_crop and source_tag != "step1_record":
        mat_check = _umeyama_similarity(pts, _FFHQ_5PT_256)
        reproj_check = 999.0
        if mat_check is not None:
            proj_c = (np.hstack([pts, np.ones((5, 1), dtype=np.float32)]) @ mat_check.T).astype(np.float32)
            reproj_check = float(np.linalg.norm(proj_c - _FFHQ_5PT_256, axis=1).mean())
        if reproj_check >= 11.5:
            rescue = _detect_landmarks_blur_rescue_256(rgb256)
            if rescue is not None:
                r_pts, r_conf, r_tag = rescue
                r_prop_ok, _ = _validate_landmark_proportions(r_pts)
                r_mat = _umeyama_similarity(r_pts, _FFHQ_5PT_256) if r_prop_ok else None
                if r_mat is not None:
                    r_proj = (np.hstack([r_pts, np.ones((5, 1), dtype=np.float32)]) @ r_mat.T).astype(np.float32)
                    r_reproj = float(np.linalg.norm(r_proj - _FFHQ_5PT_256, axis=1).mean())
                    if r_reproj < reproj_check:
                        pts, conf, source_tag = r_pts, r_conf, r_tag

    if pts is None:
        bypass["skip_reason"] = "no_confident_landmarks"
        return bypass

    # Require at least 4 of 5 landmarks inside the observed support region.
    inside = 0
    for idx in range(5):
        px = int(round(float(pts[idx, 0])))
        py = int(round(float(pts[idx, 1])))
        if 0 <= px < 256 and 0 <= py < 256 and bool(observed[py, px]):
            inside += 1
    if inside < 4:
        bypass["confidence"] = round(conf, 4)
        bypass["source"] = source_tag
        bypass["skip_reason"] = "landmarks_outside_observed"
        return bypass

    # Pre-Step-3 Gate 3: Human facial proportion sanity gate.
    prop_ok, prop_reason = _validate_landmark_proportions(pts)
    yaw_proxy = _compute_yaw_proxy(pts)
    eye_roll_deg = float(np.degrees(np.arctan2(float(pts[1, 1] - pts[0, 1]), float(pts[1, 0] - pts[0, 0]))))

    if not prop_ok:
        bypass.update(
            confidence=round(conf, 4),
            source=source_tag,
            yaw_proxy=round(yaw_proxy, 3),
            roll_deg=round(eye_roll_deg, 2),
            skip_reason=prop_reason or "invalid_landmark_proportions",
        )
        return bypass

    mat = _umeyama_similarity(pts, _FFHQ_5PT_256)
    if mat is None:
        bypass.update(confidence=round(conf, 4), source=source_tag, skip_reason="umeyama_failed")
        return bypass

    scale = float(np.hypot(float(mat[0, 0]), float(mat[0, 1])))
    roll_deg = float(np.degrees(np.arctan2(float(mat[1, 0]), float(mat[0, 0]))))
    ones = np.ones((5, 1), dtype=np.float32)
    proj = (np.hstack([pts, ones]) @ mat.T).astype(np.float32)
    reproj_err = float(np.linalg.norm(proj - _FFHQ_5PT_256, axis=1).mean())
    offset_px = float(np.linalg.norm(pts.mean(axis=0) - _FFHQ_5PT_256.mean(axis=0)))

    info: dict[str, Any] = {
        "applied": False,
        "route": "unaligned_fallback",
        "roll_deg": round(roll_deg, 2),
        "scale": round(scale, 4),
        "offset_px": round(offset_px, 2),
        "reproj_err_px": round(reproj_err, 2),
        "yaw_proxy": round(yaw_proxy, 3),
        "confidence": round(conf, 4),
        "source": source_tag,
    }
    blur_src = original_rgb256 if (original_rgb256 is not None and original_rgb256.shape == (256, 256, 3)) else rgb256
    roi_blur = _landmark_roi_blur_variance(blur_src, pts, observed)
    eff_blur = blur_val
    if roi_blur is not None:
        info["face_roi_blur_variance"] = round(roi_blur, 3)
        eff_blur = min(blur_val, roi_blur) if blur_val is not None else roi_blur
    if blur_val is not None:
        info["blur_variance"] = round(blur_val, 3)

    # Re-check extreme blur strictly on the facial landmark ROI (catches blurry faces framed
    # by sharp borders/OSD timestamps that inflate whole-crop blur_variance).
    if eff_blur is not None and eff_blur < EXTREME_BLUR_VARIANCE:
        info["skip_reason"] = "extreme_blur_unreliable_landmarks"
        return info

    # Pre-Step-3 Gate 4: Marginal blur (1.5 .. 4.5 px^2) -> downgrade to center-preserving roll-only
    # eye leveling (no zoom/translation shift) to prevent stretching or double-face warp seams.
    if eff_blur is not None and eff_blur < MARGINAL_BLUR_VARIANCE:
        if already_roll_rotated or abs(eye_roll_deg) < MIN_ROLL_ONLY_DEG:
            info["skip_reason"] = "marginal_blur_upright"
            return info
        if abs(eye_roll_deg) > MAX_ROLL_ONLY_DEG or conf < 0.65:
            info["skip_reason"] = "marginal_blur_low_confidence_or_steep_roll"
            return info
        ys, xs = np.nonzero(observed)
        pivot = (float(xs.mean()), float(ys.mean())) if xs.size >= 16 else (128.0, 128.0)
        roll_mat = _roll_only_matrix_256(eye_roll_deg, pivot=pivot)
        info.update(
            applied=True,
            route="roll_only",
            roll_deg=round(eye_roll_deg, 2),
            scale=1.0,
            offset_px=0.0,
            matrix=roll_mat,
        )
        return info

    # Pre-Step-3 Gate 5: Tight similarity safety bounds for full 5-pt alignment.
    if (
        abs(roll_deg) > MAX_ROLL_DEG
        or not (SCALE_BOUNDS[0] <= scale <= SCALE_BOUNDS[1])
        or offset_px > MAX_OFFSET_PX
        or reproj_err >= MAX_REPROJ_ERR_PX
    ):
        info["skip_reason"] = "out_of_safety_bounds"
        return info

    # Canonical bypass: zero warp on already-canonical faces.
    if abs(roll_deg) < 2.5 and offset_px <= 5.0 and abs(scale - 1.0) <= 0.05:
        info["skip_reason"] = "already_canonical"
        return info

    # Ensure full 5-pt inverse warp will not carve an exposed cutout seam across the face core.
    core_cov = _valid_core_coverage(mat, observed)
    info["valid_core_coverage"] = round(core_cov, 4)
    if core_cov < 0.88:
        info["skip_reason"] = "insufficient_warped_core_coverage"
        return info

    info["applied"] = True
    info["route"] = "aligned_5pt"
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

    Erodes the warped-support edge by 2 px before applying a smooth 20 px cosine/smoothstep
    feather strictly inside valid warped support, preventing BORDER_REPLICATE streaks or hard
    cutout seams across hair/forehead while keeping pixels outside ``observed`` bit-exact.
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
    # Only feather along borders where valid actually drops below 0.98 inside the 256 canvas;
    # keep full weight (1.0) along image edges that remain completely inside valid support.
    inside_bin = (valid >= 0.98).astype(np.uint8)
    has_interior_cut = bool(np.any((~inside_bin.astype(bool)) & observed))
    if has_interior_cut:
        eroded = cv2.erode(inside_bin, np.ones((5, 5), np.uint8), iterations=1)
        # Pad with 1s on outer frame edges that were already valid so distanceTransform only
        # measures distance from true interior warp-cutout boundaries (not canvas borders).
        padded = np.pad(eroded, ((1, 1), (1, 1)), mode="edge")
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float32)
        alpha = np.clip(dist / np.float32(20.0), 0.0, 1.0)
        alpha = alpha * alpha * (np.float32(3.0) - np.float32(2.0) * alpha)
    else:
        alpha = np.ones((256, 256), dtype=np.float32)

    orig_f = orig_canvas_u8.astype(np.float32) / np.float32(255.0)
    blended = orig_f * (np.float32(1.0) - alpha[..., None]) + unwarped * alpha[..., None]

    raw = np.clip(blended, 0.0, 1.0).astype(np.float32)
    raw[~observed] = orig_f[~observed]
    pixels = np.floor(raw * np.float32(255.0)).astype(np.uint8)
    pixels[~observed] = orig_canvas_u8[~observed]
    return raw, pixels


def verify_aligned_restoration_consistency(
    restored_u8: np.ndarray,
    prepared_u8: np.ndarray,
    observed: np.ndarray,
    *,
    pre_confidence: float = 0.0,
) -> dict[str, Any]:
    """Lightweight CPU post-alignment consistency check (~10-15 ms).

    Flags rare catastrophic alignment collapses (severe structural mismatch or face-detector
    collapse on a previously high-confidence face) so the caller can fall back to unaligned V3.4.
    """
    if (
        restored_u8 is None
        or prepared_u8 is None
        or restored_u8.shape != (256, 256, 3)
        or prepared_u8.shape != (256, 256, 3)
        or observed is None
        or not np.any(observed)
    ):
        return {"ok": True, "reason": "skipped_invalid_input"}

    def _luma(arr: np.ndarray) -> np.ndarray:
        a = arr.astype(np.float32)
        return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114

    y_ref = cv2.resize(_luma(prepared_u8), (32, 32), interpolation=cv2.INTER_AREA)
    y_out = cv2.resize(_luma(restored_u8), (32, 32), interpolation=cv2.INTER_AREA)
    obs_32 = cv2.resize(observed.astype(np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST) > 0
    if int(obs_32.sum()) < 32:
        return {"ok": True, "reason": "too_few_observed_pixels"}

    r_vec = y_ref[obs_32] - float(y_ref[obs_32].mean())
    o_vec = y_out[obs_32] - float(y_out[obs_32].mean())
    denom = float(np.linalg.norm(r_vec)) * float(np.linalg.norm(o_vec))
    struct_corr = float(np.dot(r_vec, o_vec) / denom) if denom > 1e-4 else 1.0

    post_conf: float | None = None
    if pre_confidence >= 0.72:
        det = _detect_landmarks_256_lazy(restored_u8, min_confidence=0.05)
        post_conf = float(det[1]) if det is not None else 0.0

    ok = True
    reason = "consistent"
    if struct_corr < 0.52:
        ok = False
        reason = "structural_correlation_collapse"
    elif pre_confidence >= 0.72 and post_conf is not None and post_conf < 0.25 and struct_corr < 0.78:
        ok = False
        reason = "post_alignment_face_detector_collapse"

    out: dict[str, Any] = {
        "ok": ok,
        "reason": reason,
        "structural_corr": round(struct_corr, 4),
    }
    if post_conf is not None:
        out["post_face_confidence"] = round(post_conf, 4)
    return out
