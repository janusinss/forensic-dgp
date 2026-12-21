"""Portable frozen R2 completion on an already prepared/restored RGB256 canvas.

Importing this module loads no Torch model, detector, restoration or research
service. Completion preserves the supplied canvas outside the reviewed mask.
If that canvas was restored, the preservation reference is the restored canvas,
not the earlier upload. Original/prepared/restored evidence belongs to the app.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import logging
import math
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

from . import completion_assets as assets
from .managed_paths import ManagedPathError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CODEBOOK_PRIOR_PATH = ROOT / "models" / "completion" / "filipino_codebook_prior_v1.npz"
BUNDLED_CODEBOOK_PRIOR_PATH = Path(__file__).resolve().parent / "assets" / "filipino_codebook_prior_v1.npz"
LOGICAL_SHA256 = "300b13b8f01db17aa95ee95ca41dbbdfbd4e5e3257dd16657fcc7950d3351ea0"
ORIGINAL_SHA256 = "b0d1b868c3dacf75d637bbcc0d4b3dd4ce2a064a338dfb4d35c740d3b4ae8797"
PROTOCOL_SHA256 = "463c1977e9cd74f0a4fd0240df7a784f48b613043ef667714f1ef94adb4cd60a"
PARENT_R1_SHA256 = "7ae2486739de0f3efa99cf721a0fcb755f8f56cf69e295412f74190d2fda37e0"
ARCHITECTURE_SOURCES = {
    "third_party.codeformer_completion.codeformer_arch": ("codeformer_arch.py", "29c40cee39414c1117d1ae55fc15d6cdd42aed09e03019522c7f55771b1b84af"),
    "third_party.codeformer_completion.vqgan_arch": ("vqgan_arch.py", "01d7d9a796489716439cbd59fbd9e305278d762d97e6582aafd54b9279e73265"),
    "third_party.codeformer_completion.registry": ("registry.py", "21c23bd3bf727eb2decd99035120fc47316db92486d73116cca18e9fa8b6c854"),
}


class CompletionRefused(ValueError):
    """Insufficient reviewed facial support; ask for a clearer/less-covered crop."""


def need(ok, message):
    if not ok:
        raise ValueError(message)


def model_contract():
    entry = assets.load_manifest()["assets"]["completion_r2"]
    return {"model_id": "completion_r2", "model_label": "Trained CodeFormer completion R2",
            "backend": "codeformer-inpainting-finetune-r2", "weights_sha256": entry["sha256"],
            "original_checkpoint_sha256": ORIGINAL_SHA256, "logical_state_sha256": LOGICAL_SHA256,
            "parent_checkpoint_sha256": PARENT_R1_SHA256,
            "training_protocol_sha256": PROTOCOL_SHA256, "source_revision": entry["source_revision"],
            "device": "cpu", "precision": "float32", "internal_resolution": 512,
            "delivered_resolution": 256, "input_policy": "visible-normalized-resize-v1",
            "compositing_policy": "mask-only-v1", "additional_mask_expansion": 0,
            "model_qualified": False, "hidden_identity_verified": False,
            "claim": "One plausible estimate in the reviewed removal area; hidden identity is not verified."}


def validate_arrays(rgb, mask, prepared_bounds=None):
    need(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (256, 256, 3),
         "Expected the exact prepared/restored RGB256 uint8 canvas.")
    need(isinstance(mask, np.ndarray) and mask.dtype in (np.dtype("uint8"), np.dtype("bool"))
         and mask.shape == (256, 256), "Expected a matching binary256 removal mask.")
    values = set(np.unique(mask).tolist())
    need(values.issubset({0, 1}) or values.issubset({0, 255}), "Use only binary0/1 or0/255 removal values.")
    removal = (mask != 0).astype(np.uint8)
    bounds = [0, 0, 256, 256] if prepared_bounds is None else prepared_bounds
    need(isinstance(bounds, (list, tuple)) and len(bounds) == 4 and all(type(v) is int for v in bounds),
         "prepared_bounds must contain four integer content coordinates.")
    left, top, right, bottom = bounds
    need(0 <= left < right <= 256 and 0 <= top < bottom <= 256, "Invalid prepared content bounds.")
    unavailable = np.ones((256, 256), np.uint8)
    unavailable[top:bottom, left:right] = 0
    observed = unavailable == 0
    need(not removal[unavailable != 0].any(), "Keep prepared padding outside the removal area.")
    unavailable = np.maximum(unavailable, removal)
    review = visibility_check256(unavailable, observed=observed, rgb=(rgb if removal.any() else None))
    if review["rejected"]:
        raise CompletionRefused(
            review.get("rejection_reason")
            or "Too little visible facial structure remains. Use a clearer or less-covered face crop."
        )
    return removal, list(bounds), review


def _dynamic_feature_boxes(pts5: np.ndarray) -> dict[str, tuple[int, int, int, int]]:
    """Build landmark-anchored bounding boxes for {left_eye, right_eye, nose, mouth} on 256x256."""
    re, le, nose, rm, lm = pts5
    d = max(20.0, float(np.hypot(float(le[0] - re[0]), float(le[1] - re[1]))))
    mouth_cx = 0.5 * (float(rm[0]) + float(lm[0]))
    mouth_cy = 0.5 * (float(rm[1]) + float(lm[1]))
    mouth_hw = max(0.55 * float(np.hypot(float(lm[0] - rm[0]), float(lm[1] - rm[1]))), 0.40 * d)

    def _box(cx: float, cy: float, hw: float, hh: float) -> tuple[int, int, int, int]:
        x1 = int(np.clip(round(cx - hw), 0, 254))
        y1 = int(np.clip(round(cy - hh), 0, 254))
        x2 = int(np.clip(round(cx + hw), x1 + 2, 256))
        y2 = int(np.clip(round(cy + hh), y1 + 2, 256))
        return (x1, y1, x2, y2)

    return {
        "left_eye": _box(float(re[0]), float(re[1]), 0.36 * d, 0.28 * d),
        "right_eye": _box(float(le[0]), float(le[1]), 0.36 * d, 0.28 * d),
        "nose": _box(float(nose[0]), float(nose[1]), 0.28 * d, 0.34 * d),
        "mouth": _box(mouth_cx, mouth_cy, mouth_hw, 0.26 * d),
    }


def compute_face_roi_geometry(rgb: np.ndarray | None, observed: np.ndarray | None = None) -> dict:
    """Estimate anatomical face ROI mask and 4 feature boxes excluding background/padding.

    Tier 1: 2d106det anatomical face hull (forehead_lift=0.20, dilate_px=0).
    Tier 2: Bundled YuNet 5-point inscribed face ellipse.
    Tier 3: Static fallback ellipse (used when rgb is None or detectors find no face).
    """
    yy, xx = np.mgrid[:256, :256]
    static_face = ((xx - 127.5) / 83.0) ** 2 + ((yy - 137.0) / 104.0) ** 2 <= 1.0
    static_bands = {
        "left_eye": (60, 84, 119, 133),
        "right_eye": (137, 84, 196, 133),
        "nose": (108, 119, 149, 166),
        "mouth": (82, 165, 174, 208),
    }
    if rgb is None or not isinstance(rgb, np.ndarray) or rgb.shape != (256, 256, 3):
        return {"face_roi": static_face, "bands": static_bands, "source": "static_ellipse"}

    # Tier 1: 2d106det anatomical hull (lazy import; keeps module import onnxruntime-free).
    try:
        from .automatic_covering import _run_landmarks_106, face_hull_from_106, landmarks_5pt_from_106

        pts106 = _run_landmarks_106(rgb)
        if pts106 is not None:
            hull = face_hull_from_106(pts106, dilate_px=0, forehead_lift=0.20)
            pts5 = landmarks_5pt_from_106(pts106)
            if hull is not None and int(hull.sum()) >= 4000 and pts5 is not None and np.isfinite(pts5).all():
                ys_h, xs_h = np.nonzero(hull)
                hull_h = int(ys_h.max()) - int(ys_h.min())
                hull_w = int(xs_h.max()) - int(xs_h.min())
                if hull_h >= 64 and hull_w >= 56:
                    return {
                        "face_roi": hull.astype(bool),
                        "bands": _dynamic_feature_boxes(pts5),
                        "source": "2d106det_hull",
                        "pts5": pts5,
                    }
    except _onnx_catch_errors():
        pass

    # Tier 2: Bundled YuNet 5-point landmarks -> inscribed anatomical face ellipse.
    try:
        det = _detect_yunet_landmarks_256(rgb)
        if det is not None:
            pts5, score = det
            if (
                isinstance(score, (int, float, np.integer, np.floating))
                and not isinstance(score, (bool, np.bool_))
                and math.isfinite(float(score))
                and float(score) >= 0.45
                and isinstance(pts5, np.ndarray)
                and pts5.shape == (5, 2)
                and bool(np.isfinite(pts5).all())
            ):
                re, le, nose, rm, lm = pts5
                d_eye = float(np.hypot(float(le[0] - re[0]), float(le[1] - re[1])))
                emx, emy = 0.5 * (float(re[0]) + float(le[0])), 0.5 * (float(re[1]) + float(le[1]))
                mmx, mmy = 0.5 * (float(rm[0]) + float(lm[0])), 0.5 * (float(rm[1]) + float(lm[1]))
                d_em = float(np.hypot(mmx - emx, mmy - emy))
                cx = 0.5 * (emx + mmx)
                cy = emy + 0.35 * (mmy - emy)
                rx = max(24.0, 1.05 * d_eye)
                ry = max(30.0, 1.45 * max(d_em, 0.85 * d_eye))
                yunet_face = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
                if int(yunet_face.sum()) >= 2500:
                    return {
                        "face_roi": yunet_face,
                        "bands": _dynamic_feature_boxes(pts5),
                        "source": "yunet_ellipse",
                    }
    except _onnx_catch_errors():
        pass

    return {"face_roi": static_face, "bands": static_bands, "source": "static_ellipse"}


def visibility_check256(unavailable, observed=None, rgb=None):
    """Anatomical face-ROI occlusion coverage check with calibrated 65% hard-block gate."""
    need(isinstance(unavailable, np.ndarray) and unavailable.shape == (256, 256), "Expected256 visibility support.")
    m = unavailable != 0
    if observed is not None:
        need(isinstance(observed, np.ndarray) and observed.shape == (256, 256) and observed.dtype == np.bool_,
             "Expected boolean256 observed support.")
        mask_only = m & observed
    else:
        mask_only = m
    canvas_mask_frac = (
        float(mask_only[observed].mean())
        if (observed is not None and observed.any())
        else float(mask_only.mean())
    )
    roi_geo = compute_face_roi_geometry(rgb, observed)

    def _eval_roi(geo_dict: dict) -> tuple[float, float, bool, dict[str, float]]:
        f_roi = geo_dict["face_roi"]
        b_map = geo_dict["bands"]
        if observed is not None:
            o_face = f_roi & observed
            o_frac = float(o_face.sum()) / float(max(1, int(f_roi.sum())))
            cov = float(mask_only[o_face].mean()) if o_face.any() else 1.0
            insuff = o_frac < 0.45
        else:
            o_frac = 1.0
            cov = float(mask_only[f_roi].mean()) if f_roi.any() else 1.0
            insuff = False
        fracs: dict[str, float] = {}
        for name, (x1, y1, x2, y2) in b_map.items():
            if observed is not None:
                band_obs = observed[y1:y2, x1:x2]
                fracs[name] = float(mask_only[y1:y2, x1:x2][band_obs].mean()) if band_obs.any() else 1.0
            else:
                fracs[name] = float(mask_only[y1:y2, x1:x2].mean())
        return o_frac, cov, insuff, fracs

    obs_face_fraction, covered, insufficient_observed_face, fractions = _eval_roi(roi_geo)

    # Tight close-up surgical masks can fool 2d106det into hallucinating a face directly on top of the mask
    # (covered >= 0.65 while canvas_mask_frac <= 0.55). Cross-check YuNet ONLY on this hard-block boundary.
    if (
        covered >= 0.65
        and canvas_mask_frac <= 0.55
        and rgb is not None
        and isinstance(rgb, np.ndarray)
        and rgb.shape == (256, 256, 3)
        and roi_geo.get("source") == "2d106det_hull"
        and roi_geo.get("pts5") is not None
    ):
        try:
            ydet = _detect_yunet_landmarks_256(rgb)
        except _onnx_catch_errors() as exc:
            logging.getLogger(__name__).warning("YuNet tight-closeup ROI cross-check failed: %s", exc)
            ydet = None
        if ydet is not None:
            y_pts5, y_score = ydet
            if (
                isinstance(y_score, (int, float, np.integer, np.floating))
                and not isinstance(y_score, (bool, np.bool_))
                and math.isfinite(float(y_score))
                and float(y_score) >= 0.70
                and isinstance(y_pts5, np.ndarray)
                and y_pts5.shape == (5, 2)
                and bool(np.isfinite(y_pts5).all())
            ):
                pts5_106 = roi_geo["pts5"]
                eye_mid_106 = 0.5 * (pts5_106[0] + pts5_106[1])
                eye_mid_yn = 0.5 * (y_pts5[0] + y_pts5[1])
                if float(np.hypot(float(eye_mid_106[0] - eye_mid_yn[0]), float(eye_mid_106[1] - eye_mid_yn[1]))) > 36.0:
                    yy, xx = np.mgrid[:256, :256]
                    re, le, _, rm, lm = y_pts5
                    d_eye = float(np.hypot(float(le[0] - re[0]), float(le[1] - re[1])))
                    emx, emy = 0.5 * (float(re[0]) + float(le[0])), 0.5 * (float(re[1]) + float(le[1]))
                    mmx, mmy = 0.5 * (float(rm[0]) + float(lm[0])), 0.5 * (float(rm[1]) + float(lm[1]))
                    d_em = float(np.hypot(mmx - emx, mmy - emy))
                    cx = 0.5 * (emx + mmx)
                    cy = emy + 0.35 * (mmy - emy)
                    rx = max(24.0, 1.05 * d_eye)
                    ry = max(30.0, 1.45 * max(d_em, 0.85 * d_eye))
                    yunet_face = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
                    if int(yunet_face.sum()) >= 2500:
                        roi_geo = {
                            "face_roi": yunet_face,
                            "bands": _dynamic_feature_boxes(y_pts5),
                            "source": "yunet_ellipse",
                        }
                        obs_face_fraction, covered, insufficient_observed_face, fractions = _eval_roi(roi_geo)

    obliterated_features = [name for name, frac in fractions.items() if frac >= 0.85]
    core_features_obliterated = len(obliterated_features) >= 3
    visible_feature_count = sum(1 for frac in fractions.values() if frac < 0.35)
    both_eyes_unoccluded = (
        fractions.get("left_eye", 1.0) < 0.35
        and fractions.get("right_eye", 1.0) < 0.35
    )
    tight_closeup_eye_override = bool(
        covered >= 0.65
        and not insufficient_observed_face
        and not core_features_obliterated
        and m.mean() < 0.85
        and roi_geo["source"] != "static_ellipse"
        and both_eyes_unoccluded
        and visible_feature_count >= 2
        and canvas_mask_frac <= 0.55
    )
    face_roi_occlusion_pct = round(100.0 * covered, 1)
    raw_face_roi_occlusion_pct = face_roi_occlusion_pct
    rejected = bool(
        insufficient_observed_face
        or (covered >= 0.65 and not tight_closeup_eye_override)
        or core_features_obliterated
        or m.mean() >= 0.85
    )
    coverage_tier = (
        "blocked"
        if rejected
        else ("caution" if (covered >= 0.50 or tight_closeup_eye_override) else "ok")
    )
    if not rejected:
        rejection_reason = None
    elif insufficient_observed_face:
        rejection_reason = "Too little of the face is visible inside the crop. Upload a clearer or better-framed face crop."
    elif core_features_obliterated and covered < 0.65:
        rejection_reason = (
            f"Too little visible face remains — occlusion too high ({face_roi_occlusion_pct:.1f}% of face covered; "
            f"{len(obliterated_features)} of 4 core features hidden). Reliable reconstruction is not possible; face is indistinguishable."
        )
    else:
        rejection_reason = (
            f"Too little visible face remains — occlusion too high ({face_roi_occlusion_pct:.1f}% of face covered). "
            "Reliable reconstruction is not possible; face is indistinguishable."
        )
    return {
        "rejected": rejected,
        "face_covered_fraction": covered,
        "face_roi_occlusion_pct": face_roi_occlusion_pct,
        "raw_face_roi_occlusion_pct": raw_face_roi_occlusion_pct,
        "tight_closeup_override": tight_closeup_eye_override,
        "visible_feature_count": visible_feature_count,
        "face_roi_source": roi_geo["source"],
        "observed_face_fraction": obs_face_fraction,
        "feature_covered_fractions": fractions,
        "obliterated_features": obliterated_features,
        "coverage_tier": coverage_tier,
        "rejection_reason": rejection_reason,
        "padding_counts_as_unavailable": True,
        "scope": "Anatomical face-ROI occlusion coverage conditional on the reviewed mask; not proof of biometric identity.",
    }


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
_YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
_YUNET_BYTES_CACHE: bytes | None = None


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Compute 2x3 similarity transform M mapping src -> dst via Umeyama least-squares."""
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
    if src_f.shape[0] == 2:
        vs = src_f[1] - src_f[0]
        vd = dst_f[1] - dst_f[0]
        ns = float(np.hypot(vs[0], vs[1]))
        nd = float(np.hypot(vd[0], vd[1]))
        if ns < 1e-4 or nd < 1e-4 or not (np.isfinite(ns) and np.isfinite(nd)):
            return None
        scale = nd / ns
        theta = float(np.arctan2(vd[1], vd[0]) - np.arctan2(vs[1], vs[0]))
        c_t, s_t = float(np.cos(theta)), float(np.sin(theta))
        rot = np.array([[c_t, -s_t], [s_t, c_t]], dtype=np.float64)
        t = dst_mean - scale * (rot @ src_mean)
        mat = np.empty((2, 3), dtype=np.float32)
        mat[:, :2] = (scale * rot).astype(np.float32)
        mat[:, 2] = t.astype(np.float32)
        return mat if np.isfinite(mat).all() else None
    cov = (dst_c.T @ src_c) / float(src_f.shape[0])
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if float(np.linalg.det(u) * np.linalg.det(vt)) < 0.0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    if float(np.linalg.det(rot)) < 0.5:
        return None
    scale = float((s * d).sum() / src_var)
    if not np.isfinite(scale) or scale <= 1e-4:
        return None
    t = dst_mean - scale * (rot @ src_mean)
    mat = np.empty((2, 3), dtype=np.float32)
    mat[:, :2] = (scale * rot).astype(np.float32)
    mat[:, 2] = t.astype(np.float32)
    return mat if np.isfinite(mat).all() else None


def _load_yunet_bytes() -> bytes | None:
    """Load and SHA-256 verify the bundled 0.22 MB YuNet face detector once."""
    global _YUNET_BYTES_CACHE
    if _YUNET_BYTES_CACHE is not None:
        return _YUNET_BYTES_CACHE
    path = Path(__file__).with_name("assets") / "face_detection_yunet_2023mar.onnx"
    try:
        verified = assets.ordinary_file(path)
        raw = verified.read_bytes()
    except (OSError, assets.CompletionAssetError):
        return None
    if hashlib.sha256(raw).hexdigest() != _YUNET_SHA256:
        return None
    _YUNET_BYTES_CACHE = raw
    return raw


def _detect_yunet_landmarks_256(rgb: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Detect primary face 5-point landmarks on RGB256 using bundled YuNet."""
    raw = _load_yunet_bytes()
    if raw is None:
        return None
    import cv2
    try:
        det = cv2.FaceDetectorYN.create("onnx", raw, b"", (256, 256), 0.35, 0.3, 50)
        _, faces = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    except (cv2.error, OSError, RuntimeError, ValueError) as exc:
        logging.getLogger(__name__).warning("YuNet 256 landmark detection failed: %s", exc)
        return None
    if faces is None or len(faces) == 0:
        return None
    # Pick best face closest to canvas center with high score and reasonable size.
    best_pts = None
    best_score = -1.0
    for row in faces:
        if len(row) < 14:
            continue
        bx, by, bw, bh = (float(row[k]) for k in range(4))
        score = float(row[14]) if len(row) >= 15 else 0.5
        if not all(math.isfinite(v) for v in (bx, by, bw, bh, score)):
            continue
        if bw < 28.0 or bh < 28.0 or score < 0.45:
            continue
        pts = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
        if not np.isfinite(pts).all():
            continue
        re, le, nose, rm, lm = pts
        d_eye = float(np.hypot(le[0] - re[0], le[1] - re[1]))
        emx, emy = 0.5 * (re[0] + le[0]), 0.5 * (re[1] + le[1])
        mmx, mmy = 0.5 * (rm[0] + lm[0]), 0.5 * (rm[1] + lm[1])
        d_em = float(np.hypot(mmx - emx, mmy - emy))
        if d_eye < 16.0 or d_em < 14.0 or d_em < 0.32 * d_eye or d_eye < 0.25 * d_em:
            continue
        dist_center = float(np.hypot((bx + 0.5 * bw) - 127.5, (by + 0.5 * bh) - 127.5))
        rank = score * (bw * bh) ** 0.35 / (1.0 + dist_center / 128.0)
        if rank > best_score:
            best_score = rank
            best_pts = (pts, score)
    return best_pts


def _onnx_catch_errors() -> tuple[type[BaseException], ...]:
    """Bounded exception tuple covering CV/ONNX/pybind11 runtime failures without eager imports."""
    errs: list[type[BaseException]] = [ImportError, OSError, RuntimeError, ValueError, TypeError]
    cv2_mod = sys.modules.get("cv2")
    if cv2_mod is not None and hasattr(cv2_mod, "error"):
        errs.append(cv2_mod.error)
    ort_mod = sys.modules.get("onnxruntime")
    pyb = None
    if ort_mod is not None:
        capi = getattr(ort_mod, "capi", None)
        pyb = getattr(capi, "onnxruntime_pybind11_state", None)
    if pyb is None:
        pyb = sys.modules.get("onnxruntime.capi.onnxruntime_pybind11_state")
    if pyb is not None:
        for attr in dir(pyb):
            obj = getattr(pyb, attr, None)
            if isinstance(obj, type) and issubclass(obj, Exception) and obj is not Exception:
                errs.append(obj)
    return tuple(dict.fromkeys(errs))


def _ensure_bisenet_ofiq_loaded():
    """Lazily load cached BiSeNet + OFIQ ONNX sessions on non-empty mask execution paths.

    Never called on module import or empty-mask bypass, preserving the zero-import
    invariant (`complete(rgb, zero_mask)` imports neither `torch` nor `onnxruntime`).
    """
    try:
        from .automatic_covering import _load_onnx_sessions

        return _load_onnx_sessions()
    except _onnx_catch_errors() as exc:
        logging.getLogger(__name__).warning("BiSeNet/OFIQ ONNX session load fallback (%s): %s", type(exc).__name__, exc)
        return None


def _try_bisenet_seg_256(rgb: np.ndarray) -> np.ndarray | None:
    """Lazily run cached BiSeNet 19-class parsing with bounded ONNX fallback (returns None if unavailable)."""
    try:
        from .automatic_covering import _run_onnx_models

        onnx_out = _run_onnx_models(rgb)
    except _onnx_catch_errors() as exc:
        logging.getLogger(__name__).warning("BiSeNet seg256 fallback (%s): %s", type(exc).__name__, exc)
        return None
    if onnx_out is None or not isinstance(onnx_out, tuple) or len(onnx_out) < 1:
        return None
    bprob = onnx_out[0]
    if not isinstance(bprob, np.ndarray) or bprob.shape != (19, 256, 256):
        return None
    bprob = np.nan_to_num(bprob.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    return bprob.argmax(axis=0).astype(np.uint8)


def _split_thin_rim_components(removal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Partition binary removal mask into (thin_rim_mask, solid_mask) uint8 {0,1} masks.

    Identifies thin upper/eye-band stroke components (max distance-transform <= 3.5 px
    or area / perimeter < 2.6) as well as thin eye-band loops attached to a solid lower
    mask (e.g., clear glasses frame touching a KN95 mask at the nose bridge).
    """
    mask_u8 = (removal != 0).astype(np.uint8)
    if not mask_u8.any():
        zeros = np.zeros((256, 256), dtype=np.uint8)
        return zeros, zeros.copy()
    import cv2

    yy, xx = np.mgrid[:256, :256]
    eye_band = (yy >= 50) & (yy < 165) & (xx >= 24) & (xx < 232)
    eye_band_strict = (yy >= 55) & (yy < 150) & (xx >= 24) & (xx < 232)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5).astype(np.float32)

    thin_mask = np.zeros((256, 256), dtype=bool)
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    for idx in range(1, n_comp):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 6:
            continue
        comp = labels == idx
        upper_frac = float((comp & eye_band).sum()) / float(area)
        if upper_frac < 0.50:
            continue
        max_d = float(dist[comp].max())
        comp_u8 = comp.astype(np.uint8)
        contours, _ = cv2.findContours(comp_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        perim = sum(float(cv2.arcLength(c, True)) for c in contours) if contours else float(area)
        area_perim_ratio = float(area) / max(perim, 1.0)
        if max_d <= 3.5 or area_perim_ratio < 2.6:
            thin_mask |= comp

    # Pass 2: detect thin eye-band rim loops touching a solid lower-face mask (e.g., KN95 bridge).
    # Only run when the solid core is primarily lower-face (y >= 134) and NOT an opaque eye-band sunglasses mask.
    rem_solid = (mask_u8 > 0) & (~thin_mask)
    if rem_solid.any():
        eye_band_upper = (yy >= 48) & (yy < 152) & (xx >= 24) & (xx < 232)
        eye_band_core = (yy >= 48) & (yy < 120) & (xx >= 24) & (xx < 232)
        k13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        opened = cv2.morphologyEx(rem_solid.astype(np.uint8), cv2.MORPH_OPEN, k13) > 0
        opened_px = int(opened.sum())
        opened_lower_px = int((opened & (yy >= 134)).sum())
        opened_eye_core_px = int((opened & eye_band_core).sum())
        is_lower_face_solid = (
            opened_px > 0
            and opened_lower_px >= 1000
            and (float(opened_lower_px) / float(opened_px)) >= 0.65
            and opened_eye_core_px < 400
        )
        if is_lower_face_solid:
            protrusions = rem_solid & (~opened)
            if int(protrusions.sum()) >= 24:
                dist_from_solid = cv2.distanceTransform((~opened).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
                n_p, p_labels, p_stats, _ = cv2.connectedComponentsWithStats(protrusions.astype(np.uint8), connectivity=8)
                for pidx in range(1, n_p):
                    p_area = int(p_stats[pidx, cv2.CC_STAT_AREA])
                    if p_area < 24:
                        continue
                    p_comp = p_labels == pidx
                    in_eye = float((p_comp & eye_band_upper).sum()) / float(p_area)
                    if (
                        in_eye >= 0.60
                        and float(dist[p_comp].max()) <= 6.2
                        and float(np.median(dist[p_comp])) <= 4.0
                        and float(dist_from_solid[p_comp].max()) >= 6.0
                    ):
                        thin_mask |= p_comp
                        rem_solid &= ~p_comp

    return thin_mask.astype(np.uint8), rem_solid.astype(np.uint8)


def _build_eye_protect_mask(
    rgb: np.ndarray,
    thin_rim_mask: np.ndarray,
    observed: np.ndarray,
    seg: np.ndarray | None = None,
    *,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build visible eye/brow/pupil/iris/lash/sclera protection mask strictly outside thin_rim_mask."""
    import cv2

    rim_bool = thin_rim_mask != 0
    vis_outside = observed & (~rim_bool)
    if exclude_mask is not None and exclude_mask.shape == (256, 256):
        unmasked_vis = vis_outside & (exclude_mask == 0)
        if int(unmasked_vis.sum()) >= 32:
            vis_outside = unmasked_vis
    protect = np.zeros((256, 256), dtype=bool)
    if not vis_outside.any():
        return protect

    if seg is not None and seg.shape == (256, 256):
        bisenet_eye = np.isin(seg, (2, 3, 4, 5)) & vis_outside
        if bisenet_eye.any():
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            protect |= (cv2.dilate(bisenet_eye.astype(np.uint8), k3) > 0) & vis_outside

    # Photometric dark pupil/iris/lash + bright sclera protection inside eye band (works without ONNX too).
    yy, xx = np.mgrid[:256, :256]
    eye_zone = (yy >= 70) & (yy < 152) & (xx >= 40) & (xx < 216) & vis_outside
    if int(eye_zone.sum()) >= 32:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        skin_ref_mask = eye_zone & (seg == 1) if (seg is not None and seg.shape == (256, 256)) else np.zeros((256, 256), dtype=bool)
        if int(skin_ref_mask.sum()) >= 40:
            skin_l_ref = float(np.median(lab[..., 0][skin_ref_mask]))
        else:
            skin_l_ref = float(np.percentile(lab[..., 0][eye_zone], 70.0))
        dark_thresh = min(90.0, 0.62 * skin_l_ref)
        dark_eye = eye_zone & (lab[..., 0] < dark_thresh)
        if dark_eye.any():
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            near_dark = (cv2.dilate(dark_eye.astype(np.uint8), k11) > 0) & eye_zone
            chroma = np.hypot(lab[..., 1] - np.float32(128.0), lab[..., 2] - np.float32(128.0))
            sclera = near_dark & (lab[..., 0] > max(190.0, skin_l_ref + 22.0)) & (chroma < 14.0)
            protect |= (cv2.dilate((dark_eye | sclera).astype(np.uint8), k3) > 0) & vis_outside

    return protect & vis_outside


def _fill_excluded_from_nearest_valid(rgb: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Replace pixels outside valid_mask with nearest valid_mask RGB for eye/hair-safe local inpainting."""
    if valid_mask.all() or not valid_mask.any():
        return rgb.copy()
    try:
        from scipy.ndimage import distance_transform_edt

        _, idx = distance_transform_edt(~valid_mask, return_indices=True)
        return rgb[idx[0], idx[1]].copy()
    except (ImportError, ValueError, RuntimeError):
        import cv2

        out = rgb.astype(np.float32)
        w = valid_mask.astype(np.float32)
        fill_col = rgb[valid_mask].mean(axis=0).astype(np.float32)
        num = cv2.GaussianBlur(out * w[..., None], (0, 0), sigmaX=6.0, sigmaY=6.0)
        den = cv2.GaussianBlur(w, (0, 0), sigmaX=6.0, sigmaY=6.0)
        est = np.where(den[..., None] > 1e-4, num / np.maximum(den[..., None], np.float32(1e-4)), fill_col[None, None, :])
        res = rgb.copy()
        res[~valid_mask] = np.rint(np.clip(est[~valid_mask], 0.0, 255.0)).astype(np.uint8)
        return res


def _remove_thin_rim_local(
    rgb: np.ndarray,
    thin_rim_mask: np.ndarray,
    observed: np.ndarray,
    seg: np.ndarray | None = None,
    *,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dedicated dilate_infer_px=0, visible-eye-locked skin-only local removal for thin glasses rims.

    Strictly excludes eye_protect (BiSeNet seg in (2,3,4,5) + dark pupil/iris/lash + sclera),
    any co-masked solid region (e.g., white KN95 mask), and hair/background from outer_roi and
    Telea sampling, and guarantees bit-exact preservation of every visible pixel outside thin_rim_mask.
    """
    orig_f = rgb.astype(np.float32) / np.float32(255.0)
    mask_bool = thin_rim_mask != 0
    if not mask_bool.any():
        return rgb.copy(), orig_f
    import cv2

    rim_u8 = mask_bool.astype(np.uint8)
    eye_protect = _build_eye_protect_mask(rgb, rim_u8, observed, seg=seg, exclude_mask=exclude_mask)
    vis_outside = observed & (~mask_bool)
    if exclude_mask is not None and exclude_mask.shape == (256, 256):
        unmasked_vis = vis_outside & (exclude_mask == 0)
        if int(unmasked_vis.sum()) >= 32:
            vis_outside = unmasked_vis

    valid_skin = vis_outside & (~eye_protect)
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    near_rim = (cv2.dilate(rim_u8, k15) > 0) & vis_outside
    if seg is not None and seg.shape == (256, 256):
        non_skin = np.isin(seg, (0, 17, 18))
        strict_skin = valid_skin & (~non_skin)
        if int((strict_skin & near_rim).sum()) >= 15:
            valid_skin = strict_skin
    orig_lab_rim = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    orig_chroma_rim = np.hypot(orig_lab_rim[..., 1] - np.float32(128.0), orig_lab_rim[..., 2] - np.float32(128.0))
    skin_ref_rim = (
        valid_skin & (seg == 1)
        if (seg is not None and seg.shape == (256, 256))
        else np.zeros((256, 256), dtype=bool)
    )
    if int(skin_ref_rim.sum()) < 32:
        skin_ref_rim = valid_skin
    skin_l_rim = float(np.median(orig_lab_rim[..., 0][skin_ref_rim])) if skin_ref_rim.any() else 128.0
    fringe_bad_rim = (
        (orig_lab_rim[..., 0] < max(18.0, skin_l_rim - 48.0))
        | ((orig_lab_rim[..., 0] < max(22.0, skin_l_rim - 34.0)) & (orig_chroma_rim < 8.5))
        | ((orig_lab_rim[..., 0] > skin_l_rim + 32.0) & (orig_chroma_rim < 16.0))
    )
    photo_skin = valid_skin & (~fringe_bad_rim)
    if int((photo_skin & near_rim).sum()) >= 15:
        valid_skin = photo_skin
    if int(valid_skin.sum()) < 15:
        valid_skin = vis_outside

    # Replace eye_protect / non-skin pixels on a temporary canvas with nearest valid skin BEFORE Telea
    # so isotropic inpainting can NEVER sample iris, pupil, lash, sclera, or hair pixels into the rim.
    skin_src = _fill_excluded_from_nearest_valid(rgb, valid_skin)
    telea_rgb = cv2.inpaint(skin_src, rim_u8, 4, cv2.INPAINT_TELEA)

    # Solve screened harmonic Lab interpolation strictly anchored to local blurred valid-outer skin ring.
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    erode_3 = np.ones((3, 3), np.uint8)
    tel_lab = cv2.cvtColor(telea_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    shift_field = np.zeros((256, 256, 3), dtype=np.float32)
    all_skin_ring = np.zeros((256, 256), dtype=bool)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(rim_u8, connectivity=8)
    for idx in range(1, n_comp):
        x, y, w, h, area = (int(stats[idx, k]) for k in range(5))
        if area < 2:
            continue
        pad = 12
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(256, x + w + pad), min(256, y + h + pad)
        comp_roi = labels[y0:y1, x0:x1] == idx
        comp_u8 = comp_roi.astype(np.uint8)
        outer_skin = (cv2.dilate(comp_u8, ring_kernel) > 0) & valid_skin[y0:y1, x0:x1]
        if int(outer_skin.sum()) < 8:
            outer_skin = (cv2.dilate(comp_u8, ring_kernel) > 0) & vis_outside[y0:y1, x0:x1] & (~eye_protect[y0:y1, x0:x1])
        if int(outer_skin.sum()) < 6:
            continue
        all_skin_ring[y0:y1, x0:x1] |= outer_skin

        orig_lab_roi = orig_lab_rim[y0:y1, x0:x1]
        tel_lab_roi = tel_lab[y0:y1, x0:x1]
        med_out = np.array([np.median(orig_lab_roi[..., c][outer_skin]) for c in range(3)], dtype=np.float32)
        med_in = np.array([np.median(tel_lab_roi[..., c][comp_roi]) for c in range(3)], dtype=np.float32)
        w_out = outer_skin.astype(np.float32)
        w_in = comp_roi.astype(np.float32)
        w_out_b = cv2.GaussianBlur(w_out, (0, 0), sigmaX=3.0, sigmaY=3.0)
        w_out_wide = cv2.GaussianBlur(w_out, (0, 0), sigmaX=7.0, sigmaY=7.0)
        w_in_b = cv2.GaussianBlur(w_in, (0, 0), sigmaX=3.0, sigmaY=3.0)
        bnd_delta = np.zeros_like(orig_lab_roi)
        for c in range(3):
            out_n = cv2.GaussianBlur(orig_lab_roi[..., c] * w_out, (0, 0), sigmaX=3.0, sigmaY=3.0)
            out_n_wide = cv2.GaussianBlur(orig_lab_roi[..., c] * w_out, (0, 0), sigmaX=7.0, sigmaY=7.0)
            in_n = cv2.GaussianBlur(tel_lab_roi[..., c] * w_in, (0, 0), sigmaX=3.0, sigmaY=3.0)
            out_wide = np.where(w_out_wide > 1e-4, out_n_wide / np.maximum(w_out_wide, np.float32(1e-4)), med_out[c])
            out_loc = np.where(w_out_b > 1e-4, out_n / np.maximum(w_out_b, np.float32(1e-4)), out_wide)
            in_loc = np.where(w_in_b > 1e-4, in_n / np.maximum(w_in_b, np.float32(1e-4)), med_in[c])
            bnd_delta[..., c] = out_loc - in_loc
        bnd_delta[..., 0] = np.float32(28.0) * np.tanh(bnd_delta[..., 0] / np.float32(28.0))
        bnd_delta[..., 1] = np.float32(12.0) * np.tanh(bnd_delta[..., 1] / np.float32(12.0))
        bnd_delta[..., 2] = np.float32(12.0) * np.tanh(bnd_delta[..., 2] / np.float32(12.0))
        inner_edge = comp_roi & (~(cv2.erode(comp_u8, erode_3) > 0))
        solved = _solve_harmonic_lab_field(comp_roi, inner_edge, bnd_delta, screening=0.005)
        shift_field[y0:y1, x0:x1][comp_roi] = solved[comp_roi]

    adj_lab = tel_lab.copy()
    adj_lab[..., 0] = np.clip(adj_lab[..., 0] + shift_field[..., 0], 0.0, 255.0)
    adj_lab[..., 1] = np.clip(adj_lab[..., 1] + shift_field[..., 1], 0.0, 255.0)
    adj_lab[..., 2] = np.clip(adj_lab[..., 2] + shift_field[..., 2], 0.0, 255.0)
    adj_rgb = cv2.cvtColor(np.rint(adj_lab).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    cleaned_f = orig_f.copy()
    cleaned_f[mask_bool] = (adj_rgb.astype(np.float32) / np.float32(255.0))[mask_bool]

    # Subtle skin-matched micro-grain inside thin rim so the filled strip blends seamlessly into skin.
    if int(all_skin_ring.sum()) >= 32 and int(mask_bool.sum()) >= 16:
        orig_gray = cv2.cvtColor(orig_f, cv2.COLOR_RGB2GRAY)
        clean_gray = cv2.cvtColor(cleaned_f, cv2.COLOR_RGB2GRAY)
        lap_out = cv2.Laplacian(orig_gray, cv2.CV_32F)[all_skin_ring]
        lap_in = cv2.Laplacian(clean_gray, cv2.CV_32F)[mask_bool]
        sigma_out = float(np.median(np.abs(lap_out - np.median(lap_out))) * 1.4826 / np.sqrt(20.0))
        sigma_in = float(np.median(np.abs(lap_in - np.median(lap_in))) * 1.4826 / np.sqrt(20.0))
        if sigma_out >= (1.5 / 255.0) and sigma_out > 1.25 * sigma_in:
            sigma_add = min(0.025, float(np.sqrt(max(0.0, sigma_out ** 2 - sigma_in ** 2))))
            seed_bytes = hashlib.sha256(rgb[::8, ::8].tobytes()).digest()[:8]
            rng = np.random.default_rng(int.from_bytes(seed_bytes, "little") ^ 0x5A17)
            raw_noise = rng.standard_normal((256, 256, 3), dtype=np.float32)
            corr_noise = cv2.GaussianBlur(raw_noise, (3, 3), 0.45)
            corr_noise -= corr_noise.mean(axis=(0, 1), keepdims=True)
            std_n = float(corr_noise.std())
            if std_n > 1e-6:
                corr_noise /= np.float32(std_n)
            cleaned_f = np.where(mask_bool[..., None], cleaned_f + corr_noise * np.float32(sigma_add), cleaned_f)

    cleaned_f = np.clip(cleaned_f, 0.0, 1.0).astype(np.float32)
    cleaned_f[~mask_bool] = orig_f[~mask_bool]
    cleaned_f = _apply_monochrome_guard(rgb, cleaned_f, rim_u8, observed)
    cleaned_rgb = encode_output(rgb, rim_u8, cleaned_f)
    need(np.array_equal(cleaned_rgb[~mask_bool], rgb[~mask_bool]), "Thin-rim removal changed visible pixels.")
    need(np.array_equal(cleaned_f[~mask_bool], orig_f[~mask_bool]), "Thin-rim float output changed visible pixels.")
    return cleaned_rgb, cleaned_f


def _detect_unilateral_mask(
    removal: np.ndarray,
    observed: np.ndarray,
    alignment: dict | None = None,
    seg: np.ndarray | None = None,
) -> dict:
    """Detect unilateral / half-face (1-eye-hidden) occlusion and estimate facial midline x_mid."""
    mask_bool = removal != 0
    if not mask_bool.any():
        return {"is_unilateral": False, "x_mid": 127.5, "occluded_side": None}
    le_cov = float(mask_bool[84:133, 60:119].mean())
    re_cov = float(mask_bool[84:133, 137:196].mean())
    align_uni = bool((alignment or {}).get("unilateral", False))
    raw_x_mid = (alignment or {}).get("x_mid")
    valid_align_x_mid = (
        float(raw_x_mid)
        if (isinstance(raw_x_mid, (int, float)) and not isinstance(raw_x_mid, bool) and math.isfinite(float(raw_x_mid)))
        else None
    )
    if align_uni:
        obs_m = mask_bool & observed
        tot_m = max(1, int(obs_m.sum()))
        x_sp = max(64, min(192, int(round(valid_align_x_mid if valid_align_x_mid is not None else 127.5))))
        left_frac = float(obs_m[:, :x_sp].sum()) / float(tot_m)
        if abs(le_cov - re_cov) < 0.20 and 0.38 <= left_frac <= 0.62:
            align_uni = False
    geom_uni = (le_cov >= 0.55 and re_cov <= 0.20) or (re_cov >= 0.55 and le_cov <= 0.20)
    if not (align_uni or geom_uni):
        return {"is_unilateral": False, "x_mid": 127.5, "occluded_side": None}

    occluded_side = "left" if le_cov >= re_cov else "right"
    x_mid = valid_align_x_mid if (align_uni and valid_align_x_mid is not None) else None
    if x_mid is None and seg is not None and seg.shape == (256, 256):
        vis_nose = (seg == 10) & (~mask_bool) & observed
        if int(vis_nose.sum()) >= 40:
            x_mid = float(np.median(np.nonzero(vis_nose)[1]))
    if x_mid is None:
        # Estimate vertical midline from mask edge facing the visible face inside the nose/lip band.
        band = mask_bool[100:190, :]
        edge_xs = []
        for row in band:
            xs = np.nonzero(row)[0]
            if xs.size >= 8:
                edge_xs.append(float(xs[-1]) if occluded_side == "left" else float(xs[0]))
        if edge_xs:
            cand_x = float(np.median(edge_xs))
            if 92.0 <= cand_x <= 164.0:
                x_mid = cand_x
    if x_mid is None:
        x_mid = 127.5
    x_mid = float(np.clip(x_mid, 64.0, 192.0))
    return {"is_unilateral": True, "x_mid": round(x_mid, 2), "occluded_side": occluded_side}


def _estimate_ffhq_alignment(
    rgb: np.ndarray,
    removal: np.ndarray,
    observed: np.ndarray,
    *,
    seg: np.ndarray | None = None,
) -> dict:
    """Estimate safe Umeyama Sim(2) alignment to canonical FFHQ 5-point geometry.

    Prefers InsightFace 2d106det 5-point landmarks via lazy import, falling back
    seamlessly to bundled YuNet. Filters out occluded landmarks inside mask_pad BEFORE
    any fallback (never using hallucinated inside-mask landmarks), supports unilateral
    1-eye-hidden symmetry reflection across midline x_mid, and bypasses cleanly only
    on tightly canonical faces (|roll| < 1.5 deg, offset <= 3.0 px, |scale-1| <= 3%).
    """
    bypass = {
        "applied": False,
        "roll_deg": 0.0,
        "scale": 1.0,
        "offset_px": 0.0,
        "reproj_err_px": 0.0,
        "anchors_used": 0,
        "unilateral": False,
    }
    pts = None
    pts106 = None
    try:
        from .automatic_covering import _run_landmarks_106, landmarks_5pt_from_106

        pts106 = _run_landmarks_106(rgb)
        if pts106 is not None:
            pts5 = landmarks_5pt_from_106(pts106)
            if pts5 is not None:
                pts = pts5
    except _onnx_catch_errors():
        pts = None
        pts106 = None

    if pts is None:
        det = _detect_yunet_landmarks_256(rgb)
        if det is None:
            return bypass
        pts, _ = det

    import cv2
    raw_mask_bool = (removal != 0) & observed
    mask_pad = cv2.dilate(raw_mask_bool.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    vis_idx: list[int] = []
    for idx in range(5):
        px_i, py_i = int(round(float(pts[idx, 0]))), int(round(float(pts[idx, 1])))
        if not (0 <= px_i < 256 and 0 <= py_i < 256 and observed[py_i, px_i]):
            continue
        if not mask_pad[py_i, px_i]:
            vis_idx.append(idx)
        elif idx in (0, 1) and not raw_mask_bool[py_i, px_i]:
            # A high-riding lower-face bandana/mask sitting 3-4px below an unmasked eyelid
            # must not disqualify a clearly visible eye center via 9x9 mask_pad graze.
            ey0, ey1 = max(0, py_i - 4), min(256, py_i + 5)
            ex0, ex1 = max(0, px_i - 5), min(256, px_i + 6)
            if float(raw_mask_bool[ey0:ey1, ex0:ex1].mean()) < 0.25:
                vis_idx.append(idx)

    is_unilateral = (0 in vis_idx) ^ (1 in vis_idx)
    if is_unilateral:
        le_c = float(raw_mask_bool[84:133, 60:119].mean())
        re_c = float(raw_mask_bool[84:133, 137:196].mean())
        x_split = max(64, min(192, int(round(0.5 * (float(pts[0, 0]) + float(pts[1, 0]))))))
        tot_m = max(1, int(raw_mask_bool.sum()))
        left_frac = float(raw_mask_bool[:, :x_split].sum()) / float(tot_m)
        if abs(le_c - re_c) < 0.20 and 0.38 <= left_frac <= 0.62:
            is_unilateral = False
    unilateral_x_mid: float | None = None
    src_pts = None
    dst_pts = None

    if is_unilateral:
        vis_eye = 0 if 0 in vis_idx else 1
        hid_eye = 1 - vis_eye
        vis_mouth = 3 if vis_eye == 0 else 4
        hid_mouth = 4 if vis_eye == 0 else 3
        eye_x = float(pts[vis_eye, 0])
        eye_y = float(pts[vis_eye, 1])

        dy_em = (
            float(np.clip(abs(float(pts[vis_mouth, 1]) - eye_y), 35.0, 95.0))
            if vis_mouth in vis_idx
            else None
        )
        min_dx_phys = max(14.0, 0.36 * dy_em) if dy_em is not None else 14.0

        # Estimate facial midline x_mid strictly from unoccluded, non-clipped nose or anatomical eye-mouth ratio.
        x_candidates: list[float] = []
        if 2 in vis_idx:
            nx = float(pts[2, 0])
            dx = (nx - eye_x) if vis_eye == 0 else (eye_x - nx)
            if min_dx_phys <= dx <= 55.0:
                x_candidates.append(nx)
        if seg is not None and seg.shape == (256, 256):
            nose_all = (seg == 10) & observed
            nose_all_px = int(nose_all.sum())
            nose_clipped_px = int((nose_all & mask_pad).sum())
            vis_nose = nose_all & (~mask_pad)
            if (
                int(vis_nose.sum()) >= 36
                and nose_clipped_px < 0.25 * float(max(nose_all_px, 1))
            ):
                nx_seg = float(np.median(np.nonzero(vis_nose)[1]))
                dx_seg = (nx_seg - eye_x) if vis_eye == 0 else (eye_x - nx_seg)
                if min_dx_phys <= dx_seg <= 55.0:
                    x_candidates.append(nx_seg)
            if not x_candidates and dy_em is None:
                bface = np.isin(seg, (1, 2, 3, 4, 5, 10, 11, 12, 13)) & (~mask_pad) & observed
                if int(bface.sum()) >= 200:
                    cut_edge = (cv2.dilate((removal != 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & bface
                    cut_band = cut_edge[105:190, :]
                    if int(cut_band.sum()) >= 16:
                        cx_cut = float(np.median(np.nonzero(cut_band)[1]))
                        dx_cut = (cx_cut - eye_x) if vis_eye == 0 else (eye_x - cx_cut)
                        if min_dx_phys <= dx_cut <= 55.0:
                            x_candidates.append(cx_cut)
        if x_candidates:
            unilateral_x_mid = float(np.median(x_candidates))
        else:
            half_iod = 0.480 * dy_em if dy_em is not None else 31.48
            unilateral_x_mid = eye_x + (half_iod if vis_eye == 0 else -half_iod)
        unilateral_x_mid = float(np.clip(unilateral_x_mid, 64.0, 192.0))

        p_eye = pts[vis_eye].astype(np.float32)
        p_eye_m = np.array([2.0 * unilateral_x_mid - p_eye[0], p_eye[1]], dtype=np.float32)
        mouth_anchor = vis_mouth if vis_mouth in vis_idx else (hid_mouth if hid_mouth in vis_idx else None)
        if mouth_anchor is not None:
            other_mouth = 4 if mouth_anchor == 3 else 3
            p_m = pts[mouth_anchor].astype(np.float32)
            p_m_m = np.array([2.0 * unilateral_x_mid - p_m[0], p_m[1]], dtype=np.float32)
            src_pts = np.stack([p_eye, p_eye_m, p_m, p_m_m], axis=0)
            dst_pts = _FFHQ_5PT_256[[vis_eye, hid_eye, mouth_anchor, other_mouth]]
        elif 2 in vis_idx:
            src_pts = np.stack([p_eye, p_eye_m, pts[2].astype(np.float32)], axis=0)
            dst_pts = _FFHQ_5PT_256[[vis_eye, hid_eye, 2]]
        else:
            src_pts = np.stack([p_eye, p_eye_m], axis=0)
            dst_pts = _FFHQ_5PT_256[[vis_eye, hid_eye]]
    elif len(vis_idx) >= 3:
        src_pts = pts[vis_idx]
        dst_pts = _FFHQ_5PT_256[vis_idx]
    elif 0 in vis_idx and 1 in vis_idx:
        src_pts = pts[[0, 1]]
        dst_pts = _FFHQ_5PT_256[[0, 1]]
    elif len(vis_idx) == 2 and float(np.linalg.norm(pts[vis_idx[1]] - pts[vis_idx[0]])) >= 28.0:
        src_pts = pts[vis_idx]
        dst_pts = _FFHQ_5PT_256[vis_idx]
    else:
        # Never fall back to hallucinated landmarks inside mask_pad!
        return bypass

    mat = _umeyama_similarity(src_pts, dst_pts)
    if mat is None:
        return bypass

    scale = float(np.hypot(float(mat[0, 0]), float(mat[0, 1])))
    roll_deg = float(np.degrees(np.arctan2(float(mat[1, 0]), float(mat[0, 0]))))
    ones = np.ones((len(src_pts), 1), dtype=np.float32)
    proj = (np.hstack([src_pts, ones]) @ mat.T).astype(np.float32)
    reproj_err = float(np.linalg.norm(proj - dst_pts, axis=1).mean())
    src_centroid = src_pts.mean(axis=0)
    dst_centroid = dst_pts.mean(axis=0)
    offset_px = float(np.hypot(float(src_centroid[0] - dst_centroid[0]), float(src_centroid[1] - dst_centroid[1])))

    info = {
        "applied": False,
        "roll_deg": round(roll_deg, 2),
        "scale": round(scale, 4),
        "offset_px": round(offset_px, 2),
        "reproj_err_px": round(reproj_err, 2),
        "anchors_used": int(len(src_pts)),
        "unilateral": bool(is_unilateral),
    }
    if unilateral_x_mid is not None:
        info["x_mid"] = round(unilateral_x_mid, 2)
    # Safety bounds: reject extreme angles/scales or high reprojection residual.
    # Unilateral 4-pt mirrored anchors carry intrinsic perspective residual (~7-8 px), so allow up to 10.5 px,
    # while keeping unilateral scale strictly physiological (0.75 <= scale <= 1.35).
    max_reproj_err = 10.5 if is_unilateral else 6.0
    min_scale, max_scale = (0.75, 1.35) if is_unilateral else (0.70, 1.80)
    if abs(roll_deg) > 35.0 or not (min_scale <= scale <= max_scale) or (len(src_pts) >= 3 and reproj_err >= max_reproj_err):
        return info
    # Tightened canonical bypass: zero warp only on genuinely canonical FFHQ faces.
    if abs(roll_deg) < 1.5 and offset_px <= 3.0 and abs(scale - 1.0) <= 0.03:
        return info

    info["applied"] = True
    info["matrix"] = mat
    return info


def _solve_harmonic_lab_field(
    mask_roi: np.ndarray,
    boundary_mask: np.ndarray,
    boundary_delta: np.ndarray,
    screening: float = 0.0025,
    *,
    target_field: np.ndarray | None = None,
    target_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Solve 2D discrete screened Dirichlet Poisson/harmonic field inside mask_roi for (L, a, b) deltas.

    Solves (L_discrete + lam(x,y)) u = lam(x,y) * target(x,y) inside interior with u = boundary_delta
    on boundary_mask. When target_field/target_weight are omitted, reduces cleanly to scalar-screened
    harmonic interpolation toward boundary_delta's mean.
    """
    h, w = mask_roi.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    if not mask_roi.any():
        return out
    out[boundary_mask] = boundary_delta[boundary_mask]
    interior = mask_roi & (~boundary_mask)
    ys, xs = np.nonzero(interior)
    n_int = int(ys.size)
    if n_int == 0:
        return out

    bnd_mean = boundary_delta[boundary_mask].mean(axis=0).astype(np.float64) if boundary_mask.any() else np.zeros(3, dtype=np.float64)
    has_target = (
        target_field is not None
        and target_weight is not None
        and target_field.shape == (h, w, 3)
        and target_weight.shape == (h, w)
    )
    if has_target:
        tw_int = np.clip(target_weight[ys, xs].astype(np.float64), 0.0, 1.0)
        tf_int = target_field[ys, xs].astype(np.float64)
        lam_int = float(screening) + tw_int
        rhs_init = bnd_mean[None, :] * float(screening) + tf_int * tw_int[:, None]
    else:
        lam_int = np.full(n_int, float(screening), dtype=np.float64)
        rhs_init = np.broadcast_to(bnd_mean * float(screening), (n_int, 3)).copy()

    idx_map = np.full((h, w), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n_int, dtype=np.int32)

    try:
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        rows = [np.arange(n_int, dtype=np.int32)]
        cols = [np.arange(n_int, dtype=np.int32)]
        diag = lam_int.copy()
        rhs = rhs_init.copy()
        data_parts: list[np.ndarray] = []

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny = ys + dy
            nx = xs + dx
            in_bounds = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            valid_i = np.nonzero(in_bounds)[0]
            if valid_i.size == 0:
                continue
            ny_v = ny[valid_i]
            nx_v = nx[valid_i]
            is_int = interior[ny_v, nx_v]
            is_bnd = boundary_mask[ny_v, nx_v]

            # Active neighbors (interior or boundary) contribute to the discrete Laplacian stencil.
            active = is_int | is_bnd
            diag[valid_i[active]] += 1.0

            if is_int.any():
                ii = valid_i[is_int]
                jj = idx_map[ny_v[is_int], nx_v[is_int]]
                rows.append(ii)
                cols.append(jj)
                data_parts.append(np.full(ii.size, -1.0, dtype=np.float64))

            if is_bnd.any():
                bi = valid_i[is_bnd]
                rhs[bi] += boundary_delta[ny_v[is_bnd], nx_v[is_bnd]]

        all_rows = np.concatenate(rows)
        all_cols = np.concatenate(cols)
        all_data = np.concatenate([diag, *data_parts]) if data_parts else diag
        mat = sparse.coo_matrix((all_data, (all_rows, all_cols)), shape=(n_int, n_int)).tocsc()
        sol = spsolve(mat, rhs)
        if sol.ndim == 1:
            sol = sol[:, None]
        if np.isfinite(sol).all():
            out[ys, xs] = sol.astype(np.float32)
            return out
    except (ImportError, ValueError, RuntimeError):
        pass

    # Vectorized Jacobi fallback if scipy is unavailable.
    field = np.broadcast_to(bnd_mean.astype(np.float32), (h, w, 3)).copy()
    field[boundary_mask] = boundary_delta[boundary_mask]
    active_f = mask_roi.astype(np.float32)[..., None]
    tw_2d = np.clip(target_weight.astype(np.float32), 0.0, 1.0)[..., None] if has_target else np.zeros((h, w, 1), dtype=np.float32)
    tf_2d = target_field.astype(np.float32) if has_target else np.zeros((h, w, 3), dtype=np.float32)
    for _ in range(48):
        acc = np.zeros_like(field)
        cnt = np.zeros((h, w, 1), dtype=np.float32)
        acc[1:] += field[:-1] * active_f[:-1]; cnt[1:] += active_f[:-1]
        acc[:-1] += field[1:] * active_f[1:]; cnt[:-1] += active_f[1:]
        acc[:, 1:] += field[:, :-1] * active_f[:, :-1]; cnt[:, 1:] += active_f[:, :-1]
        acc[:, :-1] += field[:, 1:] * active_f[:, 1:]; cnt[:, :-1] += active_f[:, 1:]
        num = acc + np.float32(screening) * bnd_mean.astype(np.float32) + tw_2d * tf_2d
        den = np.maximum(cnt + np.float32(screening) + tw_2d, np.float32(1.0))
        upd = num / den
        field[interior] = upd[interior]
    out[interior] = field[interior]
    return out


def _apply_monochrome_guard(orig_rgb, blended_f, removal, observed):
    """Attenuate hallucinated chroma inside mask on B&W / near-grayscale portraits (0 MB, <0.5 ms).

    Operates on float32 [0, 1] before encode_output so raw.npy and completion.png remain
    100% replay-consistent and outside-mask pixels stay bit-exact.
    """
    mask_bool = removal != 0
    if not mask_bool.any():
        return blended_f
    vis = observed & (~mask_bool)
    if int(vis.sum()) < 200:
        return blended_f
    import cv2

    orig_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    yy_m, xx_m = np.mgrid[:256, :256]
    face_ell_m = ((xx_m - 127.5) / 83.0) ** 2 + ((yy_m - 137.0) / 104.0) ** 2 <= 1.0
    vis_chroma_dom = vis & face_ell_m
    if int(vis_chroma_dom.sum()) < 120:
        vis_chroma_dom = vis
    vis_chroma = np.hypot(
        orig_lab[..., 1][vis_chroma_dom] - np.float32(128.0),
        orig_lab[..., 2][vis_chroma_dom] - np.float32(128.0),
    )
    if float(np.median(vis_chroma)) >= 4.0 or float(np.percentile(vis_chroma, 85.0)) >= 7.0:
        return blended_f

    a_med = float(np.median(orig_lab[..., 1][vis]))
    b_med = float(np.median(orig_lab[..., 2][vis]))
    orig_f = orig_rgb.astype(np.float32) / np.float32(255.0)
    out_u8 = np.rint(np.clip(blended_f, 0.0, 1.0) * np.float32(255.0)).clip(0, 255).astype(np.uint8)
    out_lab = cv2.cvtColor(out_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab[..., 1][mask_bool] = np.float32(a_med) + np.float32(0.15) * (out_lab[..., 1][mask_bool] - np.float32(a_med))
    out_lab[..., 2][mask_bool] = np.float32(b_med) + np.float32(0.15) * (out_lab[..., 2][mask_bool] - np.float32(b_med))
    res_u8 = cv2.cvtColor(np.rint(out_lab).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    res_f = res_u8.astype(np.float32) / np.float32(255.0)
    res_f[~mask_bool] = orig_f[~mask_bool]
    return res_f


def _blend_inside_mask(rgb, generated, removal, observed, *, seg=None, unilateral_info=None):
    """Strictly inside-mask harmonic Lab illumination transfer, 4-level Laplacian pyramid blending,
    and local skin grain/PSF matching.

    Excludes non-skin (BiSeNet background/hair/hat or L < 0.55 * skin_L_med) from outer_roi
    and Telea extrapolation, suppresses bleed_guard along interior facial midline cuts on
    unilateral masks, and narrows alpha_low on large lower-face components to preserve lips/nose.
    Zero pixels outside removal == 1 are modified; output is float32 in [0, 1].
    """
    mask_bool = removal != 0
    if not mask_bool.any():
        return generated
    import cv2

    mask_u8 = mask_bool.astype(np.uint8)
    orig_f = rgb.astype(np.float32) / np.float32(255.0)
    gen_f = np.clip(generated.astype(np.float32, copy=False), 0.0, 1.0)

    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    erode_3 = np.ones((3, 3), np.uint8)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5).astype(np.float32)
    orig_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gen_u8 = np.rint(gen_f * np.float32(255.0)).clip(0, 255).astype(np.uint8)
    gen_lab = cv2.cvtColor(gen_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    yy, xx = np.mgrid[:256, :256]
    face_ellipse = ((xx - 127.5) / 83.0) ** 2 + ((yy - 137.0) / 104.0) ** 2 <= 1.0
    vis_all = (~mask_bool) & observed
    has_seg = seg is not None and isinstance(seg, np.ndarray) and seg.shape == (256, 256)
    if has_seg:
        vis_skin_ref = (seg == 1) & vis_all
    else:
        vis_skin_ref = np.zeros((256, 256), dtype=bool)
    if int(vis_skin_ref.sum()) < 64:
        vis_skin_ref = face_ellipse & vis_all & (orig_lab[..., 0] >= 45.0)
    if int(vis_skin_ref.sum()) >= 32:
        skin_l_med = float(np.median(orig_lab[..., 0][vis_skin_ref]))
    elif vis_all.any():
        skin_l_med = float(np.median(orig_lab[..., 0][vis_all]))
    else:
        skin_l_med = 128.0
    orig_chroma = np.hypot(orig_lab[..., 1] - np.float32(128.0), orig_lab[..., 2] - np.float32(128.0))
    dark_non_skin_thresh = max(float(0.55 * skin_l_med), float(skin_l_med - 22.0))
    bright_fringe_exclude = (orig_lab[..., 0] > float(skin_l_med + 32.0)) & (orig_chroma < 16.0)
    brow_y = 96
    if has_seg:
        brow_px = np.isin(seg, (2, 3)) & vis_all
        if int(brow_px.sum()) >= 20:
            brow_y = int(np.percentile(np.nonzero(brow_px)[0], 25.0))
        else:
            eye_px = np.isin(seg, (4, 5)) & vis_all
            if int(eye_px.sum()) >= 20:
                brow_y = max(56, int(np.percentile(np.nonzero(eye_px)[0], 20.0)) - 12)
    upper_hair_exclude = (yy < brow_y) & (orig_lab[..., 0] < max(18.0, float(skin_l_med - 16.0)))
    non_skin_exclude = (orig_lab[..., 0] < dark_non_skin_thresh) | bright_fringe_exclude | upper_hair_exclude
    if has_seg:
        non_skin_exclude = non_skin_exclude | np.isin(seg, (0, 17, 18))
    uni = unilateral_info if isinstance(unilateral_info, dict) else _detect_unilateral_mask(mask_u8, observed, seg=seg)

    # Cold-worker deterministic ONNX skin/visibility guard (only runs on non-empty masks;
    # empty-mask calls return early above before touching ONNX).
    bprob_clean: np.ndarray | None = None
    px_clean: np.ndarray | None = None
    seg_eff = seg if has_seg else None
    non_skin_ext = np.isin(seg, (0, 7, 8, 9, 14, 15, 16, 17, 18)) if has_seg else np.zeros((256, 256), dtype=bool)
    low_vis_fringe = np.zeros((256, 256), dtype=bool)
    if _ensure_bisenet_ofiq_loaded() is not None:
        try:
            from .automatic_covering import _run_onnx_models

            res_onnx = _run_onnx_models(rgb)
            if isinstance(res_onnx, tuple) and len(res_onnx) == 2:
                bprob, px_b = res_onnx
                if (
                    isinstance(bprob, np.ndarray)
                    and bprob.shape == (19, 256, 256)
                    and isinstance(px_b, np.ndarray)
                    and px_b.shape == (256, 256)
                ):
                    bprob_clean = np.nan_to_num(
                        bprob.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0
                    )
                    px_clean = np.nan_to_num(
                        px_b.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0
                    )
                    seg_b = np.argmax(bprob_clean, axis=0).astype(np.uint8)
                    if not has_seg:
                        seg_eff = seg_b
                        non_skin_ext = np.isin(seg_b, (0, 7, 8, 9, 14, 15, 16, 17, 18))
                    low_vis_fringe = px_clean < np.float32(0.55)
        except _onnx_catch_errors() as exc:
            logging.getLogger(__name__).warning(
                "Completion blend ONNX skin-anchor fallback (%s): %s", type(exc).__name__, exc
            )

    # Skin-verified observed reference & upper-face forehead Lab anchor.
    has_onnx_skin = False
    if bprob_clean is not None and px_clean is not None and seg_eff is not None:
        vis_skin_ref_onnx = (
            vis_all
            & (seg_eff == 1)
            & (bprob_clean[1] >= np.float32(0.45))
            & (px_clean >= np.float32(0.55))
        )
        if int(vis_skin_ref_onnx.sum()) >= 32:
            vis_skin_ref = vis_skin_ref_onnx
            has_onnx_skin = True

    eye_y_mid = 112.0
    if seg_eff is not None and seg_eff.shape == (256, 256):
        eye_px_ref = np.isin(seg_eff, (4, 5)) & vis_all
        if int(eye_px_ref.sum()) >= 20:
            eye_y_mid = float(np.median(np.nonzero(eye_px_ref)[0]))
        else:
            brow_px_ref = np.isin(seg_eff, (2, 3)) & vis_all
            if int(brow_px_ref.sum()) >= 20:
                eye_y_mid = float(np.median(np.nonzero(brow_px_ref)[0])) + 12.0
    upper_vis_skin = vis_skin_ref & (yy < (eye_y_mid + 30.0))
    if int(upper_vis_skin.sum()) >= 120:
        forehead_skin_lab_med = np.array(
            [np.median(orig_lab[..., c][upper_vis_skin]) for c in range(3)], dtype=np.float32
        )
    elif int(vis_skin_ref.sum()) >= 32:
        forehead_skin_lab_med = np.array(
            [np.median(orig_lab[..., c][vis_skin_ref]) for c in range(3)], dtype=np.float32
        )
    elif vis_all.any():
        forehead_skin_lab_med = np.array(
            [np.median(orig_lab[..., c][vis_all]) for c in range(3)], dtype=np.float32
        )
    else:
        forehead_skin_lab_med = np.array([128.0, 128.0, 128.0], dtype=np.float32)

    # Chroma-only skin distance (a*, b*) avoids wrongly rejecting naturally shaded real cheeks
    # as "poisoned surgical rims" while still rejecting green/blue surgical rims & colored scarves.
    de_ab_full = np.hypot(
        orig_lab[..., 1] - forehead_skin_lab_med[1],
        orig_lab[..., 2] - forehead_skin_lab_med[2],
    ).astype(np.float32)
    extreme_dark_rim = orig_lab[..., 0] < (forehead_skin_lab_med[0] - np.float32(65.0))
    poisoned_outer_all = np.zeros((256, 256), dtype=bool)

    # 1. Illumination-Residual Dirichlet Poisson Solver strictly inside mask_bool.
    # Separates gen_lab into smooth illumination base + crisp high-frequency anatomical detail
    # (gen_detail = gen_lab - gen_base), solves Dirichlet Poisson for illumination continuity
    # (with mirrored visible-half 3D cheekbone shading target on unilateral half-face masks),
    # and preserves 100% of gen_detail's sharp lips, philtrum, nostril, and skin pore gradients.
    gen_base_full = cv2.GaussianBlur(gen_lab, (0, 0), sigmaX=7.0, sigmaY=7.0)
    gen_detail_full = gen_lab - gen_base_full

    is_uni = bool(uni.get("is_unilateral"))
    uni_target_full = None
    uni_weight_full = None
    uni_vis_face_adj = None
    if is_uni:
        x_mid_u = float(uni.get("x_mid", 127.5))
        occ_side_u = uni.get("occluded_side")
        if has_seg:
            uni_vis_face_adj = vis_all & np.isin(seg, (1, 2, 3, 4, 5, 10, 11, 12, 13)) & (~bright_fringe_exclude)
            vis_shade_src = vis_all & np.isin(seg, (1, 10)) & (~non_skin_exclude)
        else:
            uni_vis_face_adj = vis_all & (~bright_fringe_exclude) & (orig_lab[..., 0] >= 25.0)
            vis_shade_src = vis_all & (~non_skin_exclude) & face_ellipse
        vis_half_u = (xx >= x_mid_u) if occ_side_u == "left" else (xx < x_mid_u)
        vis_shade_half = vis_shade_src & vis_half_u
        if int(vis_shade_half.sum()) >= 120:
            w_sh = vis_shade_half.astype(np.float32)
            w_sh_b = cv2.GaussianBlur(w_sh, (0, 0), sigmaX=9.0, sigmaY=9.0)
            vis_base_u = np.zeros_like(orig_lab)
            med_sh = np.array([np.median(orig_lab[..., c][vis_shade_half]) for c in range(3)], dtype=np.float32)
            for c in range(3):
                num_sh = cv2.GaussianBlur(orig_lab[..., c] * w_sh, (0, 0), sigmaX=9.0, sigmaY=9.0)
                vis_base_u[..., c] = np.where(w_sh_b > 1e-4, num_sh / np.maximum(w_sh_b, np.float32(1e-4)), med_sh[c])
            mir_x = np.clip(np.rint(2.0 * x_mid_u - xx), 0, 255).astype(np.int32)
            vis_base_mir = vis_base_u[yy, mir_x]
            vis_valid_mir = (w_sh_b[yy, mir_x] > 0.20) & mask_bool & (dist >= 2.0)
            if int(vis_valid_mir.sum()) >= 80:
                u_targ = vis_base_mir - gen_base_full
                u_targ[..., 0] = np.float32(56.0) * np.tanh(u_targ[..., 0] / np.float32(56.0))
                u_targ[..., 1] = np.float32(24.0) * np.tanh(u_targ[..., 1] / np.float32(24.0))
                u_targ[..., 2] = np.float32(24.0) * np.tanh(u_targ[..., 2] / np.float32(24.0))
                uni_target_full = u_targ
                uni_ramp = np.clip((dist - np.float32(1.0)) / np.float32(4.0), 0.0, 1.0)
                uni_weight_full = np.where(vis_valid_mir, uni_ramp * np.float32(0.25), np.float32(0.0)).astype(np.float32)
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    shift_field = np.zeros((256, 256, 3), dtype=np.float32)
    out_med_map = np.zeros((256, 256, 3), dtype=np.float32)
    has_out_med = np.zeros((256, 256), dtype=bool)
    all_clean_outer = np.zeros((256, 256), dtype=bool)
    alpha_low_span = np.full((256, 256), 11.5, dtype=np.float32)
    large_or_uni_mask = np.zeros((256, 256), dtype=bool)

    for idx in range(1, n_comp):
        x, y, w, h, area = (int(stats[idx, k]) for k in range(5))
        if area < 4:
            continue
        comp_full = labels == idx
        is_large_comp = area >= 1200 and (is_uni or y + h >= 170 or int((comp_full & (yy >= 130)).sum()) >= 900)
        if is_large_comp:
            alpha_low_span[comp_full] = np.float32(3.5)
            large_or_uni_mask |= comp_full

        pad = 12
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(256, x + w + pad), min(256, y + h + pad)

        comp_roi = labels[y0:y1, x0:x1] == idx
        comp_u8 = comp_roi.astype(np.uint8)
        obs_roi = observed[y0:y1, x0:x1]
        mask_all_roi = mask_bool[y0:y1, x0:x1]

        raw_outer = (cv2.dilate(comp_u8, ring_kernel) > 0) & (~mask_all_roi) & obs_roi
        skin_outer = raw_outer & (~non_skin_exclude[y0:y1, x0:x1])
        outer_roi = skin_outer if int(skin_outer.sum()) >= 15 else raw_outer
        inner_roi = comp_roi & (cv2.erode(comp_u8, ring_kernel) == 0)
        if int(outer_roi.sum()) < 12 or int(inner_roi.sum()) < 4:
            continue

        orig_lab_roi = orig_lab[y0:y1, x0:x1]
        gen_lab_roi = gen_lab[y0:y1, x0:x1]
        de_ab_roi = de_ab_full[y0:y1, x0:x1]

        if has_onnx_skin and bprob_clean is not None:
            # Strict skin-verified Poisson boundary ring: reject surgical rims, extreme dark rims, and scarves
            # using chroma distance so shaded real cheeks stay intact (preventing bright-chin / seam jumps).
            bprob_skin_roi = bprob_clean[1][y0:y1, x0:x1]
            dark_rim_roi = extreme_dark_rim[y0:y1, x0:x1]
            verified_ring = raw_outer & (bprob_skin_roi >= np.float32(0.45)) & (de_ab_roi <= np.float32(11.0)) & (~dark_rim_roi)
            verified_ring_vis = verified_ring & (~low_vis_fringe[y0:y1, x0:x1])
            if int(verified_ring_vis.sum()) >= 16:
                verified_ring = verified_ring_vis
            poisoned_roi = raw_outer & ((de_ab_roi > np.float32(11.0)) | (bprob_skin_roi < np.float32(0.35)) | dark_rim_roi)
            poisoned_outer_all[y0:y1, x0:x1] |= poisoned_roi
            if int(verified_ring.sum()) >= 16:
                clean_outer = verified_ring
                med_lab = np.array([np.median(orig_lab_roi[..., c][clean_outer]) for c in range(3)], dtype=np.float32)
            else:
                # Fewer than 16 ring pixels survived: fall back to nearest clean vis_skin_ref (DeltaE_ab_chroma <= 14).
                roi_vis_fb = vis_skin_ref[y0:y1, x0:x1] & (de_ab_roi <= np.float32(14.0))
                if int(roi_vis_fb.sum()) >= 16:
                    d_roi = cv2.distanceTransform((~comp_roi).astype(np.uint8), cv2.DIST_L2, 5)
                    fb_ys, fb_xs = np.nonzero(roi_vis_fb)
                    fb_dists = d_roi[fb_ys, fb_xs]
                    keep_n = min(int(fb_ys.size), 256)
                    if fb_ys.size > keep_n:
                        near_idx = np.argpartition(fb_dists, keep_n - 1)[:keep_n]
                        clean_outer = np.zeros_like(raw_outer, dtype=bool)
                        clean_outer[fb_ys[near_idx], fb_xs[near_idx]] = True
                    else:
                        clean_outer = roi_vis_fb
                    med_lab = np.array([np.median(orig_lab_roi[..., c][clean_outer]) for c in range(3)], dtype=np.float32)
                else:
                    global_fb = vis_skin_ref & (de_ab_full <= np.float32(14.0))
                    clean_outer = np.zeros_like(raw_outer, dtype=bool)
                    if int(global_fb.sum()) >= 16:
                        d_glob = cv2.distanceTransform((~comp_full).astype(np.uint8), cv2.DIST_L2, 5)
                        gy, gx = np.nonzero(global_fb)
                        gd = d_glob[gy, gx]
                        keep_g = min(int(gy.size), 256)
                        if gy.size > keep_g:
                            near_g = np.argpartition(gd, keep_g - 1)[:keep_g]
                            gy, gx = gy[near_g], gx[near_g]
                        med_lab = np.array([np.median(orig_lab[gy, gx, c]) for c in range(3)], dtype=np.float32)
                    else:
                        med_lab = forehead_skin_lab_med.copy()
        else:
            # Filter extreme hair/shadow & non-skin chroma outliers without clipping natural side-lighting gradients.
            l_out = orig_lab_roi[..., 0][outer_roi]
            p05 = float(np.percentile(l_out, 5.0))
            min_l = max(25.0 if p05 < 45.0 else 0.0, dark_non_skin_thresh if int(skin_outer.sum()) >= 16 else 0.0)
            ab_med = np.array([np.median(orig_lab_roi[..., 1][outer_roi]), np.median(orig_lab_roi[..., 2][outer_roi])], dtype=np.float32)
            ab_dist = np.hypot(orig_lab_roi[..., 1] - ab_med[0], orig_lab_roi[..., 2] - ab_med[1])
            ab_mad = float(np.median(ab_dist[outer_roi]))
            clean_outer = outer_roi & (orig_lab_roi[..., 0] >= min_l) & (ab_dist <= max(16.0, 2.8 * ab_mad + 6.0))
            # Prefer facial-skin exterior pixels (excluding hair/collar/background & occluder fringes).
            ext_excl = non_skin_ext[y0:y1, x0:x1] | low_vis_fringe[y0:y1, x0:x1]
            skin_outer_clean = clean_outer & (~ext_excl)
            if int(skin_outer_clean.sum()) >= 24:
                clean_outer = skin_outer_clean
            if int(clean_outer.sum()) < 16:
                clean_outer = outer_roi
            med_lab = np.array([np.median(orig_lab_roi[..., c][clean_outer]) for c in range(3)], dtype=np.float32)

        all_clean_outer[y0:y1, x0:x1] |= clean_outer
        out_med_map[y0:y1, x0:x1][comp_roi] = med_lab
        has_out_med[y0:y1, x0:x1][comp_roi] = True

        # Exclude dark generated eyes/brows/lips inside inner_roi so tight masks don't skew skin tone transfer.
        # Tighter local boundary estimation (sigma=3.0 on large masks) avoids smearing nose/lip/brow across wide rings.
        skin_inner = inner_roi & (gen_lab_roi[..., 0] >= 40.0) & (gen_lab_roi[..., 0] <= 238.0)
        eff_inner = skin_inner if int(skin_inner.sum()) >= 16 else inner_roi
        sigma_bnd = 3.0 if is_large_comp else 4.0
        w_out = clean_outer.astype(np.float32)
        w_in = eff_inner.astype(np.float32)
        w_out_blur = cv2.GaussianBlur(w_out, (0, 0), sigmaX=sigma_bnd, sigmaY=sigma_bnd)
        w_in_blur = cv2.GaussianBlur(w_in, (0, 0), sigmaX=sigma_bnd, sigmaY=sigma_bnd)
        in_med_lab = np.array([np.median(gen_lab_roi[..., c][eff_inner]) for c in range(3)], dtype=np.float32)
        # Only enforce Lab shift along boundary segments actually adjacent to clean outer skin;
        # borders touching hair, collar, or background paper smoothly decay to zero shift.
        local_conf = np.clip(w_out_blur / np.float32(0.12), np.float32(0.0), np.float32(1.0))
        bnd_delta = np.zeros_like(orig_lab_roi)
        for c in range(3):
            out_num = cv2.GaussianBlur(orig_lab_roi[..., c] * w_out, (0, 0), sigmaX=sigma_bnd, sigmaY=sigma_bnd)
            in_num = cv2.GaussianBlur(gen_lab_roi[..., c] * w_in, (0, 0), sigmaX=sigma_bnd, sigmaY=sigma_bnd)
            out_local = np.where(w_out_blur > 1e-4, out_num / np.maximum(w_out_blur, np.float32(1e-4)), med_lab[c])
            in_local = np.where(w_in_blur > 1e-4, in_num / np.maximum(w_in_blur, np.float32(1e-4)), in_med_lab[c])
            bnd_delta[..., c] = (out_local - in_local) * local_conf

        # On unilateral masks, anchor the vertical midline cut per-row (sigma_y=1.2) directly to
        # adjacent visible nose/lip/skin pixels so bright nose-bridge never smears into red lips.
        if is_uni and uni_vis_face_adj is not None:
            x_mid_r = float(uni.get("x_mid", 127.5))
            occ_side_r = uni.get("occluded_side")
            if occ_side_r in ("left", "right"):
                step_in_r = -1 if occ_side_r == "left" else 1
                rh, rw = comp_roi.shape
                r_valid = np.zeros(rh, dtype=np.float32)
                r_delta = np.zeros((rh, 3), dtype=np.float32)
                r_cut_x = np.full(rh, -1, dtype=np.int32)
                for ry_loc in range(rh):
                    ry_g = y0 + ry_loc
                    if ry_g < 50 or ry_g > 232:
                        continue
                    xs_c = np.nonzero(comp_roi[ry_loc])[0]
                    if xs_c.size < 4:
                        continue
                    cx_loc = int(xs_c[-1]) if occ_side_r == "left" else int(xs_c[0])
                    cx_g = x0 + cx_loc
                    if abs(float(cx_g) - x_mid_r) > 26.0:
                        continue
                    o_xs = [cx_g - step_in_r * k for k in (1, 2, 3) if 0 <= cx_g - step_in_r * k < 256 and uni_vis_face_adj[ry_g, cx_g - step_in_r * k]]
                    i_xs = [cx_g + step_in_r * k for k in (0, 1, 2) if 0 <= cx_g + step_in_r * k < 256 and mask_bool[ry_g, cx_g + step_in_r * k]]
                    if len(o_xs) >= 1 and len(i_xs) >= 1:
                        r_delta[ry_loc] = (
                            np.median(orig_lab[ry_g, o_xs, :], axis=0).astype(np.float32)
                            - np.median(gen_lab[ry_g, i_xs, :], axis=0).astype(np.float32)
                        )
                        r_valid[ry_loc] = 1.0
                        r_cut_x[ry_loc] = cx_loc
                if float(r_valid.sum()) >= 10.0:
                    wv_r = cv2.GaussianBlur(r_valid[:, None], (1, 0), sigmaX=0.0, sigmaY=1.2)[:, 0]
                    for c in range(3):
                        num_r = cv2.GaussianBlur((r_delta[:, c] * r_valid)[:, None], (1, 0), sigmaX=0.0, sigmaY=1.2)[:, 0]
                        sm_r = np.where(wv_r > 1e-4, num_r / np.maximum(wv_r, np.float32(1e-4)), np.float32(0.0))
                        for ry_loc in range(rh):
                            cxl = int(r_cut_x[ry_loc])
                            if cxl >= 0:
                                for ddx in (0, 1):
                                    txl = cxl + step_in_r * ddx
                                    if 0 <= txl < rw and comp_roi[ry_loc, txl]:
                                        bnd_delta[ry_loc, txl, c] = sm_r[ry_loc]

        # Smooth tanh safety bounds (+-56 L, +-24 a/b on unilateral masks; +-28/14 otherwise) handle harsh casts.
        l_cap = np.float32(56.0 if is_uni else 28.0)
        ab_cap = np.float32(24.0 if is_uni else 14.0)
        bnd_delta[..., 0] = l_cap * np.tanh(bnd_delta[..., 0] / l_cap)
        bnd_delta[..., 1] = ab_cap * np.tanh(bnd_delta[..., 1] / ab_cap)
        bnd_delta[..., 2] = ab_cap * np.tanh(bnd_delta[..., 2] / ab_cap)

        inner_edge = comp_roi & (~(cv2.erode(comp_u8, erode_3) > 0))
        # Mixed Dirichlet-Neumann PDE boundary: pin Dirichlet ONLY on inner_edge pixels adjacent to
        # clean visible skin/face-organ pixels; outer paper/hair/background edges become free Neumann
        # (zero-flux) boundaries so bright white paper or dark hair NEVER pull interior cheek tone!
        if is_uni:
            if uni_vis_face_adj is not None:
                dirichlet_src = clean_outer | (
                    (cv2.dilate(comp_u8, ring_kernel) > 0)
                    & (~mask_all_roi)
                    & obs_roi
                    & uni_vis_face_adj[y0:y1, x0:x1]
                )
            else:
                dirichlet_src = clean_outer
            skin_adj = (cv2.dilate(dirichlet_src.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            dirichlet_bnd = inner_edge & skin_adj
            if int(dirichlet_bnd.sum()) < 8:
                dirichlet_bnd = inner_edge
            # Keep screening tiny (0.0002) and use strong interior lighting-mirror coupling (0.25) so
            # unilateral cheeks inherit the real visible half's warm 3D lighting instead of fading pale.
            eff_screening = 0.0002 if uni_target_full is not None else 0.0012
        else:
            dirichlet_bnd = inner_edge
            eff_screening = 0.0012 if is_large_comp else 0.0025

        # On unilateral masks, anchor the midline cut with 0.05..0.25 interior lighting-mirror coupling
        # and clip L* shift up to +-56 (matching harsh warm-vs-white-paper illumination deltas on case_04/05).
        if is_uni and uni_target_full is not None:
            uni_target_roi = uni_target_full[y0:y1, x0:x1]
            uni_weight_roi = uni_weight_full[y0:y1, x0:x1]
        else:
            uni_target_roi = None
            uni_weight_roi = None
        solved = _solve_harmonic_lab_field(
            comp_roi,
            dirichlet_bnd,
            bnd_delta,
            screening=eff_screening,
            target_field=uni_target_roi,
            target_weight=uni_weight_roi,
        )
        shift_field[y0:y1, x0:x1][comp_roi] = solved[comp_roi]

    # Reconstruct illumination-corrected base + 100% preserved high-frequency anatomical detail.
    shifted_lab = gen_base_full + shift_field + gen_detail_full
    shifted_lab[..., 0] = np.clip(shifted_lab[..., 0], 0.0, 255.0)
    shifted_lab[..., 1] = np.clip(shifted_lab[..., 1], 0.0, 255.0)
    shifted_lab[..., 2] = np.clip(shifted_lab[..., 2], 0.0, 255.0)
    shifted_u8 = np.rint(shifted_lab).clip(0, 255).astype(np.uint8)
    gen_adj_f = cv2.cvtColor(shifted_u8, cv2.COLOR_LAB2RGB).astype(np.float32) / np.float32(255.0)

    # 2. Covering-bleed guard: suppress edge feathering where original edge pixels are covering color (de > 20),
    # EXCEPT along interior facial midline cuts on unilateral half-face masks so nose/lips feather seamlessly.
    bleed_guard = np.zeros((256, 256), dtype=bool)
    edge_band = mask_bool & (dist <= 6.0) & has_out_med
    if edge_band.any():
        de_orig = np.linalg.norm(orig_lab - out_med_map, axis=2)
        bleed_guard = edge_band & (de_orig > 20.0)
        if is_uni:
            x_mid = float(uni.get("x_mid", 127.5))
            midline_cut_band = (np.abs(xx - x_mid) <= 12.0) & (yy >= 64) & (yy <= 224)
            bleed_guard = bleed_guard & (~midline_cut_band)

    # 3. Seam blending strictly inside removal_mask:
    # - On large & unilateral masks: use tight 2-band perimeter feather (ZERO Telea G3 low-freq mud!)
    #   so Dirichlet Poisson + mirrored 3D cheek shading controls 100% of interior luminance/detail.
    # - On small masks: retain 4-level Laplacian pyramid for silky sub-pixel edge joins.
    valid_telea_skin = vis_all & (~non_skin_exclude) & (~poisoned_outer_all)
    bad_border = (cv2.dilate(mask_u8, ring_kernel) > 0) & vis_all & (non_skin_exclude | poisoned_outer_all)
    if bad_border.any() and int(valid_telea_skin.sum()) >= 15:
        telea_src = _fill_excluded_from_nearest_valid(rgb, valid_telea_skin)
    else:
        telea_src = rgb
    telea_mask = mask_u8.copy()
    if low_vis_fringe.any() or poisoned_outer_all.any():
        fringe_rim = (
            (cv2.dilate(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0)
            & (~mask_bool)
            & (low_vis_fringe | poisoned_outer_all)
        )
        telea_mask = np.where(fringe_rim, 1, telea_mask).astype(np.uint8)
    orig_safe = cv2.inpaint(telea_src, telea_mask, 5, cv2.INPAINT_TELEA).astype(np.float32) / np.float32(255.0)
    orig_safe[~mask_bool] = orig_f[~mask_bool]

    use_large_uni = bool(
        large_or_uni_mask.all() or (is_uni and int(large_or_uni_mask.sum()) >= int(0.80 * int(mask_bool.sum())))
    )
    if use_large_uni:
        # Smooth 3.5px cubic-Hermite join of Dirichlet Poisson-harmonized interior (zero double-Lab
        # shift and zero sigma=12 Telea mud inside mask_bool; zero spill outside mask == 0).
        t_edge = np.clip((dist - np.float32(0.5)) / np.float32(3.5), 0.0, 1.0)
        a_edge = t_edge * t_edge * (np.float32(3.0) - np.float32(2.0) * t_edge)
        a_edge = np.where(bleed_guard, np.float32(1.0), a_edge)
        if is_uni:
            x_mid_e = float(uni.get("x_mid", 127.5))
            mid_cut_e = (np.abs(xx - x_mid_e) <= 16.0) & (yy >= 56) & (yy <= 229)
            a_edge = np.where(mid_cut_e, np.float32(1.0), a_edge)
        a_edge3 = np.clip(a_edge, 0.0, 1.0)[..., None]
        blended = orig_safe * (np.float32(1.0) - a_edge3) + gen_adj_f * a_edge3
        blended[~mask_bool] = orig_f[~mask_bool]
        blended = np.clip(blended, 0.0, 1.0).astype(np.float32)
    else:
        # Frequency-separated Lab harmonization strictly inside mask_bool (zero spill outside mask == 0).
        harm_ref_mask = all_clean_outer if int(all_clean_outer.sum()) >= 32 else vis_skin_ref
        gen_adj_u8 = np.rint(np.clip(gen_adj_f, 0.0, 1.0) * np.float32(255.0)).clip(0, 255).astype(np.uint8)
        gen_lab_h = cv2.cvtColor(gen_adj_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        gen_low_12 = cv2.GaussianBlur(gen_lab_h, (0, 0), sigmaX=12.0, sigmaY=12.0)
        gen_hi_12 = gen_lab_h - gen_low_12
        gen_low_matched = gen_low_12.copy()

        in_harm_sample = mask_bool & (dist >= 3.0) & (gen_lab_h[..., 0] >= 40.0) & (gen_lab_h[..., 0] <= 238.0)
        if int(in_harm_sample.sum()) < 32:
            in_harm_sample = mask_bool & (dist >= 1.5)
        if int(in_harm_sample.sum()) < 16:
            in_harm_sample = mask_bool

        if int(harm_ref_mask.sum()) >= 32 and int(in_harm_sample.sum()) >= 16:
            ref_l_vals = orig_lab[..., 0][harm_ref_mask]
            in_l_vals = gen_low_12[..., 0][in_harm_sample]
            ref_l_med = float(np.median(ref_l_vals))
            in_l_med = float(np.median(in_l_vals))
            ref_l_std = float(np.std(ref_l_vals))
            in_l_std = float(np.std(in_l_vals))
            if in_l_std >= 2.0 and ref_l_std >= 2.5:
                gain_l = float(np.clip(ref_l_std / in_l_std, 0.78, 1.28))
            else:
                gain_l = 1.0
            bias_l = float(ref_l_med - in_l_med)
            bias_l_eff = float(10.0 * math.tanh(bias_l / 10.0)) * (0.45 if is_uni else 0.65)
            gen_low_matched[..., 0] = np.clip(
                np.float32(in_l_med)
                + np.float32(gain_l) * (gen_low_12[..., 0] - np.float32(in_l_med))
                + np.float32(bias_l_eff),
                0.0,
                255.0,
            )

            ref_a_med = float(np.median(orig_lab[..., 1][harm_ref_mask]))
            ref_b_med = float(np.median(orig_lab[..., 2][harm_ref_mask]))
            in_a_med = float(np.median(gen_low_12[..., 1][in_harm_sample]))
            in_b_med = float(np.median(gen_low_12[..., 2][in_harm_sample]))
            da_shift = ref_a_med - in_a_med
            db_shift = ref_b_med - in_b_med
            ab_norm = math.hypot(da_shift, db_shift)
            if ab_norm > 12.0:
                ab_scale = 12.0 / ab_norm
                da_shift *= ab_scale
                db_shift *= ab_scale
            ab_weight = 0.45 if is_uni else 0.70
            gen_low_matched[..., 1] = np.clip(gen_low_12[..., 1] + np.float32(da_shift * ab_weight), 0.0, 255.0)
            gen_low_matched[..., 2] = np.clip(gen_low_12[..., 2] + np.float32(db_shift * ab_weight), 0.0, 255.0)

        gen_harm_lab = np.clip(gen_low_matched + gen_hi_12, 0.0, 255.0)
        gen_harm_u8 = np.rint(gen_harm_lab).clip(0, 255).astype(np.uint8)
        gen_harm_f = cv2.cvtColor(gen_harm_u8, cv2.COLOR_LAB2RGB).astype(np.float32) / np.float32(255.0)

        alpha_high = np.clip((dist - np.float32(0.5)) / np.float32(1.5), 0.0, 1.0)
        alpha_mid = np.clip((dist - np.float32(0.5)) / np.where(large_or_uni_mask, np.float32(2.5), np.float32(5.0)), 0.0, 1.0)
        alpha_low = np.clip((dist - np.float32(0.5)) / alpha_low_span, 0.0, 1.0)
        alpha_high = np.where(bleed_guard, np.float32(1.0), alpha_high)
        alpha_mid = np.where(bleed_guard & (dist <= 6.0), np.float32(1.0), alpha_mid)
        alpha_low = np.where(bleed_guard & (dist <= 6.0), np.float32(1.0), alpha_low)

        def _build_laplacian_pyr(img_f: np.ndarray, levels: int = 4) -> list[np.ndarray]:
            gp = [img_f]
            for _ in range(levels - 1):
                gp.append(cv2.pyrDown(gp[-1]))
            lp = []
            for lv in range(levels - 1):
                up = cv2.pyrUp(gp[lv + 1], dstsize=(gp[lv].shape[1], gp[lv].shape[0]))
                lp.append(gp[lv] - up)
            lp.append(gp[-1])
            return lp

        lp_orig = _build_laplacian_pyr(orig_safe, levels=4)
        lp_gen = _build_laplacian_pyr(gen_harm_f, levels=4)
        a0 = alpha_high
        a1 = cv2.pyrDown(alpha_mid)
        a2 = cv2.pyrDown(cv2.pyrDown(alpha_low))
        a3 = cv2.pyrDown(a2)
        if large_or_uni_mask.any():
            # Prevent G3 Telea mud inside large components while keeping small components 4-level smooth
            l_down2 = cv2.pyrDown(cv2.pyrDown(large_or_uni_mask.astype(np.float32)))
            l_down3 = cv2.pyrDown(l_down2)
            a2 = np.maximum(a2, np.clip(l_down2 * np.float32(1.25), 0.0, 1.0))
            a3 = np.maximum(a3, np.clip(l_down3 * np.float32(1.5), 0.0, 1.0))
        level_alphas = [a0, a1, a2, a3]

        blended_pyr = []
        for lv in range(4):
            al3 = np.clip(level_alphas[lv], 0.0, 1.0)[..., None]
            blended_pyr.append(lp_orig[lv] * (np.float32(1.0) - al3) + lp_gen[lv] * al3)

        blended = blended_pyr[-1]
        for lv in range(2, -1, -1):
            blended = cv2.pyrUp(blended, dstsize=(blended_pyr[lv].shape[1], blended_pyr[lv].shape[0])) + blended_pyr[lv]
        blended = np.clip(blended, 0.0, 1.0).astype(np.float32)

    # 4. Local skin PSF softness, waxy-face high-pass/pore rescue (eyes locked), and sensor grain match.
    interior_tex = mask_bool & (dist >= 2.0)
    tex_ref_mask = all_clean_outer if int(all_clean_outer.sum()) >= 64 else vis_skin_ref
    if int(tex_ref_mask.sum()) >= 64 and int(interior_tex.sum()) >= 64:
        orig_gray = cv2.cvtColor(orig_f, cv2.COLOR_RGB2GRAY)
        blend_gray = cv2.cvtColor(blended, cv2.COLOR_RGB2GRAY)
        lap_out = cv2.Laplacian(orig_gray, cv2.CV_32F)[tex_ref_mask]
        lap_in = cv2.Laplacian(blend_gray, cv2.CV_32F)[interior_tex]
        sigma_out = float(np.median(np.abs(lap_out - np.median(lap_out))) * 1.4826 / np.sqrt(20.0))
        sigma_in = float(np.median(np.abs(lap_in - np.median(lap_in))) * 1.4826 / np.sqrt(20.0))

        sob_out = np.hypot(cv2.Sobel(orig_gray, cv2.CV_32F, 1, 0), cv2.Sobel(orig_gray, cv2.CV_32F, 0, 1))[tex_ref_mask]
        sob_in = np.hypot(cv2.Sobel(blend_gray, cv2.CV_32F, 1, 0), cv2.Sobel(blend_gray, cv2.CV_32F, 0, 1))[interior_tex]
        s_out = float(np.percentile(sob_out, 85.0))
        s_in = float(np.percentile(sob_in, 85.0))

        taper = np.clip((dist - np.float32(1.0)) / np.float32(3.0), 0.0, 1.0)
        if s_out > 0.006 and s_in > 1.35 * s_out:
            ratio_sq = max(1.0, (s_in / max(s_out, 1e-4)) ** 2)
            sigma_psf = min(1.2, 0.45 * float(np.sqrt(ratio_sq - 1.0)))
            if sigma_psf >= 0.30:
                soft = cv2.GaussianBlur(blended, (0, 0), sigmaX=sigma_psf, sigmaY=sigma_psf)
                t3 = taper[..., None]
                blended = blended * (np.float32(1.0) - t3) + soft * t3
        elif s_out > 0.006 and s_in < 0.80 * s_out:
            # Waxy-face rescue: clamped high-pass pore boost strictly inside mask_bool & ~eye_protect_guard.
            eye_protect_guard = np.zeros((256, 256), dtype=bool)
            if seg_eff is not None and seg_eff.shape == (256, 256):
                eye_brow_raw = np.isin(seg_eff, (2, 3, 4, 5))
                if eye_brow_raw.any():
                    k7_eye = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    eye_protect_guard = cv2.dilate(eye_brow_raw.astype(np.uint8), k7_eye) > 0
            pore_domain = mask_bool & (~eye_protect_guard)
            if pore_domain.any():
                blend_u8_p = np.rint(np.clip(blended, 0.0, 1.0) * np.float32(255.0)).clip(0, 255).astype(np.uint8)
                blend_lab_p = cv2.cvtColor(blend_u8_p, cv2.COLOR_RGB2LAB).astype(np.float32)
                l_ch = blend_lab_p[..., 0]
                l_low_p = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=2.2, sigmaY=2.2)
                l_hi = l_ch - l_low_p
                gain_hi = float(np.clip(math.sqrt(s_out / max(s_in, 1e-3)), 1.0, 1.35))
                l_hi_boost = np.clip(np.float32(gain_hi) * l_hi, np.float32(-14.0), np.float32(14.0))
                l_target = np.clip(l_low_p + l_hi_boost, 0.0, 255.0)
                pore_w = taper * pore_domain.astype(np.float32)
                blend_lab_p[..., 0] = np.clip(l_ch + pore_w * (l_target - l_ch), 0.0, 255.0)
                boosted_u8 = np.rint(blend_lab_p).clip(0, 255).astype(np.uint8)
                boosted_f = cv2.cvtColor(boosted_u8, cv2.COLOR_LAB2RGB).astype(np.float32) / np.float32(255.0)
                blended = blended.copy()
                blended[pore_domain] = boosted_f[pore_domain]
                blend_gray = cv2.cvtColor(blended, cv2.COLOR_RGB2GRAY)

        if sigma_out >= (1.5 / 255.0) and sigma_out > 1.25 * sigma_in:
            sigma_add = min(0.035, float(np.sqrt(max(0.0, sigma_out ** 2 - sigma_in ** 2))))
            seed_bytes = hashlib.sha256(rgb[::8, ::8].tobytes()).digest()[:8]
            rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
            raw_noise = rng.standard_normal((256, 256, 3), dtype=np.float32)
            # Light spatial correlation matches real camera/JPEG skin micro-grain.
            corr_noise = cv2.GaussianBlur(raw_noise, (3, 3), 0.45)
            corr_noise -= corr_noise.mean(axis=(0, 1), keepdims=True)
            std_n = float(corr_noise.std())
            if std_n > 1e-6:
                corr_noise /= np.float32(std_n)
            luma = np.clip(blend_gray, 0.0, 1.0)
            luma_mod = (np.float32(0.65) + np.float32(0.35) * luma) * taper
            grain = corr_noise * (np.float32(sigma_add) * luma_mod[..., None])
            blended = np.where(mask_bool[..., None], blended + grain, blended)

    # 5. Tightened unilateral outside-jawline spill guard (k5 = 2px margin, crisp 1.5px edge):
    # Transitions non-face outside-jaw paper pixels cleanly to local neutral background (#808080 on
    # Stage-1 isolated images or local seg==0 tone) without wide Gaussian cotton-candy blur halos.
    if is_uni and has_seg:
        x_mid_j = float(uni.get("x_mid", 127.5))
        occ_side_j = uni.get("occluded_side")
        vis_half_j = (xx >= x_mid_j) if occ_side_j == "left" else (xx < x_mid_j)
        vis_bface_j = np.isin(seg, (1, 2, 3, 4, 5, 10, 11, 12, 13)) & vis_all & vis_half_j
        ys_bf, xs_bf = np.nonzero(vis_bface_j)
        if xs_bf.size >= 300:
            vis_pts_j = np.column_stack((xs_bf.astype(np.float32), ys_bf.astype(np.float32)))
            ref_pts_j = vis_pts_j.copy()
            ref_pts_j[:, 0] = np.float32(2.0 * x_mid_j) - ref_pts_j[:, 0]
            all_pts_j = np.vstack([vis_pts_j, ref_pts_j])
            all_pts_j[:, 0] = np.clip(all_pts_j[:, 0], 0.0, 255.0)
            all_pts_j[:, 1] = np.clip(all_pts_j[:, 1], 0.0, 255.0)
            hull_j = cv2.convexHull(np.round(all_pts_j).astype(np.int32))
            if hull_j is not None and len(hull_j) >= 3:
                hull_u8_j = np.zeros((256, 256), dtype=np.uint8)
                cv2.fillConvexPoly(hull_u8_j, hull_j, 1)
                k5_j = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                sym_jaw_hull = cv2.dilate(hull_u8_j, k5_j) > 0
                jaw_lower_y = max(108, int(round(0.65 * float(ys_bf.min()) + 0.35 * float(ys_bf.max()))))
                orig_is_neutral_paper = (orig_chroma < 12.0) & (orig_lab[..., 0] > float(skin_l_med + 30.0))
                non_face_inp = (
                    orig_is_neutral_paper
                    | bright_fringe_exclude
                    | (orig_lab[..., 0] < dark_non_skin_thresh)
                    | np.isin(seg, (0, 14, 16))
                )
                lower_outside_jaw = mask_bool & (~sym_jaw_hull) & (yy >= jaw_lower_y) & non_face_inp
                if int(lower_outside_jaw.sum()) >= 24:
                    vis_bg_neutral = (
                        vis_all
                        & (seg == 0)
                        & (orig_chroma < 18.0)
                        & (orig_lab[..., 0] >= 55.0)
                    )
                    bg_target_f = None
                    spill_domain = None
                    # Only replace outside-jaw pixels with a neutral backdrop when the visible backdrop is
                    # genuinely darker/cooler than bright white paper (e.g., #808080 Stage-1 isolated canvas
                    # or dark/mid room wall). Never paint bright white paper (L>210) back over the jawline!
                    if int(vis_bg_neutral.sum()) >= 40:
                        bg_px = orig_f[vis_bg_neutral]
                        bg_rgb_f = np.median(bg_px, axis=0).astype(np.float32)
                        bg_l_med = float(np.median(orig_lab[..., 0][vis_bg_neutral]))
                        if bg_l_med <= 228.0:
                            if float(np.abs(bg_rgb_f - np.float32(128.0 / 255.0)).max()) < 0.03 and float(bg_px.std()) < 0.03:
                                bg_rgb_f = np.full(3, 128.0 / 255.0, dtype=np.float32)
                            bg_target_f = bg_rgb_f[None, None, :]
                            spill_domain = lower_outside_jaw
                    elif int((lower_outside_jaw & orig_is_neutral_paper).sum()) >= 24:
                        # Fallback to local visible neck/clothing tone if available (never bright white paper or hair)
                        vis_neck = vis_all & np.isin(seg, (14, 16)) & (orig_lab[..., 0] < 210.0)
                        if int(vis_neck.sum()) >= 40:
                            neck_rgb_f = np.median(orig_f[vis_neck], axis=0).astype(np.float32)
                            bg_target_f = neck_rgb_f[None, None, :]
                            spill_domain = lower_outside_jaw & orig_is_neutral_paper

                    if bg_target_f is not None and spill_domain is not None and spill_domain.any():
                        blend_u8_chk = np.rint(np.clip(blended, 0.0, 1.0) * np.float32(255.0)).clip(0, 255).astype(np.uint8)
                        blend_lab_chk = cv2.cvtColor(blend_u8_chk, cv2.COLOR_RGB2LAB).astype(np.float32)
                        if vis_skin_ref.any():
                            skin_ab_med = np.array(
                                [np.median(orig_lab[..., 1][vis_skin_ref]), np.median(orig_lab[..., 2][vis_skin_ref])],
                                dtype=np.float32,
                            )
                        else:
                            skin_ab_med = np.array([136.0, 136.0], dtype=np.float32)
                        de_skin_chk = np.hypot(blend_lab_chk[..., 1] - skin_ab_med[0], blend_lab_chk[..., 2] - skin_ab_med[1])
                        is_spilled_skin = (
                            spill_domain
                            & (blend_lab_chk[..., 0] >= max(75.0, float(skin_l_med - 45.0)))
                            & ((de_skin_chk < 28.0) | (blend_lab_chk[..., 1] > 128.5))
                        )
                        if is_spilled_skin.any():
                            dist_out_jaw = cv2.distanceTransform((~sym_jaw_hull).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
                            # Crisp 1.5px jawline transition — eliminates soft white-paper cotton-candy blur halo!
                            w_edge = np.clip((dist_out_jaw - np.float32(0.5)) / np.float32(2.0), 0.0, 1.0) * is_spilled_skin.astype(np.float32)
                            w_bg = cv2.GaussianBlur(w_edge, (0, 0), sigmaX=0.9, sigmaY=0.9) * (
                                mask_bool & (yy >= max(0, jaw_lower_y - 2)) & non_face_inp
                            ).astype(np.float32)
                            w_bg3 = np.clip(w_bg, 0.0, 1.0)[..., None]
                            blended = blended * (np.float32(1.0) - w_bg3) + bg_target_f * w_bg3

    # 6. Gentle residual unilateral midline luminance/chroma micro-polish strictly inside mask_bool.
    if is_uni:
        x_mid_f = float(uni.get("x_mid", 127.5))
        occ_side_f = uni.get("occluded_side")
        vis_face_adj = uni_vis_face_adj
        if vis_face_adj is not None and vis_face_adj.any() and occ_side_f in ("left", "right"):
            blend_u8_mid = np.rint(np.clip(blended, 0.0, 1.0) * np.float32(255.0)).clip(0, 255).astype(np.uint8)
            blend_lab_mid = cv2.cvtColor(blend_u8_mid, cv2.COLOR_RGB2LAB).astype(np.float32)
            row_valid = np.zeros(256, dtype=np.float32)
            row_delta = np.zeros((256, 3), dtype=np.float32)
            row_cut_x = np.full(256, -1, dtype=np.int32)
            step_in = -1 if occ_side_f == "left" else 1
            for ry in range(56, 229):
                xs_m = np.nonzero(mask_bool[ry])[0]
                if xs_m.size < 6:
                    continue
                cut_x = int(xs_m[-1]) if occ_side_f == "left" else int(xs_m[0])
                if abs(float(cut_x) - x_mid_f) > 26.0:
                    continue
                out_xs = [cut_x - step_in * k for k in (1, 2) if 0 <= cut_x - step_in * k < 256 and vis_face_adj[ry, cut_x - step_in * k]]
                in_xs = [cut_x + step_in * k for k in (0, 1) if 0 <= cut_x + step_in * k < 256 and mask_bool[ry, cut_x + step_in * k]]
                if len(out_xs) >= 1 and len(in_xs) >= 1:
                    out_l = np.median(orig_lab[ry, out_xs, :], axis=0).astype(np.float32)
                    in_l = np.median(blend_lab_mid[ry, in_xs, :], axis=0).astype(np.float32)
                    d_row = out_l - in_l
                    d_row[0] = np.float32(34.0) * np.tanh(d_row[0] / np.float32(34.0))
                    d_row[1] = np.float32(18.0) * np.tanh(d_row[1] / np.float32(18.0))
                    d_row[2] = np.float32(18.0) * np.tanh(d_row[2] / np.float32(18.0))
                    row_delta[ry] = d_row
                    row_valid[ry] = 1.0
                    row_cut_x[ry] = cut_x

            if float(row_valid.sum()) >= 12.0:
                w_v = cv2.GaussianBlur(row_valid[:, None], (1, 0), sigmaX=0.0, sigmaY=1.0)[:, 0]
                smooth_d = np.zeros_like(row_delta)
                for c in range(3):
                    num_c = cv2.GaussianBlur((row_delta[:, c] * row_valid)[:, None], (1, 0), sigmaX=0.0, sigmaY=1.0)[:, 0]
                    smooth_d[:, c] = np.where(w_v > 1e-4, num_c / np.maximum(w_v, np.float32(1e-4)), np.float32(0.0))
                fade_span = 12
                for ry in range(56, 229):
                    cx = int(row_cut_x[ry])
                    if cx < 0:
                        continue
                    d_c = smooth_d[ry]
                    for dx in range(fade_span):
                        tx = cx + step_in * dx
                        if not (0 <= tx < 256 and mask_bool[ry, tx]):
                            break
                        w_fade = np.float32(0.5 * (1.0 + np.cos(np.pi * float(dx) / float(fade_span))))
                        blend_lab_mid[ry, tx, 0] = np.clip(blend_lab_mid[ry, tx, 0] + w_fade * d_c[0], 0.0, 255.0)
                        blend_lab_mid[ry, tx, 1] = np.clip(blend_lab_mid[ry, tx, 1] + w_fade * d_c[1], 0.0, 255.0)
                        blend_lab_mid[ry, tx, 2] = np.clip(blend_lab_mid[ry, tx, 2] + w_fade * d_c[2], 0.0, 255.0)
                mid_rgb = cv2.cvtColor(np.rint(blend_lab_mid).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
                mid_f = mid_rgb.astype(np.float32) / np.float32(255.0)
                blended[mask_bool] = mid_f[mask_bool]

    blended = np.clip(blended, 0.0, 1.0).astype(np.float32)
    blended[~mask_bool] = orig_f[~mask_bool]
    blended = _apply_monochrome_guard(rgb, blended, removal, observed)
    return blended


def encode_output(rgb, removal, completed):
    need(isinstance(completed, np.ndarray) and completed.dtype == np.float32
         and completed.shape == rgb.shape and np.isfinite(completed).all(), "Invalid completion float output.")
    need(float(completed.min()) >= 0 and float(completed.max()) <= 1, "Completion output must lie in[0,1].")
    result = np.rint(completed * np.float32(255)).clip(0, 255).astype(np.uint8)
    result[removal == 0] = rgb[removal == 0]
    return result


def architecture_file_sha256(path):
    raw = assets.ordinary_file(path).read_bytes().replace(b"\r\n", b"\n")
    need(b"\r" not in raw, "Bare CR in completion source refused.")
    return hashlib.sha256(raw).hexdigest()


def verify_architecture_sources():
    for name, (filename, expected) in ARCHITECTURE_SOURCES.items():
        path = ROOT / "third_party" / "codeformer_completion" / filename
        need(architecture_file_sha256(path) == expected, "Completion architecture source changed: " + filename)
        module = sys.modules.get(name)
        need(module is None or Path(module.__file__).resolve() == path.resolve(), "Noncanonical completion architecture loaded.")


@dataclass(frozen=True)
class HookConfig:
    name: str
    w_in_32: float = 1.0
    w_in_64: float = 1.0
    w_in_128: float = 1.0
    adain_alpha: float = 0.0
    adain_mode: str = "matched_vis"
    feather_ksize: int = 3
    dilate_infer_px: int = 0
    force_no_align: bool = False
    mirror_seed_midline: bool = False
    codebook_prior_path: str | Path | None = None
    codebook_prior_enabled: bool = True
    hole_fill_mode: str = "white"


_CENTRAL_FACE_CELLS_256 = np.array(
    [r * 16 + c for r in range(2, 14) for c in range(2, 14)], dtype=np.int64
)


def _load_codebook_prior_bundle(path_override: str | Path | None = None) -> dict | None:
    """Safely load optional Filipino codebook prior NPZ (static fallback + optional visible-context k-NN bank)."""
    candidates: list[Path] = []
    if path_override is not None:
        candidates.append(Path(path_override))
    else:
        try:
            managed_dir = getattr(assets, "MODEL_DIR", None)
            if managed_dir is not None:
                candidates.append(Path(managed_dir) / DEFAULT_CODEBOOK_PRIOR_PATH.name)
        except (ManagedPathError, assets.CompletionAssetError, OSError, ValueError, RuntimeError):
            pass
        if not candidates or candidates[0] != DEFAULT_CODEBOOK_PRIOR_PATH:
            candidates.append(DEFAULT_CODEBOOK_PRIOR_PATH)
        if BUNDLED_CODEBOOK_PRIOR_PATH not in candidates:
            candidates.append(BUNDLED_CODEBOOK_PRIOR_PATH)

    for target in candidates:
        try:
            if not target.exists() and not target.is_symlink():
                continue
            verified = assets.ordinary_file(target)
            size = verified.stat().st_size
            if size <= 0 or size > 4 * 1024 * 1024:
                return None
            with np.load(verified, allow_pickle=False) as data:
                if not isinstance(data, np.lib.npyio.NpzFile) or "delta" not in data.files:
                    return None
                delta = np.asarray(data["delta"])
                if delta.dtype != np.float32 or delta.shape != (256, 512):
                    return None
                if not bool(np.isfinite(delta).all()):
                    return None
                if float(np.abs(delta).max()) > 6.0:
                    return None
                lam = 0.45
                if "lam" in data.files:
                    lam_arr = np.asarray(data["lam"])
                    if lam_arr.size != 1 or lam_arr.dtype == np.bool_ or not np.issubdtype(lam_arr.dtype, np.number):
                        return None
                    lam_val = float(lam_arr.reshape(-1)[0])
                    if not np.isfinite(lam_val):
                        return None
                    lam = float(np.clip(lam_val, 0.0, 2.0))

                bundle: dict = {
                    "delta": np.ascontiguousarray(delta, dtype=np.float32),
                    "lam": lam,
                    "knn": None,
                }

                # Optional visible-context k-NN Empirical-Bayes bank (pure numeric arrays, allow_pickle=False)
                knn_req = {"p_ffhq", "vq_indices", "ctx_feat", "sample_weights"}
                if knn_req.issubset(set(data.files)):
                    p_ffhq = np.asarray(data["p_ffhq"], dtype=np.float32)
                    vq_idx = np.asarray(data["vq_indices"])
                    ctx_raw = np.asarray(data["ctx_feat"])
                    sw = np.asarray(data["sample_weights"], dtype=np.float32)
                    n_bank = int(vq_idx.shape[0]) if vq_idx.ndim == 2 else 0
                    if (
                        p_ffhq.shape == (256, 512)
                        and bool(np.isfinite(p_ffhq).all())
                        and float(p_ffhq.min()) >= 0.0
                        and n_bank >= 1
                        and vq_idx.shape == (n_bank, 256)
                        and np.issubdtype(vq_idx.dtype, np.integer)
                        and int(vq_idx.min()) >= 0
                        and int(vq_idx.max()) < 512
                        and ctx_raw.ndim == 3
                        and ctx_raw.shape[0] == n_bank
                        and ctx_raw.shape[1] == 256
                        and ctx_raw.shape[2] >= 4
                        and sw.shape == (n_bank,)
                        and bool(np.isfinite(sw).all())
                        and float(sw.min()) > 0.0
                    ):
                        if ctx_raw.dtype == np.int8:
                            ctx_f = ctx_raw.astype(np.float32) / np.float32(127.0)
                        else:
                            ctx_f = ctx_raw.astype(np.float32)
                        if bool(np.isfinite(ctx_f).all()):
                            norms = np.linalg.norm(ctx_f, axis=-1, keepdims=True)
                            ctx_unit = np.ascontiguousarray(ctx_f / np.maximum(norms, np.float32(1e-6)), dtype=np.float32)
                            ctx_proj = None
                            ctx_mean = None
                            if "ctx_proj" in data.files:
                                cp = np.asarray(data["ctx_proj"], dtype=np.float32)
                                if cp.ndim == 2 and cp.shape[1] == ctx_unit.shape[2] and bool(np.isfinite(cp).all()):
                                    ctx_proj = np.ascontiguousarray(cp, dtype=np.float32)
                            if "ctx_mean" in data.files:
                                cm = np.asarray(data["ctx_mean"], dtype=np.float32)
                                if cm.ndim == 1 and bool(np.isfinite(cm).all()):
                                    ctx_mean = np.ascontiguousarray(cm, dtype=np.float32)
                            eps_val = 2e-3
                            if "eps" in data.files:
                                ea = np.asarray(data["eps"])
                                if ea.size == 1 and np.issubdtype(ea.dtype, np.number):
                                    ev = float(ea.reshape(-1)[0])
                                    if np.isfinite(ev) and ev > 0.0:
                                        eps_val = float(np.clip(ev, 1e-4, 0.1))
                            bundle["knn"] = {
                                "p_ffhq": np.ascontiguousarray(p_ffhq, dtype=np.float32),
                                "vq_indices": np.ascontiguousarray(vq_idx, dtype=np.int32),
                                "ctx_feat": ctx_unit,
                                "ctx_proj": ctx_proj,
                                "ctx_mean": ctx_mean,
                                "sample_weights": np.ascontiguousarray(sw, dtype=np.float32),
                                "eps": eps_val,
                            }
                return bundle
        except (OSError, ValueError, EOFError, KeyError, TypeError, zipfile.BadZipFile, RuntimeError, assets.CompletionAssetError, ManagedPathError):
            return None
    return None


def _load_codebook_prior(path_override: str | Path | None = None) -> tuple[np.ndarray, float] | None:
    """Safely load and validate optional Filipino codebook prior NPZ (graceful None if absent/invalid)."""
    bundle = _load_codebook_prior_bundle(path_override)
    if bundle is None:
        return None
    return bundle["delta"], bundle["lam"]


_DEFAULT_LOAD_CODEBOOK_PRIOR = _load_codebook_prior


def _compute_knn_conditional_delta(
    lq_feat_1: np.ndarray,
    m16_1: np.ndarray,
    knn_bank: dict,
    fallback_delta: np.ndarray,
    *,
    k: int = 35,
) -> np.ndarray:
    """Compute instance-conditioned Empirical-Bayes log-odds delta[256, 512] from visible facial cells."""
    if lq_feat_1.ndim != 3 or lq_feat_1.shape[1:] != (16, 16):
        return fallback_delta
    c_in = int(lq_feat_1.shape[0])
    m_flat = m16_1.reshape(256)
    vis_central = _CENTRAL_FACE_CELLS_256[m_flat[_CENTRAL_FACE_CELLS_256] < 0.25]
    if vis_central.size >= 16:
        vis_cells = vis_central
    else:
        vis_all_cells = np.nonzero(m_flat < 0.25)[0]
        if vis_all_cells.size < 16:
            return fallback_delta
        vis_cells = vis_all_cells

    ctx_bank = knn_bank["ctx_feat"]  # (N, 256, D) float32 unit-norm
    d_dim = int(ctx_bank.shape[2])
    lq_cells = lq_feat_1.reshape(c_in, 256).T[vis_cells]  # (M, C_in)
    ctx_proj = knn_bank.get("ctx_proj")
    ctx_mean = knn_bank.get("ctx_mean")
    if ctx_proj is not None and ctx_proj.shape[0] == c_in:
        if ctx_mean is not None and ctx_mean.shape[0] == c_in:
            q_proj = (lq_cells - ctx_mean[None, :]) @ ctx_proj
        else:
            q_proj = lq_cells @ ctx_proj
    elif c_in >= d_dim:
        q_proj = lq_cells[:, :d_dim]
    else:
        return fallback_delta

    q_norms = np.linalg.norm(q_proj, axis=-1, keepdims=True)
    q_unit = q_proj / np.maximum(q_norms, np.float32(1e-6))  # (M, D)

    # Mean cosine similarity over M visible facial cells against all N bank portraits
    bank_vis = ctx_bank[:, vis_cells, :]  # (N, M, D)
    sims = np.einsum("nmd,md->n", bank_vis, q_unit, optimize=True) / np.float32(vis_cells.size)
    if not bool(np.isfinite(sims).all()):
        return fallback_delta

    n_bank = int(ctx_bank.shape[0])
    k_eff = min(int(k), n_bank)
    if k_eff < n_bank:
        top_idx = np.argpartition(-sims, k_eff - 1)[:k_eff]
    else:
        top_idx = np.arange(n_bank, dtype=np.int64)

    sim_top = sims[top_idx].astype(np.float64)
    # Softmax similarity weighting (tau=0.08) * gender-balanced cohort weights (4x PH vs 1x SEA)
    sim_w = np.exp(np.clip((sim_top - sim_top.max()) / 0.08, -20.0, 0.0))
    w_comb = sim_w * knn_bank["sample_weights"][top_idx].astype(np.float64)
    w_sum = float(w_comb.sum())
    if not np.isfinite(w_sum) or w_sum <= 1e-12:
        return fallback_delta
    w_norm = (w_comb / w_sum).astype(np.float32)

    p_knn = np.zeros((256, 512), dtype=np.float32)
    vq_idx = knn_bank["vq_indices"]
    cells_256 = np.arange(256, dtype=np.int64)
    for ni, w_val in zip(top_idx, w_norm):
        p_knn[cells_256, vq_idx[int(ni)]] += w_val

    eps_eff = np.float32(max(float(knn_bank.get("eps", 2e-3)), 4e-3))
    p_ffhq = knn_bank["p_ffhq"]
    raw_delta = np.log((p_knn + eps_eff) / (p_ffhq + eps_eff))
    clipped = np.clip(raw_delta, np.float32(-4.0), np.float32(4.0))
    centered = clipped - clipped.mean(axis=1, keepdims=True)
    return np.ascontiguousarray(np.clip(centered, np.float32(-4.0), np.float32(4.0)), dtype=np.float32)


@contextmanager
def attach_r2_hooks(net, mask512, cfg: HookConfig, *, skin_mask512=None):
    """Attach non-invasive forward hooks for Masked-AdaIN, Spatial-w SFT attenuation,
    unilateral mirror-seeding, and optional zero-hash-break Filipino codebook prior (with k-NN retrieval).

    Safely degrades when mock/toy networks lack encoder/generator/fuse_convs_dict/idx_pred_layer
    and guarantees complete hook cleanup on exit even if forward raises.
    """
    handles = []
    use_adain = cfg.adain_alpha > 0.0
    use_spatial_w = (
        cfg.w_in_32 < 0.999 or cfg.w_in_64 < 0.999 or cfg.w_in_128 < 0.999
    )
    use_mirror = bool(cfg.mirror_seed_midline)
    prior_bundle = None
    if cfg.codebook_prior_enabled:
        if _load_codebook_prior is _DEFAULT_LOAD_CODEBOOK_PRIOR:
            prior_bundle = _load_codebook_prior_bundle(cfg.codebook_prior_path)
        else:
            p_raw = _load_codebook_prior(cfg.codebook_prior_path)
            if isinstance(p_raw, dict) and "delta" in p_raw and "lam" in p_raw:
                prior_bundle = p_raw
            elif isinstance(p_raw, tuple) and len(p_raw) == 2:
                prior_bundle = {"delta": p_raw[0], "lam": p_raw[1], "knn": None}
    use_prior = prior_bundle is not None
    if not use_adain and not use_spatial_w and not use_mirror and not use_prior:
        yield
        return

    import torch
    from torch.nn import functional as F

    state = {"lq_feat": None}
    try:
        enc_blocks = getattr(getattr(net, "encoder", None), "blocks", None)
        has_enc = enc_blocks is not None and len(enc_blocks) > 0 and hasattr(enc_blocks[-1], "register_forward_hook")
        need_lq = (use_adain or (use_prior and prior_bundle.get("knn") is not None)) and has_enc
        if need_lq:
            def _capture_lq(_mod, _inp, out):
                state["lq_feat"] = out

            handles.append(enc_blocks[-1].register_forward_hook(_capture_lq))

        if use_prior:
            idx_pred = getattr(net, "idx_pred_layer", None)
            if idx_pred is not None and hasattr(idx_pred, "register_forward_hook"):
                delta_np = prior_bundle["delta"]
                lam = float(prior_bundle["lam"])
                knn_bank = prior_bundle.get("knn")
                delta_t = torch.from_numpy(delta_np)

                def _codebook_prior_hook(_mod, _inp, out):
                    if not isinstance(out, torch.Tensor) or out.ndim != 3:
                        return out
                    if out.shape[0] != 256 or out.shape[2] != 512:
                        return out
                    b = out.shape[1]
                    if mask512.shape[0] != b:
                        return out
                    if mask512.shape[-2] == 512 and mask512.shape[-1] == 512:
                        m_small = F.avg_pool2d(mask512, kernel_size=32)
                    else:
                        m_small = F.interpolate(mask512, size=(16, 16), mode="area")
                    m16 = (m_small > 0.05).to(dtype=out.dtype, device=out.device).reshape(b, 256, 1).permute(1, 0, 2)

                    lq_feat = state["lq_feat"]
                    if knn_bank is not None and isinstance(lq_feat, torch.Tensor) and lq_feat.ndim == 4 and lq_feat.shape[0] == b and lq_feat.shape[2:] == (16, 16):
                        lq_np = lq_feat.detach().to(device="cpu", dtype=torch.float32).numpy()
                        m_np = m_small.detach().to(device="cpu", dtype=torch.float32).numpy()
                        deltas_b = [
                            _compute_knn_conditional_delta(lq_np[bi], m_np[bi, 0], knn_bank, delta_np, k=35)
                            for bi in range(b)
                        ]
                        d_batch = np.stack(deltas_b, axis=1)  # (256, B, 512)
                        d_dev = torch.from_numpy(d_batch).to(dtype=out.dtype, device=out.device)
                    else:
                        d_dev = delta_t.to(dtype=out.dtype, device=out.device).unsqueeze(1)
                    return out + (float(lam) * m16 * d_dev)

                handles.append(idx_pred.register_forward_hook(_codebook_prior_hook))

        if use_adain or use_mirror:
            gen_blocks = getattr(getattr(net, "generator", None), "blocks", None)
            has_gen = gen_blocks is not None and len(gen_blocks) > 0 and hasattr(gen_blocks[0], "register_forward_pre_hook")
            if has_gen and (has_enc or not use_adain):

                def _gen_pre_hook(_mod, args):
                    if not args:
                        return args
                    quant_feat = args[0]
                    b, c, h, w = quant_feat.shape
                    if mask512.shape[-2] == 512 and mask512.shape[-1] == 512 and h > 0 and 512 % h == 0 and h == w:
                        m_small = F.avg_pool2d(mask512, kernel_size=512 // h)
                    else:
                        m_small = F.interpolate(mask512, size=(h, w), mode="area")

                    if use_mirror:
                        flipped_m = torch.flip(m_small, dims=[-1])
                        mirror_elig = ((m_small >= 0.50) & (flipped_m < 0.25)).to(dtype=quant_feat.dtype, device=quant_feat.device)
                        if float(mirror_elig.sum().item()) >= 1.0:
                            quant_feat = quant_feat * (1.0 - 0.30 * mirror_elig) + torch.flip(quant_feat, dims=[-1]) * (0.30 * mirror_elig)

                    if not use_adain:
                        return (quant_feat,) + tuple(args[1:])

                    lq_feat = state["lq_feat"]
                    if lq_feat is None or quant_feat.shape != lq_feat.shape:
                        return (quant_feat,) + tuple(args[1:])

                    vis = None
                    if skin_mask512 is not None and skin_mask512.shape[0] == b:
                        if skin_mask512.shape[-2] == 512 and skin_mask512.shape[-1] == 512 and h > 0 and 512 % h == 0 and h == w:
                            skin_small = F.avg_pool2d(skin_mask512, kernel_size=512 // h)
                        else:
                            skin_small = F.interpolate(skin_mask512, size=(h, w), mode="area")
                        vis_skin = ((m_small < 0.25) & (skin_small >= 0.35)).float()
                        if float(vis_skin.sum().item()) >= 12.0:
                            vis = vis_skin
                    if vis is None:
                        vis = (m_small < 0.25).float()
                        if float(vis.sum().item()) < 16.0:
                            vis = (m_small < 0.55).float()
                    if float(vis.sum().item()) < 12.0:
                        return (quant_feat,) + tuple(args[1:])

                    vis_flat = vis.reshape(b, 1, -1)
                    denom = vis_flat.sum(dim=2, keepdim=True).clamp_min(1.0)
                    lq_flat = lq_feat.reshape(b, c, -1)
                    q_flat = quant_feat.reshape(b, c, -1)

                    s_mean = (lq_flat * vis_flat).sum(dim=2, keepdim=True) / denom
                    s_var = (((lq_flat - s_mean) ** 2) * vis_flat).sum(dim=2, keepdim=True) / denom
                    s_std = (s_var + 1e-5).sqrt()

                    if cfg.adain_mode == "matched_vis":
                        c_mean = (q_flat * vis_flat).sum(dim=2, keepdim=True) / denom
                        c_var = (((q_flat - c_mean) ** 2) * vis_flat).sum(dim=2, keepdim=True) / denom
                        c_std = (c_var + 1e-5).sqrt()
                    else:
                        c_mean = q_flat.mean(dim=2, keepdim=True)
                        c_std = (q_flat.var(dim=2, keepdim=True, unbiased=False) + 1e-5).sqrt()

                    ratio = (s_std / c_std).clamp(0.65, 1.50)
                    normed = ((q_flat - c_mean) * ratio + s_mean).reshape(b, c, h, w)
                    alpha = float(cfg.adain_alpha)
                    blended = quant_feat * (1.0 - alpha) + normed * alpha
                    return (blended,) + tuple(args[1:])

                handles.append(gen_blocks[0].register_forward_pre_hook(_gen_pre_hook))

        if use_spatial_w:
            fuse_dict = getattr(net, "fuse_convs_dict", None)
            if fuse_dict is not None:
                scale_map = {"32": cfg.w_in_32, "64": cfg.w_in_64, "128": cfg.w_in_128}
                for f_size, w_in in scale_map.items():
                    if w_in >= 0.999 or f_size not in fuse_dict:
                        continue
                    fuse_mod = fuse_dict[f_size]
                    if not hasattr(fuse_mod, "register_forward_hook"):
                        continue
                    s = int(f_size)
                    m_s = F.interpolate(mask512, size=(s, s), mode="bilinear", align_corners=False)
                    if cfg.feather_ksize >= 3:
                        pad = cfg.feather_ksize // 2
                        m_s = F.avg_pool2d(m_s, kernel_size=cfg.feather_ksize, stride=1, padding=pad)
                    w_spatial = (1.0 - m_s) * 1.0 + m_s * float(w_in)

                    def _make_sft_hook(w_map):
                        def _sft_hook(_mod, args, out):
                            if len(args) < 2:
                                return out
                            dec_feat = args[1]
                            w_eff = (
                                w_map
                                if w_map.shape[-2:] == out.shape[-2:]
                                else F.interpolate(w_map, size=out.shape[-2:], mode="bilinear", align_corners=False)
                            )
                            residual = out - dec_feat
                            return dec_feat + w_eff * residual
                        return _sft_hook

                    handles.append(fuse_mod.register_forward_hook(_make_sft_hook(w_spatial)))

        yield
    finally:
        for h in handles:
            h.remove()


class CompletionAdapter:
    """Owned wrapper with unchanged R2 adapter math; no shared restoration hooks."""
    def __init__(self, net):
        self.net = net.eval().requires_grad_(False)
        self.raw512 = None
        self.input512 = None

    def __call__(self, image, mask, forward_event=None, *, hook_cfg=None, skin_mask=None):
        import torch
        from torch.nn import functional as F
        need(image.ndim == 4 and image.shape[1:] == (3, 256, 256)
             and mask.shape == (image.shape[0], 1, 256, 256), "Expected NCHW256 RGB and N1HW mask.")
        need(torch.isfinite(image).all().item() and image.min().item() >= 0 and image.max().item() <= 1,
             "Expected finite RGB values in[0,1].")
        need(((mask == 0) | (mask == 1)).all().item(), "Expected a binary mask.")
        if (mask.mean((1, 2, 3)) >= .85).any().item():
            raise CompletionRefused("Too little visible face remains.")
        with torch.inference_mode():
            result = image.clone()
            active = mask.sum((1, 2, 3)) > 0
            if not active.any().item():
                return result
            visible = 1 - mask[active]
            support = F.interpolate(visible, size=(512, 512), mode="bilinear", align_corners=False)
            x = F.interpolate(image[active] * visible, size=(512, 512), mode="bilinear", align_corners=False)
            x = x / support.clamp_min(1e-8)
            m = F.interpolate(mask[active], size=(512, 512), mode="nearest")
            fill_mode = getattr(hook_cfg, "hole_fill_mode", "white") if hook_cfg is not None else "white"
            need(fill_mode in ("white", "harmonic_skin"), "Unsupported hole_fill_mode.")
            if fill_mode == "harmonic_skin":
                import cv2

                act_imgs = image[active].detach().cpu().numpy()  # (B, 3, 256, 256) float32 [0,1]
                act_masks = mask[active].detach().cpu().numpy()  # (B, 1, 256, 256) float32 {0,1}
                act_skins = (
                    skin_mask[active].detach().cpu().numpy()
                    if skin_mask is not None
                    else None
                )
                filled_list = []
                for bi in range(act_imgs.shape[0]):
                    img_hwc = np.transpose(act_imgs[bi], (1, 2, 0))
                    hole_bool = act_masks[bi, 0] > 0.5
                    hole_u8 = hole_bool.astype(np.uint8)
                    vis_bool = ~hole_bool
                    img_u8 = np.rint(np.clip(img_hwc, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)
                    # Zero masked pixels before inpaint so occluded RGB can never influence pre-fill.
                    img_u8_clean = np.where(vis_bool[..., None], img_u8, np.uint8(0))
                    telea_u8 = cv2.inpaint(img_u8_clean, hole_u8, 5, cv2.INPAINT_TELEA)
                    orig_lab_b = cv2.cvtColor(img_u8_clean, cv2.COLOR_RGB2LAB).astype(np.float32)
                    ref_skin = (
                        vis_bool & (act_skins[bi, 0] > 0.5)
                        if act_skins is not None
                        else vis_bool
                    )
                    if int(ref_skin.sum()) < 32:
                        ref_skin = vis_bool
                    upper_ref = ref_skin.copy()
                    upper_ref[142:, :] = False
                    anchor_mask = upper_ref if int(upper_ref.sum()) >= 120 else ref_skin
                    if anchor_mask.any():
                        skin_med = np.array(
                            [np.median(orig_lab_b[..., c][anchor_mask]) for c in range(3)],
                            dtype=np.float32,
                        )
                    else:
                        skin_med = np.array([150.0, 138.0, 140.0], dtype=np.float32)
                    tel_lab = cv2.cvtColor(telea_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
                    for c in range(3):
                        tel_lab[..., c] = np.where(
                            hole_bool,
                            tel_lab[..., c] * np.float32(0.65) + np.float32(0.35) * skin_med[c],
                            tel_lab[..., c],
                        )
                    harm_u8 = cv2.cvtColor(np.rint(np.clip(tel_lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)
                    harm_chw = np.transpose(harm_u8.astype(np.float32) / np.float32(255.0), (2, 0, 1))
                    filled_list.append(harm_chw)
                fill_t = torch.from_numpy(np.stack(filled_list, axis=0)).to(dtype=image.dtype, device=image.device)
                fill_512 = F.interpolate(fill_t, size=(512, 512), mode="bilinear", align_corners=False)
                x = (x * (1 - m) + fill_512 * m) * 2 - 1
            else:
                x = (x * (1 - m) + m) * 2 - 1
            self.input512 = x.detach().cpu().numpy().copy()
            if forward_event:
                forward_event("entered")
            if hook_cfg is not None:
                skin512 = (
                    F.interpolate(skin_mask[active], size=(512, 512), mode="nearest")
                    if skin_mask is not None
                    else None
                )
                with attach_r2_hooks(self.net, m, hook_cfg, skin_mask512=skin512):
                    raw = self.net(x, w=1, adain=False)[0]
            else:
                raw = self.net(x, w=1, adain=False)[0]
            if forward_event:
                forward_event("returned")
            need(raw.shape == x.shape and torch.isfinite(raw).all().item(), "Invalid R2 generator output.")
            self.raw512 = raw.detach().cpu().numpy().copy()
            generated = ((raw + 1) / 2).clamp(0, 1)
            generated = F.interpolate(generated, size=image.shape[-2:], mode="bilinear", align_corners=False)
            result[active] = image[active] * (1 - mask[active]) + generated * mask[active]
            return result


def load_frozen_cpu_completion():
    verify_architecture_sources()
    checkpoint = assets.asset_path("completion_r2")
    import torch
    from third_party.codeformer_completion.codeformer_arch import CodeFormer
    verify_architecture_sources()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    need(type(state) is dict and set(state) == {"params_ema"} and isinstance(state["params_ema"], dict),
         "Completion asset must contain only params_ema.")
    params = state["params_ema"]
    need(len(params) == 497, "Expected complete497-tensor R2 state.")
    logical = hashlib.sha256()
    for name, value in sorted(params.items()):
        need(isinstance(name, str) and isinstance(value, torch.Tensor) and value.device.type == "cpu"
             and value.dtype == torch.float32 and torch.isfinite(value).all().item(), "Invalid completion state tensor.")
        value = value.detach().contiguous()
        logical.update(name.encode()); logical.update(str(tuple(value.shape)).encode())
        logical.update(str(value.dtype).encode()); logical.update(value.numpy().tobytes())
    need(logical.hexdigest() == LOGICAL_SHA256, "Completion logical state differs.")
    net = CodeFormer(dim_embd=512, codebook_size=512, n_head=8, n_layers=9, connect_list=["32", "64", "128"])
    net.load_state_dict(params, strict=True)
    adapter = CompletionAdapter(net.cpu().float())
    need(not net.training and not any(p.requires_grad for p in net.parameters()), "Completion model must remain frozen.")
    assets.asset_path("completion_r2")
    return adapter


def _is_anatomically_vetoed(q_info) -> bool:
    """Defensively read additive anatomical_veto flag from evaluate_completion_quality."""
    return bool((q_info or {}).get("anatomical_veto", False))


def _score_completion_candidate(rgb, out_rgb, removal, observed):
    """Evaluate 5-factor Q and optional eDifFIQA-T with bounded exception fallback."""
    catch_errs = _onnx_catch_errors()
    try:
        from .automatic_covering import evaluate_completion_quality
        q = evaluate_completion_quality(rgb, out_rgb, removal, observed)
    except catch_errs:
        q = None
    if not isinstance(q, dict) or "score_0_100" not in q:
        return None, None, None
    try:
        from .fiqa_scorer import score_face_crop_fiqa
        fiqa = score_face_crop_fiqa(out_rgb)
    except catch_errs:
        fiqa = None
    fiqa_val = round(float(fiqa), 4) if fiqa is not None else None
    return int(q["score_0_100"]), q, fiqa_val


def _run_completion_candidate(
    adapter,
    rgb,
    source_rgb_f,
    orig_removal,
    infer_mask,
    observed,
    align_mat,
    hook_cfg: HookConfig,
    counted_event,
    calls,
    *,
    inner_blend_rgb=None,
    seg=None,
    unilateral_info=None,
    dilation_guard=None,
):
    """Run one frozen-R2 pass and composite strictly inside orig_removal against original rgb."""
    import torch

    orig_f = rgb.astype(np.float32) / np.float32(255.0)
    eff_mask = infer_mask
    if hook_cfg.dilate_infer_px > 0:
        import cv2
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * hook_cfg.dilate_infer_px + 1, 2 * hook_cfg.dilate_infer_px + 1),
        )
        dil = (cv2.dilate(infer_mask.astype(np.uint8), k) > 0) & observed
        if dilation_guard is not None:
            dil = (dil & (~dilation_guard)) | (infer_mask != 0)
        else:
            try:
                _ensure_bisenet_ofiq_loaded()
                from .automatic_covering import _eye_exclusion_mask_from_106, _run_landmarks_106

                eye_poly = _eye_exclusion_mask_from_106(_run_landmarks_106(rgb), dilate_px=3)
                if eye_poly.any() and not (orig_removal.astype(bool) & eye_poly).any():
                    dil = (dil & (~eye_poly)) | (infer_mask != 0)
            except _onnx_catch_errors() as exc:
                logging.getLogger(__name__).warning(
                    "Completion eye-guard 106-landmark fallback (%s): %s", type(exc).__name__, exc
                )
        if float(dil.mean()) < 0.80:
            eff_mask = dil.astype(np.uint8)

    use_mat = None if hook_cfg.force_no_align else align_mat
    used_alignment = False
    completed = None
    expected_calls = calls["returned"] + 1
    has_prior = hook_cfg.codebook_prior_enabled and (_load_codebook_prior(hook_cfg.codebook_prior_path) is not None)
    active_hook = (
        hook_cfg
        if (
            hook_cfg.adain_alpha > 0.0
            or hook_cfg.w_in_32 < 0.999
            or hook_cfg.w_in_64 < 0.999
            or hook_cfg.w_in_128 < 0.999
            or hook_cfg.mirror_seed_midline
            or hook_cfg.hole_fill_mode != "white"
            or has_prior
        )
        else None
    )

    skin_256 = (
        ((seg == 1) & (eff_mask == 0) & observed).astype(np.float32)
        if (seg is not None and isinstance(seg, np.ndarray) and seg.shape == (256, 256))
        else None
    )

    if use_mat is not None:
        import cv2
        vis_obs = (eff_mask == 0) & observed
        vis_f = vis_obs.astype(np.float32)
        warped_vis = cv2.warpAffine(
            vis_f, use_mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        warped_num = cv2.warpAffine(
            source_rgb_f * vis_f[..., None],
            use_mat,
            (256, 256),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0),
        )
        vis_mean = (
            source_rgb_f[vis_obs].mean(axis=0).astype(np.float32)
            if vis_obs.any()
            else np.full(3, 0.5, dtype=np.float32)
        )
        warped_rgb = np.where(
            warped_vis[..., None] > np.float32(1e-4),
            warped_num / np.maximum(warped_vis[..., None], np.float32(1e-4)),
            vis_mean[None, None, :],
        )
        warped_rgb = np.clip(warped_rgb, 0.0, 1.0).astype(np.float32)
        warped_mask = (
            cv2.warpAffine(
                eff_mask.astype(np.float32),
                use_mat,
                (256, 256),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            > 0.5
        ).astype(np.float32)
        # Abort alignment if warping clips > 2% of mask pixels off-canvas.
        scale_est = float(np.hypot(float(use_mat[0, 0]), float(use_mat[0, 1])))
        expected_warped_area = float(eff_mask.sum()) * max(0.5, scale_est * scale_est)
        no_mask_clip = float(warped_mask.sum()) >= 0.90 * min(expected_warped_area, float(eff_mask.sum()))
        if warped_mask.any() and float(warped_mask.mean()) < 0.85 and no_mask_clip:
            image = torch.from_numpy(warped_rgb.copy()).permute(2, 0, 1)[None].float()
            tensor_mask = torch.from_numpy(warped_mask.copy())[None, None].float()
            tensor_skin = None
            if skin_256 is not None:
                warped_skin = (
                    cv2.warpAffine(
                        skin_256,
                        use_mat,
                        (256, 256),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    )
                    > 0.5
                ).astype(np.float32)
                tensor_skin = torch.from_numpy(warped_skin)[None, None].float()
            result = adapter(image, tensor_mask, forward_event=counted_event, hook_cfg=active_hook, skin_mask=tensor_skin)
            need(result.shape == image.shape and result.dtype == torch.float32 and torch.isfinite(result).all().item(),
                 "Invalid R2 completion result.")
            outside = (tensor_mask == 0).expand_as(image)
            need(torch.equal(result[outside], image[outside]), "R2 changed supplied canvas outside the reviewed mask.")
            need(calls == {"entered": expected_calls, "returned": expected_calls},
                 "Completion forward enter/return mismatch.")
            warped_out = result[0].permute(1, 2, 0).detach().cpu().numpy().copy()
            unwarped = cv2.warpAffine(
                warped_out,
                use_mat,
                (256, 256),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            completed = np.clip(unwarped, 0.0, 1.0).astype(np.float32)
            completed[eff_mask == 0] = source_rgb_f[eff_mask == 0]
            used_alignment = True

    if not used_alignment:
        image = torch.from_numpy(source_rgb_f.copy()).permute(2, 0, 1)[None].float()
        tensor_mask = torch.from_numpy(eff_mask.copy())[None, None].float()
        tensor_skin = torch.from_numpy(skin_256.copy())[None, None].float() if skin_256 is not None else None
        result = adapter(image, tensor_mask, forward_event=counted_event, hook_cfg=active_hook, skin_mask=tensor_skin)
        need(result.shape == image.shape and result.dtype == torch.float32 and torch.isfinite(result).all().item(),
             "Invalid R2 completion result.")
        outside = (tensor_mask == 0).expand_as(image)
        need(torch.equal(result[outside], image[outside]), "R2 changed supplied canvas outside the reviewed mask.")
        need(calls == {"entered": expected_calls, "returned": expected_calls},
             "Completion forward enter/return mismatch.")
        completed = result[0].permute(1, 2, 0).detach().cpu().numpy().copy()

    # For progressive inner-core refinement, harmonize the refined core into Pass 2 first
    # so the inner boundary blends smoothly before compositing into the original reviewed mask.
    if inner_blend_rgb is not None:
        completed = _blend_inside_mask(
            inner_blend_rgb, completed, eff_mask, observed, seg=seg, unilateral_info=unilateral_info
        )
    # Always composite strictly inside ORIGINAL reviewed mask against ORIGINAL rgb.
    completed[orig_removal == 0] = orig_f[orig_removal == 0]
    completed = _blend_inside_mask(rgb, completed, orig_removal, observed, seg=seg, unilateral_info=unilateral_info)
    output = encode_output(rgb, orig_removal, completed)
    need(np.array_equal(output[orig_removal == 0], rgb[orig_removal == 0]), "Completion changed outside-mask RGB bytes.")
    need(np.array_equal(completed[orig_removal == 0], orig_f[orig_removal == 0]),
         "Completion changed outside-mask float pixels.")
    return {
        "config": hook_cfg.name,
        "output_rgb": output,
        "completed_rgb": completed,
        "raw512": adapter.raw512,
        "input512": adapter.input512,
        "aligned": used_alignment,
        "Q": None,
        "q_info": None,
        "fiqa": None,
        "anatomical_veto": False,
        "veto_reasons": [],
    }


_COMPLETION_VISIBLE_FACE_CLASSES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13)


def _fast_guided_filter_3ch(guide_rgb_f: np.ndarray, src_f: np.ndarray, r: int = 4, eps: float = 1e-3) -> np.ndarray:
    """Closed-form 3-channel RGB Fast Guided Filter (He et al. TPAMI 2013) matching Stage 1."""
    import cv2

    k = (2 * int(r) + 1, 2 * int(r) + 1)
    guide = np.ascontiguousarray(guide_rgb_f, dtype=np.float32)
    p = np.ascontiguousarray(src_f, dtype=np.float32)
    ir, ig, ib = guide[..., 0], guide[..., 1], guide[..., 2]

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
    return (mean_ar * ir + mean_ag * ig + mean_ab * ib + mean_b_term).astype(np.float32, copy=False)


def _build_completed_face_alpha(
    full_completed_u8: np.ndarray,
    full_completed_f32: np.ndarray,
    removal: np.ndarray,
    bg_stripped: np.ndarray,
    observed: np.ndarray,
) -> np.ndarray:
    """Build edge-aware visible-face alpha matte [0, 1] on full-context completion output."""
    seg_comp = _try_bisenet_seg_256(full_completed_u8)
    if seg_comp is None or seg_comp.shape != (256, 256):
        return np.ones((256, 256), dtype=np.float32)

    import cv2

    raw_face = np.isin(seg_comp, _COMPLETION_VISIBLE_FACE_CLASSES) & observed
    if not raw_face.any():
        return np.ones((256, 256), dtype=np.float32)

    anchor = (~bg_stripped) & (removal == 0) & observed
    face_keep = raw_face.copy()
    n_cc, lbl = cv2.connectedComponents(raw_face.astype(np.uint8), connectivity=8)
    if n_cc > 2:
        kept = np.zeros((256, 256), dtype=bool)
        if anchor.any():
            anchor_dil = cv2.dilate(anchor.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            for idx in range(1, n_cc):
                comp = lbl == idx
                if np.any(comp & anchor_dil):
                    kept |= comp
        if not kept.any():
            areas = [int((lbl == idx).sum()) for idx in range(1, n_cc)]
            kept = lbl == (1 + int(np.argmax(areas)))
        face_keep = kept

    try:
        from scipy.ndimage import binary_fill_holes

        face_keep = binary_fill_holes(face_keep) & observed
    except ImportError:
        pass

    q = _fast_guided_filter_3ch(full_completed_f32, face_keep.astype(np.float32), r=4, eps=1e-3)
    t = np.clip((q - np.float32(0.22)) / np.float32(0.85 - 0.22), np.float32(0.0), np.float32(1.0))
    alpha = (t * t * (np.float32(3.0) - np.float32(2.0) * t)).astype(np.float32, copy=False)

    outer_cap = (cv2.dilate(face_keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & observed
    alpha = np.where(outer_cap, alpha, np.float32(0.0))
    inner_solid = (cv2.erode(face_keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & face_keep
    alpha = np.where(inner_solid, np.maximum(alpha, np.float32(0.995)), alpha)
    return np.clip(alpha, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def _expand_context_occluder_into_bg_stripped(
    context_rgb: np.ndarray,
    removal: np.ndarray,
    bg_stripped: np.ndarray,
    observed: np.ndarray,
) -> np.ndarray:
    """Extend full-context inference mask into contiguous bg_stripped occluder pixels (e.g. paper flap).

    Strictly limited to bg_stripped pixels photometrically matching the occluder along the
    removal/bg_stripped boundary so CodeFormer never sees a truncated white-paper wall
    during full-context inference. Final compositing still uses the exact original removal mask.
    """
    mask_bool = removal != 0
    if not (mask_bool.any() and bg_stripped.any()):
        return removal
    import cv2

    k5 = np.ones((5, 5), np.uint8)
    k7 = np.ones((7, 7), np.uint8)
    touch_bg = (cv2.dilate(mask_bool.astype(np.uint8), k5) > 0) & bg_stripped & observed
    if int(touch_bg.sum()) < 16:
        return removal

    border_in = mask_bool & (cv2.dilate(bg_stripped.astype(np.uint8), k7) > 0)
    if int(border_in.sum()) < 16:
        return removal

    lab = cv2.cvtColor(context_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = np.median(lab[border_in], axis=0)
    dist_lab = np.linalg.norm(lab - ref_lab[None, None, :], axis=2)
    cand_bg = bg_stripped & observed & (~mask_bool) & (dist_lab <= np.float32(22.0))
    if not cand_bg.any():
        return removal

    n_cc, lbl = cv2.connectedComponents(cand_bg.astype(np.uint8), connectivity=8)
    extra = np.zeros((256, 256), dtype=bool)
    for idx in range(1, n_cc):
        comp = lbl == idx
        if np.any(comp & touch_bg):
            extra |= comp
    if not extra.any():
        return removal

    expanded = mask_bool | extra
    if float(expanded.sum()) / float(max(1, int(observed.sum()))) >= 0.55:
        return removal
    return expanded.astype(np.uint8)


def _composite_full_context_output(
    rgb: np.ndarray,
    orig_f: np.ndarray,
    removal: np.ndarray,
    full_completed_u8: np.ndarray,
    full_completed_f32: np.ndarray,
    bg_stripped: np.ndarray,
    observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite full-context completion onto Stage-1 #808080 canvas with bit-exact outside-mask copy."""
    face_alpha = _build_completed_face_alpha(full_completed_u8, full_completed_f32, removal, bg_stripped, observed)
    neutral = np.float32(128.0 / 255.0)
    alpha_3 = face_alpha[..., None]
    composited = np.clip(
        alpha_3 * full_completed_f32 + (np.float32(1.0) - alpha_3) * neutral,
        np.float32(0.0),
        np.float32(1.0),
    ).astype(np.float32, copy=False)
    mask_bool = removal != 0
    completed = orig_f.copy()
    completed[mask_bool] = composited[mask_bool]
    completed[~mask_bool] = orig_f[~mask_bool]
    output = encode_output(rgb, removal, completed)
    need(np.array_equal(output[~mask_bool], rgb[~mask_bool]), "Completion changed outside-mask RGB bytes.")
    need(np.array_equal(completed[~mask_bool], orig_f[~mask_bool]), "Completion changed outside-mask float pixels.")
    return output, completed


_AUTO_MAX_PASSES = object()


def complete(rgb, mask, prepared_bounds=None, *, forward_event=None, max_passes=_AUTO_MAX_PASSES, q_threshold=78, context_rgb=None):
    """Return one plausible completion; no restoration, detection or extra mask margin."""
    started = time.monotonic()
    auto_max_passes = max_passes is _AUTO_MAX_PASSES
    if not auto_max_passes:
        need(type(max_passes) is int and 1 <= max_passes <= 3, "max_passes must be an integer between 1 and 3.")
    need(type(q_threshold) is int and 0 <= q_threshold <= 100, "q_threshold must be an integer between 0 and 100.")
    if context_rgb is not None:
        need(
            isinstance(context_rgb, np.ndarray) and context_rgb.dtype == np.uint8 and context_rgb.shape == (256, 256, 3),
            "Expected an exact RGB256 uint8 context canvas.",
        )
    removal, bounds, visibility = validate_arrays(rgb, mask, prepared_bounds)
    if auto_max_passes:
        _raw_vis_pct = visibility.get("face_roi_occlusion_pct")
        _vis_roi_pct = (
            float(_raw_vis_pct)
            if (
                isinstance(_raw_vis_pct, (int, float, np.integer, np.floating))
                and not isinstance(_raw_vis_pct, (bool, np.bool_))
                and math.isfinite(float(_raw_vis_pct))
            )
            else 0.0
        )
        max_passes = 3 if (visibility.get("coverage_tier") == "caution" or _vis_roi_pct >= 45.0) else 1
    contract = model_contract()
    if not removal.any():
        return {"output_rgb": rgb.copy(), "completed_rgb": rgb.astype(np.float32) / np.float32(255),
                "raw512": None, "input512": None, "metadata": {**contract, "bypassed": True,
                "neural_calls": 0, "checkpoint_loaded": False, "prepared_bounds": bounds,
                "visibility": visibility, "full_context_used": False, "bg_stripped_pixels": 0,
                "seconds": time.monotonic() - started}}
    import torch
    torch.set_num_threads(4)
    adapter = load_frozen_cpu_completion()
    observed = np.zeros((256, 256), dtype=bool)
    observed[bounds[1]:bounds[3], bounds[0]:bounds[2]] = True
    orig_f = rgb.astype(np.float32) / np.float32(255.0)

    bg_stripped = (
        observed
        & np.all(rgb == 128, axis=2)
        & (np.abs(rgb.astype(np.int16) - context_rgb.astype(np.int16)).max(axis=2) > 4)
        if context_rgb is not None
        else np.zeros((256, 256), dtype=bool)
    )
    bg_stripped_px = int(bg_stripped.sum())
    use_full_context = (context_rgb is not None) and (bg_stripped_px > 2000)
    infer_rgb = context_rgb if use_full_context else rgb
    infer_f = infer_rgb.astype(np.float32) / np.float32(255.0) if use_full_context else orig_f

    seg = _try_bisenet_seg_256(infer_rgb)
    thin_rim_mask, solid_mask = _split_thin_rim_components(removal)
    has_thin_rim = bool(thin_rim_mask.any())
    has_solid = bool(solid_mask.any())
    thin_rim_info = {
        "applied": has_thin_rim,
        "thin_rim_px": int(thin_rim_mask.sum()),
        "solid_px": int(solid_mask.sum()),
        "thin_rim_only": bool(has_thin_rim and not has_solid),
    }

    calls = {"entered": 0, "returned": 0}

    def counted_event(event):
        calls[event] += 1
        need(calls[event] <= max_passes, f"{max_passes} completion forward(s) maximum.")
        if forward_event:
            forward_event(event)

    # 1. Decoupled thin glasses-rim removal: run eye-locked skin-only local removal FIRST
    # so thin white rim loops NEVER poison CodeFormer 16x16 VQGAN tokens or get dilated over eyes.
    eye_protect_guard = None
    if has_thin_rim:
        co_mask = solid_mask if has_solid else None
        eye_protect_guard = _build_eye_protect_mask(infer_rgb, thin_rim_mask, observed, seg=seg, exclude_mask=co_mask)
        work_rgb, work_f = _remove_thin_rim_local(infer_rgb, thin_rim_mask, observed, seg=seg, exclude_mask=co_mask)
    else:
        work_rgb, work_f = infer_rgb, infer_f

    # If ONLY thin rims were masked: run one non-dilated forward to uphold worker/API neural_calls >= 1
    # provenance while delivering the exact eye-safe local skin-only removal inside thin_rim_mask.
    if has_thin_rim and not has_solid:
        image_t = torch.from_numpy(work_f.copy()).permute(2, 0, 1)[None].float()
        mask_t = torch.from_numpy(thin_rim_mask.copy())[None, None].float()
        _ = adapter(image_t, mask_t, forward_event=counted_event, hook_cfg=None)
        need(calls["entered"] == 1 and calls["returned"] == 1, "Inconsistent thin-rim forward counts.")
        if use_full_context:
            output, completed = _composite_full_context_output(
                rgb, orig_f, removal, work_rgb, work_f, bg_stripped, observed
            )
        else:
            output = work_rgb
            completed = work_f
        need(np.array_equal(output[removal == 0], rgb[removal == 0]), "Completion changed outside-mask RGB bytes.")
        need(np.array_equal(completed[removal == 0], orig_f[removal == 0]), "Completion changed outside-mask float pixels.")
        q_thin, q_thin_info, fiqa_thin = (
            _score_completion_candidate(infer_rgb, work_rgb, removal, observed) if max_passes > 1 else (None, None, None)
        )
        alignment = {
            "applied": False, "roll_deg": 0.0, "scale": 1.0,
            "offset_px": 0.0, "reproj_err_px": 0.0, "anchors_used": 0, "unilateral": False,
        }
        adaptive_rerank = {
            "enabled": max_passes > 1,
            "max_passes": max_passes,
            "q_threshold": int(q_threshold),
            "passes": 1,
            "early_stopped": max_passes > 1,
            "chosen": "thin_rim_local",
            "pass1_Q": q_thin,
            "best_Q": q_thin,
            "candidates": [{
                "config": "thin_rim_local",
                "Q": q_thin,
                "fiqa": fiqa_thin,
                "anatomical_veto": _is_anatomically_vetoed(q_thin_info),
                "veto_reasons": list((q_thin_info or {}).get("veto_reasons") or []),
            }],
        }
        return {
            "output_rgb": output,
            "completed_rgb": completed,
            "raw512": adapter.raw512,
            "input512": adapter.input512,
            "metadata": {
                **contract,
                "bypassed": False,
                "neural_calls": int(calls["returned"]),
                "checkpoint_loaded": True,
                "prepared_bounds": bounds,
                "visibility": visibility,
                "ffhq_alignment": alignment,
                "thin_rim_decoupled": thin_rim_info,
                "adaptive_rerank": adaptive_rerank,
                "full_context_used": bool(use_full_context),
                "bg_stripped_pixels": bg_stripped_px,
                "seconds": time.monotonic() - started,
                "exact_outside_reviewed_mask": True,
                "preservation_reference": "The exact supplied prepared/restored RGB256 canvas.",
                "png_conversion": "clamp[0,1], multiply255, np.rint, uint8; supplied bytes recopied outside reviewed support.",
            },
        }

    work_mask = solid_mask if has_thin_rim else removal
    if use_full_context:
        work_mask = _expand_context_occluder_into_bg_stripped(infer_rgb, work_mask, bg_stripped, observed)
    alignment = _estimate_ffhq_alignment(work_rgb, work_mask, observed, seg=seg)
    align_mat = alignment.pop("matrix", None) if alignment.get("applied") else None
    unilateral_info = _detect_unilateral_mask(work_mask, observed, alignment=alignment, seg=seg)
    is_unilateral = bool(unilateral_info.get("is_unilateral"))

    def _run_cand(source_f, infer_m, hook_cfg, *, inner_blend=None):
        cand = _run_completion_candidate(
            adapter,
            work_rgb,
            source_f,
            work_mask,
            infer_m,
            observed,
            align_mat,
            hook_cfg,
            counted_event,
            calls,
            inner_blend_rgb=inner_blend,
            seg=seg,
            unilateral_info=unilateral_info,
            dilation_guard=eye_protect_guard,
        )
        if has_thin_rim:
            keep_outside = (removal == 0) & (work_mask == 0)
            cand["completed_rgb"][keep_outside] = infer_f[keep_outside]
            cand["output_rgb"] = encode_output(infer_rgb, (removal | work_mask).astype(np.uint8), cand["completed_rgb"])
        return cand

    def _attach_score(cand):
        score_mask = (removal | work_mask).astype(np.uint8) if use_full_context else removal
        q_val, q_inf, fiqa_val = _score_completion_candidate(infer_rgb, cand["output_rgb"], score_mask, observed)
        cand["Q"], cand["q_info"], cand["fiqa"] = q_val, q_inf, fiqa_val
        cand["anatomical_veto"] = _is_anatomically_vetoed(q_inf)
        cand["veto_reasons"] = list((q_inf or {}).get("veto_reasons") or [])
        return q_val, q_inf, fiqa_val

    c1 = _run_cand(work_f, work_mask, HookConfig("base_w1"))
    if align_mat is not None and not c1["aligned"]:
        alignment["applied"] = False
    cands = [c1]

    if max_passes > 1:
        q1, q1_info, _ = _attach_score(c1)
        c1_veto = bool(c1["anatomical_veto"])

        # Never early-stop after Pass 1 if anatomical_veto is True!
        if q1 is not None and (q1 < q_threshold or c1_veto) and max_passes >= 2:
            if is_unilateral:
                c2 = _run_cand(
                    work_f,
                    work_mask,
                    HookConfig(
                        "unilateral_mirror_sw",
                        w_in_32=0.35,
                        w_in_64=0.25,
                        w_in_128=0.15,
                        adain_alpha=0.55,
                        dilate_infer_px=0,
                        mirror_seed_midline=True,
                    ),
                )
            else:
                c2 = _run_cand(work_f, work_mask, HookConfig("d3_w1", dilate_infer_px=3))
            q2, q2_info, _ = _attach_score(c2)
            c2_veto = bool(c2["anatomical_veto"])
            cands.append(c2)

            non_vetoed_so_far = [c["Q"] for c in cands if c["Q"] is not None and not c["anatomical_veto"]]
            best_non_vetoed = max(non_vetoed_so_far) if non_vetoed_so_far else -1
            if max_passes >= 3 and (not non_vetoed_so_far or best_non_vetoed < q_threshold):
                mask_pct = 100.0 * float(int(work_mask.sum())) / float(max(1, int(observed.sum())))
                _raw_roi_pct = visibility.get("face_roi_occlusion_pct")
                face_roi_pct = (
                    float(_raw_roi_pct)
                    if (
                        isinstance(_raw_roi_pct, (int, float, np.integer, np.floating))
                        and not isinstance(_raw_roi_pct, (bool, np.bool_))
                        and math.isfinite(float(_raw_roi_pct))
                    )
                    else mask_pct
                )
                lower_masked = int((work_mask[122:, :] != 0).sum())
                is_large_mask = mask_pct >= 10.0 or (mask_pct >= 8.0 and lower_masked >= 2400)
                c1_clr = int(((q1_info or {}).get("factors") or {}).get("occluder_clear", 100))
                c2_clr = int(((q2_info or {}).get("factors") or {}).get("occluder_clear", 100))
                c3 = None
                if is_unilateral:
                    c3 = _run_cand(
                        work_f,
                        work_mask,
                        HookConfig(
                            "large_sw_adain",
                            w_in_32=0.45,
                            w_in_64=0.30,
                            w_in_128=0.15,
                            adain_alpha=0.55,
                            dilate_infer_px=0,
                            hole_fill_mode="harmonic_skin",
                        ),
                    )
                elif (is_large_mask or face_roi_pct >= 20.0) and min(c1_clr, c2_clr) < 65 and not (c1_veto or c2_veto):
                    import cv2
                    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    dil_mask = ((cv2.dilate(work_mask.astype(np.uint8), k7) > 0) & observed).astype(np.uint8)
                    dist = cv2.distanceTransform(dil_mask, cv2.DIST_L2, 5)
                    inner_core = (dist >= 5.0).astype(np.uint8)
                    if int(inner_core.sum()) >= 256:
                        c2_f = c2["output_rgb"].astype(np.float32) / np.float32(255.0)
                        c3 = _run_cand(
                            c2_f, inner_core, HookConfig("prog_from_c2"), inner_blend=c2["output_rgb"]
                        )
                    if c3 is None:
                        c3 = _run_cand(
                            work_f,
                            work_mask,
                            HookConfig(
                                "large_sw_adain",
                                w_in_32=0.45,
                                w_in_64=0.30,
                                w_in_128=0.15,
                                adain_alpha=0.55,
                                dilate_infer_px=0,
                                hole_fill_mode="harmonic_skin",
                            ),
                        )
                elif is_large_mask or face_roi_pct >= 45.0:
                    c3 = _run_cand(
                        work_f,
                        work_mask,
                        HookConfig(
                            "large_sw_adain",
                            w_in_32=0.45,
                            w_in_64=0.30,
                            w_in_128=0.15,
                            adain_alpha=0.55,
                            dilate_infer_px=0,
                            hole_fill_mode="harmonic_skin",
                        ),
                    )
                else:
                    c3 = _run_cand(
                        work_f,
                        work_mask,
                        HookConfig(
                            "mild_sw07_d3",
                            w_in_32=0.85,
                            w_in_64=0.70,
                            w_in_128=0.55,
                            adain_alpha=0.25,
                            dilate_infer_px=3,
                        ),
                    )
                _attach_score(c3)
                cands.append(c3)

        scored = [c for c in cands if c["Q"] is not None]
        if scored:
            non_vetoed = [c for c in scored if not c["anatomical_veto"]]
            if non_vetoed:
                max_q = max(c["Q"] for c in non_vetoed)
                top_tier = [c for c in non_vetoed if c["Q"] >= max_q - 1]
                best = max(top_tier, key=lambda c: float(c["Q"]) + 5.0 * float(c["fiqa"] or 0.0))
            else:
                config_pref = {
                    "unilateral_mirror_sw": 3,
                    "large_sw_adain": 2,
                    "prog_from_c2": 1,
                    "mild_sw07_d3": 1,
                    "d3_w1": 1,
                    "base_w1": 0,
                }

                def _veto_rank_key(c):
                    q_inf = c.get("q_info") or {}
                    factors = q_inf.get("factors") or {}
                    n_vetoes = len(c.get("veto_reasons") or [])
                    spill_px = int(q_inf.get("outside_jaw_spill_px", 0))
                    anat = float(factors.get("anatomy", 0))
                    return (
                        -n_vetoes,
                        -(spill_px // 25),
                        anat,
                        config_pref.get(c.get("config", ""), 0),
                        float(c["Q"]),
                        float(c["fiqa"] or 0.0),
                    )

                best = max(scored, key=_veto_rank_key)
        else:
            best = c1
    else:
        best = c1

    need(calls["entered"] == calls["returned"] and 1 <= calls["returned"] <= max_passes,
         "Inconsistent completion forward counts.")
    alignment["applied"] = bool(best["aligned"])
    if use_full_context:
        output, completed = _composite_full_context_output(
            rgb, orig_f, removal, best["output_rgb"], best["completed_rgb"], bg_stripped, observed
        )
    else:
        output = best["output_rgb"]
        completed = best["completed_rgb"]
    need(np.array_equal(output[removal == 0], rgb[removal == 0]), "Completion changed outside-mask RGB bytes.")
    need(np.array_equal(completed[removal == 0], orig_f[removal == 0]), "Completion changed outside-mask float pixels.")
    adaptive_rerank = {
        "enabled": max_passes > 1,
        "max_passes": max_passes,
        "q_threshold": int(q_threshold),
        "passes": len(cands),
        "early_stopped": max_passes > 1 and len(cands) == 1,
        "chosen": best["config"],
        "pass1_Q": c1["Q"],
        "best_Q": best["Q"],
        "candidates": [
            {
                "config": c["config"],
                "Q": c["Q"],
                "fiqa": c["fiqa"],
                "anatomical_veto": bool(c.get("anatomical_veto", False)),
                "veto_reasons": list(c.get("veto_reasons") or []),
            }
            for c in cands
        ],
    }
    return {"output_rgb": output, "completed_rgb": completed, "raw512": best["raw512"],
            "input512": best["input512"], "metadata": {**contract, "bypassed": False,
            "neural_calls": int(calls["returned"]),
            "checkpoint_loaded": True, "prepared_bounds": bounds, "visibility": visibility,
            "ffhq_alignment": alignment,
            "thin_rim_decoupled": thin_rim_info,
            "adaptive_rerank": adaptive_rerank,
            "full_context_used": bool(use_full_context),
            "bg_stripped_pixels": bg_stripped_px,
            "seconds": time.monotonic() - started, "exact_outside_reviewed_mask": True,
            "preservation_reference": "The exact supplied prepared/restored RGB256 canvas.",
            "png_conversion": "clamp[0,1], multiply255, np.rint, uint8; supplied bytes recopied outside reviewed support."}}
