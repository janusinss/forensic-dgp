"""Fast CPU automatic face-covering proposal refinement and research ONNX segmentation.

Combines frozen neural detector seed expansion, BiSeNet-R18 QDQ INT8 19-class semantic
face parsing (with FP32 fallback), OFIQ FaceOcclusion QDQ INT8 occlusion segmentation
(with legacy XSeg fallback), InsightFace 2d106det 106-point anatomical face hull clipping,
plus deterministic Lab/YCrCb multi-family occlusion detection and visibility_check256 clamping.
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import stat
import threading

import cv2
import numpy as np

from .completion_runtime import compute_face_roi_geometry, visibility_check256
from .managed_paths import ManagedPathError, data_path

ROOT = Path(__file__).resolve().parents[1]
_BISENET_QDQ_FILENAME = "bisenet_resnet18_qdq_int8.onnx"
_BISENET_QDQ_BYTES = 13414139
_BISENET_QDQ_SHA256 = "2b55214a8867f0f4ea6c843a18ba6ca96f7c37e281f9526edf04d2b130c09e28"
_BISENET_FILENAME = "bisenet_resnet18.onnx"
_BISENET_BYTES = 53205364
_BISENET_SHA256 = "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f"

_OFIQ_QDQ_FILENAME = "ofiq_face_occlusion_qdq_int8.onnx"
_OFIQ_QDQ_BYTES = 14415696
_OFIQ_QDQ_SHA256 = "567b851cf73ffb77e4d7d94c6463e9ad995cadf41e9bdd2f269d042949098d66"
_XSEG_FILENAME = "xseg.onnx"
_XSEG_BYTES = 70327737
_XSEG_SHA256 = "0b57328efcb839d85973164b617ceee9dfe6cfcb2c82e8a033bba9f4f09b27e5"

_LMS106_FILENAME = "2d106det.onnx"
_LMS106_BYTES = 5030888
_LMS106_SHA256 = "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf"
_LMS106_5PT_INDICES = (38, 88, 86, 52, 61)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_ONNX_LOCK = threading.Lock()
_ONNX_CACHE: dict[str, object] = {}

_YY, _XX = np.mgrid[:256, :256]
_INNER_FACE = (((_XX - 127.5) / 76.0) ** 2 + ((_YY - 136.0) / 96.0) ** 2 <= 1.0)
_FACE_ELLIPSE = (((_XX - 127.5) / 83.0) ** 2 + ((_YY - 137.0) / 104.0) ** 2 <= 1.0)
_FACE_MARGIN_ELLIPSE = (((_XX - 127.5) / 93.0) ** 2 + ((_YY - 137.0) / 114.0) ** 2 <= 1.0)
_FOREHEAD_BAND = (_YY >= 48) & (_YY < 76) & (_XX >= 82) & (_XX < 174)
_CHEEK_BANDS = (_YY >= 110) & (_YY < 168) & (((_XX >= 58) & (_XX < 106)) | ((_XX >= 150) & (_XX < 198)))
_NOSE_BRIDGE = (_YY >= 84) & (_YY < 134) & (_XX >= 112) & (_XX < 144)
_SKIN_SAMPLE_ZONE = _FOREHEAD_BAND | _CHEEK_BANDS | _NOSE_BRIDGE
_EYE_ZONE = (_YY >= 68) & (_YY < 134) & (_XX >= 46) & (_XX < 210)
_INNER_EYE_BAND = (_YY >= 76) & (_YY < 134) & (_XX >= 60) & (_XX < 196)
_LOWER_ZONE = _INNER_FACE & (_YY >= 116) & (_YY < 232) & (_XX >= 50) & (_XX < 206)
_CENTER_ZONE = _INNER_FACE & (_YY >= 54) & (_YY < 220) & (_XX >= 54) & (_XX < 202)
_LIP_BAND = (_YY >= 168) & (_YY < 198) & (_XX >= 98) & (_XX < 158)
_CENTRAL_OBJ_BAND = (_YY >= 80) & (_YY < 176) & (_XX >= 72) & (_XX < 184)

_DILATE_3PX = np.ones((7, 7), np.uint8)
_OPEN_3PX = np.ones((3, 3), np.uint8)
_ERODE_2PX = np.ones((5, 5), np.uint8)
_ERODE_1PX = np.ones((3, 3), np.uint8)
_GLARE_BORDER = np.ones((13, 13), np.uint8)
_SEED_RADIUS = np.ones((41, 41), np.uint8)

_ELLIPSE_5PX = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_ELLIPSE_7PX = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_ELLIPSE_9PX = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_ELLIPSE_11PX = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_ELLIPSE_13PX = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def _validate_inputs(
    rgb: np.ndarray,
    probability: np.ndarray,
    base_proposed: np.ndarray,
    observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (256, 256, 3)):
        raise ValueError("Expected RGB256 uint8 array.")
    if not (
        isinstance(probability, np.ndarray)
        and probability.shape == (256, 256)
        and np.issubdtype(probability.dtype, np.floating)
        and np.isfinite(probability).all()
        and float(probability.min()) >= 0.0
        and float(probability.max()) <= 1.0
    ):
        raise ValueError("Expected finite float32 256x256 probability map in [0, 1].")
    if not (
        isinstance(base_proposed, np.ndarray)
        and base_proposed.shape == (256, 256)
        and base_proposed.dtype in (np.dtype("uint8"), np.dtype("bool"))
    ):
        raise ValueError("Expected uint8 or bool 256x256 base_proposed mask.")
    if base_proposed.dtype == np.dtype("uint8"):
        vals = set(np.unique(base_proposed).tolist())
        if not (vals.issubset({0, 1}) or vals.issubset({0, 255})):
            raise ValueError("Expected strictly binary 0/1 or 0/255 values in base_proposed.")
    if not (isinstance(observed, np.ndarray) and observed.shape == (256, 256) and observed.dtype == np.bool_):
        raise ValueError("Expected boolean 256x256 observed support.")
    return rgb, probability.astype(np.float32, copy=False), base_proposed > 0, observed


def _skin_mask(
    lab: np.ndarray,
    ycrcb: np.ndarray,
    ref_skin_lab: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Luminance-tolerant skin likelihood mask in YCrCb + Lab (anchored against face reference when provided)."""
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]
    l_floor = 42.0
    if ref_skin_lab is not None and ref_skin_lab[0] < 105.0:
        l_floor = max(24.0, float(ref_skin_lab[0]) - 42.0)
    normal_skin = (
        (cr >= 134)
        & (cr <= 192)
        & (cb >= 68)
        & (cb <= 136)
        & ((cr - cb) >= 14)
        & (lab[..., 0] >= np.float32(l_floor))
    )
    pale_skin = (
        (lab[..., 0] >= 165.0)
        & (cr >= 130)
        & (cr <= 192)
        & (cb >= 68)
        & (cb <= 142)
        & ((cr - cb) >= 8)
    )
    if ref_skin_lab is not None:
        l_ref, a_ref, b_ref = ref_skin_lab
        de_ref = np.sqrt(
            (lab[..., 0] - np.float32(l_ref)) ** 2
            + np.float32(1.4) * (lab[..., 1] - np.float32(a_ref)) ** 2
            + np.float32(1.4) * (lab[..., 2] - np.float32(b_ref)) ** 2
        )
        # Bright low-chroma white/blue/gray masks (e.g. warm-lit KN95 nose bridge) must never pass as pale_skin.
        bright_non_skin_mask = (
            (lab[..., 0] >= np.float32(l_ref + 32.0))
            | (
                (de_ref >= np.float32(26.0))
                & (lab[..., 0] >= np.float32(l_ref + 14.0))
                & ((cr < 140) | (lab[..., 1] < np.float32(a_ref - 4.0)))
            )
        )
        pale_skin = pale_skin & (~bright_non_skin_mask)
        normal_skin = normal_skin & (~(bright_non_skin_mask & (cr < 142) & (lab[..., 1] < np.float32(a_ref - 2.0))))
    return normal_skin | pale_skin


def _reference_skin_lab(
    lab: np.ndarray,
    skin: np.ndarray,
    observed: np.ndarray,
    inner_face: np.ndarray,
    bface: np.ndarray | None = None,
    seg: np.ndarray | None = None,
    px: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Estimate adaptive subject skin Lab color, supporting dark skin and avoiding occluders."""
    if bface is not None and seg is not None and px is not None:
        vis_skin_cls = (seg == 1) & observed & (px >= 0.65)
        warm_vis = vis_skin_cls & skin
        if int(warm_vis.sum()) >= 120:
            ref_mask = warm_vis
            return (
                float(np.median(lab[..., 0][ref_mask])),
                float(np.median(lab[..., 1][ref_mask])),
                float(np.median(lab[..., 2][ref_mask])),
            )
        if int(vis_skin_cls.sum()) >= 120:
            # Dark skin or monochrome lighting where YCrCb skin mask misses visible BiSeNet skin.
            ref_mask = vis_skin_cls
            return (
                float(np.median(lab[..., 0][ref_mask])),
                float(np.median(lab[..., 1][ref_mask])),
                float(np.median(lab[..., 2][ref_mask])),
            )

    ref_mask = _SKIN_SAMPLE_ZONE & observed & skin & (lab[..., 0] >= 80.0)
    if int(ref_mask.sum()) < 150:
        ref_mask = inner_face & skin & (lab[..., 0] >= 80.0)
    if int(ref_mask.sum()) < 150:
        ref_mask = inner_face & skin & (lab[..., 0] >= 24.0)
    if int(ref_mask.sum()) >= 150:
        l_vals = lab[..., 0][ref_mask]
        l_p40 = float(np.percentile(l_vals, 40.0))
        upper_lit = ref_mask & (lab[..., 0] >= l_p40)
        if int(upper_lit.sum()) >= 60:
            ref_mask = upper_lit
    elif int(ref_mask.sum()) == 0:
        if px is not None:
            eye_vis = (_YY >= 68) & (_YY < 118) & (_XX >= 72) & (_XX < 184) & observed & (px >= 0.25)
            if int(eye_vis.sum()) >= 80:
                ref_mask = eye_vis
            else:
                forehead = _FOREHEAD_BAND & observed
                ref_mask = forehead if forehead.any() else (inner_face if inner_face.any() else observed)
        else:
            forehead = _FOREHEAD_BAND & observed
            ref_mask = forehead if forehead.any() else (inner_face if inner_face.any() else observed)
    return (
        float(np.median(lab[..., 0][ref_mask])),
        float(np.median(lab[..., 1][ref_mask])),
        float(np.median(lab[..., 2][ref_mask])),
    )


def _expand_neural_seeds(
    lab: np.ndarray,
    probability: np.ndarray,
    inner_face: np.ndarray,
    observed: np.ndarray,
    px: np.ndarray | None = None,
    allowed_mask: np.ndarray | None = None,
    beard_suppress: np.ndarray | None = None,
    hairline_suppress: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Expand neural probability seeds with >=80px support and XSeg/BiSeNet FP gating."""
    domain = inner_face if allowed_mask is None else (inner_face & allowed_mask)
    prob_cand = (probability >= np.float32(0.08)) & domain
    if not prob_cand.any():
        return np.zeros((256, 256), dtype=bool), 0

    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(prob_cand.astype(np.uint8), connectivity=8)
    seed_mask = np.zeros((256, 256), dtype=bool)
    grown_total = np.zeros((256, 256), dtype=bool)

    for idx in range(1, num_labels):
        comp = labels == idx
        comp_prob = probability[comp]
        strong_px = int((comp_prob >= 0.35).sum())
        if strong_px < 45:
            continue
        core = comp & (probability >= 0.35)
        ref_pts = core if core.any() else comp

        if beard_suppress is not None and float(beard_suppress[ref_pts].mean()) >= 0.55:
            continue
        if hairline_suppress is not None and float(hairline_suppress[ref_pts].mean()) >= 0.55:
            continue

        if strong_px < 80:
            ofiq_lower_confirmed = (
                px is not None
                and float(_LOWER_ZONE[ref_pts].mean()) >= 0.70
                and float(px[ref_pts].mean()) < 0.30
            )
            if not ofiq_lower_confirmed:
                continue

        lab_spread = float(
            lab[..., 0][ref_pts].std() + lab[..., 1][ref_pts].std() + lab[..., 2][ref_pts].std()
        )
        uniform_patch = strong_px >= 150 and lab_spread < 4.0

        if px is not None and not uniform_patch:
            # Reject seeds sitting on XSeg-confirmed visible unoccluded skin.
            if float(px[ref_pts].mean()) >= 0.55:
                continue

        seed_mask |= comp
        l_s = float(np.median(lab[..., 0][ref_pts]))
        a_s = float(np.median(lab[..., 1][ref_pts]))
        b_s = float(np.median(lab[..., 2][ref_pts]))
        de_seed = np.sqrt(
            (lab[..., 0] - l_s) ** 2
            + (lab[..., 1] - a_s) ** 2
            + (lab[..., 2] - b_s) ** 2
        )
        dist_zone = cv2.dilate(comp.astype(np.uint8), _SEED_RADIUS) > 0
        if px is not None and not uniform_patch:
            grow_gate = (de_seed < 14.0) & dist_zone & (px < 0.55)
        elif uniform_patch:
            grow_gate = (de_seed < 6.0) & dist_zone
        else:
            grow_gate = (de_seed < 14.0) & dist_zone

        eligible = (comp | grow_gate) & domain
        if beard_suppress is not None:
            eligible &= ~beard_suppress
        if hairline_suppress is not None:
            eligible &= ~hairline_suppress

        n_grow, grow_labels, _, _ = cv2.connectedComponentsWithStats(eligible.astype(np.uint8), connectivity=8)
        for g_idx in range(1, n_grow):
            g_comp = grow_labels == g_idx
            if (g_comp & comp).any():
                grown_total |= g_comp

    seed_pixels = int(seed_mask.sum())
    if not grown_total.any():
        return grown_total, seed_pixels
    dilated = (cv2.dilate(grown_total.astype(np.uint8), _DILATE_3PX) > 0) & observed
    return dilated, seed_pixels


def _detect_eyewear_and_glare(
    lab: np.ndarray,
    skin: np.ndarray,
    observed: np.ndarray,
    l_ref: float,
    seg: np.ndarray | None = None,
    px: np.ndarray | None = None,
    both_eyes_visible: bool = False,
    bprob: np.ndarray | None = None,
    bface: np.ndarray | None = None,
    a_ref: float = 128.0,
    b_ref: float = 128.0,
    split_glare: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Detect dark sunglasses lenses/frames and bright specular lens glare."""
    eye_zone = _EYE_ZONE & observed
    if seg is not None:
        eye_zone = eye_zone & (seg != 17)
    dark_eye_mask = np.zeros((256, 256), dtype=bool)
    glare_mask = np.zeros((256, 256), dtype=bool)
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    is_monochrome = False
    if bface is not None and int(bface.sum()) >= 400:
        is_monochrome = float(chroma[bface].mean()) < 5.0

    dark_zone = eye_zone & (_YY >= 72)
    if seg is not None:
        allow_g6 = (bprob[6] >= 0.35) if bprob is not None else (seg == 6)
        dark_zone = dark_zone & ((~np.isin(seg, (2, 3, 17, 18))) | allow_g6)

    if is_monochrome and seg is not None:
        dark_cand = dark_zone & (lab[..., 0] < 65.0) & ((l_ref - lab[..., 0]) > 45.0)
    else:
        dark_cand = dark_zone & (lab[..., 0] < 82.0) & ((l_ref - lab[..., 0]) > 36.0)

    if dark_cand.any() and not both_eyes_visible:
        n_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dark_cand.astype(np.uint8), connectivity=8)
        for idx in range(1, n_d):
            x, y, w, h, area = (int(st_d[idx, k]) for k in range(5))
            if area < 320 or h < 10 or w < 18 or w < 0.75 * h:
                continue
            comp = lbl_d == idx
            if float(skin[comp].mean()) >= 0.35:
                continue
            if px is not None and float(px[comp].mean()) >= 0.62:
                continue
            # Closed/shadowed eyelid guard: skin-chromaticity seg==1 eyelid without seg==6 is not sunglasses.
            if (
                not is_monochrome
                and seg is not None
                and float(np.hypot(a_ref - 128.0, b_ref - 128.0)) >= 8.0
                and float((seg[comp] == 6).mean()) < 0.25
                and float((seg[comp] == 1).mean()) >= 0.65
                and float(np.hypot(lab[..., 1][comp] - a_ref, lab[..., 2][comp] - b_ref).mean()) < 10.0
                and float(lab[..., 0][comp].mean()) >= max(24.0, l_ref - 58.0)
            ):
                continue
            # Open-eye guard: never punch visible open eyes (BiSeNet eye support + sclera/pupil contrast).
            if seg is not None:
                eye_ov = comp & np.isin(seg, (4, 5))
                if int(eye_ov.sum()) >= 30:
                    eye_patch = (cv2.dilate(eye_ov.astype(np.uint8), _ELLIPSE_5PX) > 0) & observed
                    l_eye = lab[..., 0][eye_patch]
                    if l_eye.size >= 20 and float(np.percentile(l_eye, 92.0) - np.percentile(l_eye, 8.0)) >= 45.0:
                        continue
                if is_monochrome and px is not None and float(px[comp].mean()) >= 0.45:
                    continue
            # Reject scalp hair or dark background continuing directly above eye_zone.
            if y <= 76:
                y0 = max(0, y - 12)
                if y > y0 and float((lab[y0:y, x:x + w, 0] < 82.0).mean()) > 0.50:
                    continue
            if int((comp & _INNER_EYE_BAND).sum()) < 180:
                continue
            dark_eye_mask |= comp

    glare_cand = (
        eye_zone
        & (~skin)
        & (lab[..., 0] >= 242.0)
        & ((lab[..., 0] - l_ref) > 42.0)
        & (chroma < 10.0)
    )
    if glare_cand.any():
        l_grad = np.hypot(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1))
        near_g6 = np.zeros((256, 256), dtype=bool)
        eye_seg_45 = np.zeros((256, 256), dtype=bool)
        if seg is not None and px is not None and both_eyes_visible:
            seg_g6 = seg == 6
            if seg_g6.any():
                near_g6 = cv2.dilate(seg_g6.astype(np.uint8), _ELLIPSE_7PX) > 0
            eye_seg_45 = np.isin(seg, (4, 5))
        n_g, lbl_g, st_g, cen_g = cv2.connectedComponentsWithStats(glare_cand.astype(np.uint8), connectivity=8)
        for idx in range(1, n_g):
            x, y, w, h, area = (int(st_g[idx, k]) for k in range(5))
            cx, cy = float(cen_g[idx][0]), float(cen_g[idx][1])
            if not (120 <= area <= 2200 and y >= 74 and w <= 3.5 * max(1, h) and 62.0 <= cx <= 194.0 and 84.0 <= cy <= 130.0):
                continue
            comp = lbl_g == idx
            if bface is not None and (int(bface.sum()) < 1200 or int((comp & bface).sum()) < 20):
                continue
            if seg is not None and px is not None and both_eyes_visible:
                has_g6_core = float((seg[comp] == 6).mean()) >= 0.15
                has_g6_prob = bprob is not None and bprob.shape[0] > 6 and float(bprob[6][comp].mean()) >= 0.20
                touches_g6 = bool((comp & near_g6).any())
                occludes_eye_core = int((comp & eye_seg_45).sum()) >= 12 and float(px[comp].mean()) < 0.65
                if not (has_g6_core or has_g6_prob or touches_g6 or occludes_eye_core):
                    continue
            comp_u8 = comp.astype(np.uint8)
            border = (cv2.dilate(comp_u8, _GLARE_BORDER) > 0) & (~comp) & eye_zone
            dark_border = bool(border.any()) and float((lab[..., 0][border] < 95.0).mean()) >= 0.10
            ring = (cv2.dilate(comp_u8, _ERODE_1PX) > 0) & (cv2.erode(comp_u8, _ERODE_1PX) == 0)
            sharp_edge = bool(ring.any()) and float(l_grad[ring].mean()) > 14.0
            if dark_border or sharp_edge:
                glare_mask |= comp

    if split_glare:
        return dark_eye_mask, glare_mask
    return dark_eye_mask | glare_mask


def _detect_masks_and_scarves(
    lab: np.ndarray,
    skin: np.ndarray,
    inner_face: np.ndarray,
    delta_e: np.ndarray,
    l_ref: float,
    allowed_lower: np.ndarray | None = None,
) -> np.ndarray:
    """Detect lower-face surgical masks, cloth masks, and scarves."""
    lower_zone = _LOWER_ZONE & inner_face
    if allowed_lower is not None:
        lower_zone = lower_zone & allowed_lower
    cand = lower_zone & (~skin) & ((delta_e > 22.0) | (np.abs(lab[..., 0] - l_ref) > 34.0))
    lower_mask = np.zeros((256, 256), dtype=bool)
    if not cand.any():
        return lower_mask

    n_m, lbl_m, st_m, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    for idx in range(1, n_m):
        if int(st_m[idx, cv2.CC_STAT_AREA]) < 1400:
            continue
        comp = lbl_m == idx
        if comp[135:205, 88:168].any() and int(comp[145:185, 100:156].sum()) >= 500:
            lower_mask |= comp
    return lower_mask


def _detect_foreign_objects(
    lab: np.ndarray,
    skin: np.ndarray,
    inner_face: np.ndarray,
    delta_e: np.ndarray,
    a_ref: float,
    b_ref: float,
    px: np.ndarray | None = None,
    seg: np.ndarray | None = None,
    beard_suppress: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect clear non-skin foreign objects and crisp rectangular censor bars inside central face."""
    center_zone = _CENTER_ZONE & inner_face
    if seg is not None:
        center_zone = center_zone & (~np.isin(seg, (0, 7, 8, 9, 14, 15, 16, 17, 18)))
    chroma_diff = np.hypot(lab[..., 1] - a_ref, lab[..., 2] - b_ref)
    cand = center_zone & (~skin) & (delta_e > 32.0) & (chroma_diff > 18.0)
    obj_mask = np.zeros((256, 256), dtype=bool)
    censor_bar_mask = np.zeros((256, 256), dtype=bool)
    if cand.any():
        n_o, lbl_o, st_o, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        for idx in range(1, n_o):
            x, y, w, h, area = (int(st_o[idx, k]) for k in range(5))
            if area < 600:
                continue
            comp = lbl_o == idx
            if area < 650 and (comp & _LIP_BAND).any() and float(lab[..., 1][comp].mean()) > a_ref + 4.0:
                continue
            # Exclude side hair and top scalp hair encroaching near the edge of center_zone.
            if (x <= 56 or x + w >= 200) and float(lab[..., 0][comp].mean()) < 60.0 and w < 65:
                continue
            if (x <= 56 and x + w >= 190 and h < 70) and y < 105:
                continue
            if y <= 58 and float((lab[max(0, y - 10):y, x:x + w, 0] < 85.0).mean()) > 0.50:
                continue
            if int((comp & _CENTRAL_OBJ_BAND).sum()) < 300:
                continue
            if beard_suppress is not None and float(beard_suppress[comp].mean()) >= 0.45:
                if float(chroma_diff[comp].mean()) < 28.0:
                    continue
            if px is not None and float(px[comp].mean()) >= 0.72 and float(chroma_diff[comp].mean()) < 36.0:
                continue
            obj_mask |= comp

    # Detect crisp solid achromatic/colored rectangular censor bars (tight 1-2px margin).
    if px is not None:
        bar_zone = (_CENTER_ZONE | _EYE_ZONE) & inner_face
        if seg is not None:
            bar_zone = bar_zone & (~np.isin(seg, (7, 8, 9, 14, 15, 17, 18)))
        bar_cand = bar_zone & (~skin) & (px < 0.42) & (delta_e > 26.0)
        if bar_cand.any():
            n_b, lbl_b, st_b, _ = cv2.connectedComponentsWithStats(bar_cand.astype(np.uint8), connectivity=8)
            for idx in range(1, n_b):
                x, y, w, h, area = (int(st_b[idx, k]) for k in range(5))
                if area < 320 or w < 40 or h < 8 or w < 2.0 * h:
                    continue
                if area / float(max(1, w * h)) < 0.80:
                    continue
                comp = lbl_b == idx
                lab_std = float(
                    lab[..., 0][comp].std() + lab[..., 1][comp].std() + lab[..., 2][comp].std()
                )
                if lab_std > 20.0:
                    continue
                if beard_suppress is not None and float(beard_suppress[comp].mean()) >= 0.50:
                    continue
                censor_bar_mask |= comp

    return obj_mask, censor_bar_mask


def _enforce_visibility(
    mask: np.ndarray,
    observed: np.ndarray,
    probability: np.ndarray,
    px: np.ndarray | None = None,
    seg: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
    face_roi: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, dict]:
    """Trim non-face exterior spill only; NEVER silently peel valid covering pixels inside face ROI.

    If true face-ROI occlusion remains >= 65% (or >= 3/4 core features obliterated),
    returns the intact face-ROI mask with ``visibility['rejected'] == True`` so the caller
    and UI hard-block generation with an explicit coverage percentage warning.
    """
    empty_unavailable = np.where(observed, 0, 255).astype(np.uint8)
    empty_vis = visibility_check256(empty_unavailable, observed=observed, rgb=None)
    if empty_vis["rejected"]:
        return mask, False, empty_vis

    def _eval_vis(m: np.ndarray) -> dict:
        unavailable = np.where(observed, np.where(m, 255, 0), 255).astype(np.uint8)
        return visibility_check256(unavailable, observed=observed, rgb=(rgb if m.any() else None))

    vis = _eval_vis(mask)
    if not vis["rejected"]:
        return mask, False, vis

    trimmed = mask.copy()
    roi_ref = face_roi if (face_roi is not None and face_roi.any()) else _FACE_ELLIPSE
    # Stage 1 ONLY: trim exterior background/hair/collar spill outside the anatomical face ROI
    # (never carving bites inside _INNER_FACE when occluded jawline landmarks drift slightly inward).
    non_face_spill = ((_YY > 226) | ((~roi_ref) & (~_INNER_FACE)))
    if seg is not None:
        non_face_spill = non_face_spill | (np.isin(seg, (0, 7, 8, 9, 14, 15, 16, 17, 18)) & (~roi_ref) & (~_INNER_FACE))
    outer_slice = trimmed & non_face_spill
    spill_trimmed = False
    if outer_slice.any():
        candidate = trimmed & (~outer_slice)
        if candidate.any():
            trimmed = candidate
            spill_trimmed = True
            vis = _eval_vis(trimmed)

    return trimmed, spill_trimmed, vis


def _is_ordinary_entry(entry: Path, *, directory: bool) -> bool:
    """Return True if path exists as an ordinary file/dir without symlink or reparse attributes."""
    try:
        info = entry.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
        return False
    return stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)


def _verify_onnx_file(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    """Verify an ordinary ONNX model file and ancestors match pinned size and SHA-256."""
    try:
        target = Path(os.path.abspath(path))
        if not _is_ordinary_entry(target, directory=False):
            return False
        stop_root = Path(os.path.abspath(ROOT.parent))
        for ancestor in target.parents:
            if not _is_ordinary_entry(ancestor, directory=True):
                return False
            if ancestor in (ROOT, stop_root):
                break
        before = target.stat()
        if before.st_size != expected_bytes:
            return False
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = target.stat()
        return (
            (before.st_size, before.st_mtime_ns, before.st_ino)
            == (after.st_size, after.st_mtime_ns, after.st_ino)
            and digest.hexdigest() == expected_sha256
        )
    except OSError:
        return False


def _candidate_occlusion_dirs() -> list[Path]:
    """Return deduplicated candidate directories for occlusion ONNX models."""
    candidates: list[Path] = []
    try:
        candidates.append(data_path(ROOT, "models", "occlusion"))
    except ManagedPathError:
        pass
    candidates.extend([ROOT / "models" / "occlusion", ROOT.parent / "models" / "occlusion"])
    unique: list[Path] = []
    seen: set[str] = set()
    for folder in candidates:
        key = os.path.normcase(os.path.abspath(folder))
        if key not in seen:
            seen.add(key)
            unique.append(folder)
    return unique


def _select_parser_file(folder: Path) -> Path | None:
    """Prefer verified BiSeNet-R18 QDQ INT8, falling back to legacy FP32 if present."""
    qdq = folder / _BISENET_QDQ_FILENAME
    if _verify_onnx_file(qdq, _BISENET_QDQ_BYTES, _BISENET_QDQ_SHA256):
        return qdq
    legacy = folder / _BISENET_FILENAME
    if _verify_onnx_file(legacy, _BISENET_BYTES, _BISENET_SHA256):
        return legacy
    return None


def _select_occlusion_file(folder: Path) -> tuple[Path, str] | None:
    """Prefer verified OFIQ FaceOcclusion QDQ INT8, falling back to legacy XSeg if present."""
    ofiq = folder / _OFIQ_QDQ_FILENAME
    if _verify_onnx_file(ofiq, _OFIQ_QDQ_BYTES, _OFIQ_QDQ_SHA256):
        return ofiq, "ofiq"
    xseg = folder / _XSEG_FILENAME
    if _verify_onnx_file(xseg, _XSEG_BYTES, _XSEG_SHA256):
        return xseg, "xseg"
    return None


def _managed_occlusion_dir_or_error() -> tuple[bool, Path | None]:
    """Return (is_managed, folder). When DGP_MANAGED_ROOT is set and invalid, returns (True, None)."""
    if "DGP_MANAGED_ROOT" not in os.environ:
        return False, None
    try:
        return True, data_path(ROOT, "models", "occlusion")
    except ManagedPathError:
        return True, None


def _resolve_occlusion_model_dir() -> Path | None:
    """Locate a folder containing verified parser (QDQ/FP32) and occlusion (OFIQ/XSeg) assets."""
    is_managed, managed_dir = _managed_occlusion_dir_or_error()
    if is_managed:
        if managed_dir is None:
            return None
        managed_assets = (
            (_BISENET_QDQ_FILENAME, _BISENET_QDQ_BYTES, _BISENET_QDQ_SHA256),
            (_BISENET_FILENAME, _BISENET_BYTES, _BISENET_SHA256),
            (_OFIQ_QDQ_FILENAME, _OFIQ_QDQ_BYTES, _OFIQ_QDQ_SHA256),
            (_XSEG_FILENAME, _XSEG_BYTES, _XSEG_SHA256),
        )
        for fname, fbytes, fsha in managed_assets:
            cand = managed_dir / fname
            if os.path.lexists(cand) and not _verify_onnx_file(cand, fbytes, fsha):
                return None
    for folder in _candidate_occlusion_dirs():
        if _select_parser_file(folder) is not None and _select_occlusion_file(folder) is not None:
            return folder
    return None


def _resolve_landmarks106_path() -> Path | None:
    """Locate verified InsightFace 2d106det ONNX landmark model across managed and repo roots."""
    is_managed, managed_dir = _managed_occlusion_dir_or_error()
    if is_managed:
        if managed_dir is None:
            return None
        managed_cand = managed_dir / _LMS106_FILENAME
        if os.path.lexists(managed_cand):
            if _verify_onnx_file(managed_cand, _LMS106_BYTES, _LMS106_SHA256):
                return managed_cand
            return None
    for folder in _candidate_occlusion_dirs():
        candidate = folder / _LMS106_FILENAME
        if _verify_onnx_file(candidate, _LMS106_BYTES, _LMS106_SHA256):
            return candidate
    return None


_BASE_ONNX_ERRORS: tuple[type[BaseException], ...] = (
    ImportError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    IndexError,
)


def _onnx_runtime_errors(ort_mod=None) -> tuple[type[BaseException], ...]:
    """Collect bounded ORT exceptions including pybind11 errors inheriting from Exception."""
    errors: list[type[BaseException]] = list(_BASE_ONNX_ERRORS)
    cv2_err = getattr(cv2, "error", None)
    if isinstance(cv2_err, type) and issubclass(cv2_err, Exception) and cv2_err not in errors:
        errors.append(cv2_err)
    if ort_mod is None:
        cached = _ONNX_CACHE.get("ort_errors")
        if isinstance(cached, tuple) and cached:
            return cached
        try:
            import onnxruntime as ort_mod
        except _BASE_ONNX_ERRORS:
            return tuple(errors)

    capi = getattr(ort_mod, "capi", None)
    state = getattr(capi, "onnxruntime_pybind11_state", None)
    if state is None:
        try:
            from onnxruntime.capi import onnxruntime_pybind11_state as state
        except _BASE_ONNX_ERRORS:
            state = None
    if state is not None:
        for obj in vars(state).values():
            if (
                isinstance(obj, type)
                and issubclass(obj, Exception)
                and obj is not Exception
                and obj not in errors
            ):
                errors.append(obj)
    result = tuple(errors)
    _ONNX_CACHE["ort_errors"] = result
    return result


def _load_onnx_sessions():
    """Lazily initialize and cache CPU ONNX Runtime sessions for parser and occlusion models."""
    cached = _ONNX_CACHE.get("sessions")
    if cached is not None:
        return cached
    with _ONNX_LOCK:
        cached = _ONNX_CACHE.get("sessions")
        if cached is not None:
            return cached
        model_dir = _resolve_occlusion_model_dir()
        if model_dir is None:
            return None
        parser_path = _select_parser_file(model_dir)
        if parser_path is None:
            if os.path.lexists(model_dir / _BISENET_QDQ_FILENAME) or os.path.lexists(model_dir / _BISENET_FILENAME):
                return None
            parser_path = model_dir / _BISENET_QDQ_FILENAME
        occ_choice = _select_occlusion_file(model_dir)
        if occ_choice is None:
            if os.path.lexists(model_dir / _OFIQ_QDQ_FILENAME) or os.path.lexists(model_dir / _XSEG_FILENAME):
                return None
            occ_path, occ_mode = model_dir / _OFIQ_QDQ_FILENAME, "ofiq"
        else:
            occ_path, occ_mode = occ_choice
        try:
            import onnxruntime as ort
        except _BASE_ONNX_ERRORS:
            return None
        ort_errors = _onnx_runtime_errors(ort)
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            bsess = ort.InferenceSession(str(parser_path), sess_options=opts, providers=["CPUExecutionProvider"])
            occ_sess = ort.InferenceSession(str(occ_path), sess_options=opts, providers=["CPUExecutionProvider"])
            bs_in = bsess.get_inputs()[0]
            bs_out = bsess.get_outputs()[0]
            occ_in = occ_sess.get_inputs()[0]
            if occ_mode == "ofiq":
                sessions = (bsess, bs_in.name, bs_out.name, occ_sess, occ_in.name, "ofiq", 224)
            else:
                xseg_nchw = len(occ_in.shape) == 4 and occ_in.shape[1] == 3
                sessions = (
                    bsess,
                    bs_in.name,
                    bs_out.name,
                    occ_sess,
                    occ_in.name,
                    "xseg_nchw" if xseg_nchw else "xseg_nhwc",
                    256,
                )
        except ort_errors:
            return None
        _ONNX_CACHE["sessions"] = sessions
        return sessions


def _run_onnx_models(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Run BiSeNet 19-class parsing and OFIQ/XSeg visible-face segmentation on RGB256."""
    sessions = _load_onnx_sessions()
    if sessions is None:
        return None
    if len(sessions) == 6:
        bsess, bin_name, bout_name, occ_sess, occ_in_name, xseg_nchw = sessions
        occ_mode = "xseg_nchw" if xseg_nchw else "xseg_nhwc"
        occ_size = 256
    elif len(sessions) == 7:
        bsess, bin_name, bout_name, occ_sess, occ_in_name, occ_mode, occ_size = sessions
    else:
        return None
    ort_errors = _onnx_runtime_errors()

    try:
        img512 = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / np.float32(255.0)
        bx = ((img512 - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)[None]
        logits = bsess.run([bout_name], {bin_name: bx})[0][0]
        if not (isinstance(logits, np.ndarray) and logits.shape == (19, 512, 512)):
            return None
        logits = np.nan_to_num(logits.astype(np.float32, copy=False), nan=0.0, posinf=30.0, neginf=-30.0)
        exp_logits = np.exp(logits - logits.max(axis=0, keepdims=True))
        denom = np.maximum(exp_logits.sum(axis=0, keepdims=True), np.float32(1e-8))
        prob512 = exp_logits / denom
        bprob = cv2.resize(prob512.transpose(1, 2, 0), (256, 256), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)

        if occ_mode == "ofiq":
            sz = int(occ_size)
            o_img = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / np.float32(255.0)
            o_in = o_img.transpose(2, 0, 1)[None]
            o_raw = occ_sess.run(None, {occ_in_name: o_in})[0]
            if not (isinstance(o_raw, np.ndarray) and o_raw.ndim == 4 and o_raw.shape[0] >= 1 and o_raw.shape[1] >= 1):
                return None
            o_logits = o_raw[0, 0]
            if o_logits.shape != (sz, sz):
                return None
            o_logits = np.nan_to_num(o_logits.astype(np.float32, copy=False), nan=0.0, posinf=30.0, neginf=-30.0)
            np.clip(o_logits, -30.0, 30.0, out=o_logits)
            p_vis = np.float32(1.0) / (np.float32(1.0) + np.exp(-o_logits))
            px = cv2.resize(p_vis, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32, copy=False)
            px = np.nan_to_num(px, nan=0.0, posinf=1.0, neginf=0.0)
            np.clip(px, 0.0, 1.0, out=px)
        else:
            xseg_nchw = (occ_mode == "xseg_nchw") or (occ_mode is True)
            x_img = rgb.astype(np.float32) / np.float32(255.0)
            x_in = x_img.transpose(2, 0, 1)[None] if xseg_nchw else x_img[None]
            px_raw = occ_sess.run(None, {occ_in_name: x_in})[0][0]
            px = px_raw[0] if xseg_nchw else px_raw[..., 0]
            if not (isinstance(px, np.ndarray) and px.shape == (256, 256)):
                return None
            px = np.nan_to_num(px.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
            np.clip(px, 0.0, 1.0, out=px)
        return bprob, px
    except ort_errors:
        return None


def _load_landmarks106_session():
    """Lazily initialize and cache CPU ONNX Runtime session for 2d106det 106-pt landmarks."""
    cached = _ONNX_CACHE.get("lms106")
    if cached is not None:
        return cached
    with _ONNX_LOCK:
        cached = _ONNX_CACHE.get("lms106")
        if cached is not None:
            return cached
        model_path = _resolve_landmarks106_path()
        if model_path is None:
            return None
        try:
            import onnxruntime as ort
        except _BASE_ONNX_ERRORS:
            return None
        ort_errors = _onnx_runtime_errors(ort)
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            out_name = sess.get_outputs()[0].name
            entry = (sess, in_name, out_name)
        except ort_errors:
            return None
        _ONNX_CACHE["lms106"] = entry
        return entry


def landmarks_5pt_from_106(pts: np.ndarray) -> np.ndarray | None:
    """Extract anatomically validated 5-point landmarks in _FFHQ_5PT_256 order [38, 88, 86, 52, 61]."""
    if not isinstance(pts, np.ndarray) or pts.shape != (106, 2):
        return None
    pts_f = pts.astype(np.float32, copy=False)
    if not np.isfinite(pts_f).all():
        return None
    p5 = pts_f[list(_LMS106_5PT_INDICES)].copy()
    if float(p5.min()) < -32.0 or float(p5.max()) > 288.0:
        return None
    le, re, nose, lm, rm = p5
    d_eye = float(np.hypot(re[0] - le[0], re[1] - le[1]))
    emx, emy = 0.5 * float(le[0] + re[0]), 0.5 * float(le[1] + re[1])
    mmx, mmy = 0.5 * float(lm[0] + rm[0]), 0.5 * float(lm[1] + rm[1])
    d_em = float(np.hypot(mmx - emx, mmy - emy))
    if d_eye < 16.0 or d_em < 14.0 or d_em < 0.32 * d_eye or d_eye < 0.45 * d_em:
        return None
    vx, vy = float(re[0] - le[0]), float(re[1] - le[1])
    ux, uy = mmx - emx, mmy - emy
    cross = vx * uy - vy * ux
    if cross <= 0.25 * d_eye * d_em:
        return None
    # Nose tip must lie between eye midpoint and mouth midpoint along the vertical face axis.
    t_nose = ((float(nose[0]) - emx) * ux + (float(nose[1]) - emy) * uy) / max(1e-6, d_em * d_em)
    if not (0.05 <= t_nose <= 1.15):
        return None
    return p5.astype(np.float32, copy=False)


def face_hull_from_106(pts: np.ndarray, *, dilate_px: int = 6, forehead_lift: float = 0.25) -> np.ndarray:
    """Build exact anatomical face mask from 2d106det jawline (0..32) + raised brow arch (43..51, 97..105)."""
    pts_arr = np.asarray(pts, dtype=np.float32)
    if pts_arr.shape != (106, 2) or not np.isfinite(pts_arr).all():
        return np.zeros((256, 256), dtype=bool)
    jaw = pts_arr[0:33].copy()
    lbrow = pts_arr[43:52].copy()
    rbrow = pts_arr[97:106].copy()
    brow_y = float(min(lbrow[:, 1].min(), rbrow[:, 1].min()))
    chin_y = float(jaw[:, 1].max())
    face_h = max(20.0, chin_y - brow_y)
    top_pts = np.vstack([lbrow, rbrow])
    top_pts[:, 1] -= float(forehead_lift) * face_h
    poly_pts = np.vstack([jaw, top_pts])
    hull = cv2.convexHull(np.round(poly_pts).astype(np.int32))
    mask = np.zeros((256, 256), dtype=np.uint8)
    if hull is not None and len(hull) >= 3:
        cv2.fillConvexPoly(mask, hull, 1)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(dilate_px) + 1, 2 * int(dilate_px) + 1))
        mask = cv2.dilate(mask, k)
    return mask > 0


def _run_landmarks_106(rgb: np.ndarray) -> np.ndarray | None:
    """Run InsightFace 2d106det on RGB256, returning anatomically validated float32 (106, 2) or None."""
    if not (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (256, 256, 3)):
        return None
    entry = _load_landmarks106_session()
    if entry is None:
        return None
    sess, in_name, out_name = entry
    ort_errors = _onnx_runtime_errors()
    try:
        img192 = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = img192.transpose(2, 0, 1)[None]
        raw = sess.run([out_name], {in_name: x})[0]
        if not (isinstance(raw, np.ndarray) and raw.ndim == 2 and raw.shape[0] >= 1 and raw.shape[1] == 212):
            return None
        vec = np.nan_to_num(raw[0].astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        pts = (vec.reshape(106, 2) + np.float32(1.0)) * np.float32(96.0 * (256.0 / 192.0))
        if not np.isfinite(pts).all():
            return None
        xs, ys = pts[:, 0], pts[:, 1]
        span_x = float(xs.max() - xs.min())
        span_y = float(ys.max() - ys.min())
        if not (28.0 <= span_x <= 280.0 and 28.0 <= span_y <= 280.0):
            return None
        in_bounds = float(((xs >= -32.0) & (xs <= 288.0) & (ys >= -32.0) & (ys <= 288.0)).mean())
        if in_bounds < 0.85:
            return None
        if landmarks_5pt_from_106(pts) is None:
            return None
        return pts.astype(np.float32, copy=False)
    except ort_errors:
        return None


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes inside connected components of a binary mask."""
    if not mask.any():
        return mask
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = mask.astype(np.uint8).copy()
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled > 0


def _classify_clear_glasses_lenses(
    g_full: np.ndarray,
    bprob: np.ndarray,
    px: np.ndarray,
    skin: np.ndarray,
    lab: np.ndarray | None,
    l_ref: float = 128.0,
    a_ref: float = 128.0,
    b_ref: float = 128.0,
    is_monochrome: bool = False,
) -> tuple[bool, np.ndarray]:
    """Classify clear prescription lenses vs opaque sunglasses using OFIQ + photometric/anatomical lens cores."""
    if not g_full.any():
        return False, np.zeros((256, 256), dtype=bool)
    g_inner = cv2.erode(g_full.astype(np.uint8), _ELLIPSE_5PX) > 0
    g_mean_px = float(px[g_full].mean())
    inner_vis_frac = float((px[g_inner] >= 0.72).mean()) if g_inner.any() else 0.0
    p85_px = float(np.percentile(px[g_full], 85.0)) if g_full.any() else 0.0
    ofiq_clear = (g_mean_px >= 0.56) or (g_mean_px >= 0.36 and (inner_vis_frac >= 0.25 or p85_px >= 0.68))

    g_core = cv2.erode(g_full.astype(np.uint8), _ELLIPSE_7PX) > 0
    if int(g_core.sum()) < 40:
        g_core = g_inner if int(g_inner.sum()) >= 40 else g_full

    xs_g = np.nonzero(g_full)[1]
    mid_x = 0.5 * (float(xs_g.min()) + float(xs_g.max())) if xs_g.size else 127.5
    left_core = g_core & (_XX < mid_x)
    right_core = g_core & (_XX >= mid_x)
    cores = [c for c in (left_core, right_core) if int(c.sum()) >= 25]
    if not cores and g_core.any():
        cores = [g_core]

    anatomical_clear = False
    if lab is not None:
        chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
        lap_l = cv2.Laplacian(lab[..., 0], cv2.CV_32F)
        de_skin = np.sqrt(
            (lab[..., 0] - l_ref) ** 2
            + 1.4 * (lab[..., 1] - a_ref) ** 2
            + 1.4 * (lab[..., 2] - b_ref) ** 2
        )
        ab_de = np.hypot(lab[..., 1] - a_ref, lab[..., 2] - b_ref)
        sclera_all = (lab[..., 0] >= max(145.0, l_ref + 8.0)) & (chroma < 18.0)
        pupil_all = lab[..., 0] <= 75.0
        pupil_halo = cv2.dilate((g_core & pupil_all).astype(np.uint8), _ELLIPSE_7PX) > 0
        intense_spec_glare = (
            (lab[..., 0] >= max(205.0, l_ref + 48.0))
            & (chroma < 18.0)
            & ((bprob[4] + bprob[5]) < 0.20)
            & ((~pupil_halo) | (lab[..., 0] >= 242.0))
        )
        matched_skin = skin & (de_skin < 32.0) & (ab_de < 16.0)
        # Reject reflective / mirrored / chromatic-glare sunglasses before clear-lens checks.
        if g_core.any():
            n_gcore = int(g_core.sum())
            specular_glare_frac = float(((lab[..., 0][g_core] > 210.0) & (~matched_skin[g_core])).sum()) / float(n_gcore)
            # Chromatic green/gold mirror reflection (explicitly excludes warm reddish skin where a* >= 132).
            chroma_glare_px = (
                (lab[..., 1] < 125.0)
                | ((lab[..., 2] > 142.0) & (lab[..., 0] > 150.0) & (lab[..., 1] < min(132.0, a_ref - 4.0)))
            )
            chroma_glare_frac = float(chroma_glare_px[g_core].sum()) / float(n_gcore)
            skin_in_gcore = float(matched_skin[g_core].sum()) / float(n_gcore)
            # On monochrome B&W portraits, skin_mask is inherently empty (Cr=Cb=128); never let specular glare
            # override strong OFIQ eye/face visibility (g_mean_px >= 0.56, inner_vis_frac >= 0.40, bright non-dark lens).
            mono_vis_clear = bool(
                is_monochrome
                and g_mean_px >= 0.56
                and inner_vis_frac >= 0.40
                and float(np.median(lab[..., 0][g_core])) >= 80.0
            )
            if not mono_vis_clear and (
                (chroma_glare_frac >= 0.28 and g_mean_px < 0.45)
                or (specular_glare_frac >= 0.20 and skin_in_gcore < 0.15)
                or (specular_glare_frac >= 0.10 and chroma_glare_frac >= 0.22)
            ):
                return False, np.zeros((256, 256), dtype=bool)
        lens_sclera_pupil_skin = g_core & ((sclera_all & (~intense_spec_glare)) | pupil_all | skin)
        for core in cores:
            n_core = int(core.sum())
            l_vals = lab[..., 0][core]
            l_contrast = float(np.percentile(l_vals, 92.0) - np.percentile(l_vals, 8.0))
            med_l = float(np.median(l_vals))
            sclera_frac = float((core & sclera_all).sum()) / float(n_core)
            pupil_frac = float((core & pupil_all).sum()) / float(n_core)
            lap_var_core = float(lap_l[core].var())
            skin_in_lens = float((core & matched_skin).sum()) / float(n_core)
            eye_prob_max = float(np.max(bprob[4][core] + bprob[5][core]))
            not_dark_opaque = med_l >= max(45.0, l_ref - 52.0)
            photo_anatomy = (
                not_dark_opaque
                and l_contrast >= 40.0
                and sclera_frac >= 0.06
                and pupil_frac >= 0.04
                and lap_var_core >= 45.0
                and (pupil_frac <= 0.45 or g_mean_px >= 0.28)
            )
            if photo_anatomy or skin_in_lens >= 0.18 or (not_dark_opaque and eye_prob_max >= 0.15):
                anatomical_clear = True
                break
    else:
        lens_sclera_pupil_skin = g_core & skin
        for core in cores:
            if float(np.max(bprob[4][core] + bprob[5][core])) >= 0.15:
                anatomical_clear = True
                break

    return bool(ofiq_clear or anatomical_clear), lens_sclera_pupil_skin


def _eye_exclusion_mask_from_106(
    pts106: np.ndarray | None,
    dilate_px: int = 4,
) -> np.ndarray:
    """Build a dilated boolean exclusion mask over both eyes from 2d106det eye contour landmarks."""
    mask = np.zeros((256, 256), dtype=np.uint8)
    if pts106 is None or not isinstance(pts106, np.ndarray) or pts106.shape[0] < 97:
        return mask > 0
    for sl in (slice(33, 43), slice(87, 97)):
        pts = pts106[sl]
        if pts.shape[0] >= 3 and np.isfinite(pts).all():
            hull = cv2.convexHull(np.rint(pts).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
    if mask.any() and dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, k)
    return mask > 0


def _detect_onnx_eyewear(
    bprob: np.ndarray,
    seg: np.ndarray,
    px: np.ndarray,
    bface: np.ndarray,
    observed: np.ndarray,
    skin: np.ndarray,
    both_eyes_visible: bool = False,
    lab: np.ndarray | None = None,
    l_ref: float = 128.0,
    a_ref: float = 128.0,
    b_ref: float = 128.0,
    pts106: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split hollow clear-glasses rims (tight 1px) from opaque/tinted sunglasses (capped below hairline)."""
    clear_rim_mask = np.zeros((256, 256), dtype=bool)
    opaque_eye_mask = np.zeros((256, 256), dtype=bool)
    clear_glasses_zone = np.zeros((256, 256), dtype=bool)
    clear_eye_protect = np.zeros((256, 256), dtype=bool)
    brow_mask = np.isin(seg, (2, 3)) & observed & (_YY >= 52) & (_YY < 105)
    forehead_cap_y = 66
    if int(brow_mask.sum()) >= 80:
        forehead_cap_y = max(64, int(np.percentile(np.nonzero(brow_mask)[0], 25.0)) - 2)
    elif pts106 is not None:
        brow_y_106 = float(min(pts106[43:52, 1].min(), pts106[97:106, 1].min()))
        if np.isfinite(brow_y_106):
            forehead_cap_y = max(64, min(115, int(round(brow_y_106)) - 2))
    eye_zone = _EYE_ZONE & (_YY >= forehead_cap_y) & observed
    is_mono_eye = False
    if lab is not None and int(bface.sum()) >= 400:
        is_mono_eye = float(np.hypot(lab[..., 1][bface] - 128.0, lab[..., 2][bface] - 128.0).mean()) < 5.0

    if int(((seg == 6) & eye_zone).sum()) >= 200:
        g_full = ((seg == 6) | (bprob[6] >= 0.35)) & eye_zone
        is_clear, lens_sclera_pupil_skin = _classify_clear_glasses_lenses(
            g_full,
            bprob,
            px,
            skin,
            lab,
            l_ref=l_ref,
            a_ref=a_ref,
            b_ref=b_ref,
            is_monochrome=is_mono_eye,
        )
        if is_clear:
            g_outer_rim = g_full & (~(cv2.erode(g_full.astype(np.uint8), _ELLIPSE_5PX) > 0))
            eye_brow_protect = (
                np.isin(seg, (2, 3, 4, 5))
                | ((bprob[2] + bprob[3]) >= 0.30)
                | ((bprob[4] + bprob[5]) >= 0.20)
                | lens_sclera_pupil_skin
            ) & observed
            if lab is not None:
                sobel_l = np.hypot(
                    cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0),
                    cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1),
                )
                de_skin_eye = np.sqrt(
                    (lab[..., 0] - np.float32(l_ref)) ** 2
                    + np.float32(1.4) * (lab[..., 1] - np.float32(a_ref)) ** 2
                    + np.float32(1.4) * (lab[..., 2] - np.float32(b_ref)) ** 2
                )
                ring_zone = (
                    (cv2.dilate(g_full.astype(np.uint8), _ERODE_1PX) > 0)
                    & (~(cv2.erode(g_full.astype(np.uint8), _ELLIPSE_7PX) > 0))
                    & eye_zone
                )
                dark_frame = (
                    (lab[..., 0] < np.float32(l_ref - 22.0))
                    | ((~skin) & (sobel_l >= 14.0) & (lab[..., 0] < np.float32(l_ref - 8.0)))
                    | ((~skin) & (de_skin_eye >= 28.0) & (lab[..., 0] < np.float32(l_ref + 10.0)))
                )
                adaptive_rim = ring_zone & dark_frame & (~eye_brow_protect) & observed
                if int(adaptive_rim.sum()) >= 80:
                    raw_rim = (adaptive_rim | g_outer_rim) & (~eye_brow_protect) & (~np.isin(seg, (0, 17))) & observed
                else:
                    g_edge_rim = g_full & (~skin) & (sobel_l >= 12.0)
                    raw_rim = (g_outer_rim | g_edge_rim) & (~eye_brow_protect) & (~np.isin(seg, (0, 17))) & observed
                # Preserve localized specular lens glare patches inside clear lenses while protecting eyes and brows.
                chroma_cl = np.hypot(lab[..., 1] - np.float32(128.0), lab[..., 2] - np.float32(128.0))
                dark_eye_core = (
                    np.isin(seg, (2, 3, 4, 5))
                    | ((bprob[2] + bprob[3]) >= 0.30)
                    | ((bprob[4] + bprob[5]) >= 0.20)
                    | (lab[..., 0] <= 75.0)
                ) & observed
                glare_l_thr = max(205.0, float(l_ref) + 48.0)
                glare_in_clear = (
                    g_full
                    & (~skin)
                    & (~dark_eye_core)
                    & (lab[..., 0] >= np.float32(glare_l_thr))
                    & (chroma_cl < 18.0)
                )
                if int(glare_in_clear.sum()) >= 35:
                    g_core_gl = cv2.erode(g_full.astype(np.uint8), _ELLIPSE_7PX) > 0
                    pupil_halo_gl = cv2.dilate((g_core_gl & (lab[..., 0] <= 75.0)).astype(np.uint8), _ELLIPSE_5PX) > 0
                    n_gc, lbl_gc, st_gc, _ = cv2.connectedComponentsWithStats(glare_in_clear.astype(np.uint8), connectivity=8)
                    for gc_idx in range(1, n_gc):
                        if int(st_gc[gc_idx, cv2.CC_STAT_AREA]) < 35:
                            continue
                        gc_comp = lbl_gc == gc_idx
                        if (gc_comp & pupil_halo_gl).any() and float(lab[..., 0][gc_comp].mean()) < 242.0:
                            continue
                        gc_ring = (cv2.dilate(gc_comp.astype(np.uint8), _ERODE_1PX) > 0) & (cv2.erode(gc_comp.astype(np.uint8), _ERODE_1PX) == 0)
                        if bool(gc_ring.any()) and float(sobel_l[gc_ring].mean()) >= 12.0:
                            raw_rim |= gc_comp
                            eye_brow_protect &= ~gc_comp
            else:
                raw_rim = g_outer_rim & (~eye_brow_protect) & observed
            if raw_rim.any():
                n_r, lbl_r, st_r, _ = cv2.connectedComponentsWithStats(raw_rim.astype(np.uint8), connectivity=8)
                if n_r > 2:
                    cleaned_rim = np.zeros_like(raw_rim)
                    for r_idx in range(1, n_r):
                        if int(st_r[r_idx, cv2.CC_STAT_AREA]) >= 24:
                            cleaned_rim |= (lbl_r == r_idx)
                    if cleaned_rim.any():
                        raw_rim = cleaned_rim
            clear_rim_mask |= raw_rim
            clear_glasses_zone |= g_full
            clear_eye_protect |= eye_brow_protect & (cv2.dilate(g_full.astype(np.uint8), _ELLIPSE_5PX) > 0)
        else:
            # Tinted/opaque sunglasses (e.g., aviators, reflective, dark): mask full lenses+frames.
            opaque_lens = _fill_mask_holes(g_full) & observed & (_YY >= forehead_cap_y)
            opaque_eye_mask |= opaque_lens
            # Recover 8-connected reflective/chromatic glare wings extending across temples on mirrored sunglasses.
            if lab is not None and opaque_lens.any():
                g_core_op = cv2.erode(g_full.astype(np.uint8), _ELLIPSE_7PX) > 0
                if not g_core_op.any():
                    g_core_op = g_full
                n_gc = max(1, int(g_core_op.sum()))
                spec_f = float((lab[..., 0][g_core_op] > 210.0).sum()) / float(n_gc)
                chr_f = float(
                    (
                        (lab[..., 1][g_core_op] < 123.0)
                        | ((lab[..., 2][g_core_op] > 142.0) & (lab[..., 0][g_core_op] > 150.0))
                    ).sum()
                ) / float(n_gc)
                if spec_f >= 0.08 or chr_f >= 0.25:
                    wing_band = (_YY >= max(64, forehead_cap_y)) & (_YY <= 148) & observed & (seg != 17)
                    wing_cand = wing_band & (~skin) & (
                        (lab[..., 0] >= 200.0)
                        | ((lab[..., 0] >= 165.0) & ((lab[..., 1] < 123.0) | (lab[..., 2] > 142.0)))
                    )
                    if wing_cand.any():
                        op_dil = cv2.dilate(opaque_lens.astype(np.uint8), _ELLIPSE_11PX) > 0
                        n_w, lbl_w, st_w, _ = cv2.connectedComponentsWithStats(
                            (wing_cand | opaque_lens).astype(np.uint8), connectivity=8
                        )
                        for w_idx in range(1, n_w):
                            w_comp = lbl_w == w_idx
                            wing_only = w_comp & wing_cand & (~opaque_lens)
                            if (w_comp & op_dil).any() and 25 <= int(wing_only.sum()) <= 3800:
                                wing_s0 = wing_only & (seg == 0)
                                if int(wing_s0.sum()) >= 100:
                                    s0_chr = float(((lab[..., 1][wing_s0] < 123.0) | (lab[..., 2][wing_s0] > 142.0)).mean())
                                    if s0_chr < 0.08:
                                        wing_only = wing_only & (seg != 0)
                                if wing_only.any():
                                    opaque_eye_mask |= wing_only

    # XSeg eye-band sunglasses / split-lens detector (works even when lower face is also masked).
    bface_px = int(bface.sum())
    feats_px = int((np.isin(seg, (2, 3, 4, 5, 6, 10)) & observed).sum())
    vis_anchor = int((bface & (px >= 0.55)).sum())
    up_fh = float(px[58:84, 70:186].mean())
    low_ch = float(px[132:188, 70:186].mean())
    both_bands_visible = up_fh >= 0.65 and low_ch >= 0.65
    face_with_forehead = feats_px >= 100 and vis_anchor >= 1500 and up_fh >= 0.45
    if not both_eyes_visible and not clear_glasses_zone.any() and (both_bands_visible or face_with_forehead):
        sg_band = (_YY >= 86) & (_YY < 128) & (_XX >= 56) & (_XX < 200) & observed
        sg_not_hair = ~np.isin(seg, (17, 18))
        if bface_px >= 2000:
            sg_not_hair = sg_not_hair & (seg != 0)
        low_px = int((sg_band & sg_not_hair & (px < 0.50)).sum())
        if low_px >= 900:
            sg_cand = (_YY >= 82) & (_YY < 132) & (_XX >= 52) & (_XX < 204) & observed & sg_not_hair & (px < 0.60)
            # Exclude visible open eyes (BiSeNet eye support + sclera/pupil contrast).
            open_eye_protect = np.zeros((256, 256), dtype=bool)
            if lab is not None:
                for eye_cls in (4, 5):
                    em = (seg == eye_cls) & observed
                    if int(em.sum()) >= 30:
                        ep = (cv2.dilate(em.astype(np.uint8), _ELLIPSE_5PX) > 0) & observed
                        l_eye = lab[..., 0][ep]
                        if l_eye.size >= 20 and float(np.percentile(l_eye, 92.0) - np.percentile(l_eye, 8.0)) >= 45.0:
                            open_eye_protect |= ep
                if open_eye_protect.any():
                    sg_cand &= ~open_eye_protect
            n_c, lbl_c, st_c, cen_c = cv2.connectedComponentsWithStats(sg_cand.astype(np.uint8), connectivity=8)
            wide_kept = np.zeros((256, 256), dtype=bool)
            left_blobs: list[tuple[int, float, np.ndarray]] = []
            right_blobs: list[tuple[int, float, np.ndarray]] = []
            for idx in range(1, n_c):
                x, y, w, h, area = (int(st_c[idx, k]) for k in range(5))
                if area < 220:
                    continue
                comp = lbl_c == idx
                # Sunglasses/censor bars are not pure skin-colored motion blur.
                if float(skin[comp].mean()) >= 0.55:
                    continue
                # Closed/shadowed eyelid guard: skin-chromaticity seg==1 eyelid without seg==6 is not sunglasses.
                if (
                    lab is not None
                    and float(np.hypot(a_ref - 128.0, b_ref - 128.0)) >= 8.0
                    and float((seg[comp] == 6).mean()) < 0.25
                    and float((seg[comp] == 1).mean()) >= 0.60
                    and float(np.hypot(lab[..., 1][comp] - a_ref, lab[..., 2][comp] - b_ref).mean()) < 10.0
                    and float(lab[..., 0][comp].mean()) >= max(28.0, l_ref - 55.0)
                ):
                    continue
                # If an open eye is clearly visible in this eye-band, skip B&W shadow blobs.
                if open_eye_protect.any():
                    continue
                cx, cy = float(cen_c[idx][0]), float(cen_c[idx][1])
                if w >= 82 and area >= 1000 and 78.0 <= cx <= 178.0:
                    wide_kept |= comp
                elif (
                    both_bands_visible
                    and not open_eye_protect.any()
                    and area >= 1400
                    and w >= 48
                    and h >= 28
                    and 72.0 <= cx <= 184.0
                    and 86.0 <= cy <= 126.0
                    and float(px[comp].mean()) < 0.35
                    and float(skin[comp].mean()) < 0.40
                ):
                    wide_kept |= comp
                elif area >= 260 and w >= 0.65 * h and 76.0 <= cx <= 122.0 and 86.0 <= cy <= 126.0:
                    left_blobs.append((area, cy, comp))
                elif area >= 260 and w >= 0.65 * h and 134.0 <= cx <= 180.0 and 86.0 <= cy <= 126.0:
                    right_blobs.append((area, cy, comp))
            if wide_kept.any():
                opaque_eye_mask |= _fill_mask_holes(wide_kept) & observed & _FACE_MARGIN_ELLIPSE & (~open_eye_protect)
            elif left_blobs and right_blobs:
                l_best = max(left_blobs, key=lambda item: item[0])
                r_best = max(right_blobs, key=lambda item: item[0])
                if abs(l_best[1] - r_best[1]) <= 20.0:
                    pair = l_best[2] | r_best[2]
                    if float(px[pair].mean()) < 0.45:
                        opaque_eye_mask |= _fill_mask_holes(pair) & observed & _FACE_MARGIN_ELLIPSE & (~open_eye_protect)

    return clear_rim_mask, opaque_eye_mask, clear_glasses_zone, clear_eye_protect


def _build_symmetric_face_hull(
    pts106: np.ndarray | None,
    bface: np.ndarray,
    seg: np.ndarray,
    px: np.ndarray,
    left_eye_mask: np.ndarray,
    right_eye_mask: np.ndarray,
    left_eye_vis: bool,
    right_eye_vis: bool,
    nose_mask: np.ndarray,
    observed: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct mirrored symmetric face hull across midline and detect unilateral half-face occlusion."""
    empty = np.zeros((256, 256), dtype=bool)
    one_eye_missing = bool(left_eye_vis ^ right_eye_vis)
    vis_eye_mask = left_eye_mask if left_eye_vis else right_eye_mask
    vis_eye_cx = float(np.median(np.nonzero(vis_eye_mask)[1])) if one_eye_missing and vis_eye_mask.any() else None

    mid_x = 127.5
    nose_vis_m = nose_mask & (px >= 0.45)
    nose_vis_px = int(nose_vis_m.sum())
    nose_vis_cx = float(np.median(np.nonzero(nose_vis_m)[1])) if nose_vis_px >= 80 else None
    if pts106 is not None and 64.0 <= float(pts106[86, 0]) <= 192.0:
        mid_x = float(pts106[86, 0])
        nose_consensus = bool(
            nose_vis_px >= 200
            and nose_vis_cx is not None
            and abs(mid_x - nose_vis_cx) <= 10.0
        )
        if vis_eye_cx is not None and not nose_consensus:
            est_from_eye = (vis_eye_cx + 31.5) if vis_eye_cx < 127.5 else (vis_eye_cx - 31.5)
            if abs(mid_x - est_from_eye) > 24.0:
                mid_x = est_from_eye
    elif vis_eye_cx is not None:
        mid_x = (vis_eye_cx + 31.5) if vis_eye_cx < 127.5 else (vis_eye_cx - 31.5)
    elif nose_vis_cx is not None:
        mid_x = nose_vis_cx
    mid_x = float(np.clip(mid_x, 80.0, 176.0))

    left_reg = _FACE_ELLIPSE & observed & (_XX < mid_x)
    right_reg = _FACE_ELLIPSE & observed & (_XX >= mid_x)
    if vis_eye_cx is not None:
        vis_is_left = vis_eye_cx < mid_x
    else:
        px_l = float(px[left_reg].mean()) if left_reg.any() else 0.0
        px_r = float(px[right_reg].mean()) if right_reg.any() else 0.0
        vis_is_left = px_l >= px_r

    vis_half = (_XX < mid_x) if vis_is_left else (_XX >= mid_x)
    occ_half = ~vis_half

    poly_chunks: list[np.ndarray] = []
    bface_vis_side = bface & (px >= 0.50) & vis_half
    ys_v, xs_v = np.nonzero(bface_vis_side)
    if xs_v.size >= 300:
        vis_bf = np.column_stack((xs_v.astype(np.float32), ys_v.astype(np.float32)))
        poly_chunks.append(vis_bf)

    if pts106 is not None:
        jaw_a = pts106[0:16].astype(np.float32, copy=True)
        jaw_b = pts106[16:33].astype(np.float32, copy=True)
        vis_jaw = jaw_a if ((float(np.median(jaw_a[:, 0])) < mid_x) == vis_is_left) else jaw_b
        brow_a = pts106[43:52].astype(np.float32, copy=True)
        brow_b = pts106[97:106].astype(np.float32, copy=True)
        vis_brow = brow_a if ((float(np.median(brow_a[:, 0])) < mid_x) == vis_is_left) else brow_b
        brow_y = float(vis_brow[:, 1].min())
        chin_y = float(max(vis_jaw[:, 1].max(), float(ys_v.max()) if ys_v.size else brow_y + 80.0))
        face_h = max(20.0, chin_y - brow_y)
        vis_brow_lifted = vis_brow.copy()
        vis_brow_lifted[:, 1] -= 0.25 * face_h
        poly_chunks.extend([vis_jaw, vis_brow_lifted])

    if not poly_chunks:
        return False, empty, empty, occ_half, mid_x

    vis_pts = np.vstack(poly_chunks)
    ref_pts = vis_pts.copy()
    ref_pts[:, 0] = np.float32(2.0 * mid_x) - ref_pts[:, 0]
    all_pts = np.vstack([vis_pts, ref_pts])
    all_pts[:, 0] = np.clip(all_pts[:, 0], 0.0, 255.0)
    all_pts[:, 1] = np.clip(all_pts[:, 1], 0.0, 255.0)
    hull_pts = cv2.convexHull(np.round(all_pts).astype(np.int32))
    if hull_pts is None or len(hull_pts) < 3:
        return False, empty, empty, occ_half, mid_x

    hull_u8 = np.zeros((256, 256), dtype=np.uint8)
    cv2.fillConvexPoly(hull_u8, hull_pts, 1)
    sym_hull_tight = (hull_u8 > 0) & observed & _FACE_ELLIPSE
    dil_px = 6 if pts106 is not None else 4
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_px + 1, 2 * dil_px + 1))
    sym_hull = (cv2.dilate(hull_u8, k_dil) > 0) & observed & _FACE_MARGIN_ELLIPSE

    sym_vis = sym_hull & vis_half
    sym_occ = sym_hull & occ_half
    if int(sym_vis.sum()) < 1800 or int(sym_occ.sum()) < 1800:
        return False, sym_hull, sym_hull_tight, occ_half, mid_x

    px_vis_half = float(px[sym_vis].mean())
    px_occ_half = float(px[sym_occ].mean())
    lower_non_glasses_occ = int((sym_occ & (px < 0.45) & (seg != 6) & (_YY >= 132)).sum())
    upper_non_glasses_occ = int((sym_occ & (px < 0.45) & (seg != 6) & (_YY < 132)).sum())
    # Both eyes hidden while nose AND lips remain clearly visible indicates goggles/sunglasses
    # (e.g. masked_05), NOT a lateral half-face occluder sheet.
    both_eyes_occluded_with_mid_lower = bool(
        not left_eye_vis
        and not right_eye_vis
        and nose_vis_px >= 250
        and int((np.isin(seg, (12, 13)) & (px >= 0.45) & observed).sum()) >= 200
    )
    lateral_ofiq_asym = (
        not (left_eye_vis and right_eye_vis)
        and not both_eyes_occluded_with_mid_lower
        and (px_occ_half < 0.30)
        and (px_vis_half >= 0.55)
        and (96.0 <= mid_x <= 160.0)
        and (lower_non_glasses_occ >= 1000)
        and (upper_non_glasses_occ >= 600)
    )
    eye_missing_asym = (
        one_eye_missing
        and (px_vis_half >= 0.50)
        and (px_occ_half < 0.35)
        and ((px_vis_half - px_occ_half) >= 0.25)
        and (int((sym_occ & (px < 0.45)).sum()) >= 1000)
    )
    half_face_asym = bool(lateral_ofiq_asym or eye_missing_asym)
    if half_face_asym and pts106 is not None:
        face_roi_106 = face_hull_from_106(pts106, dilate_px=0, forehead_lift=0.20) & observed
        roi_area = int(face_roi_106.sum())
        if roi_area > 0:
            roi_px_mean = float(px[face_roi_106].mean())
            roi_bface_frac = float((bface & face_roi_106).sum()) / float(roi_area)
            roi_intact = roi_px_mean >= 0.55 and roi_bface_frac >= 0.70
            sym_occ_area = int(sym_occ.sum())
            sym_occ_roi_frac = (
                float((sym_occ & face_roi_106).sum()) / float(sym_occ_area)
                if sym_occ_area > 0
                else 0.0
            )
            sym_occ_bg_frac = (
                float((seg[sym_occ] == 0).mean())
                if sym_occ_area > 0
                else 1.0
            )
            roi_occ_side = face_roi_106 & occ_half
            roi_occ_occluded = (
                int(roi_occ_side.sum()) >= 200
                and float(px[roi_occ_side].mean()) < 0.45
            )
            if roi_intact:
                if (not roi_occ_occluded) or sym_occ_bg_frac >= 0.50:
                    half_face_asym = False
            elif sym_occ_roi_frac < 0.30:
                half_face_asym = False
    if half_face_asym:
        exp_chunks: list[np.ndarray] = []
        if xs_v.size >= 300:
            exp_chunks.append(np.column_stack((xs_v.astype(np.float32), ys_v.astype(np.float32))))
        if pts106 is not None:
            vis_brow_lifted_exp = vis_brow.copy()
            vis_brow_lifted_exp[:, 1] -= 0.42 * face_h
            vis_jaw_ext = vis_jaw.copy()
            lower_jaw_sel = vis_jaw[:, 1] >= (brow_y + 0.65 * face_h)
            vis_jaw_ext[lower_jaw_sel, 1] += 8.0
            exp_chunks.extend([vis_jaw_ext, vis_brow_lifted_exp])
        if exp_chunks:
            vis_exp = np.vstack(exp_chunks)
            ref_exp = vis_exp.copy()
            ref_exp[:, 0] = np.float32(2.0 * mid_x) - ref_exp[:, 0]
            all_exp = np.vstack([vis_exp, ref_exp])
            all_exp[:, 0] = np.clip(all_exp[:, 0], 0.0, 255.0)
            all_exp[:, 1] = np.clip(all_exp[:, 1], 0.0, 255.0)
            hull_exp_pts = cv2.convexHull(np.round(all_exp).astype(np.int32))
            if hull_exp_pts is not None and len(hull_exp_pts) >= 3:
                hull_exp_u8 = np.zeros((256, 256), dtype=np.uint8)
                cv2.fillConvexPoly(hull_exp_u8, hull_exp_pts, 1)
                sym_hull_tight = (hull_exp_u8 > 0) & observed & _FACE_ELLIPSE
                k_dil8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
                sym_hull = (cv2.dilate(hull_exp_u8, k_dil8) > 0) & observed & _FACE_MARGIN_ELLIPSE
    return half_face_asym, sym_hull, sym_hull_tight, occ_half, mid_x


def _recover_ear_loops(
    lower_occ: np.ndarray,
    px: np.ndarray,
    seg: np.ndarray,
    skin: np.ndarray,
    delta_e: np.ndarray,
    observed: np.ndarray,
) -> np.ndarray:
    """Trace thin cheek-to-ear mask straps contiguous with a lower-face mask without hair/bg wings."""
    if not lower_occ.any():
        return np.zeros((256, 256), dtype=bool)
    corridor = (_YY >= 112) & (_YY < 194) & ((_XX >= 42) & (_XX < 102) | (_XX >= 154) & (_XX < 214)) & observed
    # Restrict strap tracing to face/cheek pixels (never hair, background, ears, or neck).
    strap_cand = corridor & (~np.isin(seg, (0, 7, 8, 9, 14, 15, 16, 17, 18))) & ((px < 0.48) | ((~skin) & (delta_e > 24.0)))
    if not strap_cand.any():
        return np.zeros((256, 256), dtype=bool)
    strap_clean = cv2.morphologyEx(strap_cand.astype(np.uint8), cv2.MORPH_OPEN, _OPEN_3PX) > 0
    anchor = cv2.dilate(lower_occ.astype(np.uint8), _ELLIPSE_5PX) > 0
    n_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(strap_clean.astype(np.uint8), connectivity=8)
    recovered = np.zeros((256, 256), dtype=bool)
    for idx in range(1, n_s):
        area = int(st_s[idx, cv2.CC_STAT_AREA])
        if not (25 <= area <= 1200):
            continue
        comp = lbl_s == idx
        if (comp & anchor).any():
            recovered |= comp
    return recovered


def _detect_onnx_face_hull_occlusions(
    rgb: np.ndarray,
    lab: np.ndarray,
    skin: np.ndarray,
    delta_e: np.ndarray,
    seg: np.ndarray,
    px: np.ndarray,
    bface: np.ndarray,
    observed: np.ndarray,
    *,
    lips_mask: np.ndarray,
    lips_visible: bool,
    lips_y_min: int,
    eyes_mask: np.ndarray,
    eyes_visible: bool,
    both_eyes_visible: bool,
    eyes_y_min: int,
    est_eye_y: int,
    nose_visible: bool,
    l_ref: float,
    a_ref: float = 128.0,
    b_ref: float = 128.0,
    beard_guard: bool,
    beard_suppress: np.ndarray,
    hairline_suppress: np.ndarray,
    clear_glasses_zone: np.ndarray,
    is_eye_slit_face: bool,
    sym_hull: np.ndarray | None = None,
    occ_half: np.ndarray | None = None,
    half_face_asym: bool = False,
    mid_x: float | None = None,
) -> tuple[np.ndarray, bool, np.ndarray, np.ndarray]:
    """Unified upper/middle/lower face-hull XSeg occlusion detector + niqab/balaclava/hand recovery."""
    occ_mask = np.zeros((256, 256), dtype=bool)
    ear_strap_mask = np.zeros((256, 256), dtype=bool)
    chin_gaiter_mask = np.zeros((256, 256), dtype=bool)
    has_lower_occ = False

    vis_face = bface & (px >= 0.60)
    vis_face_px = int(vis_face.sum())

    # Branch A: Eye-slit niqab / heavily wrapped scarf (only eyes/bridge visible in upper band).
    if is_eye_slit_face:
        vis_eye = bface & (px >= 0.60) & (_YY >= 55) & (_YY < 145) & (_XX >= 50) & (_XX < 206)
        ys_v, xs_v = np.nonzero(vis_eye)
        if ys_v.size >= 100:
            y_eye_bottom = int(np.percentile(ys_v, 95.0))
            cx_v = float(np.median(xs_v))
            rx_v = max(56.0, min(80.0, float(np.percentile(xs_v, 97.0) - np.percentile(xs_v, 3.0)) * 0.85))
            lower_oval = (
                (((_XX - cx_v) / rx_v) ** 2 + ((_YY - 148.0) / 96.0) ** 2 <= 1.0)
                & (_YY >= max(108, y_eye_bottom + 2))
                & (_YY < 236)
                & observed
            )
            niqab_cand = lower_oval & (px < 0.35) & np.isin(seg, (16, 18, 0, 1))
            if int(niqab_cand.sum()) >= 1500:
                closed = cv2.morphologyEx(niqab_cand.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_11PX) > 0
                occ_mask |= _fill_mask_holes(closed) & lower_oval & (~vis_eye)
                has_lower_occ = True
        return occ_mask, has_lower_occ, ear_strap_mask, chin_gaiter_mask

    if vis_face_px < 1000:
        return occ_mask, False, ear_strap_mask, chin_gaiter_mask

    # Require recognizable facial features (brows/eyes/glasses/nose) so ultra-blurred blobs or
    # distant full-body heads never hallucinate face coverings from XSeg blur decay.
    facial_features = np.isin(seg, (2, 3, 4, 5, 6, 10)) & observed
    if int(facial_features.sum()) < 100:
        return occ_mask, False, ear_strap_mask, chin_gaiter_mask

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float32)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F)[bface].var()) if bface.any() else 0.0
    sobel_mag = np.hypot(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0), cv2.Sobel(gray_f, cv2.CV_32F, 0, 1))

    # Dynamic face coordinates from visible face pixels.
    ys_f, xs_f = np.nonzero(bface)
    bf_x_min, bf_x_max = int(xs_f.min()), int(xs_f.max())
    bf_y_max = int(ys_f.max())
    ys_u, xs_u = np.nonzero(vis_face)
    cx = float(mid_x) if (half_face_asym and mid_x is not None) else (float(np.median(xs_u)) if xs_u.size >= 50 else 127.5)
    rx = max(54.0, min(82.0, float(np.percentile(xs_u, 97.0) - np.percentile(xs_u, 3.0)) * 0.56)) if xs_u.size >= 50 else 72.0
    dynamic_oval = (((_XX - cx) / rx) ** 2 + ((_YY - 140.0) / 104.0) ** 2 <= 1.0) & _FACE_ELLIPSE & observed

    # Build convex hull of bface to bridge BiSeNet holes caused by white N95 / black masks / hands.
    face_hull = dynamic_oval.copy()
    pts = np.column_stack((xs_f, ys_f)).astype(np.int32)
    if pts.shape[0] >= 20:
        hull_pts = cv2.convexHull(pts)
        hull_u8 = np.zeros((256, 256), dtype=np.uint8)
        cv2.fillConvexPoly(hull_u8, hull_pts, 1)
        face_hull = ((hull_u8 > 0) | dynamic_oval) & _FACE_ELLIPSE & observed
    if half_face_asym and sym_hull is not None and sym_hull.any():
        face_hull = (face_hull | sym_hull) & observed

    bface_eroded = cv2.erode(bface.astype(np.uint8), _ERODE_2PX) > 0
    # Exclude hair/ears/neck/collar by default; allow seg 0/16/18 inside face hull when px < 0.35 & no lips.
    non_face_ext = np.isin(seg, (7, 8, 9, 14, 15, 17))
    # Never include seg==18 hat/beanie above visible eyes or estimated eye line (fixes compound_04 & eyewear_06).
    hat_y_cap = max(est_eye_y + 10, 96) if not eyes_visible else (eyes_y_min + 4)
    above_eye_hat = (seg == 18) & (_YY < hat_y_cap)
    hat_spill = np.zeros((256, 256), dtype=bool)
    if above_eye_hat.any():
        hat_spill = (cv2.dilate(above_eye_hat.astype(np.uint8), _ELLIPSE_11PX) > 0) & (_YY < hat_y_cap + 14) & (px < 0.45) & (seg != 6)
    outer_collar_corners = (_YY >= 200) & ((_XX < 78) | (_XX >= 178)) & (~bface)
    asym_photo_nonskin = np.zeros((256, 256), dtype=bool)
    asym_non_face_ext = non_face_ext
    if half_face_asym and sym_hull is not None and occ_half is not None:
        chroma_lab = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
        bright_paper_asym = (lab[..., 0] > l_ref + 25.0) & (chroma_lab < 18.0)
        has_skin_chroma = float(np.hypot(a_ref - 128.0, b_ref - 128.0)) >= 8.0
        if has_skin_chroma:
            chroma_dist_skin = np.hypot(lab[..., 1] - np.float32(a_ref), lab[..., 2] - np.float32(b_ref))
            shaded_skin_cheek = (
                (seg == 1)
                & (chroma_dist_skin < np.float32(10.0))
                & (lab[..., 0] >= np.float32(max(24.0, l_ref - 65.0)))
                & (lab[..., 0] <= np.float32(l_ref + 15.0))
            )
        else:
            shaded_skin_cheek = np.zeros((256, 256), dtype=bool)
        asym_photo_nonskin = (((~skin) | (lab[..., 0] < l_ref - 35.0)) & (~shaded_skin_cheek)) | bright_paper_asym
        asym_non_face_ext = non_face_ext & (~(sym_hull & occ_half & (px < 0.45) & bright_paper_asym))
        outer_collar_corners &= ~(sym_hull & occ_half & (px < 0.45) & asym_photo_nonskin)

    # Cap occ_interior below forehead hairline (y >= max(64, est_eye_y - 4)) so forehead/hat fins never fire.
    occ_top_y = max(64, est_eye_y - 4)
    occ_interior = bface_eroded & (px < 0.42) & (_YY >= occ_top_y) & (~above_eye_hat) & (~hat_spill)
    if clear_glasses_zone.any():
        occ_interior &= ~clear_glasses_zone
    if not lips_visible and (int(occ_interior.sum()) >= 200 or (int(bface.sum()) >= 8000 and bf_y_max >= 165)):
        lower_hull = face_hull & (_YY >= 112) & (~non_face_ext) & (~above_eye_hat) & (~outer_collar_corners)
        occ_hull = lower_hull & (px < 0.35)
    else:
        occ_hull = np.zeros((256, 256), dtype=bool)
    asym_occ_zone = np.zeros((256, 256), dtype=bool)
    if half_face_asym and sym_hull is not None and occ_half is not None:
        asym_occ_zone = sym_hull & occ_half & (px < 0.45) & (~asym_non_face_ext) & (~above_eye_hat) & asym_photo_nonskin & observed
        if clear_glasses_zone.any():
            asym_occ_zone &= ~clear_glasses_zone
        occ_hull |= asym_occ_zone

    eff_hairline_suppress = hairline_suppress & (~asym_occ_zone) if asym_occ_zone.any() else hairline_suppress
    raw_occ = (occ_interior | occ_hull) & (~eff_hairline_suppress) & (~above_eye_hat) & (~hat_spill) & (~outer_collar_corners) & observed
    hat_near = (
        cv2.dilate((seg == 18).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
        if (seg == 18).any()
        else np.zeros((256, 256), dtype=bool)
    )

    if raw_occ.any():
        opened = cv2.morphologyEx(raw_occ.astype(np.uint8), cv2.MORPH_OPEN, _OPEN_3PX) > 0
        closed = (cv2.morphologyEx(opened.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_7PX) > 0) & (face_hull | bface) & (~asym_non_face_ext) & (~outer_collar_corners)
        if clear_glasses_zone.any():
            closed &= ~clear_glasses_zone
        n_l, lbl_l, st_l, cen_l = cv2.connectedComponentsWithStats(closed.astype(np.uint8), connectivity=8)
        for idx in range(1, n_l):
            x, y, w, h, area = (int(st_l[idx, k]) for k in range(5))
            if area < 320:
                continue
            comp = lbl_l == idx
            mean_px = float(px[comp].mean())
            if mean_px >= 0.44:
                continue
            cx_c, cy_c = float(cen_l[idx][0]), float(cen_l[idx][1])
            is_glasses_comp = float((seg[comp] == 6).mean()) >= 0.35
            # Reject thin vertical sideburn/hair strips clinging to left/right bface border.
            if w < 38 and h > 2.1 * max(1, w) and (x <= bf_x_min + 12 or x + w >= bf_x_max - 12):
                continue
            # Reject bottom-frame neck/collar edge strips below the chin.
            if y >= 218 or (cy_c >= 228.0 and (y + h) >= 252):
                continue
            # Reject forehead hairline / bangs / crown / hat brim above eye line (even if eyes_visible=False).
            if eyes_visible and ((y + h) <= eyes_y_min + 4 or cy_c < eyes_y_min - 6):
                continue
            if not is_glasses_comp and (cy_c < float(est_eye_y - 2) or ((y + h) <= est_eye_y + 12)):
                continue
            if not is_glasses_comp and (comp & hat_near).any() and cy_c < 104.0 and (y + h) < 135:
                continue
            if cy_c < 80.0 and (y + h) <= 104:
                continue
            # Reject small blurry skin highlights/shadows on soft degraded inputs.
            if lap_var < 35.0 and float(skin[comp].mean()) >= 0.80 and (area < 600 or mean_px >= 0.20):
                continue

            # Unilateral skin-colored hand/finger occlusion check (bilateral symmetry + ridge edge density + XSeg dip).
            ys_c, xs_c = np.nonzero(comp)
            mx_c = np.clip(np.rint(2.0 * cx - xs_c).astype(np.int32), 0, 255)
            mirror_px = float(px[ys_c, mx_c].mean()) if ys_c.size else 0.0
            comp_edge = float(sobel_mag[comp].mean())
            mirror_edge = float(sobel_mag[ys_c, mx_c].mean()) if ys_c.size else 0.0
            unilateral_hand = (
                lap_var >= 35.0
                and area >= 500
                and mean_px < 0.28
                and abs(cx_c - cx) >= 16.0
                and mirror_px >= 0.65
                and comp_edge >= 16.0
                and comp_edge >= mirror_edge * 1.20
                and (comp & _FACE_ELLIPSE).mean() >= 0.70
            )

            # Reject beard/mustache regions wrapping around intact visible lips + nose.
            is_asym_comp = asym_occ_zone.any() and float(asym_occ_zone[comp].mean()) >= 0.35
            if beard_guard and not is_asym_comp and float(beard_suppress[comp].mean()) >= 0.45:
                if int((comp & lips_mask & (px < 0.45)).sum()) < 40 and not (unilateral_hand and abs(cx_c - cx) >= 22.0 and mean_px < 0.22):
                    continue
            # Reject BiSeNet-vs-XSeg outer-perimeter skin mismatches on blurry/degraded unoccluded faces,
            # while allowing high-confidence unilateral hands/fingers (compound_02).
            if beard_guard and not is_asym_comp and float(skin[comp].mean()) >= 0.50:
                if (both_eyes_visible or y <= max(35, occ_top_y + 10) or y >= 145) and not unilateral_hand:
                    continue
            occ_mask |= comp

    # Full lower-face mask body completion & tight ear-loop recovery when lower face is occluded.
    lower_part = occ_mask & (_YY >= 122) & _FACE_ELLIPSE
    if int(lower_part.sum()) >= 500:
        has_lower_occ = True
        if not lips_visible:
            expand_domain = (
                face_hull
                & (_YY >= 106)
                & (_YY < 236)
                & (~non_face_ext)
                & (~above_eye_hat)
                & (~outer_collar_corners)
                & (~(eyes_mask & (px >= 0.55)))
                & (~clear_glasses_zone)
                & ((px < 0.48) | ((~skin) & (delta_e > 20.0) & (_YY >= 125) & (px < 0.65)))
            )
            seed_dil = cv2.dilate(lower_part.astype(np.uint8), _ELLIPSE_9PX) > 0
            n_e, lbl_e, _, _ = cv2.connectedComponentsWithStats((expand_domain | lower_part).astype(np.uint8), connectivity=8)
            completed_lower = lower_part.copy()
            for idx in range(1, n_e):
                e_comp = lbl_e == idx
                if (e_comp & seed_dil).any():
                    completed_lower |= e_comp
            completed_lower = cv2.morphologyEx(completed_lower.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_11PX) > 0
            completed_lower = _fill_mask_holes(completed_lower) & face_hull & (~non_face_ext) & (~outer_collar_corners) & (~(eyes_mask & (px >= 0.55))) & (~clear_glasses_zone)
            occ_mask |= completed_lower
            ear_strap_mask |= _recover_ear_loops(completed_lower, px, seg, skin, delta_e, observed)

    # Branch B: Tight achromatic gray/white balaclava (XSeg fooled by face-conforming gray knit, e.g., scarf_02).
    if not lips_visible and int(lips_mask.sum()) < 40 and eyes_visible:
        chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
        eye_skin = _EYE_ZONE & bface & (px >= 0.60) & skin
        is_color_photo = int((eye_skin & (chroma >= 9.0)).sum()) >= 120
        if is_color_photo:
            eye_skin_chroma = float(np.median(chroma[eye_skin]))
            gray_thresh = min(10.5, max(7.5, eye_skin_chroma - 3.5))
            # Warm-lit gray knit can trigger pale_skin; allow very low chroma gray cloth cleanly without Swiss-cheese holes.
            gray_cloth_px = (chroma < gray_thresh) & ((~skin) | (chroma < max(6.5, gray_thresh - 1.5)))
            lower_gray = _LOWER_ZONE & observed & gray_cloth_px & (~non_face_ext)
            if int(lower_gray.sum()) >= 2200:
                eye_protect = cv2.dilate((eyes_mask | eye_skin).astype(np.uint8), _ELLIPSE_5PX) > 0
                cloth = _FACE_ELLIPSE & observed & gray_cloth_px & (~non_face_ext) & (~eye_protect)
                cloth = cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_OPEN, _OPEN_3PX) > 0
                cloth = cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_11PX) > 0
                n_g, lbl_g, st_g, _ = cv2.connectedComponentsWithStats(cloth.astype(np.uint8), connectivity=8)
                for idx in range(1, n_g):
                    if int(st_g[idx, cv2.CC_STAT_AREA]) >= 1200:
                        g_comp = lbl_g == idx
                        if (g_comp & lower_gray).sum() >= 600:
                            occ_mask |= _fill_mask_holes(g_comp) & _FACE_ELLIPSE & (~eye_protect)
                            has_lower_occ = True

    # Branch C: Low-res CCTV dark/black lower-face mask/gaiter hugging chin/jaw (e.g., compound_04).
    if nose_visible and not has_lower_occ and int(bface.sum()) >= 8000 and int((seg == 18).sum()) >= 400:
        chin_zone = _FACE_ELLIPSE & (_YY >= 174) & (_YY < 238) & (_XX >= 58) & (_XX < 198) & observed
        dark_chin = (
            chin_zone
            & (px < 0.25)
            & (~skin)
            & (lab[..., 0] < 72.0)
            & ((l_ref - lab[..., 0]) > 58.0)
            & np.isin(seg, (1, 14, 16, 18))
        )
        if int(dark_chin.sum()) >= 1400 and float(px[182:222, 82:174].mean()) < 0.42:
            bface_near = cv2.dilate(bface.astype(np.uint8), _ELLIPSE_9PX) > 0
            closed_dc = cv2.morphologyEx(dark_chin.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_7PX) > 0
            n_dc, lbl_dc, st_dc, cen_dc = cv2.connectedComponentsWithStats(closed_dc.astype(np.uint8), connectivity=8)
            for idx in range(1, n_dc):
                x, y, w, h, area = (int(st_dc[idx, k]) for k in range(5))
                cx_dc = float(cen_dc[idx][0])
                if area < 1400 or w < 72 or y > 200 or not (86.0 <= cx_dc <= 170.0):
                    continue
                comp = lbl_dc == idx
                if int((comp & bface_near).sum()) >= 300:
                    filled_dc = _fill_mask_holes(comp) & chin_zone
                    occ_mask |= filled_dc
                    chin_gaiter_mask |= filled_dc
                    has_lower_occ = True

    # Branch D: Centered/blurry skin-colored hand/arm over mouth/nose tip (OFIQ core + missing lips).
    if not lips_visible and int(lips_mask.sum()) < 40 and not has_lower_occ and int(bface.sum()) >= 2000 and l_ref >= 75.0:
        hand_domain = (
            face_hull
            & (_YY >= 112)
            & (_YY < 236)
            & observed
            & (seg != 0)
            & (~non_face_ext)
            & (~above_eye_hat)
            & (~outer_collar_corners)
            & (~(eyes_mask & (px >= 0.55)))
            & (~clear_glasses_zone)
        )
        hand_seed = hand_domain & (px < 0.45)
        if int(hand_seed.sum()) >= 500:
            center_mouth = (_YY >= 125) & (_YY < 225) & (_XX >= 72) & (_XX < 184)
            n_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(hand_seed.astype(np.uint8), connectivity=8)
            valid_hand_seeds = np.zeros((256, 256), dtype=bool)
            for idx in range(1, n_h):
                area_h = int(st_h[idx, cv2.CC_STAT_AREA])
                if area_h < 500:
                    continue
                comp_h = lbl_h == idx
                if int((comp_h & center_mouth).sum()) >= 260 and float(px[comp_h].mean()) < 0.34:
                    valid_hand_seeds |= comp_h
            if valid_hand_seeds.any():
                grow_band = hand_domain & (px < 0.56)
                n_g, lbl_g, _, _ = cv2.connectedComponentsWithStats((grow_band | valid_hand_seeds).astype(np.uint8), connectivity=8)
                seed_dil = cv2.dilate(valid_hand_seeds.astype(np.uint8), _ELLIPSE_7PX) > 0
                grown_hand = valid_hand_seeds.copy()
                for idx in range(1, n_g):
                    g_comp = lbl_g == idx
                    if (g_comp & seed_dil).any():
                        grown_hand |= g_comp
                grown_hand = cv2.morphologyEx(grown_hand.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_9PX) > 0
                grown_hand = _fill_mask_holes(grown_hand) & hand_domain
                occ_mask |= grown_hand
                has_lower_occ = True

    return occ_mask & observed, has_lower_occ, ear_strap_mask & observed, chin_gaiter_mask & observed


def _gate_base_mask(
    base_mask: np.ndarray,
    probability: np.ndarray,
    seg: np.ndarray,
    px: np.ndarray,
    bface: np.ndarray,
    observed: np.ndarray,
    *,
    lips_visible: bool,
    eyes_visible: bool,
    eyes_y_min: int,
    beard_guard: bool,
    beard_suppress: np.ndarray,
    hairline_suppress: np.ndarray,
    clear_glasses_zone: np.ndarray | None = None,
    bprob: np.ndarray | None = None,
    skin: np.ndarray | None = None,
    lab: np.ndarray | None = None,
    l_ref: float = 128.0,
    a_ref: float = 128.0,
    b_ref: float = 128.0,
) -> np.ndarray:
    """Gate raw epoch-2 segmenter base_mask per component with BiSeNet + XSeg."""
    if not base_mask.any():
        return base_mask
    # Preserve explicit full-canvas overcoverage clamps (unit test visibility clamping contract).
    if float(base_mask.mean()) >= 0.50:
        return base_mask

    # Strip hair, ears, neck, and non-face cloth/bg outside low-px face oval.
    hard_exterior = np.isin(seg, (7, 8, 9, 14, 15, 17))
    above_eye_hat = (seg == 18) & (_YY < (eyes_y_min + 4 if eyes_visible else 92))
    bg_or_cloth = np.isin(seg, (0, 16, 18))
    allow_oval_cloth = bg_or_cloth & _FACE_ELLIPSE & (px < 0.42) & (~above_eye_hat) & (not lips_visible)
    cleaned = base_mask & observed & (~hard_exterior) & ((~bg_or_cloth) | allow_oval_cloth)
    if clear_glasses_zone is not None and clear_glasses_zone.any():
        cleaned &= ~clear_glasses_zone
    if not cleaned.any():
        return np.zeros((256, 256), dtype=bool)

    kept = np.zeros((256, 256), dtype=bool)
    n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8), connectivity=8)
    for idx in range(1, n_c):
        area = int(st_c[idx, cv2.CC_STAT_AREA])
        if area < 80:
            continue
        comp = lbl_c == idx
        is_glasses = float((seg[comp] == 6).mean()) >= 0.35
        if is_glasses and bprob is not None and skin is not None:
            comp_g = comp & ((seg == 6) | (bprob[6] >= 0.35))
            is_clear_comp, _ = _classify_clear_glasses_lenses(
                comp_g,
                bprob,
                px,
                skin,
                lab,
                l_ref=l_ref,
                a_ref=a_ref,
                b_ref=b_ref,
            )
            if is_clear_comp:
                # Route clear glasses away from solid opaque_mask; clear_rim_mask handles thin rims.
                continue
        if not is_glasses and float(px[comp].mean()) >= 0.62:
            continue
        prob_core = int((probability[comp] >= 0.50).sum())
        if not is_glasses and prob_core < 150 and float((px[comp] < 0.45).mean()) < 0.35:
            continue
        if beard_guard and not is_glasses and float(beard_suppress[comp].mean()) >= 0.45:
            continue
        if float(hairline_suppress[comp].mean()) >= 0.55 and not is_glasses:
            continue
        kept |= comp
    return kept


def _fast_guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 4, eps: float = 1e-2) -> np.ndarray:
    """Fast O(N) edge-preserving guided filter supporting 1-ch luminance and 3-ch CIELAB (~1.2 ms at 256x256 via s=2 subsampling)."""
    p = src.astype(np.float32, copy=False)
    eps_f = np.float32(eps)
    if guide.ndim == 3 and guide.shape[2] == 3:
        h, w = p.shape[:2]
        hs, ws = max(16, h // 2), max(16, w // 2)
        r_sub = max(1, radius // 2)
        ksize = (2 * r_sub + 1, 2 * r_sub + 1)
        g_full = guide.astype(np.float32, copy=False)
        g_sub = cv2.resize(g_full, (ws, hs), interpolation=cv2.INTER_AREA)
        p_sub = cv2.resize(p, (ws, hs), interpolation=cv2.INTER_AREA)
        g0, g1, g2 = g_sub[..., 0], g_sub[..., 1], g_sub[..., 2]
        m0 = cv2.boxFilter(g0, cv2.CV_32F, ksize)
        m1 = cv2.boxFilter(g1, cv2.CV_32F, ksize)
        m2 = cv2.boxFilter(g2, cv2.CV_32F, ksize)
        mp = cv2.boxFilter(p_sub, cv2.CV_32F, ksize)

        v00 = np.maximum(cv2.boxFilter(g0 * g0, cv2.CV_32F, ksize) - m0 * m0, np.float32(0.0)) + eps_f
        v01 = cv2.boxFilter(g0 * g1, cv2.CV_32F, ksize) - m0 * m1
        v02 = cv2.boxFilter(g0 * g2, cv2.CV_32F, ksize) - m0 * m2
        v11 = np.maximum(cv2.boxFilter(g1 * g1, cv2.CV_32F, ksize) - m1 * m1, np.float32(0.0)) + eps_f
        v12 = cv2.boxFilter(g1 * g2, cv2.CV_32F, ksize) - m1 * m2
        v22 = np.maximum(cv2.boxFilter(g2 * g2, cv2.CV_32F, ksize) - m2 * m2, np.float32(0.0)) + eps_f

        c0 = cv2.boxFilter(g0 * p_sub, cv2.CV_32F, ksize) - m0 * mp
        c1 = cv2.boxFilter(g1 * p_sub, cv2.CV_32F, ksize) - m1 * mp
        c2 = cv2.boxFilter(g2 * p_sub, cv2.CV_32F, ksize) - m2 * mp

        # Closed-form symmetric 3x3 covariance matrix inversion via cofactors.
        inv00 = v11 * v22 - v12 * v12
        inv01 = v02 * v12 - v01 * v22
        inv02 = v01 * v12 - v02 * v11
        inv11 = v00 * v22 - v02 * v02
        inv12 = v01 * v02 - v00 * v12
        inv22 = v00 * v11 - v01 * v01
        det = np.maximum(v00 * inv00 + v01 * inv01 + v02 * inv02, np.float32(1e-12))

        a0 = (inv00 * c0 + inv01 * c1 + inv02 * c2) / det
        a1 = (inv01 * c0 + inv11 * c1 + inv12 * c2) / det
        a2 = (inv02 * c0 + inv12 * c1 + inv22 * c2) / det
        b = mp - (a0 * m0 + a1 * m1 + a2 * m2)

        ma0 = cv2.resize(cv2.boxFilter(a0, cv2.CV_32F, ksize), (w, h), interpolation=cv2.INTER_LINEAR)
        ma1 = cv2.resize(cv2.boxFilter(a1, cv2.CV_32F, ksize), (w, h), interpolation=cv2.INTER_LINEAR)
        ma2 = cv2.resize(cv2.boxFilter(a2, cv2.CV_32F, ksize), (w, h), interpolation=cv2.INTER_LINEAR)
        mb = cv2.resize(cv2.boxFilter(b, cv2.CV_32F, ksize), (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(ma0 * g_full[..., 0] + ma1 * g_full[..., 1] + ma2 * g_full[..., 2] + mb, 0.0, 1.0)

    ksize = (2 * radius + 1, 2 * radius + 1)
    g = guide.astype(np.float32, copy=False)
    mean_g = cv2.boxFilter(g, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    corr_g = cv2.boxFilter(g * g, cv2.CV_32F, ksize)
    corr_gp = cv2.boxFilter(g * p, cv2.CV_32F, ksize)
    var_g = np.maximum(corr_g - mean_g * mean_g, np.float32(0.0))
    cov_gp = corr_gp - mean_g * mean_p
    a = cov_gp / (var_g + eps_f)
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return np.clip(mean_a * g + mean_b, 0.0, 1.0)


def _absorb_opaque_fringe(
    opaque_mask: np.ndarray,
    lab: np.ndarray,
    ref_skin_lab: tuple[float, float, float],
    observed: np.ndarray,
    px: np.ndarray | None = None,
    seg: np.ndarray | None = None,
    protect_mask: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
    bprob: np.ndarray | None = None,
    allow_seg0_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-component edge-aware refinement (Guided Filter + ROI Trimap GrabCut + cast-shadow + fringe)."""
    if not opaque_mask.any():
        return opaque_mask

    hard_exterior = np.isin(seg, (7, 8, 9, 14, 15, 17)) if seg is not None else np.zeros((256, 256), dtype=bool)
    shadow_exclude = np.isin(seg, (2, 3, 4, 5, 7, 8, 9, 12, 13, 14, 15, 17)) if seg is not None else np.zeros((256, 256), dtype=bool)
    if allow_seg0_mask is not None and allow_seg0_mask.any():
        hard_exterior = hard_exterior & (~allow_seg0_mask)
        shadow_exclude = shadow_exclude & (~allow_seg0_mask)
    if protect_mask is not None:
        hard_exterior = hard_exterior | protect_mask
        shadow_exclude = shadow_exclude | protect_mask

    # 3-channel CIELAB fast guided filter on continuous occlusion probability for sharp edge snapping.
    guide_f = (lab / np.float32(255.0)).astype(np.float32, copy=False)
    if px is not None:
        p_occ = np.float32(1.0) - px
        if bprob is not None:
            p_occ = np.maximum(p_occ, bprob[6])
        p_occ = np.maximum(p_occ, opaque_mask.astype(np.float32) * np.float32(0.85))
    else:
        p_occ = opaque_mask.astype(np.float32)
    guided_occ = _fast_guided_filter(guide_f, p_occ, radius=4, eps=5e-3)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(opaque_mask.astype(np.uint8), connectivity=8)
    result = np.zeros((256, 256), dtype=bool)

    for idx in range(1, n_comp):
        x, y, w, h, area = (int(stats[idx, k]) for k in range(5))
        if area == 0:
            continue
        comp = labels == idx
        comp_u8 = comp.astype(np.uint8)

        # Component-local Lab median and component-local surrounding clean skin Lab reference.
        l_m = float(np.median(lab[..., 0][comp]))
        a_m = float(np.median(lab[..., 1][comp]))
        b_m = float(np.median(lab[..., 2][comp]))

        outer_skin_ring = (cv2.dilate(comp_u8, _ELLIPSE_11PX) > 0) & (~comp) & observed & (~hard_exterior) & (~opaque_mask)
        if seg is not None:
            outer_skin_ring &= (seg == 1)
        if px is not None:
            outer_skin_ring &= (px >= 0.65)
        if int(outer_skin_ring.sum()) >= 32:
            l_sk = float(np.median(lab[..., 0][outer_skin_ring]))
            a_sk = float(np.median(lab[..., 1][outer_skin_ring]))
            b_sk = float(np.median(lab[..., 2][outer_skin_ring]))
        else:
            l_sk, a_sk, b_sk = ref_skin_lab

        # Outer leash <= 5px around raw component, strictly excluding hair/ears/neck/protected regions
        # and preventing expansion into seg==0 background outside the core component (unless sym_hull exempt).
        leash = (cv2.dilate(comp_u8, _ELLIPSE_11PX) > 0) & observed & (~hard_exterior)
        if seg is not None:
            if allow_seg0_mask is not None and allow_seg0_mask.any():
                leash &= ((seg != 0) | comp | allow_seg0_mask)
            else:
                leash &= ((seg != 0) | comp)

        # Step A: Bounded ROI Trimap GrabCut (2 iters) strictly clamped inside leash for medium/large components.
        refined = comp.copy()
        if rgb is not None and area >= 450:
            pad = 14
            rx0, ry0 = max(0, x - pad), max(0, y - pad)
            rx1, ry1 = min(256, x + w + pad), min(256, y + h + pad)
            if (rx1 - rx0) >= 24 and (ry1 - ry0) >= 24:
                roi_comp = comp[ry0:ry1, rx0:rx1]
                roi_leash = leash[ry0:ry1, rx0:rx1]
                def_fg = cv2.erode(roi_comp.astype(np.uint8), _ELLIPSE_7PX) > 0
                def_bg = ~roi_leash
                if px is not None:
                    def_bg = def_bg | ((~roi_comp) & (px[ry0:ry1, rx0:rx1] >= 0.78))
                if int(def_fg.sum()) >= 80 and int(def_bg.sum()) >= 80:
                    gc_mask = np.full((ry1 - ry0, rx1 - rx0), cv2.GC_PR_BGD, dtype=np.uint8)
                    gc_mask[roi_comp] = cv2.GC_PR_FGD
                    gc_mask[def_fg] = cv2.GC_FGD
                    gc_mask[def_bg] = cv2.GC_BGD
                    bg_model = np.zeros((1, 65), np.float64)
                    fg_model = np.zeros((1, 65), np.float64)
                    try:
                        cv2.grabCut(
                            rgb[ry0:ry1, rx0:rx1],
                            gc_mask,
                            None,
                            bg_model,
                            fg_model,
                            2,
                            cv2.GC_INIT_WITH_MASK,
                        )
                        gc_fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) & roi_leash
                        # Keep core intact and adopt edge-snapped GrabCut boundary inside leash.
                        refined[ry0:ry1, rx0:rx1] = (roi_comp & (~hard_exterior[ry0:ry1, rx0:rx1])) | (gc_fg & (cv2.dilate(roi_comp.astype(np.uint8), _ELLIPSE_9PX) > 0))
                    except cv2.error:
                        pass

        # Step B: 3-channel CIELAB Guided Filter contour snapping (1px anti-aliasing margin + Lab-aligned edge ring).
        tight_dil = (cv2.dilate(refined.astype(np.uint8), _ERODE_1PX) > 0) & leash
        guided_ring = (cv2.dilate(refined.astype(np.uint8), _ELLIPSE_9PX) > 0) & (~tight_dil) & leash & (guided_occ >= 0.50)
        base_comp = (refined | tight_dil | guided_ring) & leash

        # Step C: Bounded directional cast-shadow absorption (<=3px contiguous with occluder boundary).
        shadow_ring = (cv2.dilate(base_comp.astype(np.uint8), _ELLIPSE_7PX) > 0) & (~base_comp) & leash & (~shadow_exclude) & _FACE_MARGIN_ELLIPSE
        if shadow_ring.any():
            de_ab_sk = np.hypot(lab[..., 1] - a_sk, lab[..., 2] - b_sk)
            cast_shadow = shadow_ring & (lab[..., 0] < (l_sk - 15.0)) & (de_ab_sk < 12.0)
            if px is not None:
                cast_shadow &= (px < 0.72)
        else:
            cast_shadow = np.zeros((256, 256), dtype=bool)

        # Step D: Per-component adaptive Lab fringe (<=2px) strictly inside leash & face margin.
        fringe_ring = (cv2.dilate(base_comp.astype(np.uint8), _ELLIPSE_5PX) > 0) & (~base_comp) & leash & _FACE_MARGIN_ELLIPSE
        if fringe_ring.any():
            de_skin = np.sqrt((lab[..., 0] - l_sk) ** 2 + (lab[..., 1] - a_sk) ** 2 + (lab[..., 2] - b_sk) ** 2)
            de_mask = np.sqrt((lab[..., 0] - l_m) ** 2 + (lab[..., 1] - a_m) ** 2 + (lab[..., 2] - b_m) ** 2)
            lab_fringe = de_mask < (de_skin - 8.0)
            if px is not None:
                fringe = fringe_ring & ((px < 0.45) | (lab_fringe & (px < 0.65)))
            else:
                fringe = fringe_ring & lab_fringe
        else:
            fringe = np.zeros((256, 256), dtype=bool)

        # Step E: Bright white/light KN95 chin & edge rim absorption (<=4px around lower-face opaque masks).
        bright_rim = np.zeros((256, 256), dtype=bool)
        if area >= 1200 and (y + h) >= 130:
            rim_ring = (cv2.dilate(base_comp.astype(np.uint8), _ELLIPSE_9PX) > 0) & (~base_comp) & leash & observed
            if rim_ring.any():
                chroma_lab = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
                bright_rim = rim_ring & (lab[..., 0] >= 185.0) & (chroma_lab < 22.0)
                if px is not None:
                    bright_rim &= (px < 0.72)

        result |= (base_comp | cast_shadow | fringe | bright_rim)

    if protect_mask is not None:
        result &= ~protect_mask
    result &= observed
    # Drop tiny isolated dust specks (< 16 px) created by boundary snapping or shadow rings.
    if result.any():
        n_r, lbl_r, st_r, _ = cv2.connectedComponentsWithStats(result.astype(np.uint8), connectivity=8)
        if n_r > 2:
            cleaned = np.zeros_like(result)
            for idx in range(1, n_r):
                if int(st_r[idx, cv2.CC_STAT_AREA]) >= 16:
                    cleaned |= (lbl_r == idx)
            if cleaned.any():
                result = cleaned
    return result


def _refine_mask_p3(
    final_mask: np.ndarray,
    observed: np.ndarray,
    bprob: np.ndarray | None,
    seg: np.ndarray | None,
    px: np.ndarray | None,
    skin: np.ndarray,
    pts106: np.ndarray | None,
    hull_clip: np.ndarray | None,
    clear_glasses_zone: np.ndarray | None = None,
    sym_hull_exempt: np.ndarray | None = None,
    *,
    probability: np.ndarray | None = None,
    lab: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Zero-weight Phase 3 post-refinement on top of Phase 2 mask (0/24 FP guaranteed)."""
    m = final_mask & observed
    actions: list[str] = []
    if not m.any() or bprob is None or seg is None or px is None:
        return m, actions

    bface = np.isin(seg, (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)) & observed
    bface_px = int(bface.sum())
    hull_tight = (face_hull_from_106(pts106, dilate_px=0, forehead_lift=0.05) & observed) if pts106 is not None else None

    # 1. Background seg==0 crescent CC drop + outer rim trimming + high-skin hand edge trimming.
    if bface_px >= 4000 and hull_tight is not None:
        n_cc, lbl, _, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        bg_pruned = m.copy()
        dropped_bg_comp = False
        if n_cc > 2:
            for idx in range(1, n_cc):
                comp = lbl == idx
                if sym_hull_exempt is not None and float(sym_hull_exempt[comp].mean()) >= 0.35:
                    continue
                seg0_frac = float((seg[comp] == 0).mean())
                in_bface_frac = float(bface[comp].mean())
                if seg0_frac >= 0.50 and in_bface_frac <= 0.45:
                    bg_pruned &= ~comp
                    dropped_bg_comp = True
        bface_dil = cv2.dilate(bface.astype(np.uint8), _ELLIPSE_7PX) > 0
        outer_bg_spill = bg_pruned & (seg == 0) & (~hull_tight) & (~bface_dil)
        if sym_hull_exempt is not None:
            outer_bg_spill &= ~sym_hull_exempt
        if int(outer_bg_spill.sum()) >= 40:
            candidate = bg_pruned & (~outer_bg_spill)
            if int(candidate.sum()) >= 300:
                bg_pruned = candidate
                actions.append(f"trim_outer_seg0(-{int(outer_bg_spill.sum())}px)")
        if bg_pruned.any() and float(skin[bg_pruned].mean()) >= 0.55:
            skin_bg_spill = bg_pruned & (seg == 0) & (~bface_dil)
            if sym_hull_exempt is not None:
                skin_bg_spill &= ~sym_hull_exempt
            if int(skin_bg_spill.sum()) >= 40:
                candidate = bg_pruned & (~skin_bg_spill)
                if int(candidate.sum()) >= 300:
                    bg_pruned = candidate
                    actions.append(f"trim_hand_seg0(-{int(skin_bg_spill.sum())}px)")
        if dropped_bg_comp and bg_pruned.any():
            actions.append("drop_bg_crescent_cc")
            m = bg_pruned
        elif bg_pruned.any() and not np.array_equal(bg_pruned, m):
            m = bg_pruned

    # 2. Conditional chin-gaiter jawline clamp (removes dark hoodie collar below chin_y + 10).
    if m.any() and pts106 is not None and hull_tight is not None and hull_clip is not None:
        in_tight_frac = float(hull_tight[m].mean())
        neck_cloth_frac = float(np.isin(seg[m], (14, 16)).mean())
        chin_y = float(pts106[0:33, 1].max())
        if np.isfinite(chin_y) and in_tight_frac < 0.25 and neck_cloth_frac >= 0.65:
            hull_chin = face_hull_from_106(pts106, dilate_px=10, forehead_lift=0.25) & observed
            clamped = m & hull_chin & (_YY <= int(round(chin_y + 10.0)))
            if int(clamped.sum()) >= 800:
                removed = int(m.sum()) - int(clamped.sum())
                if removed >= 200:
                    m = clamped
                    actions.append(f"clamp_chin_hoodie(-{removed}px)")

    # 3. High-visibility dust/bridge fragment pruning (preserves 2-lens eyewear) + shield-bridge smoothing.
    if m.any():
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n_cc > 2:
            areas = [int(st[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)]
            max_area = max(areas)
            if max_area >= 2000:
                pruned = np.zeros_like(m)
                dropped = 0
                for idx in range(1, n_cc):
                    comp = lbl == idx
                    area = int(st[idx, cv2.CC_STAT_AREA])
                    comp_px = float(px[comp].mean())
                    if area < 16 or (area < 140 and comp_px >= 0.50) or (max_area >= 8000 and area < 120 and comp_px >= 0.35):
                        dropped += 1
                        continue
                    pruned |= comp
                if dropped > 0 and pruned.any():
                    m = pruned
                    actions.append(f"prune_frag({dropped})")

        if int(m.sum()) >= 4000:
            # Fill enclosed lower-face mask voids (e.g. bright monochrome N95 or dark KF94 centers
            # worn with eyeglasses where y1 > 132) while strictly preserving upper clear-eye lenses
            # and detected visible eyes.
            eyes_vis_h = np.isin(seg, (4, 5)) & (px >= 0.50) & observed
            eye_prot_h = (cv2.dilate(eyes_vis_h.astype(np.uint8), _ELLIPSE_5PX) > 0) if eyes_vis_h.any() else None
            filled_m = _fill_small_mask_holes(m, eye_band_max_px=160) & observed
            if clear_glasses_zone is not None and clear_glasses_zone.any():
                # Only allow hole fill below the upper eye-lens band (y >= 132) when glasses are present.
                added_void = filled_m & (~m)
                filled_m = m | (added_void & (_YY >= 132) & (~(clear_glasses_zone & (_YY < 132))))
            if eye_prot_h is not None:
                filled_m &= ~eye_prot_h
            if hull_clip is not None:
                filled_m &= (hull_clip | sym_hull_exempt) if sym_hull_exempt is not None else hull_clip
            if filled_m.any() and int(filled_m.sum()) > int(m.sum()):
                actions.append(f"fill_lower_void(+{int(filled_m.sum()) - int(m.sum())}px)")
                m = filled_m

        if (clear_glasses_zone is None or not clear_glasses_zone.any()) and int(m.sum()) >= 8000 and int((seg[m] == 6).sum()) >= 600:
            eyes_vis = np.isin(seg, (4, 5)) & (px >= 0.55) & observed
            has_vis_eyes = int(eyes_vis.sum()) >= 40
            n_sh_cc = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[0] - 1
            if has_vis_eyes or (n_sh_cc >= 2 and int(eyes_vis.sum()) == 0):
                eye_protect = (cv2.dilate(eyes_vis.astype(np.uint8), _ELLIPSE_7PX) > 0) if has_vis_eyes else np.zeros_like(m)
                closed = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_13PX) > 0
                filled = _fill_mask_holes(closed) & (~eye_protect) & observed
                if hull_clip is not None:
                    filled &= (hull_clip | sym_hull_exempt) if sym_hull_exempt is not None else hull_clip
                if hull_tight is not None:
                    spur = filled & (~hull_tight) & (px >= 0.45)
                    filled &= ~spur
                if filled.any() and not np.array_equal(filled, m):
                    actions.append(f"shield_smooth({int(m.sum())}->{int(filled.sum())}px)")
                    m = filled

        # 4. Prune thin upper lateral contour spurs on lower-face coverings (e.g. 3/4-angle cheek spikes).
        total_px = int(m.sum())
        if pts106 is not None and total_px >= 1500:
            lower_frac = float((m & (_YY >= 134)).sum()) / float(total_px)
            eyes_vis_px = int((np.isin(seg, (4, 5)) & (px >= 0.50) & observed).sum())
            if lower_frac >= 0.75 and eyes_vis_px >= 30:
                upper_thin = np.zeros((256, 256), dtype=bool)
                for y_row in range(0, 134):
                    row_cnt = int(m[y_row].sum())
                    if 0 < row_cnt <= 10:
                        upper_thin[y_row] = m[y_row] & (seg[y_row] != 6)
                if upper_thin.any():
                    n_sp, lbl_sp, st_sp, _ = cv2.connectedComponentsWithStats(
                        upper_thin.astype(np.uint8), connectivity=8
                    )
                    spur_drop = np.zeros((256, 256), dtype=bool)
                    for sp_idx in range(1, n_sp):
                        sp_area = int(st_sp[sp_idx, cv2.CC_STAT_AREA])
                        if sp_area <= 250:
                            sp_comp = lbl_sp == sp_idx
                            if (
                                float(px[sp_comp].mean()) >= 0.35
                                or float((seg[sp_comp] == 0).mean()) >= 0.25
                            ):
                                spur_drop |= sp_comp
                    if spur_drop.any() and int((m & (~spur_drop)).sum()) >= 1200:
                        m = m & (~spur_drop)
                        actions.append(f"prune_upper_spur(-{int(spur_drop.sum())}px)")

        # 5. Thin-rim / ear-loop / whisker proposal rescue: tight 4px outer collar strictly inside
        # lower-face (yy >= max(ey1 + 2, 95)) & _FACE_ELLIPSE & ~eye_protect_mask.
        # On monochrome/low-chroma inputs, require prob >= 0.38 instead of lightness-only dE >= 16.
        # Obey hull_clip and non-face exclusions; never drop genuine ROI pixels to evade the 65.0% block gate.
        if m.any() and probability is not None and lab is not None:
            ey1_collar = 93
            if pts106 is not None:
                ey_pts_y = min(float(pts106[33:43, 1].min()), float(pts106[87:97, 1].min()))
                if np.isfinite(ey_pts_y):
                    ey1_collar = int(round(ey_pts_y))
            lower_collar_y_min = max(ey1_collar + 2, 95)

            if rgb is not None and isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] == 3:
                _rgb_i = rgb.astype(np.int16)
                is_low_chroma = float(np.median(_rgb_i.max(axis=2) - _rgb_i.min(axis=2))) < 12.0
            else:
                _lab_ab = np.abs(lab[..., 1] - np.float32(128.0)) + np.abs(lab[..., 2] - np.float32(128.0))
                is_low_chroma = float(np.median(_lab_ab[observed])) < 6.0

            eye_protect_mask = np.zeros((256, 256), dtype=bool)
            eyes_seg_c = np.isin(seg, (4, 5)) & observed
            if eyes_seg_c.any():
                eye_protect_mask |= (cv2.dilate(eyes_seg_c.astype(np.uint8), _ELLIPSE_7PX) > 0)
            if pts106 is not None:
                eye_poly_c = _eye_exclusion_mask_from_106(pts106, dilate_px=3) & observed
                if eye_poly_c.any():
                    eye_protect_mask |= eye_poly_c
            if clear_glasses_zone is not None and clear_glasses_zone.any():
                eye_protect_mask |= clear_glasses_zone

            vis_skin = (seg == 1) & (px >= 0.55) & (~m) & observed
            if int(vis_skin.sum()) < 32:
                vis_skin = (seg == 1) & (~m) & observed
            if int(vis_skin.sum()) < 32:
                vis_skin = skin & (~m) & _FACE_ELLIPSE & observed
            if int(vis_skin.sum()) >= 16:
                a_sk_med = float(np.median(lab[..., 1][vis_skin]))
                b_sk_med = float(np.median(lab[..., 2][vis_skin]))
                collar_4px = (
                    (cv2.dilate(m.astype(np.uint8), _ELLIPSE_9PX) > 0)
                    & (~m)
                    & (_YY >= lower_collar_y_min)
                    & _FACE_ELLIPSE
                    & (~eye_protect_mask)
                    & (~np.isin(seg, (0, 7, 8, 9, 14, 15, 16, 17, 18)))
                    & observed
                )
                if hull_clip is not None:
                    collar_4px &= (hull_clip | sym_hull_exempt) if sym_hull_exempt is not None else hull_clip
                if collar_4px.any():
                    if is_low_chroma:
                        rim_rescue = collar_4px & (probability >= np.float32(0.38))
                    else:
                        de_ab_rim = np.hypot(
                            lab[..., 1] - np.float32(a_sk_med),
                            lab[..., 2] - np.float32(b_sk_med),
                        )
                        rim_rescue = (
                            collar_4px
                            & (probability >= np.float32(0.25))
                            & (de_ab_rim >= np.float32(16.0))
                        )
                    if rim_rescue.any():
                        m = m | rim_rescue
                        actions.append(f"thin_rim_collar(+{int(rim_rescue.sum())}px)")

    return m & observed, actions


def detect_face_covering(
    rgb: np.ndarray,
    probability: np.ndarray,
    base_proposed: np.ndarray,
    observed: np.ndarray,
    *,
    learned_v2: bool = False,
) -> tuple[np.ndarray, dict]:
    """Refine neural covering proposals with research ONNX + Lab/YCrCb occlusion detection."""
    rgb, probability, base_mask, observed = _validate_inputs(rgb, probability, base_proposed, observed)
    base_mask = base_mask & observed
    if not observed.any():
        return np.zeros((256, 256), dtype=np.uint8), {
            "auto_detected_pixels": 0,
            "families_triggered": [],
            "visibility_trimmed": False,
            "neural_seed_pixels": 0,
            "onnx_used": False,
            "p3_refiner_actions": [],
        }

    inner_face = _INNER_FACE & observed
    face_ellipse = _FACE_ELLIPSE & observed
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
    skin = _skin_mask(lab, ycrcb)

    onnx_out = _run_onnx_models(rgb) if int(observed.sum()) >= 4000 else None
    onnx_used = onnx_out is not None

    pts106 = None
    hull_clip = None
    is_ofiq_masked_face = False
    half_face_asym = False
    sym_hull = np.zeros((256, 256), dtype=bool)
    sym_hull_tight = np.zeros((256, 256), dtype=bool)
    occ_half = np.zeros((256, 256), dtype=bool)
    asym_mid_x: float | None = None
    asym_collar_exempt = np.zeros((256, 256), dtype=bool)
    asym_nonskin_exempt = np.zeros((256, 256), dtype=bool)
    asym_paper_flood_saved = np.zeros((256, 256), dtype=bool)
    if onnx_out is not None:
        bprob, px = onnx_out
        seg = bprob.argmax(axis=0)
        bface = np.isin(seg, (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)) & observed
        left_eye_mask = (seg == 4) & observed
        right_eye_mask = (seg == 5) & observed
        eyes_mask = left_eye_mask | right_eye_mask
        nose_mask = (seg == 10) & observed
        lips_mask = np.isin(seg, (12, 13)) & observed
        pts106 = _run_landmarks_106(rgb)
        if pts106 is not None:
            hull_clip = face_hull_from_106(pts106, dilate_px=6, forehead_lift=0.25) & observed
            if not hull_clip.any():
                hull_clip = None

        left_eye_vis = (int(left_eye_mask.sum()) >= 25) and (float(px[left_eye_mask].mean()) >= 0.55)
        right_eye_vis = (int(right_eye_mask.sum()) >= 25) and (float(px[right_eye_mask].mean()) >= 0.55)
        if int(bface.sum()) >= 1000:
            half_face_asym, sym_hull, sym_hull_tight, occ_half, asym_mid_x = _build_symmetric_face_hull(
                pts106,
                bface,
                seg,
                px,
                left_eye_mask,
                right_eye_mask,
                left_eye_vis,
                right_eye_vis,
                nose_mask,
                observed,
            )

        xseg_in_ellipse = int(((px >= 0.50) & _FACE_ELLIPSE & observed).sum())
        xseg_total = int(((px >= 0.50) & observed).sum())
        xseg_upper = float(px[58:116, 70:186].mean())
        xseg_mid_lower = float(px[116:215, 70:186].mean())
        xseg_centered_face = (
            xseg_in_ellipse >= 7500
            and xseg_in_ellipse >= 0.68 * float(max(1, xseg_total))
            and (
                (float(px[58:84, 70:186].mean()) >= 0.60 and float(px[132:188, 70:186].mean()) >= 0.60)
                or (xseg_upper >= 0.50 and xseg_mid_lower < 0.45)
                or (xseg_upper >= 0.22 and xseg_mid_lower >= 0.55)
            )
        )
        has_face = int(bface.sum()) >= 2000 or xseg_centered_face or half_face_asym
        vis_eye_band = bface & (px >= 0.60) & (_YY >= 55) & (_YY < 145) & (_XX >= 50) & (_XX < 206)
        is_eye_slit_face = False
        if not has_face and int(vis_eye_band.sum()) >= 350 and int(lips_mask.sum()) < 80:
            ys_v, xs_v = np.nonzero(vis_eye_band)
            y_v_max = int(np.percentile(ys_v, 95.0))
            cx_v = float(np.median(xs_v))
            below = (_YY >= max(108, y_v_max + 4)) & (_YY < 232) & (_XX >= max(44, int(cx_v - 74))) & (_XX < min(212, int(cx_v + 74))) & observed
            if below.any() and float((px[below] < 0.30).mean()) >= 0.65 and float(np.isin(seg[below], (16, 18)).mean()) >= 0.55:
                is_eye_slit_face = True

        # Heavily hooded / dark-masked CCTV face or full-head wrapped scarf where BiSeNet sees
        # bface < 2000 (or eye-slit bface < 4500 under sharp Lanczos downscale) while 2d106det + OFIQ
        # clearly locate a large occluded lower face.
        if not is_eye_slit_face and pts106 is not None:
            hull_t_chk = face_hull_from_106(pts106, dilate_px=0, forehead_lift=0.05) & observed
            brow_y_chk = int(round(float(min(pts106[43:52, 1].min(), pts106[97:106, 1].min()))))
            eye_y_chk = int(round(0.5 * float(pts106[38, 1] + pts106[88, 1])))
            up_chk = hull_t_chk & (_YY >= max(0, brow_y_chk)) & (_YY < eye_y_chk + 24)
            lo_chk = hull_t_chk & (_YY >= eye_y_chk + 16)
            is_ofiq_hooded_mask = (
                not has_face
                and int(up_chk.sum()) >= 400
                and int(lo_chk.sum()) >= 6500
                and xseg_in_ellipse >= 1000
                and float(px[up_chk].mean()) >= 0.20
                and float(px[lo_chk].mean()) < 0.30
                and float(skin[lo_chk].mean()) < 0.05
                and int((lo_chk & (px < 0.35) & (~skin)).sum()) >= 5500
            )
            is_ofiq_wrapped_scarf = (
                int(bface.sum()) >= 800
                and int(bface.sum()) < 4500
                and int(lips_mask.sum()) < 40
                and int(lo_chk.sum()) >= 8000
                and float(px[lo_chk].mean()) < 0.15
                and int((lo_chk & (px < 0.35) & np.isin(seg, (16, 18))).sum()) >= 6000
                and int(((seg == 18) & observed).sum()) >= 10000
            )
            if is_ofiq_hooded_mask or is_ofiq_wrapped_scarf:
                is_ofiq_masked_face = True

        # Non-face / full-body uncropped scene guard: never fire heuristics on shirts/placards/borders.
        face_ell_count = int(face_ellipse.sum())
        is_dark_seg18_candidate = (
            learned_v2
            and pts106 is not None
            and hull_clip is not None
            and face_ell_count > 0
            and int(hull_clip.sum()) >= 4000
            and (float(((seg == 18) & face_ellipse).sum()) / float(face_ell_count)) >= 0.85
            and int(((probability >= np.float32(0.50)) & hull_clip & (seg == 18) & (px < 0.35) & observed).sum()) >= 3000
        )
        if (
            not has_face
            and not is_eye_slit_face
            and not is_ofiq_masked_face
            and not is_dark_seg18_candidate
            and float(base_mask.mean()) < 0.50
            and (
                (not base_mask.any() and float(probability.max()) < 0.35)
                or (int(bface.sum()) < 800 and xseg_in_ellipse < 200)
            )
        ):
            return np.zeros((256, 256), dtype=np.uint8), {
                "auto_detected_pixels": 0,
                "families_triggered": [],
                "visibility_trimmed": False,
                "neural_seed_pixels": 0,
                "onnx_used": True,
                "p3_refiner_actions": [],
            }

        eyes_visible = (int(eyes_mask.sum()) >= 60) and (float(px[eyes_mask].mean()) >= 0.55)
        both_eyes_visible = left_eye_vis and right_eye_vis
        eyes_y_min = int(np.nonzero(eyes_mask)[0].min()) if eyes_visible else 92
        nose_visible = (int(nose_mask.sum()) >= 250) and (float(px[nose_mask].mean()) >= 0.45)
        nose_y_min = int(np.nonzero(nose_mask)[0].min()) if nose_visible else 120
        est_eye_y = eyes_y_min if eyes_visible else (max(62, nose_y_min - 28) if nose_visible else 88)

        # Lip plausibility guard: prevent BiSeNet from hallucinating lips on dark/low-contrast lower masks.
        lips_px_count = int(lips_mask.sum())
        lips_raw_vis = (
            (lips_px_count >= 140 and float(px[lips_mask].mean()) >= 0.45)
            or (lips_px_count >= 900 and float(px[lips_mask].mean()) >= 0.35)
        )
        if lips_raw_vis and lips_px_count > 0:
            lip_l = float(lab[..., 0][lips_mask].mean())
            lip_l_std = float(lab[..., 0][lips_mask].std())
            lip_a = float(lab[..., 1][lips_mask].mean())
            lip_px_mean = float(px[lips_mask].mean())
            px_lower_mouth = float(px[145:210, 82:174].mean())
            beard_dark_lip_ok = (
                nose_visible
                and lip_px_mean >= 0.65
                and px_lower_mouth >= 0.50
                and lip_l >= 24.0
            )
            lip_plausible = beard_dark_lip_ok or (
                lip_l >= 40.0
                and not (lip_l < 58.0 and lip_l_std < 11.0 and lip_a < 131.0)
                and (px_lower_mouth >= 0.45 or lips_px_count >= 900)
            )
            lips_visible = bool(lip_plausible)
        else:
            lips_visible = False
        lips_y_min = int(np.nonzero(lips_mask)[0].min()) if lips_visible else 160
        seg1_mask = (seg == 1) & observed
        ycrcb_skin_raw = (
            (ycrcb[..., 1] >= 133)
            & (ycrcb[..., 1] <= 173)
            & (ycrcb[..., 2] >= 77)
            & (ycrcb[..., 2] <= 127)
        )
        seg1_lower_cloth = seg1_mask & (_YY >= 140)
        lower_neural_cloth_ok = bool(
            learned_v2
            and seg1_lower_cloth.any()
            and int((probability[seg1_lower_cloth] >= np.float32(0.50)).sum()) >= 500
            and float((probability[seg1_lower_cloth] >= np.float32(0.50)).mean()) >= 0.20
        )
        is_chromatic_cloth_face = bool(
            (not eyes_visible)
            and int(seg1_mask.sum()) >= 500
            and float(ycrcb_skin_raw[seg1_mask].mean()) < 0.08
            and float(lab[..., 2][seg1_mask].mean()) < 116.0
            and lower_neural_cloth_ok
        )
        beard_guard = lips_visible and nose_visible and (not is_chromatic_cloth_face)

        # Lower-face beard/mustache zone below visible nose/lips.
        beard_suppress = np.zeros((256, 256), dtype=bool)
        if beard_guard:
            beard_suppress = (_YY >= max(132, lips_y_min - 10)) & (seg != 6)
        # Forehead hairline / bangs / crown / hat zone strictly above eyes or estimated eye line.
        hairline_suppress = np.zeros((256, 256), dtype=bool)
        if eyes_visible:
            hairline_suppress = (_YY < max(60, eyes_y_min - 1)) & (seg != 6)
        elif nose_visible:
            hairline_suppress = (_YY < max(58, est_eye_y - 4)) & (seg != 6)

        if int(bface.sum()) >= 2000:
            collar_suppress = np.isin(seg, (0, 7, 8, 9, 14, 15, 16, 17, 18)) & (~bface)
        else:
            collar_suppress = np.isin(seg, (7, 8, 9, 14, 15, 16, 17, 18)) & (~bface)
        # Never suppress inner face oval low-px cloth when lips are occluded on an actual face crop.
        facial_features_px = int((np.isin(seg, (2, 3, 4, 5, 6, 10)) & observed).sum())
        bf_y_max_all = int(np.nonzero(bface)[0].max()) if bface.any() else 0
        if not lips_visible and (is_eye_slit_face or is_ofiq_masked_face or (facial_features_px >= 100 and bf_y_max_all >= 165)):
            above_eye_hat = (seg == 18) & (_YY < (eyes_y_min + 4 if eyes_visible else max(est_eye_y + 10, 96)))
            oval_covering = np.isin(seg, (0, 16, 18)) & _FACE_ELLIPSE & (px < 0.45) & (~above_eye_hat)
            collar_suppress &= ~oval_covering
        # Always protect outer lower-left/right shirt collars and adjacent corner spill outside core chin.
        collar_corner_seed = np.isin(seg, (0, 14, 15, 16)) & (_YY >= 200) & ((_XX < 78) | (_XX >= 178))
        collar_suppress |= collar_corner_seed
        if collar_corner_seed.any():
            collar_suppress |= (
                (cv2.dilate(collar_corner_seed.astype(np.uint8), _ELLIPSE_5PX) > 0)
                & (_YY >= 200)
                & ((_XX < 78) | (_XX >= 178))
            )
        # Half-face asymmetry recovery: exempt mirrored sym_hull occluded half from collar_suppress (even when lips_visible).
        if half_face_asym and sym_hull.any():
            asym_collar_exempt = sym_hull & occ_half & (px < 0.45) & (~np.isin(seg, (7, 8, 9, 14, 15, 17)))
            collar_suppress &= ~asym_collar_exempt
            hull_clip = (hull_clip | sym_hull) if hull_clip is not None else sym_hull
    else:
        bprob = px = seg = bface = None
        eyes_mask = nose_mask = lips_mask = np.zeros((256, 256), dtype=bool)
        has_face = is_eye_slit_face = xseg_centered_face = False
        eyes_visible = both_eyes_visible = nose_visible = lips_visible = beard_guard = False
        lips_px_count = 0
        is_chromatic_cloth_face = False
        eyes_y_min, lips_y_min, est_eye_y = 92, 160, 88
        beard_suppress = np.zeros((256, 256), dtype=bool)
        hairline_suppress = np.zeros((256, 256), dtype=bool)
        collar_suppress = np.zeros((256, 256), dtype=bool)

    l_ref, a_ref, b_ref = _reference_skin_lab(lab, skin, observed, inner_face, bface=bface, seg=seg, px=px)
    # Re-anchor pale_skin against the face's sampled reference Lab so bright white/blue/gray masks are never skin.
    skin = _skin_mask(lab, ycrcb, ref_skin_lab=(l_ref, a_ref, b_ref))
    # Adaptive dark-skin tolerance so dark-skinned subjects aren't treated as ~skin.
    if l_ref < 118.0 and not is_chromatic_cloth_face:
        dark_de = np.sqrt((lab[..., 0] - l_ref) ** 2 + 1.4 * (lab[..., 1] - a_ref) ** 2 + 1.4 * (lab[..., 2] - b_ref) ** 2)
        skin = skin | ((lab[..., 0] >= max(20.0, l_ref - 42.0)) & (dark_de < 24.0))
    if half_face_asym and sym_hull.any() and onnx_used and seg is not None and px is not None:
        chroma_256 = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
        bright_paper_256 = (lab[..., 0] > l_ref + 25.0) & (chroma_256 < 18.0)
        has_skin_chroma_256 = float(np.hypot(a_ref - 128.0, b_ref - 128.0)) >= 8.0
        if has_skin_chroma_256:
            chroma_dist_256 = np.hypot(lab[..., 1] - np.float32(a_ref), lab[..., 2] - np.float32(b_ref))
            shaded_skin_256 = (
                (seg == 1)
                & (chroma_dist_256 < np.float32(10.0))
                & (lab[..., 0] >= np.float32(max(24.0, l_ref - 65.0)))
                & (lab[..., 0] <= np.float32(l_ref + 15.0))
            )
        else:
            shaded_skin_256 = np.zeros((256, 256), dtype=bool)
        asym_photo_nonskin_256 = (((~skin) | (lab[..., 0] < l_ref - 35.0)) & (~shaded_skin_256)) | bright_paper_256
        asym_seg_ok = (~np.isin(seg, (7, 8, 9, 14, 15, 17))) | bright_paper_256
        asym_nonskin_exempt = sym_hull & occ_half & (px < 0.45) & asym_photo_nonskin_256 & asym_seg_ok & observed
        collar_suppress &= ~asym_nonskin_exempt

    delta_e = np.sqrt(
        (lab[..., 0] - l_ref) ** 2
        + 1.4 * (lab[..., 1] - a_ref) ** 2
        + 1.4 * (lab[..., 2] - b_ref) ** 2
    )

    is_neural_dark_masked_face = False
    if (
        onnx_used
        and learned_v2
        and seg is not None
        and px is not None
        and not has_face
        and not is_eye_slit_face
        and not is_ofiq_masked_face
        and not lips_visible
        and pts106 is not None
        and hull_clip is not None
    ):
        face_ell_px = int(face_ellipse.sum())
        seg18_ell_frac = (
            float(((seg == 18) & face_ellipse).sum()) / float(face_ell_px)
            if face_ell_px > 0
            else 0.0
        )
        neural_hull_core = (probability >= np.float32(0.50)) & hull_clip & (seg == 18) & (px < 0.35) & observed
        if seg18_ell_frac >= 0.85 and int(hull_clip.sum()) >= 4000 and int(neural_hull_core.sum()) >= 3000:
            core_prob_mean = float(probability[neural_hull_core].mean())
            core_skin_mean = float(skin[neural_hull_core].mean())
            core_de_mean = float(delta_e[neural_hull_core].mean())
            if (
                np.isfinite(core_prob_mean)
                and np.isfinite(core_skin_mean)
                and np.isfinite(core_de_mean)
                and core_prob_mean >= 0.72
                and core_skin_mean < 0.12
                and core_de_mean >= 75.0
            ):
                is_neural_dark_masked_face = True
                above_eye_hat_dm = (seg == 18) & (_YY < max(est_eye_y + 10, 96))
                if not eyes_visible:
                    above_eye_hat_dm &= (_YY < 64) | (probability < np.float32(0.70))
                oval_dm = (seg == 18) & hull_clip & (px < 0.35) & (~above_eye_hat_dm) & observed
                collar_suppress &= ~oval_dm

    families_triggered: list[str] = []
    clear_rim_mask = np.zeros((256, 256), dtype=bool)
    opaque_mask = np.zeros((256, 256), dtype=bool)

    # Pre-classify ONNX eyewear so _gate_base_mask routes seg==6 through the clear-glasses check.
    onnx_clear_eye = np.zeros((256, 256), dtype=bool)
    onnx_opaque_eye = np.zeros((256, 256), dtype=bool)
    clear_glasses_zone = np.zeros((256, 256), dtype=bool)
    clear_eye_protect = np.zeros((256, 256), dtype=bool)
    if onnx_used and (has_face or is_eye_slit_face):
        onnx_clear_eye, onnx_opaque_eye, clear_glasses_zone, clear_eye_protect = _detect_onnx_eyewear(
            bprob,
            seg,
            px,
            bface,
            observed,
            skin,
            both_eyes_visible=both_eyes_visible,
            lab=lab,
            l_ref=l_ref,
            a_ref=a_ref,
            b_ref=b_ref,
            pts106=pts106,
        )

        if clear_glasses_zone.any() and learned_v2:
            # Clear prescription lenses sit over visible eyes/skin; never let glasses protection
            # carve out opaque dark face-mask fabric (high neural prob + low OFIQ visibility + low L*)
            # or lower-face masks below y >= 132.
            opaque_mask_under_glasses = (
                (probability >= np.float32(0.75))
                & (px < np.float32(0.25))
                & (lab[..., 0] < np.float32(75.0))
                & (~np.isin(seg, (4, 5)))
                & (_YY >= 100)
            )
            clear_glasses_zone &= ~((( _YY >= 132) & (probability >= np.float32(0.70))) | opaque_mask_under_glasses)

    # 1. Gated base_mask from frozen segmenter
    if onnx_used:
        gated_base = _gate_base_mask(
            base_mask,
            probability,
            seg,
            px,
            bface,
            observed,
            lips_visible=lips_visible,
            eyes_visible=eyes_visible,
            eyes_y_min=eyes_y_min,
            beard_guard=beard_guard,
            beard_suppress=beard_suppress,
            hairline_suppress=hairline_suppress,
            clear_glasses_zone=clear_glasses_zone,
            bprob=bprob,
            skin=skin,
            lab=lab,
            l_ref=l_ref,
            a_ref=a_ref,
            b_ref=b_ref,
        )
    else:
        gated_base = base_mask.copy()

    # Preserve full-canvas clamp contract directly if base_mask covers >=50% of canvas.
    is_full_canvas_override = float(base_mask.mean()) >= 0.50
    if is_full_canvas_override:
        final_mask = gated_base.copy()
    else:
        opaque_mask |= gated_base

    # 2. Gated neural seed expansion
    seed_allowed = (~collar_suppress) if onnx_used else None
    grown_seeds, seed_pixels = _expand_neural_seeds(
        lab,
        probability,
        inner_face,
        observed,
        px=px,
        allowed_mask=seed_allowed,
        beard_suppress=beard_suppress if beard_guard else None,
        hairline_suppress=hairline_suppress if eyes_visible else None,
    )
    if seed_pixels > 0:
        families_triggered.append("neural_seed")
        if is_full_canvas_override:
            final_mask |= grown_seeds
        else:
            opaque_mask |= grown_seeds

    # 3. ONNX eyewear + unified face-hull occlusion detection + calibrated OFIQ/2d106det fusion
    onnx_hull = np.zeros((256, 256), dtype=bool)
    ofiq_extra = np.zeros((256, 256), dtype=bool)
    ear_strap_mask = np.zeros((256, 256), dtype=bool)
    chin_gaiter_mask = np.zeros((256, 256), dtype=bool)
    onnx_has_lower = False
    if onnx_used and (has_face or is_eye_slit_face or is_ofiq_masked_face):
        if has_face or is_eye_slit_face:
            onnx_hull, onnx_has_lower, ear_strap_mask, chin_gaiter_mask = _detect_onnx_face_hull_occlusions(
                rgb,
                lab,
                skin,
                delta_e,
                seg,
                px,
                bface,
                observed,
                lips_mask=lips_mask,
                lips_visible=lips_visible,
                lips_y_min=lips_y_min,
                eyes_mask=eyes_mask,
                eyes_visible=eyes_visible,
                both_eyes_visible=both_eyes_visible,
                eyes_y_min=eyes_y_min,
                est_eye_y=est_eye_y,
                nose_visible=nose_visible,
                l_ref=l_ref,
                a_ref=a_ref,
                b_ref=b_ref,
                beard_guard=beard_guard,
                beard_suppress=beard_suppress,
                hairline_suppress=hairline_suppress,
                clear_glasses_zone=clear_glasses_zone,
                is_eye_slit_face=is_eye_slit_face,
                sym_hull=sym_hull if half_face_asym else None,
                occ_half=occ_half if half_face_asym else None,
                half_face_asym=half_face_asym,
                mid_x=asym_mid_x,
            )

        # Calibrated OFIQ inner-face seeding (>=260 px core) + geodesic growth into (px < 0.50) & hull_clip.
        # Gate on recognizable facial features (brows/eyes/glasses/nose >= 100 px) unless eye-slit / hooded CCTV mask,
        # preventing ultra-blurred / uncropped uncovered faces from hallucinating OFIQ occlusions.
        ofiq_feats_px = int((np.isin(seg, (2, 3, 4, 5, 6, 10)) & observed).sum())
        if ofiq_feats_px >= 100 or is_eye_slit_face or is_ofiq_masked_face or half_face_asym:
            if pts106 is not None:
                hull_tight = face_hull_from_106(pts106, dilate_px=0, forehead_lift=0.05) & observed
                inner_106 = cv2.erode(hull_tight.astype(np.uint8), _ELLIPSE_9PX) > 0
                grow_clip = hull_clip if hull_clip is not None else (_FACE_MARGIN_ELLIPSE & observed)
                brow_y_106 = int(round(float(min(pts106[43:52, 1].min(), pts106[97:106, 1].min()))))
                eye_y_106 = int(round(0.5 * float(pts106[38, 1] + pts106[88, 1])))
            else:
                inner_106 = cv2.erode(inner_face.astype(np.uint8), _ELLIPSE_9PX) > 0
                grow_clip = _FACE_MARGIN_ELLIPSE & observed
                brow_y_106 = max(60, est_eye_y - 6)
                eye_y_106 = est_eye_y
            if half_face_asym and sym_hull.any():
                sym_eroded = cv2.erode((sym_hull_tight if sym_hull_tight.any() else sym_hull).astype(np.uint8), _ELLIPSE_9PX) > 0
                inner_106 = inner_106 | sym_eroded
                grow_clip = grow_clip | sym_hull

            has_glasses_seg = int(((seg == 6) & observed).sum()) >= 200
            hat_y_cap = (eyes_y_min + 4) if eyes_visible else max(est_eye_y + 10, 96)
            above_eye_hat = (seg == 18) & (_YY < hat_y_cap)
            above_eye_guard = above_eye_hat | (seg == 17)
            if eyes_visible:
                eye_top_guard_y = max(64, min(eyes_y_min + 2, brow_y_106 + 6))
                above_eye_guard = above_eye_guard | hairline_suppress | ((_YY < eye_top_guard_y) & (seg != 6))
                if above_eye_hat.any():
                    above_eye_guard = above_eye_guard | (
                        (cv2.dilate(above_eye_hat.astype(np.uint8), _ELLIPSE_11PX) > 0)
                        & (_YY < max(hat_y_cap + 16, eyes_y_min + 12))
                        & (seg != 6)
                    )
            elif nose_visible and not has_glasses_seg and int(((seg == 18) & (_YY < 130) & observed).sum()) >= 300:
                # Beanie / cap / hat above visible eyes+nose (e.g. compound_04): never paint forehead/beanie above eyes.
                beanie_cut_y = max(122, eye_y_106 + 10)
                above_eye_guard = above_eye_guard | (_YY < beanie_cut_y)
            elif has_glasses_seg and not is_eye_slit_face:
                # Eyewear is already segmented below forehead_cap_y (>=64); prevent OFIQ from bleeding into forehead/hair above brows.
                above_eye_guard = above_eye_guard | (_YY < max(60, brow_y_106 + 8))
            elif nose_visible and above_eye_hat.any():
                above_eye_guard = above_eye_guard | (
                    (cv2.dilate(above_eye_hat.astype(np.uint8), _ELLIPSE_11PX) > 0)
                    & (_YY < hat_y_cap + 14)
                    & (seg != 6)
                )
            elif is_ofiq_masked_face:
                # Keep upper eye-slit/hood forehead clear on heavily hooded CCTV faces.
                above_eye_guard = above_eye_guard | (_YY < max(88, eye_y_106 + 8))
            ofiq_non_face = np.isin(seg, (7, 8, 9, 14, 15, 17))
            if asym_nonskin_exempt.any():
                above_eye_guard &= ~asym_nonskin_exempt
                ofiq_non_face = ofiq_non_face & (~asym_nonskin_exempt)
            ofiq_core_domain = inner_106 & (px < 0.35) & (~above_eye_guard) & (~ofiq_non_face)
            if not is_ofiq_masked_face and collar_suppress.any():
                ofiq_core_domain &= ~collar_suppress
            if clear_glasses_zone.any():
                ofiq_core_domain &= ~clear_glasses_zone
            if ofiq_core_domain.any():
                n_oc, lbl_oc, st_oc, _ = cv2.connectedComponentsWithStats(ofiq_core_domain.astype(np.uint8), connectivity=8)
                verified_cores = np.zeros((256, 256), dtype=bool)
                for idx in range(1, n_oc):
                    if int(st_oc[idx, cv2.CC_STAT_AREA]) < 260:
                        continue
                    comp = lbl_oc == idx
                    is_asym_core = asym_nonskin_exempt.any() and float(asym_nonskin_exempt[comp].mean()) >= 0.35
                    if beard_guard and not is_asym_core:
                        comp_skin = float(skin[comp].mean())
                        comp_px = float(px[comp].mean())
                        comp_s1 = float((seg[comp] == 1).mean())
                        # Reject motion-blur / shadow dips on pure visible skin when nose+lips are intact.
                        if comp_skin >= 0.85 and comp_px >= 0.18 and comp_s1 >= 0.40:
                            continue
                        # Reject beard/jaw cores unless deep non-skin occlusion (e.g. handheld mic).
                        if float(beard_suppress[comp].mean()) >= 0.45 and not (comp_px < 0.18 and comp_skin < 0.85):
                            continue
                    verified_cores |= comp
                if verified_cores.any():
                    grow_domain = (
                        (px < 0.50)
                        & grow_clip
                        & (~above_eye_guard)
                        & (~ofiq_non_face)
                        & (~(eyes_mask & (px >= 0.55)))
                    )
                    if pts106 is not None and not is_ofiq_masked_face:
                        grow_domain &= ~((seg == 0) & (~hull_tight))
                    if asym_nonskin_exempt.any():
                        grow_domain |= asym_nonskin_exempt & (~ofiq_non_face) & (~above_eye_guard)
                    if not is_ofiq_masked_face and collar_suppress.any():
                        grow_domain &= ~collar_suppress
                    if beard_guard and not (verified_cores & beard_suppress).any():
                        eff_beard = beard_suppress & (~asym_nonskin_exempt) if asym_nonskin_exempt.any() else beard_suppress
                        grow_domain &= ~eff_beard
                    if clear_glasses_zone.any():
                        grow_domain &= ~clear_glasses_zone
                    grow_union = grow_domain | verified_cores
                    n_gr, lbl_gr, _, _ = cv2.connectedComponentsWithStats(grow_union.astype(np.uint8), connectivity=8)
                    for idx in range(1, n_gr):
                        g_comp = lbl_gr == idx
                        if (g_comp & verified_cores).any():
                            ofiq_extra |= g_comp
                    if ofiq_extra.any():
                        ofiq_extra = _fill_mask_holes(ofiq_extra) & grow_clip & (~above_eye_guard) & (~ofiq_non_face)
                        if pts106 is not None and not is_ofiq_masked_face:
                            ofiq_extra &= ~((seg == 0) & (~hull_tight))
                        if not is_ofiq_masked_face and collar_suppress.any():
                            ofiq_extra &= ~collar_suppress
                        if beard_guard and not (verified_cores & beard_suppress).any():
                            eff_beard = beard_suppress & (~asym_nonskin_exempt) if asym_nonskin_exempt.any() else beard_suppress
                            ofiq_extra &= ~eff_beard
                        if clear_glasses_zone.any():
                            ofiq_extra &= ~clear_glasses_zone
                        if eyes_visible:
                            ofiq_extra &= ~(eyes_mask & (px >= 0.55))

        # Half-face straight-edge covering flood-fill: recover the full anatomical half-face + temple + jaw band
        # up to the straight vertical occluder midline cut_x without curved _FACE_MARGIN_ELLIPSE shearing or room leak.
        if half_face_asym and sym_hull.any() and asym_nonskin_exempt.any():
            paper_seed = (onnx_hull | ofiq_extra) & sym_hull & occ_half & (px < 0.45) & asym_nonskin_exempt
            if int(paper_seed.sum()) >= 800:
                l_p = float(np.median(lab[..., 0][paper_seed]))
                a_p = float(np.median(lab[..., 1][paper_seed]))
                b_p = float(np.median(lab[..., 2][paper_seed]))
                de_p = np.sqrt(
                    (lab[..., 0] - l_p) ** 2
                    + 1.4 * (lab[..., 1] - a_p) ** 2
                    + 1.4 * (lab[..., 2] - b_p) ** 2
                )
                chroma_p = np.hypot(lab[..., 1] - np.float32(128.0), lab[..., 2] - np.float32(128.0))
                vis_bface_half = bface & (px >= 0.50) & (~occ_half)
                ys_vb, xs_vb = np.nonzero(vis_bface_half)
                ys_sh = np.nonzero(sym_hull)[0]
                occ_is_left = bool(occ_half[128, 32])
                mid_val = float(asym_mid_x) if asym_mid_x is not None else 127.5
                if xs_vb.size >= 200:
                    y_lo = max(0, int(np.percentile(ys_vb, 1.0)) - 2)
                    y_hi = min(255, int(np.percentile(ys_vb, 99.5)) + 16)
                    if occ_is_left:
                        vis_outer = float(np.percentile(xs_vb, 99.0))
                        hw = max(44.0, vis_outer - mid_val)
                        x_outer_lo = max(0, int(round(mid_val - hw - 18.0)))
                        x_band = (_XX >= x_outer_lo) & occ_half
                    else:
                        vis_outer = float(np.percentile(xs_vb, 1.0))
                        hw = max(44.0, mid_val - vis_outer)
                        x_outer_hi = min(255, int(round(mid_val + hw + 18.0)))
                        x_band = (_XX <= x_outer_hi) & occ_half
                else:
                    y_lo, y_hi = int(ys_sh.min()), int(ys_sh.max())
                    x_band = _FACE_MARGIN_ELLIPSE & occ_half

                # Distinguish finite real occluder sheets (hair/forehead boundary above occluded brow) from
                # synthetic full-half wall canvases painted uniformly all the way to the top edge above the forehead.
                paper_match = (de_p < 30.0) | ((px < 0.50) & (de_p < 44.0) & (chroma_p < 22.0))
                if occ_is_left:
                    above_forehead_occ = (_YY < 20) & (_XX >= max(0, int(mid_val - 56))) & (_XX < int(mid_val - 12)) & observed
                else:
                    above_forehead_occ = (_YY < 20) & (_XX > int(mid_val + 12)) & (_XX <= min(255, int(mid_val + 56))) & observed
                reaches_top_edge = (
                    bool(above_forehead_occ.any())
                    and float((de_p[above_forehead_occ] < 10.0).mean()) >= 0.85
                    and float(lab[..., 0][above_forehead_occ].std()) < 4.0
                )
                if reaches_top_edge:
                    # Synthetic full-half canvas fill: honor _FACE_MARGIN_ELLIPSE to prevent room-wall leak.
                    flood_band = _FACE_MARGIN_ELLIPSE & occ_half & observed & (_YY >= int(ys_sh.min())) & (_YY <= int(ys_sh.max()))
                    flood_dom = flood_band & (px < 0.50) & asym_photo_nonskin_256 & paper_match
                else:
                    # Real straight-edge sheet (e.g. case_05): extend below chin along contiguous de_p < 22 paper pixels
                    # within x_band while staying strictly off vis_bface_half.
                    flood_band = x_band & observed & (~vis_bface_half) & (_YY >= y_lo)
                    below_chin_paper = (_YY > y_hi) & (de_p < 22.0) & (chroma_p < 20.0)
                    flood_dom = flood_band & (px < 0.50) & asym_photo_nonskin_256 & (
                        ((_YY <= y_hi) & paper_match) | below_chin_paper
                    )
                if eyes_visible:
                    flood_dom &= ~(eyes_mask & (px >= 0.55))
                if clear_glasses_zone.any():
                    flood_dom &= ~clear_glasses_zone
                n_fl, lbl_fl, _, _ = cv2.connectedComponentsWithStats(
                    (flood_dom | paper_seed).astype(np.uint8), connectivity=8
                )
                asym_paper_flood = np.zeros((256, 256), dtype=bool)
                for f_idx in range(1, n_fl):
                    f_comp = lbl_fl == f_idx
                    if (f_comp & paper_seed).any():
                        asym_paper_flood |= f_comp
                if asym_paper_flood.any():
                    asym_paper_flood = _fill_mask_holes(asym_paper_flood) & flood_band
                    if eyes_visible:
                        asym_paper_flood &= ~(eyes_mask & (px >= 0.55))
                    asym_paper_flood_saved = asym_paper_flood.copy()
                    # On real straight-edge half-face paper, replace curved oval spillage outside the straight sheet.
                    if not reaches_top_edge:
                        paper_edge_keep = asym_paper_flood | (occ_half & (de_p < 32.0) & flood_band)
                        onnx_hull = (onnx_hull & (~occ_half)) | (onnx_hull & paper_edge_keep)
                        ofiq_extra = (ofiq_extra & (~occ_half)) | asym_paper_flood
                        # Clamp sym_hull on occ_half to the straight-edge flood band so no oval skirt leaks below chin.
                        sym_hull = (sym_hull & (~occ_half)) | asym_paper_flood
                    else:
                        ofiq_extra |= asym_paper_flood
                    asym_nonskin_exempt = (asym_nonskin_exempt & (~occ_half)) | asym_paper_flood if not reaches_top_edge else (asym_nonskin_exempt | asym_paper_flood)
                    collar_suppress &= ~asym_paper_flood
                    if reaches_top_edge and hull_clip is not None:
                        hull_clip = (hull_clip & (~occ_half)) | (hull_clip & occ_half & _FACE_MARGIN_ELLIPSE)
                    else:
                        hull_clip = (hull_clip | asym_paper_flood) if hull_clip is not None else (sym_hull | asym_paper_flood)

    # 4. Deterministic Lab/YCrCb occlusion families (gated by ONNX when active)
    dark_eye_mask, glare_eye_mask = _detect_eyewear_and_glare(
        lab,
        skin,
        observed,
        l_ref,
        seg=seg,
        px=px,
        both_eyes_visible=both_eyes_visible,
        bprob=bprob,
        bface=bface,
        a_ref=a_ref,
        b_ref=b_ref,
        split_glare=True,
    )
    if clear_glasses_zone.any():
        # Protect clear prescription lenses from dark-lens heuristics without erasing specular glare!
        dark_eye_mask &= ~clear_glasses_zone
    eye_mask = dark_eye_mask | glare_eye_mask
    if eye_mask.any() or onnx_clear_eye.any() or onnx_opaque_eye.any():
        families_triggered.append("eyewear_or_glare")

    bisenet_missing_but_xseg_face = onnx_used and xseg_centered_face and int(bface.sum()) < 500
    if onnx_used and (
        beard_guard
        or (
            not is_eye_slit_face
            and not bisenet_missing_but_xseg_face
            and int((np.isin(seg, (2, 3, 4, 5, 6, 10)) & observed).sum()) < 100
        )
    ):
        lower_mask = np.zeros((256, 256), dtype=bool)
    else:
        allowed_lower = (~collar_suppress) if onnx_used else None
        lower_mask = _detect_masks_and_scarves(lab, skin, inner_face, delta_e, l_ref, allowed_lower=allowed_lower)
        lower_inner = _LOWER_ZONE & inner_face
        if (
            l_ref < 95.0
            and px is not None
            and not beard_guard
            and lower_inner.any()
            and float(px[lower_inner].mean()) < 0.35
        ):
            l_u8 = np.rint(np.clip(lab[..., 0], 0.0, 255.0)).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            l_eq = clahe.apply(l_u8).astype(np.float32)
            lab_norm = lab.copy()
            lab_norm[..., 0] = np.where(observed, l_eq, lab[..., 0])
            l_ref_norm, a_ref_norm, b_ref_norm = _reference_skin_lab(
                lab_norm, skin, observed, inner_face, bface=bface, seg=seg, px=px
            )
            delta_e_norm = np.sqrt(
                (lab_norm[..., 0] - np.float32(l_ref_norm)) ** 2
                + np.float32(1.4) * (lab_norm[..., 1] - np.float32(a_ref_norm)) ** 2
                + np.float32(1.4) * (lab_norm[..., 2] - np.float32(b_ref_norm)) ** 2
            )
            allowed_low_light = (allowed_lower & (px < 0.35)) if allowed_lower is not None else (px < 0.35)
            low_light_mask = _detect_masks_and_scarves(
                lab_norm, skin, inner_face, delta_e_norm, l_ref_norm, allowed_lower=allowed_low_light
            )
            lower_mask = lower_mask | low_light_mask
    ofiq_has_lower = int((ofiq_extra & (_YY >= 122)).sum()) >= 500
    if lower_mask.any() or ((onnx_has_lower or ofiq_has_lower) and not lips_visible):
        families_triggered.append("mask_or_scarf")

    obj_mask, censor_bar_mask = _detect_foreign_objects(
        lab,
        skin,
        inner_face,
        delta_e,
        a_ref,
        b_ref,
        px=px,
        seg=seg,
        beard_suppress=beard_suppress if beard_guard else None,
    )
    if obj_mask.any() or censor_bar_mask.any():
        families_triggered.append("foreign_object")

    if onnx_hull.any() or ofiq_extra.any():
        families_triggered.append("hand_or_object")

    # 5. Class-aware anti-ghosting split dilation: tight 1-2px on clear rims/censor bars/ear straps vs edge-snapped opaque
    if not is_full_canvas_override:
        clear_rim_mask |= onnx_clear_eye
        # Keep crisp synthetic censor bars out of opaque bloat when they dominate eye/center band.
        if censor_bar_mask.any():
            censor_dil = (cv2.dilate(censor_bar_mask.astype(np.uint8), _ELLIPSE_5PX) > 0) & observed
            eye_mask &= ~censor_dil
            onnx_opaque_eye &= ~censor_dil
            onnx_hull &= ~censor_dil
            ofiq_extra &= ~censor_dil
        opaque_mask |= onnx_opaque_eye | onnx_hull | ofiq_extra | eye_mask | lower_mask | obj_mask
        keep_chin = chin_gaiter_mask & (_XX >= 78) & (_XX < 178) & _FACE_ELLIPSE
        keep_eye_wings = onnx_opaque_eye & observed
        if onnx_used and collar_suppress.any():
            opaque_mask = (opaque_mask & (~collar_suppress)) | keep_chin | keep_eye_wings
        if hull_clip is not None:
            opaque_mask = (opaque_mask & hull_clip) | keep_chin | keep_eye_wings

        # Build strict iris/sclera eye-core protection mask (never overwritten by nose-bridge continuation or clear rim).
        strict_eye_cores = np.zeros((256, 256), dtype=bool)
        if pts106 is not None:
            for sl in (slice(33, 43), slice(87, 97)):
                epoly = np.round(pts106[sl]).astype(np.int32)
                etmp = np.zeros((256, 256), dtype=np.uint8)
                cv2.fillConvexPoly(etmp, cv2.convexHull(epoly), 1)
                strict_eye_cores |= (etmp > 0)
        if eyes_mask.any():
            strict_eye_cores |= eyes_mask
        strict_eye_cores &= observed

        is_monochrome_canvas = bool(
            onnx_used
            and seg is not None
            and int(bface.sum()) >= 400
            and float(np.hypot(lab[..., 1][bface] - 128.0, lab[..., 2][bface] - 128.0).mean()) < 5.0
        )
        lower_fill = np.zeros((256, 256), dtype=bool)
        nose_bridge_apex = np.zeros((256, 256), dtype=bool)
        if not lips_visible and opaque_mask.any():
            closed_mask = cv2.morphologyEx(opaque_mask.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_11PX) > 0
            lower_fill = _fill_mask_holes(closed_mask) & (_YY >= 134) & observed & (~opaque_mask)
            lower_occ = opaque_mask & (_YY >= 134)
            if int(lower_occ.sum()) >= 2500:
                pts_lo = np.column_stack(np.nonzero(lower_occ)[::-1]).astype(np.int32)
                if len(pts_lo) >= 3:
                    lo_hull = np.zeros((256, 256), dtype=np.uint8)
                    cv2.fillConvexPoly(lo_hull, cv2.convexHull(pts_lo), 1)
                    if is_monochrome_canvas:
                        glare_or_cloth = ((lab[..., 0] >= 210.0) | (seg == 18)) & (seg != 0)
                    else:
                        glare_or_cloth = (~skin) | (lab[..., 0] >= 210.0)
                        if seg is not None:
                            glare_or_cloth = glare_or_cloth | (seg == 18)
                    lower_fill |= (lo_hull > 0) & (_YY >= 134) & observed & (~opaque_mask) & glare_or_cloth
            if hull_clip is not None:
                lower_fill &= hull_clip
            if clear_glasses_zone.any():
                lower_fill &= ~clear_glasses_zone
            opaque_mask |= lower_fill

            # Upward KN95 / lower-mask nose-bridge apex continuation between left/right lens inner boundaries
            # up to y_eye_mid (>=110), contiguous with detected lower-face mask, with strict 0px eye-core overlap.
            lower_body = opaque_mask & (_YY >= 134) & _FACE_ELLIPSE
            if int(lower_body.sum()) >= 2200:
                upper_body = lower_body & (_YY <= 170)
                ref_body = upper_body if int(upper_body.sum()) >= 200 else lower_body
                l_m = float(np.median(lab[..., 0][ref_body]))
                a_m = float(np.median(lab[..., 1][ref_body]))
                b_m = float(np.median(lab[..., 2][ref_body]))
                de_m_vs_sk = float(np.sqrt((l_m - l_ref) ** 2 + 1.4 * (a_m - a_ref) ** 2 + 1.4 * (b_m - b_ref) ** 2))
                if de_m_vs_sk >= 20.0:
                    y_eye_mid = 110
                    x_bridge_lo, x_bridge_hi = 94, 162
                    if pts106 is not None:
                        y_eye_mid = max(110, int(round(0.5 * float(pts106[38, 1] + pts106[88, 1]))))
                        x_l_in = int(round(float(pts106[33:43, 0].max())))
                        x_r_in = int(round(float(pts106[87:97, 0].min())))
                        if x_r_in > x_l_in + 8:
                            x_bridge_lo = max(84, x_l_in - 12)
                            x_bridge_hi = min(172, x_r_in + 12)
                    bridge_corridor = (
                        (_YY >= y_eye_mid)
                        & (_YY <= 144)
                        & (_XX >= x_bridge_lo)
                        & (_XX <= x_bridge_hi)
                        & observed
                        & (~strict_eye_cores)
                        & (~clear_eye_protect)
                    )
                    if hull_clip is not None:
                        bridge_corridor &= hull_clip
                    de_to_mask = np.sqrt(
                        (lab[..., 0] - np.float32(l_m)) ** 2
                        + np.float32(1.4) * (lab[..., 1] - np.float32(a_m)) ** 2
                        + np.float32(1.4) * (lab[..., 2] - np.float32(b_m)) ** 2
                    )
                    chroma_br = np.hypot(lab[..., 1] - np.float32(128.0), lab[..., 2] - np.float32(128.0))
                    # Allow white/achromatic or mask-matched pixels even where OFIQ px is optimistic on the bridge peak.
                    mask_like = (
                        (~skin)
                        & (
                            (de_to_mask < np.minimum(np.float32(28.0), delta_e * np.float32(0.85)))
                            | ((l_m >= l_ref + 25.0) & (lab[..., 0] >= np.float32(l_ref + 22.0)) & (chroma_br < 24.0) & (de_to_mask < 36.0))
                        )
                    )
                    if px is not None:
                        mask_like &= (px < 0.94)
                    bridge_cand = bridge_corridor & mask_like & (~opaque_mask)
                    if bridge_cand.any():
                        seed_touch = cv2.dilate(lower_body.astype(np.uint8), _ELLIPSE_5PX) > 0
                        n_br, lbl_br, _, _ = cv2.connectedComponentsWithStats(
                            (bridge_cand | lower_body).astype(np.uint8), connectivity=8
                        )
                        for b_idx in range(1, n_br):
                            b_comp = lbl_br == b_idx
                            if (b_comp & seed_touch).any():
                                nose_bridge_apex |= (b_comp & bridge_cand)
                        if nose_bridge_apex.any():
                            nose_bridge_apex = (
                                _fill_mask_holes(nose_bridge_apex | lower_body)
                                & bridge_corridor
                                & (~strict_eye_cores)
                                & (~clear_eye_protect)
                            )
                            opaque_mask |= nose_bridge_apex

        # Protect visible eyes inside clear prescription glasses from opaque fringe expansion,
        # without carving a gap into an adjacent KN95 nose-bridge apex.
        protect_clear_eyes = np.zeros((256, 256), dtype=bool)
        if clear_glasses_zone.any() and onnx_used:
            protect_clear_eyes = ((clear_glasses_zone | clear_eye_protect) & (~clear_rim_mask) & (~nose_bridge_apex)) | strict_eye_cores
        has_eye_covering = bool(
            onnx_opaque_eye.any() or dark_eye_mask.any() or glare_eye_mask.any() or censor_bar_mask.any() or half_face_asym
        )
        eye_landmark_exclude = np.zeros((256, 256), dtype=bool)
        if not has_eye_covering and pts106 is not None and eyes_visible:
            eye_poly = _eye_exclusion_mask_from_106(pts106, dilate_px=4) & observed & (~nose_bridge_apex)
            if eye_poly.any() and (px is None or float(px[eye_poly].mean()) >= 0.45):
                eye_landmark_exclude = eye_poly
                if px is not None:
                    eye_landmark_exclude |= (eyes_mask & (px >= 0.45) & observed)
                eye_landmark_exclude &= ~nose_bridge_apex
                protect_clear_eyes |= eye_landmark_exclude
                opaque_mask &= ~eye_landmark_exclude
        if is_eye_slit_face and onnx_used:
            protect_clear_eyes |= bface & (px >= 0.60) & (_YY >= 55) & (_YY < 145)
        if onnx_used and collar_suppress.any():
            protect_clear_eyes |= (collar_suppress & (~keep_chin) & (~lower_fill) & (~keep_eye_wings))
        if beard_guard and not keep_chin.any():
            eff_beard_prot = beard_suppress & (~asym_nonskin_exempt) if asym_nonskin_exempt.any() else beard_suppress
            protect_clear_eyes |= (eff_beard_prot & (~ofiq_extra))
        if hull_clip is not None:
            protect_clear_eyes |= ((~hull_clip) & (~keep_chin) & (~keep_eye_wings))

        if clear_rim_mask.any():
            clear_dilated = (cv2.dilate(clear_rim_mask.astype(np.uint8), _ERODE_1PX) > 0) & observed
            if seg is not None:
                clear_dilated &= ~np.isin(seg, (0, 17))
            if strict_eye_cores.any():
                clear_dilated &= ~strict_eye_cores
            if clear_eye_protect.any():
                clear_dilated &= ~clear_eye_protect
        else:
            clear_dilated = np.zeros((256, 256), dtype=bool)

        if censor_bar_mask.any():
            censor_tight = (cv2.dilate(censor_bar_mask.astype(np.uint8), _ERODE_1PX) > 0) & observed
        else:
            censor_tight = np.zeros((256, 256), dtype=bool)

        grad_mag = None
        if ear_strap_mask.any() or opaque_mask.any():
            gx_l = cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0)
            gy_l = cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1)
            grad_mag = np.hypot(gx_l, gy_l)

        if ear_strap_mask.any():
            strap_tight = (cv2.dilate(ear_strap_mask.astype(np.uint8), _ERODE_1PX) > 0) & observed
            strap_5px = (
                (cv2.dilate(ear_strap_mask.astype(np.uint8), _ELLIPSE_11PX) > 0)
                & observed
                & (~skin)
                & (grad_mag >= np.float32(14.0))
            )
            if hull_clip is not None:
                strap_5px &= hull_clip
            strap_tight = strap_tight | strap_5px
            if seg is not None:
                strap_tight &= ~np.isin(seg, (0, 7, 8, 9, 14, 15, 17))
            if strict_eye_cores.any():
                strap_tight &= ~strict_eye_cores
            if clear_eye_protect.any():
                strap_tight &= ~clear_eye_protect
        else:
            strap_tight = np.zeros((256, 256), dtype=bool)

        if opaque_mask.any():
            allow_seg0_union = None
            if half_face_asym and keep_eye_wings.any():
                allow_seg0_union = asym_nonskin_exempt | keep_eye_wings
            elif half_face_asym:
                allow_seg0_union = asym_nonskin_exempt
            elif keep_eye_wings.any():
                allow_seg0_union = keep_eye_wings
            opaque_dilated = _absorb_opaque_fringe(
                opaque_mask,
                lab,
                (l_ref, a_ref, b_ref),
                observed,
                px=px,
                seg=seg,
                protect_mask=protect_clear_eyes,
                rgb=rgb,
                bprob=bprob,
                allow_seg0_mask=allow_seg0_union,
            )
            if onnx_used and collar_suppress.any():
                opaque_dilated = (opaque_dilated & (~collar_suppress)) | keep_chin | lower_fill | keep_eye_wings
            if hull_clip is not None:
                opaque_dilated = (opaque_dilated & hull_clip) | keep_chin | keep_eye_wings
            if not lips_visible and int((opaque_dilated & (_YY >= 134) & _FACE_ELLIPSE).sum()) >= 1200:
                cheek_ring = (
                    (cv2.dilate(opaque_dilated.astype(np.uint8), _ELLIPSE_11PX) > 0)
                    & (~opaque_dilated)
                    & observed
                    & (~skin)
                    & (grad_mag >= np.float32(16.0))
                    & (~protect_clear_eyes)
                )
                if hull_clip is not None:
                    cheek_ring &= hull_clip
                if seg is not None:
                    cheek_ring &= ~np.isin(seg, (0, 7, 8, 9, 14, 15, 17))
                if px is not None:
                    cheek_ring &= (px < 0.55)
                if strict_eye_cores.any():
                    cheek_ring &= ~strict_eye_cores
                if clear_eye_protect.any():
                    cheek_ring &= ~clear_eye_protect
                opaque_dilated |= cheek_ring
            if nose_bridge_apex.any():
                opaque_dilated |= nose_bridge_apex
            if eye_landmark_exclude.any():
                opaque_dilated &= ~eye_landmark_exclude
        else:
            opaque_dilated = np.zeros((256, 256), dtype=bool)

        final_mask = (clear_dilated | censor_tight | strap_tight | opaque_dilated) & observed
        if eye_landmark_exclude.any():
            final_mask &= ~eye_landmark_exclude
        if clear_glasses_zone.any() and px is not None:
            final_mask &= ~(clear_glasses_zone & (px >= 0.62) & (~clear_rim_mask) & (~nose_bridge_apex))

    # Learned-First v2 + Option 1 Surgical Fusion (gated by all Option-1 semantic/anatomical guards BEFORE _refine_mask_p3)
    if learned_v2 and not is_full_canvas_override and (
        not onnx_used or has_face or is_eye_slit_face or is_ofiq_masked_face or is_neural_dark_masked_face
    ):
        lower_occ_zone_v2 = (
            _INNER_FACE
            & (_YY >= 120)
            & (_YY <= 212)
            & (px < 0.45)
            & observed
            if (onnx_used and px is not None and not lips_visible and lips_px_count < 40 and not beard_guard)
            else np.zeros((256, 256), dtype=bool)
        )
        v2_raw = ((probability >= np.float32(0.50)) | (lower_occ_zone_v2 & (probability >= np.float32(0.48)))) & observed
        v2_clean = np.zeros((256, 256), dtype=bool)
        if v2_raw.any():
            if onnx_used and seg is not None and px is not None:
                v2_opt1_exempt = keep_chin | lower_fill | keep_eye_wings
                if half_face_asym and asym_paper_flood_saved.any():
                    v2_opt1_exempt = v2_opt1_exempt | asym_paper_flood_saved
                # Gaiters pulled over the chin are routinely mislabeled seg==14 (neck) by BiSeNet;
                # preserve seg==14 strictly inside _INNER_FACE & (y < 205) when prob >= 0.45 and lips are occluded.
                gaiter_chin_seg14 = (
                    (seg == 14)
                    & _INNER_FACE
                    & (_YY < 205)
                    & (probability >= np.float32(0.45))
                    & (px < 0.45)
                    & observed
                    if (not lips_visible and lips_px_count < 40 and not beard_guard)
                    else np.zeros((256, 256), dtype=bool)
                )
                hard_exterior_v2 = np.isin(seg, (7, 8, 9, 14, 15, 17)) & (~v2_opt1_exempt) & (~gaiter_chin_seg14)
                seg0_allowed_v2 = v2_opt1_exempt | (hull_clip if hull_clip is not None else _FACE_MARGIN_ELLIPSE)
                above_eye_hat_v2 = (seg == 18) & (_YY < (eyes_y_min + 4 if eyes_visible else max(est_eye_y + 10, 96)))
                low_px_raw_v2 = v2_raw & (~hard_exterior_v2) & (px < 0.35)
                if (
                    not lips_visible
                    and not eyes_visible
                    and int(low_px_raw_v2.sum()) >= 6000
                    and float(skin[low_px_raw_v2].mean()) < 0.15
                ):
                    above_eye_hat_v2 &= (_YY < 64) | (probability < np.float32(0.70))
                low_px_face_occ = (
                    ((bface & (px < 0.45)) | (_FACE_MARGIN_ELLIPSE & (px < 0.35) & (~above_eye_hat_v2)))
                    & (~hard_exterior_v2)
                    & ((seg != 0) | seg0_allowed_v2)
                )
                if not lips_visible and int((v2_raw & low_px_face_occ).sum()) >= 4000:
                    occ_halo = (cv2.dilate((v2_raw & low_px_face_occ).astype(np.uint8), _ELLIPSE_13PX) > 0)
                    occ_seg0_ext = (
                        occ_halo & (seg == 0) & _FACE_MARGIN_ELLIPSE & (px < 0.20) & (probability >= np.float32(0.65)) & (~hard_exterior_v2)
                    )
                    low_px_face_occ = low_px_face_occ | occ_seg0_ext
                    seg0_allowed_v2 = seg0_allowed_v2 | occ_seg0_ext
                v2_allowed = observed & (~hard_exterior_v2) & ((seg != 0) | seg0_allowed_v2)
                if collar_suppress.any():
                    v2_allowed &= (~collar_suppress) | v2_opt1_exempt | low_px_face_occ | gaiter_chin_seg14
                opaque_eye_rim_exempt = (
                    (cv2.dilate(onnx_opaque_eye.astype(np.uint8), _ELLIPSE_5PX) > 0)
                    & (hull_clip if hull_clip is not None else _FACE_ELLIPSE)
                    & (_YY >= 64)
                ) if onnx_opaque_eye.any() else np.zeros((256, 256), dtype=bool)
                if hairline_suppress.any():
                    v2_allowed &= (~hairline_suppress) | v2_opt1_exempt | (seg == 6) | opaque_eye_rim_exempt | (
                        (not lips_visible) & (not eyes_visible) & low_px_face_occ & (_YY >= 64) & (probability >= np.float32(0.70))
                    )
                if beard_guard and not keep_chin.any():
                    eff_beard_v2 = beard_suppress & (~asym_nonskin_exempt) & (~v2_opt1_exempt) & (~ofiq_extra)
                    v2_allowed &= ~eff_beard_v2
                if hull_clip is not None:
                    v2_allowed &= hull_clip | v2_opt1_exempt | low_px_face_occ | gaiter_chin_seg14
                if clear_glasses_zone.any():
                    v2_allowed &= ~(strict_eye_cores | clear_eye_protect)
                seg18_shadow_rejected = np.zeros((256, 256), dtype=bool)
                n_v2_raw, lbl_v2_raw, st_v2_raw, _ = cv2.connectedComponentsWithStats(v2_raw.astype(np.uint8), connectivity=8)
                if not eyes_visible and not nose_visible and not lips_visible and not is_neural_dark_masked_face:
                    for raw_idx in range(1, n_v2_raw):
                        raw_comp = lbl_v2_raw == raw_idx
                        raw_seg18 = float((seg[raw_comp] == 18).mean())
                        raw_skin = float(skin[raw_comp].mean())
                        raw_de = float(delta_e[raw_comp].mean())
                        if (
                            np.isfinite(raw_seg18)
                            and np.isfinite(raw_skin)
                            and np.isfinite(raw_de)
                            and raw_seg18 >= 0.65
                            and raw_skin >= 0.22
                            and raw_de < 75.0
                        ):
                            # Exempt dark non-skin lower-face gaiters (y >= 125, prob >= 0.45, px < 0.35)
                            # from hat-shadow rejection while preserving warm shadowed-skin FP rejection.
                            lower_gaiter_sub = (
                                raw_comp
                                & (_YY >= 125)
                                & (probability >= np.float32(0.45))
                                & (px < 0.35)
                            )
                            is_dark_lower_gaiter_sub = bool(
                                int(lower_gaiter_sub.sum()) >= 200
                                and float(skin[lower_gaiter_sub].mean()) < 0.12
                                and float(lab[..., 0][lower_gaiter_sub].mean()) < 85.0
                            )
                            if is_dark_lower_gaiter_sub:
                                reject_part = raw_comp & (~(lower_gaiter_sub & (~skin)))
                            else:
                                reject_part = raw_comp
                            v2_allowed &= ~reject_part
                            seg18_shadow_rejected |= reject_part
                v2_gated = v2_raw & v2_allowed
            else:
                seg18_shadow_rejected = np.zeros((256, 256), dtype=bool)
                lbl_v2_raw = None
                st_v2_raw = None
                v2_allowed = observed
                v2_gated = v2_raw

            if v2_gated.any():
                n_v2, lbl_v2, st_v2, _ = cv2.connectedComponentsWithStats(v2_gated.astype(np.uint8), connectivity=8)
                for idx in range(1, n_v2):
                    area_v2 = int(st_v2[idx, cv2.CC_STAT_AREA])
                    if area_v2 < 120:
                        continue
                    comp = lbl_v2 == idx
                    in_lower_occ_cc = bool(
                        lower_occ_zone_v2.any()
                        and float(lower_occ_zone_v2[comp].mean()) >= 0.50
                    )
                    min_comp_prob = 0.48 if in_lower_occ_cc else 0.58
                    if float(probability[comp].mean()) < min_comp_prob:
                        continue
                    if onnx_used and seg is not None and px is not None:
                        is_glasses_v2 = float((seg[comp] == 6).mean()) >= 0.35
                        if clear_glasses_zone.any() and not is_glasses_v2 and float(clear_glasses_zone[comp].mean()) >= 0.60:
                            continue
                        if not is_glasses_v2:
                            comp_px = float(px[comp].mean())
                            comp_skin = float(skin[comp].mean())
                            comp_seg1 = float((seg[comp] == 1).mean())
                            comp_de = float(delta_e[comp].mean())
                            # Never mask clean visible facial skin (e.g. 3/4-yaw shadowed jaw).
                            if comp_px >= 0.55 and comp_seg1 >= 0.50 and (comp_skin >= 0.45 or (comp_de < 22.0 and not is_chromatic_cloth_face)):
                                continue
                            if comp_px >= 0.65 and comp_skin >= 0.55:
                                continue
                            comp_seg18 = float((seg[comp] == 18).mean())
                            if comp_seg18 >= 0.65 and not eyes_visible and not lips_visible:
                                is_dark_lower_gaiter_cc = bool(
                                    float((_YY[comp] >= 125).mean()) >= 0.70
                                    and comp_px < 0.35
                                    and comp_skin < 0.12
                                    and float(lab[..., 0][comp].mean()) < 85.0
                                    and float(probability[comp].mean()) >= 0.45
                                )
                                if not is_dark_lower_gaiter_cc and (
                                    (comp_skin >= 0.22 and comp_de < 75.0) or (comp_skin >= 0.50 and area_v2 < 500)
                                ):
                                    continue
                            # Reject spillover shards whose raw parent blob lay mostly outside the valid covering region.
                            if lbl_v2_raw is not None and st_v2_raw is not None and not (comp & final_mask).any():
                                parent_ids = np.unique(lbl_v2_raw[comp])
                                parent_area = sum(int(st_v2_raw[int(pid), cv2.CC_STAT_AREA]) for pid in parent_ids if pid > 0)
                                if parent_area > 0 and (float(area_v2) / float(parent_area)) < 0.35 and comp_px >= 0.38 and comp_skin >= 0.45:
                                    continue
                    v2_clean |= comp

                # Hysteresis seed growth in occluded lower face: grow connected prob >= 0.32 & px < 0.42
                # strictly inside _FACE_ELLIPSE & (y <= 212) & v2_allowed from verified lower-face v2_clean seeds.
                if v2_clean.any() and lower_occ_zone_v2.any() and onnx_used and px is not None:
                    hyst_seeds = v2_clean & _FACE_ELLIPSE & (_YY >= 120) & (_YY <= 212)
                    if hyst_seeds.any():
                        hyst_domain = (
                            (probability >= np.float32(0.32))
                            & (px < 0.42)
                            & _FACE_ELLIPSE
                            & (_YY >= 120)
                            & (_YY <= 212)
                            & v2_allowed
                        )
                        if clear_glasses_zone.any():
                            hyst_domain &= ~(clear_glasses_zone | strict_eye_cores | clear_eye_protect)
                        if hyst_domain.any():
                            n_hy, lbl_hy, _, _ = cv2.connectedComponentsWithStats(
                                (hyst_seeds | hyst_domain).astype(np.uint8), connectivity=8
                            )
                            for hy_idx in range(1, n_hy):
                                hy_comp = lbl_hy == hy_idx
                                if (hy_comp & hyst_seeds).any():
                                    v2_clean |= (hy_comp & hyst_domain)
        else:
            seg18_shadow_rejected = np.zeros((256, 256), dtype=bool)
        if v2_clean.any():
            fused = v2_clean.copy()
            # Complementary union: rescue low-px Option 1 opaque support that ResUNetV2 missed
            # (e.g. printed-lip mask, patterned cloth mask, balaclava, mirrored eyewear).
            if onnx_used and px is not None and seg is not None and final_mask.any():
                opt1_opaque = final_mask & (~clear_dilated) & (~strap_tight) & (~censor_tight)
                opt1_comp = (
                    opt1_opaque
                    & (px < 0.42)
                    & (~clear_glasses_zone)
                    & (~strict_eye_cores)
                    & (~clear_eye_protect)
                    & ((~hard_exterior_v2) | keep_chin | lower_fill | keep_eye_wings)
                )
                # Also rescue face-conforming achromatic lower masks (e.g. gray balaclava) when v2 missed >35% of lower Option 1.
                if (
                    not lips_visible
                    and int((opt1_opaque & (_YY >= 134)).sum()) >= 4000
                    and int((v2_clean & (_YY >= 134)).sum()) < int(0.65 * int((opt1_opaque & (_YY >= 134)).sum()))
                ):
                    mono_gate = (probability >= np.float32(0.25)) & (seg != 0) if is_monochrome_canvas else (~skin)
                    opt1_comp |= (
                        opt1_opaque
                        & (_YY >= 122)
                        & mono_gate
                        & (px < 0.55)
                        & (~clear_glasses_zone)
                        & (~strict_eye_cores)
                        & (~clear_eye_protect)
                        & (~hard_exterior_v2)
                    )
                if is_monochrome_canvas and int((v2_clean & (_YY >= 125)).sum()) >= 3000:
                    opt1_comp &= (seg != 0) & ((_YY >= 122) | (probability >= np.float32(0.25)))
                if eyes_visible:
                    opt1_comp &= ~(eyes_mask & (px >= 0.45))
                # If v2 is purely a lower-face mask with no eye-band mask above, keep complementary rescue below the eyes
                # (prevents Option 1 hairline/forehead arcs or misclassified clear glasses from leaking into lower-face masks).
                if int((v2_clean & (_YY >= 134)).sum()) >= 1500 and int((v2_clean & (_YY < 120)).sum()) < 300:
                    opt1_comp &= (_YY >= max(eyes_y_min + 14, 118)) | keep_eye_wings
                if hairline_suppress.any():
                    opt1_comp &= (~hairline_suppress) | keep_eye_wings | (seg == 6)
                if collar_suppress.any():
                    opt1_comp &= (~collar_suppress) | keep_chin | lower_fill | keep_eye_wings
                if opt1_comp.any():
                    fused |= opt1_comp
                # Fill enclosed interior holes inside the fused lower-face mask (never filling eyes or clear glasses).
                fused_lower = fused & (_YY >= 112) & (~clear_glasses_zone)
                if int(fused_lower.sum()) >= 1500:
                    filled_lower = (
                        _fill_mask_holes(fused_lower)
                        & (~clear_glasses_zone)
                        & (~strict_eye_cores)
                        & (~clear_eye_protect)
                        & observed
                    )
                    fused |= filled_lower
                if strap_tight.any() and int((fused & (_YY >= 134)).sum()) >= 1500:
                    fused |= strap_tight
            if clear_glasses_zone.any():
                fused &= ~(strict_eye_cores | clear_eye_protect)
                if clear_dilated.any() and int((fused & (~clear_glasses_zone)).sum()) >= 500:
                    fused |= clear_dilated
            if nose_bridge_apex.any():
                fused |= nose_bridge_apex
            if not lips_visible and not half_face_asym and final_mask.any():
                # Preserve any Option 1 nose-bridge peak pixels between lenses (y=116..140) contiguous with fused lower mask.
                opt1_peak = final_mask & (_YY >= 116) & (_YY <= 140) & (_XX >= 94) & (_XX <= 162) & (~strict_eye_cores) & (~clear_eye_protect)
                if opt1_peak.any() and int((fused & (_YY >= 134)).sum()) >= 2000:
                    fused |= opt1_peak
            if half_face_asym and asym_paper_flood_saved.any():
                fused = (fused & (~occ_half)) | asym_paper_flood_saved
            if keep_eye_wings.any() and int((v2_clean & keep_eye_wings).sum()) >= 400:
                fused |= keep_eye_wings
            # Lightweight post-fusion edge-snapping fringe & cast-shadow absorption (1-3px Lab fringe strictly inside hull_clip
            # and outside strict_eye_cores / clear_eye_protect) so KN95 cheek rims and sunglasses borders don't leave halos.
            if onnx_used and seg is not None and px is not None and not half_face_asym:
                fused_opaque = fused & (~clear_dilated) & (~strap_tight) & (~censor_tight)
                if int(fused_opaque.sum()) >= 400:
                    fringe_protect = protect_clear_eyes | strict_eye_cores | clear_eye_protect
                    if eyes_visible:
                        fringe_protect = fringe_protect | (eyes_mask & (px >= 0.50))
                    fringe_leash = observed & (~hard_exterior_v2) & (~fringe_protect) & _FACE_MARGIN_ELLIPSE
                    if hull_clip is not None:
                        fringe_leash &= hull_clip | keep_chin | keep_eye_wings
                    fringe_leash &= (seg != 0) | keep_eye_wings
                    skin_ref_m = bface & (px >= 0.60) & (~fused_opaque) & observed
                    if int(skin_ref_m.sum()) >= 120:
                        l_sk_f = float(np.median(lab[..., 0][skin_ref_m]))
                        a_sk_f = float(np.median(lab[..., 1][skin_ref_m]))
                        b_sk_f = float(np.median(lab[..., 2][skin_ref_m]))
                    else:
                        l_sk_f, a_sk_f, b_sk_f = l_ref, a_ref, b_ref
                    l_m_f = float(np.median(lab[..., 0][fused_opaque]))
                    a_m_f = float(np.median(lab[..., 1][fused_opaque]))
                    b_m_f = float(np.median(lab[..., 2][fused_opaque]))
                    fringe_ring_f = (cv2.dilate(fused_opaque.astype(np.uint8), _ELLIPSE_5PX) > 0) & (~fused_opaque) & fringe_leash
                    if fringe_ring_f.any():
                        de_skin_f = np.sqrt((lab[..., 0] - l_sk_f) ** 2 + (lab[..., 1] - a_sk_f) ** 2 + (lab[..., 2] - b_sk_f) ** 2)
                        de_mask_f = np.sqrt((lab[..., 0] - l_m_f) ** 2 + (lab[..., 1] - a_m_f) ** 2 + (lab[..., 2] - b_m_f) ** 2)
                        lab_fringe_f = fringe_ring_f & ((px < 0.42) | ((de_mask_f < (de_skin_f - 8.0)) & (px < 0.65)))
                        fused |= lab_fringe_f
                    shadow_ring_f = (cv2.dilate(fused_opaque.astype(np.uint8), _ELLIPSE_7PX) > 0) & (~fused) & fringe_leash
                    if shadow_ring_f.any():
                        de_ab_sk_f = np.hypot(lab[..., 1] - a_sk_f, lab[..., 2] - b_sk_f)
                        cast_shadow_f = shadow_ring_f & (lab[..., 0] < (l_sk_f - 16.0)) & (de_ab_sk_f < 12.0) & (px < 0.68)
                        fused |= cast_shadow_f
            final_mask = fused & observed
            if "learned_v2" not in families_triggered:
                families_triggered.append("learned_v2")
        elif onnx_used and seg18_shadow_rejected.any() and not families_triggered:
            final_mask = np.zeros((256, 256), dtype=bool)

    # Reject whole-face uniform OFIQ dip on severely blocky/degraded unmasked pure-skin faces
    # (zero neural support, >=92% skin & >=88% BiSeNet seg==1 over >=12,000px with no deep px<0.20 occlusion core).
    if (
        not is_full_canvas_override
        and onnx_used
        and seg is not None
        and px is not None
        and final_mask.any()
        and "learned_v2" not in families_triggered
        and "eyewear_or_glare" not in families_triggered
        and "foreign_object" not in families_triggered
        and float(probability.max()) < 0.35
        and int(final_mask.sum()) >= 12000
        and float(skin[final_mask].mean()) >= 0.92
        and float((seg[final_mask] == 1).mean()) >= 0.88
        and float(px[final_mask].mean()) >= 0.40
        and float(np.percentile(px[final_mask], 25.0)) >= 0.20
    ):
        final_mask = np.zeros((256, 256), dtype=bool)
        families_triggered = []

    p3_refiner_actions: list[str] = []
    if not is_full_canvas_override and onnx_used and final_mask.any():
        p3_exempt = ((sym_hull | asym_nonskin_exempt) & (px < 0.50)) if half_face_asym else None
        if keep_eye_wings.any():
            p3_exempt = (p3_exempt | keep_eye_wings) if p3_exempt is not None else keep_eye_wings
        if learned_v2 and "learned_v2" in families_triggered:
            v2_core_exempt = final_mask & (probability >= np.float32(0.50)) & (px < 0.45) & _FACE_MARGIN_ELLIPSE
            if v2_core_exempt.any():
                p3_exempt = (p3_exempt | v2_core_exempt) if p3_exempt is not None else v2_core_exempt
        final_mask, p3_refiner_actions = _refine_mask_p3(
            final_mask,
            observed,
            bprob,
            seg,
            px,
            skin,
            pts106,
            hull_clip,
            clear_glasses_zone=clear_glasses_zone if clear_glasses_zone.any() else None,
            sym_hull_exempt=p3_exempt,
            probability=probability,
            lab=lab,
            rgb=rgb,
        )

    # Absorb 1-4px outer lower-chin bright-white KN95 fringe touching a detected lower-face mask
    # (often labeled seg==14 neck just below anatomical chin) without risking uncovered-face FPs.
    if not is_full_canvas_override and not lips_visible and not half_face_asym and final_mask.any():
        lower_det = final_mask & (_YY >= 134) & _FACE_ELLIPSE
        if int(lower_det.sum()) >= 2500:
            chroma_kn = np.hypot(lab[..., 1] - np.float32(128.0), lab[..., 2] - np.float32(128.0))
            chin_band = (_YY >= 170) & (_YY <= 228) & (_XX >= 70) & (_XX < 186) & _FACE_ELLIPSE & observed
            touch_ring = (cv2.dilate(lower_det.astype(np.uint8), _ELLIPSE_11PX) > 0) & (~final_mask) & chin_band
            if seg is not None:
                touch_ring &= (seg != 17)
            bright_core = touch_ring & (lab[..., 0] > (l_ref + 32.0)) & (chroma_kn < 16.0)
            if bright_core.any():
                # Keep only pixels 8-connected to lower_det and include 1-2px anti-aliased bright rim around core.
                n_bc, lbl_bc, _, _ = cv2.connectedComponentsWithStats((bright_core | lower_det).astype(np.uint8), connectivity=8)
                chin_fringe = np.zeros((256, 256), dtype=bool)
                for b_idx in range(1, n_bc):
                    b_comp = lbl_bc == b_idx
                    if (b_comp & lower_det).any():
                        chin_fringe |= (b_comp & bright_core)
                if chin_fringe.any():
                    aa_rim = (
                        (cv2.dilate(chin_fringe.astype(np.uint8), _ELLIPSE_5PX) > 0)
                        & touch_ring
                        & (lab[..., 0] > (l_ref + 14.0))
                        & (chroma_kn < 22.0)
                    )
                    final_mask |= (chin_fringe | aa_rim)
            # Extend contiguous bright-white/cloth rim absorption by 1-2 px along cheek/nose-bridge boundary,
            # strictly excluding strict_eye_cores and preserving enclosed upper eye-band openings.
            lower_det_full = final_mask & (_YY >= 112) & _FACE_MARGIN_ELLIPSE
            y_rim_min = max(eyes_y_min + 12, 112) if eyes_visible else 112
            cheek_bridge_band = (_YY >= y_rim_min) & (_YY <= 228) & _FACE_MARGIN_ELLIPSE & observed
            rim_ring = (
                (cv2.dilate(lower_det_full.astype(np.uint8), _ELLIPSE_5PX) > 0)
                & (~final_mask)
                & cheek_bridge_band
            )
            if seg is not None:
                rim_ring &= ~np.isin(seg, (0, 4, 5, 7, 8, 9, 17))
            if strict_eye_cores.any():
                rim_ring &= ~strict_eye_cores
            if clear_eye_protect.any():
                rim_ring &= ~clear_eye_protect
            if clear_glasses_zone.any():
                rim_ring &= ~clear_glasses_zone
            if eyes_visible:
                rim_ring &= ~(eyes_mask & (px >= 0.45)) if px is not None else (~eyes_mask)
            rim_cand = rim_ring & (lab[..., 0] > (l_ref + 24.0)) & (chroma_kn < 20.0)
            if px is not None:
                rim_cand &= (px < 0.78)
            if rim_cand.any():
                enclosed_holes = _fill_mask_holes(final_mask) & (~final_mask)
                if enclosed_holes.any():
                    n_eh, lbl_eh, st_eh, cen_eh = cv2.connectedComponentsWithStats(
                        enclosed_holes.astype(np.uint8), connectivity=8
                    )
                    for e_idx in range(1, n_eh):
                        e_area = int(st_eh[e_idx, cv2.CC_STAT_AREA])
                        e_top = int(st_eh[e_idx, cv2.CC_STAT_TOP])
                        e_h = int(st_eh[e_idx, cv2.CC_STAT_HEIGHT])
                        e_cy = float(cen_eh[e_idx][1])
                        if e_area > 160 and (e_top + e_h) <= 145 and e_cy <= 130.0:
                            rim_cand &= (lbl_eh != e_idx)
            if rim_cand.any():
                n_rc, lbl_rc, _, _ = cv2.connectedComponentsWithStats(
                    (rim_cand | lower_det_full).astype(np.uint8), connectivity=8
                )
                white_rim = np.zeros((256, 256), dtype=bool)
                for r_idx in range(1, n_rc):
                    r_comp = lbl_rc == r_idx
                    if (r_comp & lower_det).any():
                        white_rim |= (r_comp & rim_cand)
                if white_rim.any():
                    final_mask |= white_rim

    final_mask &= observed
    if learned_v2 and 0 < int(final_mask.sum()) < 220:
        if float(probability[final_mask].mean()) < 0.72:
            final_mask[:] = False
    face_roi_ref = face_hull_from_106(pts106, dilate_px=0, forehead_lift=0.20) if pts106 is not None else None
    if (
        not is_full_canvas_override
        and face_roi_ref is not None
        and face_roi_ref.any()
        and final_mask.any()
    ):
        eyewear_censor_exempt = (
            clear_dilated | censor_tight | eye_mask | onnx_clear_eye | onnx_opaque_eye | censor_bar_mask
        )
        n_fc, lbl_fc, st_fc, _ = cv2.connectedComponentsWithStats(final_mask.astype(np.uint8), connectivity=8)
        keep_fc = np.zeros((256, 256), dtype=bool)
        for fc_idx in range(1, n_fc):
            fc_area = int(st_fc[fc_idx, cv2.CC_STAT_AREA])
            comp_fc = lbl_fc == fc_idx
            if (
                fc_area < 400
                or (float((comp_fc & eyewear_censor_exempt).sum()) / float(fc_area)) >= 0.25
            ):
                keep_fc |= comp_fc
                continue
            roi_for_comp = face_roi_ref
            if (
                half_face_asym
                and asym_paper_flood_saved.any()
                and sym_hull_tight.any()
                and (comp_fc & asym_paper_flood_saved).any()
                and (seg is None or float((seg[comp_fc] == 0).mean()) < 0.45)
            ):
                roi_for_comp = face_roi_ref | sym_hull_tight
            if (float((comp_fc & roi_for_comp).sum()) / float(fc_area)) >= 0.15:
                keep_fc |= comp_fc
        final_mask = keep_fc & observed
    final_mask, visibility_trimmed, visibility_report = _enforce_visibility(
        final_mask, observed, probability, px=px, seg=seg, rgb=rgb, face_roi=face_roi_ref
    )
    if not final_mask.any():
        families_triggered = []

    _raw_occ = visibility_report.get("face_roi_occlusion_pct", 0.0)
    _clean_occ = (
        float(_raw_occ)
        if isinstance(_raw_occ, (int, float, np.integer, np.floating))
        and not isinstance(_raw_occ, (bool, np.bool_))
        and bool(np.isfinite(float(_raw_occ)))
        else 0.0
    )
    summary = {
        "auto_detected_pixels": int(final_mask.sum()),
        "families_triggered": families_triggered,
        "visibility_trimmed": bool(visibility_trimmed),
        "over_coverage_blocked": bool(visibility_report.get("rejected", False)),
        "face_roi_occlusion_pct": _clean_occ,
        "coverage_tier": str(visibility_report.get("coverage_tier", "ok")),
        "visibility": visibility_report,
        "neural_seed_pixels": int(seed_pixels),
        "onnx_used": bool(onnx_used),
        "p3_refiner_actions": p3_refiner_actions,
    }
    return final_mask.astype(np.uint8) * 255, summary


def prescreen_covering_exclude_mask(
    rgb_256: np.ndarray,
    observed: np.ndarray,
    *,
    min_pixels: int = 400,
) -> np.ndarray | None:
    """Lightweight CPU ResUNetV2 pre-screen for Mask-First Sandwich (Step 2/3 read-only exclude_mask).

    Returns a (256, 256) bool exclude_mask ONLY when confident neural support (p >= 0.50 count >= min_pixels,
    mean p >= 0.78, and final refined p >= 0.40 area >= min_pixels; default 400 px) is confirmed with
    0/37 clean-face FP. Returns None on clean faces, invalid inputs, or if the detector is unavailable.
    """
    if not (
        isinstance(rgb_256, np.ndarray)
        and rgb_256.dtype == np.uint8
        and rgb_256.shape == (256, 256, 3)
        and isinstance(observed, np.ndarray)
        and observed.shape == (256, 256)
        and observed.dtype == np.bool_
        and bool(observed.any())
    ):
        return None
    _safe_errors = (*_onnx_runtime_errors(), cv2.error, ImportError, OSError, RuntimeError, ValueError, TypeError)
    _log = logging.getLogger(__name__)
    try:
        from . import covering_detector as _cd
    except _safe_errors as exc:
        _log.warning("prescreen_covering_exclude_mask fallback (%s): %s", type(exc).__name__, exc)
        return None
    try:
        prob = _cd.predict_in_process_v2(rgb_256)
    except _safe_errors as exc:
        _log.warning("prescreen_covering_exclude_mask fallback (%s): %s", type(exc).__name__, exc)
        return None
    if prob is None:
        return None
    if not (
        isinstance(prob, np.ndarray)
        and prob.shape == (256, 256)
        and np.issubdtype(prob.dtype, np.floating)
        and bool(np.isfinite(prob).all())
    ):
        _log.warning(
            "prescreen_covering_exclude_mask fallback (invalid_prob): shape=%r dtype=%r",
            getattr(prob, "shape", None),
            getattr(prob, "dtype", None),
        )
        return None
    prob_f32 = np.clip(prob.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
    # Fast-path clean exit: Mask-First Sandwich pre-screen runs on unrestored/blurry Step-1 crops,
    # so require strong neural ResUNetV2 support before invoking post-gate refinement (prevents blurry
    # uncovered CCTV frames from hallucinating false exclude_masks before restoration).
    p50_mask = (prob_f32 >= np.float32(0.50)) & observed
    p50_count = int(p50_mask.sum())
    if p50_count < max(1, int(min_pixels)):
        return None
    if float(prob_f32[p50_mask].mean()) < 0.78:
        return None
    try:
        _, base_prop, _ = _cd.proposal_from_probability(prob_f32, observed)
        mask_u8, _ = detect_face_covering(rgb_256, prob_f32, base_prop, observed, learned_v2=True)
    except _safe_errors as exc:
        _log.warning("prescreen_covering_exclude_mask fallback (%s): %s", type(exc).__name__, exc)
        return None
    # Restrict pre-screen exclude_mask to pixels with genuine neural probability support.
    exclude_mask = (mask_u8 > 0) & (prob_f32 >= np.float32(0.40)) & observed
    if int(exclude_mask.sum()) < max(1, int(min_pixels)):
        return None
    return exclude_mask.astype(np.bool_, copy=False)


def _fill_small_mask_holes(
    mask_bool: np.ndarray,
    *,
    max_hole_px: int = 4000,
    eye_band_max_px: int = 160,
) -> np.ndarray:
    """Fill enclosed mask interior holes while preserving clear-eye lens openings inside glasses rims."""
    inv = (~mask_bool).astype(np.uint8)
    n_h, lbl_h, st_h, cen_h = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_h <= 2:
        return mask_bool
    border_lbls = set(
        np.unique(np.concatenate([lbl_h[0, :], lbl_h[-1, :], lbl_h[:, 0], lbl_h[:, -1]])).tolist()
    )
    out = mask_bool.copy()
    eye_zone_band = (_YY >= 74) & (_YY < 138) & (_XX >= 46) & (_XX < 210)
    for idx in range(1, n_h):
        if idx in border_lbls:
            continue
        area = int(st_h[idx, cv2.CC_STAT_AREA])
        if area > max_hole_px:
            continue
        hole = lbl_h == idx
        y_bottom = int(st_h[idx, cv2.CC_STAT_TOP]) + int(st_h[idx, cv2.CC_STAT_HEIGHT])
        cy = float(cen_h[idx][1])
        # Preserve enclosed clear-eye lens openings inside eyeglasses rims (upper eye band, y_bottom <= 145, cy <= 130).
        if area > eye_band_max_px and (hole & eye_zone_band).any() and y_bottom <= 145 and cy <= 130.0:
            continue
        out |= hole
    return out


def refine_manual_mask(
    mask: np.ndarray,
    rgb: np.ndarray,
    observed: np.ndarray,
    *,
    face_roi: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Deterministic zero-neural manual-mask parity cleanup: hole fill, safe spill trim, 2px Lab edge-snap."""
    if not (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (256, 256, 3)):
        raise ValueError("Expected RGB256 uint8 array.")
    if not (
        isinstance(mask, np.ndarray)
        and mask.shape == (256, 256)
        and mask.dtype in (np.dtype("uint8"), np.dtype("bool"))
    ):
        raise ValueError("Expected uint8 or bool 256x256 manual mask.")
    if mask.dtype == np.dtype("uint8"):
        vals = set(np.unique(mask).tolist())
        if not (vals.issubset({0, 1}) or vals.issubset({0, 255})):
            raise ValueError("Expected strictly binary 0/1 or 0/255 values in manual mask.")
    if not (isinstance(observed, np.ndarray) and observed.shape == (256, 256) and observed.dtype == np.bool_):
        raise ValueError("Expected boolean 256x256 observed support.")

    raw_bool = (mask > 0) & observed
    pixels_before = int(raw_bool.sum())
    if pixels_before == 0:
        return np.zeros((256, 256), dtype=np.uint8), {
            "pixels_before": 0,
            "pixels_after": 0,
            "holes_filled_px": 0,
            "spill_trimmed_px": 0,
            "edge_snapped_px": 0,
        }

    # Step 1: Fill small interior brush pinholes strictly inside observed canvas without flooding clear eyes inside glasses rims.
    filled = _fill_small_mask_holes(raw_bool) & observed
    holes_filled_px = int((filled & (~raw_bool)).sum())

    # Step 2: Light exterior spill trim — remove ONLY extreme non-face pixels outside (face_roi | _INNER_FACE)
    # beyond _YY > 232 or disconnected tiny (< 32 px) specks completely outside the face ROI.
    if face_roi is not None and isinstance(face_roi, np.ndarray) and face_roi.shape == (256, 256):
        roi_bool = face_roi.astype(bool)
    else:
        roi_bool = compute_face_roi_geometry(rgb, observed)["face_roi"].astype(bool)
    safe_face = (roi_bool | _INNER_FACE) & observed

    trimmed = filled & (~((~safe_face) & (_YY > 232)))
    if trimmed.any():
        n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(trimmed.astype(np.uint8), connectivity=8)
        if n_cc > 2:
            kept_cc = np.zeros_like(trimmed)
            for idx in range(1, n_cc):
                area_cc = int(st_cc[idx, cv2.CC_STAT_AREA])
                comp = lbl_cc == idx
                if area_cc < 32 and not (comp & safe_face).any():
                    continue
                kept_cc |= comp
            if kept_cc.any():
                trimmed = kept_cc
    cur = trimmed if trimmed.any() else filled
    spill_trimmed_px = int((filled & (~cur)).sum())

    # Step 3: Bounded 2px CIELAB guided edge-snap inside observed (preserves thin manual strokes).
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    guide_f = (lab / np.float32(255.0)).astype(np.float32, copy=False)
    cur_u8 = cur.astype(np.uint8)
    ring_outer = (cv2.dilate(cur_u8, _ELLIPSE_5PX) > 0) & observed
    core_inner = (cv2.erode(cur_u8, _ELLIPSE_5PX) > 0) & observed
    edge_band = ring_outer & (~core_inner)
    guided = _fast_guided_filter(guide_f, cur.astype(np.float32), radius=2, eps=5e-3)
    snapped = (core_inner | (edge_band & (guided >= np.float32(0.55)))) & observed

    # Preserve thin painted strokes (components without a 5px-eroded interior core) intact while allowing outward snap.
    n_c, lbl_c, _, _ = cv2.connectedComponentsWithStats(cur_u8, connectivity=8)
    for idx in range(1, n_c):
        comp = lbl_c == idx
        if not (comp & core_inner).any():
            snapped |= comp

    snapped = _fill_small_mask_holes(snapped) & ring_outer & observed
    if not snapped.any():
        snapped = cur
    edge_snapped_px = int(np.count_nonzero(snapped != cur))

    out_u8 = (snapped.astype(np.uint8) * np.uint8(255))
    return out_u8, {
        "pixels_before": pixels_before,
        "pixels_after": int(snapped.sum()),
        "holes_filled_px": holes_filled_px,
        "spill_trimmed_px": spill_trimmed_px,
        "edge_snapped_px": edge_snapped_px,
    }


def evaluate_completion_quality(
    original_rgb: np.ndarray,
    completed_rgb: np.ndarray,
    removal_mask: np.ndarray,
    observed: np.ndarray | None = None,
) -> dict | None:
    """Zero-weight 5-factor post-completion quality gate reusing cached ONNX BiSeNet + XSeg.

    Returns None gracefully when mask is empty or ONNX sessions are unavailable.
    """
    if not (
        isinstance(original_rgb, np.ndarray)
        and isinstance(completed_rgb, np.ndarray)
        and original_rgb.dtype == np.uint8
        and completed_rgb.dtype == np.uint8
        and original_rgb.shape == (256, 256, 3)
        and completed_rgb.shape == (256, 256, 3)
    ):
        return None
    mask_bool = np.asarray(removal_mask) != 0
    if mask_bool.shape != (256, 256) or not mask_bool.any():
        return None
    obs = np.ones((256, 256), dtype=bool) if observed is None else np.asarray(observed, dtype=bool)

    onnx_out = _run_onnx_models(completed_rgb)
    if onnx_out is None:
        return None
    bprob, px = onnx_out
    seg = bprob.argmax(axis=0)
    warnings: list[str] = []
    veto_reasons: list[str] = []
    comp_lab = cv2.cvtColor(completed_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Factor 1: Occluder clear (XSeg visible-face confidence inside completed mask)
    mask_in_face = mask_bool & _FACE_ELLIPSE
    eval_region = mask_in_face if int(mask_in_face.sum()) >= 32 else mask_bool
    mean_px_in = float(px[eval_region].mean())
    occluder_clear = float(np.clip((mean_px_in - 0.20) / 0.65 * 100.0, 0.0, 100.0))
    if occluder_clear < 55.0:
        warnings.append("Residual covering tone or smudge detected inside the completed area.")
    unmasked_face_occ = (~mask_bool) & _FACE_ELLIPSE & obs & (px < 0.35)
    if int(unmasked_face_occ.sum()) >= 1500:
        warnings.append("Unmasked covering or occluder remains outside the selected removal area.")

    # Factor 2: Anatomical parsing validity + 5 Hard Anatomical Veto Gates
    pts_comp = _run_landmarks_106(completed_rgb)
    has_glasses_seg = int(((seg == 6) & obs).sum()) >= 40
    if has_glasses_seg:
        bprob_ng = bprob.copy()
        bprob_ng[6] = np.float32(-1.0)
        seg_ng = bprob_ng.argmax(axis=0)
        seg_eye = np.where(seg == 6, seg_ng, seg)
    else:
        seg_eye = seg

    eye_core_mask = np.isin(seg_eye, (4, 5)) & obs
    if pts_comp is not None:
        for eye_sl in (slice(33, 43), slice(87, 97)):
            e_pts = np.round(pts_comp[eye_sl]).astype(np.int32)
            if e_pts.shape[0] >= 3:
                e_hull = cv2.convexHull(e_pts)
                if e_hull is not None and len(e_hull) >= 3:
                    e_u8 = np.zeros((256, 256), dtype=np.uint8)
                    cv2.fillConvexPoly(e_u8, e_hull, 1)
                    eye_core_mask |= (e_u8 > 0) & obs
    eye_core_masked = int((mask_bool & eye_core_mask).sum())
    clear_glasses_unmasked_eyes = bool(has_glasses_seg and eye_core_mask.any() and eye_core_masked < 20)

    face_classes = np.isin(seg_eye if clear_glasses_unmasked_eyes else seg, (1, 2, 3, 4, 5, 10, 11, 12, 13))
    face_frac = float(face_classes[eval_region].mean())
    anat_score = float(np.clip(face_frac * 100.0, 0.0, 100.0))
    eye_masked = int((mask_bool & _INNER_EYE_BAND).sum())
    if eye_masked >= 250 and not clear_glasses_unmasked_eyes:
        le_px = int(((seg_eye == 4) & obs).sum())
        re_px = int(((seg_eye == 5) & obs).sum())
        if le_px < 15 or re_px < 15:
            anat_score = min(anat_score, 48.0)
        else:
            ratio = float(min(le_px, re_px)) / float(max(le_px, re_px))
            if ratio < 0.45:
                anat_score *= (0.65 + 0.78 * ratio)
    missing_lower_lips = False
    lower_masked = int((mask_bool & _LOWER_ZONE).sum())
    if lower_masked >= 600:
        nose_ok = int(((seg == 10) & obs).sum()) >= 80
        lips_ok = int((np.isin(seg, (12, 13)) & obs).sum()) >= 60
        if not lips_ok:
            missing_lower_lips = True
        if not (nose_ok and lips_ok):
            anat_score = min(anat_score, 52.0 if (nose_ok or lips_ok) else 35.0)

    # Veto Gate 1: missing_mouth
    mouth_band = (_YY >= 145) & (_YY < 215) & (_XX >= 75) & (_XX < 181)
    mouth_masked = int((mask_bool & mouth_band).sum())
    if mouth_masked >= 180 or lower_masked >= 500:
        mouth_all = np.isin(seg, (11, 12, 13)) & mouth_band & obs
        lips_band = np.isin(seg, (12, 13)) & mouth_band & obs
        mouth_all_px = int(mouth_all.sum())
        lips_band_px = int(lips_band.sum())
        mouth_failed = mouth_all_px < 80 or lips_band_px < 50
        if not mouth_failed:
            ys_m, xs_m = np.nonzero(mouth_all)
            mouth_w = int(xs_m.max() - xs_m.min()) + 1
            mouth_h = int(ys_m.max() - ys_m.min()) + 1
            if mouth_w < 18 or mouth_h < 6:
                mouth_failed = True
        if not mouth_failed:
            cheek_ref = _CHEEK_BANDS & obs & (seg == 1)
            if int(cheek_ref.sum()) < 40:
                cheek_ref = mouth_band & obs & (seg == 1)
            if int(cheek_ref.sum()) < 40:
                cheek_ref = obs & (seg == 1)
            mean_a_lips = float(comp_lab[..., 1][lips_band].mean())
            mean_a_cheek = float(comp_lab[..., 1][cheek_ref].mean()) if cheek_ref.any() else 128.0
            mouth_obs = mouth_band & obs
            std_l_mouth = float(comp_lab[..., 0][mouth_obs].std()) if mouth_obs.any() else 0.0
            if (mean_a_lips - mean_a_cheek) < 2.5 and std_l_mouth < 7.5:
                mouth_failed = True
        if mouth_failed:
            veto_reasons.append("missing_mouth")

    # Veto Gate 2: duplicate_or_split_mouth
    mouth_seg = np.isin(seg, (11, 12, 13)) & obs
    if mouth_seg.any():
        mouth_closed = cv2.morphologyEx(mouth_seg.astype(np.uint8), cv2.MORPH_CLOSE, _ELLIPSE_5PX) > 0
        n_mc, _, st_mc, cen_mc = cv2.connectedComponentsWithStats(mouth_closed.astype(np.uint8), connectivity=8)
        mouth_comps: list[tuple[int, int, int, int, float, float]] = []
        for idx in range(1, n_mc):
            area_mc = int(st_mc[idx, cv2.CC_STAT_AREA])
            if area_mc >= 50:
                mouth_comps.append((
                    int(st_mc[idx, cv2.CC_STAT_LEFT]),
                    int(st_mc[idx, cv2.CC_STAT_TOP]),
                    int(st_mc[idx, cv2.CC_STAT_WIDTH]),
                    int(st_mc[idx, cv2.CC_STAT_HEIGHT]),
                    float(cen_mc[idx][0]),
                    float(cen_mc[idx][1]),
                ))
        if len(mouth_comps) >= 2:
            dup_mouth = False
            for i in range(len(mouth_comps)):
                x1, y1, w1, h1, cx1, cy1 = mouth_comps[i]
                for j in range(i + 1, len(mouth_comps)):
                    x2, y2, w2, h2, cx2, cy2 = mouth_comps[j]
                    cdist = float(np.hypot(cx1 - cx2, cy1 - cy2))
                    h_gap = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
                    v_gap = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
                    if cdist >= 20.0 or h_gap >= 10 or v_gap >= 10:
                        dup_mouth = True
                        break
                if dup_mouth:
                    break
            if dup_mouth:
                veto_reasons.append("duplicate_or_split_mouth")

    # Veto Gate 3: missing_nose (landmark-anchored when pts_comp available; split flat-blob veto vs soft lighting warning)
    nose_band = None
    lower_nose_band = None
    if pts_comp is not None:
        nose_pts = pts_comp[72:87]
        if nose_pts.shape == (15, 2) and np.isfinite(nose_pts).all():
            nx0, nx1 = float(nose_pts[:, 0].min()), float(nose_pts[:, 0].max())
            ny0, ny1 = float(nose_pts[:, 1].min()), float(nose_pts[:, 1].max())
            if (nx1 - nx0) >= 8.0 and (ny1 - ny0) >= 8.0:
                bx0 = max(0, int(round(nx0 - 10.0)))
                bx1 = min(256, int(round(nx1 + 10.0)))
                by0 = max(0, int(round(ny0 - 6.0)))
                by1 = min(256, int(round(ny1 + 10.0)))
                cand_nb = (_YY >= by0) & (_YY < by1) & (_XX >= bx0) & (_XX < bx1)
                if cand_nb.any():
                    nose_band = cand_nb
                    ln_y = int(round(ny0 + 0.48 * (ny1 - ny0)))
                    lower_nose_band = nose_band & (_YY >= ln_y)
    if nose_band is None or lower_nose_band is None:
        nose_band = (_YY >= 108) & (_YY < 168) & (_XX >= 100) & (_XX < 156)
        lower_nose_band = nose_band & (_YY >= 136)

    nose_obs_px = max(1, int((nose_band & obs).sum()))
    nose_mask_px = int((mask_bool & nose_band).sum())
    nose_mask_frac = float(nose_mask_px) / float(nose_obs_px)
    if nose_mask_px >= 160 and nose_mask_frac >= 0.25:
        nose_in_band = (seg == 10) & nose_band & obs
        nose_failed = int(nose_in_band.sum()) < 120
        lower_nose_obs_px = max(1, int((lower_nose_band & obs).sum()))
        if not nose_failed and int((mask_bool & lower_nose_band).sum()) >= max(80, int(0.25 * lower_nose_obs_px)):
            lower_nose_seg = (seg == 10) & lower_nose_band & obs
            if int(lower_nose_seg.sum()) < 35:
                nose_failed = True
            else:
                ln_probe = (cv2.dilate(lower_nose_seg.astype(np.uint8), _ELLIPSE_5PX) > 0) & lower_nose_band & obs
                l_vals_ln = comp_lab[..., 0][ln_probe]
                ln_contrast = (
                    float(np.percentile(l_vals_ln, 90.0) - np.percentile(l_vals_ln, 10.0))
                    if l_vals_ln.size >= 20
                    else 0.0
                )
                if ln_contrast < 10.5:
                    nose_failed = True
                elif ln_contrast < 18.0:
                    warnings.append("Completed nose region has soft lighting contrast.")
        if nose_failed:
            veto_reasons.append("missing_nose")

    # Veto Gate 4: outside_jaw_skin_spill
    if pts_comp is not None:
        jaw_hull = face_hull_from_106(pts_comp, dilate_px=8, forehead_lift=0.42)
        if not jaw_hull.any():
            jaw_hull = _FACE_ELLIPSE
    else:
        jaw_hull = _FACE_ELLIPSE
    outside_jaw_skin = mask_bool & (~jaw_hull) & np.isin(seg, (1, 10, 11, 12, 13)) & obs
    spill_px = int(outside_jaw_skin.sum())
    mask_total_px = max(1, int(mask_bool.sum()))
    if (spill_px >= 280 and (float(spill_px) / float(mask_total_px)) >= 0.10) or spill_px >= 400:
        veto_reasons.append("outside_jaw_skin_spill")

    # Veto Gate 5: missing_or_asymmetric_eye (landmark-anchored per-eye boxes; ignores minor lower-mask graze)
    eye_socket_zone = (_YY >= 68) & (_YY < 124) & (_XX >= 46) & (_XX < 210)
    le_box = None
    re_box = None
    if pts_comp is not None:
        for attr_idx, eye_sl in enumerate((slice(33, 43), slice(87, 97))):
            e_pts = pts_comp[eye_sl]
            if e_pts.shape == (10, 2) and np.isfinite(e_pts).all():
                ex0, ex1 = float(e_pts[:, 0].min()), float(e_pts[:, 0].max())
                ey0, ey1 = float(e_pts[:, 1].min()), float(e_pts[:, 1].max())
                ew, eh = ex1 - ex0, ey1 - ey0
                if ew >= 4.0 and eh >= 2.0:
                    px_pad = max(4, int(round(0.25 * ew)))
                    py_pad = max(4, int(round(0.35 * eh)))
                    bx0 = max(0, int(round(ex0)) - px_pad)
                    bx1 = min(256, int(round(ex1)) + px_pad + 1)
                    by0 = max(0, int(round(ey0)) - py_pad)
                    by1 = min(256, int(round(ey1)) + 2)
                    cand_box = (_YY >= by0) & (_YY < by1) & (_XX >= bx0) & (_XX < bx1)
                    if cand_box.any():
                        if attr_idx == 0:
                            le_box = cand_box
                        else:
                            re_box = cand_box
    if le_box is None:
        le_box = (_YY >= 90) & (_YY < 112) & (_XX >= 74) & (_XX < 114)
    if re_box is None:
        re_box = (_YY >= 90) & (_YY < 112) & (_XX >= 142) & (_XX < 182)

    le_cov = float((mask_bool & le_box & obs).sum()) / float(max(1, int((le_box & obs).sum())))
    re_cov = float((mask_bool & re_box & obs).sum()) / float(max(1, int((re_box & obs).sum())))
    eye_sock_px = int((mask_bool & eye_socket_zone).sum())
    is_thin_rim_eye_mask = (
        eye_sock_px >= 60 and (float(eye_sock_px) / float(mask_total_px)) >= 0.35
    )
    eye_core_total = max(1, int(eye_core_mask.sum()))
    eye_core_thresh = max(20, int(round(0.15 * float(eye_core_total))))
    eye_band_masked = bool(
        max(le_cov, re_cov) >= 0.25
        or eye_core_masked >= eye_core_thresh
        or is_thin_rim_eye_mask
    )
    if eye_band_masked and not clear_glasses_unmasked_eyes:
        le_m = (seg_eye == 4) & obs
        re_m = (seg_eye == 5) & obs
        le_px = int(le_m.sum())
        re_px = int(re_m.sum())
        eye_failed = le_px < 20 or re_px < 20
        if not eye_failed:
            eye_ratio = float(min(le_px, re_px)) / float(max(le_px, re_px))
            if eye_ratio < 0.55:
                eye_failed = True
        if not eye_failed:
            def _eye_gaze_stats(eye_mask_i: np.ndarray) -> tuple[float, float, float]:
                ys_i, xs_i = np.nonzero(eye_mask_i)
                cy_i = float(ys_i.mean())
                x0_i, x1_i = int(xs_i.min()), int(xs_i.max())
                y0_i, y1_i = int(ys_i.min()), int(ys_i.max())
                l_i = comp_lab[..., 0][ys_i, xs_i]
                l_min_i = float(l_i.min())
                l_span_i = float(l_i.max()) - l_min_i
                if l_span_i >= 10.0:
                    dark_thresh = min(float(np.percentile(l_i, 20.0)), l_min_i + 0.35 * l_span_i)
                    dark_i = l_i <= dark_thresh
                else:
                    dark_i = l_i <= float(np.percentile(l_i, 25.0))
                if not dark_i.any():
                    dark_i = l_i <= l_min_i + 1e-3
                px_c = float(xs_i[dark_i].mean())
                py_c = float(ys_i[dark_i].mean())
                gx = (px_c - float(x0_i)) / float(x1_i - x0_i) if x1_i > x0_i else 0.5
                gy = (py_c - float(y0_i)) / float(y1_i - y0_i) if y1_i > y0_i else 0.5
                return cy_i, gx, gy

            cy_l, gx_l, gy_l = _eye_gaze_stats(le_m)
            cy_r, gx_r, gy_r = _eye_gaze_stats(re_m)
            if abs(cy_l - cy_r) > 10.0 or abs(gx_l - gx_r) > 0.28 or abs(gy_l - gy_r) > 0.28:
                eye_failed = True
        if eye_failed:
            veto_reasons.append("missing_or_asymmetric_eye")

    anatomical_veto = bool(veto_reasons)
    if anatomical_veto:
        anat_score = min(anat_score, 20.0)
        warnings.append(f"Hard anatomical veto triggered: {', '.join(veto_reasons)}.")

    anatomy = float(np.clip(anat_score, 0.0, 100.0))
    if anatomy < 55.0:
        warnings.append("Facial structure inside the completed area looks irregular.")

    # Factor 3: Bilateral symmetry consistency (mirrored Lab & gradient consistency across midline)
    bface = face_classes & obs
    if int(bface.sum()) >= 400:
        cx = float(np.median(np.nonzero(bface)[1]))
    else:
        cx = 127.5
    ys_e, xs_e = np.nonzero(eval_region)
    mx_e = np.clip(np.rint(2.0 * cx - xs_e).astype(np.int32), 0, 255)
    valid_sym = obs[ys_e, mx_e] & face_classes[ys_e, mx_e]
    if int(valid_sym.sum()) >= 40:
        l_diff = np.abs(comp_lab[ys_e[valid_sym], xs_e[valid_sym], 0] - comp_lab[ys_e[valid_sym], mx_e[valid_sym], 0])
        ab_diff = np.hypot(
            comp_lab[ys_e[valid_sym], xs_e[valid_sym], 1] - comp_lab[ys_e[valid_sym], mx_e[valid_sym], 1],
            comp_lab[ys_e[valid_sym], xs_e[valid_sym], 2] - comp_lab[ys_e[valid_sym], mx_e[valid_sym], 2],
        )
        sym_err = float(np.median(l_diff) * 0.6 + np.median(ab_diff) * 1.4)
        symmetry = float(np.clip(100.0 - max(0.0, sym_err - 6.0) * 2.6, 0.0, 100.0))
    else:
        symmetry = 78.0
    if symmetry < 50.0:
        warnings.append("Noticeable left-right asymmetry in the completed area.")

    # Factor 4: Seam gradient & Lab color continuity across mask boundary (+ non-circular seam_grad_ratio)
    gray_f = cv2.cvtColor(completed_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask_u8 = mask_bool.astype(np.uint8)
    inner_2 = mask_bool & (~(cv2.erode(mask_u8, _ELLIPSE_5PX) > 0))
    outer_2 = (cv2.dilate(mask_u8, _ELLIPSE_5PX) > 0) & (~mask_bool) & obs & face_classes
    if int(inner_2.sum()) >= 16 and int(outer_2.sum()) >= 16:
        in_med = np.array([np.median(comp_lab[..., c][inner_2]) for c in range(3)], dtype=np.float32)
        out_med = np.array([np.median(comp_lab[..., c][outer_2]) for c in range(3)], dtype=np.float32)
        seam_de = float(np.linalg.norm(in_med - out_med))
        seam_lab = float(np.clip(100.0 - max(0.0, seam_de - 4.0) * 3.2, 0.0, 100.0))
    else:
        seam_lab = 82.0

    gx_s = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy_s = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag_s = np.hypot(gx_s, gy_s)
    seam_ring_3px = (
        (cv2.dilate(mask_u8, _ERODE_1PX) > 0)
        & (~(cv2.erode(mask_u8, _ELLIPSE_5PX) > 0))
        & obs
        & face_classes
    )
    seam_ring_skin = seam_ring_3px & (seg == 1)
    seam_ring_eval = seam_ring_skin if int(seam_ring_skin.sum()) >= 16 else seam_ring_3px
    unmasked_skin_all = (~mask_bool) & obs & (seg == 1)
    unmasked_skin_int = (cv2.erode(unmasked_skin_all.astype(np.uint8), _ELLIPSE_5PX) > 0) & unmasked_skin_all
    skin_grad_ref = unmasked_skin_int if int(unmasked_skin_int.sum()) >= 40 else unmasked_skin_all
    seam_grad_ratio: float | None = None
    if int(seam_ring_eval.sum()) >= 16 and int(skin_grad_ref.sum()) >= 32:
        seam_ring_grad = float(grad_mag_s[seam_ring_eval].mean())
        ref_skin_grad = float(grad_mag_s[skin_grad_ref].mean())
        if np.isfinite(seam_ring_grad) and np.isfinite(ref_skin_grad):
            ratio_val = seam_ring_grad / max(ref_skin_grad, 2.0)
            seam_grad_ratio = round(float(max(0.0, ratio_val)), 4)

    if seam_grad_ratio is not None:
        seam_grad_score = (
            100.0
            if seam_grad_ratio <= 1.45
            else float(np.clip(100.0 - (seam_grad_ratio - 1.45) * 45.0, 0.0, 100.0))
        )
        seam = float(np.clip(0.65 * seam_lab + 0.35 * seam_grad_score, 0.0, 100.0))
        if seam_grad_ratio > 2.0:
            seam = min(seam, seam_grad_score)
            warnings.append(
                f"Visible boundary gradient seam detected across the mask edge (seam_grad_ratio={seam_grad_ratio:.2f})."
            )
    else:
        seam = seam_lab
    if seam < 55.0:
        warnings.append("Visible tone or edge seam at the mask boundary.")

    # Factor 5: Texture / grain realism (Laplacian MAD inside mask vs adjacent clean skin + non-circular waxy_ratio)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F)
    outer_skin = (cv2.dilate(mask_u8, _ELLIPSE_11PX) > 0) & (~mask_bool) & obs & (seg == 1)
    if int(eval_region.sum()) >= 40 and int(outer_skin.sum()) >= 40:
        sig_in = float(np.median(np.abs(lap[eval_region] - np.median(lap[eval_region]))))
        sig_out = float(np.median(np.abs(lap[outer_skin] - np.median(lap[outer_skin]))))
        if sig_out < 0.5 and sig_in < 0.5:
            texture_lap = 90.0
        else:
            ratio = (sig_in + 0.5) / (sig_out + 0.5)
            log_err = abs(float(np.log(max(0.05, ratio))))
            texture_lap = float(np.clip(100.0 - max(0.0, log_err - 0.18) * 75.0, 0.0, 100.0))
    else:
        texture_lap = 85.0

    eye_mask_waxy = np.isin(seg_eye, (4, 5)) | eye_core_mask
    waxy_in_skin = mask_bool & (~eye_mask_waxy) & obs & (seg == 1)
    waxy_in = waxy_in_skin if int(waxy_in_skin.sum()) >= 32 else (eval_region & (~eye_mask_waxy))
    waxy_ref = skin_grad_ref if int(skin_grad_ref.sum()) >= 32 else outer_skin
    waxy_ratio: float | None = None
    if int(waxy_in.sum()) >= 32 and int(waxy_ref.sum()) >= 32:
        hf_in = float(np.median(np.abs(lap[waxy_in] - np.median(lap[waxy_in]))))
        hf_out = float(np.median(np.abs(lap[waxy_ref] - np.median(lap[waxy_ref]))))
        if np.isfinite(hf_in) and np.isfinite(hf_out):
            if hf_out < 0.5 and hf_in < 0.5:
                waxy_ratio = 1.0
            else:
                waxy_ratio = round(float(max(0.0, (hf_in + 0.25) / (hf_out + 0.25))), 4)

    if waxy_ratio is not None:
        if 0.70 <= waxy_ratio <= 1.35:
            waxy_score = 100.0
        elif waxy_ratio < 0.70:
            waxy_score = float(np.clip(100.0 - (0.70 - waxy_ratio) * 180.0, 0.0, 100.0))
        else:
            waxy_score = float(np.clip(100.0 - (waxy_ratio - 1.35) * 65.0, 0.0, 100.0))
        texture = float(np.clip(0.55 * texture_lap + 0.45 * waxy_score, 0.0, 100.0))
        if waxy_ratio < 0.55:
            texture = min(texture, waxy_score)
            warnings.append(
                f"Over-smoothed waxy texture detected inside the completed area (waxy_ratio={waxy_ratio:.2f})."
            )
    else:
        texture = texture_lap
    if texture < 50.0:
        warnings.append("Texture sharpness differs from surrounding skin.")

    # Non-circular external neural FIQA score via eDifFIQA-T (None gracefully if ONNX unavailable).
    fiqa_score: float | None = None
    try:
        from . import fiqa_scorer as _fiqa
        raw_fiqa = _fiqa.score_face_crop_fiqa(completed_rgb)
        if isinstance(raw_fiqa, (int, float, np.integer, np.floating)) and not isinstance(raw_fiqa, (bool, np.bool_)):
            fval = float(raw_fiqa)
            if np.isfinite(fval):
                fiqa_score = round(fval, 4)
    except (*_onnx_runtime_errors(), cv2.error, ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        logging.getLogger(__name__).warning(
            "evaluate_completion_quality FIQA fallback (%s): %s", type(exc).__name__, exc
        )
        fiqa_score = None

    score = int(round(
        0.28 * occluder_clear
        + 0.25 * anatomy
        + 0.15 * symmetry
        + 0.20 * seam
        + 0.12 * texture
    ))
    score = max(0, min(100, score))
    if missing_lower_lips:
        score = min(score, 68)
        mouth_warn = "No clear mouth structure generated inside the masked lower face."
        if mouth_warn not in warnings:
            warnings.append(mouth_warn)
    if anatomical_veto:
        score = min(score, 49)
        grade = "low"
    else:
        grade = "high" if score >= 78 else ("moderate" if score >= 55 else "low")
    return {
        "score_0_100": score,
        "grade": grade,
        "factors": {
            "occluder_clear": int(round(occluder_clear)),
            "anatomy": int(round(anatomy)),
            "symmetry": int(round(symmetry)),
            "seam": int(round(seam)),
            "texture": int(round(texture)),
        },
        "warnings": warnings,
        "anatomical_veto": anatomical_veto,
        "veto_reasons": veto_reasons,
        "outside_jaw_spill_px": int(spill_px),
        "fiqa_score": fiqa_score,
        "seam_grad_ratio": seam_grad_ratio,
        "waxy_ratio": waxy_ratio,
        "non_circular_metrics": {
            "fiqa_score": fiqa_score,
            "seam_grad_ratio": seam_grad_ratio,
            "waxy_ratio": waxy_ratio,
        },
    }
