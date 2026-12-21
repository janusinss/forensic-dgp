"""Zero-training post-restoration CIE LAB skin-tone anchoring and monochrome guard for R1.

Prevents FFHQ codebook prior drift from lightening, yellowing, or desaturating warm/morena
skin tones (or colorizing monochrome CCTV) while leaving high-frequency facial detail intact.
"""
from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

_LOG = logging.getLogger(__name__)


_BASE_BISENET_ERRORS: tuple[type[BaseException], ...] = (
    ImportError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    IndexError,
)


def _bisenet_runtime_errors() -> tuple[type[BaseException], ...]:
    """Collect bounded fallback exceptions including cv2.error and ORT pybind11 errors."""
    errors: list[type[BaseException]] = list(_BASE_BISENET_ERRORS)
    cv2_err = getattr(cv2, "error", None)
    if isinstance(cv2_err, type) and issubclass(cv2_err, Exception) and cv2_err not in errors:
        errors.append(cv2_err)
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
    except (ImportError, AttributeError):
        pass
    return tuple(errors)


def _query_bisenet_skin_mask(reference_u8: np.ndarray) -> np.ndarray | None:
    """Lazily query BiSeNet semantic skin mask (seg == 1 & bprob[1] >= 0.45) with bounded fallback."""
    h, w = reference_u8.shape[:2]
    fallback_errors = _bisenet_runtime_errors()
    try:
        from . import automatic_covering

        rgb_256 = (
            reference_u8
            if (h, w) == (256, 256)
            else cv2.resize(reference_u8, (256, 256), interpolation=cv2.INTER_AREA)
        )
        res = automatic_covering._run_onnx_models(rgb_256)
        if res is None or not isinstance(res, tuple) or len(res) < 1:
            return None
        bprob = res[0]
        if not (isinstance(bprob, np.ndarray) and bprob.shape == (19, 256, 256)):
            return None
        bprob_clean = np.nan_to_num(bprob.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        seg = np.argmax(bprob_clean, axis=0)
        skin_256 = (seg == 1) & (bprob_clean[1] >= np.float32(0.45))
        if (h, w) != (256, 256):
            return cv2.resize(skin_256.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return skin_256
    except fallback_errors as exc:
        _LOG.warning("BiSeNet skin anchor fallback (%s): %s", type(exc).__name__, exc)
        return None


def _normalize_bool_mask(mask: np.ndarray | None, shape_hw: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        return None
    h, w = shape_hw
    if arr.shape[:2] != (h, w):
        arr = cv2.resize(arr.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return arr > 0


def _static_center_box_mask(shape_hw: tuple[int, int]) -> np.ndarray:
    """Legacy [0.18..0.86, 0.16..0.84] static center face box fallback."""
    h, w = shape_hw
    box = np.zeros((h, w), dtype=bool)
    box[int(h * 0.18) : int(h * 0.86), int(w * 0.16) : int(w * 0.84)] = True
    return box


def _skin_weight_map(reference_u8: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return binary YCrCb skin mask and smoothly blurred float32 weight in [0, 1]."""
    ycrcb = cv2.cvtColor(reference_u8, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[..., 0]
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]
    skin_bool = (
        observed
        & (y >= 28)
        & (y <= 245)
        & (cr >= 130)
        & (cr <= 178)
        & (cb >= 74)
        & (cb <= 130)
    )
    skin_w = cv2.GaussianBlur(skin_bool.astype(np.float32), (0, 0), sigmaX=4.0, sigmaY=4.0)
    return skin_bool, np.clip(skin_w, 0.0, 1.0)


def _mean_lab_delta_ab(lab_a: np.ndarray, lab_b: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    da = lab_a[..., 1][mask] - lab_b[..., 1][mask]
    db = lab_a[..., 2][mask] - lab_b[..., 2][mask]
    return float(np.sqrt(da * da + db * db).mean())


def preserve_r1_color_and_skin(
    restored_f32: np.ndarray,
    reference_u8: np.ndarray,
    observed: np.ndarray,
    *,
    skip_skin_anchor: bool = False,
    skin_mask: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Anchor low-frequency (a*, b*) chrominance and enforce monochrome CCTV neutrality.

    Parameters
    ----------
    restored_f32:
        Restored RGB256 float32 image in [0, 1].
    reference_u8:
        256x256 uint8 RGB reference canvas (the Step-2 conditioned input ``prepared``).
    observed:
        256x256 boolean support mask (True inside crop, False on neutral-128 padding).
    skip_skin_anchor:
        When True, skip low-frequency LAB skin anchoring (monochrome guard still applies).
    skin_mask:
        Optional pre-computed boolean/uint8 facial skin mask (e.g. BiSeNet class 1).
    exclude_mask:
        Optional boolean/uint8 occluder exclusion mask (True on masks/scarves/hands).
    """
    out = np.clip(restored_f32.astype(np.float32, copy=True), 0.0, 1.0)
    if not observed.any():
        return out, {"applied": False, "monochrome_guarded": False}

    shape_hw = observed.shape[:2]
    excl_bool = _normalize_bool_mask(exclude_mask, shape_hw)
    if excl_bool is not None:
        valid_obs = observed & (~excl_bool)
        if int(valid_obs.sum()) < 256:
            valid_obs = observed
    else:
        valid_obs = observed

    # 1. Monochrome CCTV guard: prevent false colorization on grayscale inputs.
    ref_obs = reference_u8[valid_obs].astype(np.float32)
    mean_spread = float((ref_obs.max(axis=1) - ref_obs.min(axis=1)).mean())
    if mean_spread <= 4.0:
        gen_lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        # True float32 CIE LAB: a*, b* centered at 0.0.
        gen_lab[..., 1] *= np.float32(0.15)
        gen_lab[..., 2] *= np.float32(0.15)
        guarded = np.clip(cv2.cvtColor(gen_lab, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)
        guarded[~observed] = reference_u8[~observed].astype(np.float32) / np.float32(255.0)
        return guarded, {
            "applied": True,
            "monochrome_guarded": True,
            "input_channel_spread": round(mean_spread, 3),
        }

    if skip_skin_anchor:
        return out, {"applied": False, "monochrome_guarded": False, "skipped": True}

    # 2. Low-frequency CIE LAB (a*, b*) chrominance anchoring anchored strictly on unmasked skin.
    ref_f32 = reference_u8.astype(np.float32) / np.float32(255.0)
    ref_lab = cv2.cvtColor(ref_f32, cv2.COLOR_RGB2LAB)
    gen_lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)

    bisenet_skin = _normalize_bool_mask(skin_mask, shape_hw)
    if bisenet_skin is None:
        bisenet_skin = _query_bisenet_skin_mask(reference_u8)

    if bisenet_skin is not None:
        anchor_candidate = bisenet_skin & valid_obs
    else:
        anchor_candidate = None

    if anchor_candidate is not None and int(anchor_candidate.sum()) >= 256:
        anchor_mask = anchor_candidate
        anchor_source = "bisenet_skin"
        skin_w = np.clip(
            cv2.GaussianBlur(anchor_mask.astype(np.float32), (0, 0), sigmaX=4.0, sigmaY=4.0),
            0.0,
            1.0,
        )
    else:
        _LOG.warning(
            "Skin tone anchor falling back to static_box_fallback (bisenet_pixels=%d)",
            0 if anchor_candidate is None else int(anchor_candidate.sum()),
        )
        static_box = _static_center_box_mask(shape_hw) & valid_obs
        ycrcb_skin, ycrcb_w = _skin_weight_map(reference_u8, valid_obs)
        boxed_skin = ycrcb_skin & static_box
        if int(boxed_skin.sum()) >= 64:
            anchor_mask = boxed_skin
            skin_w = np.clip(
                cv2.GaussianBlur(anchor_mask.astype(np.float32), (0, 0), sigmaX=4.0, sigmaY=4.0),
                0.0,
                1.0,
            )
        elif int(ycrcb_skin.sum()) >= 64:
            anchor_mask = ycrcb_skin
            skin_w = ycrcb_w
        elif int(static_box.sum()) >= 64:
            anchor_mask = static_box
            skin_w = np.clip(
                cv2.GaussianBlur(anchor_mask.astype(np.float32), (0, 0), sigmaX=4.0, sigmaY=4.0),
                0.0,
                1.0,
            )
        else:
            anchor_mask = valid_obs
            skin_w = valid_obs.astype(np.float32)
        anchor_source = "static_box_fallback"

    skin_anchor_pixels = int(anchor_mask.sum())
    metric_mask = anchor_mask if skin_anchor_pixels >= 64 else valid_obs
    before_de_ab = _mean_lab_delta_ab(gen_lab, ref_lab, metric_mask)

    # Compute low-frequency chrominance delta strictly from unmasked skin anchor (zero occluder bleed).
    anchor_f = anchor_mask.astype(np.float32)
    anchor_den = cv2.GaussianBlur(anchor_f, (0, 0), sigmaX=11.0, sigmaY=11.0)
    safe_den = np.maximum(np.float32(1e-4), anchor_den)
    diff_a = (ref_lab[..., 1] - gen_lab[..., 1]) * anchor_f
    diff_b = (ref_lab[..., 2] - gen_lab[..., 2]) * anchor_f
    raw_low_da = cv2.GaussianBlur(diff_a, (0, 0), sigmaX=11.0, sigmaY=11.0) / safe_den
    raw_low_db = cv2.GaussianBlur(diff_b, (0, 0), sigmaX=11.0, sigmaY=11.0) / safe_den
    support_w = np.clip(anchor_den / np.float32(0.08), np.float32(0.0), np.float32(1.0))
    low_da = np.clip(raw_low_da * support_w, -10.0, 10.0)
    low_db = np.clip(raw_low_db * support_w, -10.0, 10.0)

    # Strong anchor on verified skin (0.75) and light non-skin beta (0.10) to avoid dragging hair/bg cast.
    valid_f = valid_obs.astype(np.float32)
    beta = (np.float32(0.10) + np.float32(0.65) * skin_w) * valid_f
    out_lab = gen_lab.copy()
    out_lab[..., 1] = np.clip(gen_lab[..., 1] + beta * low_da, -127.0, 127.0)
    out_lab[..., 2] = np.clip(gen_lab[..., 2] + beta * low_db, -127.0, 127.0)

    anchored = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)
    anchored[~observed] = reference_u8[~observed].astype(np.float32) / np.float32(255.0)
    after_lab = cv2.cvtColor(anchored, cv2.COLOR_RGB2LAB)
    after_de_ab = _mean_lab_delta_ab(after_lab, ref_lab, metric_mask)

    return anchored, {
        "applied": True,
        "monochrome_guarded": False,
        "anchor_source": anchor_source,
        "skin_anchor_pixels": skin_anchor_pixels,
        "skin_pixels": skin_anchor_pixels,
        "delta_e_ab_before": round(before_de_ab, 3),
        "delta_e_ab_after": round(after_de_ab, 3),
    }
