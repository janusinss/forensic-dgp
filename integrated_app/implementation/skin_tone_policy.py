"""Zero-training post-restoration CIE LAB skin-tone anchoring and monochrome guard for R1.

Prevents FFHQ codebook prior drift from lightening, yellowing, or desaturating warm/morena
skin tones (or colorizing monochrome CCTV) while leaving high-frequency facial detail intact.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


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
    """
    out = np.clip(restored_f32.astype(np.float32, copy=True), 0.0, 1.0)
    if not observed.any():
        return out, {"applied": False, "monochrome_guarded": False}

    # 1. Monochrome CCTV guard: prevent false colorization on grayscale inputs.
    ref_obs = reference_u8[observed].astype(np.float32)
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

    # 2. Low-frequency CIE LAB (a*, b*) chrominance anchoring weighted toward skin regions.
    ref_f32 = reference_u8.astype(np.float32) / np.float32(255.0)
    ref_lab = cv2.cvtColor(ref_f32, cv2.COLOR_RGB2LAB)
    gen_lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)

    skin_bool, skin_w = _skin_weight_map(reference_u8, observed)
    metric_mask = skin_bool if int(skin_bool.sum()) >= 64 else observed
    before_de_ab = _mean_lab_delta_ab(gen_lab, ref_lab, metric_mask)

    obs_f = observed.astype(np.float32)
    obs_den = np.maximum(np.float32(1e-4), cv2.GaussianBlur(obs_f, (0, 0), sigmaX=11.0, sigmaY=11.0))
    diff_a = (ref_lab[..., 1] - gen_lab[..., 1]) * obs_f
    diff_b = (ref_lab[..., 2] - gen_lab[..., 2]) * obs_f
    low_da = np.clip(cv2.GaussianBlur(diff_a, (0, 0), sigmaX=11.0, sigmaY=11.0) / obs_den, -10.0, 10.0)
    low_db = np.clip(cv2.GaussianBlur(diff_b, (0, 0), sigmaX=11.0, sigmaY=11.0) / obs_den, -10.0, 10.0)

    # Stronger anchor on skin (0.75) than non-skin hair/background (0.45) to preserve
    # natural undertone while keeping restored eyes/lips crisp.
    beta = (np.float32(0.45) + np.float32(0.30) * skin_w) * obs_f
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
        "skin_pixels": int(skin_bool.sum()),
        "delta_e_ab_before": round(before_de_ab, 3),
        "delta_e_ab_after": round(after_de_ab, 3),
    }
