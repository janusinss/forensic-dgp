#!/usr/bin/env python3
"""End-to-End 100-Case x 4-Path Audit Runner for Forensic DGP (Stage 1 Auto + Stage 2A/2B).

Exercises the live production code in ``integrated_app/implementation/`` with CUDA FP32
acceleration for the heavy neural backbones (``PreConditionedCodeFormerV34`` and
``codeformer_completion_r2.pth``) so every Phase 4 fix takes effect automatically.

4 Pipeline Paths per case:
  - ``s1_auto_only`` (Path A): ``Stage1(degraded)``
  - ``s2_raw_only``  (Path B): ``Stage2(degraded)``
  - ``s1_then_s2``   (Path C): ``Stage2(Path A output)``
  - ``s2_then_s1``   (Path D): ``Stage1(Path B output)``

All pinned model weights are SHA-256 verified fail-closed at startup.
"""
from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
INTEGRATED_APP_ROOT = REPO_ROOT / "integrated_app"

# Pinned SHA-256 digests (fail-closed at startup)
PINNED_SHA256: Dict[str, str] = {
    "v34_precond_modules.npz": "1b8267cdeb1da7f4ee86dbf84a43f645981c643896a8db5c85303ed648586a55",
    "codeformer.pth": "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
    "codeformer_completion_r2.pth": "ed9f92baf06a73090343ad00cdc23b8493c9dde738a90cde9bdb650e69fee07c",
    "covering_detector_segmenter_v1.pth": "8c522e6abfac29502dac091c534b1dd51115367174da72c381accd4cfadb8f28",
    "ediffiqa_tiny_jun2024.onnx": "9426c899cc0f01665240cb7d9e7f98e18e24e456c178326c771a43da289bfc6a",
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
}
OPTIONAL_PINNED_SHA256: Dict[str, str] = {
    "dgp_epoch_5.pth": "ae314c965daccd9cf003fadad9139ffc1d65f98b12e3fba6f0bc105a88ac1e4e",
}

PIPELINE_PATHS: Tuple[str, ...] = (
    "s1_auto_only",
    "s2_raw_only",
    "s1_then_s2",
    "s2_then_s1",
)

EXPECTED_REGIMES_DEFAULT_ORDER: Tuple[str, ...] = (
    "fine_pixelation",
    "medium_pixelation",
    "coarse_pixelation",
    "compound_jpeg_mosaic",
    "lowlight_noise",
    "motion_blur",
    "heavy_codec",
    "joint_lowlight_blur_codec",
    "glare_or_scanlines",
    "clean_control",
)

_ROUND_LABEL_RE = re.compile(r"^[a-z0-9_-]{1,24}$")


# ---------------------------------------------------------------------------
# Path & Hashing Helpers
# ---------------------------------------------------------------------------


def _ensure_paths() -> None:
    """Ensure repo root and integrated_app are importable without shadowing relative packages."""
    for p in (str(REPO_ROOT), str(INTEGRATED_APP_ROOT)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_weights(
    repo_root: Path = REPO_ROOT,
    checkpoints_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Fail-closed SHA-256 verification of all 5 required pinned weights (+ dgp_epoch_5.pth if present)."""
    required_paths: Dict[str, Path] = {
        "v34_precond_modules.npz": repo_root / "integrated_app" / "models" / "implementation" / "v34_precond_modules.npz",
        "codeformer.pth": repo_root / "integrated_app" / "models" / "implementation" / "codeformer.pth",
        "codeformer_completion_r2.pth": repo_root / "integrated_app" / "models" / "completion" / "codeformer_completion_r2.pth",
        "covering_detector_segmenter_v1.pth": repo_root / "integrated_app" / "models" / "completion" / "covering_detector_segmenter_v1.pth",
        "ediffiqa_tiny_jun2024.onnx": repo_root / "integrated_app" / "models" / "detection" / "ediffiqa_tiny_jun2024.onnx",
        "face_detection_yunet_2023mar.onnx": repo_root / "integrated_app" / "implementation" / "assets" / "face_detection_yunet_2023mar.onnx",
    }
    report: Dict[str, Dict[str, Any]] = {}
    for name, expected in PINNED_SHA256.items():
        fp = required_paths[name]
        if not fp.exists() and not fp.is_symlink():
            raise FileNotFoundError(f"Missing required pinned weight '{name}': {fp}")
        if name == "ediffiqa_tiny_jun2024.onnx" and fp.is_symlink():
            raise ValueError(
                f"ediffiqa_tiny_jun2024.onnx must be an ordinary regular file (not a symlink): {fp}"
            )
        if not fp.is_file():
            raise FileNotFoundError(f"Pinned weight '{name}' is not a regular file: {fp}")
        actual = sha256_file(fp)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for '{name}' ({fp}): expected {expected}, got {actual}"
            )
        report[name] = {
            "path": str(fp),
            "bytes": int(fp.stat().st_size),
            "sha256": actual,
            "expected": expected,
            "verified": True,
            "is_symlink": bool(fp.is_symlink()),
        }

    ckpt_dir = checkpoints_dir or (repo_root / "checkpoints")
    for name, expected in OPTIONAL_PINNED_SHA256.items():
        candidates = [ckpt_dir / name, repo_root / "weights" / name]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            report[name] = {
                "path": str(candidates[0]),
                "present": False,
                "expected": expected,
                "verified": None,
            }
            continue
        actual = sha256_file(found)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for optional pinned weight '{name}' ({found}): "
                f"expected {expected}, got {actual}"
            )
        report[name] = {
            "path": str(found),
            "present": True,
            "bytes": int(found.stat().st_size),
            "sha256": actual,
            "expected": expected,
            "verified": True,
        }
    return report


def _log_progress(message: str, progress_log: Optional[Path] = None) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    if progress_log is not None:
        progress_log.parent.mkdir(parents=True, exist_ok=True)
        with progress_log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _decode_data_url(data_url: str) -> bytes:
    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("Invalid data URL payload.")
    _, b64 = data_url.split(",", 1)
    return base64.b64decode(b64)


def _read_rgb256(path: Path) -> Any:
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if rgb.shape != (256, 256, 3):
        raise ValueError(f"Expected (256, 256, 3) RGB image at {path}, got {rgb.shape}")
    return rgb


def _encode_png_bytes(rgb_u8: Any) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _decode_png_rgb256(data: bytes) -> Any:
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.shape != (256, 256, 3):
        raise ValueError(f"Expected (256, 256, 3) decoded PNG, got {arr.shape}")
    return arr


def _save_png_rgb(path: Path, rgb_u8: Any) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8, mode="RGB").save(path, format="PNG")


def _save_png_mask(path: Path, mask_u8: Any) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_u8, mode="L").save(path, format="PNG")


def _mean_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(sum(clean) / len(clean)), 6) if clean else None


def _max_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(max(clean)), 6) if clean else None


def _safe_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


# ---------------------------------------------------------------------------
# Pure Metric & Ratchet Gate Helpers (zero heavy ML imports)
# ---------------------------------------------------------------------------


def compute_pixel_metrics(ref_rgb_u8: Any, del_rgb_u8: Any) -> Dict[str, Any]:
    """Compute MAE, MSE, PSNR (dB), and exact 7x7 box-filter SSIM on uint8 RGB images."""
    import cv2
    import numpy as np

    a = np.asarray(ref_rgb_u8, dtype=np.uint8).astype(np.float64) / 255.0
    b = np.asarray(del_rgb_u8, dtype=np.uint8).astype(np.float64) / 255.0
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"Expected matching (H,W,3) RGB arrays, got {a.shape} vs {b.shape}")
    err = a - b
    mae = float(np.abs(err).mean())
    mse = float(np.mean(err * err))

    def _box7(x: Any) -> Any:
        return cv2.boxFilter(x, -1, (7, 7), normalize=True)[3:-3, 3:-3]

    mu_a = _box7(a)
    mu_b = _box7(b)
    var_a = np.maximum(0.0, _box7(a * a) - mu_a * mu_a)
    var_b = np.maximum(0.0, _box7(b * b) - mu_b * mu_b)
    cov = _box7(a * b) - mu_a * mu_b
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / (
        (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    )
    return {
        "mae": round(mae, 6),
        "mae_255": round(mae * 255.0, 4),
        "mse": round(mse, 8),
        "psnr_db": round(float(-10.0 * math.log10(mse)), 4) if mse > 0.0 else None,
        "psnr_infinite": bool(mse == 0.0),
        "ssim7": round(float(ssim.mean()), 6),
    }


def compute_outside_mask_metrics(ref_rgb_u8: Any, out_rgb_u8: Any, mask_u8: Any) -> Dict[str, Any]:
    """Compute exact outside-mask byte-change count, MAE, and SSIM7."""
    import cv2
    import numpy as np

    ref = np.asarray(ref_rgb_u8, dtype=np.uint8)
    out = np.asarray(out_rgb_u8, dtype=np.uint8)
    m = np.asarray(mask_u8, dtype=np.uint8)
    if ref.shape != out.shape or ref.ndim != 3 or ref.shape[2] != 3:
        raise ValueError(f"Expected matching (H,W,3) RGB arrays, got {ref.shape} vs {out.shape}")
    if m.shape != ref.shape[:2]:
        raise ValueError(f"Expected mask shape {ref.shape[:2]}, got {m.shape}")

    outside = m == 0
    if not bool(outside.any()):
        return {
            "outside_mask_pixels": 0,
            "outside_mask_changed_bytes": 0,
            "outside_mask_mae": 0.0,
            "outside_mask_ssim7": 1.0,
        }

    changed_bytes = int(np.sum(ref[outside] != out[outside]))
    a = ref.astype(np.float64) / 255.0
    b = out.astype(np.float64) / 255.0
    out_mae = float(np.abs(a[outside] - b[outside]).mean())

    def _box7(x: Any) -> Any:
        return cv2.boxFilter(x, -1, (7, 7), normalize=True)[3:-3, 3:-3]

    mu_a = _box7(a)
    mu_b = _box7(b)
    var_a = np.maximum(0.0, _box7(a * a) - mu_a * mu_a)
    var_b = np.maximum(0.0, _box7(b * b) - mu_b * mu_b)
    cov = _box7(a * b) - mu_a * mu_b
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / (
        (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    )
    out_crop = outside[3:-3, 3:-3]
    out_ssim = float(ssim_map[out_crop].mean()) if bool(out_crop.any()) else 1.0

    return {
        "outside_mask_pixels": int(outside.sum()),
        "outside_mask_changed_bytes": changed_bytes,
        "outside_mask_mae": round(out_mae, 6),
        "outside_mask_ssim7": round(out_ssim, 6),
    }


def compute_seam_discontinuity(out_rgb_u8: Any, mask_u8: Any, ring_px: int = 2) -> float:
    """Measure mean L1 RGB boundary jump (in [0, 255]) between 2px inner ring and 2px outer ring.

    For every pixel in the ``ring_px`` inner band of ``mask_u8 > 0``, compares its RGB vector
    against the nearest pixel in the ``ring_px`` outer band (``mask_u8 == 0``). Returns ``0.0``
    when the mask is empty or covers the entire canvas.
    """
    import cv2
    import numpy as np

    if ring_px < 1:
        raise ValueError("ring_px must be >= 1")
    img = np.asarray(out_rgb_u8, dtype=np.float32)
    m = np.asarray(mask_u8, dtype=np.uint8) > 0
    if img.ndim != 3 or img.shape[2] != 3 or m.shape != img.shape[:2]:
        raise ValueError(f"Expected RGB image (H,W,3) and mask (H,W), got {img.shape} and {m.shape}")
    if not bool(m.any()) or bool(m.all()):
        return 0.0

    k_size = 2 * int(ring_px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    m_u8 = m.astype(np.uint8)
    eroded = cv2.erode(m_u8, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    dilated = cv2.dilate(m_u8, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0

    inner_ring = m & ~eroded
    outer_ring = dilated & ~m
    if not bool(inner_ring.any()) or not bool(outer_ring.any()):
        return 0.0

    # Pure NumPy/scipy nearest-outer lookup with OpenCV fallback if scipy unavailable.
    try:
        from scipy.ndimage import distance_transform_edt

        _, nearest_idx = distance_transform_edt(~outer_ring, return_indices=True)
        iy, ix = np.nonzero(inner_ring)
        oy = nearest_idx[0, iy, ix]
        ox = nearest_idx[1, iy, ix]
        l1_jump = np.abs(img[iy, ix] - img[oy, ox]).mean(axis=1)
        val = float(l1_jump.mean())
    except ImportError:
        inner_mean = img[inner_ring].mean(axis=0)
        outer_mean = img[outer_ring].mean(axis=0)
        val = float(np.abs(inner_mean - outer_mean).mean())

    return round(val, 6) if math.isfinite(val) else 0.0


def is_catastrophic_id_flip(
    cos_in: Optional[float],
    cos_out: Optional[float],
) -> Tuple[bool, List[str]]:
    """Flag catastrophic identity flip on an unmasked face.

    Triggers when either:
      - ``abs_flip``: ``cos_out < 0.25 and cos_in >= 0.45``
      - ``rel_drop``: ``(cos_out - cos_in) < -0.15``
    """
    if cos_in is None or cos_out is None:
        return False, []
    ci, co = float(cos_in), float(cos_out)
    if not (math.isfinite(ci) and math.isfinite(co)):
        return False, []
    reasons: List[str] = []
    if co < 0.25 and ci >= 0.45:
        reasons.append("abs_flip")
    if (co - ci) < -0.15:
        reasons.append("rel_drop")
    return bool(reasons), reasons


def compute_confusion_matrix_metrics(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute Stage 2A mask-detection confusion matrix, precision/recall/F1, and visibility rates."""
    tp = fn = fp = tn = 0
    vis_rej_masked = 0
    vis_rej_unmasked = 0
    n_masked = 0
    n_unmasked = 0
    mask_areas_pct: List[float] = []
    face_occ_pcts: List[float] = []
    review_flags: List[bool] = []

    for r in records:
        gt_masked = bool(r.get("is_masked", False))
        pred_masked = int(r.get("auto_detected_pixels", 0)) > 0
        vis_rej = bool(r.get("visibility_rejected", False))
        if gt_masked:
            n_masked += 1
            if vis_rej:
                vis_rej_masked += 1
            if pred_masked:
                tp += 1
            else:
                fn += 1
        else:
            n_unmasked += 1
            if vis_rej:
                vis_rej_unmasked += 1
            if pred_masked:
                fp += 1
            else:
                tn += 1
        area_pct = _safe_float(r.get("mask_area_pct"))
        if area_pct is not None:
            mask_areas_pct.append(area_pct)
        occ_pct = _safe_float(r.get("face_roi_occlusion_pct"))
        if occ_pct is not None:
            face_occ_pcts.append(occ_pct)
        review_flags.append(bool(r.get("mask_review_required", False)))

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    return {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "n_masked": n_masked,
        "n_unmasked": n_unmasked,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "visibility_refusal_rate_masked": round(vis_rej_masked / n_masked, 6) if n_masked > 0 else None,
        "visibility_refusal_rate_unmasked": round(vis_rej_unmasked / n_unmasked, 6) if n_unmasked > 0 else None,
        "mean_mask_area_pct": _mean_opt(mask_areas_pct),
        "mean_face_roi_occlusion_pct": _mean_opt(face_occ_pcts),
        "mask_review_required_all_true": bool(review_flags) and all(review_flags),
    }


def evaluate_ratchet_gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> Dict[str, Any]:
    """Monotonic ratchet gate comparing candidate round summary vs baseline round summary.

    Accepts ONLY when zero hard regressions occur AND at least one tracked quality metric
    strictly improves.
    """
    reasons: List[str] = []
    checks: Dict[str, bool] = {}

    def _get(obj: Mapping[str, Any], key: str) -> Optional[float]:
        return _safe_float(obj.get(key))

    # Hard safety & non-regression invariants (anchor 0.00000 MAE on v34_is_clean_control_probe=True when available)
    if "clean_control_v34_probe_true_mae" in candidate or "clean_control_v34_probe_true_mae" in baseline:
        b_cc_mae = _get(baseline, "clean_control_v34_probe_true_mae")
        c_cc_mae = _get(candidate, "clean_control_v34_probe_true_mae")
        cc_field = "clean_control_v34_probe_true_mae"
    else:
        b_cc_mae = _get(baseline, "clean_control_mae")
        c_cc_mae = _get(candidate, "clean_control_mae")
        cc_field = "clean_control_mae"
    cc_ok = (c_cc_mae is not None and c_cc_mae == 0.0) if b_cc_mae == 0.0 else (
        c_cc_mae is not None and (b_cc_mae is None or c_cc_mae <= b_cc_mae + 1e-9)
    )
    checks["clean_control_mae_non_regressed"] = cc_ok
    if not cc_ok:
        reasons.append(f"{cc_field} regressed: {b_cc_mae} -> {c_cc_mae}")

    c_outside_max = _get(candidate, "outside_mask_changed_bytes_max")
    outside_ok = c_outside_max is not None and c_outside_max == 0.0
    checks["outside_mask_bit_exact"] = outside_ok
    if not outside_ok:
        reasons.append(f"outside_mask_changed_bytes_max != 0: {c_outside_max}")

    review_ok = bool(candidate.get("mask_review_required_all_true", False))
    checks["mask_review_required_all_true"] = review_ok
    if not review_ok:
        reasons.append("mask_review_required_all_true is False")

    b_flips = _get(baseline, "catastrophic_id_flips")
    c_flips = _get(candidate, "catastrophic_id_flips")
    flips_ok = c_flips is not None and (b_flips is None or c_flips <= b_flips)
    checks["catastrophic_id_flips_non_regressed"] = flips_ok
    if not flips_ok:
        reasons.append(f"catastrophic_id_flips increased: {b_flips} -> {c_flips}")

    b_f1 = _get(baseline, "f1")
    c_f1 = _get(candidate, "f1")
    f1_ok = c_f1 is not None and (b_f1 is None or c_f1 >= b_f1 - 1e-9)
    checks["stage2a_f1_non_regressed"] = f1_ok
    if not f1_ok:
        reasons.append(f"stage2a f1 dropped: {b_f1} -> {c_f1}")

    b_arc = _get(baseline, "unmasked_arcface_cos")
    c_arc = _get(candidate, "unmasked_arcface_cos")
    arc_ok = (b_arc is None) or (c_arc is not None and c_arc >= b_arc - 0.005)
    checks["unmasked_arcface_non_regressed"] = arc_ok
    if not arc_ok:
        reasons.append(f"unmasked_arcface_cos dropped: {b_arc} -> {c_arc}")

    b_fiqa_u = _get(baseline, "unmasked_fiqa")
    c_fiqa_u = _get(candidate, "unmasked_fiqa")
    fiqa_u_ok = (b_fiqa_u is None) or (c_fiqa_u is not None and c_fiqa_u >= b_fiqa_u - 0.005)
    checks["unmasked_fiqa_non_regressed"] = fiqa_u_ok
    if not fiqa_u_ok:
        reasons.append(f"unmasked_fiqa dropped: {b_fiqa_u} -> {c_fiqa_u}")

    b_seam_m = _get(baseline, "masked_seam_discontinuity")
    c_seam_m = _get(candidate, "masked_seam_discontinuity")
    seam_m_ok = (b_seam_m is None) or (c_seam_m is not None and c_seam_m <= b_seam_m + 0.50)
    checks["masked_seam_non_regressed"] = seam_m_ok
    if not seam_m_ok:
        reasons.append(f"masked_seam_discontinuity increased: {b_seam_m} -> {c_seam_m}")

    b_arc_m = _get(baseline, "masked_arcface_cos")
    c_arc_m = _get(candidate, "masked_arcface_cos")
    arc_m_ok = (b_arc_m is None) or (c_arc_m is not None and c_arc_m >= b_arc_m - 0.005)
    checks["masked_arcface_non_regressed"] = arc_m_ok
    if not arc_m_ok:
        reasons.append(f"masked_arcface_cos dropped: {b_arc_m} -> {c_arc_m}")

    # Strict improvement check (at least one key metric strictly better)
    improvements: List[str] = []
    for key, direction, eps in (
        ("f1", "up", 1e-6),
        ("unmasked_arcface_cos", "up", 1e-4),
        ("unmasked_fiqa", "up", 1e-4),
        ("unmasked_mae", "down", 1e-5),
        ("masked_fiqa", "up", 1e-4),
        ("masked_seam_discontinuity", "down", 1e-3),
        ("catastrophic_id_flips", "down", 0.5),
    ):
        bv = _get(baseline, key)
        cv = _get(candidate, key)
        if bv is None or cv is None:
            continue
        if direction == "up" and cv > bv + eps:
            improvements.append(f"{key}: {bv} -> {cv}")
        elif direction == "down" and cv < bv - eps:
            improvements.append(f"{key}: {bv} -> {cv}")

    strict_improvement = bool(improvements)
    checks["has_strict_improvement"] = strict_improvement
    if not strict_improvement:
        reasons.append("no strict metric improvement over baseline")

    approved = all(checks.values())
    return {
        "approved": approved,
        "strict_improvement": strict_improvement,
        "improvements": improvements,
        "checks": checks,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Cohort Manifest Normalization
# ---------------------------------------------------------------------------


def _resolve_case_image_path(cohort_dir: Path, raw_path: Any) -> Path:
    p = Path(str(raw_path))
    if p.is_file():
        return p
    rel = cohort_dir / p
    if rel.is_file():
        return rel
    rel_name = cohort_dir / p.name
    if rel_name.is_file():
        return rel_name
    return rel


def load_cohort_cases(manifest_path: Path, cohort_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw_manifest, list):
        raw_cases = raw_manifest
        meta: Dict[str, Any] = {}
    elif isinstance(raw_manifest, dict):
        raw_cases = raw_manifest.get("cases") or raw_manifest.get("records") or []
        meta = {k: v for k, v in raw_manifest.items() if k not in ("cases", "records")}
    else:
        raise ValueError(f"Unsupported cohort manifest structure in {manifest_path}")

    if not raw_cases:
        raise ValueError(f"No cases found in cohort manifest: {manifest_path}")

    cases: List[Dict[str, Any]] = []
    for idx, rec in enumerate(raw_cases):
        if not isinstance(rec, dict):
            raise ValueError(f"Case index {idx} in {manifest_path} is not a dict")
        cid = str(rec.get("case_id") or rec.get("id") or f"case_{idx:03d}")
        regime = str(rec.get("regime") or rec.get("stratum") or rec.get("bucket") or "unknown")
        is_masked = bool(rec.get("is_masked", rec.get("masked", False)))
        is_clean = bool(
            rec.get("is_clean_control", rec.get("clean_control", False))
            or regime.lower() == "clean_control"
        )
        deg_meta = rec.get("degradation_meta") if isinstance(rec.get("degradation_meta"), dict) else {}
        v34_clean_probe = bool(
            rec.get("v34_is_clean_control_probe", deg_meta.get("v34_is_clean_control", False))
        )
        deg_raw = (
            rec.get("degraded_relpath")
            or rec.get("degraded_path")
            or rec.get("input_path")
            or rec.get("degraded")
        )
        gt_raw = (
            rec.get("gt_clean_relpath")
            or rec.get("gt_clean_path")
            or rec.get("gt_path")
            or rec.get("gt_clean")
            or rec.get("gt")
        )
        if not deg_raw or not gt_raw:
            raise ValueError(f"Case {cid} missing degraded/gt path fields: keys={sorted(rec.keys())}")
        deg_path = _resolve_case_image_path(cohort_dir, deg_raw)
        gt_path = _resolve_case_image_path(cohort_dir, gt_raw)
        if not deg_path.is_file():
            raise FileNotFoundError(f"Case {cid} degraded image not found: {deg_path}")
        if not gt_path.is_file():
            raise FileNotFoundError(f"Case {cid} gt_clean image not found: {gt_path}")
        cases.append(
            {
                "case_id": cid,
                "regime": regime,
                "is_masked": is_masked,
                "is_clean_control": is_clean,
                "v34_is_clean_control_probe": v34_clean_probe,
                "degraded_path": deg_path,
                "gt_path": gt_path,
                "source_path": str(rec.get("source_filename") or rec.get("source_path") or ""),
                "source_sha256": str(rec.get("source_sha256", "")),
                "seed": rec.get("case_seed") if rec.get("case_seed") is not None else rec.get("seed"),
            }
        )
    return meta, cases


# ---------------------------------------------------------------------------
# CUDA FP32 Production Adapters (Stage 1 V3.4 + Stage 2B Completion R2)
# ---------------------------------------------------------------------------


def build_cuda_v34_net_adapter(device: str) -> Any:
    """Build a warm FP32 PreConditionedCodeFormerV34 adapter compatible with model_worker._execute_request."""
    import numpy as np
    import torch
    from implementation import architecture_v34 as arch_v34
    from implementation import runtime as rt
    from third_party.codeformer.codeformer_arch import CodeFormer

    dev = torch.device(device)
    cf_path = INTEGRATED_APP_ROOT / "models" / "implementation" / "codeformer.pth"
    v34_path = INTEGRATED_APP_ROOT / "models" / "implementation" / "v34_precond_modules.npz"

    saved_cf = torch.load(cf_path, map_location="cpu", weights_only=True, mmap=True)
    if not (isinstance(saved_cf, dict) and set(saved_cf) == {"params_ema"}):
        raise ValueError("Exact official CodeFormer inference format {'params_ema': ...} required.")
    cf_sd = saved_cf["params_ema"]
    if len(cf_sd) != 515:
        raise ValueError(f"Expected 515-tensor CodeFormer backbone, got {len(cf_sd)}")

    arrays_v34 = rt.inspect_v34_npz(v34_path.read_bytes())

    class _V34CudaNetAdapter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            base = CodeFormer(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=list(rt.SITES),
                fix_modules=None,
            )
            base.load_state_dict(cf_sd, strict=True)
            self.v34 = arch_v34.PreConditionedCodeFormerV34(base=base)
            self.v34.v3.load_state_dict(
                {name: torch.from_numpy(value.copy()) for name, value in arrays_v34.items()},
                strict=True,
            )
            self.to(device=dev, dtype=torch.float32)
            self.eval()
            self.requires_grad_(False)
            self._forward_lock = threading.Lock()
            self.last_forward_sites: Tuple[str, ...] = ()
            self.last_base_calls = 0
            self.last_telemetry: Dict[str, Any] = {}
            self.last_y_512: Optional[np.ndarray] = None
            self.provenance = {
                "model": "v3",
                "arch_variant": "v34",
                "device": str(dev),
                "precision": "float32",
            }
            self._expected_tensors = len(tuple(self.parameters()))

        def _validate_fast_invariants(self) -> None:
            if torch.is_grad_enabled() or torch.is_inference_mode_enabled():
                raise ValueError("Use torch.no_grad; gradient/inference_mode runtime refused.")
            if self.training:
                raise ValueError("Frozen V3.4 runtime must remain in eval mode.")
            params = tuple(self.parameters())
            if len(params) != self._expected_tensors:
                raise ValueError(f"Expected {self._expected_tensors} parameters, got {len(params)}")
            if any(p.requires_grad or p.dtype != torch.float32 for p in params):
                raise ValueError("All V3.4 parameters must remain frozen FP32.")

        def restore_canvas(
            self,
            canvas: np.ndarray,
            observed: Optional[np.ndarray] = None,
            *,
            verify_weights: bool = False,
            auto_pixelation: bool = False,
            clean_control: Optional[bool] = None,
        ) -> np.ndarray:
            del verify_weights  # Weights verified fail-closed via SHA-256 at startup.
            if not (isinstance(canvas, np.ndarray) and canvas.shape == (256, 256, 3) and canvas.dtype == np.uint8):
                raise ValueError("256x256 uint8 RGB canvas required.")
            obs_np = np.ones((256, 256), dtype=bool) if observed is None else observed
            if not (isinstance(obs_np, np.ndarray) and obs_np.shape == (256, 256) and obs_np.dtype == bool):
                raise ValueError("256x256 bool observed mask required.")
            if not self._forward_lock.acquire(blocking=False):
                raise ValueError("Nested/concurrent forward refused.")
            self.last_forward_sites = ()
            self.last_base_calls = 0
            self.last_telemetry = {}
            self.last_y_512 = None
            try:
                self._validate_fast_invariants()
                if auto_pixelation and clean_control is True:
                    result_f32 = canvas.astype(np.float32) / np.float32(255.0)
                    self.last_forward_sites = rt.SITES
                    self.last_base_calls = 0
                    self.last_telemetry = {
                        "arch_variant": "v34",
                        "v34_state_sha": rt.V34_STATE,
                        "pixelation_grid_period_px": None,
                        "pixelation_grid_confidence": 0.0,
                        "pixelation_prefilter": "clean_noop",
                        "pixelation_ddnm_sigma": 0.0,
                    }
                    return result_f32

                pix_period_px = None
                pix_confidence = 0.0
                pix_prefilter = "none"
                pix_ddnm_sigma = 0.0
                grid_info = None
                jpeg_detected = False
                prep_canvas = canvas

                if auto_pixelation:
                    grid_info = rt.estimate_pixelation_grid(canvas, observed=obs_np)
                    pix_confidence = float(grid_info["confidence"])
                    if grid_info["suspected"]:
                        pix_period_px = float(grid_info["period_eff"]) if grid_info["period_eff"] > 0.0 else None
                        if grid_info["high_confidence"]:
                            jpeg_info = rt.detect_pixelation_jpeg_blockiness(canvas, grid_info)
                            jpeg_detected = bool(jpeg_info["jpeg_detected"])
                        prep_canvas, prep_meta = rt.prepare_pixelation_bspline(
                            canvas,
                            pixelation_detected=True,
                            clean_control=False,
                            grid_params=grid_info,
                            jpeg_detected=jpeg_detected,
                        )
                        pix_prefilter = str(prep_meta["prefilter"])

                with torch.autocast(device_type=dev.type, enabled=False):
                    inp_t = (
                        torch.from_numpy(prep_canvas.transpose(2, 0, 1).copy())
                        .to(device=dev, dtype=torch.float32)[None]
                        / 255.0
                    )
                    obs_t = torch.from_numpy(obs_np.astype(np.float32)).to(device=dev, dtype=torch.float32)[None, None]
                    out = self.v34(inp_t, obs_t)
                    v34_raw = (
                        out["y_256"][0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32, copy=True)
                    )
                    y_512_t = out.get("y_512")
                    if y_512_t is not None:
                        self.last_y_512 = (
                            y_512_t[0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32, copy=True)
                        )
                    telemetry: Dict[str, Any] = {
                        "arch_variant": "v34",
                        "w_pred": float(out["w_pred"].detach().cpu().item()),
                        "g_photo": float(out["g_photo"].detach().cpu().item()),
                        "g_pre": float(out["g_pre"].detach().cpu().item()),
                        "alpha_clean": float(out["alpha_clean"].detach().cpu().item()),
                        "v34_state_sha": rt.V34_STATE,
                    }

                if not (
                    v34_raw.shape == (256, 256, 3)
                    and v34_raw.dtype == np.float32
                    and np.isfinite(v34_raw).all()
                    and 0.0 <= float(v34_raw.min()) <= float(v34_raw.max()) <= 1.0
                ):
                    raise ValueError("Invalid V3.4 output schema.")

                result_f32 = v34_raw
                if auto_pixelation and grid_info is not None:
                    if grid_info["suspected"] and grid_info["high_confidence"]:
                        result_f32, pix_ddnm_sigma = rt.apply_adaptive_ddnm_projection(
                            v34_raw,
                            canvas,
                            grid_info,
                            sigma=None,
                            jpeg_detected=jpeg_detected,
                            bilateral_guard=True,
                        )
                        if not obs_np.all():
                            result_f32 = result_f32.copy()
                            result_f32[~obs_np] = canvas[~obs_np].astype(np.float32) / np.float32(255.0)
                    elif grid_info["suspected"]:
                        pix_ddnm_sigma = 0.0
                        if not obs_np.all():
                            result_f32 = result_f32.copy()
                            result_f32[~obs_np] = canvas[~obs_np].astype(np.float32) / np.float32(255.0)
                    elif clean_control is None:
                        deg_preds = out.get("deg_preds") or {}
                        p_clean_val = float(out["p_clean"].detach().cpu().item()) if "p_clean" in out else 0.0
                        g_pre_val = float(telemetry["g_pre"])
                        w_pred_val = float(telemetry["w_pred"])
                        max_deg_val = (
                            max(
                                float(deg_preds[k].detach().cpu().item())
                                for k in ("exposure", "blur", "noise", "codec_lr")
                                if k in deg_preds
                            )
                            if deg_preds
                            else 1.0
                        )
                        if rt.is_implicit_clean_noop_metrics(p_clean_val, max_deg_val, g_pre_val, w_pred_val):
                            result_f32 = canvas.astype(np.float32) / np.float32(255.0)
                            pix_prefilter = "clean_noop"
                            pix_ddnm_sigma = 0.0

                result_f32 = np.clip(result_f32.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
                telemetry["pixelation_grid_period_px"] = pix_period_px
                telemetry["pixelation_grid_confidence"] = pix_confidence
                telemetry["pixelation_prefilter"] = pix_prefilter
                telemetry["pixelation_ddnm_sigma"] = float(pix_ddnm_sigma)

                self.last_forward_sites = rt.SITES
                self.last_base_calls = 1
                self.last_telemetry = telemetry
                return result_f32
            finally:
                self._forward_lock.release()

    with torch.no_grad():
        adapter = _V34CudaNetAdapter()
        # 1-tensor startup smoke check
        smoke_canvas = np.full((256, 256, 3), 128, dtype=np.uint8)
        smoke_out = adapter.restore_canvas(smoke_canvas, np.ones((256, 256), dtype=bool))
        if not (smoke_out.shape == (256, 256, 3) and np.isfinite(smoke_out).all()):
            raise RuntimeError("V3.4 adapter startup smoke check failed.")
    return adapter


def build_cuda_completion_adapter(device: str) -> Any:
    """Load frozen codeformer_completion_r2.pth onto ``device`` in FP32 wrapped in CompletionAdapter."""
    import numpy as np
    import torch
    from implementation import completion_runtime as cr
    from third_party.codeformer_completion.codeformer_arch import CodeFormer

    dev = torch.device(device)
    ckpt = INTEGRATED_APP_ROOT / "models" / "completion" / "codeformer_completion_r2.pth"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if not (isinstance(state, dict) and set(state) == {"params_ema"} and isinstance(state["params_ema"], dict)):
        raise ValueError("Completion asset must contain only {'params_ema': ...}.")
    params = state["params_ema"]
    if len(params) != 497:
        raise ValueError(f"Expected complete 497-tensor R2 state, got {len(params)}.")

    logical = hashlib.sha256()
    for name, value in sorted(params.items()):
        if not (
            isinstance(name, str)
            and isinstance(value, torch.Tensor)
            and value.device.type == "cpu"
            and value.dtype == torch.float32
            and torch.isfinite(value).all().item()
        ):
            raise ValueError(f"Invalid completion state tensor: {name!r}")
        v_c = value.detach().contiguous()
        logical.update(name.encode())
        logical.update(str(tuple(v_c.shape)).encode())
        logical.update(str(v_c.dtype).encode())
        logical.update(v_c.numpy().tobytes())
    if logical.hexdigest() != cr.LOGICAL_SHA256:
        raise ValueError(
            f"Completion logical state SHA-256 mismatch: expected {cr.LOGICAL_SHA256}, got {logical.hexdigest()}"
        )

    net = CodeFormer(
        dim_embd=512,
        codebook_size=512,
        n_head=8,
        n_layers=9,
        connect_list=["32", "64", "128"],
    )
    net.load_state_dict(params, strict=True)
    net = net.to(device=dev, dtype=torch.float32).eval().requires_grad_(False)

    class _CudaCompletionAdapter(cr.CompletionAdapter):
        def __init__(self, model_obj: Any, target_dev: torch.device) -> None:
            super().__init__(model_obj)
            self._dev = target_dev

        def __call__(self, image: Any, mask: Any, forward_event: Any = None, *, hook_cfg: Any = None, skin_mask: Any = None) -> Any:
            img_d = image.to(device=self._dev, dtype=torch.float32)
            msk_d = mask.to(device=self._dev, dtype=torch.float32)
            skin_d = skin_mask.to(device=self._dev, dtype=torch.float32) if skin_mask is not None else None
            out_d = super().__call__(img_d, msk_d, forward_event=forward_event, hook_cfg=hook_cfg, skin_mask=skin_d)
            out_cpu = out_d.detach().cpu().to(dtype=torch.float32)
            # Enforce exact bit-equality outside mask against the original CPU input tensor.
            outside = (mask == 0).expand_as(image)
            out_cpu[outside] = image[outside]
            return out_cpu

    adapter = _CudaCompletionAdapter(net, dev)

    # Startup 1-tensor checks: base pass + HookConfig/harmonic_skin/skin_mask CUDA path (L2)
    smoke_img = torch.full((1, 3, 256, 256), 0.5, dtype=torch.float32)
    smoke_mask = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    smoke_mask[:, :, 110:150, 110:150] = 1.0
    smoke_out = adapter(smoke_img, smoke_mask)
    if not (smoke_out.shape == smoke_img.shape and torch.isfinite(smoke_out).all().item()):
        raise RuntimeError("CompletionAdapter startup smoke check produced non-finite output.")
    outside_ok = bool(torch.equal(smoke_out[smoke_mask.expand_as(smoke_img) == 0], smoke_img[smoke_mask.expand_as(smoke_img) == 0]))
    if not outside_ok:
        raise RuntimeError("CompletionAdapter startup smoke check modified pixels outside mask.")

    smoke_skin = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    smoke_skin[:, :, 80:170, 80:170] = 1.0
    smoke_cfg = cr.HookConfig(
        "smoke_hooks",
        w_in_32=0.45,
        adain_alpha=0.55,
        hole_fill_mode="harmonic_skin",
    )
    smoke_out_h = adapter(smoke_img, smoke_mask, hook_cfg=smoke_cfg, skin_mask=smoke_skin)
    if not (smoke_out_h.shape == smoke_img.shape and torch.isfinite(smoke_out_h).all().item()):
        raise RuntimeError("CompletionAdapter HookConfig+skin_mask CUDA smoke check failed.")
    outside_ok_h = bool(torch.equal(smoke_out_h[smoke_mask.expand_as(smoke_img) == 0], smoke_img[smoke_mask.expand_as(smoke_img) == 0]))
    if not outside_ok_h:
        raise RuntimeError("CompletionAdapter HookConfig+skin_mask smoke check modified pixels outside mask.")
    return adapter


# ---------------------------------------------------------------------------
# In-Process Warm Deblock & Face Detector Helpers (H3: zero subprocesses)
# ---------------------------------------------------------------------------

_FBCNN_LOCK = threading.Lock()
_FBCNN_CACHE: Dict[str, Any] = {}


def _build_in_process_fbcnn_deblocker(device_str: str) -> Callable[[Any], Any]:
    """Return an in-process warm FBCNN deblocker (CUDA/CPU FP32, pinned SHA-256, zero subprocess)."""

    def _run_deblock_in_process(crop: Any) -> Any:
        import numpy as np
        import torch
        from implementation import jpeg_deblocking as jd

        ckpt = jd.checkpoint_path()
        if not ckpt.is_file():
            return None
        key = f"{ckpt.resolve()}::{device_str}"
        with _FBCNN_LOCK:
            model = _FBCNN_CACHE.get(key)
            if model is None and key not in _FBCNN_CACHE:
                try:
                    actual_sha = sha256_file(ckpt)
                    if int(ckpt.stat().st_size) != jd.CHECKPOINT_BYTES or actual_sha != jd.CHECKPOINT_SHA256:
                        raise ValueError(
                            f"FBCNN checkpoint mismatch: size={ckpt.stat().st_size} sha={actual_sha}"
                        )
                    from third_party.fbcnn.network import FBCNN

                    state = torch.load(ckpt, map_location="cpu", weights_only=True)
                    dev = torch.device(device_str)
                    m = FBCNN().eval().to(device=dev, dtype=torch.float32)
                    m.load_state_dict(state, strict=True)
                    m.requires_grad_(False)
                    model = (m, dev)
                except Exception:
                    model = False
                _FBCNN_CACHE[key] = model
        if not model:
            return None
        m, dev = model
        arr = np.asarray(crop, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return None
        with torch.no_grad():
            t = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device=dev, dtype=torch.float32) / 255.0
            out, _ = m(t)
        if not torch.isfinite(out).all().item():
            return None
        rgb = out[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().detach().cpu().numpy()
        return rgb if rgb.shape == arr.shape else None

    return _run_deblock_in_process


def _in_process_detect_face_details(pil_image: Any) -> List[Dict[str, Any]]:
    """In-process replacement for capture_api.detect_face_details (SCRFD-2.5GF + YuNet, zero subprocess)."""
    import cv2
    import numpy as np
    from implementation import capture_worker as cw

    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return list(cw.scan_face_records(bgr) or [])


def _in_process_detect_faces(pil_image: Any) -> List[List[int]]:
    return [r["box"] for r in _in_process_detect_face_details(pil_image) if isinstance(r, dict) and "box" in r]


# ---------------------------------------------------------------------------
# Stage 1 Auto + Stage 2A + Stage 2B Execution
# ---------------------------------------------------------------------------

_STAGE1_PATCH_LOCK = threading.Lock()


def run_stage1_auto(rgb_256: Any, cuda_v34_net: Any, *, device: str = "cpu") -> Tuple[Any, Dict[str, Any]]:
    """Run live production Stage 1 Auto (app._execute_restore_pipeline + model_worker._execute_request)."""
    from implementation import app as app_mod
    from implementation import capture_api as cap_mod
    from implementation import jpeg_deblocking as jd_mod
    from implementation import model_worker as mw
    from implementation.runtime import model_contract

    contents = _encode_png_bytes(rgb_256)
    in_proc_deblock = _build_in_process_fbcnn_deblocker(device)

    def _cuda_one_forward(
        in_contents: bytes,
        model: str,
        *,
        exclude_mask: Any = None,
        auto_pixelation: Optional[bool] = None,
        clean_control: Optional[bool] = None,
    ) -> Tuple[bytes, bytes, Dict[str, Any]]:
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="e2e_s1_") as tmp_dir_s:
            tmp_dir = Path(tmp_dir_s)
            in_path = tmp_dir / "input.bin"
            in_path.write_bytes(in_contents)
            out_dir = tmp_dir / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            job: Dict[str, Any] = {
                "input_path": str(in_path),
                "model": model,
                "output_dir": str(out_dir),
                "deliver_512": False,
                "full_context_feather": True,
            }
            if auto_pixelation is not None:
                job["auto_pixelation"] = bool(auto_pixelation)
            if clean_control is not None:
                job["clean_control"] = bool(clean_control)
            if exclude_mask is not None:
                excl_bool = np.asarray(exclude_mask, dtype=bool)
                if bool(excl_bool.any()):
                    em_path = tmp_dir / "exclude_mask.png"
                    Image.fromarray(excl_bool.astype(np.uint8) * np.uint8(255), mode="L").save(
                        em_path, format="PNG"
                    )
                    job["exclude_mask_path"] = str(em_path)

            contract = model_contract(model)
            counters = {"forward_attempts": 0, "forward_returns": 0}
            import torch

            with torch.no_grad():
                res = mw._execute_request(job, contract, out_dir, counters, warm_net=cuda_v34_net)

            raw_bytes = Path(res["raw_path"]).read_bytes()
            png_bytes = Path(res["png_path"]).read_bytes()
            worker_meta = dict(res["metadata"])
            if res.get("full_bg_png_path") and Path(res["full_bg_png_path"]).is_file():
                worker_meta["_full_background_png_bytes"] = Path(res["full_bg_png_path"]).read_bytes()
            if res.get("face_alpha_png_path") and Path(res["face_alpha_png_path"]).is_file():
                worker_meta["_face_alpha_png_bytes"] = Path(res["face_alpha_png_path"]).read_bytes()
            return raw_bytes, png_bytes, worker_meta

    t0 = time.monotonic()
    with _STAGE1_PATCH_LOCK:
        orig_one_forward = app_mod.one_forward
        orig_det_details = cap_mod.detect_face_details
        orig_det_faces = cap_mod.detect_faces
        orig_default_det_faces = cap_mod._DEFAULT_DETECT_FACES
        orig_default_det_details = cap_mod._DEFAULT_DETECT_FACE_DETAILS
        orig_run_deblock = jd_mod.run_deblock
        app_mod.one_forward = _cuda_one_forward
        cap_mod.detect_face_details = _in_process_detect_face_details
        cap_mod.detect_faces = _in_process_detect_faces
        # Keep app.py's identity check `detect_faces is _DEFAULT_DETECT_FACES` True so enriched details are used.
        cap_mod._DEFAULT_DETECT_FACES = _in_process_detect_faces
        cap_mod._DEFAULT_DETECT_FACE_DETAILS = _in_process_detect_face_details
        jd_mod.run_deblock = in_proc_deblock
        try:
            response = app_mod._execute_restore_pipeline(
                started=t0,
                contents=contents,
                input_review="picture_upload",
                restoration="auto",
                preparation_mode="automatic",
                protect=None,
                apply=None,
                radius=1.0,
                preview_id="",
                confirmed=False,
                include_bundle=False,
                model="v3",
                capture_id="",
                owner=None,
                picture_crop="",
                match_blur=False,
                include_smoothed_frame=False,
                apply_periodic_filter=True,
                prefilter_token="",
            )
        finally:
            app_mod.one_forward = orig_one_forward
            cap_mod.detect_face_details = orig_det_details
            cap_mod.detect_faces = orig_det_faces
            cap_mod._DEFAULT_DETECT_FACES = orig_default_det_faces
            cap_mod._DEFAULT_DETECT_FACE_DETAILS = orig_default_det_details
            jd_mod.run_deblock = orig_run_deblock

    elapsed = round(time.monotonic() - t0, 4)
    # Match Stage 1 -> Stage 2 handoff: prefer full_background_result (restoration_full_bg).
    if response.get("full_background_result"):
        out_bytes = _decode_data_url(response["full_background_result"])
        handoff_source = "restoration_full_bg"
    else:
        out_bytes = _decode_data_url(response["result"])
        handoff_source = "restoration"
    out_rgb = _decode_png_rgb256(out_bytes)

    meta = response.get("metadata") or {}
    auto_dec = meta.get("automatic_preparation") or {}
    worker_del = meta.get("worker_delivery") or {}
    info = {
        "route": str(auto_dec.get("route", "unknown")),
        "reason": str(auto_dec.get("reason", "")),
        "handoff_source": handoff_source,
        "alpha_clean": _safe_float(worker_del.get("alpha_clean")),
        "pixelation_prefilter": str(worker_del.get("pixelation_prefilter", "none")),
        "pixelation_ddnm_sigma": _safe_float(worker_del.get("pixelation_ddnm_sigma")),
        "pixelation_grid_period_px": _safe_float(worker_del.get("pixelation_grid_period_px")),
        "base_calls": int(worker_del.get("base_calls", 0)),
        "clean_fast_path": bool(auto_dec.get("reason") == "clean_control_v34_fast_path"),
        "restoration_applied": bool(meta.get("restoration_applied", False)),
        "seconds": elapsed,
    }
    return out_rgb, info


def run_stage2a(rgb_256: Any, observed: Optional[Any] = None) -> Tuple[Any, Dict[str, Any]]:
    """Run live production Stage 2A covering detection + visibility gate."""
    import numpy as np
    from implementation import automatic_covering as ac
    from implementation import completion_runtime as cr
    from implementation import covering_detector as cd

    obs = np.ones((256, 256), dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    t0 = time.monotonic()
    v2_prob = cd.predict_in_process_v2(rgb_256)
    learned_v2_active = v2_prob is not None
    prob = v2_prob if learned_v2_active else np.zeros((256, 256), dtype=np.float32)
    _, base_prop, det_meta = cd.proposal_from_probability(prob, obs)
    proposed, auto_meta = ac.detect_face_covering(
        rgb_256,
        prob,
        base_prop,
        obs,
        learned_v2=learned_v2_active,
    )
    proposed_u8 = np.where(np.asarray(proposed, dtype=np.uint8) > 0, np.uint8(255), np.uint8(0))
    proposed_u8[~obs] = 0

    vis = cr.visibility_check256(
        np.where(obs, proposed_u8, 255),
        observed=obs,
        rgb=(rgb_256 if bool(proposed_u8.any()) else None),
    )
    prov = cd.provenance()
    elapsed = round(time.monotonic() - t0, 4)

    auto_px = int((proposed_u8 > 0).sum())
    info = {
        "learned_v2_active": bool(learned_v2_active),
        "auto_detected_pixels": auto_px,
        "mask_area_pct": round(100.0 * auto_px / max(1, int(obs.sum())), 4),
        "face_roi_occlusion_pct": _safe_float(vis.get("face_roi_occlusion_pct")),
        "coverage_tier": str(vis.get("coverage_tier", "ok")),
        "visibility_rejected": bool(vis.get("rejected", False)),
        "visibility_rejection_reason": str(vis.get("rejection_reason") or ""),
        "families_triggered": list(auto_meta.get("families_triggered") or []),
        "onnx_used": bool(auto_meta.get("onnx_used", False)),
        "mask_review_required": bool(prov.get("mask_review_required", False)),
        "raw_mask_pixels": int(det_meta.get("raw_mask_pixels", 0)),
        "proposed_mask_pixels": int(det_meta.get("proposed_mask_pixels", 0)),
        "seconds": elapsed,
    }
    return proposed_u8, info


def run_stage2b(
    rgb_256: Any,
    mask_u8: Any,
    stage2a_info: Mapping[str, Any],
    cuda_completion_adapter: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Run live production Stage 2B completion (skipping on empty mask or visibility rejection)."""
    from implementation import completion_runtime as cr

    auto_px = int(stage2a_info.get("auto_detected_pixels", 0))
    if auto_px == 0 or not bool((mask_u8 > 0).any()):
        return rgb_256.copy(), {
            "stage2b_ran": False,
            "stage2b_skip_reason": "empty_mask",
            "neural_calls": 0,
            "passes": 0,
            "chosen_config": None,
            "outside_mask_changed_bytes": 0,
            "seconds": 0.0,
        }
    if bool(stage2a_info.get("visibility_rejected", False)):
        return rgb_256.copy(), {
            "stage2b_ran": False,
            "stage2b_skip_reason": "visibility_rejected",
            "neural_calls": 0,
            "passes": 0,
            "chosen_config": None,
            "outside_mask_changed_bytes": 0,
            "seconds": 0.0,
        }

    t0 = time.monotonic()
    orig_loader = cr.load_frozen_cpu_completion
    cr.load_frozen_cpu_completion = lambda: cuda_completion_adapter
    try:
        res = cr.complete(rgb_256, mask_u8)
    finally:
        cr.load_frozen_cpu_completion = orig_loader
    elapsed = round(time.monotonic() - t0, 4)

    import numpy as np

    out_rgb = res["output_rgb"]
    outside_changed = int(np.sum(np.asarray(rgb_256, dtype=np.uint8)[mask_u8 == 0] != np.asarray(out_rgb, dtype=np.uint8)[mask_u8 == 0]))
    if outside_changed != 0:
        raise RuntimeError(f"Stage 2B modified {outside_changed} bytes outside mask!")
    meta = res.get("metadata") or {}
    rerank = meta.get("adaptive_rerank") or {}
    return out_rgb, {
        "stage2b_ran": True,
        "stage2b_skip_reason": None,
        "neural_calls": int(meta.get("neural_calls", 0)),
        "passes": int(rerank.get("passes", 1)),
        "chosen_config": rerank.get("chosen"),
        "best_Q": rerank.get("best_Q"),
        "outside_mask_changed_bytes": outside_changed,
        "seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# Evaluators (eDifFIQA-T + ArcFace / SCRFD)
# ---------------------------------------------------------------------------


def _align_5pt_112(rgb_u8: Any, kps_5x2: Any) -> Any:
    import cv2
    import numpy as np

    dst = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )
    src = np.asarray(kps_5x2, dtype=np.float32).reshape(5, 2)
    mat, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if mat is None:
        return cv2.resize(rgb_u8, (112, 112), interpolation=cv2.INTER_CUBIC)
    return cv2.warpAffine(rgb_u8, mat, (112, 112), borderValue=0.0)


def _build_arcface_evaluator(device: str) -> Tuple[Any, str]:
    import cv2
    import numpy as np

    try:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=(256, 256))

        class _InsightFaceEvaluator:
            def embed(self, rgb_u8: Any) -> Tuple[bool, Optional[Any]]:
                bgr = cv2.cvtColor(np.asarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                for scale in (1, 2):
                    im = bgr if scale == 1 else cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    padded = cv2.copyMakeBorder(im, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
                    faces = app.get(padded)
                    if faces:
                        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                        emb = np.asarray(f.normed_embedding, dtype=np.float32)
                        norm = float(np.linalg.norm(emb))
                        if norm > 1e-9 and np.isfinite(emb).all():
                            return True, emb / norm
                        return True, None
                return False, None

        return _InsightFaceEvaluator(), "insightface_buffalo_l_w600k_r50"
    except Exception as exc:
        onnx_candidates = [
            Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx",
            REPO_ROOT / "models" / "buffalo_l" / "w600k_r50.onnx",
        ]
        arc_onnx = next((p for p in onnx_candidates if p.is_file()), None)
        if arc_onnx is not None:
            # First try DifferentiableArcFaceLoss if onnx2torch is available; otherwise pure onnxruntime (M4).
            try:
                import torch
                from research.codeformer_restoration_v3.losses_v3 import DifferentiableArcFaceLoss

                af = DifferentiableArcFaceLoss(onnx_path=arc_onnx, device=device)

                class _FallbackArcFaceEvaluator:
                    def embed(self, rgb_u8: Any) -> Tuple[bool, Optional[Any]]:
                        arr = np.asarray(rgb_u8, dtype=np.float32) / 255.0
                        t = torch.from_numpy(arr.transpose(2, 0, 1).copy()).float()[None].to(device)
                        with torch.no_grad():
                            emb, valid = af.embed(t)
                        if bool(valid.any()):
                            return False, emb[0].detach().cpu().numpy().astype(np.float32)
                        return False, None

                return _FallbackArcFaceEvaluator(), f"differentiable_arcface_fallback ({type(exc).__name__})"
            except Exception as fb_exc:
                try:
                    import onnxruntime as ort
                    from implementation import scrfd_detector

                    sess = ort.InferenceSession(str(arc_onnx), providers=["CPUExecutionProvider"])
                    inp_name = sess.get_inputs()[0].name

                    class _OrtArcFaceEvaluator:
                        def embed(self, rgb_u8: Any) -> Tuple[bool, Optional[Any]]:
                            rgb = np.asarray(rgb_u8, dtype=np.uint8)
                            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                            recs = scrfd_detector.scan_scrfd_face_records(bgr) or []
                            scrfd_ok = bool(recs)
                            if recs:
                                best = max(recs, key=lambda r: float(r.get("score", 0.0)))
                                lms = best.get("landmarks")
                                chip = _align_5pt_112(rgb, lms) if lms is not None else cv2.resize(rgb, (112, 112))
                            else:
                                chip = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_CUBIC)
                            blob = (chip.astype(np.float32) - 127.5) / 127.5
                            blob = np.transpose(blob, (2, 0, 1))[None]
                            out = sess.run(None, {inp_name: blob})[0][0].astype(np.float32)
                            norm = float(np.linalg.norm(out))
                            if norm > 1e-9 and np.isfinite(out).all():
                                return scrfd_ok, out / norm
                            return scrfd_ok, None

                    return _OrtArcFaceEvaluator(), f"onnxruntime_w600k_r50_fallback ({type(exc).__name__}/{type(fb_exc).__name__})"
                except Exception as ort_exc:
                    return None, f"unavailable ({type(exc).__name__}/{type(fb_exc).__name__}/{type(ort_exc).__name__})"
        return None, f"unavailable ({type(exc).__name__})"


def _cosine_sim(e1: Optional[Any], e2: Optional[Any]) -> Optional[float]:
    import numpy as np

    if e1 is None or e2 is None:
        return None
    n1 = float(np.linalg.norm(e1))
    n2 = float(np.linalg.norm(e2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return None
    val = float(np.dot(e1, e2) / (n1 * n2))
    return round(val, 6) if math.isfinite(val) else None


def _score_fiqa(rgb_u8: Any) -> Optional[float]:
    from implementation.fiqa_scorer import score_face_crop_fiqa

    try:
        val = score_face_crop_fiqa(rgb_u8)
    except Exception:
        return None
    return round(float(val), 6) if val is not None and math.isfinite(float(val)) else None


# ---------------------------------------------------------------------------
# Aggregation & Markdown Summary
# ---------------------------------------------------------------------------


def _summarize_clean_controls(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    cc_all = [r for r in rows if r.get("is_clean_control")]
    cc_probe = [r for r in cc_all if r.get("v34_is_clean_control_probe")]
    cc_probe_unmasked = [r for r in cc_probe if not r.get("is_masked")]
    cc_probe_masked = [r for r in cc_probe if r.get("is_masked")]
    return {
        "n": len(cc_all),
        "masked_n": sum(1 for r in cc_all if r.get("is_masked")),
        "unmasked_n": sum(1 for r in cc_all if not r.get("is_masked")),
        "mae": _mean_opt([r.get("mae") for r in cc_all]),
        "input_out_mae": _mean_opt([r.get("input_out_mae") for r in cc_all]),
        "s2_fp": sum(1 for r in cc_all if int(r.get("auto_detected_pixels", 0)) > 0),
        "s1_changed": sum(1 for r in cc_all if float(r.get("input_out_mae") or 0.0) > 0.0),
        "v34_probe_true_n": len(cc_probe),
        "v34_probe_true_masked_n": len(cc_probe_masked),
        "v34_probe_true_unmasked_n": len(cc_probe_unmasked),
        "v34_probe_true_mae": _mean_opt([r.get("mae") for r in cc_probe]),
        "v34_probe_true_input_out_mae": _mean_opt([r.get("input_out_mae") for r in cc_probe]),
        "v34_probe_true_unmasked_mae": _mean_opt([r.get("mae") for r in cc_probe_unmasked]),
        "v34_probe_true_s2_fp": sum(1 for r in cc_probe if int(r.get("auto_detected_pixels", 0)) > 0),
        "v34_probe_true_s1_changed": sum(1 for r in cc_probe if float(r.get("input_out_mae") or 0.0) > 0.0),
    }


def _aggregate_subset(
    rows: Sequence[Mapping[str, Any]],
    *,
    is_masked_group: bool,
) -> Dict[str, Any]:
    s2b_ran_rows = [r for r in rows if r.get("stage2b_ran")]
    base: Dict[str, Any] = {
        "n": len(rows),
        "fiqa": _mean_opt([r.get("fiqa") for r in rows]),
        "scrfd_detected_rate": (
            round(sum(1 for r in rows if r.get("scrfd_detected")) / len(rows), 6) if rows else None
        ),
        "arcface_detected_rate": (
            round(sum(1 for r in rows if r.get("arcface_cos") is not None) / len(rows), 6) if rows else None
        ),
        "arcface_cos": _mean_opt([r.get("arcface_cos") for r in rows]),
        "stage2b_outside_mask_changed_bytes_max": _max_opt(
            [r.get("stage2b_outside_mask_changed_bytes") for r in s2b_ran_rows]
        ),
    }
    if not is_masked_group:
        cc_rows = [r for r in rows if r.get("is_clean_control")]
        cc_probe_rows = [r for r in cc_rows if r.get("v34_is_clean_control_probe")]
        flip_rows = [r for r in rows if r.get("catastrophic_id_flip")]
        base.update(
            {
                "mae": _mean_opt([r.get("mae") for r in rows]),
                "psnr_db": _mean_opt([r.get("psnr_db") for r in rows if not r.get("psnr_infinite")]),
                "ssim7": _mean_opt([r.get("ssim7") for r in rows]),
                "clean_control_n": len(cc_rows),
                "clean_control_mae": _mean_opt([r.get("mae") for r in cc_rows]),
                "clean_control_v34_probe_true_n": len(cc_probe_rows),
                "clean_control_v34_probe_true_mae": _mean_opt([r.get("mae") for r in cc_probe_rows]),
                "clean_control_fp": sum(
                    1
                    for r in cc_rows
                    if (int(r.get("auto_detected_pixels", 0)) > 0) or (float(r.get("mae") or 0.0) > 0.0)
                ),
                "clean_control_s2_fp": sum(1 for r in cc_rows if int(r.get("auto_detected_pixels", 0)) > 0),
                "clean_control_s1_changed": sum(1 for r in cc_rows if float(r.get("input_out_mae") or 0.0) > 0.0),
                "catastrophic_id_flips": len(flip_rows),
                "catastrophic_abs_flips": sum(
                    1 for r in flip_rows if "abs_flip" in (r.get("catastrophic_id_flip_reasons") or [])
                ),
                "catastrophic_rel_drops": sum(
                    1 for r in flip_rows if "rel_drop" in (r.get("catastrophic_id_flip_reasons") or [])
                ),
            }
        )
    else:
        base.update(
            {
                "outside_mask_mae": _mean_opt([r.get("outside_mask_mae") for r in rows]),
                "outside_mask_ssim7": _mean_opt([r.get("outside_mask_ssim7") for r in rows]),
                "outside_mask_changed_bytes_max": _max_opt([r.get("outside_mask_changed_bytes") for r in rows]),
                "mask_boundary_seam_discontinuity": _mean_opt([r.get("mask_boundary_seam_discontinuity") for r in rows]),
                "stage2b_ran_rate": (
                    round(sum(1 for r in rows if r.get("stage2b_ran")) / len(rows), 6) if rows else None
                ),
            }
        )
    return base


def aggregate_receipt(case_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_path: Dict[str, Any] = {}
    for p_name in PIPELINE_PATHS:
        rows = [cr["paths"][p_name] for cr in case_records if p_name in cr.get("paths", {})]
        unmasked_rows = [r for r in rows if not r.get("is_masked")]
        masked_rows = [r for r in rows if r.get("is_masked")]
        s2a_cm = compute_confusion_matrix_metrics(rows) if p_name != "s1_auto_only" else None
        cc_summary = _summarize_clean_controls(rows)
        s2b_ran_all = [r for r in rows if r.get("stage2b_ran")]

        by_regime: Dict[str, Any] = {}
        regimes = sorted({str(r.get("regime", "unknown")) for r in rows})
        for reg in regimes:
            r_rows = [r for r in rows if str(r.get("regime", "unknown")) == reg]
            is_m = any(bool(x.get("is_masked")) for x in r_rows)
            reg_agg = _aggregate_subset(r_rows, is_masked_group=is_m)
            if p_name != "s1_auto_only":
                reg_agg["mask_area_pct"] = _mean_opt([x.get("mask_area_pct") for x in r_rows])
                reg_agg["pred_masked_rate"] = (
                    round(sum(1 for x in r_rows if int(x.get("auto_detected_pixels", 0)) > 0) / len(r_rows), 6)
                    if r_rows
                    else None
                )
            by_regime[reg] = reg_agg

        by_path[p_name] = {
            "total_cases": len(rows),
            "stage2a_confusion": s2a_cm,
            "stage2b_outside_mask_changed_bytes_max": _max_opt(
                [r.get("stage2b_outside_mask_changed_bytes") for r in s2b_ran_all]
            ),
            "clean_control_all": {
                "n": cc_summary["n"],
                "masked_n": cc_summary["masked_n"],
                "unmasked_n": cc_summary["unmasked_n"],
                "mae": cc_summary["mae"],
                "input_out_mae": cc_summary["input_out_mae"],
                "s2_fp": cc_summary["s2_fp"],
                "s1_changed": cc_summary["s1_changed"],
            },
            "clean_control_v34_probe_true": {
                "n": cc_summary["v34_probe_true_n"],
                "masked_n": cc_summary["v34_probe_true_masked_n"],
                "unmasked_n": cc_summary["v34_probe_true_unmasked_n"],
                "mae": cc_summary["v34_probe_true_mae"],
                "input_out_mae": cc_summary["v34_probe_true_input_out_mae"],
                "unmasked_mae": cc_summary["v34_probe_true_unmasked_mae"],
                "s2_fp": cc_summary["v34_probe_true_s2_fp"],
                "s1_changed": cc_summary["v34_probe_true_s1_changed"],
            },
            "unmasked": _aggregate_subset(unmasked_rows, is_masked_group=False),
            "masked": _aggregate_subset(masked_rows, is_masked_group=True),
            "by_regime": by_regime,
        }
    return by_path


def render_markdown_summary(receipt: Mapping[str, Any]) -> str:
    lines: List[str] = [
        f"# E2E 100-Case x 4-Path Audit Summary — `{receipt['round_label']}`",
        "",
        f"- **Device**: `{receipt['device']}`",
        f"- **Cases evaluated**: `{receipt['case_count']}`",
        f"- **Wall clock**: `{receipt['wall_clock_seconds']}s`",
        f"- **ArcFace evaluator**: `{receipt['arcface_evaluator']}`",
        f"- **Pinned SHA-256 verified**: `{receipt['all_pinned_weights_verified']}`",
        "",
        "## Unmasked Subset Metrics",
        "",
        "| Path | n | ArcFace Cos | ArcFace Det | MAE | PSNR (dB) | SSIM7 | FIQA | Clean MAE | Clean FP | Cat Flips |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    aggs = receipt["aggregates"]
    for p_name in PIPELINE_PATHS:
        u = aggs[p_name]["unmasked"]
        lines.append(
            f"| `{p_name}` | {u.get('n')} | {u.get('arcface_cos')} | {u.get('arcface_detected_rate')} "
            f"| {u.get('mae')} | {u.get('psnr_db')} | {u.get('ssim7')} | {u.get('fiqa')} "
            f"| {u.get('clean_control_mae')} | {u.get('clean_control_fp')} | {u.get('catastrophic_id_flips')} |"
        )

    lines.extend(
        [
            "",
            "## Masked Subset Metrics",
            "",
            "| Path | n | FIQA | Out-Mask MAE | Out-Mask SSIM7 | Max Changed B | Seam L1 (255) | SCRFD Det | ArcFace Det | S2B Ran |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for p_name in PIPELINE_PATHS:
        m = aggs[p_name]["masked"]
        lines.append(
            f"| `{p_name}` | {m.get('n')} | {m.get('fiqa')} | {m.get('outside_mask_mae')} "
            f"| {m.get('outside_mask_ssim7')} | {m.get('outside_mask_changed_bytes_max')} "
            f"| {m.get('mask_boundary_seam_discontinuity')} | {m.get('scrfd_detected_rate')} "
            f"| {m.get('arcface_detected_rate')} | {m.get('stage2b_ran_rate')} |"
        )

    lines.extend(
        [
            "",
            "## Stage 2A Confusion Matrix",
            "",
            "| Path | TP | FN | FP | TN | Prec | Recall | F1 | Refusal (M) | Refusal (U) | Area % | Face Occ % | Review Req |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for p_name in ("s2_raw_only", "s1_then_s2", "s2_then_s1"):
        cm = aggs[p_name]["stage2a_confusion"]
        if not cm:
            continue
        lines.append(
            f"| `{p_name}` | {cm['TP']} | {cm['FN']} | {cm['FP']} | {cm['TN']} "
            f"| {cm['precision']} | {cm['recall']} | {cm['f1']} "
            f"| {cm['visibility_refusal_rate_masked']} | {cm['visibility_refusal_rate_unmasked']} "
            f"| {cm['mean_mask_area_pct']} | {cm['mean_face_roi_occlusion_pct']} | {cm['mask_review_required_all_true']} |"
        )

    lines.extend(
        [
            "",
            "## Clean-Control Split (`clean_control_all` vs `v34_is_clean_control_probe=True`)",
            "",
            "| Path | All n | All MAE | All S2 FP | Probe-True n (U) | Probe-True MAE | Probe-True U MAE | Probe-True S1 Changed | Probe-True S2 FP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for p_name in PIPELINE_PATHS:
        cca = aggs[p_name]["clean_control_all"]
        ccp = aggs[p_name]["clean_control_v34_probe_true"]
        lines.append(
            f"| `{p_name}` | {cca.get('n')} | {cca.get('mae')} | {cca.get('s2_fp')} "
            f"| {ccp.get('n')} ({ccp.get('unmasked_n')}) | {ccp.get('mae')} | {ccp.get('unmasked_mae')} "
            f"| {ccp.get('s1_changed')} | {ccp.get('s2_fp')} |"
        )

    lines.extend(["", "## Per-Regime Breakdown (`s1_then_s2`)", ""])
    lines.append("| Regime | n | Masked | FIQA | MAE | ArcFace Cos | Pred Mask Rate | Area % |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for reg, rdata in sorted(aggs["s1_then_s2"]["by_regime"].items()):
        is_m = rdata.get("outside_mask_mae") is not None
        lines.append(
            f"| `{reg}` | {rdata.get('n')} | {is_m} | {rdata.get('fiqa')} "
            f"| {rdata.get('mae')} | {rdata.get('arcface_cos')} "
            f"| {rdata.get('pred_masked_rate')} | {rdata.get('mask_area_pct')} |"
        )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def _evaluate_path_outputs(
    *,
    path_name: str,
    case: Mapping[str, Any],
    gt_rgb: Any,
    deg_rgb: Any,
    out_rgb: Any,
    s2_ref_rgb: Optional[Any],
    mask_u8: Optional[Any],
    s1_info: Optional[Mapping[str, Any]],
    s2a_info: Optional[Mapping[str, Any]],
    s2b_info: Optional[Mapping[str, Any]],
    gt_emb: Optional[Any],
    deg_cos: Optional[float],
    arc_eval: Any,
) -> Dict[str, Any]:
    pix_gt = compute_pixel_metrics(gt_rgb, out_rgb)
    pix_in = compute_pixel_metrics(deg_rgb, out_rgb)
    fiqa = _score_fiqa(out_rgb)
    scrfd_det = False
    out_cos: Optional[float] = None
    if arc_eval is not None:
        scrfd_det, out_emb = arc_eval.embed(out_rgb)
        if not case["is_masked"]:
            out_cos = _cosine_sim(gt_emb, out_emb)
        else:
            out_cos = _cosine_sim(gt_emb, out_emb) if out_emb is not None else None

    is_flip, flip_reasons = (False, [])
    if not case["is_masked"]:
        is_flip, flip_reasons = is_catastrophic_id_flip(deg_cos, out_cos)

    row: Dict[str, Any] = {
        "case_id": case["case_id"],
        "regime": case["regime"],
        "is_masked": bool(case["is_masked"]),
        "is_clean_control": bool(case["is_clean_control"]),
        "v34_is_clean_control_probe": bool(case.get("v34_is_clean_control_probe", False)),
        "path": path_name,
        "fiqa": fiqa,
        "scrfd_detected": bool(scrfd_det),
        "arcface_cos_in": deg_cos,
        "arcface_cos": out_cos,
        "catastrophic_id_flip": is_flip,
        "catastrophic_id_flip_reasons": flip_reasons,
        "mae": pix_gt["mae"],
        "mae_255": pix_gt["mae_255"],
        "psnr_db": pix_gt["psnr_db"],
        "psnr_infinite": pix_gt["psnr_infinite"],
        "ssim7": pix_gt["ssim7"],
        "input_out_mae": pix_in["mae"],
        "outside_mask_changed_bytes": None,
        "outside_mask_mae": None,
        "outside_mask_ssim7": None,
        "mask_boundary_seam_discontinuity": None,
        "stage2b_outside_mask_changed_bytes": int(s2b_info.get("outside_mask_changed_bytes", 0)) if s2b_info else None,
        "auto_detected_pixels": int(s2a_info.get("auto_detected_pixels", 0)) if s2a_info else 0,
        "mask_area_pct": _safe_float(s2a_info.get("mask_area_pct")) if s2a_info else None,
        "face_roi_occlusion_pct": _safe_float(s2a_info.get("face_roi_occlusion_pct")) if s2a_info else None,
        "visibility_rejected": bool(s2a_info.get("visibility_rejected", False)) if s2a_info else False,
        "mask_review_required": bool(s2a_info.get("mask_review_required", False)) if s2a_info else True,
        "stage2b_ran": bool(s2b_info.get("stage2b_ran", False)) if s2b_info else False,
        "stage2b_skip_reason": s2b_info.get("stage2b_skip_reason") if s2b_info else None,
        "stage1": dict(s1_info) if s1_info else None,
        "stage2a": dict(s2a_info) if s2a_info else None,
        "stage2b": dict(s2b_info) if s2b_info else None,
    }
    if mask_u8 is not None:
        # Masked exterior fidelity is measured against clean gt_rgb (never the degraded Stage 2B input).
        om_gt = compute_outside_mask_metrics(gt_rgb, out_rgb, mask_u8)
        row["outside_mask_pixels"] = om_gt["outside_mask_pixels"]
        row["outside_mask_mae"] = om_gt["outside_mask_mae"]
        row["outside_mask_ssim7"] = om_gt["outside_mask_ssim7"]
        if path_name != "s1_auto_only":
            row["mask_boundary_seam_discontinuity"] = compute_seam_discontinuity(out_rgb, mask_u8, ring_px=2)
    if s2_ref_rgb is not None and mask_u8 is not None:
        # Bit-exact Stage 2B preservation invariant is strictly checked against the Stage 2B input canvas.
        om_s2 = compute_outside_mask_metrics(s2_ref_rgb, out_rgb, mask_u8)
        row["outside_mask_changed_bytes"] = om_s2["outside_mask_changed_bytes"]
    return row


def run_audit(args: argparse.Namespace) -> Dict[str, Any]:
    _ensure_paths()
    import numpy as np
    import torch
    from implementation.fiqa_scorer import reset_fiqa_cache

    progress_log = Path(args.progress_log) if args.progress_log else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    masks_dir = out_dir / "masks"

    t_start = time.monotonic()
    _log_progress(
        f"AUDIT_START round={args.round_label} device={args.device} manifest={args.cohort_manifest}",
        progress_log,
    )

    # 1. Fail-closed pinned SHA-256 verification
    weight_report = verify_pinned_weights(repo_root=REPO_ROOT)
    _log_progress("PINNED_SHA256_VERIFIED (all 5 required weights + optional check)", progress_log)

    # 2. Load cohort manifest
    cohort_meta, cases = load_cohort_cases(Path(args.cohort_manifest), Path(args.cohort_dir))
    if args.limit is not None and args.limit > 0:
        cases = cases[: int(args.limit)]
    _log_progress(f"COHORT_LOADED cases={len(cases)}", progress_log)

    # 3. Warm CUDA/CPU models + evaluators
    device_str = args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")

    reset_fiqa_cache()
    fiqa_probe = _score_fiqa(np.full((256, 256, 3), 128, dtype=np.uint8))
    if fiqa_probe is None:
        raise RuntimeError(
            "FIQA preflight failed (ensure ediffiqa_tiny_jun2024.onnx is a regular ordinary file, not a symlink)."
        )
    _log_progress(f"FIQA_READY probe={fiqa_probe:.6f}", progress_log)

    arc_eval, arc_label = _build_arcface_evaluator(device_str)
    _log_progress(f"ARCFACE_READY evaluator={arc_label}", progress_log)

    cuda_v34_net = build_cuda_v34_net_adapter(device_str)
    _log_progress(f"STAGE1_V34_READY device={device_str}", progress_log)

    cuda_comp_adapter = build_cuda_completion_adapter(device_str)
    _log_progress(f"STAGE2B_R2_READY device={device_str}", progress_log)

    # 4. Run 100 cases x 4 pipeline paths
    case_records: List[Dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        cid = case["case_id"]
        gt_rgb = _read_rgb256(case["gt_path"])
        deg_rgb = _read_rgb256(case["degraded_path"])

        gt_emb = None
        deg_cos: Optional[float] = None
        if arc_eval is not None:
            _, gt_emb = arc_eval.embed(gt_rgb)
            _, deg_emb = arc_eval.embed(deg_rgb)
            deg_cos = _cosine_sim(gt_emb, deg_emb)

        # Path A: Stage 1 Auto on degraded
        a_rgb, a_s1 = run_stage1_auto(deg_rgb, cuda_v34_net, device=device_str)

        # Path B: Stage 2A+2B on degraded
        b_mask, b_s2a = run_stage2a(deg_rgb)
        b_rgb, b_s2b = run_stage2b(deg_rgb, b_mask, b_s2a, cuda_comp_adapter)

        # Path C: Stage 2A+2B on Path A output
        c_mask, c_s2a = run_stage2a(a_rgb)
        c_rgb, c_s2b = run_stage2b(a_rgb, c_mask, c_s2a, cuda_comp_adapter)

        # Path D: Stage 1 Auto on Path B output
        d_rgb, d_s1 = run_stage1_auto(b_rgb, cuda_v34_net, device=device_str)

        # Persist per-case PNGs and masks
        c_img_dir = images_dir / cid
        c_msk_dir = masks_dir / cid
        _save_png_rgb(c_img_dir / "s1_auto_only.png", a_rgb)
        _save_png_rgb(c_img_dir / "s2_raw_only.png", b_rgb)
        _save_png_rgb(c_img_dir / "s1_then_s2.png", c_rgb)
        _save_png_rgb(c_img_dir / "s2_then_s1.png", d_rgb)
        _save_png_mask(c_msk_dir / "s2_raw_only_mask.png", b_mask)
        _save_png_mask(c_msk_dir / "s1_then_s2_mask.png", c_mask)
        _save_png_mask(c_msk_dir / "s2_then_s1_mask.png", b_mask)

        # Use c_mask (else b_mask, else empty mask) for Path A exterior GT fidelity comparison.
        a_eval_mask = c_mask if bool((c_mask > 0).any()) else (b_mask if bool((b_mask > 0).any()) else np.zeros((256, 256), dtype=np.uint8))
        paths_out = {
            "s1_auto_only": _evaluate_path_outputs(
                path_name="s1_auto_only",
                case=case,
                gt_rgb=gt_rgb,
                deg_rgb=deg_rgb,
                out_rgb=a_rgb,
                s2_ref_rgb=None,
                mask_u8=a_eval_mask,
                s1_info=a_s1,
                s2a_info=None,
                s2b_info=None,
                gt_emb=gt_emb,
                deg_cos=deg_cos,
                arc_eval=arc_eval,
            ),
            "s2_raw_only": _evaluate_path_outputs(
                path_name="s2_raw_only",
                case=case,
                gt_rgb=gt_rgb,
                deg_rgb=deg_rgb,
                out_rgb=b_rgb,
                s2_ref_rgb=deg_rgb,
                mask_u8=b_mask,
                s1_info=None,
                s2a_info=b_s2a,
                s2b_info=b_s2b,
                gt_emb=gt_emb,
                deg_cos=deg_cos,
                arc_eval=arc_eval,
            ),
            "s1_then_s2": _evaluate_path_outputs(
                path_name="s1_then_s2",
                case=case,
                gt_rgb=gt_rgb,
                deg_rgb=deg_rgb,
                out_rgb=c_rgb,
                s2_ref_rgb=a_rgb,
                mask_u8=c_mask,
                s1_info=a_s1,
                s2a_info=c_s2a,
                s2b_info=c_s2b,
                gt_emb=gt_emb,
                deg_cos=deg_cos,
                arc_eval=arc_eval,
            ),
            "s2_then_s1": _evaluate_path_outputs(
                path_name="s2_then_s1",
                case=case,
                gt_rgb=gt_rgb,
                deg_rgb=deg_rgb,
                out_rgb=d_rgb,
                # Path D runs Stage 1 AFTER Stage 2B; outside_mask_mae/ssim7 compare vs gt_rgb on b_mask==0,
                # while Stage 2B's own bit-exact preservation invariant is recorded via stage2b_outside_mask_changed_bytes.
                s2_ref_rgb=None,
                mask_u8=b_mask,
                s1_info=d_s1,
                s2a_info=b_s2a,
                s2b_info=b_s2b,
                gt_emb=gt_emb,
                deg_cos=deg_cos,
                arc_eval=arc_eval,
            ),
        }

        case_records.append(
            {
                "case_id": cid,
                "regime": case["regime"],
                "is_masked": bool(case["is_masked"]),
                "is_clean_control": bool(case["is_clean_control"]),
                "v34_is_clean_control_probe": bool(case.get("v34_is_clean_control_probe", False)),
                "arcface_cos_degraded": deg_cos,
                "paths": paths_out,
            }
        )

        if idx % 5 == 0 or idx == len(cases):
            elapsed = round(time.monotonic() - t_start, 2)
            _log_progress(
                f"PROGRESS {idx}/{len(cases)} ({case['regime']}) elapsed={elapsed}s",
                progress_log,
            )

    aggregates = aggregate_receipt(case_records)
    wall_sec = round(time.monotonic() - t_start, 2)
    receipt: Dict[str, Any] = {
        "schema": "e2e-100case-audit-receipt-v1",
        "round_label": str(args.round_label),
        "device": device_str,
        "case_count": len(case_records),
        "wall_clock_seconds": wall_sec,
        "cohort_manifest": str(args.cohort_manifest),
        "cohort_meta": cohort_meta,
        "arcface_evaluator": arc_label,
        "all_pinned_weights_verified": all(
            v.get("verified") is True for k, v in weight_report.items() if k in PINNED_SHA256
        ),
        "pinned_weights": weight_report,
        "aggregates": aggregates,
        "cases": case_records,
    }

    receipt_path = out_dir / f"receipt_{args.round_label}.json"
    summary_path = out_dir / f"summary_{args.round_label}.md"
    _atomic_write_json(receipt_path, receipt)
    summary_path.write_text(render_markdown_summary(receipt), encoding="utf-8")
    _log_progress(
        f"AUDIT_COMPLETE round={args.round_label} cases={len(case_records)} "
        f"wall={wall_sec}s receipt={receipt_path.name}",
        progress_log,
    )
    return receipt


def _validate_round_label(value: str) -> str:
    text = str(value or "").strip()
    if not _ROUND_LABEL_RE.match(text):
        raise argparse.ArgumentTypeError(
            f"Invalid --round-label {value!r}; expected match for {_ROUND_LABEL_RE.pattern} (e.g. r0, r1, r2, smoke)"
        )
    return text


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="E2E 100-Case x 4-Path Audit Runner (CUDA FP32 / CPU)")
    p.add_argument("--cohort-manifest", required=True, type=str)
    p.add_argument("--cohort-dir", required=True, type=str)
    p.add_argument("--out-dir", required=True, type=str)
    p.add_argument("--round-label", required=True, type=_validate_round_label)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--progress-log", type=str, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        run_audit(args)
    except Exception:
        if args.progress_log:
            _log_progress(
                f"AUDIT_FAILED\n{traceback.format_exc()}",
                Path(args.progress_log),
            )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
