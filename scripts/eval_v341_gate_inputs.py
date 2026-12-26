#!/usr/bin/env python3
"""Turnkey GPU/CPU CLI helper generating all gate_v341_candidate.py JSON inputs.

Bridges `train_v3.py --stage soup` (`v3_modules_ema.npz`) -> `scripts/gate_v341_candidate.py`
by producing exact schema-matched JSON receipts:
  - pixelation_candidate_receipt.json (and optional pixelation_baseline_receipt.json)
  - dev_syn_candidate.json & dev_syn_baseline.json (unwrapped eval_v3 dicts + ediffiqa_t)
  - dev_native_candidate.json & dev_native_baseline.json (unwrapped eval_v3 dicts + ediffiqa_t + central_laplacian)
  - identity_flip_guardrail.json ({"identity_flip": {"flips": int, "total": int}})
  - Optional 5-panel contact sheets (Input | GT | v0.3.8 | arm1_bspline_ddnm_075 | Candidate)

Zero-PyTorch dry-run (`--dry-run`) validates CLI flags, zero-leakage path guards,
path resolution, and exact `gate_v341_candidate` schema compatibility in < 1s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CANDIDATE_NPZ = ROOT / "outputs/codeformer_restoration_v341_pixelation/soup_v341/v3_modules_ema.npz"
DEFAULT_BASELINE_NPZ = ROOT / "integrated_app/models/implementation/v34_precond_modules.npz"
DEFAULT_CODEFORMER_PATH = ROOT / "integrated_app/models/implementation/codeformer.pth"
DEFAULT_COHORT_MANIFEST = ROOT / "outputs/pixelation_ablation_v1/cohort_manifest.json"
DEFAULT_ABLATION_V2_RECEIPT = ROOT / "outputs/pixelation_ablation_v2/ablation_v2_receipt.json"
DEFAULT_DEV_SYN_MANIFEST = ROOT / "outputs/codeformer_restoration_v3_eval/dev_syn_240/manifest.json"
DEFAULT_QMUL_JSON = ROOT / "outputs/cctv_native_development_v2/frozen_subset.json"
DEFAULT_CHOKEPOINT_JSON = ROOT / "outputs/cctv_chokepoint_native_development_v1/frozen_subset.json"
DEFAULT_PERCEPTUAL_DIR = ROOT / "outputs/codeformer_perceptual_assets_v1"
DEFAULT_ARCFACE_ONNX = Path("~/.insightface/models/buffalo_l/w600k_r50.onnx").expanduser()
DEFAULT_OUT_DIR = ROOT / "outputs/codeformer_restoration_v341_pixelation"

STRATA_ORDER: Tuple[str, ...] = (
    "Fine (P<=4)",
    "Medium (P=6-8)",
    "Fractional (P=4.5,7.5)",
    "Coarse (P=12-16)",
    "Compound (JPEG+Mosaic)",
)
CONTACT_STRATA_LABELS: Dict[str, str] = {
    "p4": "fine_p4",
    "p8": "medium_p8",
    "p16": "coarse_p16",
    "compound_jpeg_p8": "compound_jpeg_p8",
}

_FORBIDDEN_SUBSTRINGS = ("reserved_evaluation", "final_holdout", "p1e_s1")
_FINAL_TOKEN_RE = re.compile(r"(?i)(?:^|[/\\._-])final(?:$|[/\\._-])")


def _ensure_paths() -> None:
    """Keep integrated_app first for runtime.py relative imports, then repo root."""
    for p in (str(ROOT / "scripts"), str(ROOT), str(ROOT / "integrated_app")):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def _assert_no_forbidden_path(path: Optional[Path], label: str) -> None:
    """Fail-closed zero-leakage guard refusing FINAL / reserved_evaluation / final_holdout paths."""
    if path is None:
        return
    raw = str(path)
    low = raw.lower()
    if "FINAL" in raw:
        raise ValueError(f"[ZERO-LEAKAGE FAIL] {label} contains forbidden token 'FINAL': {raw}")
    for tok in _FORBIDDEN_SUBSTRINGS:
        if tok in low:
            raise ValueError(f"[ZERO-LEAKAGE FAIL] {label} contains forbidden token {tok!r}: {raw}")
    if _FINAL_TOKEN_RE.search(raw):
        raise ValueError(f"[ZERO-LEAKAGE FAIL] {label} matches forbidden FINAL segment: {raw}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_device_str(device_arg: str) -> str:
    if device_arg in ("cpu", "cuda"):
        return device_arg
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _mean_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(sum(clean) / len(clean)), 6) if clean else None


def _pct_opt(vals: Sequence[Optional[float]], q: float) -> Optional[float]:
    import numpy as np

    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(np.percentile(clean, q)), 2) if clean else None


def _floor_uint8(img_f: Any) -> Any:
    import numpy as np

    arr = np.asarray(img_f, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite float image encountered.")
    return np.floor(np.clip(arr, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)


def _compute_pixel_metrics(ref_rgb_u8: Any, del_rgb_u8: Any) -> Dict[str, Any]:
    """Compute MAE, MSE, PSNR (dB), and exact 7x7 uniform box-filter SSIM."""
    import cv2
    import numpy as np

    a = np.asarray(ref_rgb_u8, dtype=np.uint8).astype(np.float64) / 255.0
    b = np.asarray(del_rgb_u8, dtype=np.uint8).astype(np.float64) / 255.0
    err = a - b
    mae = float(np.abs(err).mean())
    mse = float(np.mean(err ** 2))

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
        "psnr_infinite": mse == 0.0,
        "ssim7": round(float(ssim.mean()), 6),
    }


def _cosine_similarity(e1: Any, e2: Any) -> Optional[float]:
    import numpy as np

    if e1 is None or e2 is None:
        return None
    n1 = float(np.linalg.norm(e1))
    n2 = float(np.linalg.norm(e2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return None
    val = float(np.dot(e1, e2) / (n1 * n2))
    return round(val, 6) if math.isfinite(val) else None


def _compute_block_consistency(pred_f32: Any, obs_f32: Any, grid_params: Optional[Dict[str, Any]], cell_avg_fn: Any) -> Dict[str, float]:
    import numpy as np

    if not isinstance(grid_params, dict):
        return {"block_consistency_mse": 0.0, "block_consistency_rmse": 0.0, "block_consistency_l2": 0.0}
    px = float(grid_params.get("period_x", grid_params.get("P_x", 0.0)) or 0.0)
    py = float(grid_params.get("period_y", grid_params.get("P_y", 0.0)) or 0.0)
    if px < 1.5 or py < 1.5:
        return {"block_consistency_mse": 0.0, "block_consistency_rmse": 0.0, "block_consistency_l2": 0.0}
    ax = cell_avg_fn(pred_f32, grid_params)
    ay = cell_avg_fn(obs_f32, grid_params)
    diff = (ax - ay).astype(np.float64)
    mse = float(np.mean(diff * diff))
    return {
        "block_consistency_mse": round(mse, 8),
        "block_consistency_rmse": round(math.sqrt(mse), 6),
        "block_consistency_l2": round(float(np.linalg.norm(diff)), 4),
    }


def _build_pixelation_embedder(arcface_onnx: Optional[Path], device: str, no_arcface: bool) -> Tuple[Any, str]:
    """Prefer WarmArcFaceEmbedder (buffalo_l CPUExecutionProvider) for apples-to-apples baseline parity."""
    if no_arcface:
        return None, "disabled"

    import cv2
    import numpy as np

    try:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(256, 256))

        class _InsightFaceEmbedder:
            def embed_rgb(self, rgb: Any) -> Any:
                bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                for scale in (1, 2):
                    im = bgr if scale == 1 else cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    padded = cv2.copyMakeBorder(im, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
                    faces = app.get(padded)
                    if faces:
                        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                        e = np.asarray(f.normed_embedding, dtype=np.float32)
                        n = float(np.linalg.norm(e))
                        if n > 1e-9 and np.isfinite(e).all():
                            return e / n
                return None

        return _InsightFaceEmbedder(), "insightface_buffalo_l_w600k_r50"
    except Exception as insight_exc:
        if arcface_onnx is not None and arcface_onnx.is_file():
            import torch
            from research.codeformer_restoration_v3.losses_v3 import DifferentiableArcFaceLoss

            af = DifferentiableArcFaceLoss(onnx_path=arcface_onnx, device=device)

            class _TorchArcFaceEmbedder:
                def embed_rgb(self, rgb: Any) -> Any:
                    arr = np.asarray(rgb, dtype=np.float32) / 255.0
                    t = torch.from_numpy(arr.transpose(2, 0, 1).copy()).float()[None].to(device)
                    with torch.no_grad():
                        emb, valid = af.embed(t)
                    if valid.any():
                        return emb[0].detach().cpu().numpy().astype(np.float32)
                    return None

            return _TorchArcFaceEmbedder(), f"differentiable_arcface_onnx_fallback ({type(insight_exc).__name__})"
        raise RuntimeError(
            f"ArcFace embedder unavailable (insightface failed: {insight_exc}; "
            f"onnx missing: {arcface_onnx}). Install insightface, pass --arcface-onnx, or pass --no-arcface."
        ) from insight_exc


def _aggregate_pixelation_records(records: Sequence[Mapping[str, Any]], arm_name: str) -> Dict[str, Any]:
    if not records:
        return {}
    fr_vals = [r.get("identity_cosine") for r in records]
    return {
        arm_name: {
            "n": len(records),
            "mae": _mean_opt([r.get("mae") for r in records]),
            "mae_255": _mean_opt([r.get("mae_255") for r in records]),
            "psnr_db": _mean_opt([r.get("psnr_db") for r in records if not r.get("psnr_infinite")]),
            "ssim7": _mean_opt([r.get("ssim7") for r in records]),
            "block_consistency_mse": _mean_opt([r.get("block_consistency_mse") for r in records]),
            "block_consistency_rmse": _mean_opt([r.get("block_consistency_rmse") for r in records]),
            "block_consistency_l2": _mean_opt([r.get("block_consistency_l2") for r in records]),
            "block_consistency_mse_blind": _mean_opt([r.get("block_consistency_mse_blind") for r in records]),
            "block_consistency_l2_blind": _mean_opt([r.get("block_consistency_l2_blind") for r in records]),
            "edge_ringing_index": _mean_opt([r.get("edge_ringing_index") for r in records]),
            "ediffiqa_t": _mean_opt([r.get("ediffiqa_t") for r in records]),
            "identity_cosine": _mean_opt(fr_vals),
            "fr_detected": sum(1 for v in fr_vals if v is not None),
            "fr_total": len(records),
            "prep_ms_p50": _pct_opt([r.get("prep_ms") for r in records], 50),
            "prep_ms_p95": _pct_opt([r.get("prep_ms") for r in records], 95),
            "v34_ms_p50": _pct_opt([r.get("v34_ms") for r in records], 50),
            "v34_ms_p95": _pct_opt([r.get("v34_ms") for r in records], 95),
            "detect_jpeg_ms_p50": _pct_opt([r.get("detect_jpeg_ms") for r in records], 50),
            "detect_jpeg_ms_p95": _pct_opt([r.get("detect_jpeg_ms") for r in records], 95),
            "ddnm_post_only_ms_p50": _pct_opt([r.get("ddnm_post_only_ms") for r in records], 50),
            "ddnm_post_only_ms_p95": _pct_opt([r.get("ddnm_post_only_ms") for r in records], 95),
            "post_ms_p50": _pct_opt([r.get("post_ms") for r in records], 50),
            "post_ms_p95": _pct_opt([r.get("post_ms") for r in records], 95),
            "total_ms_p50": _pct_opt([r.get("total_ms") for r in records], 50),
            "total_ms_p95": _pct_opt([r.get("total_ms") for r in records], 95),
        }
    }


def _render_5panel_contact_sheet(
    out_path: Path,
    panels: Sequence[Tuple[str, Any]],
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    out_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    tile_w, tile_h = panels[0][1].shape[1], panels[0][1].shape[0]
    pad = 12
    hdr = 34
    cw = len(panels) * tile_w + (len(panels) + 1) * pad
    ch = tile_h + hdr + 2 * pad
    sheet = Image.new("RGB", (cw, ch), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, (lbl, arr) in enumerate(panels):
        x = pad + idx * (tile_w + pad)
        draw.text((x, pad - 2 if "\n" in lbl else pad), lbl, fill=(240, 240, 245), font=font)
        sheet.paste(Image.fromarray(arr), (x, pad + hdr))
    sheet.save(out_path, format="PNG")


def _load_v34_model(codeformer_path: Path, npz_path: Path, device: str) -> Any:
    from research.codeformer_restoration_v3.architecture_v3 import (
        CodeFormerV3Restorer,
        detect_v3_npz_variant,
        load_v3_npz,
    )

    variant = detect_v3_npz_variant(npz_path)
    if variant != "v34":
        raise ValueError(f"Expected V3.4 NPZ variant 'v34', got {variant!r} at {npz_path}")
    model = CodeFormerV3Restorer(codeformer_weights_path=codeformer_path, arch_variant=variant).to(device)
    load_v3_npz(npz_path, model=model)
    model.eval()
    return model


def _run_pixelation_cohort(
    *,
    model: Any,
    npz_path: Path,
    codeformer_path: Path,
    cohort_manifest_path: Path,
    arm_name: str,
    device: str,
    embedder: Any,
    fr_backbone: str,
    contact_sheets_dir: Optional[Path] = None,
    max_cases: Optional[int] = None,
) -> Dict[str, Any]:
    """Run frozen 88-case pixelation cohort through promoted runtime adaptive B-spline + DDNM v2."""
    import numpy as np
    from PIL import Image
    import torch
    from scipy.ndimage import gaussian_filter

    from implementation.fiqa_scorer import score_face_crops_fiqa
    from implementation.quality import compute_edge_ringing_index
    from implementation.runtime import (
        PIXELATION_PROMOTED_CONFIG,
        _cell_average_project_fast,
        apply_adaptive_ddnm_projection,
        detect_pixelation_jpeg_blockiness,
        estimate_pixelation_grid,
        prepare_pixelation_bspline,
    )

    manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
    cases = list(manifest.get("cases", []))
    if max_cases is not None:
        cases = cases[:max_cases]
    if not cases:
        raise RuntimeError(f"Pixelation cohort manifest contains 0 cases: {cohort_manifest_path}")

    first_id = manifest["identities"][0]["id"] if manifest.get("identities") else cases[0]["identity_id"]
    contact_targets = {(first_id, skey): lbl for skey, lbl in CONTACT_STRATA_LABELS.items()}
    saved_contact_sheets: List[str] = []

    records: List[Dict[str, Any]] = []
    jpeg_tp = jpeg_fn = jpeg_fp = jpeg_tn = 0
    pix_suspected_fp = 0
    jpeg_clean_fp = 0
    clean_any_fp = 0
    nonzero_mae_clean = 0
    clean_maes: List[float] = []
    id_flip_flips = 0
    id_flip_total = 0
    t_start = time.perf_counter()

    def _sync_cuda() -> None:
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    for case in cases:
        case_id = case["case_id"]
        is_clean = case.get("kind") == "clean" or case.get("stratum_group") == "Clean Controls"
        is_compound = case.get("kind") == "compound" or case.get("stratum_group") == "Compound (JPEG+Mosaic)"
        gt_path = ROOT / case["gt_path"]
        in_path = ROOT / case["input_path"]
        _assert_no_forbidden_path(gt_path, f"cohort gt_path ({case_id})")
        _assert_no_forbidden_path(in_path, f"cohort input_path ({case_id})")

        gt_rgb = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.uint8)
        obs_rgb = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.uint8)
        obs_f32 = obs_rgb.astype(np.float32) / np.float32(255.0)
        h, w = obs_rgb.shape[:2]
        full_mask = np.ones((h, w), dtype=bool)
        obs_grid_true = case.get("grid_params_true")

        t_g0 = time.perf_counter()
        est_grid = estimate_pixelation_grid(obs_rgb)
        grid_ms = (time.perf_counter() - t_g0) * 1000.0
        px_suspected = bool(est_grid.get("suspected", False))
        ddnm_grid = est_grid if est_grid.get("high_confidence", False) else None

        t_j0 = time.perf_counter()
        jpeg_diag = detect_pixelation_jpeg_blockiness(obs_rgb, ddnm_grid)
        det_ms = (time.perf_counter() - t_j0) * 1000.0
        jpeg_det = bool(jpeg_diag.get("jpeg_detected", False))

        if is_compound:
            if jpeg_det:
                jpeg_tp += 1
            else:
                jpeg_fn += 1
        else:
            if jpeg_det:
                jpeg_fp += 1
            else:
                jpeg_tn += 1

        # Honest clean-control routing: do NOT force clean_control=True; trust blind detector.
        if is_clean and not px_suspected and not jpeg_det:
            prep_ms = grid_ms + det_ms
            v34_ms = 0.0
            ddnm_ms = 0.0
            out_f32 = obs_f32.copy()
            out_u8 = obs_rgb.copy()
            pre_meta = {"prefilter": "blind_clean_noop", "jpeg_detected": False}
        else:
            t_pf = time.perf_counter()
            pre_u8, pre_meta = prepare_pixelation_bspline(
                obs_rgb,
                pixelation_detected=px_suspected or bool(ddnm_grid is not None),
                clean_control=False,
                grid_params=est_grid,
                jpeg_detected=jpeg_det,
            )
            pf_ms = (time.perf_counter() - t_pf) * 1000.0
            prep_ms = grid_ms + det_ms + pf_ms

            _sync_cuda()
            t_v0 = time.perf_counter()
            with torch.no_grad():
                cf_f32 = np.clip(
                    np.asarray(model.restore_canvas(pre_u8, observed_bool=full_mask, return_delivered=False), dtype=np.float32),
                    0.0,
                    1.0,
                )
            _sync_cuda()
            v34_ms = (time.perf_counter() - t_v0) * 1000.0

            t_d0 = time.perf_counter()
            if ddnm_grid is not None:
                out_f32, sigma_used = apply_adaptive_ddnm_projection(
                    cf_f32,
                    obs_rgb,
                    ddnm_grid,
                    jpeg_detected=jpeg_det,
                    bilateral_guard=True,
                )
                pre_meta = {**pre_meta, "sigma_used": sigma_used}
            else:
                out_f32 = cf_f32
            ddnm_ms = (time.perf_counter() - t_d0) * 1000.0
            out_u8 = _floor_uint8(out_f32)

        pm = _compute_pixel_metrics(gt_rgb, out_u8)
        bc_true = _compute_block_consistency(out_f32, obs_f32, obs_grid_true, _cell_average_project_fast)
        bc_blind = _compute_block_consistency(out_f32, obs_f32, ddnm_grid, _cell_average_project_fast)
        ring = float(compute_edge_ringing_index(out_u8))
        fiqa_val = score_face_crops_fiqa([out_u8])[0]

        cos_id: Optional[float] = None
        if embedder is not None:
            gt_emb = embedder.embed_rgb(gt_rgb)
            pred_emb = embedder.embed_rgb(out_u8)
            cos_id = _cosine_similarity(gt_emb, pred_emb)
            if not is_clean and gt_emb is not None and pred_emb is not None:
                obs_emb = embedder.embed_rgb(obs_rgb)
                obs_cos = _cosine_similarity(gt_emb, obs_emb)
                if obs_cos is not None and cos_id is not None:
                    id_flip_total += 1
                    if obs_cos > 0.45 and cos_id < 0.25:
                        id_flip_flips += 1

        if is_clean:
            clean_maes.append(float(pm["mae"]))
            if px_suspected:
                pix_suspected_fp += 1
            if jpeg_det:
                jpeg_clean_fp += 1
            if pm["mae"] > 0.0:
                nonzero_mae_clean += 1
            if px_suspected or jpeg_det or pm["mae"] > 0.0:
                clean_any_fp += 1

        cum_post_ms = det_ms + ddnm_ms
        rec = {
            "case_id": case_id,
            "stratum_key": case.get("stratum_key"),
            "stratum_group": case.get("stratum_group"),
            "kind": case.get("kind"),
            "jpeg_detected": jpeg_det,
            **pm,
            **bc_true,
            "block_consistency_mse_blind": bc_blind["block_consistency_mse"],
            "block_consistency_l2_blind": bc_blind["block_consistency_l2"],
            "edge_ringing_index": round(ring, 6),
            "ediffiqa_t": round(float(fiqa_val), 6) if fiqa_val is not None else None,
            "identity_cosine": cos_id,
            "prep_ms": round(prep_ms, 3),
            "v34_ms": round(v34_ms, 2),
            "detect_jpeg_ms": round(det_ms, 3),
            "ddnm_post_only_ms": round(ddnm_ms, 3),
            "post_ms": round(cum_post_ms, 3),
            "total_ms": round(prep_ms + v34_ms + ddnm_ms, 2),
            "post_meta": pre_meta,
        }
        records.append(rec)

        ck = (case.get("identity_id"), case.get("stratum_key"))
        if contact_sheets_dir is not None and ck in contact_targets:
            lbl = contact_targets[ck]
            # Panel 3: v0.3.8 Gaussian fallback
            p_est = float(est_grid.get("period_eff") or 4.0)
            sig0 = float(np.clip(0.45 * max(p_est, 2.5), 1.1, 7.2))
            pre0_u8 = np.clip(np.rint(gaussian_filter(obs_rgb.astype(np.float32), sigma=(sig0, sig0, 0.0))), 0, 255).astype(np.uint8)
            with torch.no_grad():
                arm0_f32 = np.clip(
                    np.asarray(model.restore_canvas(pre0_u8, observed_bool=full_mask, return_delivered=False), dtype=np.float32),
                    0.0,
                    1.0,
                )
            arm0_u8 = _floor_uint8(arm0_f32)
            # Panel 4: arm1_bspline_ddnm_075 (no JPEG blend_50, fixed sigma=0.75, no bilateral guard)
            bs_u8, _ = prepare_pixelation_bspline(
                obs_rgb,
                pixelation_detected=px_suspected or bool(ddnm_grid is not None),
                clean_control=False,
                grid_params=est_grid,
                jpeg_detected=False,
            )
            with torch.no_grad():
                bs_f32 = np.clip(
                    np.asarray(model.restore_canvas(bs_u8, observed_bool=full_mask, return_delivered=False), dtype=np.float32),
                    0.0,
                    1.0,
                )
            if ddnm_grid is not None:
                b075_f32, _ = apply_adaptive_ddnm_projection(
                    bs_f32,
                    obs_rgb,
                    ddnm_grid,
                    sigma=0.75,
                    jpeg_detected=False,
                    bilateral_guard=False,
                )
            else:
                b075_f32 = bs_f32
            b075_u8 = _floor_uint8(b075_f32)
            sheet_path = contact_sheets_dir / f"contact_{lbl}.png"
            _render_5panel_contact_sheet(
                sheet_path,
                [
                    ("Input", obs_rgb),
                    ("GT", gt_rgb),
                    ("v0.3.8", arm0_u8),
                    ("arm1_bspline_ddnm_075", b075_u8),
                    (f"Candidate: {arm_name}", out_u8),
                ],
            )
            saved_contact_sheets.append(str(sheet_path))

    degraded = [r for r in records if r.get("kind") != "clean" and r.get("stratum_group") != "Clean Controls"]
    clean_recs = [r for r in records if r.get("kind") == "clean" or r.get("stratum_group") == "Clean Controls"]

    aggregates: Dict[str, Any] = {}
    for sgroup in STRATA_ORDER:
        grp = [r for r in degraded if r.get("stratum_group") == sgroup]
        if grp:
            aggregates[sgroup] = _aggregate_pixelation_records(grp, arm_name)
    aggregates["All Degraded"] = _aggregate_pixelation_records(degraded, arm_name)
    aggregates["Clean Controls"] = _aggregate_pixelation_records(clean_recs, arm_name)

    prec = round(jpeg_tp / (jpeg_tp + jpeg_fp), 4) if (jpeg_tp + jpeg_fp) > 0 else None
    rec_rate = round(jpeg_tp / (jpeg_tp + jpeg_fn), 4) if (jpeg_tp + jpeg_fn) > 0 else None

    return {
        "schema_version": "2.0",
        "phase": "v341_pixelation_gate_eval",
        "wall_clock_seconds": round(time.perf_counter() - t_start, 2),
        "device": device,
        "dtype": "float32",
        "context_manager": "torch.no_grad()",
        "winner_arm": arm_name,
        "winning_config": dict(PIXELATION_PROMOTED_CONFIG),
        "fr_backbone": fr_backbone,
        "models": {
            "codeformer_base_sha256": _sha256_file(codeformer_path),
            "candidate_npz_path": str(npz_path),
            "candidate_npz_sha256": _sha256_file(npz_path),
        },
        "cohort_summary": {
            "manifest_path": str(cohort_manifest_path),
            "case_count": len(records),
            "degraded_count": len(degraded),
            "clean_control_count": len(clean_recs),
        },
        "clean_control_verification": {
            "winner_noop_mae": max(clean_maes) if clean_maes else None,
            "clean_fp_count": int(clean_any_fp),
            "pixelation_suspected_fp_count": int(pix_suspected_fp),
            "jpeg_clean_fp_count": int(jpeg_clean_fp),
            "nonzero_mae_clean_count": int(nonzero_mae_clean),
            "clean_total": len(clean_recs),
        },
        "jpeg_detector_diagnostics": {
            "tp": int(jpeg_tp),
            "fn": int(jpeg_fn),
            "fp": int(jpeg_fp),
            "tn": int(jpeg_tn),
            "precision": prec,
            "recall": rec_rate,
        },
        "identity_flip_stats": {
            "flips": int(id_flip_flips),
            "total": int(id_flip_total),
        },
        "contact_sheets": saved_contact_sheets,
        "aggregates": aggregates,
        "cases": records,
    }


def _inject_fiqa_ediffiqa_t(summary: Dict[str, Any], cases: Sequence[Dict[str, Any]], saved_imgs: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute eDifFIQA-T via fiqa_scorer.score_face_crops_fiqa on png_floor uint8 saved_imgs."""
    from implementation.fiqa_scorer import score_face_crops_fiqa

    ordered_imgs = [saved_imgs[c["id"]] for c in cases if c["id"] in saved_imgs]
    scores = score_face_crops_fiqa(ordered_imgs) if ordered_imgs else []
    valid = [float(s) for s in scores if s is not None and math.isfinite(float(s))]
    png_ov = summary.setdefault("png_floor", {}).setdefault("overall", {})
    png_ov["ediffiqa_t"] = round(float(sum(valid) / len(valid)), 6) if valid else None
    png_ov["fiqa_scored_count"] = len(valid)
    png_ov["fiqa_total_count"] = len(ordered_imgs)
    return summary


def _count_dev_syn_paired_flips(
    cases: Sequence[Dict[str, Any]],
    saved_imgs: Mapping[str, Any],
    arcface_model: Any,
    device: str,
    eval_v3_flips: int,
) -> Dict[str, Any]:
    """Count exact valid paired (input->gt, pred->gt) ArcFace pairs and flips on DEV-Syn."""
    import numpy as np
    from PIL import Image
    import torch
    from research.codeformer_restoration_v3.eval_v3 import _load_canvas_and_observed

    if arcface_model is None:
        return {"flips": 0, "total": 0, "eval_v3_reported_flips": int(eval_v3_flips)}

    flips = 0
    total = 0
    with torch.no_grad():
        for case in cases:
            if not case.get("paired") or not case.get("target_path"):
                continue
            pred_u8 = saved_imgs.get(case["id"])
            if pred_u8 is None:
                continue
            canvas_u8, obs = _load_canvas_and_observed(case)
            with Image.open(case["target_path"]) as tm:
                target_u8 = np.asarray(tm.convert("RGB"), dtype=np.uint8)
            t_t = torch.from_numpy(target_u8.astype(np.float32).transpose(2, 0, 1).copy() / 255.0)[None].to(device)
            in_t = torch.from_numpy(canvas_u8.astype(np.float32).transpose(2, 0, 1).copy() / 255.0)[None].to(device)
            p_t = torch.from_numpy(np.asarray(pred_u8, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0)[None].to(device)
            m_t = torch.from_numpy(obs.astype(np.float32))[None, None].to(device)
            ref_e, v_ref = arcface_model.embed(t_t)
            if not v_ref.any():
                continue
            in_e, v_in = arcface_model.embed(in_t * m_t + t_t * (1.0 - m_t))
            p_e, v_p = arcface_model.embed(p_t * m_t + t_t * (1.0 - m_t))
            if not (v_in.any() and v_p.any()):
                continue
            cos_in = float((in_e[0] * ref_e[0]).sum().clamp(-1.0, 1.0).item())
            cos_p = float((p_e[0] * ref_e[0]).sum().clamp(-1.0, 1.0).item())
            if math.isfinite(cos_in) and math.isfinite(cos_p):
                total += 1
                if cos_in > 0.45 and cos_p < 0.25:
                    flips += 1
    return {"flips": int(flips), "total": int(total), "eval_v3_reported_flips": int(eval_v3_flips)}


def _embed_native_cases_by_ref(
    cases: Sequence[Dict[str, Any]],
    img_map: Mapping[str, Any],
    arcface_model: Any,
    device: str,
) -> Dict[str, Dict[str, Any]]:
    """Compute valid ArcFace embeddings grouped by reference_id -> case_id."""
    from collections import defaultdict
    import numpy as np
    import torch

    out: Dict[str, Dict[str, Any]] = defaultdict(dict)
    with torch.no_grad():
        for case in cases:
            cid = case["id"]
            arr = img_map.get(cid)
            if arr is None:
                continue
            t = torch.from_numpy(np.asarray(arr, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0)[None].to(device)
            emb, valid = arcface_model.embed(t)
            if valid.any():
                out[str(case["reference_id"])][str(cid)] = emb[0].detach().cpu().numpy().astype(np.float32)
    return dict(out)


def _save_native_embeddings_cache(
    path: Path,
    embs_by_ref: Mapping[str, Mapping[str, Any]],
    baseline_npz_sha256: str,
) -> None:
    """Persist DEV-Native baseline ArcFace embeddings without pickle for --skip-dev-baseline parity."""
    import numpy as np

    rows: List[Tuple[str, str, Any]] = []
    for ref_id in sorted(embs_by_ref.keys()):
        case_map = embs_by_ref[ref_id]
        for cid in sorted(case_map.keys()):
            emb = np.asarray(case_map[cid], dtype=np.float32).reshape(-1)
            if emb.size > 0 and np.isfinite(emb).all():
                rows.append((str(ref_id), str(cid), emb))

    if rows:
        ref_ids = np.asarray([r for r, _, _ in rows], dtype=str)
        case_ids = np.asarray([c for _, c, _ in rows], dtype=str)
        embeddings = np.stack([e for _, _, e in rows], axis=0).astype(np.float32)
    else:
        ref_ids = np.empty((0,), dtype="<U1")
        case_ids = np.empty((0,), dtype="<U1")
        embeddings = np.empty((0, 0), dtype=np.float32)

    sha_arr = np.asarray([str(baseline_npz_sha256)], dtype=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez(
            f,
            ref_ids=ref_ids,
            case_ids=case_ids,
            embeddings=embeddings,
            baseline_npz_sha256=sha_arr,
        )


def _load_native_embeddings_cache(path: Path, expected_baseline_npz_sha256: str) -> Dict[str, Dict[str, Any]]:
    """Load and validate cached DEV-Native baseline ArcFace embeddings (allow_pickle=False)."""
    from collections import defaultdict
    import numpy as np

    required_keys = {"ref_ids", "case_ids", "embeddings", "baseline_npz_sha256"}
    with np.load(path, allow_pickle=False) as data:
        missing = required_keys - set(data.files)
        if missing:
            raise ValueError(f"DEV-Native baseline embeddings cache {path} missing keys: {sorted(missing)}")
        sha_arr = data["baseline_npz_sha256"]
        actual_sha = str(sha_arr.reshape(-1)[0]) if sha_arr.size >= 1 else ""
        if actual_sha != expected_baseline_npz_sha256:
            raise ValueError(
                f"DEV-Native baseline embeddings cache {path} SHA-256 mismatch: "
                f"cached={actual_sha!r}, expected={expected_baseline_npz_sha256!r}. "
                "Re-run without --skip-dev-baseline to regenerate baseline cache."
            )
        ref_ids = data["ref_ids"]
        case_ids = data["case_ids"]
        embeddings = data["embeddings"]

    if embeddings.ndim != 2 or not np.issubdtype(embeddings.dtype, np.floating) or not np.isfinite(embeddings).all():
        raise ValueError(f"DEV-Native baseline embeddings cache {path} contains invalid or non-finite embeddings.")
    if ref_ids.ndim != 1 or case_ids.ndim != 1 or len(ref_ids) != len(case_ids) or len(ref_ids) != embeddings.shape[0]:
        raise ValueError(f"DEV-Native baseline embeddings cache {path} has mismatched array lengths.")

    out: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for i in range(len(case_ids)):
        out[str(ref_ids[i])][str(case_ids[i])] = np.asarray(embeddings[i], dtype=np.float32)
    return dict(out)


def _count_native_same_id_flips(
    cases: Sequence[Dict[str, Any]],
    cand_imgs: Mapping[str, Any],
    base_imgs: Mapping[str, Any],
    arcface_model: Any,
    device: str,
    *,
    base_embs: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compare baseline vs candidate same-ID pair cosines on DEV-Native-CCTV."""
    import numpy as np

    if arcface_model is None or (base_embs is None and not base_imgs):
        return {"flips": 0, "total": 0}

    b_embs = (
        base_embs
        if base_embs is not None
        else _embed_native_cases_by_ref(cases, base_imgs, arcface_model, device)
    )
    if not b_embs:
        return {"flips": 0, "total": 0}
    c_embs = _embed_native_cases_by_ref(cases, cand_imgs, arcface_model, device)
    flips = 0
    total = 0
    for ref_id, b_map in b_embs.items():
        c_map = c_embs.get(ref_id, {})
        common_ids = sorted(set(b_map.keys()) & set(c_map.keys()))
        for i in range(len(common_ids)):
            for j in range(i + 1, len(common_ids)):
                k1, k2 = common_ids[i], common_ids[j]
                b_cos = float(np.dot(b_map[k1], b_map[k2]))
                c_cos = float(np.dot(c_map[k1], c_map[k2]))
                if math.isfinite(b_cos) and math.isfinite(c_cos):
                    total += 1
                    if b_cos > 0.45 and c_cos < 0.25:
                        flips += 1
    return {"flips": int(flips), "total": int(total)}


def _run_dry_run_schema_check(args: argparse.Namespace, out_dir: Path) -> int:
    """Validate CLI paths, zero-leakage guard, and gate_v341_candidate schema compatibility without PyTorch."""
    _ensure_paths()
    import gate_v341_candidate as gate

    synth_pix_cand = {
        "winner_arm": args.candidate_arm,
        "clean_control_verification": {"clean_fp_count": 0, "winner_noop_mae": 0.0},
        "aggregates": {
            "All Degraded": {args.candidate_arm: {"identity_cosine": 0.62, "mae": 0.029, "post_ms_p95": 180.0}},
            "Coarse (P=12-16)": {args.candidate_arm: {"edge_ringing_index": 0.38}},
            "Compound (JPEG+Mosaic)": {args.candidate_arm: {"ssim7": 0.752}},
            "Clean Controls": {args.candidate_arm: {"mae": 0.0}},
        },
    }
    synth_pix_base = {
        "winner_arm": args.baseline_arm,
        "aggregates": {
            "All Degraded": {args.baseline_arm: {"identity_cosine": 0.60, "mae": 0.031}},
            "Coarse (P=12-16)": {args.baseline_arm: {"edge_ringing_index": 0.40}},
            "Compound (JPEG+Mosaic)": {args.baseline_arm: {"ssim7": 0.745}},
            "Clean Controls": {args.baseline_arm: {"mae": 0.0}},
        },
    }
    synth_dev_syn_c = {"png_floor": {"overall": {"psnr_db": 28.1, "ssim7": 0.851, "arcface_cos": 0.802, "ediffiqa_t": 0.701}}}
    synth_dev_syn_b = {"png_floor": {"overall": {"psnr_db": 28.0, "ssim7": 0.850, "arcface_cos": 0.800, "ediffiqa_t": 0.700}}}
    synth_dev_nat_c = {"png_floor": {"overall": {"arcface_cos": 0.712, "ediffiqa_t": 0.612, "central_laplacian": 0.085}}, "same_id_arcface_cos_mean": 0.712}
    synth_dev_nat_b = {"png_floor": {"overall": {"arcface_cos": 0.710, "ediffiqa_t": 0.610}}, "same_id_arcface_cos_mean": 0.710}
    synth_flip = {"identity_flip": {"flips": 0, "total": 600}}

    c_pix, c_clean = gate._extract_pixelation_receipt_metrics(synth_pix_cand)
    b_pix, _ = gate._extract_pixelation_receipt_metrics(synth_pix_base)
    c_metrics = {
        "npz_schema": {"valid": True, "variant": "v34", "tensor_count": 344, "finite": True, "sha256": "0" * 64},
        "clean_control": c_clean,
        "identity_flip": gate._extract_identity_flip(synth_flip, synth_dev_nat_c, synth_dev_syn_c, synth_pix_cand),
        "pixelation": c_pix,
        "dev_syn": gate._extract_dev_metrics(synth_dev_syn_c),
        "dev_native": gate._extract_dev_metrics(synth_dev_nat_c),
    }
    b_metrics = {
        "npz_schema": {"valid": True, "variant": "v34", "tensor_count": 344, "finite": True, "sha256": "1" * 64},
        "pixelation": b_pix,
        "dev_syn": gate._extract_dev_metrics(synth_dev_syn_b),
        "dev_native": gate._extract_dev_metrics(synth_dev_nat_b),
    }
    gate_res = gate.evaluate_promotion_gate(c_metrics, b_metrics)
    if not gate_res["approved"]:
        raise RuntimeError(f"Dry-run schema self-check failed against gate_v341_candidate: {gate_res['reasons']}")

    contact_dir = args.contact_sheets_dir or ((out_dir / "contact_sheets") if (args.only_pixelation_benchmark or args.save_contact_sheets) else None)
    plan = {
        "dry_run": True,
        "torch_loaded": "torch" in sys.modules,
        "zero_leakage_guard": "passed",
        "gate_schema_check": "passed",
        "gate_checks_verified": sorted(gate_res["checks"].keys()),
        "mode": "only_pixelation_benchmark" if args.only_pixelation_benchmark else "full_gate_inputs",
        "device_requested": args.device,
        "threads": args.threads,
        "inputs": {
            "candidate_npz": {"path": str(args.candidate_npz), "exists": args.candidate_npz.is_file()},
            "baseline_npz": {"path": str(args.baseline_npz), "exists": args.baseline_npz.is_file()},
            "codeformer_path": {"path": str(args.codeformer_path), "exists": args.codeformer_path.is_file()},
            "cohort_manifest": {"path": str(args.cohort_manifest), "exists": args.cohort_manifest.is_file()},
            "ablation_v2_receipt": {"path": str(args.ablation_v2_receipt), "exists": args.ablation_v2_receipt.is_file()},
            "dev_syn_manifest": {"path": str(args.dev_syn_manifest), "exists": args.dev_syn_manifest.is_file()},
            "qmul_json": {"path": str(args.qmul_json), "exists": args.qmul_json.is_file()},
            "chokepoint_json": {"path": str(args.chokepoint_json), "exists": args.chokepoint_json.is_file()},
            "perceptual_dir": {"path": str(args.perceptual_dir), "exists": args.perceptual_dir.is_dir()},
            "arcface_onnx": {"path": str(args.arcface_onnx), "exists": args.arcface_onnx.is_file()},
        },
        "outputs": {
            "pixelation_candidate_json": str(out_dir / "pixelation_candidate_receipt.json"),
            "pixelation_baseline_json": str(out_dir / "pixelation_baseline_receipt.json") if args.eval_pixelation_baseline else str(args.ablation_v2_receipt),
            "dev_syn_candidate_json": None if args.only_pixelation_benchmark else str(out_dir / "dev_syn_candidate.json"),
            "dev_syn_baseline_json": None if args.only_pixelation_benchmark else str(out_dir / "dev_syn_baseline.json"),
            "dev_native_candidate_json": None if args.only_pixelation_benchmark else str(out_dir / "dev_native_candidate.json"),
            "dev_native_baseline_json": None if args.only_pixelation_benchmark else str(out_dir / "dev_native_baseline.json"),
            "dev_native_baseline_embeddings_npz": None if args.only_pixelation_benchmark else str(out_dir / "dev_native_baseline_embeddings.npz"),
            "identity_flip_json": None if args.only_pixelation_benchmark else str(out_dir / "identity_flip_guardrail.json"),
            "contact_sheets_dir": str(contact_dir) if contact_dir else None,
        },
    }
    print(json.dumps(plan, indent=2))
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_threads = max(1, int(os.environ.get("OMP_NUM_THREADS", "2") or "2"))
    p = argparse.ArgumentParser(description="Generate all gate_v341_candidate.py evaluation JSON inputs")
    p.add_argument("--candidate-npz", type=Path, default=DEFAULT_CANDIDATE_NPZ)
    p.add_argument("--baseline-npz", type=Path, default=DEFAULT_BASELINE_NPZ)
    p.add_argument("--codeformer-path", type=Path, default=DEFAULT_CODEFORMER_PATH)
    p.add_argument("--cohort-manifest", type=Path, default=DEFAULT_COHORT_MANIFEST)
    p.add_argument("--ablation-v2-receipt", type=Path, default=DEFAULT_ABLATION_V2_RECEIPT)
    p.add_argument("--dev-syn-manifest", type=Path, default=DEFAULT_DEV_SYN_MANIFEST)
    p.add_argument("--qmul-json", type=Path, default=DEFAULT_QMUL_JSON)
    p.add_argument("--qmul-crops-dir", type=Path, default=None)
    p.add_argument("--chokepoint-json", type=Path, default=DEFAULT_CHOKEPOINT_JSON)
    p.add_argument("--chokepoint-crops-dir", type=Path, default=None)
    p.add_argument("--perceptual-dir", type=Path, default=DEFAULT_PERCEPTUAL_DIR)
    p.add_argument("--arcface-onnx", type=Path, default=DEFAULT_ARCFACE_ONNX)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--contact-sheets-dir", type=Path, default=None)
    p.add_argument("--save-contact-sheets", action="store_true")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--threads", type=int, default=default_threads)
    p.add_argument("--only-pixelation-benchmark", action="store_true")
    p.add_argument("--eval-pixelation-baseline", action="store_true")
    p.add_argument("--skip-dev-baseline", action="store_true")
    p.add_argument("--candidate-arm", type=str, default="v341_adaptive_ddnm_v2")
    p.add_argument("--baseline-arm", type=str, default="v2g_f090_m080_c080_bilat_uf")
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--no-arcface", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.threads < 1:
        raise ValueError(f"--threads must be >= 1, got {args.threads}")

    # Fail-closed zero-leakage checks on ALL supplied paths (both --dry-run and live)
    for label, path in (
        ("--candidate-npz", args.candidate_npz),
        ("--baseline-npz", args.baseline_npz),
        ("--codeformer-path", args.codeformer_path),
        ("--cohort-manifest", args.cohort_manifest),
        ("--ablation-v2-receipt", args.ablation_v2_receipt),
        ("--dev-syn-manifest", args.dev_syn_manifest),
        ("--qmul-json", args.qmul_json),
        ("--qmul-crops-dir", args.qmul_crops_dir),
        ("--chokepoint-json", args.chokepoint_json),
        ("--chokepoint-crops-dir", args.chokepoint_crops_dir),
        ("--perceptual-dir", args.perceptual_dir),
        ("--arcface-onnx", args.arcface_onnx),
        ("--out-dir", args.out_dir),
        ("--contact-sheets-dir", args.contact_sheets_dir),
    ):
        _assert_no_forbidden_path(path, label)

    if args.dry_run:
        return _run_dry_run_schema_check(args, args.out_dir)

    _ensure_paths()
    import torch

    device = _resolve_device_str(args.device)
    if device == "cpu":
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    for req_label, req_path in (
        ("--candidate-npz", args.candidate_npz),
        ("--codeformer-path", args.codeformer_path),
        ("--cohort-manifest", args.cohort_manifest),
    ):
        if not req_path.is_file():
            raise FileNotFoundError(f"Missing required {req_label}: {req_path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    contact_dir = args.contact_sheets_dir
    if contact_dir is None and (args.only_pixelation_benchmark or args.save_contact_sheets):
        contact_dir = args.out_dir / "contact_sheets"

    cand_model = _load_v34_model(args.codeformer_path, args.candidate_npz, device)
    pix_embedder, fr_backbone = _build_pixelation_embedder(args.arcface_onnx, device, args.no_arcface)

    print(f"[EVAL V3.4.1] Running 88-case pixelation benchmark on {device} (candidate={args.candidate_npz.name})...")
    pix_cand = _run_pixelation_cohort(
        model=cand_model,
        npz_path=args.candidate_npz,
        codeformer_path=args.codeformer_path,
        cohort_manifest_path=args.cohort_manifest,
        arm_name=args.candidate_arm,
        device=device,
        embedder=pix_embedder,
        fr_backbone=fr_backbone,
        contact_sheets_dir=contact_dir,
        max_cases=args.max_cases,
    )
    pix_cand_path = args.out_dir / "pixelation_candidate_receipt.json"
    _write_json(pix_cand_path, pix_cand)
    print(f"[EVAL V3.4.1] Wrote {pix_cand_path}")

    need_pix_base = args.eval_pixelation_baseline or (not args.ablation_v2_receipt.is_file())
    if need_pix_base:
        if not args.baseline_npz.is_file():
            raise FileNotFoundError(f"Missing --baseline-npz for pixelation baseline eval: {args.baseline_npz}")
        base_model_pix = _load_v34_model(args.codeformer_path, args.baseline_npz, device)
        print(f"[EVAL V3.4.1] Running 88-case pixelation baseline on {device} ({args.baseline_npz.name})...")
        pix_base = _run_pixelation_cohort(
            model=base_model_pix,
            npz_path=args.baseline_npz,
            codeformer_path=args.codeformer_path,
            cohort_manifest_path=args.cohort_manifest,
            arm_name=args.baseline_arm,
            device=device,
            embedder=pix_embedder,
            fr_backbone=fr_backbone,
            contact_sheets_dir=None,
            max_cases=args.max_cases,
        )
        pix_base_path = args.out_dir / "pixelation_baseline_receipt.json"
        _write_json(pix_base_path, pix_base)
        print(f"[EVAL V3.4.1] Wrote {pix_base_path}")
        del base_model_pix

    if args.only_pixelation_benchmark:
        all_deg = pix_cand["aggregates"].get("All Degraded", {}).get(args.candidate_arm, {})
        coarse = pix_cand["aggregates"].get("Coarse (P=12-16)", {}).get(args.candidate_arm, {})
        comp = pix_cand["aggregates"].get("Compound (JPEG+Mosaic)", {}).get(args.candidate_arm, {})
        cc = pix_cand["clean_control_verification"]
        print(
            json.dumps(
                {
                    "mode": "only_pixelation_benchmark",
                    "pixelation_candidate_receipt": str(pix_cand_path),
                    "all_degraded": all_deg,
                    "coarse_ringing": coarse.get("edge_ringing_index"),
                    "compound_ssim7": comp.get("ssim7"),
                    "clean_control_verification": cc,
                    "contact_sheets": pix_cand.get("contact_sheets", []),
                },
                indent=2,
            )
        )
        return 0

    # Full gate-input generation: DEV-Syn + DEV-Native-CCTV + Identity-Flip Guardrail
    from research.codeformer_restoration_v3.eval_v3 import (
        evaluate_runner_on_cases,
        load_dev_native_cctv,
        load_dev_syn,
        make_v3_runner,
    )
    from research.codeformer_restoration_v3.losses_v3 import DifferentiableArcFaceLoss, load_frozen_lpips

    if not args.dev_syn_manifest.is_file():
        raise FileNotFoundError(f"Missing --dev-syn-manifest: {args.dev_syn_manifest}")
    if not args.baseline_npz.is_file():
        raise FileNotFoundError(f"Missing --baseline-npz: {args.baseline_npz}")

    lpips_model = None
    if not args.no_lpips:
        if not (args.perceptual_dir / "vgg16_features.pth").is_file() or not (args.perceptual_dir / "lpips_vgg_v01.pth").is_file():
            raise FileNotFoundError(f"Missing LPIPS weights in --perceptual-dir: {args.perceptual_dir}")
        lpips_model = load_frozen_lpips(args.perceptual_dir, device=device)

    arcface_model = None
    if not args.no_arcface:
        if not args.arcface_onnx.is_file():
            raise FileNotFoundError(f"Missing --arcface-onnx: {args.arcface_onnx}")
        arcface_model = DifferentiableArcFaceLoss(onnx_path=args.arcface_onnx, device=device)

    dev_syn_cases = load_dev_syn(args.dev_syn_manifest)
    dev_native_cases = load_dev_native_cctv(
        qmul_json=args.qmul_json,
        chokepoint_json=args.chokepoint_json,
        qmul_crops_dir=args.qmul_crops_dir,
        chokepoint_crops_dir=args.chokepoint_crops_dir,
    )
    if args.max_cases is not None:
        dev_syn_cases = dev_syn_cases[: args.max_cases]
        dev_native_cases = dev_native_cases[: args.max_cases]
    if not dev_syn_cases:
        raise RuntimeError(f"DEV-Syn cohort loaded 0 cases from {args.dev_syn_manifest}")
    if not dev_native_cases:
        raise RuntimeError(
            "DEV-Native-CCTV cohort loaded 0 cases. Pass --qmul-json/--qmul-crops-dir "
            "and/or --chokepoint-json/--chokepoint-crops-dir."
        )

    cand_runner = make_v3_runner(cand_model)
    print(f"[EVAL V3.4.1] Evaluating candidate on DEV-Syn ({len(dev_syn_cases)} cases)...")
    ds_cand, ds_cand_imgs = evaluate_runner_on_cases(
        cand_runner,
        dev_syn_cases,
        lpips_model=lpips_model,
        arcface_model=arcface_model,
        device=device,
        save_outputs_for_sheet=True,
    )
    _inject_fiqa_ediffiqa_t(ds_cand, dev_syn_cases, ds_cand_imgs)
    _write_json(args.out_dir / "dev_syn_candidate.json", ds_cand)

    print(f"[EVAL V3.4.1] Evaluating candidate on DEV-Native-CCTV ({len(dev_native_cases)} cases)...")
    dn_cand, dn_cand_imgs = evaluate_runner_on_cases(
        cand_runner,
        dev_native_cases,
        lpips_model=None,
        arcface_model=arcface_model,
        device=device,
        save_outputs_for_sheet=True,
    )
    _inject_fiqa_ediffiqa_t(dn_cand, dev_native_cases, dn_cand_imgs)
    _write_json(args.out_dir / "dev_native_candidate.json", dn_cand)

    ds_base_path = args.out_dir / "dev_syn_baseline.json"
    dn_base_path = args.out_dir / "dev_native_baseline.json"
    dn_base_emb_path = args.out_dir / "dev_native_baseline_embeddings.npz"
    dn_base_imgs: Dict[str, Any] = {}
    dn_base_embs: Optional[Dict[str, Dict[str, Any]]] = None
    skip_baseline = bool(args.skip_dev_baseline and ds_base_path.is_file() and dn_base_path.is_file())
    if skip_baseline:
        if arcface_model is not None:
            if not dn_base_emb_path.is_file():
                raise ValueError(
                    f"--skip-dev-baseline requires cached DEV-Native baseline ArcFace embeddings at "
                    f"{dn_base_emb_path} to compute identity_flip_guardrail.json fail-closed. "
                    "Re-run without --skip-dev-baseline to generate the baseline JSONs and embedding cache."
                )
            base_sha = _sha256_file(args.baseline_npz)
            dn_base_embs = _load_native_embeddings_cache(dn_base_emb_path, base_sha)
            print(f"[EVAL V3.4.1] Loaded cached DEV-Native baseline embeddings from {dn_base_emb_path}")
    else:
        base_model = _load_v34_model(args.codeformer_path, args.baseline_npz, device)
        base_runner = make_v3_runner(base_model)
        print(f"[EVAL V3.4.1] Evaluating baseline on DEV-Syn ({len(dev_syn_cases)} cases)...")
        ds_base, ds_base_imgs = evaluate_runner_on_cases(
            base_runner,
            dev_syn_cases,
            lpips_model=lpips_model,
            arcface_model=arcface_model,
            device=device,
            save_outputs_for_sheet=True,
        )
        _inject_fiqa_ediffiqa_t(ds_base, dev_syn_cases, ds_base_imgs)
        _write_json(ds_base_path, ds_base)

        print(f"[EVAL V3.4.1] Evaluating baseline on DEV-Native-CCTV ({len(dev_native_cases)} cases)...")
        dn_base, dn_base_imgs = evaluate_runner_on_cases(
            base_runner,
            dev_native_cases,
            lpips_model=None,
            arcface_model=arcface_model,
            device=device,
            save_outputs_for_sheet=True,
        )
        _inject_fiqa_ediffiqa_t(dn_base, dev_native_cases, dn_base_imgs)
        _write_json(dn_base_path, dn_base)
        if arcface_model is not None:
            base_sha = _sha256_file(args.baseline_npz)
            dn_base_embs = _embed_native_cases_by_ref(dev_native_cases, dn_base_imgs, arcface_model, device)
            _save_native_embeddings_cache(dn_base_emb_path, dn_base_embs, base_sha)
            print(f"[EVAL V3.4.1] Wrote {dn_base_emb_path}")
        del base_model

    ev3_ds_flips = int(ds_cand.get("png_floor", {}).get("overall", {}).get("catastrophic_id_flips") or 0)
    ds_flip_stats = _count_dev_syn_paired_flips(dev_syn_cases, ds_cand_imgs, arcface_model, device, ev3_ds_flips)
    pix_flip_stats = pix_cand.get("identity_flip_stats", {"flips": 0, "total": 0})
    nat_flip_stats = _count_native_same_id_flips(
        dev_native_cases,
        dn_cand_imgs,
        dn_base_imgs,
        arcface_model,
        device,
        base_embs=dn_base_embs,
    )

    total_flips = int(ds_flip_stats["flips"]) + int(pix_flip_stats["flips"]) + int(nat_flip_stats["flips"])
    total_pairs = int(ds_flip_stats["total"]) + int(pix_flip_stats["total"]) + int(nat_flip_stats["total"])

    flip_payload = {
        "identity_flip": {
            "flips": total_flips,
            "total": total_pairs,
        },
        "meets_min_total_600": bool(total_pairs >= 600),
        "breakdown": {
            "dev_syn_paired": ds_flip_stats,
            "pixelation_degraded_paired": pix_flip_stats,
            "dev_native_same_id_base_vs_cand": nat_flip_stats,
        },
        "note": (
            "Exact measured paired counts across DEV-Syn, pixelation degraded cohort, and DEV-Native-CCTV same-ID pairs. "
            "Never fabricated; gate_v341_candidate.py requires flips==0 and total>=600."
        ),
    }
    flip_path = args.out_dir / "identity_flip_guardrail.json"
    _write_json(flip_path, flip_payload)
    if total_pairs < 600:
        print(
            f"[EVAL V3.4.1 WARN] identity_flip total={total_pairs} < 600; "
            "gate_v341_candidate.py will reject fail-closed until >= 600 valid pairs are provided.",
            file=sys.stderr,
        )
    print(f"[EVAL V3.4.1] Done -> {args.out_dir} (identity_flip={total_flips}/{total_pairs})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
