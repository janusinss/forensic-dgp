#!/usr/bin/env python3
"""Fail-closed promotion gate for V3.4.1 pixelation-aware preconditioner candidates.

Evaluates a candidate `v34_precond_modules.npz` against production `v3.4 + adaptive B-spline + DDNM`
on:
  (a) 88-case pixelation benchmark (`outputs/pixelation_ablation_v1/cohort_manifest.json`)
  (b) DEV-Syn & DEV-Native-CCTV evaluation receipts

Exposes pure unit-testable:
    evaluate_promotion_gate(candidate_metrics, baseline_metrics, *, thresholds=None) -> dict

Expected metric schema (all numeric checks fail-closed if missing or non-finite):
  candidate_metrics = {
      "npz_schema": {"valid": True, "variant": "v34", "tensor_count": 344, "finite": True, "sha256": "..."},
      "clean_control": {"mae": 0.0, "fp_count": 0},
      "identity_flip": {"flips": 0, "total": 600},
      "pixelation": {
          "all_degraded": {"arcface_cos": float, "mae": float},
          "coarse_ringing": float,
          "compound_ssim7": float,
      },
      "dev_syn": {"psnr_db": float, "ssim7": float, "arcface_cos": float, "fiqa": float},
      "dev_native": {"arcface_cos": float, "fiqa": float, "central_laplacian": float (optional)},
  }
  baseline_metrics = {
      "pixelation": {"all_degraded": {"arcface_cos": float, "mae": float}},
      "dev_syn": {"psnr_db": float, "ssim7": float, "arcface_cos": float, "fiqa": float},
      "dev_native": {"arcface_cos": float, "fiqa": float},
  }
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_GATE_THRESHOLDS: Dict[str, Any] = {
    "expected_variant": "v34",
    "expected_tensor_count": 344,
    "clean_control_mae_max": 0.0,
    "clean_fp_max": 0,
    "identity_flip_max": 0,
    "identity_flip_min_total": 600,
    "coarse_ringing_max": 0.4151,
    "compound_ssim7_min": 0.7430,
    "pixelation_arcface_min_gain": 0.0,
    "pixelation_mae_min_drop": 0.0,
    "dev_syn_psnr_tol": 0.15,
    "dev_syn_ssim7_tol": 0.005,
    "dev_syn_arcface_tol": 0.005,
    "dev_syn_fiqa_tol": 0.005,
    "dev_native_arcface_tol": 0.005,
    "dev_native_fiqa_tol": 0.005,
    "dev_native_psnr_tol": 0.15,
    "dev_native_ssim7_tol": 0.005,
    "dev_native_lap_min": 0.065,
    "dev_native_lap_max": 0.115,
}


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _finite_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f != math.floor(f):
        return None
    return int(f)


def _dig(obj: Any, *keys: str) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _record_check(
    checks: Dict[str, Dict[str, Any]],
    reasons: List[str],
    name: str,
    passed: bool,
    detail: Dict[str, Any],
    fail_reason: str,
) -> None:
    checks[name] = {"passed": bool(passed), **detail}
    if not passed:
        reasons.append(fail_reason)


def evaluate_promotion_gate(
    candidate_metrics: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    *,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Pure fail-closed promotion gate returning `{"approved": bool, "reasons": [...], "checks": {...}}`."""
    thr = dict(DEFAULT_GATE_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    checks: Dict[str, Dict[str, Any]] = {}
    reasons: List[str] = []

    # 1. Exact V3.4 NPZ schema & finite FP32 check
    schema = candidate_metrics.get("npz_schema")
    if isinstance(schema, Mapping):
        s_valid = bool(schema.get("valid") is True)
        s_var = str(schema.get("variant", ""))
        s_cnt = _finite_int(schema.get("tensor_count"))
        s_fin = bool(schema.get("finite") is True)
        ok_schema = (
            s_valid
            and s_fin
            and s_var == str(thr["expected_variant"])
            and s_cnt == int(thr["expected_tensor_count"])
        )
        _record_check(
            checks,
            reasons,
            "npz_schema",
            ok_schema,
            {"variant": s_var, "tensor_count": s_cnt, "finite": s_fin, "valid": s_valid},
            f"npz_schema failed: expected valid finite {thr['expected_variant']} with {thr['expected_tensor_count']} tensors, got variant={s_var!r} count={s_cnt} finite={s_fin} valid={s_valid}",
        )
    else:
        _record_check(
            checks,
            reasons,
            "npz_schema",
            False,
            {"error": "missing"},
            "npz_schema failed: missing candidate npz_schema validation block",
        )

    # 2. Clean-control MAE == 0.00000 & 0 clean FP
    cc_mae = _finite_float(_dig(candidate_metrics, "clean_control", "mae"))
    cc_fp = _finite_int(_dig(candidate_metrics, "clean_control", "fp_count"))
    cc_ok = (
        cc_mae is not None
        and cc_fp is not None
        and 0.0 <= cc_mae <= float(thr["clean_control_mae_max"])
        and 0 <= cc_fp <= int(thr["clean_fp_max"])
    )
    _record_check(
        checks,
        reasons,
        "clean_control",
        cc_ok,
        {"mae": cc_mae, "fp_count": cc_fp, "mae_max": thr["clean_control_mae_max"], "fp_max": thr["clean_fp_max"]},
        f"clean_control failed: mae={cc_mae} (max {thr['clean_control_mae_max']}), fp_count={cc_fp} (max {thr['clean_fp_max']})",
    )

    # 3. 0/600 identity-flip guardrail
    flips = _finite_int(_dig(candidate_metrics, "identity_flip", "flips"))
    flip_total = _finite_int(_dig(candidate_metrics, "identity_flip", "total"))
    flip_ok = (
        flips is not None
        and flip_total is not None
        and flip_total >= int(thr["identity_flip_min_total"])
        and 0 <= flips <= int(thr["identity_flip_max"])
    )
    _record_check(
        checks,
        reasons,
        "identity_flip_guardrail",
        flip_ok,
        {
            "flips": flips,
            "total": flip_total,
            "max_flips": thr["identity_flip_max"],
            "min_total": thr["identity_flip_min_total"],
        },
        f"identity_flip_guardrail failed: flips={flips}/{flip_total} (requires <={thr['identity_flip_max']} over >={thr['identity_flip_min_total']} pairs)",
    )

    # 4. Pixelation benchmark: strict win on ArcFace & MAE, coarse ringing <= cap, compound SSIM7 >= 0.7430
    c_pix_arc = _finite_float(_dig(candidate_metrics, "pixelation", "all_degraded", "arcface_cos"))
    b_pix_arc = _finite_float(_dig(baseline_metrics, "pixelation", "all_degraded", "arcface_cos"))
    min_arc_gain = float(thr["pixelation_arcface_min_gain"])
    pix_arc_ok = c_pix_arc is not None and b_pix_arc is not None and (c_pix_arc - b_pix_arc) > min_arc_gain
    _record_check(
        checks,
        reasons,
        "pixelation_all_degraded_arcface",
        pix_arc_ok,
        {"candidate": c_pix_arc, "baseline": b_pix_arc, "min_gain_strict": min_arc_gain},
        f"pixelation_all_degraded_arcface failed: candidate={c_pix_arc} must strictly exceed baseline={b_pix_arc} by >{min_arc_gain}",
    )

    c_pix_mae = _finite_float(_dig(candidate_metrics, "pixelation", "all_degraded", "mae"))
    b_pix_mae = _finite_float(_dig(baseline_metrics, "pixelation", "all_degraded", "mae"))
    min_mae_drop = float(thr["pixelation_mae_min_drop"])
    pix_mae_ok = c_pix_mae is not None and b_pix_mae is not None and (b_pix_mae - c_pix_mae) > min_mae_drop
    _record_check(
        checks,
        reasons,
        "pixelation_all_degraded_mae",
        pix_mae_ok,
        {"candidate": c_pix_mae, "baseline": b_pix_mae, "min_drop_strict": min_mae_drop},
        f"pixelation_all_degraded_mae failed: candidate={c_pix_mae} must strictly improve below baseline={b_pix_mae} by >{min_mae_drop}",
    )

    c_coarse_ring = _finite_float(_dig(candidate_metrics, "pixelation", "coarse_ringing"))
    ring_cap = float(thr["coarse_ringing_max"])
    ring_ok = c_coarse_ring is not None and c_coarse_ring <= ring_cap
    _record_check(
        checks,
        reasons,
        "pixelation_coarse_ringing",
        ring_ok,
        {"candidate": c_coarse_ring, "max": ring_cap},
        f"pixelation_coarse_ringing failed: candidate={c_coarse_ring} exceeds cap={ring_cap}",
    )

    c_comp_ssim7 = _finite_float(_dig(candidate_metrics, "pixelation", "compound_ssim7"))
    comp_min = float(thr["compound_ssim7_min"])
    comp_ok = c_comp_ssim7 is not None and c_comp_ssim7 >= comp_min
    _record_check(
        checks,
        reasons,
        "pixelation_compound_ssim7",
        comp_ok,
        {"candidate": c_comp_ssim7, "min": comp_min},
        f"pixelation_compound_ssim7 failed: candidate={c_comp_ssim7} below min={comp_min}",
    )

    # 5. DEV-Syn non-regression (PSNR, SSIM7, ArcFace, FIQA)
    for key, tol_key in (
        ("psnr_db", "dev_syn_psnr_tol"),
        ("ssim7", "dev_syn_ssim7_tol"),
        ("arcface_cos", "dev_syn_arcface_tol"),
        ("fiqa", "dev_syn_fiqa_tol"),
    ):
        cv = _finite_float(_dig(candidate_metrics, "dev_syn", key))
        bv = _finite_float(_dig(baseline_metrics, "dev_syn", key))
        tol = float(thr[tol_key])
        ok = cv is not None and bv is not None and cv >= (bv - tol)
        _record_check(
            checks,
            reasons,
            f"dev_syn_{key}",
            ok,
            {"candidate": cv, "baseline": bv, "tol": tol},
            f"dev_syn_{key} regression/missing: candidate={cv}, baseline={bv}, min_allowed={None if bv is None else bv - tol}",
        )

    # 6. DEV-Native-CCTV non-regression (ArcFace, FIQA required; PSNR/SSIM7/CentralLap checked when present)
    for key, tol_key in (
        ("arcface_cos", "dev_native_arcface_tol"),
        ("fiqa", "dev_native_fiqa_tol"),
    ):
        cv = _finite_float(_dig(candidate_metrics, "dev_native", key))
        bv = _finite_float(_dig(baseline_metrics, "dev_native", key))
        tol = float(thr[tol_key])
        ok = cv is not None and bv is not None and cv >= (bv - tol)
        _record_check(
            checks,
            reasons,
            f"dev_native_{key}",
            ok,
            {"candidate": cv, "baseline": bv, "tol": tol},
            f"dev_native_{key} regression/missing: candidate={cv}, baseline={bv}, min_allowed={None if bv is None else bv - tol}",
        )

    for opt_key, tol_key in (
        ("psnr_db", "dev_native_psnr_tol"),
        ("ssim7", "dev_native_ssim7_tol"),
    ):
        bv = _finite_float(_dig(baseline_metrics, "dev_native", opt_key))
        if bv is not None:
            cv = _finite_float(_dig(candidate_metrics, "dev_native", opt_key))
            tol = float(thr[tol_key])
            ok = cv is not None and cv >= (bv - tol)
            _record_check(
                checks,
                reasons,
                f"dev_native_{opt_key}",
                ok,
                {"candidate": cv, "baseline": bv, "tol": tol},
                f"dev_native_{opt_key} regression/missing: candidate={cv}, baseline={bv}, min_allowed={bv - tol}",
            )

    c_lap = _finite_float(_dig(candidate_metrics, "dev_native", "central_laplacian"))
    if c_lap is not None:
        lo_l, hi_l = float(thr["dev_native_lap_min"]), float(thr["dev_native_lap_max"])
        ok_l = lo_l <= c_lap <= hi_l
        _record_check(
            checks,
            reasons,
            "dev_native_central_laplacian",
            ok_l,
            {"candidate": c_lap, "min": lo_l, "max": hi_l},
            f"dev_native_central_laplacian out of band: {c_lap} not in [{lo_l}, {hi_l}]",
        )

    return {
        "approved": len(reasons) == 0,
        "reasons": reasons,
        "checks": checks,
    }


def validate_v34_npz_file(npz_path: Path) -> Dict[str, Any]:
    """Validate candidate .npz exact 344-tensor V3.4 schema, finite FP32 values, and SHA-256."""
    import numpy as np
    from research.codeformer_restoration_v3.architecture_v3 import (
        detect_v3_npz_variant,
        inspect_v3_npz,
    )

    if not npz_path.is_file():
        return {"valid": False, "variant": "", "tensor_count": 0, "finite": False, "error": f"File not found: {npz_path}"}
    raw = npz_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    try:
        variant = detect_v3_npz_variant(raw)
        tensors = inspect_v3_npz(raw)
        all_finite = all(arr.dtype == "float32" and bool(np.isfinite(arr).all()) for arr in tensors.values())
        return {
            "valid": True,
            "variant": str(variant),
            "tensor_count": len(tensors),
            "finite": bool(all_finite),
            "bytes": len(raw),
            "sha256": sha256,
        }
    except Exception as exc:
        return {
            "valid": False,
            "variant": "",
            "tensor_count": 0,
            "finite": False,
            "bytes": len(raw),
            "sha256": sha256,
            "error": str(exc),
        }


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_pixelation_receipt_metrics(receipt: Mapping[str, Any], arm_name: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Extract (pixelation_block, clean_control_block) from v1/v2 ablation receipt JSON."""
    strat = (
        receipt.get("aggregates")
        or receipt.get("stratified_metrics")
        or receipt.get("v1_baseline_metrics")
        or receipt.get("metrics")
        or {}
    )
    if not isinstance(strat, Mapping):
        return {}, {}

    resolved_arm = (
        arm_name
        or receipt.get("winner_arm")
        or receipt.get("best_combined_arm")
        or receipt.get("winner")
        or receipt.get("winning_arm")
    )

    def _pick_arm(stratum: str) -> Mapping[str, Any]:
        block = strat.get(stratum, {})
        if not isinstance(block, Mapping):
            return {}
        if isinstance(resolved_arm, str) and resolved_arm:
            entry = block.get(resolved_arm)
            if isinstance(entry, Mapping):
                return entry
            if arm_name:
                return {}
        if "identity_cosine" in block or "mae" in block:
            return block
        return {}

    all_deg = _pick_arm("All Degraded")
    coarse = _pick_arm("Coarse (P=12-16)")
    compound = _pick_arm("Compound (JPEG+Mosaic)")
    clean = _pick_arm("Clean Controls")

    fp_count: Any = None
    clean_ver = receipt.get("clean_control_verification")
    if isinstance(clean_ver, Mapping) and "clean_fp_count" in clean_ver:
        fp_count = clean_ver["clean_fp_count"]
    elif "clean_fp_count" in receipt:
        fp_count = receipt["clean_fp_count"]
    elif "clean_fp_count" in clean:
        fp_count = clean["clean_fp_count"]

    pix_block: Dict[str, Any] = {
        "all_degraded": {
            "arcface_cos": all_deg.get("identity_cosine", all_deg.get("arcface_cos")),
            "mae": all_deg.get("mae"),
        },
        "coarse_ringing": coarse.get("edge_ringing_index"),
        "compound_ssim7": compound.get("ssim7"),
        "post_ms_p95": all_deg.get("post_ms_p95"),
    }
    clean_block: Dict[str, Any] = {
        "mae": clean.get("mae"),
        "fp_count": fp_count,
    }
    return pix_block, clean_block


def _extract_dev_metrics(doc: Mapping[str, Any]) -> Dict[str, Any]:
    ov = doc.get("png_floor", {}).get("overall", {}) if isinstance(doc.get("png_floor"), Mapping) else {}
    if not ov:
        ov = doc.get("overall", doc)
    return {
        "psnr_db": ov.get("psnr_db"),
        "ssim7": ov.get("ssim7"),
        "arcface_cos": doc.get("same_id_arcface_cos_mean", ov.get("arcface_cos")),
        "fiqa": ov.get("ediffiqa_t", ov.get("fiqa")),
        "central_laplacian": ov.get("central_laplacian"),
    }


def _extract_identity_flip(
    flip_doc: Optional[Mapping[str, Any]],
    *fallback_docs: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    for d in (flip_doc, *fallback_docs):
        if not isinstance(d, Mapping):
            continue
        if "identity_flip" in d and isinstance(d["identity_flip"], Mapping):
            return dict(d["identity_flip"])
        if "identity_flips" in d:
            return {
                "flips": d.get("identity_flips"),
                "total": d.get("identity_flip_total", d.get("pairs_total")),
            }
    return {}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fail-closed V3.4.1 candidate promotion gate")
    p.add_argument("--candidate-npz", type=Path, required=True, help="Candidate v34_precond_modules.npz path")
    p.add_argument(
        "--baseline-npz",
        type=Path,
        default=ROOT / "integrated_app/models/implementation/v34_precond_modules.npz",
        help="Production baseline v34_precond_modules.npz path",
    )
    p.add_argument(
        "--cohort-manifest",
        type=Path,
        default=ROOT / "outputs/pixelation_ablation_v1/cohort_manifest.json",
        help="Frozen 88-case pixelation cohort manifest",
    )
    p.add_argument("--pixelation-candidate-json", type=Path, default=None, help="Candidate 88-case pixelation receipt JSON")
    p.add_argument("--pixelation-candidate-arm", type=str, default=None, help="Arm key inside pixelation candidate receipt")
    p.add_argument(
        "--pixelation-baseline-json",
        type=Path,
        default=ROOT / "outputs/pixelation_ablation_v2/ablation_v2_receipt.json",
        help="Baseline 88-case pixelation receipt JSON",
    )
    p.add_argument(
        "--pixelation-baseline-arm",
        type=str,
        default=None,
        help="Arm key inside pixelation baseline receipt (defaults to winner_arm / best_combined_arm)",
    )
    p.add_argument("--dev-syn-json", type=Path, default=None, help="Candidate DEV-Syn evaluation JSON")
    p.add_argument("--dev-syn-baseline-json", type=Path, default=None, help="Baseline DEV-Syn evaluation JSON")
    p.add_argument("--dev-native-json", type=Path, default=None, help="Candidate DEV-Native-CCTV evaluation JSON")
    p.add_argument("--dev-native-baseline-json", type=Path, default=None, help="Baseline DEV-Native-CCTV evaluation JSON")
    p.add_argument("--identity-flip-json", type=Path, default=None, help="Identity-flip guardrail JSON receipt (0/600)")
    p.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "outputs/v341_candidate_gate/gate_receipt.json",
        help="Output gate receipt JSON path",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    cand_schema = validate_v34_npz_file(args.candidate_npz)
    base_schema = validate_v34_npz_file(args.baseline_npz) if args.baseline_npz else {}

    if not args.cohort_manifest.is_file():
        cohort_meta: Dict[str, Any] = {"present": False, "path": str(args.cohort_manifest)}
    else:
        cm = _load_json(args.cohort_manifest)
        cases = cm.get("cases", [])
        cohort_meta = {"present": True, "path": str(args.cohort_manifest), "case_count": len(cases)}

    pix_cand_doc = _load_json(args.pixelation_candidate_json) if args.pixelation_candidate_json and args.pixelation_candidate_json.is_file() else {}
    base_pix_path = args.pixelation_baseline_json
    if base_pix_path is None:
        v2_p = ROOT / "outputs/pixelation_ablation_v2/ablation_v2_receipt.json"
        v1_p = ROOT / "outputs/pixelation_ablation_v1/ablation_receipt.json"
        base_pix_path = v2_p if v2_p.is_file() else v1_p
    pix_base_doc = _load_json(base_pix_path) if base_pix_path and base_pix_path.is_file() else {}

    cand_pix, cand_clean = _extract_pixelation_receipt_metrics(pix_cand_doc, args.pixelation_candidate_arm)
    base_pix, _ = _extract_pixelation_receipt_metrics(pix_base_doc, args.pixelation_baseline_arm)

    dev_syn_c = _load_json(args.dev_syn_json) if args.dev_syn_json and args.dev_syn_json.is_file() else {}
    dev_syn_b = _load_json(args.dev_syn_baseline_json) if args.dev_syn_baseline_json and args.dev_syn_baseline_json.is_file() else {}
    dev_nat_c = _load_json(args.dev_native_json) if args.dev_native_json and args.dev_native_json.is_file() else {}
    dev_nat_b = _load_json(args.dev_native_baseline_json) if args.dev_native_baseline_json and args.dev_native_baseline_json.is_file() else {}
    flip_doc = _load_json(args.identity_flip_json) if args.identity_flip_json and args.identity_flip_json.is_file() else None

    candidate_metrics: Dict[str, Any] = {
        "npz_schema": cand_schema,
        "clean_control": cand_clean,
        "identity_flip": _extract_identity_flip(flip_doc, dev_nat_c, dev_syn_c, pix_cand_doc),
        "pixelation": cand_pix,
        "dev_syn": _extract_dev_metrics(dev_syn_c) if dev_syn_c else {},
        "dev_native": _extract_dev_metrics(dev_nat_c) if dev_nat_c else {},
    }
    baseline_metrics: Dict[str, Any] = {
        "npz_schema": base_schema,
        "pixelation": base_pix,
        "dev_syn": _extract_dev_metrics(dev_syn_b) if dev_syn_b else {},
        "dev_native": _extract_dev_metrics(dev_nat_b) if dev_nat_b else {},
    }

    result = evaluate_promotion_gate(candidate_metrics, baseline_metrics)
    payload = {
        "schema": "v341-candidate-promotion-gate-v1",
        "candidate_npz": str(args.candidate_npz),
        "baseline_npz": str(args.baseline_npz),
        "cohort_manifest": cohort_meta,
        "thresholds": DEFAULT_GATE_THRESHOLDS,
        "candidate_metrics": candidate_metrics,
        "baseline_metrics": baseline_metrics,
        **result,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    status = "APPROVED" if result["approved"] else "REJECTED"
    print(f"[GATE V3.4.1] {status} -> {args.out_json}")
    for r in result["reasons"]:
        print(f"  - FAIL: {r}", file=sys.stderr)
    return 0 if result["approved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
