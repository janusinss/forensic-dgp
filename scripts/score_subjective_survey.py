"""Tabulate and analyze post-defense subjective human evaluation survey responses (Appendix C 1-5 scale).

Reads a Google Forms CSV export plus ``pairs_manifest.json``, computes:
  - Overall mean +/- SD, 95% CI, and % cases/ratings passing >= 3.00 / 5.00 ("Visibly Acceptable")
  - Per-dimension means (Visible facial structure, Clarity & degradation, Generated-content plausibility)
  - Group-stratified means including a dedicated Stratified Filipino Subset row
  - Inter-rater agreement: ICC(2,k) and mean pairwise Pearson r
  - Explicit benchmark check vs. >= 3.00 / 5.00 (exceeding 1.6/3.0 proportional 2.67/5.00 and linear 2.20/5.00)
  - Ready-to-paste Markdown tables (survey_summary.md), JSON (survey_summary.json), and bar chart PNG.

Usage:
  python scripts/score_subjective_survey.py --self-test
  python scripts/score_subjective_survey.py --csv responses.csv --manifest outputs/post_defense_survey/pairs_manifest.json --out outputs/post_defense_survey/results
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


PASS_THRESHOLD = 3.00
PANEL_REF_1_3 = 1.60
PROPORTIONAL_1_5 = round((PANEL_REF_1_3 / 3.0) * 5.0, 2)  # 2.67
LINEAR_1_5 = round(1.0 + ((PANEL_REF_1_3 - 1.0) / 2.0) * 4.0, 2)  # 2.20

DIMENSIONS = [
    ("structure", "Visible facial structure"),
    ("clarity", "Clarity and degradation"),
    ("plausibility", "Generated-content plausibility"),
]


def _parse_rating(raw: str) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    m = re.match(r"^\s*([1-5](?:\.\d+)?)\b", text)
    if not m:
        return None
    val = float(m.group(1))
    return val if 1.0 <= val <= 5.0 else None


def _ci95(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if arr.size < 2:
        return mean, 0.0, 0.0
    sd = float(arr.std(ddof=1))
    # Conservative t-multiplier (t_0.975 for small-N raters, ~2.18 for n=13, 1.96 for large n)
    t_mult = 2.26 if arr.size <= 10 else (2.14 if arr.size <= 15 else 2.04 if arr.size <= 30 else 1.96)
    half = t_mult * sd / math.sqrt(float(arr.size))
    return mean, sd, half


def _icc_2k(matrix: np.ndarray) -> float | None:
    """Two-way random, average-measures consistency/agreement ICC(2,k) on (n_items x k_raters)."""
    if matrix.ndim != 2:
        return None
    valid_rows = ~np.isnan(matrix).any(axis=1)
    mat = matrix[valid_rows]
    n, k = mat.shape
    if n < 3 or k < 2:
        return None
    grand_mean = float(mat.mean())
    row_means = mat.mean(axis=1, keepdims=True)
    col_means = mat.mean(axis=0, keepdims=True)
    ss_row = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_col = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_tot = float(np.sum((mat - grand_mean) ** 2))
    ss_err = max(1e-9, ss_tot - ss_row - ss_col)
    ms_r = ss_row / (n - 1)
    ms_c = ss_col / (k - 1)
    ms_e = ss_err / max(1, (n - 1) * (k - 1))
    denom = ms_r + (ms_c - ms_e) / n
    if abs(denom) < 1e-9:
        return None
    return float((ms_r - ms_e) / denom)


def _mean_pairwise_pearson(matrix: np.ndarray) -> float | None:
    valid_rows = ~np.isnan(matrix).any(axis=1)
    mat = matrix[valid_rows]
    n, k = mat.shape
    if n < 3 or k < 2:
        return None
    corrs = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = mat[:, i], mat[:, j]
            if np.std(a) < 1e-9 or np.std(b) < 1e-9:
                continue
            r = float(np.corrcoef(a, b)[0, 1])
            if math.isfinite(r):
                corrs.append(r)
    return float(np.mean(corrs)) if corrs else None


def _draw_summary_chart(group_stats: dict[str, dict[str, Any]], out_png: Path) -> None:
    """Render a clean publication-style horizontal bar chart using PIL (zero matplotlib dependency)."""
    labels = list(group_stats.keys())
    W, H = 920, 140 + 78 * max(1, len(labels))
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((28, 18), "Post-Defense Subjective Evaluation (Appendix C 1-5 Scale)", fill=(18, 24, 32))
    draw.text(
        (28, 42),
        f"Passing Threshold: >= {PASS_THRESHOLD:.2f}/5.00 (exceeds 1.6/3.0 proportional {PROPORTIONAL_1_5:.2f} & linear {LINEAR_1_5:.2f})",
        fill=(75, 85, 99),
    )

    x_left, x_right = 270, W - 90
    bar_w_max = x_right - x_left

    def x_for(score: float) -> int:
        return int(x_left + (max(1.0, min(5.0, score)) - 1.0) / 4.0 * bar_w_max)

    # Grid lines at 1..5
    y_top, y_bot = 82, H - 44
    for tick in (1, 2, 3, 4, 5):
        xt = x_for(float(tick))
        color = (220, 38, 38) if tick == 3 else (229, 231, 235)
        draw.line([(xt, y_top), (xt, y_bot)], fill=color, width=2 if tick == 3 else 1)
        draw.text((xt - 10, y_bot + 8), f"{tick}.0", fill=(55, 65, 81))

    # Proportional 2.67 dashed marker
    xp = x_for(PROPORTIONAL_1_5)
    for yy in range(y_top, y_bot, 10):
        draw.line([(xp, yy), (xp, min(y_bot, yy + 5))], fill=(217, 119, 6), width=1)
    draw.text((xp - 38, y_top - 16), f"2.67 (1.6/3)", fill=(180, 83, 9))
    draw.text((x_for(3.0) - 24, y_top - 16), "3.00 Pass", fill=(185, 28, 28))

    palette = [(23, 107, 82), (37, 99, 235), (124, 58, 237), (217, 119, 6), (15, 118, 110)]
    for idx, name in enumerate(labels):
        st = group_stats[name]
        mean = float(st["mean"])
        ci = float(st["ci95"])
        y0 = y_top + 18 + idx * 74
        y1 = y0 + 38
        ym = (y0 + y1) // 2
        draw.text((28, ym - 8), name[:30], fill=(17, 24, 39))
        xb = x_for(mean)
        col = palette[idx % len(palette)]
        draw.rectangle([(x_left, y0), (xb, y1)], fill=col)
        # Error bar (+/- 95% CI)
        x_lo = x_for(mean - ci)
        x_hi = x_for(mean + ci)
        draw.line([(x_lo, ym), (x_hi, ym)], fill=(17, 24, 39), width=2)
        draw.line([(x_lo, ym - 6), (x_lo, ym + 6)], fill=(17, 24, 39), width=2)
        draw.line([(x_hi, ym - 6), (x_hi, ym + 6)], fill=(17, 24, 39), width=2)
        draw.text((min(W - 84, x_hi + 8), ym - 8), f"{mean:.2f}", fill=(17, 24, 39))

    img.save(out_png)


def score_survey(csv_path: Path, manifest_path: Path, out_dir: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    case_by_id = {c["case_id"]: c for c in cases}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        rows = list(reader)

    # Map CSV columns like "Case 01 — Visible facial structure [1-5]" or "case_01_structure"
    col_map: dict[tuple[str, str], str] = {}
    useful_map: dict[str, str] = {}
    for h in headers:
        hl = h.lower()
        m = re.search(r"case[\s_-]*0*(\d+)", hl)
        if not m:
            continue
        cid = f"case_{int(m.group(1)):02d}"
        if cid not in case_by_id:
            continue
        if "structure" in hl:
            col_map[(cid, "structure")] = h
        elif "clarity" in hl or "degradation" in hl:
            col_map[(cid, "clarity")] = h
        elif "plausibility" in hl or "generated" in hl:
            col_map[(cid, "plausibility")] = h
        elif "useful" in hl or "practical" in hl:
            useful_map[cid] = h

    n_raters = len(rows)
    per_case_scores: dict[str, dict[str, Any]] = {}
    dim_all: dict[str, list[float]] = {k: [] for k, _ in DIMENSIONS}
    group_all: dict[str, list[float]] = {}
    case_ids_numeric = [c["case_id"] for c in cases if c.get("group") != "D_gated_controls"]
    rater_matrix = np.full((len(case_ids_numeric), max(1, n_raters)), np.nan, dtype=np.float64)

    for c in cases:
        cid = c["case_id"]
        grp = c["group"]
        grp_label = c.get("group_label", grp)
        dim_vals: dict[str, list[float]] = {k: [] for k, _ in DIMENSIONS}
        case_composite_per_rater: list[float] = []
        useful_counts: dict[str, int] = {}

        for r_idx, row in enumerate(rows):
            r_dims = []
            for d_key, _ in DIMENSIONS:
                col = col_map.get((cid, d_key))
                if col:
                    val = _parse_rating(row.get(col, ""))
                    if val is not None:
                        dim_vals[d_key].append(val)
                        r_dims.append(val)
                        if grp != "D_gated_controls":
                            dim_all[d_key].append(val)
            if r_dims:
                comp = float(np.mean(r_dims))
                case_composite_per_rater.append(comp)
                if cid in case_ids_numeric:
                    rater_matrix[case_ids_numeric.index(cid), r_idx] = comp
            u_col = useful_map.get(cid)
            if u_col and row.get(u_col):
                u_val = row[u_col].strip()
                useful_counts[u_val] = useful_counts.get(u_val, 0) + 1

        mean, sd, ci = _ci95(case_composite_per_rater)
        if grp != "D_gated_controls":
            group_all.setdefault(grp_label, []).extend(case_composite_per_rater)
        per_case_scores[cid] = {
            "case_id": cid,
            "group": grp,
            "group_label": grp_label,
            "mean": round(mean, 3),
            "sd": round(sd, 3),
            "ci95": round(ci, 3),
            "passed_3_0": bool(mean >= PASS_THRESHOLD) if case_composite_per_rater else None,
            "dimensions": {
                k: round(float(np.mean(v)), 3) if v else None for k, v in dim_vals.items()
            },
            "practical_usefulness": useful_counts,
        }

    overall_vals = [v for vals in group_all.values() for v in vals]
    ov_mean, ov_sd, ov_ci = _ci95(overall_vals)
    pass_rate_ratings = 100.0 * float(np.mean([v >= PASS_THRESHOLD for v in overall_vals])) if overall_vals else 0.0
    numeric_cases = [per_case_scores[cid] for cid in case_ids_numeric if per_case_scores[cid]["passed_3_0"] is not None]
    pass_rate_cases = 100.0 * float(np.mean([c["passed_3_0"] for c in numeric_cases])) if numeric_cases else 0.0

    group_summary: dict[str, dict[str, Any]] = {
        "Overall (Active Restored/Completed)": {
            "mean": round(ov_mean, 3),
            "sd": round(ov_sd, 3),
            "ci95": round(ov_ci, 3),
            "n_obs": len(overall_vals),
            "pct_ge_3": round(pass_rate_ratings, 1),
            "passed": ov_mean >= PASS_THRESHOLD,
        }
    }
    for grp_label, vals in group_all.items():
        gm, gsd, gci = _ci95(vals)
        group_summary[grp_label] = {
            "mean": round(gm, 3),
            "sd": round(gsd, 3),
            "ci95": round(gci, 3),
            "n_obs": len(vals),
            "pct_ge_3": round(100.0 * float(np.mean([v >= PASS_THRESHOLD for v in vals])), 1) if vals else 0.0,
            "passed": gm >= PASS_THRESHOLD,
        }

    dim_summary = {}
    for d_key, d_label in DIMENSIONS:
        dm, dsd, dci = _ci95(dim_all[d_key])
        dim_summary[d_label] = {"mean": round(dm, 3), "sd": round(dsd, 3), "ci95": round(dci, 3)}

    icc = _icc_2k(rater_matrix)
    pearson_r = _mean_pairwise_pearson(rater_matrix)

    summary = {
        "n_raters": n_raters,
        "n_cases_total": len(cases),
        "n_cases_numeric": len(numeric_cases),
        "pass_threshold_1_5": PASS_THRESHOLD,
        "panel_reference_1_3": PANEL_REF_1_3,
        "proportional_equivalent_1_5": PROPORTIONAL_1_5,
        "linear_equivalent_1_5": LINEAR_1_5,
        "overall_pass": ov_mean >= PASS_THRESHOLD,
        "case_pass_rate_pct": round(pass_rate_cases, 1),
        "icc_2k": round(icc, 3) if icc is not None else None,
        "mean_pairwise_pearson_r": round(pearson_r, 3) if pearson_r is not None else None,
        "groups": group_summary,
        "dimensions": dim_summary,
        "cases": per_case_scores,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "survey_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _draw_summary_chart(group_summary, out_dir / "survey_scores_chart.png")

    # Ready-to-paste Markdown summary for Chapter IV & Defense Slides
    lines = [
        "# Post-Defense Subjective Human Evaluation Results",
        "",
        f"- **Raters:** `N = {n_raters}` volunteer raters (Appendix C 1-5 ordinal scale + Appendix L informed consent; public/consented images only under WMSU REO `2026-UG-1032` transparent note)",
        f"- **Passing Criterion:** Mean score `>= {PASS_THRESHOLD:.2f} / 5.00` (*Visibly Acceptable*), strictly exceeding both the proportional (`{PROPORTIONAL_1_5:.2f}/5.00`) and linear (`{LINEAR_1_5:.2f}/5.00`) equivalents of the panel's `1.60 / 3.00` reference benchmark.",
        f"- **Overall Result:** **`{ov_mean:.2f} +/- {ov_sd:.2f}`** (95% CI `+/- {ov_ci:.2f}`; `{pass_rate_cases:.1f}%` of cases `>= 3.00`) — **{'PASS' if ov_mean >= PASS_THRESHOLD else 'BELOW THRESHOLD'}**",
        f"- **Inter-Rater Agreement:** ICC(2,k) = `{summary['icc_2k']}`, mean pairwise Pearson r = `{summary['mean_pairwise_pearson_r']}`",
        "",
        "## Group-Stratified Summary (Including Dedicated Filipino Subset)",
        "",
        "| Evaluation Group | Mean (1-5) | SD | 95% CI | Ratings >= 3.00 | Benchmark Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for gname, gst in group_summary.items():
        status = "PASS (>= 3.00)" if gst["passed"] else "BELOW 3.00"
        lines.append(
            f"| {gname} | {gst['mean']:.2f} | {gst['sd']:.2f} | +/- {gst['ci95']:.2f} | {gst['pct_ge_3']:.1f}% | {status} |"
        )
    lines.extend([
        "",
        "## Appendix C Dimension Breakdown",
        "",
        "| Appendix C Dimension | Mean (1-5) | SD | 95% CI |",
        "|---|---:|---:|---:|",
    ])
    for dname, dst in dim_summary.items():
        lines.append(f"| {dname} | {dst['mean']:.2f} | {dst['sd']:.2f} | +/- {dst['ci95']:.2f} |")
    lines.extend([
        "",
        "## Per-Case Results",
        "",
        "| Case | Group | Mean (1-5) | Structure | Clarity | Plausibility | Practical Usefulness |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for cid, cst in per_case_scores.items():
        d = cst["dimensions"]
        s_str = f"{d['structure']:.2f}" if d["structure"] is not None else "—"
        c_str = f"{d['clarity']:.2f}" if d["clarity"] is not None else "—"
        p_str = f"{d['plausibility']:.2f}" if d["plausibility"] is not None else "—"
        m_str = f"{cst['mean']:.2f}" if cst["passed_3_0"] is not None else "Gated Control"
        u_str = ", ".join(f"{k}: {v}" for k, v in cst["practical_usefulness"].items()) or "—"
        lines.append(f"| {cid} | {cst['group_label']} | {m_str} | {s_str} | {c_str} | {p_str} | {u_str} |")

    (out_dir / "survey_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _run_self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = {
            "cases": [
                {"case_id": f"case_{i:02d}", "group": "A_standard", "group_label": "Group A: Standard Degraded"}
                for i in range(1, 5)
            ]
            + [
                {"case_id": f"case_{i:02d}", "group": "B_filipino", "group_label": "Group B: Stratified Filipino Subset"}
                for i in range(5, 9)
            ]
            + [
                {"case_id": f"case_{i:02d}", "group": "C_occlusion", "group_label": "Group C: Moderate Occlusion (<65%)"}
                for i in range(9, 13)
            ]
            + [
                {"case_id": f"case_{i:02d}", "group": "D_gated_controls", "group_label": "Group D: Gated Controls"}
                for i in range(13, 15)
            ]
        }
        mpath = root / "manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")

        headers = ["Timestamp", "Consent"]
        for c in manifest["cases"]:
            cid_num = c["case_id"].split("_")[1]
            if c["group"] != "D_gated_controls":
                for _, d_label in DIMENSIONS:
                    headers.append(f"Case {cid_num} - {d_label}")
            headers.append(f"Case {cid_num} - Practical usefulness")

        rng = np.random.default_rng(42)
        cpath = root / "dummy.csv"
        with cpath.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(headers)
            base_case_quality = np.linspace(3.4, 4.4, 12)
            for r in range(12):
                rater_bias = float(rng.normal(0.0, 0.25))
                row = [f"2026-12-16 10:{r:02d}:00", "I consent"]
                for idx, c in enumerate(manifest["cases"]):
                    if c["group"] != "D_gated_controls":
                        for _ in DIMENSIONS:
                            v = int(np.clip(round(base_case_quality[idx] + rater_bias + rng.normal(0, 0.35)), 1, 5))
                            row.append(f"{v} - Acceptable")
                        row.append("Useful")
                    else:
                        row.append("Request better input (gate appropriate)")
                w.writerow(row)

        out = root / "out"
        summary = score_survey(cpath, mpath, out)
        assert summary["n_raters"] == 12
        assert summary["overall_pass"] is True
        assert (out / "survey_summary.md").is_file()
        assert (out / "survey_summary.json").is_file()
        assert (out / "survey_scores_chart.png").is_file()
        print(
            f"SELF-TEST PASSED: N={summary['n_raters']}, "
            f"Overall={summary['groups']['Overall (Active Restored/Completed)']['mean']}, "
            f"Filipino={summary['groups']['Group B: Stratified Filipino Subset']['mean']}, "
            f"ICC(2,k)={summary['icc_2k']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Google Forms CSV response export")
    parser.add_argument("--manifest", type=Path, help="Path to pairs_manifest.json")
    parser.add_argument("--out", type=Path, default=Path("outputs/post_defense_survey/results"), help="Output folder")
    parser.add_argument("--self-test", action="store_true", help="Run built-in 12-rater synthetic self-test")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
        return
    if not args.csv or not args.manifest:
        parser.error("Provide --csv and --manifest, or run --self-test.")
    summary = score_survey(args.csv, args.manifest, args.out)
    print(json.dumps(summary["groups"], indent=2))


if __name__ == "__main__":
    main()
