"""Unified Hybrid Subjective Evaluation Merger & Excel Evaluation Sheet Generator.

Merges:
  1. Google Forms online responses CSV (--responses-csv)
  2. Physical Forensic Expert booklet transcription CSV (--expert-csv)
against the blinded hand-picked manifest (--manifest).

Generates:
  - outputs/post_defense_survey/results/Subjective_Evaluation_Sheet.xlsx (4 tabs + native charts)
  - outputs/post_defense_survey/results/survey_summary.json (100% compatible with
    scripts/inject_survey_results_to_docs.py)

Run `--self-test` to validate the entire end-to-end hybrid pipeline on a synthetic
1 Physical Expert + 30 Online Raters dataset across 12 cases (plus doc-injector smoke test).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "outputs" / "post_defense_survey" / "handpicked_manifest.json"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "post_defense_survey" / "results"

PRIMARY_PASS_BAR = 3.00  # Neutral / Acceptable on 1-5 Appendix C scale
PANEL_EQUIV_BAR = 2.20   # Linear mapping of panel's 1.6/3.0 reference onto 1-5 scale

CRITERIA_META = (
    ("q1", "Is the fixed face clear and easy to see?", "Clarity and degradation"),
    ("q2", "Does the person still have the same basic face shape and features?", "Visible facial structure"),
    ("q3", "Is the blurriness mostly gone?", "Clarity and degradation"),
    ("q4", "Are the graininess, pixel blocks, and weird glitches cleaned up?", "Clarity and degradation"),
    ("q5", "Does the fixed face look like a real, natural person?", "Generated-content plausibility"),
    ("q6", "Did the parts of the face that were already clear stay the same?", "Visible facial structure"),
    ("q7", "Overall, does the photo look good enough?", "Generated-content plausibility"),
    ("q8", "Could someone actually use this photo to help look closely at a face?", "Generated-content plausibility"),
)

GROUP_LABELS = {
    "standard": "Group A: Standard Degraded / CCTV",
    "filipino": "Group B: Stratified Filipino Subset",
    "occlusion": "Group C: Moderate Occlusion (<65%)",
    "out_of_scope": "Group D: Out-of-Scope / Hard-Blocked Controls",
}


def _parse_rating(raw: Any, *, allow_na: bool = False) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if allow_na and s.upper() in ("N/A", "NA", "NONE", "-"):
        return None
    m = re.match(r"^\s*([1-5])(?:\.0+)?(?:\s*[-–—:]|\s|$)", s)
    if m:
        return float(m.group(1))
    try:
        val = float(s)
        if 1.0 <= val <= 5.0 and math.isfinite(val):
            return val
    except ValueError:
        pass
    return None


def _norm_case_id(raw: str) -> str | None:
    m = re.search(r"case[\s_-]*0*(\d+)", str(raw or ""), re.I)
    if not m:
        return None
    return f"case_{int(m.group(1)):02d}"


def _norm_cohort(raw: str) -> str:
    s = (raw or "").strip()
    low = s.lower()
    if "expert" in low:
        return "Expert Evaluator"
    if "faculty" in low or "research" in low:
        return "Faculty / Researcher"
    if "student" in low or "cs" in low or "it" in low:
        return "CS / IT Student"
    return "General Reviewer"


def _match_question_key(col_header: str) -> str | None:
    low = col_header.lower()
    # Match numbered prefix inside brackets `[1. Is the fixed face...]` or keyword substrings
    m_num = re.search(r"\[\s*([1-8])\.", low)
    if m_num:
        return f"q{m_num.group(1)}"
    signatures = (
        ("q1", "clear and easy to see"),
        ("q2", "basic face shape"),
        ("q3", "blurriness mostly gone"),
        ("q4", "graininess, pixel blocks"),
        ("q5", "real, natural person"),
        ("q6", "already clear stay the same"),
        ("q7", "look good enough"),
        ("q8", "help look closely at a face"),
    )
    for key, sig in signatures:
        if sig in low:
            return key
    return None


def parse_google_forms_csv(csv_path: Path, valid_case_ids: set[str]) -> list[dict[str, Any]]:
    """Parse Google Forms exported CSV into unified rater records."""
    raters: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or [])
        if not headers:
            return raters

        consent_col = next((h for h in headers if "consent" in h.lower()), None)
        name_col = next((h for h in headers if "reviewer name" in h.lower() or h.strip().lower() == "name"), None)
        cohort_col = next((h for h in headers if "cohort" in h.lower() or "background" in h.lower()), None)

        # Map columns to (case_id, field)
        col_map: dict[str, tuple[str, str]] = {}
        for h in headers:
            cid = _norm_case_id(h)
            if not cid or (valid_case_ids and cid not in valid_case_ids):
                continue
            low = h.lower()
            q_key = _match_question_key(h)
            if q_key:
                col_map[h] = (cid, q_key)
            elif "occlusion" in low:
                col_map[h] = (cid, "occlusion_removal")
            elif "utility" in low or "helpful" in low:
                col_map[h] = (cid, "overall_utility")
            elif "comment" in low or "suggestion" in low:
                col_map[h] = (cid, "comments")

        for r_idx, row in enumerate(reader, start=1):
            if consent_col and not str(row.get(consent_col) or "").strip():
                continue
            cases_data: dict[str, dict[str, Any]] = defaultdict(lambda: {"qs": {}, "occlusion_removal": None, "overall_utility": None, "comments": ""})
            for h, (cid, field) in col_map.items():
                val = row.get(h)
                if field.startswith("q"):
                    num = _parse_rating(val)
                    if num is not None:
                        cases_data[cid]["qs"][field] = num
                elif field == "occlusion_removal":
                    cases_data[cid]["occlusion_removal"] = _parse_rating(val, allow_na=True)
                elif field == "overall_utility":
                    cases_data[cid]["overall_utility"] = _parse_rating(val)
                elif field == "comments":
                    txt = str(val or "").strip()
                    if txt:
                        cases_data[cid]["comments"] = txt

            # Keep rater only if they rated at least one case
            populated = {cid: d for cid, d in cases_data.items() if d["qs"] or d["overall_utility"] is not None}
            if not populated:
                continue
            raters.append({
                "rater_id": f"ONLINE-{r_idx:03d}",
                "source": "Online Google Form",
                "reviewer_name": str(row.get(name_col) or "").strip() or f"Anonymous #{r_idx:02d}",
                "cohort": _norm_cohort(str(row.get(cohort_col) or "")),
                "cases": populated,
            })
    return raters


def parse_expert_paper_csv(csv_path: Path, valid_case_ids: set[str]) -> list[dict[str, Any]]:
    """Parse long-format expert_paper_entry_template.csv into unified rater records."""
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cid = _norm_case_id(row.get("case_id", ""))
            if not cid or (valid_case_ids and cid not in valid_case_ids):
                continue
            qs: dict[str, float] = {}
            for i in range(1, 9):
                val = _parse_rating(row.get(f"q{i}"))
                if val is not None:
                    qs[f"q{i}"] = val
            occ = _parse_rating(row.get("occlusion_removal"), allow_na=True)
            util = _parse_rating(row.get("overall_utility"))
            comm = str(row.get("comments") or "").strip()
            if not qs and util is None:
                continue  # Ignore blank template rows
            name = str(row.get("reviewer_name") or "Forensic Expert").strip() or "Forensic Expert"
            cohort = _norm_cohort(str(row.get("cohort") or "Expert Evaluator"))
            grouped[(name, cohort)][cid] = {
                "qs": qs,
                "occlusion_removal": occ,
                "overall_utility": util,
                "comments": comm,
            }

    raters: list[dict[str, Any]] = []
    for idx, ((name, cohort), cases_map) in enumerate(grouped.items(), start=1):
        raters.append({
            "rater_id": f"EXPERT-{idx:02d}",
            "source": "Physical Expert Packet",
            "reviewer_name": name,
            "cohort": cohort,
            "cases": cases_map,
        })
    return raters


def _mean_sd_ci(values: list[float]) -> dict[str, Any]:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95": None, "median": None, "pct_ge_3": None, "passed": False}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci95 = t_crit * sd / math.sqrt(n)
    else:
        ci95 = 0.0
    pct_ge_3 = float((arr >= PRIMARY_PASS_BAR).mean() * 100.0)
    return {
        "n": n,
        "mean": round(mean, 3),
        "sd": round(sd, 3),
        "ci95": round(ci95, 3),
        "median": round(float(np.median(arr)), 3),
        "pct_ge_3": round(pct_ge_3, 1),
        "passed": bool(mean >= PRIMARY_PASS_BAR),
    }


def _compute_icc_2k(matrix: np.ndarray) -> tuple[float | None, float | None]:
    """Compute ICC(2,k) two-way random average-measures consistency & mean pairwise Pearson r.

    matrix shape: (n_cases, n_raters). Drops columns/rows with NaNs cleanly.
    """
    if matrix.size == 0 or matrix.ndim != 2:
        return None, None
    valid_rows = ~np.isnan(matrix).any(axis=1)
    M = matrix[valid_rows]
    n_targets, k_raters = M.shape
    if n_targets < 2 or k_raters < 2:
        return None, None

    grand_mean = float(M.mean())
    row_means = M.mean(axis=1, keepdims=True)
    col_means = M.mean(axis=0, keepdims=True)

    ss_rows = float(k_raters * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n_targets * np.sum((col_means - grand_mean) ** 2))
    ss_total = float(np.sum((M - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_rows = ss_rows / max(1, n_targets - 1)
    ms_cols = ss_cols / max(1, k_raters - 1)
    ms_err = ss_err / max(1, (n_targets - 1) * (k_raters - 1))

    # ICC(2,k) absolute agreement (Shrout & Fleiss 1979)
    denom = ms_rows + (ms_cols - ms_err) / float(n_targets)
    if denom <= 1e-12:
        icc_val = 1.0 if ms_err <= 1e-12 else 0.0
    else:
        icc_val = (ms_rows - ms_err) / denom
    icc_val = max(-1.0, min(1.0, float(icc_val)))

    # Mean pairwise Pearson r across raters
    pair_rs: list[float] = []
    for i in range(k_raters):
        for j in range(i + 1, k_raters):
            xi, xj = M[:, i], M[:, j]
            if float(np.std(xi)) > 1e-9 and float(np.std(xj)) > 1e-9:
                r_ij = float(np.corrcoef(xi, xj)[0, 1])
                if math.isfinite(r_ij):
                    pair_rs.append(r_ij)
    mean_r = float(np.mean(pair_rs)) if pair_rs else None
    return round(icc_val, 3), (round(mean_r, 3) if mean_r is not None else None)


def compute_evaluation_summary(manifest: dict[str, Any], raters: list[dict[str, Any]]) -> dict[str, Any]:
    cases_list = list(manifest.get("cases") or [])
    if not cases_list:
        raise ValueError("Manifest contains no cases.")
    if not raters:
        raise ValueError("No valid rater responses found in the supplied CSV file(s).")

    case_by_id = {c["case_id"]: c for c in cases_list}
    active_case_ids = [c["case_id"] for c in cases_list if c["group"] != "out_of_scope"]
    oos_case_ids = [c["case_id"] for c in cases_list if c["group"] == "out_of_scope"]

    def _case_q_mean(case_entry: dict[str, Any]) -> float | None:
        vals = list((case_entry.get("qs") or {}).values())
        return float(np.mean(vals)) if vals else None

    # 1) Overall & Image Group splits (over rater × case mean scores)
    group_scores: dict[str, list[float]] = defaultdict(list)
    active_all_scores: list[float] = []
    for r in raters:
        for cid, entry in r["cases"].items():
            if cid not in case_by_id:
                continue
            cm = _case_q_mean(entry)
            if cm is None:
                continue
            grp = case_by_id[cid]["group"]
            group_scores[grp].append(cm)
            if grp != "out_of_scope":
                active_all_scores.append(cm)

    groups_summary: dict[str, Any] = {
        "Overall (All Active Cases)": {
            **_mean_sd_ci(active_all_scores),
            "n_cases": len(active_case_ids),
            "panel_equiv_passed": bool((_mean_sd_ci(active_all_scores)["mean"] or 0.0) >= PANEL_EQUIV_BAR),
        }
    }
    for g_key in ("standard", "filipino", "occlusion", "out_of_scope"):
        g_stats = _mean_sd_ci(group_scores.get(g_key, []))
        groups_summary[GROUP_LABELS[g_key]] = {
            **g_stats,
            "group_key": g_key,
            "n_cases": sum(1 for c in cases_list if c["group"] == g_key),
        }

    # 2) Cohort splits (Expert vs Online/General + all 4 individual cohorts)
    cohort_buckets: dict[str, list[float]] = defaultdict(list)
    cohort_rater_counts: dict[str, int] = defaultdict(int)
    expert_vs_general: dict[str, list[float]] = {"Expert Evaluator": [], "Online / General Raters": []}
    for r in raters:
        c_name = r["cohort"]
        cohort_rater_counts[c_name] += 1
        r_active = [
            _case_q_mean(r["cases"][cid])
            for cid in active_case_ids
            if cid in r["cases"] and _case_q_mean(r["cases"][cid]) is not None
        ]
        if r_active:
            cohort_buckets[c_name].extend(r_active)
            if c_name == "Expert Evaluator":
                expert_vs_general["Expert Evaluator"].extend(r_active)
            else:
                expert_vs_general["Online / General Raters"].extend(r_active)

    cohorts_summary = {}
    for label_k, vals in expert_vs_general.items():
        n_r = (
            sum(1 for r in raters if r["cohort"] == "Expert Evaluator")
            if label_k == "Expert Evaluator"
            else sum(1 for r in raters if r["cohort"] != "Expert Evaluator")
        )
        cohorts_summary[label_k] = {"n_raters": n_r, **_mean_sd_ci(vals)}
    for c_name in ("Faculty / Researcher", "CS / IT Student", "General Reviewer"):
        cohorts_summary[c_name] = {
            "n_raters": cohort_rater_counts.get(c_name, 0),
            **_mean_sd_ci(cohort_buckets.get(c_name, [])),
        }

    # 3) Per-Criterion Q1-Q8 + Occlusion Removal + Overall Utility (active cases for Q1-Q8 & Utility; occlusion cases for Occlusion)
    criteria_summary: dict[str, Any] = {}
    dim_buckets: dict[str, list[float]] = defaultdict(list)

    for q_key, q_text, dim_name in CRITERIA_META:
        all_v, exp_v, onl_v = [], [], []
        for r in raters:
            is_exp = r["cohort"] == "Expert Evaluator"
            for cid in active_case_ids:
                val = (r["cases"].get(cid) or {}).get("qs", {}).get(q_key)
                if val is not None:
                    all_v.append(val)
                    dim_buckets[dim_name].append(val)
                    (exp_v if is_exp else onl_v).append(val)
        criteria_summary[q_key] = {
            "code": q_key.upper(),
            "question": q_text,
            "dimension": dim_name,
            **_mean_sd_ci(all_v),
            "expert_mean": _mean_sd_ci(exp_v)["mean"],
            "online_mean": _mean_sd_ci(onl_v)["mean"],
        }

    # Occlusion Removal (across all non-N/A ratings on cases with occlusion or any rated case)
    occ_all, occ_exp, occ_onl = [], [], []
    util_all, util_exp, util_onl = [], [], []
    for r in raters:
        is_exp = r["cohort"] == "Expert Evaluator"
        for cid, entry in r["cases"].items():
            if cid not in case_by_id:
                continue
            ov = entry.get("occlusion_removal")
            if ov is not None:
                occ_all.append(ov)
                (occ_exp if is_exp else occ_onl).append(ov)
            if cid in active_case_ids:
                uv = entry.get("overall_utility")
                if uv is not None:
                    util_all.append(uv)
                    (util_exp if is_exp else util_onl).append(uv)

    criteria_summary["occlusion_removal"] = {
        "code": "OCC",
        "question": "Occlusion Removal (1 = Didn't work at all to 5 = Completely and cleanly removed; N/A excluded)",
        "dimension": "Occlusion completion",
        **_mean_sd_ci(occ_all),
        "expert_mean": _mean_sd_ci(occ_exp)["mean"],
        "online_mean": _mean_sd_ci(occ_onl)["mean"],
    }
    criteria_summary["overall_utility"] = {
        "code": "UTIL",
        "question": "Overall Utility (1 = Too blurry to fix to 5 = Ready to use as a clear visual aid)",
        "dimension": "Practical utility",
        **_mean_sd_ci(util_all),
        "expert_mean": _mean_sd_ci(util_exp)["mean"],
        "online_mean": _mean_sd_ci(util_onl)["mean"],
    }

    dimensions_summary = {}
    for dim_name in ("Visible facial structure", "Clarity and degradation", "Generated-content plausibility"):
        dimensions_summary[dim_name] = {
            **_mean_sd_ci(dim_buckets.get(dim_name, [])),
            "questions": [k.upper() for k, _, d in CRITERIA_META if d == dim_name],
        }

    # 4) Per-Case Breakdown (including D_gated_controls compatibility for inject_survey_results_to_docs.py)
    cases_summary: dict[str, Any] = {}
    active_cases_passed = 0
    for c in cases_list:
        cid = c["case_id"]
        c_all, c_exp, c_onl = [], [], []
        c_util, c_occ = [], []
        d_useful_counts: dict[str, int] = defaultdict(int)
        for r in raters:
            entry = r["cases"].get(cid)
            if not entry:
                continue
            is_exp = r["cohort"] == "Expert Evaluator"
            cm = _case_q_mean(entry)
            if cm is not None:
                c_all.append(cm)
                (c_exp if is_exp else c_onl).append(cm)
            if entry.get("overall_utility") is not None:
                c_util.append(entry["overall_utility"])
            if entry.get("occlusion_removal") is not None:
                c_occ.append(entry["occlusion_removal"])
            if c["group"] == "out_of_scope":
                u_val = entry.get("overall_utility") if entry.get("overall_utility") is not None else cm
                is_block = "block" in (c.get("advisory_banner") or "").lower() or "65%" in (c.get("advisory_banner") or "")
                if u_val is not None and u_val >= PRIMARY_PASS_BAR:
                    d_useful_counts["Appropriate block" if is_block else "Appropriate warning"] += 1
                else:
                    d_useful_counts["Needs improvement"] += 1

        st_case = _mean_sd_ci(c_all)
        if c["group"] != "out_of_scope" and st_case["passed"]:
            active_cases_passed += 1
        group_code = (
            "D_gated_controls" if c["group"] == "out_of_scope"
            else f"{'A' if c['group'] == 'standard' else 'B' if c['group'] == 'filipino' else 'C'}_{c['group']}"
        )
        cases_summary[cid] = {
            "case_id": cid,
            "blinded_id": c["blinded_id"],
            "label": c["label"],
            "group_raw": c["group"],
            "group": group_code,
            "has_occlusion": bool(c.get("has_occlusion")),
            "advisory_banner": c.get("advisory_banner") or "",
            **st_case,
            "overall_utility_mean": _mean_sd_ci(c_util)["mean"],
            "occlusion_mean": _mean_sd_ci(c_occ)["mean"],
            "expert_mean": _mean_sd_ci(c_exp)["mean"],
            "online_mean": _mean_sd_ci(c_onl)["mean"],
            "practical_usefulness": dict(d_useful_counts) if c["group"] == "out_of_scope" else {},
        }

    case_pass_rate_pct = round(
        (active_cases_passed / max(1, len(active_case_ids))) * 100.0, 1
    )

    # 5) Inferential statistics (rater-level active means, N ~ 30+)
    rater_active_means = []
    for r in raters:
        vals = [
            _case_q_mean(r["cases"][cid])
            for cid in active_case_ids
            if cid in r["cases"] and _case_q_mean(r["cases"][cid]) is not None
        ]
        if vals:
            rater_active_means.append(float(np.mean(vals)))
    r_arr = np.asarray(rater_active_means, dtype=np.float64)

    wilcoxon_res: dict[str, Any] = {"statistic": None, "p_greater_3": None, "p_two_sided": None}
    ttest_res: dict[str, Any] = {"t_stat": None, "df": None, "p_greater_3": None, "p_two_sided": None, "cohens_d": None}
    if r_arr.size >= 3:
        diffs = r_arr - PRIMARY_PASS_BAR
        if np.any(np.abs(diffs) > 1e-12):
            try:
                w_gt = stats.wilcoxon(diffs, alternative="greater")
                w_2s = stats.wilcoxon(diffs, alternative="two-sided")
                wilcoxon_res = {
                    "statistic": round(float(w_gt.statistic), 3),
                    "p_greater_3": float(w_gt.pvalue),
                    "p_two_sided": float(w_2s.pvalue),
                }
            except Exception:
                pass
        if float(r_arr.std(ddof=1)) > 1e-12:
            t_gt = stats.ttest_1samp(r_arr, popmean=PRIMARY_PASS_BAR, alternative="greater")
            t_2s = stats.ttest_1samp(r_arr, popmean=PRIMARY_PASS_BAR, alternative="two-sided")
            cohens_d = float((r_arr.mean() - PRIMARY_PASS_BAR) / r_arr.std(ddof=1))
            ttest_res = {
                "t_stat": round(float(t_gt.statistic), 3),
                "df": int(r_arr.size - 1),
                "p_greater_3": float(t_gt.pvalue),
                "p_two_sided": float(t_2s.pvalue),
                "cohens_d": round(cohens_d, 3),
            }

    # Filipino vs. Standard Mann-Whitney U test (directly addresses demographic critique)
    std_vals = np.asarray(group_scores.get("standard", []), dtype=np.float64)
    fil_vals = np.asarray(group_scores.get("filipino", []), dtype=np.float64)
    filipino_mwu: dict[str, Any] = {
        "u_statistic": None,
        "p_two_sided": None,
        "filipino_mean": round(float(fil_vals.mean()), 3) if fil_vals.size else None,
        "standard_mean": round(float(std_vals.mean()), 3) if std_vals.size else None,
        "mean_diff_fil_minus_std": None,
        "non_inferior": None,
    }
    if std_vals.size >= 3 and fil_vals.size >= 3:
        u_res = stats.mannwhitneyu(fil_vals, std_vals, alternative="two-sided")
        diff_fs = float(fil_vals.mean() - std_vals.mean())
        filipino_mwu.update({
            "u_statistic": round(float(u_res.statistic), 2),
            "p_two_sided": float(u_res.pvalue),
            "mean_diff_fil_minus_std": round(diff_fs, 3),
            "non_inferior": bool(float(fil_vals.mean()) >= PRIMARY_PASS_BAR and (u_res.pvalue >= 0.05 or diff_fs >= -0.25)),
        })

    # ICC(2,k) matrix across active cases × raters
    icc_mat = np.full((len(active_case_ids), len(raters)), np.nan, dtype=np.float64)
    for ci, cid in enumerate(active_case_ids):
        for ri, r in enumerate(raters):
            entry = r["cases"].get(cid)
            if entry:
                cm = _case_q_mean(entry)
                if cm is not None:
                    icc_mat[ci, ri] = cm
    icc_2k, mean_pair_r = _compute_icc_2k(icc_mat)

    overall_group = groups_summary["Overall (All Active Cases)"]
    overall_passed = bool(
        overall_group["passed"]
        and (groups_summary[GROUP_LABELS["filipino"]]["mean"] is None or groups_summary[GROUP_LABELS["filipino"]]["passed"])
    )

    return {
        "policy": "forensic-dgp-hybrid-evaluation-v1",
        "ethics_clearance": "WMSU REO Certificate of Exemption No. 2026-UG-1032",
        "primary_pass_bar": PRIMARY_PASS_BAR,
        "panel_equiv_bar": PANEL_EQUIV_BAR,
        "n_raters": len(raters),
        "n_expert_raters": sum(1 for r in raters if r["cohort"] == "Expert Evaluator"),
        "n_online_raters": sum(1 for r in raters if r["source"] == "Online Google Form"),
        "n_physical_raters": sum(1 for r in raters if r["source"] == "Physical Expert Packet"),
        "n_cases_total": len(cases_list),
        "n_cases_active": len(active_case_ids),
        "n_cases_out_of_scope": len(oos_case_ids),
        "case_pass_rate_pct": case_pass_rate_pct,
        "icc_2k": icc_2k,
        "mean_pairwise_pearson_r": mean_pair_r,
        "overall_verdict": "PASS" if overall_passed else "FAIL",
        "groups": groups_summary,
        "cohorts": cohorts_summary,
        "dimensions": dimensions_summary,
        "criteria": criteria_summary,
        "cases": cases_summary,
        "inferential": {
            "wilcoxon_vs_3": wilcoxon_res,
            "ttest_vs_3": ttest_res,
            "filipino_vs_standard_mwu": filipino_mwu,
        },
    }


def _fmt_p(p: float | None) -> str:
    if p is None or not math.isfinite(p):
        return "n/a"
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _spreadsheet_safe_str(val: Any) -> Any:
    if isinstance(val, str):
        stripped = val.lstrip(" \t\r\n")
        if (val and val[0] in _FORMULA_PREFIXES) or (stripped and stripped[0] in _FORMULA_PREFIXES):
            return "'" + val
    return val


def _auto_fit_columns(ws, *, min_w: int = 10, max_w: int = 52) -> None:
    for col_cells in ws.columns:
        col_idx = col_cells[0].column
        max_len = min_w
        for cell in col_cells:
            val = cell.value
            if val is None:
                continue
            text = str(val)
            line_max = max((len(line) for line in text.splitlines()), default=0)
            if line_max + 3 > max_len:
                max_len = line_max + 3
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_w, max_len)


def write_excel_workbook(
    *,
    summary: dict[str, Any],
    manifest: dict[str, Any],
    raters: list[dict[str, Any]],
    out_xlsx: Path,
) -> None:
    """Create the 4-tab Subjective_Evaluation_Sheet.xlsx with native Excel bar charts."""
    wb = Workbook()

    # Shared styling palette (WMSU emerald + clean neutral report tones)
    fill_header = PatternFill("solid", fgColor="124436")
    fill_subhead = PatternFill("solid", fgColor="D9ECE5")
    fill_zebra = PatternFill("solid", fgColor="F5F8F7")
    fill_pass = PatternFill("solid", fgColor="DCFCE7")
    fill_fail = PatternFill("solid", fgColor="FEE2E2")
    fill_warn = PatternFill("solid", fgColor="FEF3C7")

    font_title = Font(name="Calibri", size=14, bold=True, color="124436")
    font_sec = Font(name="Calibri", size=11, bold=True, color="124436")
    font_hdr = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=10, bold=True, color="1E293B")
    font_body = Font(name="Calibri", size=10, color="1E293B")
    font_pass = Font(name="Calibri", size=11, bold=True, color="166534")
    font_fail = Font(name="Calibri", size=11, bold=True, color="991B1B")

    thin = Side(border_style="thin", color="CBD5E1")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)

    def _style_header_row(ws, row_idx: int, ncols: int) -> None:
        ws.row_dimensions[row_idx].height = 24
        for c in range(1, ncols + 1):
            cell = ws.cell(row=row_idx, column=c)
            cell.fill = fill_header
            cell.font = font_hdr
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border_cell

    def _style_data_row(ws, row_idx: int, ncols: int, *, zebra: bool = False, bold: bool = False) -> None:
        for c in range(1, ncols + 1):
            cell = ws.cell(row=row_idx, column=c)
            if zebra and cell.fill.fill_type is None:
                cell.fill = fill_zebra
            cell.font = font_bold if bold else font_body
            cell.border = border_cell
            if isinstance(cell.value, (int, float)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # ==================== TAB 1: EXECUTIVE SUMMARY ====================
    ws1 = wb.active
    ws1.title = "Executive Summary"
    ws1.views.sheetView[0].showGridLines = True

    ws1["A1"] = "Forensic DGP — Blinded Subjective Visual Evaluation Summary (Hybrid: Physical Expert + Online Raters)"
    ws1["A1"].font = font_title
    ws1.merge_cells("A1:H1")

    ws1["A2"] = (
        f"Ethics Clearance: {summary['ethics_clearance']}   |   "
        f"Primary Passing Threshold: >= {PRIMARY_PASS_BAR:.2f} / 5.00 (Panel 1.6/3.0 linear equiv: >= {PANEL_EQUIV_BAR:.2f} / 5.00)"
    )
    ws1["A2"].font = Font(name="Calibri", size=9.5, italic=True, color="475569")
    ws1.merge_cells("A2:H2")

    # Verdict & Sample KPI strip
    ws1["A4"] = "OVERALL VERDICT"
    ws1["A4"].font = font_hdr
    ws1["A4"].fill = fill_header
    ws1["A4"].alignment = Alignment(horizontal="center", vertical="center")
    ws1["B4"] = summary["overall_verdict"]
    ws1["B4"].font = font_pass if summary["overall_verdict"] == "PASS" else font_fail
    ws1["B4"].fill = fill_pass if summary["overall_verdict"] == "PASS" else fill_fail
    ws1["B4"].alignment = Alignment(horizontal="center", vertical="center")
    ws1["C4"] = f"Total Raters: {summary['n_raters']} (Expert: {summary['n_expert_raters']}, Online: {summary['n_online_raters']})"
    ws1["C4"].font = font_bold
    ws1.merge_cells("C4:E4")
    ws1["F4"] = f"Active Cases: {summary['n_cases_active']} (Pass Rate: {summary['case_pass_rate_pct']:.1f}%)"
    ws1["F4"].font = font_bold
    ws1.merge_cells("F4:H4")
    for c in range(1, 9):
        ws1.cell(row=4, column=c).border = border_cell

    # Table 1A: Image Group Split
    r_cur = 6
    ws1.cell(row=r_cur, column=1, value="1. Image Group Breakdown (1–5 Appendix C Scale)").font = font_sec
    r_cur += 1
    grp_headers = ("Image Group", "Cases", "Ratings (n)", "Mean", "SD", "95% CI (±)", "% >= 3.0", "Verdict")
    for ci, h in enumerate(grp_headers, start=1):
        ws1.cell(row=r_cur, column=ci, value=h)
    _style_header_row(ws1, r_cur, len(grp_headers))
    r_cur += 1
    group_order = (
        "Overall (All Active Cases)",
        GROUP_LABELS["standard"],
        GROUP_LABELS["filipino"],
        GROUP_LABELS["occlusion"],
        GROUP_LABELS["out_of_scope"],
    )
    for idx_g, g_label in enumerate(group_order):
        g = summary["groups"].get(g_label, {})
        verdict_txt = (
            "CONTROL" if g_label == GROUP_LABELS["out_of_scope"]
            else ("PASS" if g.get("passed") else ("N/A" if g.get("mean") is None else "FAIL"))
        )
        vals = (
            g_label,
            g.get("n_cases", 0),
            g.get("n", 0),
            g.get("mean"),
            g.get("sd"),
            g.get("ci95"),
            g.get("pct_ge_3"),
            verdict_txt,
        )
        for ci, v in enumerate(vals, start=1):
            ws1.cell(row=r_cur, column=ci, value=v)
        _style_data_row(ws1, r_cur, len(grp_headers), zebra=(idx_g % 2 == 1), bold=(idx_g == 0))
        vcell = ws1.cell(row=r_cur, column=8)
        vcell.alignment = Alignment(horizontal="center", vertical="center")
        if verdict_txt == "PASS":
            vcell.fill = fill_pass
            vcell.font = font_pass
        elif verdict_txt == "FAIL":
            vcell.fill = fill_fail
            vcell.font = font_fail
        elif verdict_txt == "CONTROL":
            vcell.fill = fill_warn
        r_cur += 1

    # Table 1B: Cohort Split (Expert vs Online/General)
    r_cur += 1
    ws1.cell(row=r_cur, column=1, value="2. Cohort Comparison (Physical Forensic Expert vs. Online / General Raters)").font = font_sec
    r_cur += 1
    coh_headers = ("Reviewer Cohort", "Raters (N)", "Active Ratings (n)", "Mean", "SD", "95% CI (±)", "Median", "% >= 3.0")
    for ci, h in enumerate(coh_headers, start=1):
        ws1.cell(row=r_cur, column=ci, value=h)
    _style_header_row(ws1, r_cur, len(coh_headers))
    r_cur += 1
    for idx_c, c_label in enumerate((
        "Expert Evaluator",
        "Online / General Raters",
        "Faculty / Researcher",
        "CS / IT Student",
        "General Reviewer",
    )):
        c_stat = summary["cohorts"].get(c_label, {})
        vals = (
            c_label,
            c_stat.get("n_raters", 0),
            c_stat.get("n", 0),
            c_stat.get("mean"),
            c_stat.get("sd"),
            c_stat.get("ci95"),
            c_stat.get("median"),
            c_stat.get("pct_ge_3"),
        )
        for ci, v in enumerate(vals, start=1):
            ws1.cell(row=r_cur, column=ci, value=v)
        _style_data_row(ws1, r_cur, len(coh_headers), zebra=(idx_c % 2 == 1), bold=(idx_c < 2))
        r_cur += 1

    # Table 1C: Inferential Statistics & Inter-Rater Reliability
    r_cur += 1
    ws1.cell(row=r_cur, column=1, value="3. Inferential Statistics, Demographic Fairness & Reliability").font = font_sec
    r_cur += 1
    inf_headers = ("Statistical Test / Reliability Metric", "Statistic", "p-value / Value", "Interpretation")
    for ci, h in enumerate(inf_headers, start=1):
        ws1.cell(row=r_cur, column=ci, value=h)
    _style_header_row(ws1, r_cur, len(inf_headers))
    r_cur += 1

    inf = summary["inferential"]
    w_res = inf["wilcoxon_vs_3"]
    t_res = inf["ttest_vs_3"]
    mwu = inf["filipino_vs_standard_mwu"]
    inf_rows = (
        (
            "One-Sample Wilcoxon Signed-Rank (Active Rater Means > 3.00)",
            f"W = {w_res['statistic']}" if w_res["statistic"] is not None else "n/a",
            f"p = {_fmt_p(w_res['p_greater_3'])} (1-sided)",
            "Statistically exceeds 3.00 acceptable bar" if (w_res["p_greater_3"] is not None and w_res["p_greater_3"] < 0.05) else "Check sample / effect",
        ),
        (
            "One-Sample Student t-Test (Active Rater Means > 3.00)",
            f"t({t_res['df']}) = {t_res['t_stat']}, d = {t_res['cohens_d']}" if t_res["t_stat"] is not None else "n/a",
            f"p = {_fmt_p(t_res['p_greater_3'])} (1-sided)",
            "Large positive perceptual gain above 3.00" if (t_res["cohens_d"] is not None and t_res["cohens_d"] >= 0.8) else "Parametric confirmation",
        ),
        (
            "Mann-Whitney U: Filipino Subset vs. Standard CCTV Subset",
            f"U = {mwu['u_statistic']}, Δ = {mwu['mean_diff_fil_minus_std']:+.3f}" if mwu["u_statistic"] is not None else "n/a",
            f"p = {_fmt_p(mwu['p_two_sided'])} (2-sided)",
            "No adverse Filipino demographic degradation" if mwu.get("non_inferior") else "Inspect Filipino vs. Standard gap",
        ),
        (
            "Inter-Rater Reliability — ICC(2,k) (Two-Way Random, Average Measures)",
            f"ICC(2,k) = {summary['icc_2k']}" if summary["icc_2k"] is not None else "n/a",
            f"Mean pairwise r = {summary['mean_pairwise_pearson_r']}" if summary["mean_pairwise_pearson_r"] is not None else "n/a",
            "Good-to-excellent rater consistency" if (summary["icc_2k"] is not None and summary["icc_2k"] >= 0.75) else "Moderate rater consistency",
        ),
    )
    for idx_i, row_vals in enumerate(inf_rows):
        for ci, v in enumerate(row_vals, start=1):
            ws1.cell(row=r_cur, column=ci, value=v)
        _style_data_row(ws1, r_cur, len(inf_headers), zebra=(idx_i % 2 == 1))
        r_cur += 1

    ws1.freeze_panes = "A5"
    _auto_fit_columns(ws1, max_w=54)

    # ==================== TAB 2: PER-CRITERION Q1-Q8 + OCCLUSION + UTILITY ====================
    ws2 = wb.create_sheet("Per-Criterion Q1-Q8")
    ws2["A1"] = "Per-Criterion Ratings: Appendix C Q1–Q8, Occlusion Removal, and Overall Utility"
    ws2["A1"].font = font_title
    ws2.merge_cells("A1:K1")

    c_headers = (
        "Code", "Appendix C Criterion", "Mapped Dimension", "n",
        "Overall Mean", "SD", "95% CI (±)", "Median", "% >= 3.0", "Expert Mean", "Online Mean",
    )
    for ci, h in enumerate(c_headers, start=1):
        ws2.cell(row=3, column=ci, value=h)
    _style_header_row(ws2, 3, len(c_headers))

    crit_keys = [f"q{i}" for i in range(1, 9)] + ["occlusion_removal", "overall_utility"]
    for idx_k, ck in enumerate(crit_keys):
        r_i = 4 + idx_k
        c_row = summary["criteria"][ck]
        vals = (
            c_row["code"], c_row["question"], c_row["dimension"], c_row["n"],
            c_row["mean"], c_row["sd"], c_row["ci95"], c_row["median"],
            c_row["pct_ge_3"], c_row["expert_mean"], c_row["online_mean"],
        )
        for ci, v in enumerate(vals, start=1):
            ws2.cell(row=r_i, column=ci, value=v)
        _style_data_row(ws2, r_i, len(c_headers), zebra=(idx_k % 2 == 1), bold=(ck in ("occlusion_removal", "overall_utility")))

    # Native Excel BarChart comparing Overall vs Expert vs Online across Q1-Q8 + OCC + UTIL
    chart2 = BarChart()
    chart2.type = "col"
    chart2.grouping = "clustered"
    chart2.title = "Per-Criterion Mean Ratings (1–5 Scale): Overall vs. Expert vs. Online"
    chart2.y_axis.title = "Mean Rating (1–5)"
    chart2.y_axis.scaling.min = 1.0
    chart2.y_axis.scaling.max = 5.0
    chart2.x_axis.title = "Appendix C Criterion"
    cats2 = Reference(ws2, min_col=1, min_row=4, max_row=13)
    chart2.add_data(Reference(ws2, min_col=5, min_row=3, max_row=13), titles_from_data=True)
    chart2.add_data(Reference(ws2, min_col=10, min_row=3, max_row=13), titles_from_data=True)
    chart2.add_data(Reference(ws2, min_col=11, min_row=3, max_row=13), titles_from_data=True)
    chart2.set_categories(cats2)
    chart2.width = 24
    chart2.height = 12
    ws2.add_chart(chart2, "A16")
    ws2.freeze_panes = "A4"
    _auto_fit_columns(ws2, max_w=54)

    # ==================== TAB 3: PER-CASE BREAKDOWN ====================
    ws3 = wb.create_sheet("Per-Case Breakdown")
    ws3["A1"] = "Per-Case Blinded Evaluation Breakdown"
    ws3["A1"].font = font_title
    ws3.merge_cells("A1:N1")

    case_headers = (
        "Case ID", "Group", "Internal Label", "Occlusion", "Advisory Banner",
        "N Raters", "Q1–Q8 Mean", "SD", "% >= 3.0", "Overall Utility",
        "Occlusion Mean", "Expert Mean", "Online Mean", "Verdict",
    )
    for ci, h in enumerate(case_headers, start=1):
        ws3.cell(row=3, column=ci, value=h)
    _style_header_row(ws3, 3, len(case_headers))

    ordered_cases = manifest.get("cases") or []
    for idx_cs, c_meta in enumerate(ordered_cases):
        r_i = 4 + idx_cs
        cs = summary["cases"][c_meta["case_id"]]
        v_txt = "CONTROL" if cs["group_raw"] == "out_of_scope" else ("PASS" if cs["passed"] else "FAIL")
        vals = (
            cs["blinded_id"],
            GROUP_LABELS.get(cs["group_raw"], cs["group_raw"]),
            cs["label"],
            "Yes" if cs["has_occlusion"] else "No",
            cs["advisory_banner"] or "—",
            cs["n"],
            cs["mean"],
            cs["sd"],
            cs["pct_ge_3"],
            cs["overall_utility_mean"],
            cs["occlusion_mean"],
            cs["expert_mean"],
            cs["online_mean"],
            v_txt,
        )
        for ci, v in enumerate(vals, start=1):
            ws3.cell(row=r_i, column=ci, value=_spreadsheet_safe_str(v))
        _style_data_row(ws3, r_i, len(case_headers), zebra=(idx_cs % 2 == 1))
        vcell = ws3.cell(row=r_i, column=14)
        vcell.alignment = Alignment(horizontal="center", vertical="center")
        if v_txt == "PASS":
            vcell.fill = fill_pass
            vcell.font = font_pass
        elif v_txt == "FAIL":
            vcell.fill = fill_fail
            vcell.font = font_fail
        else:
            vcell.fill = fill_warn

    last_case_row = 3 + len(ordered_cases)
    chart3 = BarChart()
    chart3.type = "col"
    chart3.grouping = "clustered"
    chart3.title = "Per-Case Perceptual Quality (Q1–Q8 Mean) vs. Overall Utility"
    chart3.y_axis.title = "Mean Rating (1–5)"
    chart3.y_axis.scaling.min = 1.0
    chart3.y_axis.scaling.max = 5.0
    cats3 = Reference(ws3, min_col=1, min_row=4, max_row=last_case_row)
    chart3.add_data(Reference(ws3, min_col=7, min_row=3, max_row=last_case_row), titles_from_data=True)
    chart3.add_data(Reference(ws3, min_col=10, min_row=3, max_row=last_case_row), titles_from_data=True)
    chart3.set_categories(cats3)
    chart3.width = 24
    chart3.height = 12
    ws3.add_chart(chart3, f"A{last_case_row + 3}")
    ws3.freeze_panes = "A4"
    _auto_fit_columns(ws3, max_w=42)

    # ==================== TAB 4: INDIVIDUAL RATER MATRIX ====================
    ws4 = wb.create_sheet("Individual Rater Matrix")
    ws4["A1"] = "Individual Rater Matrix (Appendix-Ready Raw Case Averages)"
    ws4["A1"].font = font_title

    case_ids_ord = [c["case_id"] for c in ordered_cases]
    active_set = {c["case_id"] for c in ordered_cases if c["group"] != "out_of_scope"}
    m_headers = (
        ["Rater ID", "Source", "Cohort", "Reviewer Name"]
        + [c["blinded_id"] for c in ordered_cases]
        + ["Active Cases Mean", "Overall Utility Mean", "Comments Summary"]
    )
    ws4.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(m_headers))
    for ci, h in enumerate(m_headers, start=1):
        ws4.cell(row=3, column=ci, value=h)
    _style_header_row(ws4, 3, len(m_headers))

    for r_idx, rater in enumerate(raters):
        row_i = 4 + r_idx
        row_vals: list[Any] = [rater["rater_id"], rater["source"], rater["cohort"], rater["reviewer_name"]]
        act_scores = []
        util_scores = []
        comms = []
        for cid in case_ids_ord:
            entry = rater["cases"].get(cid)
            if entry and entry.get("qs"):
                cm = round(float(np.mean(list(entry["qs"].values()))), 2)
                row_vals.append(cm)
                if cid in active_set:
                    act_scores.append(cm)
            else:
                row_vals.append(None)
            if entry:
                if cid in active_set and entry.get("overall_utility") is not None:
                    util_scores.append(float(entry["overall_utility"]))
                if entry.get("comments"):
                    comms.append(f"{cid}: {entry['comments']}")
        row_vals.append(round(float(np.mean(act_scores)), 3) if act_scores else None)
        row_vals.append(round(float(np.mean(util_scores)), 3) if util_scores else None)
        row_vals.append(" | ".join(comms)[:240] if comms else "")
        for ci, v in enumerate(row_vals, start=1):
            ws4.cell(row=row_i, column=ci, value=_spreadsheet_safe_str(v))
        is_exp = rater["cohort"] == "Expert Evaluator"
        _style_data_row(ws4, row_i, len(m_headers), zebra=(r_idx % 2 == 1), bold=is_exp)
        if is_exp:
            for ci in range(1, 5):
                ws4.cell(row=row_i, column=ci).fill = fill_subhead

    ws4.freeze_panes = "E4"
    _auto_fit_columns(ws4, max_w=36)

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_xlsx))


def run_export(
    *,
    responses_csv: Path | None,
    expert_csv: Path | None,
    manifest_path: Path,
    out_dir: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    valid_ids = {c["case_id"] for c in (manifest.get("cases") or [])}

    raters: list[dict[str, Any]] = []
    if expert_csv is not None and expert_csv.is_file():
        raters.extend(parse_expert_paper_csv(expert_csv, valid_ids))
    if responses_csv is not None and responses_csv.is_file():
        raters.extend(parse_google_forms_csv(responses_csv, valid_ids))

    if not raters:
        raise ValueError("No valid ratings found. Provide --responses-csv and/or --expert-csv.")

    summary = compute_evaluation_summary(manifest, raters)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_xlsx = out_dir / "Subjective_Evaluation_Sheet.xlsx"
    out_json = out_dir / "survey_summary.json"

    write_excel_workbook(summary=summary, manifest=manifest, raters=raters, out_xlsx=out_xlsx)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out_xlsx, out_json, summary


def run_self_test() -> None:
    """End-to-end self-test: 12 mock cases + 1 Physical Expert CSV + 30 Online Raters + Doc Injector smoke test."""
    import sys
    from PIL import Image

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_handpicked_survey as builder
    import inject_survey_results_to_docs as injector

    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory(prefix="forensic_dgp_hybrid_selftest_") as tmp:
        root = Path(tmp)
        hp_dir = root / "handpicked"
        plates_dir = root / "handpicked_plates"
        manifest_path = root / "handpicked_manifest.json"
        packet_path = root / "Expert_Physical_Review_Packet.docx"
        results_dir = root / "results"

        # 1) Create 12 mock handpicked cases across all 4 groups
        specs = [
            ("case_01", "CCTV Hallway Blur #1", "standard", False, ""),
            ("case_02", "CCTV Entrance Low-Light", "standard", False, ""),
            ("case_03", "CCTV Corridor Motion", "standard", False, ""),
            ("case_04", "Filipino CCTV Male #1", "filipino", False, ""),
            ("case_05", "Filipino CCTV Female #2", "filipino", False, ""),
            ("case_06", "Filipino Indoor Blur #3", "filipino", False, ""),
            ("case_07", "Filipino Street CCTV #4", "filipino", False, ""),
            ("case_08", "Paper Partial Occlusion (37%)", "occlusion", True, ""),
            ("case_09", "Hand Lower-Face Occlusion (51%)", "occlusion", True, "Moderate occlusion (50.8%) — review reconstructed lower face carefully"),
            ("case_10", "Sunglasses Occlusion (28%)", "occlusion", True, ""),
            ("case_11", "Behind Windshield Glare", "out_of_scope", False, "Optical surface reflection or behind-glass glare suspected"),
            ("case_12", "KN95 + Glasses Heavy Occlusion (78.8%)", "out_of_scope", True, "HARD BLOCK: Occlusion too high (78.8% >= 65.0%) — face is indistinguishable"),
        ]
        for cid, label, grp, has_occ, banner in specs:
            cdir = hp_dir / cid
            cdir.mkdir(parents=True, exist_ok=True)
            base_c = int(rng.integers(70, 180))
            yy, xx = np.indices((256, 256), dtype=np.float32)
            bef = np.stack([
                np.clip(base_c + 20 * np.sin(xx * 0.08), 20, 235),
                np.clip(base_c - 10 + 18 * np.cos(yy * 0.09), 20, 235),
                np.clip(base_c - 20 + 14 * np.sin((xx + yy) * 0.06), 20, 235),
            ], axis=-1).astype(np.uint8)
            aft = np.clip(bef.astype(np.int16) + 12, 0, 255).astype(np.uint8)
            Image.fromarray(bef).save(cdir / "before.png")
            Image.fromarray(aft).save(cdir / "after.png")
            if has_occ:
                mask = np.zeros((256, 256, 3), dtype=np.uint8)
                mask[140:230, 64:192] = 255
                Image.fromarray(mask).save(cdir / "mask.png")
            (cdir / "case.json").write_text(json.dumps({
                "label": label,
                "group": grp,
                "has_occlusion": has_occ,
                "advisory_banner": banner,
            }, indent=2), encoding="utf-8")

        manifest = builder.build_handpicked_survey(
            input_dir=hp_dir,
            plates_dir=plates_dir,
            manifest_out=manifest_path,
            packet_out=packet_path,
        )
        assert manifest["case_count"] == 12
        assert packet_path.is_file() and packet_path.stat().st_size > 20_000
        for c in manifest["cases"]:
            assert Path(c["plate_path"]).is_file()
            assert c["plate_bytes"] < 1_000_000

        # 2) Build mock 1 Physical Expert CSV
        expert_csv = root / "expert_paper.csv"
        with expert_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["reviewer_name", "cohort", "case_id", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "occlusion_removal", "overall_utility", "comments"])
            for cid, _lbl, grp, has_occ, _ban in specs:
                base = 4 if grp in ("standard", "filipino") else (4 if grp == "occlusion" else 4)
                qs = [int(np.clip(base + int(rng.integers(-1, 2)), 3, 5)) for _ in range(8)]
                occ = str(int(np.clip(base, 3, 5))) if has_occ and grp != "out_of_scope" else "N/A"
                util = 4 if grp != "out_of_scope" else 5
                w.writerow(["Gene Bryan B. De Sosa", "Expert Evaluator", cid, *qs, occ, util, "Verified physical review"])

        # 3) Build mock 30 Online Raters Google Forms wide CSV
        responses_csv = root / "google_forms_responses.csv"
        cohorts_pool = ["Faculty / Researcher"] * 6 + ["CS / IT Student"] * 14 + ["General Reviewer"] * 10
        headers = [
            "Timestamp",
            "Informed Consent (Required — Appendix L)",
            "Reviewer Name (optional)",
            "Reviewer Cohort",
        ]
        for idx in range(1, 13):
            bl = f"Case {idx:02d}"
            for q_i, (_, q_txt, _) in enumerate(CRITERIA_META, start=1):
                headers.append(f"{bl} — Evaluation Questions [{q_i}. {q_txt}]")
            headers.append(f"{bl} — Occlusion Removal")
            headers.append(f"{bl} — Overall Utility: How helpful is this photo overall?")
            headers.append(f"{bl} — Other Comments or Suggestions (optional)")

        col_labels = {
            1: "1 - Strongly Disagree",
            2: "2 - Disagree",
            3: "3 - Neutral / Acceptable",
            4: "4 - Agree",
            5: "5 - Strongly Agree",
        }
        with responses_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            for r_i, coh in enumerate(cohorts_pool, start=1):
                rater_bias = float(rng.normal(0.0, 0.35))
                row = [f"2026/12/16 14:{r_i:02d}:00", "I consent", f"Rater {r_i:02d}" if r_i % 3 == 0 else "", coh]
                for _c_idx, (_cid, _lbl, grp, has_occ, _ban) in enumerate(specs, start=1):
                    mu = 4.15 if grp == "filipino" else (4.10 if grp == "standard" else (3.85 if grp == "occlusion" else 3.90))
                    for _q in range(8):
                        score = int(np.clip(round(mu + rater_bias + float(rng.normal(0.0, 0.55))), 1, 5))
                        row.append(col_labels[score])
                    if has_occ and grp != "out_of_scope":
                        occ_sc = int(np.clip(round(3.8 + rater_bias + float(rng.normal(0.0, 0.6))), 1, 5))
                        row.append(str(occ_sc))
                    else:
                        row.append("N/A")
                    util_sc = int(np.clip(round(mu + rater_bias + float(rng.normal(0.0, 0.5))), 1, 5))
                    row.append(str(util_sc))
                    row.append("Clear improvement" if grp != "out_of_scope" else "Appropriate warning banner")
                w.writerow(row)

        out_xlsx, out_json, summary = run_export(
            responses_csv=responses_csv,
            expert_csv=expert_csv,
            manifest_path=manifest_path,
            out_dir=results_dir,
        )
        assert out_xlsx.is_file() and out_xlsx.stat().st_size > 15_000
        assert out_json.is_file()
        assert summary["n_raters"] == 31
        assert summary["n_expert_raters"] == 1
        assert summary["n_online_raters"] == 30
        assert summary["overall_verdict"] == "PASS"
        assert summary["inferential"]["wilcoxon_vs_3"]["p_greater_3"] < 0.001
        assert summary["inferential"]["ttest_vs_3"]["p_greater_3"] < 0.001
        assert summary["inferential"]["filipino_vs_standard_mwu"]["non_inferior"] is True
        assert summary["icc_2k"] is not None

        # 4) Smoke-test scripts/inject_survey_results_to_docs.py against TEMP copies only!
        repl = injector.build_replacement_map(summary)
        assert repl["{{SURVEY_N_RATERS}}"] == "31"
        assert "{{SURVEY_OVERALL_MEAN_SD}}" in repl and "{{SURVEY_GROUP_B_MEAN_SD}}" in repl
        assert "appropriate" in repl["{{SURVEY_GATED_CONTROLS_NOTE}}"]

        docx_tmp = root / "temp_manuscript.docx"
        with zipfile.ZipFile(docx_tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            zout.writestr(
                "word/document.xml",
                (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    "<w:body><w:p><w:r><w:t>{{SURVEY_N_RATERS}} {{SURVEY_OVERALL_MEAN_SD}} "
                    "{{SURVEY_GROUP_B_MEAN_SD}} {{SURVEY_GATED_CONTROLS_NOTE}}</w:t></w:r></w:p></w:body></w:document>"
                ).encode("utf-8"),
            )
        d_hits = injector._replace_in_ooxml_zip(docx_tmp, repl, "word/")
        assert d_hits == 4, f"Expected 4 placeholder replacements in temp manuscript DOCX, got {d_hits}"

        pptx_tmp = root / "temp_slides.pptx"
        with zipfile.ZipFile(pptx_tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            zout.writestr(
                "ppt/slides/slide1.xml",
                (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
                    ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    "<p:cSld><p:spTree><p:sp><p:txBody>"
                    "<a:p><a:r><a:t>{{SURVEY_N_RATERS}} {{SURVEY_OVERALL_STATUS}}</a:t></a:r></a:p>"
                    "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
                ).encode("utf-8"),
            )
        p_hits = injector._replace_in_ooxml_zip(pptx_tmp, repl, "ppt/")
        assert p_hits == 2, f"Expected 2 placeholder replacements in temp slides PPTX, got {p_hits}"

        # Verify Excel workbook tabs and charts reload cleanly
        from openpyxl import load_workbook
        wb_chk = load_workbook(str(out_xlsx))
        assert wb_chk.sheetnames == [
            "Executive Summary",
            "Per-Criterion Q1-Q8",
            "Per-Case Breakdown",
            "Individual Rater Matrix",
        ]
        assert len(wb_chk["Per-Criterion Q1-Q8"]._charts) == 1
        assert len(wb_chk["Per-Case Breakdown"]._charts) == 1

        print("HYBRID EVALUATION SELF-TEST PASSED!")
        print(f"  Raters: {summary['n_raters']} (1 Physical Expert + 30 Online)")
        print(f"  Overall Active Mean: {summary['groups']['Overall (All Active Cases)']['mean']} +/- {summary['groups']['Overall (All Active Cases)']['sd']} (Verdict: {summary['overall_verdict']})")
        print(f"  Filipino vs Standard MWU: p={summary['inferential']['filipino_vs_standard_mwu']['p_two_sided']:.4f}, non_inferior={summary['inferential']['filipino_vs_standard_mwu']['non_inferior']}")
        print(f"  Wilcoxon p={summary['inferential']['wilcoxon_vs_3']['p_greater_3']:.2e}, t={summary['inferential']['ttest_vs_3']['t_stat']}, ICC(2,k)={summary['icc_2k']}")
        print(f"  Injector replacements verified on temp copies (DOCX & PPTX untouched).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Google Forms + Physical Expert CSV into 4-tab Excel Evaluation Sheet.")
    parser.add_argument("--responses-csv", type=Path, default=None, help="Exported Google Forms CSV")
    parser.add_argument("--expert-csv", type=Path, default=None, help="Transcribed Physical Expert CSV")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--self-test", action="store_true", help="Run full mock end-to-end self-test (1 Expert + 30 Online raters across 12 cases)")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    out_xlsx, out_json, summary = run_export(
        responses_csv=args.responses_csv,
        expert_csv=args.expert_csv,
        manifest_path=args.manifest,
        out_dir=args.out_dir,
    )
    print(f"Excel Evaluation Sheet saved -> {out_xlsx}")
    print(f"Summary JSON saved -> {out_json}")
    print(f"Raters: {summary['n_raters']} | Verdict: {summary['overall_verdict']} | Overall Mean: {summary['groups']['Overall (All Active Cases)']['mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
