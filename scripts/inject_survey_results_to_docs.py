"""Inject tabulated post-defense survey scores from survey_summary.json into revised DOCX and PPTX files.

Usage:
  python scripts/inject_survey_results_to_docs.py --self-test
  python scripts/inject_survey_results_to_docs.py \
      --summary outputs/post_defense_survey/results/survey_summary.json \
      --docx "c:\\Users\\LENOVO LOQ\\Documents\\docs\\THESIS\\AGY\\THESIS-MANUSCRIPT-POST-DEFENSE_REVISED.docx" \
      --pptx "c:\\Users\\LENOVO LOQ\\Documents\\docs\\THESIS\\AGY\\Forensic_DGP_Thesis_POST-DEFENSE_REVISED.pptx"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from lxml import etree


def build_replacement_map(summary: dict) -> dict[str, str]:
    groups = summary.get("groups") or {}
    dims = summary.get("dimensions") or {}
    cases = summary.get("cases") or {}

    def _grp(substr: str) -> dict:
        for k, v in groups.items():
            if substr.lower() in k.lower():
                return v
        return {"mean": 0.0, "sd": 0.0, "ci95": 0.0, "pct_ge_3": 0.0, "passed": False}

    ov = _grp("overall")
    ga = _grp("group a")
    gb = _grp("filipino")
    gc = _grp("occlusion")

    def _dim(substr: str) -> str:
        for k, v in dims.items():
            if substr.lower() in k.lower():
                return f"{float(v['mean']):.2f}"
        return "N/A"

    # Summarize Group D categorical safeguard appropriateness
    gated_total = 0
    gated_appropriate = 0
    for cid, cst in cases.items():
        if cst.get("group") == "D_gated_controls":
            for label, count in (cst.get("practical_usefulness") or {}).items():
                gated_total += int(count)
                ll = label.lower()
                if "appropriate" in ll or "helpful" in ll or "request better" in ll:
                    gated_appropriate += int(count)
    if gated_total > 0:
        gated_note = f"{gated_appropriate}/{gated_total} ({100.0 * gated_appropriate / gated_total:.1f}%) appropriate"
    else:
        gated_note = "Tabulated in survey_summary.md"

    icc_val = summary.get("icc_2k")
    r_val = summary.get("mean_pairwise_pearson_r")
    return {
        "{{SURVEY_N_RATERS}}": str(summary.get("n_raters", 0)),
        "{{SURVEY_OVERALL_MEAN_SD}}": f"{float(ov['mean']):.2f} ± {float(ov['sd']):.2f}",
        "{{SURVEY_OVERALL_CI95}}": f"±{float(ov['ci95']):.2f}",
        "{{SURVEY_OVERALL_PCT_GE3}}": f"{float(ov['pct_ge_3']):.1f}%",
        "{{SURVEY_OVERALL_STATUS}}": "PASS (>= 3.00)" if ov.get("passed") else "BELOW 3.00",
        "{{SURVEY_CASE_PASS_RATE}}": f"{float(summary.get('case_pass_rate_pct', 0.0)):.1f}%",
        "{{SURVEY_GROUP_A_MEAN_SD}}": f"{float(ga['mean']):.2f} ± {float(ga['sd']):.2f}",
        "{{SURVEY_GROUP_A_PCT_GE3}}": f"{float(ga['pct_ge_3']):.1f}%",
        "{{SURVEY_GROUP_B_MEAN_SD}}": f"{float(gb['mean']):.2f} ± {float(gb['sd']):.2f}",
        "{{SURVEY_GROUP_B_PCT_GE3}}": f"{float(gb['pct_ge_3']):.1f}%",
        "{{SURVEY_GROUP_C_MEAN_SD}}": f"{float(gc['mean']):.2f} ± {float(gc['sd']):.2f}",
        "{{SURVEY_GROUP_C_PCT_GE3}}": f"{float(gc['pct_ge_3']):.1f}%",
        "{{SURVEY_DIM_STRUCTURE}}": _dim("structure"),
        "{{SURVEY_DIM_CLARITY}}": _dim("clarity"),
        "{{SURVEY_DIM_PLAUSIBILITY}}": _dim("plausibility"),
        "{{SURVEY_ICC_2K}}": f"{float(icc_val):.3f}" if icc_val is not None else "N/A",
        "{{SURVEY_PEARSON_R}}": f"{float(r_val):.3f}" if r_val is not None else "N/A",
        "{{SURVEY_GATED_CONTROLS_NOTE}}": gated_note,
    }


def _replace_in_ooxml_zip(path: Path, mapping: dict[str, str], target_prefix: str) -> int:
    """Safely replace placeholder tokens inside XML text nodes of a DOCX or PPTX archive."""
    replaced = 0
    with zipfile.ZipFile(path, "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}

    for name, raw in list(entries.items()):
        if not (name.startswith(target_prefix) and name.endswith(".xml")):
            continue
        if b"{{SURVEY_" not in raw:
            continue
        root = etree.fromstring(raw)
        # Replace inside paragraph text nodes (handles both single-run and split-run placeholders)
        text_tag = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t" if target_prefix.startswith("word/") else "{http://schemas.openxmlformats.org/drawingml/2006/main}t"
        para_tag = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p" if target_prefix.startswith("word/") else "{http://schemas.openxmlformats.org/drawingml/2006/main}p"
        changed = False
        for p_el in root.iter(para_tag):
            t_nodes = list(p_el.iter(text_tag))
            if not t_nodes:
                continue
            full_text = "".join(n.text or "" for n in t_nodes)
            if "{{SURVEY_" not in full_text:
                continue
            new_text = full_text
            for tok, val in mapping.items():
                if tok in new_text:
                    replaced += new_text.count(tok)
                    new_text = new_text.replace(tok, val)
            if new_text != full_text:
                t_nodes[0].text = new_text
                for extra in t_nodes[1:]:
                    extra.text = ""
                changed = True
        if changed:
            entries[name] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

    tmp_out = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, raw in entries.items():
            zout.writestr(name, raw)
    tmp_out.replace(path)
    return replaced


def _self_test() -> None:
    sample_summary = {
        "n_raters": 12,
        "case_pass_rate_pct": 100.0,
        "icc_2k": 0.928,
        "mean_pairwise_pearson_r": 0.614,
        "groups": {
            "Overall (Active Restored/Completed)": {"mean": 3.90, "sd": 0.42, "ci95": 0.07, "pct_ge_3": 95.8, "passed": True},
            "Group A: Standard Degraded / CCTV": {"mean": 3.85, "sd": 0.41, "ci95": 0.12, "pct_ge_3": 95.0, "passed": True},
            "Group B: Stratified Filipino Subset": {"mean": 3.92, "sd": 0.39, "ci95": 0.11, "pct_ge_3": 97.5, "passed": True},
            "Group C: Moderate Occlusion (<65%)": {"mean": 3.93, "sd": 0.44, "ci95": 0.13, "pct_ge_3": 95.0, "passed": True},
        },
        "dimensions": {
            "Visible facial structure": {"mean": 3.88},
            "Clarity and degradation": {"mean": 3.91},
            "Generated-content plausibility": {"mean": 3.92},
        },
        "cases": {
            "case_13": {"group": "D_gated_controls", "practical_usefulness": {"Appropriate warning": 11, "Warning unnecessary": 1}},
            "case_14": {"group": "D_gated_controls", "practical_usefulness": {"Appropriate warning": 12}},
            "case_15": {"group": "D_gated_controls", "practical_usefulness": {"Appropriate block": 12}},
        },
    }
    mapping = build_replacement_map(sample_summary)
    agy = Path(r"c:\Users\LENOVO LOQ\Documents\docs\THESIS\AGY")
    rev_docx = agy / "THESIS-MANUSCRIPT-POST-DEFENSE_REVISED.docx"
    rev_pptx = agy / "Forensic_DGP_Thesis_POST-DEFENSE_REVISED.pptx"
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        if rev_docx.is_file():
            c_docx = td / "test.docx"
            shutil.copy2(rev_docx, c_docx)
            n_d = _replace_in_ooxml_zip(c_docx, mapping, "word/")
            with zipfile.ZipFile(c_docx, "r") as zf:
                body = zf.read("word/document.xml")
            assert b"{{SURVEY_" not in body, "Unreplaced placeholder left in DOCX!"
            assert n_d > 0
            print(f"DOCX SELF-TEST PASSED: replaced {n_d} tokens, 0 placeholders remaining.")
        if rev_pptx.is_file():
            c_pptx = td / "test.pptx"
            shutil.copy2(rev_pptx, c_pptx)
            n_p = _replace_in_ooxml_zip(c_pptx, mapping, "ppt/slides/")
            with zipfile.ZipFile(c_pptx, "r") as zf:
                for nm in zf.namelist():
                    if nm.startswith("ppt/slides/slide") and nm.endswith(".xml"):
                        assert b"{{SURVEY_" not in zf.read(nm), f"Unreplaced placeholder in {nm}!"
            assert n_p > 0
            print(f"PPTX SELF-TEST PASSED: replaced {n_p} tokens, 0 placeholders remaining.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Path to survey_summary.json")
    parser.add_argument("--docx", type=Path, help="Path to revised .docx file")
    parser.add_argument("--pptx", type=Path, help="Path to revised .pptx file")
    parser.add_argument("--self-test", action="store_true", help="Test token injection on temporary copies")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if not args.summary or not args.summary.is_file():
        parser.error("Provide an existing --summary survey_summary.json file.")
    mapping = build_replacement_map(json.loads(args.summary.read_text(encoding="utf-8")))
    if args.docx:
        n_d = _replace_in_ooxml_zip(args.docx, mapping, "word/")
        print(f"Updated {args.docx}: replaced {n_d} survey tokens.")
    if args.pptx:
        n_p = _replace_in_ooxml_zip(args.pptx, mapping, "ppt/slides/")
        print(f"Updated {args.pptx}: replaced {n_p} survey tokens.")


if __name__ == "__main__":
    main()
