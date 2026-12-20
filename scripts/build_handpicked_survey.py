"""Unified Hand-Picked Subjective Survey Builder.

Reads curated hand-picked cases from:
    outputs/post_defense_survey/handpicked/case_01/, case_02/, ...
each containing:
    - before.png (or before.jpg / before.jpeg)
    - after.png  (or after.jpg / after.jpeg)
    - mask.png   (optional covering mask)
    - case.json  ({label, group in {standard, filipino, occlusion, out_of_scope},
                   has_occlusion, advisory_banner})

Outputs BOTH:
    1. Blinded Online Plates (< 1 MB each):
       outputs/post_defense_survey/handpicked_plates/case_XX.png
       + handpicked_manifest.json
    2. Print-Ready Physical Expert Review Packet (Word DOCX):
       outputs/post_defense_survey/Expert_Physical_Review_Packet.docx
       Matching verbatim Appendix C (1-5 Rating Scale) & WMSU REO 2026-UG-1032.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "outputs" / "post_defense_survey" / "handpicked"
DEFAULT_PLATES_DIR = REPO_ROOT / "outputs" / "post_defense_survey" / "handpicked_plates"
DEFAULT_MANIFEST_OUT = REPO_ROOT / "outputs" / "post_defense_survey" / "handpicked_manifest.json"
DEFAULT_PACKET_OUT = REPO_ROOT / "outputs" / "post_defense_survey" / "Expert_Physical_Review_Packet.docx"

VALID_GROUPS = ("standard", "filipino", "occlusion", "out_of_scope")

WMSU_HEADER_LINES = (
    ("Republic of the Philippines", False, 9.5),
    ("WESTERN MINDANAO STATE UNIVERSITY", True, 11.5),
    ("COLLEGE OF COMPUTING STUDIES", True, 10.0),
    ("DEPARTMENT OF COMPUTER SCIENCE", False, 9.5),
    ("Zamboanga City", False, 9.5),
)

RATING_LEGEND = (
    ("1", "Strongly Disagree", "The photo completely fails to meet this goal."),
    ("2", "Disagree", "The photo mostly fails to meet this goal; major issues remain."),
    ("3", "Neutral / Acceptable", "The photo partially meets this goal with noticeable flaws."),
    ("4", "Agree", "The photo meets this goal well with only minor flaws."),
    ("5", "Strongly Agree", "The photo fully meets this goal clearly and naturally."),
)

APPENDIX_C_QUESTIONS = (
    ("1", "Is the fixed face clear and easy to see?"),
    ("2", "Does the person still have the same basic face shape and features?"),
    ("3", "Is the blurriness mostly gone?"),
    ("4", "Are the graininess, pixel blocks, and weird glitches cleaned up?"),
    ("5", "Does the fixed face look like a real, natural person?"),
    ("6", "Did the parts of the face that were already clear stay the same?"),
    ("7", "Overall, does the photo look good enough?"),
    ("8", "Could someone actually use this photo to help look closely at a face?"),
)

ETHICS_NOTE = (
    "Important Note: These images are just best guesses made by an AI computer program. "
    "They cannot be used as official proof of who someone is. "
    "(Governed under WMSU REO Certificate of Exemption No. 2026-UG-1032.)"
)


def _natural_case_key(path: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)", path.name)
    return (int(m.group(1)) if m else 999999, path.name.lower())


def _find_image(case_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
        cand = case_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _load_font(size: int, *, bold: bool = False):
    candidates = (
        ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf")
        if bold
        else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_square(path: Path, size: int) -> Image.Image:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w == size and h == size:
            return rgb
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (242, 245, 244))
        canvas.paste(rgb, ((side - w) // 2, (side - h) // 2))
        return canvas.resize((size, size), Image.Resampling.LANCZOS)


def render_blinded_plate(
    *,
    blinded_title: str,
    before_path: Path,
    after_path: Path,
    mask_path: Path | None,
    advisory_banner: str,
    max_bytes: int = 1_000_000,
) -> bytes:
    """Render a crisp, print-friendly & web-ready blinded comparison plate (< 1 MB)."""
    has_mask = mask_path is not None and mask_path.is_file()
    panel_sizes = (320, 280, 240) if has_mask else (384, 320, 260)

    for panel in panel_sizes:
        panels_meta: list[tuple[str, Image.Image]] = [
            ("Original Input", _fit_square(before_path, panel)),
        ]
        if has_mask and mask_path is not None:
            panels_meta.append(("Covering Mask", _fit_square(mask_path, panel)))
        panels_meta.append(("AI-Restored Output", _fit_square(after_path, panel)))

        n_panels = len(panels_meta)
        pad = 20
        gap = 18
        header_h = 46
        banner_text = (advisory_banner or "").strip()
        banner_h = 34 if banner_text else 0
        label_h = 26
        footer_h = 28

        plate_w = pad * 2 + n_panels * panel + (n_panels - 1) * gap
        plate_h = header_h + (banner_h + 8 if banner_h else 0) + pad // 2 + label_h + panel + footer_h + pad // 2

        canvas = Image.new("RGB", (plate_w, plate_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        f_title = _load_font(20, bold=True)
        f_sub = _load_font(12, bold=False)
        f_banner = _load_font(13, bold=True)
        f_col = _load_font(14, bold=True)
        f_foot = _load_font(11, bold=False)

        # Crisp dark-emerald WMSU header bar (never leaks demographic/method hints)
        draw.rectangle([0, 0, plate_w, header_h], fill=(18, 68, 54))
        draw.text((pad, 11), blinded_title, fill=(255, 255, 255), font=f_title)
        right_hint = "Blinded Visual Evaluation Plate"
        draw.text((plate_w - pad - 185, 16), right_hint, fill=(208, 232, 222), font=f_sub)

        y_cur = header_h + 8
        if banner_text:
            low = banner_text.lower()
            is_block = any(tok in low for tok in ("hard block", "blocked", "65%", "indistinguishable"))
            bg_col = (254, 226, 226) if is_block else (254, 243, 199)
            bd_col = (185, 28, 28) if is_block else (180, 83, 9)
            tx_col = (127, 29, 29) if is_block else (120, 53, 15)
            prefix = "[HARD BLOCK] " if is_block and not banner_text.startswith("[") else (
                "[SYSTEM ADVISORY] " if not banner_text.startswith("[") else ""
            )
            full_banner = prefix + banner_text
            if len(full_banner) > 108:
                full_banner = full_banner[:105] + "..."
            draw.rectangle([pad, y_cur, plate_w - pad, y_cur + banner_h], fill=bg_col, outline=bd_col, width=2)
            draw.text((pad + 10, y_cur + 8), full_banner, fill=tx_col, font=f_banner)
            y_cur += banner_h + 10

        for idx, (col_title, img_panel) in enumerate(panels_meta):
            x0 = pad + idx * (panel + gap)
            draw.text((x0 + 2, y_cur + 3), col_title, fill=(23, 39, 37), font=f_col)
            img_y = y_cur + label_h
            canvas.paste(img_panel, (x0, img_y))
            draw.rectangle([x0, img_y, x0 + panel - 1, img_y + panel - 1], outline=(148, 163, 158), width=2)

        foot_y = y_cur + label_h + panel + 8
        draw.text(
            (pad, foot_y),
            "Experimental AI visual estimate only — not official proof of identity (WMSU REO No. 2026-UG-1032).",
            fill=(82, 96, 92),
            font=f_foot,
        )

        buf = io.BytesIO()
        canvas.save(buf, format="PNG", optimize=True, compress_level=9)
        raw = buf.getvalue()
        if len(raw) < max_bytes:
            return raw

    # Final fallback: high-quality quantized PNG strictly under max_bytes
    buf = io.BytesIO()
    canvas.quantize(colors=256).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


_HEX_COLOR_RE = re.compile(r"^[0-9A-Fa-f]{6}$")
_BORDER_SZ_RE = re.compile(r"^\d{1,3}$")


def _set_cell_shading(cell, fill_hex: str) -> None:
    if not isinstance(fill_hex, str) or not _HEX_COLOR_RE.fullmatch(fill_hex):
        raise ValueError(f"Invalid 6-digit hex fill color: {fill_hex!r}")
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _set_cell_margins(cell, *, top: int = 45, bottom: int = 45, left: int = 80, right: int = 80) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_table_borders(table, color: str = "94A3B8", sz: str = "4") -> None:
    if not isinstance(color, str) or not _HEX_COLOR_RE.fullmatch(color):
        raise ValueError(f"Invalid 6-digit hex border color: {color!r}")
    sz_str = str(sz)
    if not _BORDER_SZ_RE.fullmatch(sz_str):
        raise ValueError(f"Invalid border size: {sz!r}")
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        edge = OxmlElement(f"w:{side}")
        edge.set(qn("w:val"), "single")
        edge.set(qn("w:sz"), sz_str)
        edge.set(qn("w:space"), "0")
        edge.set(qn("w:color"), color)
        borders.append(edge)
    tbl_pr.append(borders)


def _add_run(p, text: str, *, bold: bool = False, italic: bool = False, size: float = 9.5, color: RGBColor | None = None):
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    return run


def build_expert_physical_packet(cases: list[dict[str, Any]], packet_out: Path) -> None:
    """Build print-ready Physical Expert Review Packet DOCX (Cover + 1 page per blinded case)."""
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(0.48)
        sec.bottom_margin = Inches(0.45)
        sec.left_margin = Inches(0.58)
        sec.right_margin = Inches(0.58)

    emerald = RGBColor(0x12, 0x44, 0x36)
    slate = RGBColor(0x1E, 0x29, 0x3B)
    muted = RGBColor(0x47, 0x55, 0x69)

    # ---------------- COVER PAGE ----------------
    for line_text, is_bold, pt in WMSU_HEADER_LINES:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1)
        _add_run(p, line_text, bold=is_bold, size=pt, color=emerald if is_bold else slate)

    p_div = doc.add_paragraph()
    p_div.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_div.paragraph_format.space_before = Pt(4)
    p_div.paragraph_format.space_after = Pt(8)
    _add_run(p_div, "________________________________________________________________________________", size=8, color=emerald)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(2)
    _add_run(p_title, "Appendix C: Evaluation Form", bold=True, size=14, color=emerald)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(10)
    _add_run(p_sub, "Face Image Review Sheet — Physical Expert Review Packet (1–5 Rating Scale)", bold=True, size=12, color=slate)

    # Study & Reviewer Information Box
    info_tbl = doc.add_table(rows=4, cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(info_tbl, color="124436", sz="6")
    info_rows = (
        ("Project Name:", "Using AI to Sharpen and Fix Blurry Security Camera Faces in Zamboanga City"),
        ("Reviewer Name (optional):", "____________________________________________   Date: ________________________"),
        ("Affiliation / Role:", "____________________________________________   Cohort: [  ] Expert Evaluator"),
        ("Enclosed Blinded Cases:", f"Case 01 through Case {len(cases):02d} ({len(cases)} blinded comparison plates; 1 case per page)"),
    )
    for r_idx, (k, v) in enumerate(info_rows):
        row = info_tbl.rows[r_idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Inches(1.9)
        c1.width = Inches(5.4)
        _set_cell_shading(c0, "E8F3EE")
        _set_cell_margins(c0, top=60, bottom=60, left=100, right=80)
        _set_cell_margins(c1, top=60, bottom=60, left=100, right=80)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        _add_run(p0, k, bold=True, size=9.5, color=emerald)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        _add_run(p1, v, size=9.5, color=slate)

    p_intro = doc.add_paragraph()
    p_intro.paragraph_format.space_before = Pt(12)
    p_intro.paragraph_format.space_after = Pt(6)
    _add_run(
        p_intro,
        "We want to know what you think about the AI-fixed face photos—specifically if they look clear, "
        "keep the person's real face shape, and are actually helpful to look at.",
        size=10,
        color=slate,
    )

    p_how_h = doc.add_paragraph()
    p_how_h.paragraph_format.space_before = Pt(4)
    p_how_h.paragraph_format.space_after = Pt(3)
    _add_run(p_how_h, "How to Fill This Out", bold=True, size=10.5, color=emerald)

    p_how = doc.add_paragraph()
    p_how.paragraph_format.space_after = Pt(8)
    _add_run(
        p_how,
        "Look at the original blurry photo (Left) next to the new AI-fixed photo (Right) on each case page. "
        "Check the rating from 1 to 5 for each question based on what you see using the legend below.",
        size=9.5,
        color=slate,
    )

    # Verbatim Rating Scale Legend Table
    leg_tbl = doc.add_table(rows=1 + len(RATING_LEGEND), cols=3)
    leg_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(leg_tbl, color="94A3B8", sz="4")
    leg_widths = (Inches(0.65), Inches(1.85), Inches(4.80))
    for ci, heading in enumerate(("Rating", "Descriptor", "Definition")):
        cell = leg_tbl.rows[0].cells[ci]
        cell.width = leg_widths[ci]
        _set_cell_shading(cell, "124436")
        _set_cell_margins(cell, top=55, bottom=55, left=90, right=90)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci == 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        _add_run(p, heading, bold=True, size=9.5, color=RGBColor(0xFF, 0xFF, 0xFF))
    for ri, (num, desc, meaning) in enumerate(RATING_LEGEND, start=1):
        bg = "F8FAFC" if ri % 2 == 0 else "FFFFFF"
        for ci, val in enumerate((num, desc, meaning)):
            cell = leg_tbl.rows[ri].cells[ci]
            cell.width = leg_widths[ci]
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=50, bottom=50, left=90, right=90)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            _add_run(p, val, bold=(ci < 2), size=9.5, color=slate)

    p_eth_cover = doc.add_paragraph()
    p_eth_cover.paragraph_format.space_before = Pt(14)
    p_eth_cover.paragraph_format.space_after = Pt(4)
    _add_run(p_eth_cover, ETHICS_NOTE, italic=True, size=9.0, color=muted)

    # ---------------- ONE CLEAN PAGE PER BLINDED CASE ----------------
    for case in cases:
        doc.add_page_break()

        # Compact case header strip
        p_case_head = doc.add_paragraph()
        p_case_head.paragraph_format.space_before = Pt(0)
        p_case_head.paragraph_format.space_after = Pt(3)
        _add_run(p_case_head, f"Sample / Case ID: {case['blinded_id']}", bold=True, size=11.5, color=emerald)
        _add_run(p_case_head, "          Reviewer Initials: ____________    Date: ______________", size=9.0, color=muted)

        # High-res blinded plate embedded at top (sized cleanly so full form fits on ONE page)
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(1)
        p_img.paragraph_format.space_after = Pt(5)
        img_run = p_img.add_run()
        plate_path = Path(case["plate_path"])
        with Image.open(plate_path) as im:
            pw, ph = im.size
        target_w = 5.95
        target_h = target_w * (ph / max(1.0, float(pw)))
        if target_h > 3.15:
            img_run.add_picture(str(plate_path), height=Inches(3.15))
        else:
            img_run.add_picture(str(plate_path), width=Inches(target_w))

        # Exact Appendix C 8-Question Table
        q_tbl = doc.add_table(rows=1 + len(APPENDIX_C_QUESTIONS), cols=7)
        q_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(q_tbl, color="94A3B8", sz="4")
        q_widths = (Inches(0.35), Inches(4.45), Inches(0.50), Inches(0.50), Inches(0.50), Inches(0.50), Inches(0.50))
        q_headers = ("#", "Evaluation Question (Check one box per row: 1 = Strongly Disagree to 5 = Strongly Agree)", "1", "2", "3", "4", "5")
        for ci, h_txt in enumerate(q_headers):
            cell = q_tbl.rows[0].cells[ci]
            cell.width = q_widths[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, "124436")
            _set_cell_margins(cell, top=32, bottom=32, left=55, right=55)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 1 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            _add_run(p, h_txt, bold=True, size=8.5, color=RGBColor(0xFF, 0xFF, 0xFF))

        for ri, (q_num, q_text) in enumerate(APPENDIX_C_QUESTIONS, start=1):
            bg = "F8FAFC" if ri % 2 == 0 else "FFFFFF"
            vals = (q_num, q_text, "\u2610 1", "\u2610 2", "\u2610 3", "\u2610 4", "\u2610 5")
            for ci, val in enumerate(vals):
                cell = q_tbl.rows[ri].cells[ci]
                cell.width = q_widths[ci]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_shading(cell, bg)
                _set_cell_margins(cell, top=30, bottom=30, left=50, right=45)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 1 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(0)
                _add_run(p, val, bold=(ci == 0), size=8.5, color=slate)

        p_avg = doc.add_paragraph()
        p_avg.paragraph_format.space_before = Pt(4)
        p_avg.paragraph_format.space_after = Pt(4)
        _add_run(p_avg, "Overall Average Rating: ", bold=True, size=9.0, color=emerald)
        _add_run(p_avg, "____________ / 5.00", size=9.0, color=slate)

        # Exact Appendix C Extra Notes Table (Occlusion Removal + Overall Utility)
        ex_tbl = doc.add_table(rows=2, cols=2)
        ex_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(ex_tbl, color="94A3B8", sz="4")
        extra_rows = (
            (
                "Occlusion Removal",
                "If something was blocking the face (like a mask or sunglasses), rate how well the AI removed it "
                "(1 = Didn't work at all to 5 = Completely and cleanly removed):\n"
                "\u2610 1     \u2610 2     \u2610 3     \u2610 4     \u2610 5     \u2610 N/A",
            ),
            (
                "Overall Utility",
                "How helpful is this photo overall (1 = Original video was too blurry to fix to "
                "5 = Ready to use as a clear visual aid):\n"
                "\u2610 1     \u2610 2     \u2610 3     \u2610 4     \u2610 5",
            ),
        )
        for ri, (lbl, body) in enumerate(extra_rows):
            c0, c1 = ex_tbl.rows[ri].cells[0], ex_tbl.rows[ri].cells[1]
            c0.width = Inches(1.45)
            c1.width = Inches(5.85)
            c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(c0, "E8F3EE")
            _set_cell_margins(c0, top=35, bottom=35, left=70, right=60)
            _set_cell_margins(c1, top=35, bottom=35, left=70, right=60)
            p0 = c0.paragraphs[0]
            p0.paragraph_format.space_after = Pt(0)
            _add_run(p0, lbl, bold=True, size=8.5, color=emerald)
            p1 = c1.paragraphs[0]
            p1.paragraph_format.space_after = Pt(0)
            _add_run(p1, body, size=8.5, color=slate)

        p_comm = doc.add_paragraph()
        p_comm.paragraph_format.space_before = Pt(5)
        p_comm.paragraph_format.space_after = Pt(2)
        _add_run(p_comm, "Other Comments or Suggestions:", bold=True, size=8.5, color=emerald)

        for _ in range(2):
            p_line = doc.add_paragraph()
            p_line.paragraph_format.space_before = Pt(2)
            p_line.paragraph_format.space_after = Pt(3)
            _add_run(
                p_line,
                "____________________________________________________________________________________________________",
                size=8.5,
                color=muted,
            )

        p_foot = doc.add_paragraph()
        p_foot.paragraph_format.space_before = Pt(2)
        p_foot.paragraph_format.space_after = Pt(0)
        _add_run(p_foot, ETHICS_NOTE, italic=True, size=7.8, color=muted)

    packet_out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(packet_out))


def build_handpicked_survey(
    *,
    input_dir: Path,
    plates_dir: Path,
    manifest_out: Path,
    packet_out: Path,
    max_plate_bytes: int = 1_000_000,
) -> dict[str, Any]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Hand-picked input folder does not exist: {input_dir}")

    case_dirs = sorted(
        [p for p in input_dir.iterdir() if p.is_dir() and re.match(r"^(case|item)_\d+", p.name, re.I)],
        key=_natural_case_key,
    )
    if not case_dirs:
        raise ValueError(
            f"No case_XX/ (or item_XX/) folders found inside {input_dir}. "
            "Copy survey_ready/item_XX/ folders here and rename as case_01, case_02, ..."
        )

    plates_dir.mkdir(parents=True, exist_ok=True)
    manifest_cases: list[dict[str, Any]] = []

    for idx, cdir in enumerate(case_dirs, start=1):
        before_path = _find_image(cdir, "before")
        after_path = _find_image(cdir, "after")
        mask_path = _find_image(cdir, "mask")
        if before_path is None or after_path is None:
            raise ValueError(f"Case folder {cdir.name} must contain both before.* and after.* images.")

        meta_path = cdir / "case.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        group = str(meta.get("group") or "standard").strip().lower()
        if group not in VALID_GROUPS:
            raise ValueError(f"Invalid group {group!r} in {cdir.name}/case.json; expected one of {VALID_GROUPS}.")

        case_id = f"case_{idx:02d}"
        blinded_id = f"Case {idx:02d}"
        advisory_banner = str(meta.get("advisory_banner") or "").strip()
        has_occlusion = bool(meta.get("has_occlusion", group == "occlusion" or mask_path is not None))
        label = str(meta.get("label") or cdir.name).strip()

        plate_bytes = render_blinded_plate(
            blinded_title=blinded_id,
            before_path=before_path,
            after_path=after_path,
            mask_path=mask_path,
            advisory_banner=advisory_banner,
            max_bytes=max_plate_bytes,
        )
        if len(plate_bytes) >= max_plate_bytes:
            raise ValueError(f"Rendered plate {case_id}.png ({len(plate_bytes)} bytes) exceeds {max_plate_bytes} bytes.")

        plate_file = plates_dir / f"{case_id}.png"
        plate_file.write_bytes(plate_bytes)

        manifest_cases.append({
            "case_id": case_id,
            "blinded_id": blinded_id,
            "source_folder": cdir.name,
            "label": label,
            "group": group,
            "has_occlusion": has_occlusion,
            "has_mask_panel": bool(mask_path is not None),
            "advisory_banner": advisory_banner,
            "source_filename": str(meta.get("source_filename") or ""),
            "plate_filename": plate_file.name,
            "plate_path": str(plate_file.resolve()),
            "plate_bytes": len(plate_bytes),
            "plate_sha256": hashlib.sha256(plate_bytes).hexdigest(),
        })

    build_expert_physical_packet(manifest_cases, packet_out)

    manifest = {
        "policy": "forensic-dgp-handpicked-survey-v1",
        "ethics_clearance": "WMSU REO Certificate of Exemption No. 2026-UG-1032",
        "rating_scale": "1-5 (Appendix C)",
        "case_count": len(manifest_cases),
        "group_counts": {g: sum(1 for c in manifest_cases if c["group"] == g) for g in VALID_GROUPS},
        "plates_dir": str(plates_dir.resolve()),
        "packet_docx": str(packet_out.resolve()),
        "cases": manifest_cases,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    manifest_out.write_text(manifest_text, encoding="utf-8")
    (plates_dir / "handpicked_manifest.json").write_text(manifest_text, encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build blinded online survey plates and physical Expert Review Packet DOCX.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--plates-dir", type=Path, default=DEFAULT_PLATES_DIR)
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_OUT)
    parser.add_argument("--packet-out", type=Path, default=DEFAULT_PACKET_OUT)
    parser.add_argument("--max-plate-bytes", type=int, default=1_000_000)
    args = parser.parse_args()

    manifest = build_handpicked_survey(
        input_dir=args.input_dir,
        plates_dir=args.plates_dir,
        manifest_out=args.manifest_out,
        packet_out=args.packet_out,
        max_plate_bytes=args.max_plate_bytes,
    )
    print(f"Built {manifest['case_count']} blinded plates -> {args.plates_dir}")
    print(f"Group counts: {manifest['group_counts']}")
    print(f"Manifest saved -> {args.manifest_out}")
    print(f"Physical Expert Packet saved -> {args.packet_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
