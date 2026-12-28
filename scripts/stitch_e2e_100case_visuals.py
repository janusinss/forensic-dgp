#!/usr/bin/env python3
"""Render high-resolution BEFORE/AFTER visual contact sheets for the E2E 100-case audit.

Pure PIL + NumPy (zero PyTorch / ONNX imports).
Generates:
  - outputs/e2e_100case_audit/visual_masked_before_after.png
  - outputs/e2e_100case_audit/visual_unmasked_before_after.png
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_ROOT = REPO_ROOT / "outputs" / "e2e_100case_audit"
MANIFEST_PATH = AUDIT_ROOT / "cohort_100_manifest.json"
R0_RECEIPT_PATH = AUDIT_ROOT / "r0" / "receipt_r0.json"
R1_RECEIPT_PATH = AUDIT_ROOT / "r1" / "receipt_r1.json"
R0_EXTRACTED = AUDIT_ROOT / "r0" / "extracted"
R1_EXTRACTED = AUDIT_ROOT / "r1" / "extracted"

OUT_MASKED = AUDIT_ROOT / "visual_masked_before_after.png"
OUT_UNMASKED = AUDIT_ROOT / "visual_unmasked_before_after.png"

SEED = 20261228
TILE_SIZE = 256
GAP_X = 8
GAP_Y = 10
PAD_X = 16
TITLE_H = 68
COL_HEADER_H = 34
SECTION_H = 30
CELL_HEADER_H = 22
CELL_FOOTER_H = 44
FOOTER_NOTE_H = 34
COLS = 5

BG_COLOR = (15, 20, 27)
CARD_BG = (23, 30, 39)
BORDER_COLOR = (46, 58, 74)
HEADER_BG = (20, 27, 36)
SECTION_BG = (29, 39, 52)
TEXT_LIGHT = (235, 241, 247)
TEXT_MUTED = (158, 174, 193)
ACCENT_GREEN = (74, 212, 114)
ACCENT_RED = (250, 96, 88)
ACCENT_AMBER = (242, 190, 74)
ACCENT_CYAN = (68, 222, 238)
ACCENT_BLUE = (108, 174, 255)

MASKED_GROUP_1 = [
    "m46_clean_control",
    "m19_compound_jpeg_mosaic",
    "m11_coarse_pixelation",
    "m10_medium_pixelation",
    "m33_heavy_codec",
    "m01_fine_pixelation",
]
MASKED_GROUP_2 = [
    "m49_clean_control",
    "m48_clean_control",
    "m23_lowlight_noise",
    "m38_joint_lowlight_blur_codec",
    "m25_lowlight_noise",
    "m16_compound_jpeg_mosaic",
]

UNMASKED_GROUP_1 = [
    "u04_fine_pixelation",
    "u16_compound_jpeg_mosaic",
    "u12_coarse_pixelation",
    "u50_clean_control",
    "u10_medium_pixelation",
    "u26_motion_blur",
    "u39_joint_lowlight_blur_codec",
    "u07_medium_pixelation",
]
UNMASKED_GROUP_2 = [
    "u17_compound_jpeg_mosaic",
    "u18_compound_jpeg_mosaic",
    "u33_heavy_codec",
    "u37_joint_lowlight_blur_codec",
    "u24_lowlight_noise",
    "u36_joint_lowlight_blur_codec",
    "u44_glare_or_scanlines",
    "u09_medium_pixelation",
]
UNMASKED_GROUP_3 = [
    "u29_motion_blur",
    "u49_clean_control",
    "u47_clean_control",
    "u48_clean_control",
]


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\consolab.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    )
    for path in candidates:
        p = Path(path)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


FONT_TITLE = load_font(22, bold=True)
FONT_SUB = load_font(13, bold=False)
FONT_COL = load_font(12, bold=True)
FONT_SEC = load_font(13, bold=True)
FONT_CELL_H = load_font(11, bold=True)
FONT_CELL_F = load_font(10, bold=False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rgb_256(path: Path) -> Image.Image:
    if not path.exists():
        img = Image.new("RGB", (TILE_SIZE, TILE_SIZE), (45, 25, 25))
        draw = ImageDraw.Draw(img)
        draw.text((16, 118), f"MISSING:\n{path.name}", fill=ACCENT_RED, font=FONT_CELL_H)
        return img
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (TILE_SIZE, TILE_SIZE):
            rgb = rgb.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
        return rgb


def load_mask_bool(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((TILE_SIZE, TILE_SIZE), dtype=bool)
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"))
    if arr.shape != (TILE_SIZE, TILE_SIZE):
        arr = np.asarray(
            Image.fromarray(arr).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.NEAREST)
        )
    return arr > 127


def make_mask_diff_tile(base_img: Image.Image, m0: np.ndarray, m1: np.ndarray) -> Image.Image:
    base = np.asarray(base_img, dtype=np.float32)
    # Darken background slightly so mask colors pop crisply.
    out = base * 0.52

    only0 = m0 & (~m1)
    only1 = m1 & (~m0)
    both = m0 & m1

    # Semi-transparent fill: R0-only=Red, R1-only=Cyan, Overlap=Yellow
    out[only0] = out[only0] * 0.25 + np.array([255.0, 58.0, 58.0]) * 0.75
    out[only1] = out[only1] * 0.25 + np.array([32.0, 226.0, 244.0]) * 0.75
    out[both] = out[both] * 0.35 + np.array([255.0, 220.0, 48.0]) * 0.65

    # Crisp 1px boundary contours via 4-neighbor shift (pure NumPy)
    def edge_of(mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        interior = (
            padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
            & mask
        )
        return mask & (~interior)

    out[edge_of(only0)] = np.array([255.0, 120.0, 120.0])
    out[edge_of(only1)] = np.array([120.0, 250.0, 255.0])
    out[edge_of(both)] = np.array([255.0, 248.0, 140.0])

    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

    # Small corner legend when both masks are empty so the user knows immediately.
    if not (m0.any() or m1.any()):
        draw = ImageDraw.Draw(img)
        draw.rectangle((66, 114, 190, 142), fill=(15, 20, 27), outline=BORDER_COLOR)
        draw.text((76, 121), "BOTH MASKS = 0 px", fill=ACCENT_GREEN, font=FONT_CELL_H)
    return img


def fmt_num(val: Any, nd: int = 3, na: str = "n/a") -> str:
    if val is None:
        return na
    try:
        return f"{float(val):.{nd}f}"
    except (TypeError, ValueError):
        return na


def short_cfg(cfg: Any) -> str:
    if cfg is None:
        return "none"
    s = str(cfg)
    mapping = {
        "large_sw_adain": "lsw_adain",
        "prog_from_c2": "prog_c2",
        "thin_rim_local": "thin_rim",
        "base_w1": "base_w1",
        "d3_w1": "d3_w1",
    }
    return mapping.get(s, s[:10])


def short_route(route: Any) -> str:
    if not route:
        return "none"
    s = str(route)
    mapping = {
        "adaptive_bspline_ddnm_v2": "ddnm_v2",
        "compound_artifact_preparation": "compound",
        "picture_region_gaussian": "pic_gauss",
        "irregular_mosaic_gaussian": "irr_mosaic",
        "face_gaussian": "face_gauss",
        "low_light_recovery": "low_light",
        "motion_deblur": "deblur",
        "scanline_cleanup": "scanline",
        "macroblock_fbcnn": "fbcnn",
        "macroblock_hevc": "hevc",
        "noise_denoise": "noise",
        "chroma_debleeding": "debleed",
        "protect_auto": "protect",
        "direct": "direct",
    }
    return mapping.get(s, s[:10])


def choose_stratified_masked(manifest_cases: list[dict[str, Any]], excluded: set[str]) -> list[str]:
    rng = random.Random(SEED)
    by_regime: dict[str, list[str]] = defaultdict(list)
    used_regimes: set[str] = set()
    for c in manifest_cases:
        if not c["is_masked"]:
            continue
        if c["case_id"] in excluded:
            used_regimes.add(c["regime"])
        else:
            by_regime[c["regime"]].append(c["case_id"])

    all_regimes = sorted(by_regime.keys())
    uncovered = [r for r in all_regimes if r not in used_regimes]
    covered = [r for r in all_regimes if r in used_regimes]

    chosen: list[str] = []
    # Guarantee all remaining uncovered regimes are represented first.
    for reg in uncovered:
        pool = sorted(by_regime[reg])
        chosen.append(rng.choice(pool))

    # Fill up to 8 total with 1 deterministic random pick per distinct regime.
    rng.shuffle(covered)
    for reg in covered:
        if len(chosen) >= 8:
            break
        pool = sorted(by_regime[reg])
        if pool:
            chosen.append(rng.choice(pool))

    # If still fewer than 8, sample from remaining unused masked cases.
    if len(chosen) < 8:
        chosen_set = set(chosen) | excluded
        rem = sorted(
            c["case_id"]
            for c in manifest_cases
            if c["is_masked"] and c["case_id"] not in chosen_set
        )
        rng.shuffle(rem)
        chosen.extend(rem[: 8 - len(chosen)])

    return chosen


def draw_truncated(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    max_width: int,
) -> None:
    if draw.textlength(text, font=font) <= max_width:
        draw.text(xy, text, font=font, fill=fill)
        return
    trimmed = text
    while len(trimmed) > 3 and draw.textlength(trimmed + "..", font=font) > max_width:
        trimmed = trimmed[:-1]
    draw.text(xy, trimmed + "..", font=font, fill=fill)


def unmasked_tag(c0: dict[str, Any], c1: dict[str, Any], r0_raw_px: int, r1_raw_px: int) -> tuple[str, tuple[int, int, int]]:
    px0 = int(c0["auto_detected_pixels"] or 0)
    px1 = int(c1["auto_detected_pixels"] or 0)
    f0 = bool(c0["catastrophic_id_flip"])
    f1 = bool(c1["catastrophic_id_flip"])
    tags: list[str] = []
    color = TEXT_MUTED

    if f0 and not f1:
        tags.append("FLIP FIXED")
        color = ACCENT_GREEN
    elif not f0 and f1:
        tags.append("NEW FLIP")
        color = ACCENT_RED
    elif f0 and f1:
        tags.append("FLIP KEPT")
        color = ACCENT_RED

    if px0 > 0 and px1 == 0:
        tags.append("FP FIXED")
        if color == TEXT_MUTED:
            color = ACCENT_GREEN
    elif px0 == 0 and px1 > 0:
        tags.append("NEW FP")
        color = ACCENT_RED
    elif px0 > 0 and px1 > 0:
        if px1 < px0 * 0.5:
            tags.append(f"FP -{100*(px0-px1)/px0:.0f}%")
            if color == TEXT_MUTED:
                color = ACCENT_AMBER
        else:
            tags.append("FP KEPT")
            if color == TEXT_MUTED:
                color = ACCENT_AMBER
    elif r0_raw_px > 0 and r1_raw_px == 0:
        tags.append("RAW FP FIXED")
        if color == TEXT_MUTED:
            color = ACCENT_GREEN
    elif not tags:
        tags.append("CLEAN OK")
        color = ACCENT_GREEN

    return " | ".join(tags), color


def render_sheet(
    title: str,
    subtitle: str,
    sections: list[tuple[str, list[str]]],
    mode: str,
    manifest_by_id: dict[str, dict[str, Any]],
    r0_by_id: dict[str, dict[str, Any]],
    r1_by_id: dict[str, dict[str, Any]],
    out_path: Path,
) -> dict[str, Any]:
    col_titles = [
        "Input (Degraded)",
        "Round 0 (s1_then_s2)",
        "Round 1 (s1_then_s2)",
        "Mask Overlay Diff (R0=Red, R1=Cyan, Overlap=Yellow)",
        "GT / Reference",
    ]
    cell_w = TILE_SIZE
    cell_h = CELL_HEADER_H + TILE_SIZE + CELL_FOOTER_H
    canvas_w = PAD_X * 2 + COLS * cell_w + (COLS - 1) * GAP_X

    n_rows = sum(len(ids) for _, ids in sections)
    canvas_h = (
        TITLE_H
        + COL_HEADER_H
        + len(sections) * (SECTION_H + GAP_Y)
        + n_rows * (cell_h + GAP_Y)
        + FOOTER_NOTE_H
        + 12
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    # Top title banner
    draw.rectangle((0, 0, canvas_w, TITLE_H), fill=HEADER_BG)
    draw.line((0, TITLE_H, canvas_w, TITLE_H), fill=BORDER_COLOR, width=1)
    draw.text((PAD_X, 12), title, font=FONT_TITLE, fill=TEXT_LIGHT)
    draw.text((PAD_X, 42), subtitle, font=FONT_SUB, fill=TEXT_MUTED)

    # Column headers
    y_col = TITLE_H
    draw.rectangle((0, y_col, canvas_w, y_col + COL_HEADER_H), fill=(21, 28, 38))
    draw.line((0, y_col + COL_HEADER_H, canvas_w, y_col + COL_HEADER_H), fill=BORDER_COLOR, width=1)
    for col_idx, col_name in enumerate(col_titles):
        cx = PAD_X + col_idx * (cell_w + GAP_X)
        draw_truncated(draw, (cx + 6, y_col + 10), col_name, FONT_COL, ACCENT_BLUE, cell_w - 10)

    y = y_col + COL_HEADER_H + GAP_Y
    all_case_ids: list[str] = []

    for sec_title, case_ids in sections:
        draw.rectangle((PAD_X, y, canvas_w - PAD_X, y + SECTION_H), fill=SECTION_BG, outline=BORDER_COLOR)
        draw.text((PAD_X + 10, y + 7), sec_title, font=FONT_SEC, fill=TEXT_LIGHT)
        y += SECTION_H + GAP_Y

        for cid in case_ids:
            all_case_ids.append(cid)
            m_case = manifest_by_id[cid]
            regime = m_case["regime"]
            rec0 = r0_by_id[cid]
            rec1 = r1_by_id[cid]
            c0 = rec0["paths"]["s1_then_s2"]
            c1 = rec1["paths"]["s1_then_s2"]
            r0_raw = rec0["paths"]["s2_raw_only"]
            r1_raw = rec1["paths"]["s2_raw_only"]

            deg_img = load_rgb_256(AUDIT_ROOT / m_case["degraded_relpath"])
            gt_img = load_rgb_256(AUDIT_ROOT / m_case["gt_clean_relpath"])
            r0_img = load_rgb_256(R0_EXTRACTED / "images" / cid / "s1_then_s2.png")
            r1_img = load_rgb_256(R1_EXTRACTED / "images" / cid / "s1_then_s2.png")
            m0 = load_mask_bool(R0_EXTRACTED / "masks" / cid / "s1_then_s2_mask.png")
            m1 = load_mask_bool(R1_EXTRACTED / "masks" / cid / "s1_then_s2_mask.png")
            diff_img = make_mask_diff_tile(deg_img, m0, m1)

            px0 = int(c0["auto_detected_pixels"] or 0)
            px1 = int(c1["auto_detected_pixels"] or 0)
            dpx = px1 - px0
            seam0 = c0["mask_boundary_seam_discontinuity"]
            seam1 = c1["mask_boundary_seam_discontinuity"]
            cfg0 = short_cfg((c0.get("stage2b") or {}).get("chosen_config"))
            cfg1 = short_cfg((c1.get("stage2b") or {}).get("chosen_config"))
            rt0 = short_route((c0.get("stage1") or {}).get("route"))
            rt1 = short_route((c1.get("stage1") or {}).get("route"))
            cos_in = rec0.get("arcface_cos_degraded")
            cos0 = c0["arcface_cos"]
            cos1 = c1["arcface_cos"]
            fiqa0 = c0["fiqa"]
            fiqa1 = c1["fiqa"]
            mae0 = c0["mae"]
            mae1 = c1["mae"]

            tiles: list[tuple[Image.Image, str, str, str, tuple[int, int, int]]] = []
            if mode == "masked":
                dseam_s = (
                    f"dSeam={seam1 - seam0:+.2f}"
                    if (seam0 is not None and seam1 is not None)
                    else "dSeam=n/a"
                )
                seam_col = TEXT_MUTED
                if seam0 is not None and seam1 is not None:
                    if seam1 - seam0 < -0.5:
                        seam_col = ACCENT_GREEN
                    elif seam1 - seam0 > 0.5:
                        seam_col = ACCENT_RED

                tiles = [
                    (
                        deg_img,
                        f"{cid}",
                        f"regime: {regime}",
                        f"degCos={fmt_num(cos_in, 3)} | src={m_case.get('crop_method','?')}",
                        TEXT_MUTED,
                    ),
                    (
                        r0_img,
                        f"R0 | {rt0} | {cfg0}",
                        f"FIQA={fmt_num(fiqa0,3)}  Seam={fmt_num(seam0,2)}",
                        f"Cos={fmt_num(cos0,3)}  px={px0}  Q={c0['stage2b'].get('best_Q')}",
                        TEXT_LIGHT,
                    ),
                    (
                        r1_img,
                        f"R1 | {rt1} | {cfg1}",
                        f"FIQA={fmt_num(fiqa1,3)}  Seam={fmt_num(seam1,2)}",
                        f"Cos={fmt_num(cos1,3)}  px={px1}  Q={c1['stage2b'].get('best_Q')}",
                        seam_col if seam_col != TEXT_MUTED else TEXT_LIGHT,
                    ),
                    (
                        diff_img,
                        f"Mask Diff ({dpx:+d} px)",
                        f"R0={int(m0.sum())} R1={int(m1.sum())} ov={int((m0 & m1).sum())}",
                        f"{dseam_s} | outChg={c1.get('outside_mask_changed_bytes')}",
                        ACCENT_CYAN if dpx != 0 else TEXT_MUTED,
                    ),
                    (
                        gt_img,
                        "GT / Clean Reference",
                        f"OutMAE: {fmt_num(c0['outside_mask_mae'],4)}->{fmt_num(c1['outside_mask_mae'],4)}",
                        f"Cos: {fmt_num(cos0,3)}->{fmt_num(cos1,3)}",
                        (
                            ACCENT_GREEN
                            if (cos0 is not None and cos1 is not None and cos1 > cos0 + 0.01)
                            else (
                                ACCENT_RED
                                if (cos0 is not None and cos1 is not None and cos1 < cos0 - 0.05)
                                else TEXT_MUTED
                            )
                        ),
                    ),
                ]
            else:
                tag_txt, tag_col = unmasked_tag(
                    c0,
                    c1,
                    int(r0_raw["auto_detected_pixels"] or 0),
                    int(r1_raw["auto_detected_pixels"] or 0),
                )
                probe_s = " [Probe=T]" if rec0.get("v34_is_clean_control_probe") else ""
                p0 = (c0.get("stage1") or {}).get("pixelation_grid_period_px")
                p1 = (c1.get("stage1") or {}).get("pixelation_grid_period_px")
                p_txt0 = f" P={p0:.0f}" if isinstance(p0, (int, float)) else ""
                p_txt1 = f" P={p1:.0f}" if isinstance(p1, (int, float)) else ""

                tiles = [
                    (
                        deg_img,
                        f"{cid}{probe_s}",
                        f"regime: {regime}",
                        f"degCos={fmt_num(cos_in,3)} | rawFP:{int(r0_raw['auto_detected_pixels'] or 0)}->{int(r1_raw['auto_detected_pixels'] or 0)}",
                        TEXT_MUTED,
                    ),
                    (
                        r0_img,
                        f"R0 | {rt0}{p_txt0} | flip={c0['catastrophic_id_flip']}",
                        f"Cos={fmt_num(cos0,3)}  MAE={fmt_num(mae0,4)}",
                        f"S2A={px0}px  FIQA={fmt_num(fiqa0,3)}  cfg={cfg0}",
                        ACCENT_RED if c0["catastrophic_id_flip"] else TEXT_LIGHT,
                    ),
                    (
                        r1_img,
                        f"R1 | {rt1}{p_txt1} | flip={c1['catastrophic_id_flip']}",
                        f"Cos={fmt_num(cos1,3)}  MAE={fmt_num(mae1,4)}",
                        f"S2A={px1}px  FIQA={fmt_num(fiqa1,3)}  cfg={cfg1}",
                        ACCENT_RED if c1["catastrophic_id_flip"] else (ACCENT_GREEN if c0["catastrophic_id_flip"] else TEXT_LIGHT),
                    ),
                    (
                        diff_img,
                        f"Mask Diff ({dpx:+d} px)",
                        f"R0={int(m0.sum())} R1={int(m1.sum())} ov={int((m0 & m1).sum())}",
                        f"f0={','.join((c0['stage2a'] or {}).get('families_triggered') or []) or '-'}",
                        ACCENT_CYAN if (m0.any() or m1.any()) else ACCENT_GREEN,
                    ),
                    (
                        gt_img,
                        tag_txt,
                        f"Cos: {fmt_num(cos0,3)} -> {fmt_num(cos1,3)}",
                        f"MAE: {fmt_num(mae0,4)} -> {fmt_num(mae1,4)}",
                        tag_col,
                    ),
                ]

            for col_idx, (img, hdr, line1, line2, accent) in enumerate(tiles):
                cx = PAD_X + col_idx * (cell_w + GAP_X)
                draw.rectangle((cx, y, cx + cell_w, y + cell_h), fill=CARD_BG, outline=BORDER_COLOR)
                draw_truncated(draw, (cx + 5, y + 5), hdr, FONT_CELL_H, accent if col_idx == 4 else TEXT_LIGHT, cell_w - 10)
                canvas.paste(img, (cx, y + CELL_HEADER_H))
                draw.line((cx, y + CELL_HEADER_H, cx + cell_w, y + CELL_HEADER_H), fill=BORDER_COLOR, width=1)
                draw.line(
                    (cx, y + CELL_HEADER_H + TILE_SIZE, cx + cell_w, y + CELL_HEADER_H + TILE_SIZE),
                    fill=BORDER_COLOR,
                    width=1,
                )
                draw_truncated(draw, (cx + 5, y + CELL_HEADER_H + TILE_SIZE + 6), line1, FONT_CELL_F, accent, cell_w - 10)
                draw_truncated(draw, (cx + 5, y + CELL_HEADER_H + TILE_SIZE + 24), line2, FONT_CELL_F, TEXT_MUTED, cell_w - 10)

            y += cell_h + GAP_Y

    # Footer legend
    draw.rectangle((0, canvas_h - FOOTER_NOTE_H, canvas_w, canvas_h), fill=HEADER_BG)
    draw.line((0, canvas_h - FOOTER_NOTE_H, canvas_w, canvas_h - FOOTER_NOTE_H), fill=BORDER_COLOR, width=1)
    legend = (
        f"Deterministic seed={SEED} | Tile={TILE_SIZE}x{TILE_SIZE} | "
        "Mask Overlay: Red=R0-only, Cyan=R1-only, Yellow=Overlap | "
        "Sources: receipt_r0.json (measured R0) vs receipt_r1.json (measured R1; full R1 rejected by ratchet analysis, cherry-picked afterward)."
    )
    draw_truncated(draw, (PAD_X, canvas_h - FOOTER_NOTE_H + 10), legend, FONT_CELL_F, TEXT_MUTED, canvas_w - PAD_X * 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return {
        "path": str(out_path),
        "width": canvas.width,
        "height": canvas.height,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "rows": n_rows,
        "case_ids": all_case_ids,
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    r0 = json.loads(R0_RECEIPT_PATH.read_text(encoding="utf-8"))
    r1 = json.loads(R1_RECEIPT_PATH.read_text(encoding="utf-8"))

    manifest_by_id = {c["case_id"]: c for c in manifest["cases"]}
    r0_by_id = {c["case_id"]: c for c in r0["cases"]}
    r1_by_id = {c["case_id"]: c for c in r1["cases"]}

    excluded_masked = set(MASKED_GROUP_1) | set(MASKED_GROUP_2)
    masked_group_3 = choose_stratified_masked(manifest["cases"], excluded_masked)

    masked_sections = [
        ("A. 6 Most-Improved / Key Diagnostic Masked Cases (rim, Voronoi, rescued FN, codec)", MASKED_GROUP_1),
        ("B. 6 Worst Remaining / R1 Seam-Regression Diagnostic Masked Cases (pure Fix #2B & #2A evidence)", MASKED_GROUP_2),
        (f"C. 8 Stratified Random Masked Cases Covering Remaining Regimes (seed={SEED})", masked_group_3),
    ]
    unmasked_sections = [
        ("A. 8 Resolved, Remaining & New Stage 2A False-Positive Cases (s1_then_s2)", UNMASKED_GROUP_1),
        ("B. 8 Key Resolved, New & Remaining Stage 1 Identity-Flip Cases (s1_then_s2)", UNMASKED_GROUP_2),
        ("C. 4 Additional Resolved Raw-FP & Clean-Control Probe Cases", UNMASKED_GROUP_3),
    ]

    info_masked = render_sheet(
        title="E2E 100-Case Audit — Masked Cohort BEFORE (R0) vs AFTER (R1) Contact Sheet (20 x 5)",
        subtitle=(
            "Measured R0 (Seam=18.10, FIQA=0.4727, Cos=0.4136, F1=0.9245) vs "
            "Measured R1 (Seam=25.11 [+7.02 REJECTED], FIQA=0.4710, Cos=0.3953, F1=0.9333) | outChg=0 on 100% of S2B runs"
        ),
        sections=masked_sections,
        mode="masked",
        manifest_by_id=manifest_by_id,
        r0_by_id=r0_by_id,
        r1_by_id=r1_by_id,
        out_path=OUT_MASKED,
    )

    info_unmasked = render_sheet(
        title="E2E 100-Case Audit — Unmasked Cohort BEFORE (R0) vs AFTER (R1) Contact Sheet (20 x 5)",
        subtitle=(
            "Measured R0 (Cos=0.6527, MAE=0.0919, PSNR=20.10 dB, Flips=8, S2A FP=7) vs "
            "Measured R1 (Cos=0.6589, MAE=0.0905, PSNR=20.30 dB, Flips=8, S2A FP=6) | u17 FIXED (+0.5490), u18 NEW FLIP, u07 NEW FP"
        ),
        sections=unmasked_sections,
        mode="unmasked",
        manifest_by_id=manifest_by_id,
        r0_by_id=r0_by_id,
        r1_by_id=r1_by_id,
        out_path=OUT_UNMASKED,
    )

    print(json.dumps({"masked": info_masked, "unmasked": info_unmasked}, indent=2))


if __name__ == "__main__":
    main()
