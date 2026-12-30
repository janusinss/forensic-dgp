#!/usr/bin/env python3
"""Contact-sheet stitcher for the 50/50 Fresh Cohort Post-SR Polish Benchmark.

Thesis Title:
    Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City

Renders two 12-row dark-slate PIL contact sheets (matching visual_sr_comparison.png)
comparing Round 1 Baseline vs Winner across Track A (restoration-only) and Track B
(mask-completion), including unscaled 1:1 native 1024px Eye+Mouth zoom crops:
  - outputs/exp_post_sr/visual_fresh50_restoration_only.png
  - outputs/exp_post_sr/visual_fresh50_mask_completion.png

Serial 2-thread execution:
  - OMP/MKL/OPENBLAS/NUMEXPR locked to 2 before numpy/cv2 imports
  - cv2.setNumThreads(2)
  - Zero GPU / zero multiprocessing
"""
from __future__ import annotations

import os

for _env_key, _env_val in (
    ("OMP_NUM_THREADS", "2"),
    ("MKL_NUM_THREADS", "2"),
    ("OPENBLAS_NUM_THREADS", "2"),
    ("NUMEXPR_NUM_THREADS", "2"),
):
    os.environ.setdefault(_env_key, _env_val)

import argparse
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(2)

THESIS_TITLE = "Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City"
DARK_LAB_L_THRESHOLD = 55.0
MAX_ROWS = 12
PANEL_SZ = 256
ZOOM_CROP_SZ = 128

# Canonical FFHQ-aligned 1:1 native crop coordinates in 1024x1024 space
# (matches scripts/benchmark_post_sr_upscaler.py visual_sr_comparison.png).
EYE_BOX = (288, 360, 288 + ZOOM_CROP_SZ, 360 + ZOOM_CROP_SZ)
MOUTH_BOX = (448, 652, 448 + ZOOM_CROP_SZ, 652 + ZOOM_CROP_SZ)

# Dark slate theme matching outputs/exp_post_sr/visual_sr_comparison.png
BG_COLOR = (12, 18, 32)
PANEL_BG = (20, 29, 47)
HEADER_BG = (17, 24, 39)
BORDER_COLOR = (51, 65, 85)
TEXT_PRIMARY = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
ACCENT_CYAN = (34, 211, 238)
WIN_GREEN = (74, 222, 128)
WIN_HEADER_BG = (16, 48, 42)
BADGE_DARK_BG = (120, 53, 15)
BADGE_DARK_FG = (253, 224, 71)
BADGE_DARK_BORDER = (245, 158, 11)
BADGE_OK_BG = (20, 83, 45)
BADGE_OK_FG = (134, 239, 172)
BADGE_OK_BORDER = (74, 222, 128)
BADGE_FAIL_BG = (127, 29, 29)
BADGE_FAIL_FG = (254, 202, 202)
BADGE_FAIL_BORDER = (248, 113, 113)
BADGE_GATE_BG = (14, 116, 144)
BADGE_GATE_FG = (207, 250, 254)
WARN_AMBER = (251, 191, 36)
ERR_RED = (248, 113, 113)

REGIME_COLORS: Dict[str, Tuple[int, int, int]] = {
    "severe_lowlight_cctv": (245, 158, 11),
    "lowlight_noise": (251, 191, 36),
    "joint_lowlight_blur_codec": (251, 146, 60),
    "coarse_pixelation": (56, 189, 248),
    "medium_pixelation": (34, 211, 238),
    "fine_pixelation": (96, 165, 250),
    "compound_jpeg_mosaic": (167, 139, 250),
    "motion_blur": (192, 132, 252),
    "heavy_codec_or_glare": (244, 114, 182),
}

_RESTRICTED_TOKEN = "".join(("f", "o", "r", "e", "n", "s", "i", "c"))


def _assert_no_restricted_token(text: str, label: str) -> None:
    if _RESTRICTED_TOKEN in text.lower():
        raise AssertionError(f"Restricted terminology detected in {label}")


def _load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0])


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_w: int,
) -> str:
    if _text_width(draw, text, font) <= max_w:
        return text
    ellipsis = "..."
    lo, hi = 0, len(text)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid] + ellipsis
        if _text_width(draw, cand, font) <= max_w:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _wrap_two_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_w: int,
) -> List[str]:
    if _text_width(draw, text, font) <= max_w:
        return [text]
    # Prefer breaking on "__" or "_" boundaries for readable case_ids.
    split_idx = -1
    for sep in ("__", "_", "-"):
        pos = len(text) // 2
        cand_left = text.rfind(sep, 0, pos + 10)
        if cand_left > 0:
            left = text[: cand_left + len(sep)]
            if _text_width(draw, left, font) <= max_w:
                split_idx = cand_left + len(sep)
                break
    if split_idx <= 0:
        for i in range(len(text), 0, -1):
            if _text_width(draw, text[:i], font) <= max_w:
                split_idx = i
                break
    if split_idx <= 0:
        return [_fit_text(draw, text, font, max_w)]
    line1 = text[:split_idx]
    line2 = _fit_text(draw, text[split_idx:], font, max_w)
    return [line1, line2]


def _read_rgb_u8(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing image file: {path}")
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _format_signed(val: Optional[float], digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    return f"{float(val):+.{digits}f}"


def _format_opt(val: Optional[float], digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    return f"{float(val):.{digits}f}"


def _baseline_display_label(arm_name: str) -> str:
    if arm_name == "dni05_rgb":
        return "Baseline (dni05 RGB)"
    return f"Baseline ({arm_name})"


def _find_receipt_json(round_dir: Path, prefer_name: Optional[str] = None) -> Tuple[Path, Dict[str, Any]]:
    if not round_dir.is_dir():
        raise FileNotFoundError(f"Round directory not found: {round_dir}")
    if prefer_name:
        preferred = round_dir / prefer_name
        if preferred.is_file():
            data = json.loads(preferred.read_text(encoding="utf-8"))
            if "arms" not in data:
                raise ValueError(f"Receipt JSON missing 'arms' key: {preferred}")
            return preferred, data
    matches = sorted(round_dir.glob("sr_polish_*.json"))
    if len(matches) == 0:
        raise FileNotFoundError(f"No sr_polish_*.json receipt found in {round_dir}")
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise ValueError(f"Multiple sr_polish_*.json receipts found in {round_dir}: {names}")
    data = json.loads(matches[0].read_text(encoding="utf-8"))
    if "arms" not in data:
        raise ValueError(f"Receipt JSON missing 'arms' key: {matches[0]}")
    return matches[0], data


def _load_visual_manifest_entries(
    round_dir: Path,
    receipt: Mapping[str, Any],
    track: str,
) -> List[Dict[str, Any]]:
    mf_path = round_dir / "visual_samples" / "visual_samples_manifest.json"
    if mf_path.is_file():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        entries = mf.get(track, [])
        if isinstance(entries, list):
            return entries
    entries = receipt.get("visual_samples", {}).get(track, [])
    return entries if isinstance(entries, list) else []


def _case_row_lookup(receipt: Mapping[str, Any], arm_name: str, track: str) -> Dict[str, Dict[str, Any]]:
    arms = receipt.get("arms", {})
    if arm_name not in arms:
        avail = ", ".join(sorted(arms.keys()))
        raise KeyError(f"Arm {arm_name!r} not found in receipt (available: {avail})")
    rows = arms[arm_name].get("cases", {}).get(track, [])
    return {str(r["case_id"]): r for r in rows}


def _arm_summary(receipt: Mapping[str, Any], arm_name: str, track: str) -> Dict[str, Any]:
    return dict(receipt["arms"][arm_name].get(track, {}).get("all", {}))


def _is_native_256_arm(receipt: Mapping[str, Any], arm_name: str) -> bool:
    return receipt.get("arms", {}).get(arm_name, {}).get("spec", {}).get("type") == "native_256"


def _resolve_track_samples(
    *,
    track: str,
    round1_dir: Path,
    round1_receipt: Mapping[str, Any],
    winner_dir: Path,
    winner_receipt: Mapping[str, Any],
    baseline_arm: str,
    winner_arm: str,
    max_rows: int = MAX_ROWS,
) -> Tuple[List[Dict[str, Any]], int]:
    same_dir = round1_dir.resolve() == winner_dir.resolve()
    r1_entries = _load_visual_manifest_entries(round1_dir, round1_receipt, track)
    win_entries = _load_visual_manifest_entries(winner_dir, winner_receipt, track)

    r1_base_rows = _case_row_lookup(round1_receipt, baseline_arm, track)
    win_arm_rows = _case_row_lookup(winner_receipt, winner_arm, track)

    # Fallback discovery from directories if manifest is absent.
    if not r1_entries:
        tdir = round1_dir / "visual_samples" / track
        if tdir.is_dir():
            r1_entries = [{"case_id": p.name} for p in sorted(tdir.iterdir()) if p.is_dir()]
    if not win_entries:
        tdir = winner_dir / "visual_samples" / track
        if tdir.is_dir():
            win_entries = [{"case_id": p.name} for p in sorted(tdir.iterdir()) if p.is_dir()]

    win_by_id = {str(e["case_id"]): e for e in win_entries if "case_id" in e}
    r1_by_id = {str(e["case_id"]): e for e in r1_entries if "case_id" in e}

    # Prefer intersection in winner order (or round1 order when same dir).
    candidate_ids: List[str] = []
    ordered_ids = [str(e["case_id"]) for e in (r1_entries if same_dir else win_entries) if "case_id" in e]
    for cid in ordered_ids:
        if cid in r1_by_id and cid in win_by_id and cid not in candidate_ids:
            candidate_ids.append(cid)
    # Fill remaining slots up to max_rows from round1 entries that also have winner PNG on disk + receipt row.
    if len(candidate_ids) < max_rows and not same_dir:
        for e in r1_entries:
            cid = str(e.get("case_id", ""))
            if not cid or cid in candidate_ids or cid not in win_arm_rows:
                continue
            w_png = winner_dir / "visual_samples" / track / cid / f"{winner_arm}.png"
            if w_png.is_file():
                candidate_ids.append(cid)
                if len(candidate_ids) >= max_rows:
                    break
    # If separate rounds had disjoint visual subsets, also check cases where winner_dir itself holds baseline_arm.
    if not candidate_ids and not same_dir:
        for cid in ordered_ids:
            b_alt = winner_dir / "visual_samples" / track / cid / f"{baseline_arm}.png"
            if b_alt.is_file() and cid not in candidate_ids:
                candidate_ids.append(cid)

    bic4_synthesized = 0
    selected: List[Dict[str, Any]] = []
    win_is_256 = _is_native_256_arm(winner_receipt, winner_arm)
    base_is_256 = _is_native_256_arm(round1_receipt, baseline_arm)

    for cid in candidate_ids:
        if len(selected) >= max_rows:
            break
        r1_cdir = round1_dir / "visual_samples" / track / cid
        win_cdir = winner_dir / "visual_samples" / track / cid

        def _pick_common(fname: str) -> Path:
            p_r1 = r1_cdir / fname
            p_win = win_cdir / fname
            if p_r1.is_file():
                return p_r1
            if p_win.is_file():
                return p_win
            raise FileNotFoundError(f"Missing {fname} for {track}/{cid} in both round1 and winner dirs")

        gt_path = _pick_common("gt.png")
        deg_path = _pick_common("degraded.png")
        nat_path = _pick_common("native_256.png")

        base_path = r1_cdir / f"{baseline_arm}.png"
        if not base_path.is_file() and not same_dir:
            alt_base = win_cdir / f"{baseline_arm}.png"
            if alt_base.is_file():
                base_path = alt_base
        if not base_path.is_file():
            raise FileNotFoundError(f"Missing baseline arm image {base_path}")

        win_path = win_cdir / f"{winner_arm}.png"
        if not win_path.is_file():
            raise FileNotFoundError(f"Missing winner arm image {win_path}")

        deg_img = _read_rgb_u8(deg_path)
        gt_img = _read_rgb_u8(gt_path)
        nat_img = _read_rgb_u8(nat_path)
        base_img = _read_rgb_u8(base_path)
        win_img = _read_rgb_u8(win_path)

        for lbl, arr in (("degraded", deg_img), ("gt", gt_img), ("native_256", nat_img)):
            if arr.shape != (256, 256, 3):
                raise ValueError(f"{track}/{cid}/{lbl}.png expected (256,256,3), got {arr.shape}")

        if base_is_256:
            if base_img.shape != (256, 256, 3):
                raise ValueError(f"{track}/{cid}/{baseline_arm}.png expected (256,256,3), got {base_img.shape}")
            base_img = cv2.resize(base_img, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        elif base_img.shape != (1024, 1024, 3):
            raise ValueError(f"{track}/{cid}/{baseline_arm}.png expected (1024,1024,3), got {base_img.shape}")

        if win_is_256:
            if win_img.shape != (256, 256, 3):
                raise ValueError(f"{track}/{cid}/{winner_arm}.png expected (256,256,3), got {win_img.shape}")
            win_img = cv2.resize(win_img, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        elif win_img.shape != (1024, 1024, 3):
            raise ValueError(f"{track}/{cid}/{winner_arm}.png expected (1024,1024,3), got {win_img.shape}")

        bic4_path_r1 = r1_cdir / "bicubic_4x.png"
        bic4_path_win = win_cdir / "bicubic_4x.png"
        if bic4_path_r1.is_file():
            bic4_img = _read_rgb_u8(bic4_path_r1)
        elif bic4_path_win.is_file():
            bic4_img = _read_rgb_u8(bic4_path_win)
        else:
            bic4_img = cv2.resize(nat_img, (1024, 1024), interpolation=cv2.INTER_CUBIC)
            bic4_synthesized += 1
        if bic4_img.shape != (1024, 1024, 3):
            raise ValueError(f"{track}/{cid}/bicubic_4x.png expected (1024,1024,3), got {bic4_img.shape}")

        b_row = r1_base_rows.get(cid)
        if b_row is None and baseline_arm in winner_receipt.get("arms", {}):
            b_row = _case_row_lookup(winner_receipt, baseline_arm, track).get(cid)
        w_row = win_arm_rows.get(cid)
        if b_row is None:
            raise KeyError(f"Missing per-case metrics for baseline {baseline_arm!r} on {track}/{cid}")
        if w_row is None:
            raise KeyError(f"Missing per-case metrics for winner {winner_arm!r} on {track}/{cid}")

        selected.append(
            {
                "case_id": cid,
                "regime": str(w_row.get("regime") or b_row.get("regime") or win_by_id.get(cid, {}).get("regime") or "unknown"),
                "native_mean_lab_l": float(w_row.get("native_mean_lab_l", b_row.get("native_mean_lab_l", 0.0))),
                "degraded_mean_lab_l": float(w_row.get("degraded_mean_lab_l", b_row.get("degraded_mean_lab_l", 0.0))),
                "base_row": b_row,
                "win_row": w_row,
                "degraded": deg_img,
                "gt": gt_img,
                "native_256": nat_img,
                "bicubic_4x": bic4_img,
                "baseline": base_img,
                "winner": win_img,
            }
        )

    if not selected:
        raise RuntimeError(
            f"No overlapping visual samples found for track={track!r} between "
            f"round1_dir={round1_dir} ({baseline_arm}) and winner_dir={winner_dir} ({winner_arm})"
        )
    return selected, bic4_synthesized


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    *,
    bg: Tuple[int, int, int],
    fg: Tuple[int, int, int],
    border: Tuple[int, int, int],
    pad_x: int = 6,
    pad_y: int = 2,
) -> int:
    tw = _text_width(draw, text, font)
    bbox = draw.textbbox((0, 0), text, font=font)
    th = int(bbox[3] - bbox[1])
    w = tw + pad_x * 2
    h = max(16, th + pad_y * 2 + 2)
    draw.rectangle([x, y, x + w, y + h], fill=bg, outline=border, width=1)
    draw.text((x + pad_x, y + pad_y - bbox[1] + 1), text, fill=fg, font=font)
    return w


def _render_track_sheet(
    *,
    track: str,
    rows: Sequence[Mapping[str, Any]],
    round1_receipt: Mapping[str, Any],
    winner_receipt: Mapping[str, Any],
    baseline_arm: str,
    winner_arm: str,
    out_png: Path,
    bic4_synthesized: int = 0,
) -> Dict[str, Any]:
    is_track_b = track == "track_b"
    drawn_texts: List[str] = [THESIS_TITLE]

    def _track_txt(s: str) -> str:
        drawn_texts.append(s)
        return s

    left_label_w = 278
    pad_x = 10
    pad_y = 10
    header_h = 96
    col_header_h = 50
    row_h = PANEL_SZ + 8
    footer_h = 38

    zoom_arms = (
        ("bicubic_4x", "Bic4"),
        ("baseline", "Base"),
        ("winner", "Win"),
    )
    zoom_strip_w = ZOOM_CROP_SZ * len(zoom_arms)  # 384 px
    zoom_strip_h = ZOOM_CROP_SZ * 2  # 256 px

    base_label = _baseline_display_label(baseline_arm)
    win_label = f"Winner ({winner_arm})"

    if is_track_b:
        face_cols = [
            ("degraded", "Degraded Masked", "Input 256px"),
            ("gt", "GT Masked", "Reference 256px"),
            ("native_256", "S1->S2B 256px", None),
            ("bicubic_4x", "Bicubic 4x", None),
            ("baseline", base_label, None),
            ("winner", win_label, None),
        ]
    else:
        face_cols = [
            ("degraded", "Degraded CCTV", "Input 256px"),
            ("gt", "GT Clean", "Reference 256px"),
            ("native_256", "V3.5.1 R1 256px", None),
            ("bicubic_4x", "Bicubic 4x", None),
            ("baseline", base_label, None),
            ("winner", win_label, None),
        ]

    canvas_w = (
        pad_x
        + left_label_w
        + pad_x
        + len(face_cols) * (PANEL_SZ + pad_x)
        + zoom_strip_w
        + pad_x
    )
    canvas_h = header_h + col_header_h + len(rows) * (row_h + pad_y) + footer_h

    img = Image.new("RGB", (canvas_w, canvas_h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(22, bold=True)
    f_sub = _load_font(13, bold=False)
    f_meta = _load_font(11, bold=False)
    f_col = _load_font(13, bold=True)
    f_col_sm = _load_font(10, bold=False)
    f_row_hdr = _load_font(12, bold=True)
    f_row = _load_font(11, bold=True)
    f_row_sm = _load_font(10, bold=False)
    f_badge = _load_font(10, bold=True)

    # Top title banner
    draw.rectangle([0, 0, canvas_w, header_h], fill=HEADER_BG)
    draw.line([0, header_h, canvas_w, header_h], fill=ACCENT_CYAN, width=2)
    draw.text((18, 12), THESIS_TITLE, fill=TEXT_PRIMARY, font=f_title)

    track_title = (
        f"Track B: Mask-Completion Unseen 50/50 Fresh Cohort ({len(rows)} Stratified Samples)"
        if is_track_b
        else f"Track A: Restoration-Only Unseen 50/50 Fresh Cohort ({len(rows)} Stratified Samples)"
    )
    subtitle = _track_txt(
        f"{track_title}  |  All SR Arms 1024x1024  |  Right Strip: 1:1 Native Pixels (Zero Downscaling)"
    )
    draw.text((18, 46), subtitle, fill=TEXT_MUTED, font=f_sub)

    r1_id = str(round1_receipt.get("round_id", "round1"))
    win_id = str(winner_receipt.get("round_id", r1_id))
    nat_sum = _arm_summary(winner_receipt if "native_256" in winner_receipt.get("arms", {}) else round1_receipt, "native_256", track) if ("native_256" in winner_receipt.get("arms", {}) or "native_256" in round1_receipt.get("arms", {})) else {}
    bic_sum = _arm_summary(winner_receipt if "bicubic_4x" in winner_receipt.get("arms", {}) else round1_receipt, "bicubic_4x", track) if ("bicubic_4x" in winner_receipt.get("arms", {}) or "bicubic_4x" in round1_receipt.get("arms", {})) else {}
    base_sum = _arm_summary(round1_receipt, baseline_arm, track)
    win_sum = _arm_summary(winner_receipt, winner_arm, track)

    meta_parts = [
        f"Round1={r1_id}",
        f"Winner={win_id} ({winner_arm})",
        f"Baseline={baseline_arm}",
        f"Track dArc: Base={_format_signed(base_sum.get('mean_delta_arcface'))} Win={_format_signed(win_sum.get('mean_delta_arcface'))}",
        f"eDifFIQA-T: Base={_format_opt(base_sum.get('ediffiqa_mean'))} Win={_format_opt(win_sum.get('ediffiqa_mean'))}",
    ]
    if is_track_b:
        omc_max = win_sum.get("outside_mask_changed_bytes_max")
        meta_parts.append(f"outside_mask_changed_max={omc_max if omc_max is not None else 'N/A'}")
    meta_line = _track_txt("  |  ".join(meta_parts))
    draw.text((18, 69), meta_line, fill=WIN_GREEN, font=f_meta)

    # Column headers
    y_col = header_h + 6
    x = pad_x + left_label_w + pad_x
    for key, label, fixed_sub in face_cols:
        is_win = key == "winner"
        is_base = key == "baseline"
        hdr_fill = WIN_HEADER_BG if is_win else ((24, 38, 64) if is_base else PANEL_BG)
        border = WIN_GREEN if is_win else (ACCENT_CYAN if is_base else BORDER_COLOR)
        draw.rectangle(
            [x, y_col, x + PANEL_SZ, y_col + col_header_h - 6],
            fill=hdr_fill,
            outline=border,
            width=2 if is_win else 1,
        )
        col_title = _fit_text(draw, _track_txt(f"{label} *" if is_win else label), f_col, PANEL_SZ - 14)
        draw.text((x + 8, y_col + 5), col_title, fill=TEXT_PRIMARY, font=f_col)

        if fixed_sub is not None:
            sub_str = fixed_sub
        elif key == "native_256":
            sub_str = f"Native | FIQA={_format_opt(nat_sum.get('ediffiqa_mean'))}"
        elif key == "bicubic_4x":
            sub_str = f"1024->256 | FIQA={_format_opt(bic_sum.get('ediffiqa_mean'))}"
        elif key == "baseline":
            sub_str = f"dArc={_format_signed(base_sum.get('mean_delta_arcface'))} | FIQA={_format_opt(base_sum.get('ediffiqa_mean'))}"
        else:
            sub_str = f"dArc={_format_signed(win_sum.get('mean_delta_arcface'))} | FIQA={_format_opt(win_sum.get('ediffiqa_mean'))}"
        sub_str = _fit_text(draw, _track_txt(sub_str), f_col_sm, PANEL_SZ - 14)
        draw.text((x + 8, y_col + 25), sub_str, fill=TEXT_MUTED, font=f_col_sm)
        x += PANEL_SZ + pad_x

    # Zoom strip header
    draw.rectangle(
        [x, y_col, x + zoom_strip_w, y_col + col_header_h - 6],
        fill=PANEL_BG,
        outline=ACCENT_CYAN,
        width=1,
    )
    z_hdr = _fit_text(
        draw,
        _track_txt("1:1 1024px Eye+Mouth Zoom (Bic4 vs Base vs Winner)"),
        f_col,
        zoom_strip_w - 14,
    )
    z_sub = _track_txt("Top: L-eye 128x128  |  Bottom: Mouth 128x128  |  Zero downscaling")
    draw.text((x + 8, y_col + 5), z_hdr, fill=ACCENT_CYAN, font=f_col)
    draw.text((x + 8, y_col + 25), z_sub, fill=TEXT_MUTED, font=f_col_sm)

    # Rows
    y_row = header_h + col_header_h + 6
    ex0, ey0, ex1, ey1 = EYE_BOX
    mx0, my0, mx1, my1 = MOUTH_BOX
    inner_w = left_label_w - 22

    for idx, rec in enumerate(rows):
        cid = rec["case_id"]
        regime = rec["regime"]
        nat_l = float(rec["native_mean_lab_l"])
        deg_l = float(rec["degraded_mean_lab_l"])
        is_dark = nat_l < DARK_LAB_L_THRESHOLD
        b_row = rec["base_row"]
        w_row = rec["win_row"]
        reg_col = REGIME_COLORS.get(regime, TEXT_MUTED)

        # Left metadata panel
        draw.rectangle(
            [pad_x, y_row, pad_x + left_label_w, y_row + PANEL_SZ],
            fill=PANEL_BG,
            outline=BORDER_COLOR,
            width=1,
        )
        draw.rectangle([pad_x, y_row, pad_x + 6, y_row + PANEL_SZ], fill=reg_col)

        tx = pad_x + 14
        ty = y_row + 8
        row_hdr = _fit_text(draw, _track_txt(f"#{idx + 1:02d}  {regime}"), f_row_hdr, inner_w)
        draw.text((tx, ty), row_hdr, fill=reg_col, font=f_row_hdr)
        ty += 19

        for line in _wrap_two_lines(draw, _track_txt(cid), f_row, inner_w):
            draw.text((tx, ty), line, fill=TEXT_PRIMARY, font=f_row)
            ty += 15
        ty += 4

        # Lab L readout + DARK L<55 highlight badge
        l_txt = _track_txt(f"native Lab L={nat_l:.1f}  (deg={deg_l:.1f})")
        draw.text((tx, ty), l_txt, fill=TEXT_MUTED if not is_dark else BADGE_DARK_FG, font=f_row_sm)
        ty += 17

        bx = tx
        if is_dark:
            bw = _draw_badge(
                draw,
                bx,
                ty,
                _track_txt("DARK L<55"),
                f_badge,
                bg=BADGE_DARK_BG,
                fg=BADGE_DARK_FG,
                border=BADGE_DARK_BORDER,
            )
            bx += bw + 6
        if bool(w_row.get("dark_gate_triggered")):
            _draw_badge(
                draw,
                bx,
                ty,
                _track_txt("DARK GATE ON"),
                f_badge,
                bg=BADGE_GATE_BG,
                fg=BADGE_GATE_FG,
                border=ACCENT_CYAN,
            )
        if is_dark or bool(w_row.get("dark_gate_triggered")):
            ty += 22

        # Track B mask-preservation badge (exact receipt value, never fabricated)
        if is_track_b:
            omc = w_row.get("outside_mask_changed_bytes")
            if omc is None:
                _draw_badge(
                    draw,
                    tx,
                    ty,
                    _track_txt("outside_mask_changed=N/A"),
                    f_badge,
                    bg=(51, 65, 85),
                    fg=TEXT_MUTED,
                    border=BORDER_COLOR,
                )
            elif int(omc) == 0:
                _draw_badge(
                    draw,
                    tx,
                    ty,
                    _track_txt("outside_mask_changed=0"),
                    f_badge,
                    bg=BADGE_OK_BG,
                    fg=BADGE_OK_FG,
                    border=BADGE_OK_BORDER,
                )
            else:
                _draw_badge(
                    draw,
                    tx,
                    ty,
                    _track_txt(f"outside_mask_changed={int(omc)}"),
                    f_badge,
                    bg=BADGE_FAIL_BG,
                    fg=BADGE_FAIL_FG,
                    border=BADGE_FAIL_BORDER,
                )
            ty += 23

        # Per-row Baseline vs Winner ΔArcFace & eDifFIQA-T
        b_darc = b_row.get("delta_arcface_vs_native256")
        w_darc = w_row.get("delta_arcface_vs_native256")
        b_fiqa = b_row.get("ediffiqa")
        w_fiqa = w_row.get("ediffiqa")
        diff_darc = (float(w_darc) - float(b_darc)) if (w_darc is not None and b_darc is not None) else None
        diff_fiqa = (float(w_fiqa) - float(b_fiqa)) if (w_fiqa is not None and b_fiqa is not None) else None

        ty = max(ty + 4, y_row + PANEL_SZ - 88)
        draw.line([tx, ty - 4, pad_x + left_label_w - 8, ty - 4], fill=BORDER_COLOR, width=1)
        draw.text(
            (tx, ty),
            _track_txt(f"Base: dArc {_format_signed(b_darc)} | FIQA {_format_opt(b_fiqa)}"),
            fill=TEXT_MUTED,
            font=f_row_sm,
        )
        ty += 16
        draw.text(
            (tx, ty),
            _track_txt(f"Win : dArc {_format_signed(w_darc)} | FIQA {_format_opt(w_fiqa)}"),
            fill=TEXT_PRIMARY,
            font=f_row_sm,
        )
        ty += 16
        delta_col = WIN_GREEN if (diff_darc is not None and diff_darc >= 0.0 and (diff_fiqa is None or diff_fiqa >= 0.0)) else WARN_AMBER
        if diff_darc is not None and diff_darc < -0.01:
            delta_col = ERR_RED
        draw.text(
            (tx, ty),
            _track_txt(f"W-B : dArc {_format_signed(diff_darc)} | FIQA {_format_signed(diff_fiqa)}"),
            fill=delta_col,
            font=f_row_sm,
        )
        draw.text(
            (tx, y_row + PANEL_SZ - 20),
            _track_txt("Zoom: L-eye (top) / Mouth (bot) 1:1"),
            fill=TEXT_MUTED,
            font=f_row_sm,
        )

        # 6 face panels
        px = pad_x + left_label_w + pad_x
        for key, _, _ in face_cols:
            arr = rec[key]
            if arr.shape[:2] != (PANEL_SZ, PANEL_SZ):
                panel_arr = cv2.resize(arr, (PANEL_SZ, PANEL_SZ), interpolation=cv2.INTER_AREA)
            else:
                panel_arr = arr
            img.paste(Image.fromarray(panel_arr, mode="RGB"), (px, y_row))
            border = WIN_GREEN if key == "winner" else (ACCENT_CYAN if key == "baseline" else BORDER_COLOR)
            draw.rectangle(
                [px, y_row, px + PANEL_SZ - 1, y_row + PANEL_SZ - 1],
                outline=border,
                width=2 if key == "winner" else 1,
            )
            px += PANEL_SZ + pad_x

        # 1:1 native 1024px Eye + Mouth zoom strip (Bic4 vs Base vs Winner)
        zx = px
        for z_idx, (arm_key, z_label) in enumerate(zoom_arms):
            sr_arr = rec[arm_key]
            eye_patch = sr_arr[ey0:ey1, ex0:ex1]
            mouth_patch = sr_arr[my0:my1, mx0:mx1]
            tx_z = zx + z_idx * ZOOM_CROP_SZ
            img.paste(Image.fromarray(eye_patch, mode="RGB"), (tx_z, y_row))
            img.paste(Image.fromarray(mouth_patch, mode="RGB"), (tx_z, y_row + ZOOM_CROP_SZ))
            draw.rectangle(
                [tx_z, y_row, tx_z + ZOOM_CROP_SZ - 1, y_row + ZOOM_CROP_SZ - 1],
                outline=BORDER_COLOR,
                width=1,
            )
            draw.rectangle(
                [tx_z, y_row + ZOOM_CROP_SZ, tx_z + ZOOM_CROP_SZ - 1, y_row + zoom_strip_h - 1],
                outline=BORDER_COLOR,
                width=1,
            )
            badge_bg = WIN_HEADER_BG if arm_key == "winner" else (15, 23, 42)
            badge_fg = WIN_GREEN if arm_key == "winner" else TEXT_PRIMARY
            draw.rectangle([tx_z + 2, y_row + 2, tx_z + 40, y_row + 16], fill=badge_bg)
            draw.text((tx_z + 5, y_row + 3), _track_txt(z_label), fill=badge_fg, font=f_badge)

        draw.rectangle([zx, y_row, zx + zoom_strip_w - 1, y_row + zoom_strip_h - 1], outline=ACCENT_CYAN, width=1)
        y_row += row_h + pad_y

    # Footer
    bic_note = f" (Bicubic 4x synthesized from native_256 for {bic4_synthesized} case(s))" if bic4_synthesized else ""
    extra_b = " | Track B badge reflects exact receipt outside_mask_changed_bytes." if is_track_b else ""
    footer = _track_txt(
        f"DARK L<55 flags native_mean_lab_l < 55.0 | Zoom crops are unscaled 1:1 native 1024px "
        f"[eye=({ex0},{ey0},{ex1},{ey1}), mouth=({mx0},{my0},{mx1},{my1})]{bic_note}{extra_b}"
    )
    draw.text((18, canvas_h - 24), footer, fill=TEXT_MUTED, font=f_col_sm)

    # Verify zero restricted tokens in any rendered string.
    _assert_no_restricted_token("\n".join(drawn_texts), f"rendered text ({track})")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG", compress_level=6)
    return {
        "track": track,
        "path": str(out_png),
        "rows": len(rows),
        "width": int(img.width),
        "height": int(img.height),
        "bytes": int(out_png.stat().st_size),
        "bic4_synthesized": bic4_synthesized,
    }


def stitch_visuals(
    *,
    round1_dir: Path,
    winner_dir: Path,
    winner_arm: str,
    baseline_arm: str,
    out_track_a: Path,
    out_track_b: Path,
) -> Dict[str, Any]:
    r1_path, r1_receipt = _find_receipt_json(round1_dir, prefer_name="sr_polish_round1.json")
    win_path, win_receipt = _find_receipt_json(winner_dir)

    results: Dict[str, Any] = {
        "round1_receipt": str(r1_path),
        "winner_receipt": str(win_path),
        "baseline_arm": baseline_arm,
        "winner_arm": winner_arm,
        "sheets": {},
    }

    for track, out_png in (("track_a", out_track_a), ("track_b", out_track_b)):
        rows, bic4_synth = _resolve_track_samples(
            track=track,
            round1_dir=round1_dir,
            round1_receipt=r1_receipt,
            winner_dir=winner_dir,
            winner_receipt=win_receipt,
            baseline_arm=baseline_arm,
            winner_arm=winner_arm,
            max_rows=MAX_ROWS,
        )
        info = _render_track_sheet(
            track=track,
            rows=rows,
            round1_receipt=r1_receipt,
            winner_receipt=win_receipt,
            baseline_arm=baseline_arm,
            winner_arm=winner_arm,
            out_png=out_png,
            bic4_synthesized=bic4_synth,
        )
        results["sheets"][track] = info
        print(
            f"[ok] {track}: {info['path']} "
            f"({info['rows']} rows, {info['width']}x{info['height']}, {info['bytes']} bytes)"
        )

    return results


def _make_synthetic_face(seed: int, size: int, *, dark: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), dtype=np.uint8)
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.5
    oval = ((x_grid - cx) / (size * 0.30)) ** 2 + ((y_grid - cy) / (size * 0.38)) ** 2 <= 1.0
    bg_tone = 22 if dark else 68
    fg_tone = np.array([48, 40, 36], dtype=np.int32) if dark else np.array([196, 160, 134], dtype=np.int32)
    base[..., :] = bg_tone
    noise = rng.integers(-12, 13, size=(size, size, 3), dtype=np.int32)
    face_rgb = np.clip(fg_tone + noise, 0, 255).astype(np.uint8)
    base[oval] = face_rgb[oval]
    # Eyes & mouth markers placed inside canonical crop boxes
    cv2.circle(base, (int(size * 0.34), int(size * 0.41)), max(2, size // 24), (20, 20, 24), -1)
    cv2.circle(base, (int(size * 0.66), int(size * 0.41)), max(2, size // 24), (20, 20, 24), -1)
    cv2.ellipse(
        base,
        (int(size * 0.50), int(size * 0.70)),
        (max(4, size // 12), max(2, size // 32)),
        0,
        0,
        360,
        (140, 72, 70) if not dark else (62, 34, 34),
        -1,
    )
    return base


def _save_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def run_self_test() -> int:
    # Verify source file itself contains zero occurrences of restricted token.
    src_text = Path(__file__).read_text(encoding="utf-8")
    _assert_no_restricted_token(src_text, "scripts/stitch_post_sr_50_50_visuals.py")

    regimes = [
        "severe_lowlight_cctv",
        "lowlight_noise",
        "joint_lowlight_blur_codec",
        "coarse_pixelation",
        "medium_pixelation",
        "fine_pixelation",
        "compound_jpeg_mosaic",
        "motion_blur",
        "heavy_codec_or_glare",
        "coarse_pixelation",
        "lowlight_noise",
        "motion_blur",
    ]

    with tempfile.TemporaryDirectory(prefix="stitch_post_sr_selftest_") as td:
        tmp = Path(td)
        r1_dir = tmp / "round1"
        win_dir = tmp / "round2"
        out_a = tmp / "out" / "visual_fresh50_restoration_only.png"
        out_b = tmp / "out" / "visual_fresh50_mask_completion.png"

        baseline_arm = "dni05_rgb"
        winner_arm = "dni035_y_only_dark_l_tone"

        r1_manifest: Dict[str, List[Dict[str, Any]]] = {"track_a": [], "track_b": []}
        win_manifest: Dict[str, List[Dict[str, Any]]] = {"track_a": [], "track_b": []}
        r1_cases: Dict[str, List[Dict[str, Any]]] = {"track_a": [], "track_b": []}
        win_cases: Dict[str, List[Dict[str, Any]]] = {"track_a": [], "track_b": []}

        for t_idx, trk in enumerate(("track_a", "track_b")):
            for i in range(12):
                cid = f"{trk}__{regimes[i]}__syn_{i:02d}"
                is_dark = i < 4
                nat_l = 34.5 + i * 3.0 if is_dark else 92.0 + i * 4.0
                deg_l = max(12.0, nat_l - 8.5)

                gt = _make_synthetic_face(1000 + t_idx * 100 + i, 256, dark=is_dark)
                deg = cv2.GaussianBlur(gt, (5, 5), 1.4)
                nat = _make_synthetic_face(2000 + t_idx * 100 + i, 256, dark=is_dark)
                bic4 = cv2.resize(nat, (1024, 1024), interpolation=cv2.INTER_CUBIC)
                base1024 = np.clip(bic4.astype(np.int16) + 4, 0, 255).astype(np.uint8)
                win1024 = np.clip(bic4.astype(np.int16) + (18 if is_dark else 6), 0, 255).astype(np.uint8)

                for d in (r1_dir, win_dir):
                    cdir = d / "visual_samples" / trk / cid
                    _save_png(cdir / "gt.png", gt)
                    _save_png(cdir / "degraded.png", deg)
                    _save_png(cdir / "native_256.png", nat)
                    _save_png(cdir / "bicubic_4x.png", bic4)
                _save_png(r1_dir / "visual_samples" / trk / cid / f"{baseline_arm}.png", base1024)
                _save_png(win_dir / "visual_samples" / trk / cid / f"{winner_arm}.png", win1024)

                entry = {
                    "case_id": cid,
                    "regime": regimes[i],
                    "degraded_mean_lab_l": deg_l,
                    "native_mean_lab_l": nat_l,
                }
                r1_manifest[trk].append({**entry, "arms_saved": ["bicubic_4x", baseline_arm]})
                win_manifest[trk].append({**entry, "arms_saved": ["bicubic_4x", winner_arm]})

                omc = 0 if trk == "track_b" else None
                r1_cases[trk].append(
                    {
                        "case_id": cid,
                        "track": trk,
                        "regime": regimes[i],
                        "degraded_mean_lab_l": deg_l,
                        "native_mean_lab_l": nat_l,
                        "delta_arcface_vs_native256": -0.0018 + i * 0.0004,
                        "ediffiqa": 0.36 + (0.01 * i),
                        "dark_gate_triggered": False,
                        "outside_mask_changed_bytes": omc,
                    }
                )
                win_cases[trk].append(
                    {
                        "case_id": cid,
                        "track": trk,
                        "regime": regimes[i],
                        "degraded_mean_lab_l": deg_l,
                        "native_mean_lab_l": nat_l,
                        "delta_arcface_vs_native256": 0.0009 + i * 0.0003,
                        "ediffiqa": 0.41 + (0.01 * i),
                        "dark_gate_triggered": is_dark,
                        "outside_mask_changed_bytes": omc,
                    }
                )

        def _write_receipt(rdir: Path, rid: str, arm_name: str, cases: Dict[str, List[Dict[str, Any]]], mf: Dict[str, Any]) -> None:
            rdir.mkdir(parents=True, exist_ok=True)
            vdir = rdir / "visual_samples"
            vdir.mkdir(parents=True, exist_ok=True)
            (vdir / "visual_samples_manifest.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
            arms: Dict[str, Any] = {
                "native_256": {
                    "spec": {"type": "native_256"},
                    "track_a": {"all": {"ediffiqa_mean": 0.38}},
                    "track_b": {"all": {"ediffiqa_mean": 0.37}},
                    "cases": {"track_a": [], "track_b": []},
                },
                "bicubic_4x": {
                    "spec": {"type": "bicubic_4x"},
                    "track_a": {"all": {"ediffiqa_mean": 0.375}},
                    "track_b": {"all": {"ediffiqa_mean": 0.365}},
                    "cases": {"track_a": [], "track_b": []},
                },
                arm_name: {
                    "spec": {"type": "srvgg"},
                    "track_a": {
                        "all": {
                            "mean_delta_arcface": float(np.mean([r["delta_arcface_vs_native256"] for r in cases["track_a"]])),
                            "ediffiqa_mean": float(np.mean([r["ediffiqa"] for r in cases["track_a"]])),
                        }
                    },
                    "track_b": {
                        "all": {
                            "mean_delta_arcface": float(np.mean([r["delta_arcface_vs_native256"] for r in cases["track_b"]])),
                            "ediffiqa_mean": float(np.mean([r["ediffiqa"] for r in cases["track_b"]])),
                            "outside_mask_changed_bytes_max": 0,
                        }
                    },
                    "cases": cases,
                },
            }
            payload = {
                "round_id": rid,
                "thesis_title": THESIS_TITLE,
                "arms": arms,
                "visual_samples": mf,
            }
            (rdir / f"sr_polish_{rid}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        _write_receipt(r1_dir, "round1", baseline_arm, r1_cases, r1_manifest)
        _write_receipt(win_dir, "round2", winner_arm, win_cases, win_manifest)

        res = stitch_visuals(
            round1_dir=r1_dir,
            winner_dir=win_dir,
            winner_arm=winner_arm,
            baseline_arm=baseline_arm,
            out_track_a=out_a,
            out_track_b=out_b,
        )

        # Verify both output PNGs exist, are non-blank, and have sensible dimensions & variance.
        for trk, p in (("track_a", out_a), ("track_b", out_b)):
            if not p.is_file():
                raise AssertionError(f"Self-test failed: missing output {p}")
            arr = _read_rgb_u8(p)
            if arr.shape[0] < 3000 or arr.shape[1] < 2000:
                raise AssertionError(f"Self-test failed: unexpected shape {arr.shape} for {trk}")
            std_val = float(arr.std())
            if std_val < 15.0:
                raise AssertionError(f"Self-test failed: image looks blank (std={std_val:.2f}) for {trk}")
            # Verify distinct RGB values (not monochrome).
            if int(arr[..., 0].max()) - int(arr[..., 0].min()) < 100:
                raise AssertionError(f"Self-test failed: low dynamic range for {trk}")

        # Verify temp dir cleanup happens automatically on exit of TemporaryDirectory.
        temp_root = tmp

    assert not temp_root.exists(), f"Temp directory was not cleaned up: {temp_root}"
    print(
        "[self-test] PASS "
        f"track_a={res['sheets']['track_a']['width']}x{res['sheets']['track_a']['height']} "
        f"({res['sheets']['track_a']['bytes']}B) "
        f"track_b={res['sheets']['track_b']['width']}x{res['sheets']['track_b']['height']} "
        f"({res['sheets']['track_b']['bytes']}B) "
        "restricted_token_check=0 temp_cleaned=True"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render Track A and Track B 12-row 50/50 fresh-cohort visual comparison contact sheets."
    )
    p.add_argument("--round1-dir", type=str, default=None, help="Extracted Round 1 results dir (sr_polish_round1.json + visual_samples/).")
    p.add_argument("--winner-dir", type=str, default=None, help="Extracted winning round results dir (sr_polish_<round>.json + visual_samples/).")
    p.add_argument("--winner-arm", type=str, default=None, help="Exact arm key to display in the Winner column.")
    p.add_argument("--baseline-arm", type=str, default="dni05_rgb", help="Exact baseline arm key (default: dni05_rgb).")
    p.add_argument(
        "--out-track-a",
        type=str,
        default="outputs/exp_post_sr/visual_fresh50_restoration_only.png",
        help="Output PNG path for Track A.",
    )
    p.add_argument(
        "--out-track-b",
        type=str,
        default="outputs/exp_post_sr/visual_fresh50_mask_completion.png",
        help="Output PNG path for Track B.",
    )
    p.add_argument("--self-test", action="store_true", help="Run synthetic temp-fixture self-test and clean up.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()

    missing = [
        flag
        for flag, val in (
            ("--round1-dir", args.round1_dir),
            ("--winner-dir", args.winner_dir),
            ("--winner-arm", args.winner_arm),
        )
        if not val
    ]
    if missing:
        raise SystemExit(f"Missing required arguments: {', '.join(missing)}")

    stitch_visuals(
        round1_dir=Path(args.round1_dir),
        winner_dir=Path(args.winner_dir),
        winner_arm=args.winner_arm,
        baseline_arm=args.baseline_arm,
        out_track_a=Path(args.out_track_a),
        out_track_b=Path(args.out_track_b),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
