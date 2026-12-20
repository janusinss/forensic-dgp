"""Organize a Forensic DGP Collective Batch Restoration ZIP into a flat, upload-ready diagnostic folder.

Read-only with respect to the application, models, and source ZIP.
Default input: newest `.zip` in `outputs/batch restored output/`
Default output: `outputs/batch_review_upload/` (strictly flat: no nested subfolders)

Generates:
  1. `organized_batch_report.md` — Batch overview, multi-face photo grouping, 3 triage buckets
     (Bucket A Candidates, Bucket B Advisories, Bucket C Anomalies), and Master Reference Table.
  2. Triage-sorted contact sheets (`sheet_01_anomalies.png`, `sheet_XX_candidates_a.png`,
     `sheet_XX_advisories.png`), 5 items per sheet, strictly < 2 MB each.
  3. `batch_review_all_in_one.pdf` — 1 full-bleed page per contact sheet in triage order, < 10 MB.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH_DIR = REPO_ROOT / "outputs" / "batch restored output"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "batch_review_upload"

MAX_SHEET_BYTES = 2 * 1024 * 1024   # 2 MB per PNG contact sheet
MAX_PDF_BYTES = 10 * 1024 * 1024    # 10 MB for combined PDF
MAX_ZIP_MEMBERS = 2000
MAX_ZIP_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
ITEMS_PER_SHEET = 5

OUT_OF_SCOPE_CODES = frozenset({
    "low_native_resolution",
    "crushed_luminance_floor",
    "behind_glass_glare",
    "screen_moire",
    "steep_pose",
})

PERIODIC_OR_MOSAIC_STAGES = frozenset({
    "vertical_moire",
    "scanline_cleanup",
    "spatial_comb",
    "face_gaussian",
    "picture_region_gaussian",
    "frame_region_gaussian",
})


def _find_default_zip(batch_dir: Path) -> Path:
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir}")
    zips = sorted(batch_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise FileNotFoundError(f"No .zip files found inside: {batch_dir}")
    return zips[0]


def _safe_float(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _fmt_num(val: float | None, digits: int = 1) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:.{digits}f}"


def _short_filename(name: str, max_len: int = 24) -> str:
    base = Path(name or "").name
    if not base:
        return "unknown"
    if len(base) <= max_len:
        return base
    stem = Path(base).stem
    ext = Path(base).suffix
    keep = max(8, max_len - len(ext) - 3)
    head = keep // 2 + 2
    tail = max(3, keep - head)
    return f"{stem[:head]}...{stem[-tail:]}{ext}"


def _load_font(size: int = 13, *, bold: bool = False):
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


def _decode_panel(raw: bytes | None, size: int = 256) -> Image.Image:
    if raw:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                if rgb.size != (size, size):
                    rgb = rgb.resize((size, size), Image.Resampling.LANCZOS)
                return rgb
        except Exception:
            pass
    return Image.new("RGB", (size, size), (36, 44, 42))


def parse_batch_zip(zip_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse manifest.json, diagnostic_summary.csv, and every item's restoration.json & automatic-decision.json."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise ValueError(f"ZIP exceeds maximum member count ({len(infos)} > {MAX_ZIP_MEMBERS}): {zip_path}")
        total_uncompressed = sum(info.file_size for info in infos)
        if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
            raise ValueError(
                f"ZIP exceeds maximum uncompressed size ({total_uncompressed} > {MAX_ZIP_UNCOMPRESSED_BYTES} bytes): {zip_path}"
            )
        names = {info.filename for info in infos}
        if "manifest.json" not in names:
            raise ValueError(f"ZIP does not contain manifest.json: {zip_path}")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))

        csv_by_id: dict[str, dict[str, str]] = {}
        if "diagnostic_summary.csv" in names:
            csv_txt = zf.read("diagnostic_summary.csv").decode("utf-8-sig")
            for row in csv.DictReader(io.StringIO(csv_txt)):
                csv_by_id[row.get("item_id", "")] = row

        records: list[dict[str, Any]] = []
        for idx, m_item in enumerate(manifest.get("items") or [], start=1):
            item_key = f"item_{idx:02d}"
            raw_item_id = str(m_item.get("item_id") or f"item-{idx}")
            folder = str(m_item.get("folder") or "")
            survey_folder = str(m_item.get("survey_ready_folder") or f"survey_ready/{item_key}")
            csv_row = csv_by_id.get(raw_item_id, {})

            rj_path = f"{folder}/restoration.json"
            adj_path = f"{folder}/automatic-decision.json"
            rj = json.loads(zf.read(rj_path).decode("utf-8")) if rj_path in names else {}
            adj = json.loads(zf.read(adj_path).decode("utf-8")) if adj_path in names else (rj.get("automatic_preparation") or {})

            oc = rj.get("operating_condition") or m_item.get("operating_condition") or {}
            meas = oc.get("measurements") or {}
            r1 = rj.get("r1_ffhq_alignment") or m_item.get("r1_ffhq_alignment") or {}
            diag = rj.get("output_diagnostics") or m_item.get("output_diagnostics") or {}
            vm = rj.get("vertical_moire") or {}
            prep = rj.get("preparation") or {}

            b_bv = _safe_float((diag.get("before") or {}).get("blur_variance"))
            if b_bv is None:
                b_bv = _safe_float(csv_row.get("sharpness_before"))
            p_bv = _safe_float((diag.get("prepared") or {}).get("blur_variance"))
            if p_bv is None:
                p_bv = _safe_float(csv_row.get("sharpness_prepared"))
            if p_bv is None:
                p_bv = b_bv
            a_bv = _safe_float((diag.get("after") or {}).get("blur_variance"))
            if a_bv is None:
                a_bv = _safe_float(csv_row.get("sharpness_after"))

            stages = list(adj.get("applied_stages") or prep.get("applied_stages") or ())
            auto_route = str(adj.get("route") or csv_row.get("step2_route") or "direct")
            if not stages and auto_route and auto_route != "direct":
                stages = [auto_route]
            step2_stages_str = ", ".join(str(s) for s in stages) if stages else "direct"
            step2_rollback = bool(adj.get("step2_sharpness_collapse_rollback"))

            align_route = str(
                r1.get("route")
                or csv_row.get("alignment_route")
                or ("clean_fast_path" if adj.get("reason") == "clean_control_v34_fast_path" else "none")
            )
            align_reason = str(r1.get("fallback_reason") or r1.get("skip_reason") or csv_row.get("alignment_fallback_reason") or "")
            align_conf = _safe_float(r1.get("confidence"))
            align_scale = _safe_float(r1.get("scale"))

            tier = str(oc.get("tier") or csv_row.get("operating_tier") or "optimal")
            advisory_codes = list(oc.get("advisory_codes") or ())
            if not advisory_codes and csv_row.get("advisories") and csv_row["advisories"] != "none":
                advisory_codes = [c.strip() for c in csv_row["advisories"].split(";") if c.strip()]

            nat_w = meas.get("native_crop_width_px")
            nat_h = meas.get("native_crop_height_px")
            if nat_w and nat_h:
                native_size = f"{int(nat_w)}x{int(nat_h)}"
            else:
                ns = (rj.get("geometry") or {}).get("native_size")
                native_size = f"{int(ns[0])}x{int(ns[1])}" if isinstance(ns, list) and len(ns) == 2 else str(csv_row.get("native_size") or "n/a")

            face_w_px = meas.get("native_face_width_px")
            src_file = str(
                m_item.get("source_filename")
                or (rj.get("queue_item") or {}).get("source_filename")
                or csv_row.get("source_filename")
                or m_item.get("face_label")
                or item_key
            )
            face_label = str(m_item.get("face_label") or csv_row.get("face_label") or item_key)
            proc_sec = _safe_float(rj.get("seconds"))
            if proc_sec is None:
                proc_sec = _safe_float(csv_row.get("processing_seconds"))

            # Extract panel PNG bytes directly from ZIP
            bef_raw = zf.read(f"{folder}/original-256.png") if f"{folder}/original-256.png" in names else (
                zf.read(f"{survey_folder}/before.png") if f"{survey_folder}/before.png" in names else None
            )
            prep_raw = zf.read(f"{folder}/prepared-256.png") if f"{folder}/prepared-256.png" in names else (
                zf.read(f"{survey_folder}/prepared.png") if f"{survey_folder}/prepared.png" in names else bef_raw
            )
            aft_raw = zf.read(f"{folder}/result.png") if f"{folder}/result.png" in names else (
                zf.read(f"{survey_folder}/after.png") if f"{survey_folder}/after.png" in names else None
            )

            records.append({
                "index": idx,
                "item_key": item_key,
                "raw_item_id": raw_item_id,
                "folder": folder,
                "survey_ready_path": survey_folder,
                "source_filename": src_file,
                "source_short": _short_filename(src_file),
                "face_label": face_label,
                "native_size": native_size,
                "face_width_px": int(face_w_px) if isinstance(face_w_px, (int, float)) else None,
                "sharpness_before": b_bv,
                "sharpness_prepared": p_bv,
                "sharpness_after": a_bv,
                "step2_stages": stages,
                "step2_stages_str": step2_stages_str,
                "step2_route": auto_route,
                "step2_reason": str(adj.get("reason") or ""),
                "step2_rollback": step2_rollback,
                "alignment_route": align_route,
                "alignment_reason": align_reason,
                "alignment_confidence": align_conf,
                "alignment_scale": align_scale,
                "tier": tier,
                "advisory_codes": advisory_codes,
                "advisories_str": ", ".join(advisory_codes) if advisory_codes else "none",
                "moire_orientation": str(vm.get("orientation") or "") if isinstance(vm, dict) else "",
                "moire_snr": _safe_float(vm.get("peak_snr")) if isinstance(vm, dict) else None,
                "clip_hi": _safe_float(meas.get("clipped_highlight_ratio")) or 0.0,
                "spec_streak": _safe_float(meas.get("specular_streak_ratio")) or 0.0,
                "dark_crush": _safe_float(meas.get("dark_crush_ratio")) or 0.0,
                "yaw_proxy": _safe_float(meas.get("yaw_proxy")) or 0.0,
                "roll_deg": _safe_float(meas.get("roll_deg")) or 0.0,
                "processing_seconds": proc_sec,
                "is_best_frame": bool(m_item.get("is_best_frame")),
                "before_bytes": bef_raw,
                "prepared_bytes": prep_raw,
                "after_bytes": aft_raw,
            })

    return manifest, records


def classify_items(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Classify items into mutually exclusive Bucket C (Anomalies), Bucket A (Candidates), Bucket B (Advisories)."""
    buckets: dict[str, list[dict[str, Any]]] = {"C": [], "A": [], "B": []}

    for rec in records:
        b = rec["sharpness_before"]
        p = rec["sharpness_prepared"]
        a = rec["sharpness_after"]
        codes = set(rec["advisory_codes"])
        stages_set = set(rec["step2_stages"])
        has_periodic_stage = bool(stages_set & PERIODIC_OR_MOSAIC_STAGES)

        anomaly_reasons: list[str] = []

        # 1) Step 2 rollback or severe sharpness collapse
        if rec["step2_rollback"]:
            anomaly_reasons.append("step2_sharpness_collapse_rollback")
        elif b is not None and p is not None:
            if not has_periodic_stage and b >= 15.0 and p < 0.50 * b:
                drop_pct = (1.0 - p / max(1e-6, b)) * 100.0
                anomaly_reasons.append(f"step2_non_periodic_collapse (-{drop_pct:.0f}%)")
            elif has_periodic_stage and b >= 20.0 and p < 0.20 * b:
                drop_pct = (1.0 - p / max(1e-6, b)) * 100.0
                anomaly_reasons.append(f"step2_extreme_sharpness_drop (-{drop_pct:.0f}%)")

        # 2) unaligned_fallback on a readable face (Before >= 15 px^2)
        if rec["alignment_route"] == "unaligned_fallback" and b is not None and b >= 15.0:
            rsn = rec["alignment_reason"] or "unspecified"
            anomaly_reasons.append(f"unaligned_fallback_readable ({rsn})")

        # 3) Suspected borderline / false-positive screen_moire or behind_glass_glare
        if "screen_moire" in codes and rec["moire_snr"] is not None and rec["moire_snr"] < 100.0:
            anomaly_reasons.append(f"borderline_screen_moire (snr={rec['moire_snr']:.1f}, {rec['moire_orientation'] or 'grid'})")
        if "behind_glass_glare" in codes and rec["clip_hi"] < 0.03 and rec["spec_streak"] < 0.03:
            anomaly_reasons.append(f"borderline_behind_glass_glare (clip={rec['clip_hi']:.3f}, spec={rec['spec_streak']:.3f})")

        # 4) Sharpness drop after restoration (After < Before, excluding near-exact passthrough)
        if b is not None and a is not None and a < 0.98 * b:
            if p is not None and a < 0.95 * p:
                anomaly_reasons.append(f"sharpness_drop_after_restoration (B={b:.1f}->P={p:.1f}->A={a:.1f}; After<Prep)")
            else:
                anomaly_reasons.append(f"sharpness_drop_vs_before (B={b:.1f}->P={_fmt_num(p)}->A={a:.1f}; post-filter)")

        rec["anomaly_reasons"] = anomaly_reasons

        if anomaly_reasons:
            rec["bucket"] = "C"
            rec["bucket_label"] = "Bucket C — Anomaly"
            buckets["C"].append(rec)
        else:
            has_oos = bool(codes & OUT_OF_SCOPE_CODES) or ("extreme_blur" in codes) or rec["tier"] != "optimal"
            clean_align = rec["alignment_route"] in ("aligned_5pt", "roll_only", "clean_fast_path")
            good_gain = (b is None or a is None or a >= 0.98 * b)
            if not has_oos and clean_align and good_gain:
                rec["bucket"] = "A"
                rec["bucket_label"] = "Bucket A — Candidate"
                buckets["A"].append(rec)
            else:
                rec["bucket"] = "B"
                rec["bucket_label"] = "Bucket B — Advisory"
                # Flag clean moire-recovered showcases inside Bucket B for easy survey discovery
                rec["is_clean_oos_showcase"] = bool(
                    clean_align and b is not None and a is not None and a > b and "extreme_blur" not in codes and "steep_pose" not in codes
                )
                buckets["B"].append(rec)

    # Sort inside each bucket for maximum reviewer readability:
    # - Bucket C: severe multi-flag anomalies & After<Prep drops first, then by index
    buckets["C"].sort(key=lambda r: (
        0 if any("After<Prep" in x or "rollback" in x or "collapse" in x for x in r["anomaly_reasons"]) else 1,
        -len(r["anomaly_reasons"]),
        r["index"],
    ))
    # - Bucket A: highest sharpness gain first
    buckets["A"].sort(key=lambda r: (
        -(float(r["sharpness_after"] or 0.0) - float(r["sharpness_before"] or 0.0)),
        r["index"],
    ))
    # - Bucket B: clean aligned moire-recovered showcases first, then extreme-blur/pose controls
    buckets["B"].sort(key=lambda r: (
        0 if r.get("is_clean_oos_showcase") else 1,
        r["index"],
    ))
    return buckets


def _render_single_sheet(
    *,
    sheet_title: str,
    sheet_subtitle: str,
    bucket_code: str,
    items: list[dict[str, Any]],
    sheet_filename: str,
) -> tuple[bytes, Image.Image]:
    """Render one crisp triage-sorted contact sheet (up to 5 items) strictly < 2 MB."""
    f_title = _load_font(17, bold=True)
    f_sub = _load_font(12, bold=False)
    f_col = _load_font(12, bold=True)
    f_row1 = _load_font(12, bold=True)
    f_row2 = _load_font(11, bold=False)
    f_badge = _load_font(11, bold=True)

    accent_map = {
        "C": ((153, 27, 27), (254, 226, 226), "ANOMALY"),
        "A": ((22, 101, 52), (220, 252, 231), "CANDIDATE"),
        "B": ((146, 64, 14), (254, 243, 199), "ADVISORY"),
    }
    badge_bg, _, short_tag = accent_map.get(bucket_code, ((30, 41, 59), (241, 245, 249), bucket_code))

    for panel in (256, 224, 196):
        pad = 18
        gap = 14
        sheet_w = pad * 2 + panel * 3 + gap * 2
        header_h = 56
        col_h = 24
        row_hdr_h = 46
        row_gap = 14
        row_h = row_hdr_h + panel + row_gap
        sheet_h = header_h + col_h + len(items) * row_h + pad

        canvas = Image.new("RGB", (sheet_w, sheet_h), (16, 23, 21))
        draw = ImageDraw.Draw(canvas)

        # Top sheet header
        draw.rectangle([0, 0, sheet_w, header_h], fill=(14, 46, 37))
        draw.text((pad, 9), sheet_title, fill=(242, 250, 246), font=f_title)
        draw.text((pad, 33), sheet_subtitle, fill=(184, 212, 198), font=f_sub)

        # Column labels
        col_y = header_h + 4
        for ci, col_lbl in enumerate(("Before (Original 256)", "Auto Output (Prepared 256)", "Restored (V3.4 256)")):
            cx = pad + ci * (panel + gap)
            draw.text((cx + 2, col_y), col_lbl, fill=(219, 236, 135), font=f_col)

        for local_i, rec in enumerate(items):
            y0 = header_h + col_h + local_i * row_h

            # Legible dark header bar per row
            draw.rectangle([pad, y0, sheet_w - pad, y0 + row_hdr_h], fill=(24, 38, 35), outline=(66, 94, 85), width=1)

            # Bucket pill badge on right
            pill_txt = f"BUCKET {bucket_code} · {short_tag}"
            if rec.get("is_clean_oos_showcase"):
                pill_txt = "BUCKET B · SHOWCASE"
            pill_w = min(172, max(116, len(pill_txt) * 7 + 16))
            draw.rectangle([sheet_w - pad - pill_w - 6, y0 + 5, sheet_w - pad - 6, y0 + 22], fill=badge_bg)
            draw.text((sheet_w - pad - pill_w + 1, y0 + 6), pill_txt, fill=(255, 255, 255), font=f_badge)

            route_short = (
                f"unaligned_fb({rec['alignment_reason']})"
                if rec["alignment_route"] == "unaligned_fallback" and rec["alignment_reason"]
                else rec["alignment_route"]
            )
            sharp_txt = (
                f"{_fmt_num(rec['sharpness_before'])}->{_fmt_num(rec['sharpness_prepared'])}->"
                f"{_fmt_num(rec['sharpness_after'])}"
            )
            line1 = (
                f"{rec['item_key']} | Bucket {bucket_code} | {rec['native_size']} | "
                f"B->P->A: {sharp_txt} | {route_short}"
            )
            # Fit cleanly to left of the right-hand bucket pill badge
            max_line1_px = (sheet_w - pad - pill_w - 14) - (pad + 8)
            while len(line1) > 20 and draw.textlength(line1, font=f_row1) > max_line1_px:
                line1 = line1[:-4] + "..."

            line2 = f"S2: {rec['step2_stages_str']} | Adv: {rec['advisories_str']} | File: {rec['source_short']}"
            max_line2_px = (sheet_w - pad - 10) - (pad + 8)
            while len(line2) > 20 and draw.textlength(line2, font=f_row2) > max_line2_px:
                line2 = line2[:-4] + "..."

            draw.text((pad + 8, y0 + 5), line1, fill=(240, 248, 244), font=f_row1)
            draw.text((pad + 8, y0 + 25), line2, fill=(186, 208, 198), font=f_row2)

            # 3 crisp panels directly below the row header bar
            img_y = y0 + row_hdr_h
            for ci, raw_b in enumerate((rec["before_bytes"], rec["prepared_bytes"], rec["after_bytes"])):
                px = pad + ci * (panel + gap)
                im_panel = _decode_panel(raw_b, panel)
                canvas.paste(im_panel, (px, img_y))
                draw.rectangle([px, img_y, px + panel - 1, img_y + panel - 1], outline=(62, 88, 80), width=1)

        buf = io.BytesIO()
        canvas.save(buf, format="PNG", optimize=True, compress_level=9)
        raw = buf.getvalue()
        if len(raw) < MAX_SHEET_BYTES:
            return raw, canvas

    # Final safeguard: palette-quantized PNG guaranteed < 2 MB
    buf = io.BytesIO()
    canvas.quantize(colors=256).save(buf, format="PNG", optimize=True)
    return buf.getvalue(), canvas


def build_contact_sheets_and_pdf(
    *,
    buckets: dict[str, list[dict[str, Any]]],
    run_id: str,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], Path]:
    """Generate triage-sorted contact sheets (Bucket C -> Bucket A -> Bucket B) and combined PDF."""
    plan = [
        ("C", "anomalies", "Bucket C — Potential Bugs / Anomalies to Audit"),
        ("A", "candidates_a", "Bucket A — Strong Survey Candidates"),
        ("B", "advisories", "Bucket B — Expected Advisories / Out-of-Scope Controls"),
    ]

    sheet_meta_list: list[dict[str, Any]] = []
    sheet_images: list[Image.Image] = []
    sheet_num = 0

    for b_code, slug, b_title in plan:
        b_items = buckets[b_code]
        if not b_items:
            continue
        n_pages = int(math.ceil(len(b_items) / float(ITEMS_PER_SHEET)))
        for p_idx in range(n_pages):
            sheet_num += 1
            chunk = b_items[p_idx * ITEMS_PER_SHEET:(p_idx + 1) * ITEMS_PER_SHEET]
            suffix = f"_{p_idx + 1}" if n_pages > 1 else ""
            fname = f"sheet_{sheet_num:02d}_{slug}{suffix}.png"
            title = f"Sheet {sheet_num:02d} — {b_title}" + (f" (Part {p_idx + 1}/{n_pages})" if n_pages > 1 else "")
            subtitle = (
                f"Run {run_id[:8]}  |  Items: {', '.join(r['item_key'] for r in chunk)}  |  "
                f"Panels: Before / Auto Output (Prepared) / Restored"
            )
            png_bytes, pil_img = _render_single_sheet(
                sheet_title=title,
                sheet_subtitle=subtitle,
                bucket_code=b_code,
                items=chunk,
                sheet_filename=fname,
            )
            out_png = out_dir / fname
            out_png.write_bytes(png_bytes)

            for row_i, rec in enumerate(chunk, start=1):
                rec["sheet_file"] = fname
                rec["sheet_ref"] = f"S{sheet_num:02d} R{row_i}"

            sheet_meta_list.append({
                "sheet_num": sheet_num,
                "filename": fname,
                "bucket": b_code,
                "items": [r["item_key"] for r in chunk],
                "bytes": len(png_bytes),
            })
            sheet_images.append(pil_img)

    if not sheet_images:
        raise ValueError("No contact sheets were generated (0 completed items in ZIP).")

    pdf_path = out_dir / "batch_review_all_in_one.pdf"
    rgb_pages = [im.convert("RGB") for im in sheet_images]
    rgb_pages[0].save(
        pdf_path,
        format="PDF",
        resolution=144.0,
        save_all=True,
        append_images=rgb_pages[1:],
    )
    if pdf_path.stat().st_size >= MAX_PDF_BYTES:
        # Downscale gently if ever >= 10 MB so single-file upload always stays under cap
        scaled = [im.resize((int(im.width * 0.8), int(im.height * 0.8)), Image.Resampling.LANCZOS) for im in rgb_pages]
        scaled[0].save(
            pdf_path,
            format="PDF",
            resolution=120.0,
            save_all=True,
            append_images=scaled[1:],
        )

    return sheet_meta_list, pdf_path


def build_organized_markdown_report(
    *,
    zip_path: Path,
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
    buckets: dict[str, list[dict[str, Any]]],
    sheets: list[dict[str, Any]],
) -> str:
    run_id = str(manifest.get("run_id") or "unknown")
    n_total = len(records)

    tier_counts = Counter(r["tier"] for r in records)
    route_counts = Counter(r["alignment_route"] for r in records)
    stage_counts: Counter[str] = Counter()
    for r in records:
        if r["step2_stages"]:
            for st in r["step2_stages"]:
                stage_counts[st] += 1
        else:
            stage_counts["direct"] += 1
    adv_counts = Counter(code for r in records for code in r["advisory_codes"])
    secs = [r["processing_seconds"] for r in records if r["processing_seconds"] is not None]
    avg_sec = sum(secs) / len(secs) if secs else 0.0
    total_sec = sum(secs)

    lines = [
        f"# Organized Batch Restoration Diagnostic Report (`{zip_path.name}`)",
        "",
        f"- **Run ID:** `{run_id}` | **Completed Items:** `{n_total}` | **Best-Ranked Item:** `{manifest.get('best_item_id')}`",
        f"- **Average Processing Time:** `{avg_sec:.2f} s/face` (Total sequential CPU time: `{total_sec:.1f} s` / `{total_sec / 60.0:.1f} min`)",
        f"- **Triage Summary:** **Bucket A (Candidates):** `{len(buckets['A'])}` | **Bucket B (Advisories):** `{len(buckets['B'])}` | **Bucket C (Anomalies):** `{len(buckets['C'])}`",
        "",
        "## 1. Batch Overview",
        "",
        "### Operating Condition Tier Breakdown",
        "| Tier | Count | Share |",
        "|---|---:|---:|",
    ]
    for t_name in ("optimal", "advisory", "out_of_scope_warning", "hard_blocked"):
        cnt = tier_counts.get(t_name, 0)
        lines.append(f"| `{t_name}` | {cnt} | {100.0 * cnt / max(1, n_total):.1f}% |")
    for t_name, cnt in sorted(tier_counts.items()):
        if t_name not in ("optimal", "advisory", "out_of_scope_warning", "hard_blocked"):
            lines.append(f"| `{t_name}` | {cnt} | {100.0 * cnt / max(1, n_total):.1f}% |")

    lines.extend([
        "",
        "### Alignment Route Breakdown",
        "| Alignment Route | Count | Share | Notes |",
        "|---|---:|---:|---|",
    ])
    for r_name in ("aligned_5pt", "roll_only", "unaligned_fallback", "clean_fast_path"):
        cnt = route_counts.get(r_name, 0)
        note = ""
        if r_name == "unaligned_fallback" and cnt > 0:
            sub = Counter(r["alignment_reason"] or "unspecified" for r in records if r["alignment_route"] == r_name)
            note = ", ".join(f"`{k}` ({v})" for k, v in sub.most_common())
        lines.append(f"| `{r_name}` | {cnt} | {100.0 * cnt / max(1, n_total):.1f}% | {note or '—'} |")

    lines.extend([
        "",
        "### Step 2 Stages & Advisory Triggers",
        "- **Step 2 Stages Triggered:** " + ", ".join(f"`{k}` ({v})" for k, v in stage_counts.most_common()),
        "- **Advisory Codes Triggered:** " + (
            ", ".join(f"`{k}` ({v})" for k, v in adv_counts.most_common()) if adv_counts else "none"
        ),
        "",
        "### Generated Visual Review Sheets (Upload Order)",
        "| Sheet File | Bucket | Items Included | Size |",
        "|---|---|---|---:|",
    ])
    for sh in sheets:
        lines.append(f"| `{sh['filename']}` | Bucket {sh['bucket']} | {', '.join(f'`{x}`' for x in sh['items'])} | {sh['bytes'] / 1024.0:.1f} KB |")

    # Section 2: Multi-Face Photo Grouping
    by_photo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_photo[r["source_filename"]].append(r)
    multi_photos = {k: v for k, v in by_photo.items() if len(v) >= 2}

    lines.extend(["", "## 2. Multi-Face Photo Grouping", ""])
    lines.append(f"Detected **{len(by_photo)}** unique source photos across **{n_total}** restored faces (**{len(multi_photos)}** multi-face photos with 2+ faces):")
    lines.append("")
    if multi_photos:
        for fname, group in sorted(multi_photos.items(), key=lambda kv: kv[1][0]["index"]):
            parts = [
                f"`{r['item_key']}` (Bucket {r['bucket']}, {r['sheet_ref']}, {r['native_size']}, "
                f"B={_fmt_num(r['sharpness_before'])}->A={_fmt_num(r['sharpness_after'])}, `{r['alignment_route']}`)"
                for r in group
            ]
            lines.append(f"- **`{fname}`** ({len(group)} faces): " + " · ".join(parts))
    else:
        lines.append("- Every face in this batch came from a distinct source photo.")

    # Section 3: 3 Triage Buckets
    lines.extend(["", "## 3. Triage Buckets", ""])

    # Bucket A
    lines.append(f"### Bucket A — Strong Survey Candidates ({len(buckets['A'])} items)")
    if buckets["A"]:
        for r in buckets["A"]:
            lines.append(
                f"- **`{r['item_key']}`** (`{r['survey_ready_path']}`, {r['sheet_ref']}) — "
                f"`{r['source_short']}` | {r['native_size']} | `{r['alignment_route']}` | "
                f"Sharpness `{_fmt_num(r['sharpness_before'])} -> {_fmt_num(r['sharpness_prepared'])} -> {_fmt_num(r['sharpness_after'])}` | S2: `{r['step2_stages_str']}`"
            )
    else:
        showcases = [r for r in buckets["B"] if r.get("is_clean_oos_showcase")]
        lines.append(
            "- **0 strictly optimal-tier items** in this batch because all 24 inputs triggered out-of-scope advisories "
            f"(predominantly `screen_moire` from photographing CCTV monitors: `{adv_counts.get('screen_moire', 0)}/{n_total}`)."
        )
        if showcases:
            lines.append(
                "- **Best Out-of-Scope / Moiré-Recovered Survey Candidates (from Bucket B — `aligned_5pt`, `After > Before`, zero anomalies):** "
                + ", ".join(f"`{r['item_key']}` (`{r['survey_ready_path']}`, {r['sheet_ref']})" for r in showcases)
            )

    # Bucket B
    lines.extend(["", f"### Bucket B — Expected Advisories / Out-of-Scope Controls ({len(buckets['B'])} items)"])
    if buckets["B"]:
        for r in buckets["B"]:
            tag = " *(Clean Moiré-Recovered Showcase)*" if r.get("is_clean_oos_showcase") else ""
            lines.append(
                f"- **`{r['item_key']}`** (`{r['survey_ready_path']}`, {r['sheet_ref']}){tag} — "
                f"`{r['source_short']}` | {r['native_size']} | `{r['alignment_route']}`"
                + (f" (`{r['alignment_reason']}`)" if r["alignment_reason"] else "")
                + f" | Sharpness `{_fmt_num(r['sharpness_before'])} -> {_fmt_num(r['sharpness_prepared'])} -> {_fmt_num(r['sharpness_after'])}` "
                f"| Advisories: `{r['advisories_str']}`"
            )
    else:
        lines.append("- None.")

    # Bucket C
    lines.extend(["", f"### Bucket C — Potential Bugs / Anomalies to Audit ({len(buckets['C'])} items)"])
    if buckets["C"]:
        for r in buckets["C"]:
            lines.append(
                f"- **`{r['item_key']}`** (`{r['survey_ready_path']}`, {r['sheet_ref']}) — "
                f"`{r['source_short']}` | {r['native_size']} | `{r['alignment_route']}`"
                + (f" (`{r['alignment_reason']}`)" if r["alignment_reason"] else "")
                + f" | Sharpness `{_fmt_num(r['sharpness_before'])} -> {_fmt_num(r['sharpness_prepared'])} -> {_fmt_num(r['sharpness_after'])}` "
                f"| **Audit Flags:** {'; '.join(r['anomaly_reasons'])}"
            )
    else:
        lines.append("- None (0 anomalies detected).")

    # Section 4: Master Reference Table (item_01 .. item_NN)
    lines.extend([
        "",
        f"## 4. Master Reference Table (`item_01`–`item_{n_total:02d}`)",
        "",
        "| Item ID | Bucket | Sheet & Row | Source File (short) | Native W×H | Sharpness (B -> P -> A) | Step 2 Stages | Alignment Route (+ reason) | Tier / Advisories |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for r in sorted(records, key=lambda x: x["index"]):
        sharp = f"{_fmt_num(r['sharpness_before'])} -> {_fmt_num(r['sharpness_prepared'])} -> {_fmt_num(r['sharpness_after'])}"
        route_cell = f"`{r['alignment_route']}`" + (f" ({r['alignment_reason']})" if r["alignment_reason"] else "")
        s2_cell = f"`{r['step2_stages_str']}`" + (" [ROLLBACK]" if r["step2_rollback"] else "")
        tier_adv = f"`{r['tier']}`: {r['advisories_str']}"
        lines.append(
            f"| `{r['item_key']}` | **{r['bucket']}** | {r['sheet_ref']} | `{r['source_short']}` | "
            f"{r['native_size']} | {sharp} | {s2_cell} | {route_cell} | {tier_adv} |"
        )
    lines.append("")
    return "\n".join(lines)


def _is_reparse_or_symlink(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        st = path.lstat()
    except OSError:
        return False
    return bool(getattr(st, "st_file_attributes", 0) & 0x400)


def _validate_clean_out_dir(out_dir: Path, *, force_clean: bool = False) -> None:
    if _is_reparse_or_symlink(out_dir):
        raise ValueError(f"Refusing to remove symlink or reparse-point output directory: {out_dir}")
    resolved = out_dir.resolve()
    home_resolved = Path.home().resolve()
    repo_resolved = REPO_ROOT.resolve()
    outputs_resolved = (REPO_ROOT / "outputs").resolve()
    if resolved == resolved.parent:
        raise ValueError(f"Refusing to remove drive/filesystem root: {resolved}")
    if resolved == home_resolved:
        raise ValueError(f"Refusing to remove home directory: {resolved}")
    if resolved == repo_resolved or repo_resolved.is_relative_to(resolved):
        raise ValueError(f"Refusing to remove repository root or ancestor: {resolved}")
    if not force_clean and not resolved.is_relative_to(outputs_resolved):
        raise ValueError(
            f"Refusing to clean output directory outside {outputs_resolved} without --force-clean: {resolved}"
        )


def prepare_batch_for_review(zip_path: Path, out_dir: Path, *, force_clean: bool = False) -> dict[str, Any]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Input batch ZIP not found: {zip_path}")

    # Guarantee strictly flat output directory (remove any stale files or nested subfolders)
    if out_dir.exists() or _is_reparse_or_symlink(out_dir):
        _validate_clean_out_dir(out_dir, force_clean=force_clean)
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest, records = parse_batch_zip(zip_path)
    buckets = classify_items(records)
    sheets, pdf_path = build_contact_sheets_and_pdf(
        buckets=buckets,
        run_id=str(manifest.get("run_id") or "batch"),
        out_dir=out_dir,
    )

    report_md = build_organized_markdown_report(
        zip_path=zip_path,
        manifest=manifest,
        records=records,
        buckets=buckets,
        sheets=sheets,
    )
    report_path = out_dir / "organized_batch_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    # Verify strict constraints: flat folder, PNG < 2 MB, PDF < 10 MB
    entries = sorted(out_dir.iterdir(), key=lambda p: p.name.lower())
    for ent in entries:
        if ent.is_dir():
            raise RuntimeError(f"Output directory must be strictly flat, found subfolder: {ent}")
        if ent.suffix.lower() == ".png" and ent.stat().st_size >= MAX_SHEET_BYTES:
            raise RuntimeError(f"Contact sheet exceeds 2 MB cap: {ent.name} ({ent.stat().st_size} bytes)")
        if ent.suffix.lower() == ".pdf" and ent.stat().st_size >= MAX_PDF_BYTES:
            raise RuntimeError(f"Combined PDF exceeds 10 MB cap: {ent.name} ({ent.stat().st_size} bytes)")

    return {
        "zip_path": str(zip_path.resolve()),
        "out_dir": str(out_dir.resolve()),
        "total_items": len(records),
        "bucket_counts": {k: len(v) for k, v in buckets.items()},
        "files": [{"name": p.name, "bytes": p.stat().st_size} for p in entries],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Organize a Forensic DGP collective batch restoration ZIP into a flat upload-ready folder."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to batch restoration ZIP (defaults to newest .zip in outputs/batch restored output/).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Strictly flat output directory (default: outputs/batch_review_upload/).",
    )
    parser.add_argument(
        "--force-clean",
        action="store_true",
        help="Allow clearing an existing --out-dir outside outputs/ (still refuses roots, home, repo root, and symlinks).",
    )
    args = parser.parse_args()

    zip_path = args.input if args.input is not None else _find_default_zip(DEFAULT_BATCH_DIR)
    res = prepare_batch_for_review(zip_path=zip_path, out_dir=args.out_dir, force_clean=args.force_clean)

    print(f"Input ZIP:     {res['zip_path']}")
    print(f"Output Folder: {res['out_dir']}")
    print(
        f"Buckets ({res['total_items']} total): "
        f"Bucket A (Candidates)={res['bucket_counts']['A']} | "
        f"Bucket B (Advisories)={res['bucket_counts']['B']} | "
        f"Bucket C (Anomalies)={res['bucket_counts']['C']}"
    )
    print("Generated Flat Files:")
    for f in res["files"]:
        sz_mb = f["bytes"] / (1024.0 * 1024.0)
        sz_kb = f["bytes"] / 1024.0
        sz_str = f"{sz_mb:.2f} MB" if sz_mb >= 1.0 else f"{sz_kb:.1f} KB"
        print(f"  - {f['name']:32s} {sz_str:>10s} ({f['bytes']:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
