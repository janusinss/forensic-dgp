"""Curate Filipino-first + Southeast Asian aligned 512x512 face cohort and build
the Empirical-Bayes Filipino/SEA Codebook Logit Prior (`filipino_codebook_prior_v1.npz`).

Owned outputs:
  - scratch/friday-benchmark/filipino_cohort/{filipino,sea}/*.jpg (512x512 FFHQ-aligned)
  - scratch/friday-benchmark/filipino_cohort/split_manifest.json (90% train+cal / 10% held-out val)
  - integrated_app/third_party/codeformer_completion/FILIPINO_PRIOR_ATTRIBUTION.json
  - integrated_app/models/completion/filipino_codebook_prior_v1.npz

Usage:
  venv/Scripts/python.exe scripts/build_filipino_codebook_prior.py --stage all
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import cv2
import numpy as np
from PIL import Image
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_APP = REPO_ROOT / "integrated_app"
if str(INTEGRATED_APP) not in sys.path:
    sys.path.insert(0, str(INTEGRATED_APP))

from implementation.automatic_covering import (
    _run_landmarks_106,
    _run_onnx_models,
    face_hull_from_106,
    landmarks_5pt_from_106,
)
from implementation.completion_runtime import (
    _FFHQ_5PT_256,
    _load_codebook_prior,
    _umeyama_similarity,
)
from implementation.fiqa_scorer import score_face_crop_fiqa
from implementation.scrfd_detector import scan_scrfd_face_records

USER_AGENT = (
    "FilipinoFacePriorResearchBot/1.0 "
    "(https://commons.wikimedia.org/wiki/Commons:API; noncommercial academic thesis)"
)
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
HF_FAIRFACE_PARQUET_API = (
    "https://datasets-server.huggingface.co/parquet?dataset=HuggingFaceM4/FairFace"
)

# Diverse Wikimedia Commons categories containing high-resolution CC/PD Filipino portraits
WIKIMEDIA_ROOT_CATEGORIES = [
    "Category:Senators_of_the_Philippines",
    "Category:Actors_from_the_Philippines",
    "Category:Actresses_from_the_Philippines",
    "Category:Beauty_pageant_contestants_from_the_Philippines",
    "Category:Politicians_of_the_Philippines",
    "Category:Presidents_of_the_Philippines",
    "Category:Vice_Presidents_of_the_Philippines",
    "Category:People_of_the_Philippines",
    "Category:Cabinet_Secretaries_of_the_Philippines",
    "Category:Governors_of_provinces_of_the_Philippines",
    "Category:Mayors_of_cities_in_the_Philippines",
    "Category:Journalists_from_the_Philippines",
    "Category:Television_presenters_from_the_Philippines",
    "Category:Basketball_players_from_the_Philippines",
    "Category:Volleyball_players_from_the_Philippines",
    "Category:Miss_Universe_Philippines",
    "Category:Binibining_Pilipinas",
    "Category:Filipino_singers",
    "Category:Filipino_models",
    "Category:Boxers_from_the_Philippines",
    "Category:Politicians_of_the_Philippines_by_name",
    "Category:Portrait_photographs_of_people_of_the_Philippines",
    "Category:Official_portraits_of_members_of_the_House_of_Representatives_of_the_Philippines",
    "Category:Official_portraits_of_senators_of_the_Philippines",
    "Category:Members_of_the_19th_Congress_of_the_Philippines",
    "Category:Members_of_the_18th_Congress_of_the_Philippines",
    "Category:Members_of_the_17th_Congress_of_the_Philippines",
    "Category:Miss_Philippines_Earth",
    "Category:21st-century_Filipino_people",
]

ALLOWED_LICENSE_PATTERNS = (
    re.compile(r"\bcc0\b", re.I),
    re.compile(r"\bcc[\s\-]*by\b", re.I),
    re.compile(r"\bpublic\s*domain\b", re.I),
    re.compile(r"\bpd[\s\-]", re.I),
    re.compile(r"\bpd$", re.I),
    re.compile(r"\bgfdl\b", re.I),
    re.compile(r"\bphilippine\s+government\b", re.I),
)
DISALLOWED_LICENSE_PATTERNS = (
    re.compile(r"fair\s*use", re.I),
    re.compile(r"non[\-\s]*free", re.I),
    re.compile(r"copyrighted", re.I),
    re.compile(r"all\s+rights\s+reserved", re.I),
    re.compile(r"\bnc\b", re.I),
    re.compile(r"\bnd\b", re.I),
)

_FFHQ_5PT_512 = (_FFHQ_5PT_256 * 2.0).astype(np.float32)


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", str(raw or ""))
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:240]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash64(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _is_open_license(short_name: str, license_url: str) -> bool:
    combined = f"{short_name} {license_url}".strip()
    if not combined:
        return False
    for pat in DISALLOWED_LICENSE_PATTERNS:
        if pat.search(combined):
            return False
    for pat in ALLOWED_LICENSE_PATTERNS:
        if pat.search(combined):
            return True
    return False


def _align_and_validate_face(
    rgb: np.ndarray,
    *,
    min_face_px: int = 80,
    min_fiqa: float = 0.40,
    max_roll_deg: float = 18.0,
    max_yaw_ratio: float = 0.36,
    max_glasses_frac: float = 0.025,
    min_ofiq_vis: float = 0.72,
    require_single_dominant: bool = True,
) -> tuple[np.ndarray, dict] | tuple[None, str]:
    """Detect face with SCRFD, check frontal pose, align to 512x512 FFHQ,
    refine/verify with 2d106det + BiSeNet + OFIQ occlusion + eDifFIQA-T.
    """
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None, "invalid_shape"
    h, w = rgb.shape[:2]
    if min(h, w) < 120:
        return None, "too_small_src"

    # Reject grayscale, monochrome, or sepia archival portraits (require true color skin+lip chroma dispersion)
    rgb_f = rgb.astype(np.float32)
    chroma = np.abs(rgb_f[:, :, 0] - rgb_f[:, :, 1]).mean() + np.abs(
        rgb_f[:, :, 1] - rgb_f[:, :, 2]
    ).mean()
    if chroma < 6.5:
        return None, "monochrome_or_bw"
    lab_src = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    if float(lab_src[:, :, 1].std()) < 3.0:
        return None, "sepia_or_monochrome"

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    recs = scan_scrfd_face_records(bgr)
    if not recs:
        return None, "no_face"

    # Rank faces by score * sqrt(area)
    def _area(r: dict) -> float:
        bx, by, bw, bh = r["box"]
        return float(max(1, bw) * max(1, bh))

    recs_sorted = sorted(recs, key=lambda r: float(r["score"]) * math.sqrt(_area(r)), reverse=True)
    primary = recs_sorted[0]
    p_area = _area(primary)
    bx, by, bw, bh = primary["box"]
    if float(primary["score"]) < 0.72:
        return None, "low_det_score"
    if min(bw, bh) < min_face_px:
        return None, "small_face"
    if require_single_dominant and len(recs_sorted) > 1:
        second_area = _area(recs_sorted[1])
        if second_area >= 0.40 * p_area and float(recs_sorted[1]["score"]) >= 0.65:
            return None, "multi_face_crowd"

    roll_deg = float(primary.get("roll_deg", 0.0))
    if abs(roll_deg) > max_roll_deg:
        return None, "excess_roll"

    pts5 = np.asarray(primary["landmarks"], dtype=np.float32)
    if pts5.shape != (5, 2) or not np.isfinite(pts5).all():
        return None, "bad_landmarks"
    le, re, nose, lm, rm = pts5
    d_eye = float(np.hypot(re[0] - le[0], re[1] - le[1]))
    emx, emy = 0.5 * float(le[0] + re[0]), 0.5 * float(le[1] + re[1])
    mmx, mmy = 0.5 * float(lm[0] + rm[0]), 0.5 * float(lm[1] + rm[1])
    d_em = float(np.hypot(mmx - emx, mmy - emy))
    if d_eye < 24.0 or d_em < 20.0:
        return None, "tiny_landmarks"
    ratio_em = d_em / max(1e-6, d_eye)
    if not (0.50 <= ratio_em <= 1.45):
        return None, "bad_aspect_pose"
    yaw_ratio = abs(float(nose[0]) - emx) / max(1e-6, d_eye)
    if yaw_ratio > max_yaw_ratio:
        return None, "non_frontal_yaw"

    mat = _umeyama_similarity(pts5, _FFHQ_5PT_512)
    if mat is None:
        return None, "umeyama_failed"
    aligned512 = cv2.warpAffine(
        rgb,
        mat,
        (512, 512),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    aligned256 = cv2.resize(aligned512, (256, 256), interpolation=cv2.INTER_AREA)

    # Refine alignment once with 2d106det if anatomical landmarks are valid and offset > 3px
    pts106 = _run_landmarks_106(aligned256)
    if pts106 is None:
        return None, "lms106_failed"
    p5_ref = landmarks_5pt_from_106(pts106)
    if p5_ref is None:
        return None, "lms106_anatomical_reject"
    offset = float(np.linalg.norm(p5_ref - _FFHQ_5PT_256, axis=1).mean())
    if 2.5 < offset < 22.0:
        mat2 = _umeyama_similarity(p5_ref * 2.0, _FFHQ_5PT_512)
        if mat2 is not None:
            aligned512 = cv2.warpAffine(
                aligned512,
                mat2,
                (512, 512),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            aligned256 = cv2.resize(aligned512, (256, 256), interpolation=cv2.INTER_AREA)
            pts106_2 = _run_landmarks_106(aligned256)
            if pts106_2 is not None:
                pts106 = pts106_2

    # Check BiSeNet + OFIQ visibility (reject sunglasses/thick glasses, face masks, hands)
    # Note: ofiq_face_occlusion outputs face VISIBILITY probability (1.0=clean, 0.0=occluded).
    onnx_out = _run_onnx_models(aligned256)
    ofiq_vis_mean = 1.0
    glasses_frac = 0.0
    if onnx_out is not None and len(onnx_out) >= 2:
        bprob, ofiq_vis = onnx_out[0], onnx_out[1]
        if isinstance(bprob, np.ndarray) and bprob.shape == (19, 256, 256):
            seg = bprob.argmax(axis=0)
            # Class 6 = eyeglasses/sunglasses; class 1 = skin; 4/5 = eyes; 10 = nose; 11/12/13 = mouth
            eye_band = seg[75:155, 50:206]
            glasses_frac = float((eye_band == 6).mean())
            if glasses_frac > max_glasses_frac:
                return None, "eyewear_detected"
            skin_frac = float((seg == 1).mean())
            nose_px = int((seg == 10).sum())
            mouth_px = int(np.isin(seg, (11, 12, 13)).sum())
            eyes_px = int(np.isin(seg, (4, 5)).sum())
            if skin_frac < 0.14 or nose_px < 180 or mouth_px < 120 or eyes_px < 60:
                return None, "missing_facial_features"
        if isinstance(ofiq_vis, np.ndarray) and ofiq_vis.shape == (256, 256):
            hull = face_hull_from_106(pts106, dilate_px=0, forehead_lift=0.10)
            if hull.any():
                ofiq_vis_mean = float(ofiq_vis[hull].mean())
                if ofiq_vis_mean < min_ofiq_vis:
                    return None, "occluded_face"

    # Check sharpness + eDifFIQA-T
    gray256 = cv2.cvtColor(aligned256, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray256[40:220, 40:220], cv2.CV_64F).var())
    if lap_var < 25.0:
        return None, "blurry"

    fiqa = score_face_crop_fiqa(aligned256)
    if fiqa is None or float(fiqa) < min_fiqa:
        return None, "low_fiqa"

    metrics = {
        "det_score": round(float(primary["score"]), 4),
        "face_px": int(min(bw, bh)),
        "roll_deg": round(roll_deg, 2),
        "yaw_ratio": round(yaw_ratio, 3),
        "fiqa": round(float(fiqa), 4),
        "lap_var": round(lap_var, 2),
        "ofiq_vis": round(ofiq_vis_mean, 4),
        "glasses_frac": round(glasses_frac, 4),
    }
    return aligned512, metrics


def _wikimedia_get(session: requests.Session, params: dict) -> dict:
    for attempt in range(4):
        try:
            r = session.get(WIKIMEDIA_API, params=params, timeout=20)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(1.0 * (attempt + 1))
    return {}


def _collect_wikimedia_candidates(
    session: requests.Session, max_candidates: int = 1600, max_cats: int = 120
) -> list[dict]:
    """Collect candidate CC/PD portrait file metadata from Wikimedia Commons PH categories."""
    visited_cats: set[str] = set()
    queue: list[tuple[str, int]] = [(c, 0) for c in WIKIMEDIA_ROOT_CATEGORIES]
    seen_titles: set[str] = set()
    candidates: list[dict] = []

    while queue and len(candidates) < max_candidates and len(visited_cats) < max_cats:
        cat, depth = queue.pop(0)
        if cat in visited_cats:
            continue
        visited_cats.add(cat)

        # 1. Fetch files directly via generator=categorymembers + imageinfo (50/req)
        gcmcontinue = None
        pages_fetched = 0
        while len(candidates) < max_candidates and pages_fetched < 4:
            params = {
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": cat,
                "gcmtype": "file",
                "gcmlimit": "50",
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|size|mime",
                "iiurlwidth": "1024",
                "format": "json",
            }
            if gcmcontinue:
                params["gcmcontinue"] = gcmcontinue
            data = _wikimedia_get(session, params)
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                title = page.get("title", "")
                if not title or title in seen_titles:
                    continue
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                ii = infos[0]
                mime = str(ii.get("mime", "")).lower()
                if mime not in ("image/jpeg", "image/png", "image/webp"):
                    continue
                w = int(ii.get("width", 0) or 0)
                h = int(ii.get("height", 0) or 0)
                if min(w, h) < 180:
                    continue
                ext = ii.get("extmetadata") or {}
                lic_short = _strip_html((ext.get("LicenseShortName") or {}).get("value", ""))
                lic_url = _strip_html((ext.get("LicenseUrl") or {}).get("value", ""))
                if not _is_open_license(lic_short, lic_url):
                    continue
                author = _strip_html((ext.get("Artist") or {}).get("value", "")) or "Unknown"
                desc_url = str(ii.get("descriptionurl", ""))
                thumb_url = str(ii.get("thumburl") or ii.get("url") or "")
                orig_url = str(ii.get("url") or thumb_url)
                if not thumb_url:
                    continue
                # Skip obvious non-portraits by title keywords
                low_t = title.lower()
                if any(
                    bad in low_t
                    for bad in (
                        "seal",
                        "logo",
                        "flag",
                        "map",
                        "signature",
                        "coat_of_arms",
                        "coat of arms",
                        "grave",
                        "tomb",
                        "statue",
                        "monument",
                        "coin",
                        "stamp",
                        "building",
                        "plaque",
                        "banner",
                        "poster",
                        "album",
                        "book",
                        "caricature",
                        "drawing",
                        "painting",
                        "sketch",
                        "bust",
                        "group",
                        "crowd",
                        "mausoleum",
                        "house",
                        "church",
                        "school",
                    )
                ):
                    continue
                seen_titles.add(title)
                candidates.append(
                    {
                        "title": title,
                        "category": cat,
                        "page_url": desc_url,
                        "image_url": orig_url,
                        "download_url": thumb_url if w > 1024 else orig_url,
                        "width": w,
                        "height": h,
                        "license": lic_short,
                        "license_url": lic_url,
                        "author": author,
                    }
                )
            gcmcontinue = (data.get("continue") or {}).get("gcmcontinue")
            pages_fetched += 1
            time.sleep(0.08)
            if not gcmcontinue:
                break

        # 2. Enqueue subcategories (depth 0 -> 1) so named-person subcats get covered!
        if depth == 0 and len(candidates) < max_candidates and len(visited_cats) + len(queue) < max_cats:
            sub_data = _wikimedia_get(
                session,
                {
                    "action": "query",
                    "list": "categorymembers",
                    "cmtitle": cat,
                    "cmtype": "subcat",
                    "cmlimit": "60",
                    "format": "json",
                },
            )
            subcats = sub_data.get("query", {}).get("categorymembers", [])
            rng = random.Random(42 + len(visited_cats))
            rng.shuffle(subcats)
            for sc in subcats[:15]:
                sc_title = sc.get("title", "")
                if sc_title and sc_title not in visited_cats:
                    queue.append((sc_title, 1))
            time.sleep(0.08)

        if len(visited_cats) % 10 == 0 or len(candidates) >= max_candidates:
            print(
                f"  [Wikimedia crawl] cats={len(visited_cats)}/{max_cats} "
                f"candidates={len(candidates)}/{max_candidates}",
                flush=True,
            )

    print(
        f"[Wikimedia] Collected {len(candidates)} open-licensed candidate files "
        f"across {len(visited_cats)} categories",
        flush=True,
    )
    return candidates


def _download_image_bytes(session: requests.Session, url: str) -> bytes | None:
    for attempt in range(3):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return None
            if len(r.content) < 4000 or len(r.content) > 15 * 1024 * 1024:
                return None
            return r.content
        except requests.RequestException:
            time.sleep(0.8 * (attempt + 1))
    return None


def curate_filipino_wikimedia(
    out_dir: Path,
    target_count: int = 260,
    max_candidates: int = 1600,
) -> list[dict]:
    """Download, filter, FFHQ-align to 512x512, and record attribution for Filipino portraits."""
    ph_dir = out_dir / "filipino"
    ph_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = out_dir / "filipino_records.json"

    if meta_cache.exists():
        existing = json.loads(meta_cache.read_text(encoding="utf-8"))
        valid = [r for r in existing if Path(r["local_path"]).exists()]
        if len(valid) >= target_count:
            print(f"[Wikimedia] Reusing {len(valid)} already-curated Filipino portraits.")
            return valid
        kept = valid
    else:
        kept = []

    seen_titles = {r["title"] for r in kept}
    seen_hashes: list[int] = []
    for r in kept:
        if "dhash64" in r:
            seen_hashes.append(int(r["dhash64"]))

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    candidates = _collect_wikimedia_candidates(session, max_candidates=max_candidates)
    rng = random.Random(42)
    rng.shuffle(candidates)
    candidates = [c for c in candidates if c["title"] not in seen_titles]

    reject_counts: dict[str, int] = {}
    batch_size = 12
    idx_start = len(kept)
    existing_nums = [
        int(m.group(1))
        for r in kept
        if (m := re.search(r"ph_(\d+)", str(r.get("id", ""))))
    ]
    next_id = (max(existing_nums) + 1) if existing_nums else 0

    for start in range(0, len(candidates), batch_size):
        if len(kept) >= target_count:
            break
        batch = candidates[start : start + batch_size]
        # Polite bounded download concurrency (3 threads + short pause to avoid Wikimedia 429)
        downloaded: list[tuple[dict, bytes | None]] = []
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(_download_image_bytes, session, c["download_url"]): c for c in batch}
            for fut in as_completed(futs):
                downloaded.append((futs[fut], fut.result()))
        time.sleep(0.15)

        for cand, raw in downloaded:
            if len(kept) >= target_count:
                break
            if raw is None:
                reject_counts["download_failed"] = reject_counts.get("download_failed", 0) + 1
                continue
            try:
                pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
                rgb = np.asarray(pil_img, dtype=np.uint8)
            except Exception:
                reject_counts["decode_failed"] = reject_counts.get("decode_failed", 0) + 1
                continue

            aligned512, info = _align_and_validate_face(
                rgb,
                min_face_px=72,
                min_fiqa=0.40,
                max_roll_deg=18.0,
                max_yaw_ratio=0.36,
                max_glasses_frac=0.025,
                min_ofiq_vis=0.72,
                require_single_dominant=True,
            )
            if aligned512 is None:
                reason = str(info)
                reject_counts[reason] = reject_counts.get(reason, 0) + 1
                continue

            dh = _dhash64(aligned512)
            if any(_hamming64(dh, prev) <= 6 for prev in seen_hashes):
                reject_counts["duplicate_dhash"] = reject_counts.get("duplicate_dhash", 0) + 1
                continue

            seen_hashes.append(dh)
            sample_id = f"ph_{next_id:04d}"
            next_id += 1
            out_path = ph_dir / f"{sample_id}.jpg"
            Image.fromarray(aligned512).save(out_path, format="JPEG", quality=95, subsampling=0)
            rec = {
                "id": sample_id,
                "cohort": "filipino",
                "title": cand["title"],
                "category": cand["category"],
                "page_url": cand["page_url"],
                "image_url": cand["image_url"],
                "license": cand["license"],
                "license_url": cand["license_url"],
                "author": cand["author"],
                "local_path": out_path.as_posix(),
                "sha256": _sha256_file(out_path),
                "dhash64": str(dh),
                "metrics": info,
            }
            kept.append(rec)

        if (start // batch_size) % 4 == 0 or len(kept) >= target_count:
            meta_cache.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
            print(
                f"  [Wikimedia] kept={len(kept)}/{target_count} "
                f"(scanned={min(start + batch_size, len(candidates))}/{len(candidates)}, "
                f"rejects={dict(sorted(reject_counts.items(), key=lambda kv: -kv[1])[:5])})",
                flush=True,
            )

    meta_cache.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    print(f"[Wikimedia] Final kept={len(kept)} Filipino portraits. Rejects: {reject_counts}")
    return kept


def _download_file_resumable(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 50_000_000:
        print(f"[FairFace] Using cached parquet: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"[FairFace] Downloading parquet -> {dest} ...")
    tmp = dest.with_suffix(".part")
    with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0) or 0)
        done = 0
        t0 = time.time()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total and done % (64 << 20) < (1 << 20):
                        mb = done / 1e6
                        tot_mb = total / 1e6
                        spd = mb / max(0.1, time.time() - t0)
                        print(f"  downloaded {mb:.1f}/{tot_mb:.1f} MB ({spd:.1f} MB/s)")
    tmp.replace(dest)
    print(f"[FairFace] Download complete: {dest.stat().st_size / 1e6:.1f} MB")
    return dest


def curate_fairface_sea(
    out_dir: Path,
    cache_dir: Path,
    target_count: int = 1200,
) -> list[dict]:
    """Download HuggingFaceM4/FairFace 1.25 parquet shard(s), filter race==6 (Southeast Asian),
    apply SCRFD + 512x512 FFHQ alignment + FIQA/occlusion filtering.
    """
    import pyarrow.parquet as pq

    sea_dir = out_dir / "sea"
    sea_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = out_dir / "sea_records.json"

    if meta_cache.exists():
        existing = json.loads(meta_cache.read_text(encoding="utf-8"))
        valid = [r for r in existing if Path(r["local_path"]).exists()]
        if len(valid) >= target_count:
            print(f"[FairFace] Reusing {len(valid)} already-curated SEA aligned faces.")
            return valid
        kept = valid
    else:
        kept = []

    seen_src_keys = {r["source_key"] for r in kept}
    seen_hashes = [int(r["dhash64"]) for r in kept if "dhash64" in r]

    # Fetch official parquet URLs from HuggingFace datasets-server
    resp = requests.get(HF_FAIRFACE_PARQUET_API, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    pfiles = resp.json().get("parquet_files", [])
    shards = [
        pf
        for pf in pfiles
        if pf.get("config") == "1.25"
        and pf.get("split") in ("train", "validation")
        and pf.get("filename") in ("0000.parquet", "0001.parquet")
    ]
    # Prefer train/0000.parquet (~2,700 SEA rows), then validation/0000.parquet (~1,400 SEA rows), then train/0001.parquet
    order = {("train", "0000.parquet"): 0, ("validation", "0000.parquet"): 1, ("train", "0001.parquet"): 2}
    shards.sort(key=lambda pf: order.get((pf["split"], pf["filename"]), 99))

    reject_counts: dict[str, int] = {}
    existing_sea_nums = [
        int(m.group(1))
        for r in kept
        if (m := re.search(r"sea_(\d+)", str(r.get("id", ""))))
    ]
    next_sea_id = (max(existing_sea_nums) + 1) if existing_sea_nums else 0

    for shard in shards:
        if len(kept) >= target_count:
            break
        split_name = shard["split"]
        fname = shard["filename"]
        local_pq = cache_dir / f"fairface_1.25_{split_name}_{fname}"
        _download_file_resumable(shard["url"], local_pq)

        pf = pq.ParquetFile(local_pq)
        row_offset = 0
        for rg_idx in range(pf.num_row_groups):
            if len(kept) >= target_count:
                break
            tbl = pf.read_row_group(rg_idx, columns=["image", "age", "gender", "race"])
            races = tbl["race"].to_pylist()
            ages = tbl["age"].to_pylist()
            genders = tbl["gender"].to_pylist()
            images = tbl["image"].to_pylist()

            for i, race_id in enumerate(races):
                global_idx = row_offset + i
                if len(kept) >= target_count:
                    break
                if race_id != 6:  # 6 == Southeast Asian
                    continue
                # Skip infants (age 0-2) since facial completion targets adolescents/adults
                if ages[i] == 0:
                    reject_counts["infant_age"] = reject_counts.get("infant_age", 0) + 1
                    continue
                src_key = f"fairface_1.25_{split_name}_{fname}_{global_idx}"
                if src_key in seen_src_keys:
                    continue
                img_entry = images[i]
                raw_bytes = img_entry.get("bytes") if isinstance(img_entry, dict) else None
                if not raw_bytes:
                    continue
                try:
                    rgb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8)
                except Exception:
                    reject_counts["decode_failed"] = reject_counts.get("decode_failed", 0) + 1
                    continue

                aligned512, info = _align_and_validate_face(
                    rgb,
                    min_face_px=64,
                    min_fiqa=0.40,
                    max_roll_deg=18.0,
                    max_yaw_ratio=0.36,
                    max_glasses_frac=0.025,
                    min_ofiq_vis=0.72,
                    require_single_dominant=True,
                )
                if aligned512 is None:
                    reason = str(info)
                    reject_counts[reason] = reject_counts.get(reason, 0) + 1
                    continue

                dh = _dhash64(aligned512)
                if any(_hamming64(dh, prev) <= 5 for prev in seen_hashes):
                    reject_counts["duplicate_dhash"] = reject_counts.get("duplicate_dhash", 0) + 1
                    continue

                seen_hashes.append(dh)
                seen_src_keys.add(src_key)
                sample_id = f"sea_{next_sea_id:04d}"
                next_sea_id += 1
                out_path = sea_dir / f"{sample_id}.jpg"
                Image.fromarray(aligned512).save(out_path, format="JPEG", quality=95, subsampling=0)
                kept.append(
                    {
                        "id": sample_id,
                        "cohort": "southeast_asian",
                        "source": "HuggingFaceM4/FairFace",
                        "config": "1.25",
                        "source_split": split_name,
                        "source_key": src_key,
                        "age_idx": int(ages[i]),
                        "gender_idx": int(genders[i]),
                        "local_path": out_path.as_posix(),
                        "sha256": _sha256_file(out_path),
                        "dhash64": str(dh),
                        "metrics": info,
                    }
                )
                if len(kept) % 100 == 0:
                    meta_cache.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"  [FairFace SEA] kept={len(kept)}/{target_count} "
                        f"(rejects={dict(sorted(reject_counts.items(), key=lambda kv: -kv[1])[:5])})",
                        flush=True,
                    )
            row_offset += len(races)

    meta_cache.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    print(f"[FairFace SEA] Final kept={len(kept)} SEA faces. Rejects: {reject_counts}")
    return kept


def build_splits_and_attribution(
    out_dir: Path,
    attribution_path: Path,
    filipino_records: list[dict],
    sea_records: list[dict],
) -> tuple[dict, str]:
    """Create stratified 90/10 train+cal/val split manifest and write FILIPINO_PRIOR_ATTRIBUTION.json."""
    # Final safety pass: drop any sepia/monochrome archival image (a_std < 3.0) so skin-tone prior stays true color
    clean_ph: list[dict] = []
    dropped_sepia = 0
    for r in filipino_records:
        p = Path(r["local_path"])
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if float(lab[:, :, 1].std()) < 3.0:
            dropped_sepia += 1
            continue
        clean_ph.append(r)
    if dropped_sepia:
        print(f"[Attribution] Filtered out {dropped_sepia} sepia/monochrome archival images; kept {len(clean_ph)} true-color Filipino portraits.")
    filipino_records = clean_ph

    rng = random.Random(42)

    ph_ids = [r["id"] for r in filipino_records]
    sea_ids = [r["id"] for r in sea_records]
    rng.shuffle(ph_ids)
    rng.shuffle(sea_ids)

    n_ph_val = max(1, int(round(0.10 * len(ph_ids))))
    n_sea_val = max(1, int(round(0.10 * len(sea_ids))))

    ph_val_set = set(ph_ids[:n_ph_val])
    sea_val_set = set(sea_ids[:n_sea_val])

    train_filipino = [r for r in filipino_records if r["id"] not in ph_val_set]
    val_filipino = [r for r in filipino_records if r["id"] in ph_val_set]
    train_sea = [r for r in sea_records if r["id"] not in sea_val_set]
    val_sea = [r for r in sea_records if r["id"] in sea_val_set]

    split_manifest = {
        "schema": "filipino-cohort-split-v1",
        "seed": 42,
        "alignment": "ffhq_5pt_512x512",
        "counts": {
            "filipino_total": len(filipino_records),
            "filipino_train": len(train_filipino),
            "filipino_val": len(val_filipino),
            "sea_total": len(sea_records),
            "sea_train": len(train_sea),
            "sea_val": len(val_sea),
        },
        "train_filipino": [r["local_path"] for r in train_filipino],
        "val_filipino": [r["local_path"] for r in val_filipino],
        "train_sea": [r["local_path"] for r in train_sea],
        "val_sea": [r["local_path"] for r in val_sea],
    }
    split_path = out_dir / "split_manifest.json"
    split_bytes = (json.dumps(split_manifest, indent=2) + "\n").encode("utf-8")
    split_path.write_bytes(split_bytes)
    manifest_sha256 = _sha256_bytes(split_bytes)

    # Also emit portable Kaggle-ready `manifest.json` (relative paths + explicit cohort/split/weight)
    portable_samples = []
    for cohort_label, recs, val_set, weight in (
        ("filipino", filipino_records, ph_val_set, 4.0),
        ("sea", sea_records, sea_val_set, 1.0),
    ):
        subdir = "filipino" if cohort_label == "filipino" else "sea"
        for r in recs:
            fname = Path(r["local_path"]).name
            portable_samples.append(
                {
                    "id": r["id"],
                    "path": f"{subdir}/{fname}",
                    "cohort": cohort_label,
                    "split": "val" if r["id"] in val_set else "train",
                    "weight": weight,
                    "sha256": r["sha256"],
                }
            )
    portable_manifest = {
        "schema": "filipino-cohort-manifest-v1",
        "seed": 42,
        "alignment": "ffhq_5pt_512x512",
        "split_manifest_sha256": manifest_sha256,
        "counts": split_manifest["counts"],
        "samples": portable_samples,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(portable_manifest, indent=2) + "\n", encoding="utf-8"
    )

    license_counts: dict[str, int] = {}
    for r in filipino_records:
        lic = r.get("license", "Unknown")
        license_counts[lic] = license_counts.get(lic, 0) + 1

    attribution = {
        "format": "filipino-codebook-prior-attribution-v1",
        "terms": {
            "usage": "Noncommercial academic thesis/research; retain per-file Wikimedia Commons CC/PD and FairFace CC BY 4.0 attributions.",
            "filipino_source": "Wikimedia Commons (Category traversal, open CC/PD licenses only)",
            "filipino_license_counts": dict(sorted(license_counts.items())),
            "sea_source": {
                "dataset": "FairFace (HuggingFaceM4/FairFace, config=1.25, race=Southeast Asian)",
                "license": "CC BY 4.0",
                "citation": "Karkkainen & Joo, 'FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation', WACV 2021.",
                "count": len(sea_records),
            },
            "reference_background_source": {
                "dataset": "FFHQ (thumbnails128x128 local mirror, bicubic upscaled to 512x512)",
                "license": "Creative Commons BY-NC-SA 4.0 / per-photo Flickr licenses (NVlabs/ffhq-dataset)",
            },
        },
        "split_manifest_sha256": manifest_sha256,
        "counts": split_manifest["counts"],
        "filipino_portraits": [
            {
                "id": r["id"],
                "split": "val" if r["id"] in ph_val_set else "train",
                "title": r["title"],
                "category": r["category"],
                "url": r["page_url"],
                "page_url": r["page_url"],
                "image_url": r["image_url"],
                "license": r["license"],
                "license_url": r["license_url"],
                "author": r["author"],
                "sha256": r["sha256"],
            }
            for r in filipino_records
        ],
    }
    attribution_path.parent.mkdir(parents=True, exist_ok=True)
    attribution_path.write_text(json.dumps(attribution, indent=2) + "\n", encoding="utf-8")
    print(f"[Attribution] Wrote {attribution_path} ({len(filipino_records)} Filipino portraits, {len(sea_records)} SEA)")
    return split_manifest, manifest_sha256


def _sample_clean_ffhq(ffhq_dir: Path, target_n: int, seed: int = 42) -> list[Path]:
    """Deterministically sample clean frontal FFHQ reference images passing FIQA >= 0.42."""
    cache_json = REPO_ROOT / "scratch" / "friday-benchmark" / "cache" / "ffhq_clean_1000.json"
    if seed == 42 and cache_json.exists():
        cached = [Path(p) for p in json.loads(cache_json.read_text(encoding="utf-8"))]
        if len(cached) >= target_n and all(p.exists() for p in cached[:target_n]):
            print(f"[FFHQ] Reused {target_n} pre-verified clean FFHQ paths from {cache_json}", flush=True)
            return cached[:target_n]

    all_pngs = sorted(ffhq_dir.glob("*.png"))
    if not all_pngs:
        all_pngs = sorted(ffhq_dir.rglob("*.png"))
    if len(all_pngs) < target_n:
        raise RuntimeError(f"Expected >= {target_n} FFHQ PNGs in {ffhq_dir}, found {len(all_pngs)}")
    rng = random.Random(seed)
    shuffled = list(all_pngs)
    rng.shuffle(shuffled)
    chosen: list[Path] = []
    for p in shuffled:
        if len(chosen) >= target_n:
            break
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb256 = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        fiqa = score_face_crop_fiqa(rgb256)
        if fiqa is None or float(fiqa) < 0.42:
            continue
        chosen.append(p)
    print(f"[FFHQ] Selected {len(chosen)} clean reference faces from {ffhq_dir}")
    return chosen


def _load_rgb512_tensor(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed reading image: {path}")
    if bgr.shape[0] != 512 or bgr.shape[1] != 512:
        bgr = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def _encode_histogram(
    encoder,
    quantize,
    image_paths: list[Path],
    weight: float,
    hist: np.ndarray,
    *,
    batch_size: int = 4,
    label: str = "cohort",
) -> int:
    """Run CodeFormer VQGAN encoder+quantizer on aligned 512x512 RGB images and accumulate
    weighted discrete codebook histograms into `hist` (shape (256, 512), float64).
    """
    import torch

    n = len(image_paths)
    t0 = time.time()
    done = 0
    cell_idx = np.arange(256, dtype=np.int64)

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch_paths = image_paths[start : start + batch_size]
            imgs = [_load_rgb512_tensor(p) for p in batch_paths]
            arr = np.stack(imgs, axis=0)  # (B, 512, 512, 3) uint8
            x = (
                torch.from_numpy(arr)
                .permute(0, 3, 1, 2)
                .contiguous()
                .float()
                .div_(255.0)
                .mul_(2.0)
                .sub_(1.0)
                .to(memory_format=torch.channels_last)
            )
            z = encoder(x)
            _, _, stats = quantize(z.contiguous())
            indices = stats["min_encoding_indices"].view(len(batch_paths), 256).cpu().numpy()
            for row in indices:
                hist[cell_idx, row] += float(weight)
            done += len(batch_paths)
            if done % 40 == 0 or done == n:
                elapsed = time.time() - t0
                rate = elapsed / max(1, done)
                eta = rate * (n - done)
                print(
                    f"  [Encode {label}] {done}/{n} ({elapsed:.1f}s elapsed, "
                    f"{rate:.2f} s/img, ETA {eta:.0f}s)",
                    flush=True,
                )
    return done


def _spatial_zone_name(cell: int) -> str:
    r, c = divmod(cell, 16)
    if r <= 2 or c <= 1 or c >= 14:
        return "background/hairline"
    if 3 <= r <= 5 and 3 <= c <= 12:
        return "forehead/brows"
    if 6 <= r <= 8 and (3 <= c <= 6 or 9 <= c <= 12):
        return "eyes"
    if 6 <= r <= 10 and 7 <= c <= 8:
        return "nose_bridge/tip"
    if 9 <= r <= 11 and (3 <= c <= 6 or 9 <= c <= 12):
        return "cheeks/zygoma"
    if 11 <= r <= 13 and 5 <= c <= 10:
        return "mouth/lips"
    if 12 <= r <= 15 and 3 <= c <= 12:
        return "jaw/chin"
    return "periphery"


def _encode_bank(
    encoder,
    quantize,
    image_paths: list[Path],
    *,
    batch_size: int = 4,
    label: str = "bank",
) -> tuple[np.ndarray, np.ndarray]:
    """Run CodeFormer VQGAN encoder+quantizer and return per-image (vq_indices, lq_feats).

    Returns:
      - vq_indices: (N, 256) uint16 discrete codebook indices
      - lq_feats: (N, 256, 256) float16 encoder features transposed to (N, 256_cells, 256_channels)
    """
    import torch

    n = len(image_paths)
    vq_all = np.zeros((n, 256), dtype=np.uint16)
    lq_all = np.zeros((n, 256, 256), dtype=np.float16)
    t0 = time.time()
    done = 0

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch_paths = image_paths[start : start + batch_size]
            imgs = [_load_rgb512_tensor(p) for p in batch_paths]
            arr = np.stack(imgs, axis=0)
            x = (
                torch.from_numpy(arr)
                .permute(0, 3, 1, 2)
                .contiguous()
                .float()
                .div_(255.0)
                .mul_(2.0)
                .sub_(1.0)
                .to(memory_format=torch.channels_last)
            )
            z = encoder(x)
            z_contig = z.contiguous()
            _, _, stats = quantize(z_contig)
            bs = len(batch_paths)
            indices = stats["min_encoding_indices"].view(bs, 256).cpu().numpy().astype(np.uint16)
            # (B, 256, 16, 16) -> (B, 256_cells, 256_channels)
            z_cells = z_contig.reshape(bs, 256, 256).permute(0, 2, 1).cpu().numpy().astype(np.float16)
            vq_all[start : start + bs] = indices
            lq_all[start : start + bs] = z_cells
            done += bs
            if done % 40 == 0 or done == n:
                elapsed = time.time() - t0
                rate = elapsed / max(1, done)
                eta = rate * (n - done)
                print(
                    f"  [EncodeBank {label}] {done}/{n} ({elapsed:.1f}s elapsed, "
                    f"{rate:.2f} s/img, ETA {eta:.0f}s)",
                    flush=True,
                )
    return vq_all, lq_all


def _load_gender_map(cohort_dir: Path) -> dict[str, str]:
    """Load sample id -> 'female'|'male'|'unknown' mapping from manifest.json if present."""
    manifest_p = cohort_dir / "manifest.json"
    if not manifest_p.is_file():
        return {}
    raw = json.loads(manifest_p.read_text(encoding="utf-8"))
    samples = raw.get("samples", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    out: dict[str, str] = {}
    for item in samples:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id", "")).strip()
        if not sid and item.get("path"):
            sid = Path(str(item["path"])).stem
        g = str(item.get("gender", "unknown")).strip().lower()
        if sid and g in ("female", "male"):
            out[sid] = g
    return out


def _compute_gender_balanced_weights(
    ids: list[str],
    cohorts: list[str],
    gender_map: dict[str, str],
    *,
    filipino_weight: float = 4.0,
    sea_weight: float = 1.0,
) -> np.ndarray:
    """Compute gender-balanced per-sample weights preserving 4x Filipino upweight over SEA."""
    base = np.array(
        [filipino_weight if c == "filipino" else sea_weight for c in cohorts],
        dtype=np.float64,
    )
    out = base.copy()
    for target_cohort in ("filipino", "sea"):
        f_idx = [i for i, (sid, c) in enumerate(zip(ids, cohorts)) if c == target_cohort and gender_map.get(sid) == "female"]
        m_idx = [i for i, (sid, c) in enumerate(zip(ids, cohorts)) if c == target_cohort and gender_map.get(sid) == "male"]
        if not f_idx or not m_idx:
            continue
        tot = float(base[f_idx].sum() + base[m_idx].sum())
        half = 0.5 * tot
        out[f_idx] = base[f_idx] * (half / max(1e-9, float(base[f_idx].sum())))
        out[m_idx] = base[m_idx] * (half / max(1e-9, float(base[m_idx].sum())))
    return out.astype(np.float32)


def _fit_ctx_pca_and_project(
    lq_feats: np.ndarray,
    *,
    proj_dim: int = 16,
    use_int8: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit PCA projection on central facial cells (rows 2..13, cols 2..13) and L2-normalize cell descriptors."""
    n = int(lq_feats.shape[0])
    central_cells = [r * 16 + c for r in range(2, 14) for c in range(2, 14)]
    # Subsample central cells across all bank faces for exact covariance PCA
    X = lq_feats[:, central_cells, :].reshape(-1, 256).astype(np.float32)
    ctx_mean = X.mean(axis=0).astype(np.float32)
    Xc = X - ctx_mean[None, :]
    cov = (Xc.T @ Xc) / float(max(1, Xc.shape[0]))
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    top_idx = np.argsort(eigvals)[::-1][: int(proj_dim)]
    ctx_proj = eigvecs[:, top_idx].astype(np.float32)  # (256, D)
    explained = float(eigvals[top_idx].sum() / max(1e-9, float(eigvals.sum())))
    print(f"[Prior-v2] PCA D={proj_dim} explains {explained * 100.0:.1f}% of central-face lq_feat variance", flush=True)

    # Project all (N, 256, 256) -> (N, 256, D) and L2-normalize each cell vector
    proj = np.empty((n, 256, int(proj_dim)), dtype=np.float32)
    for i in range(n):
        v = (lq_feats[i].astype(np.float32) - ctx_mean[None, :]) @ ctx_proj
        norms = np.linalg.norm(v, axis=-1, keepdims=True)
        proj[i] = v / np.maximum(norms, np.float32(1e-6))

    if use_int8:
        ctx_feat = np.rint(np.clip(proj, -1.0, 1.0) * 127.0).astype(np.int8)
    else:
        ctx_feat = proj.astype(np.float16)
    return ctx_feat, ctx_proj, ctx_mean


def compute_codebook_prior(
    split_manifest: dict,
    manifest_sha256: str,
    ffhq_dir: Path,
    r2_ckpt_path: Path,
    out_npz_path: Path,
    *,
    filipino_weight: float = 4.0,
    sea_weight: float = 1.0,
    eps: float = 2e-3,
    lam: float = 0.45,
    encode_budget_sec: float = 480.0,
    max_ffhq: int = 1000,
    num_threads: int = 12,
    batch_size: int = 4,
    proj_dim: int = 16,
    max_sea_bank: int = 240,
) -> dict:
    """Compute gender-balanced Empirical-Bayes prior + visible-context k-NN bank NPZ (<= 2.0 MiB)."""
    import torch
    from third_party.codeformer_completion.codeformer_arch import CodeFormer

    torch.set_num_threads(num_threads)
    cohort_dir = REPO_ROOT / "scratch" / "friday-benchmark" / "filipino_cohort"
    gender_map = _load_gender_map(cohort_dir)

    train_ph_paths = [Path(p) for p in split_manifest["train_filipino"] if Path(p).is_file()]
    train_sea_paths = [Path(p) for p in split_manifest["train_sea"] if Path(p).is_file()]

    # Select gender-balanced SEA subset for the k-NN bank (120F + 120M up to max_sea_bank)
    rng = random.Random(42)
    sea_f = [p for p in train_sea_paths if gender_map.get(p.stem) == "female"]
    sea_m = [p for p in train_sea_paths if gender_map.get(p.stem) == "male"]
    sea_u = [p for p in train_sea_paths if gender_map.get(p.stem) not in ("female", "male")]
    rng.shuffle(sea_f)
    rng.shuffle(sea_m)
    rng.shuffle(sea_u)
    half_sea = max_sea_bank // 2
    sea_enc_paths = sea_f[:half_sea] + sea_m[:half_sea]
    if len(sea_enc_paths) < max_sea_bank:
        rem_pool = sea_f[half_sea:] + sea_m[half_sea:] + sea_u
        sea_enc_paths.extend(rem_pool[: max(0, max_sea_bank - len(sea_enc_paths))])

    bank_paths = list(train_ph_paths) + list(sea_enc_paths)
    bank_ids = [p.stem for p in bank_paths]
    bank_cohorts = ["filipino"] * len(train_ph_paths) + ["sea"] * len(sea_enc_paths)
    bank_weights = _compute_gender_balanced_weights(
        bank_ids,
        bank_cohorts,
        gender_map,
        filipino_weight=filipino_weight,
        sea_weight=sea_weight,
    )
    n_ph_done = len(train_ph_paths)
    n_sea_done = len(sea_enc_paths)

    bank_cache = REPO_ROOT / "scratch" / "friday-benchmark" / "cache" / "knn_bank_raw_v2.npz"
    bank_sig = hashlib.sha256(",".join(bank_ids).encode("utf-8")).hexdigest()[:16]
    need_encode_bank = True
    if bank_cache.is_file():
        try:
            with np.load(bank_cache, allow_pickle=False) as bc:
                if str(bc["sig"].item()) == bank_sig and bc["vq_indices"].shape == (len(bank_paths), 256):
                    bank_vq = np.asarray(bc["vq_indices"], dtype=np.uint16)
                    bank_lq = np.asarray(bc["lq_feats"], dtype=np.float16)
                    need_encode_bank = False
                    print(f"[Prior-v2] Reused cached k-NN bank ({len(bank_paths)} faces) from {bank_cache}", flush=True)
        except Exception:
            need_encode_bank = True

    encoder = None
    quantize = None
    if need_encode_bank:
        print(f"[Prior-v2] Loading R2 checkpoint from {r2_ckpt_path} (threads={num_threads}) ...", flush=True)
        state = torch.load(r2_ckpt_path, map_location="cpu", weights_only=True)
        net = CodeFormer(
            dim_embd=512,
            codebook_size=512,
            n_head=8,
            n_layers=9,
            connect_list=["32", "64", "128"],
        )
        net.load_state_dict(state["params_ema"], strict=True)
        net.eval().requires_grad_(False)
        encoder = net.encoder.to(memory_format=torch.channels_last)
        quantize = net.quantize

        print(
            f"[Prior-v2] Encoding k-NN bank: Filipino={n_ph_done} (4x, gender-balanced), "
            f"SEA={n_sea_done} (1x, gender-balanced), total={len(bank_paths)}",
            flush=True,
        )
        bank_vq, bank_lq = _encode_bank(
            encoder, quantize, bank_paths, batch_size=batch_size, label="PH+SEA"
        )
        bank_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(bank_cache, vq_indices=bank_vq, lq_feats=bank_lq, sig=np.array(bank_sig, dtype="<U16"))

    # Build gender-balanced global H_ph from bank_vq + bank_weights
    H_ph = np.zeros((256, 512), dtype=np.float64)
    cell_idx = np.arange(256, dtype=np.int64)
    for row, w_val in zip(bank_vq, bank_weights):
        H_ph[cell_idx, row] += float(w_val)

    # Load or compute FFHQ reference histogram
    H_ffhq = np.zeros((256, 512), dtype=np.float64)
    ffhq_cache = REPO_ROOT / "scratch" / "friday-benchmark" / "cache" / "h_ffhq_cache.npz"
    if ffhq_cache.exists():
        with np.load(ffhq_cache, allow_pickle=False) as fc:
            cached_h = np.asarray(fc["H_ffhq"], dtype=np.float64)
            cached_n = int(fc["n_ffhq"])
        if cached_h.shape == (256, 512) and cached_n >= 150:
            H_ffhq = cached_h
            n_ffhq_done = cached_n
            print(f"[FFHQ] Reused precomputed FFHQ reference histogram ({n_ffhq_done} faces) from {ffhq_cache}", flush=True)
        else:
            cached_n = 0
    else:
        cached_n = 0

    if cached_n < 150:
        if encoder is None:
            state = torch.load(r2_ckpt_path, map_location="cpu", weights_only=True)
            net = CodeFormer(
                dim_embd=512, codebook_size=512, n_head=8, n_layers=9, connect_list=["32", "64", "128"]
            )
            net.load_state_dict(state["params_ema"], strict=True)
            net.eval().requires_grad_(False)
            encoder = net.encoder.to(memory_format=torch.channels_last)
            quantize = net.quantize
        ffhq_paths = _sample_clean_ffhq(ffhq_dir, min(max_ffhq, 500), seed=42)
        n_ffhq_done = _encode_histogram(
            encoder, quantize, ffhq_paths, 1.0, H_ffhq, batch_size=batch_size, label="FFHQ"
        )
        ffhq_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ffhq_cache, H_ffhq=H_ffhq, n_ffhq=np.int64(n_ffhq_done))

    # Empirical probabilities per spatial cell
    P_ph = H_ph / np.maximum(1e-12, H_ph.sum(axis=1, keepdims=True))
    P_ffhq = H_ffhq / np.maximum(1e-12, H_ffhq.sum(axis=1, keepdims=True))

    # Gender-balanced global fallback delta[256, 512]
    raw_delta = np.log((P_ph + eps) / (P_ffhq + eps))
    clipped = np.clip(raw_delta, -3.0, 3.0)
    centered = clipped - clipped.mean(axis=1, keepdims=True)
    delta = np.clip(centered, -3.0, 3.0).astype(np.float32)

    assert delta.shape == (256, 512) and delta.dtype == np.float32
    assert np.isfinite(delta).all() and float(np.abs(delta).max()) <= 3.0 + 1e-6

    # Fit PCA context descriptors (N, 256, D) and pack compressed NPZ strictly <= 2.0 MiB
    ctx_feat, ctx_proj, ctx_mean = _fit_ctx_pca_and_project(bank_lq, proj_dim=proj_dim, use_int8=True)
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        delta=delta,
        lam=np.float32(lam),
        p_ffhq=P_ffhq.astype(np.float16),
        vq_indices=bank_vq.astype(np.uint16),
        ctx_feat=ctx_feat,
        ctx_proj=ctx_proj.astype(np.float32),
        ctx_mean=ctx_mean.astype(np.float32),
        sample_weights=bank_weights.astype(np.float32),
        eps=np.float32(eps),
        n_filipino=np.int64(n_ph_done),
        n_sea=np.int64(n_sea_done),
        n_ffhq=np.int64(n_ffhq_done),
        sha256_manifest=np.array(manifest_sha256, dtype="<U64"),
    )
    npz_bytes = int(out_npz_path.stat().st_size)
    if npz_bytes > 2 * 1024 * 1024:
        # Fallback to D=12 if int8 D=16 exceeds 2.0 MiB
        ctx_feat, ctx_proj, ctx_mean = _fit_ctx_pca_and_project(bank_lq, proj_dim=12, use_int8=True)
        np.savez_compressed(
            out_npz_path,
            delta=delta,
            lam=np.float32(lam),
            p_ffhq=P_ffhq.astype(np.float16),
            vq_indices=bank_vq.astype(np.uint16),
            ctx_feat=ctx_feat,
            ctx_proj=ctx_proj.astype(np.float32),
            ctx_mean=ctx_mean.astype(np.float32),
            sample_weights=bank_weights.astype(np.float32),
            eps=np.float32(eps),
            n_filipino=np.int64(n_ph_done),
            n_sea=np.int64(n_sea_done),
            n_ffhq=np.int64(n_ffhq_done),
            sha256_manifest=np.array(manifest_sha256, dtype="<U64"),
        )
        npz_bytes = int(out_npz_path.stat().st_size)
    assert npz_bytes <= 2 * 1024 * 1024, f"Prior NPZ exceeds 2.0 MiB cap: {npz_bytes} bytes"

    # Diagnostic KL divergence per spatial cell
    P_ph_s = (P_ph + eps) / (1.0 + 512.0 * eps)
    P_ffhq_s = (P_ffhq + eps) / (1.0 + 512.0 * eps)
    kl_per_cell = np.sum(P_ph_s * np.log(P_ph_s / P_ffhq_s), axis=1)

    zone_kls: dict[str, list[float]] = {}
    for cell_i in range(256):
        z = _spatial_zone_name(cell_i)
        zone_kls.setdefault(z, []).append(float(kl_per_cell[cell_i]))
    zone_summary = {z: round(float(np.mean(vals)), 5) for z, vals in sorted(zone_kls.items(), key=lambda kv: -float(np.mean(kv[1])))}

    top_cells = np.argsort(kl_per_cell)[::-1][:12]
    top_cell_info = [
        {
            "cell": int(c),
            "row": int(c // 16),
            "col": int(c % 16),
            "zone": _spatial_zone_name(int(c)),
            "kl": round(float(kl_per_cell[c]), 5),
            "delta_std": round(float(delta[c].std()), 4),
            "delta_max": round(float(delta[c].max()), 4),
        }
        for c in top_cells
    ]

    # Verify clean load with np.load(..., allow_pickle=False) AND completion_runtime._load_codebook_prior
    with np.load(out_npz_path, allow_pickle=False) as loaded:
        req = {"delta", "lam", "p_ffhq", "vq_indices", "ctx_feat", "ctx_proj", "ctx_mean", "sample_weights"}
        assert set(loaded.files) >= req, f"Missing keys: {req - set(loaded.files)}"
        d_chk = loaded["delta"]
        assert d_chk.shape == (256, 512) and d_chk.dtype == np.float32 and np.isfinite(d_chk).all()
    rt_loaded = _load_codebook_prior(out_npz_path)
    assert rt_loaded is not None, "completion_runtime._load_codebook_prior rejected generated NPZ!"
    rt_delta, rt_lam = rt_loaded
    assert rt_delta.shape == (256, 512) and abs(rt_lam - lam) < 1e-5

    f_ph_cnt = sum(1 for sid, c in zip(bank_ids, bank_cohorts) if c == "filipino" and gender_map.get(sid) == "female")
    m_ph_cnt = sum(1 for sid, c in zip(bank_ids, bank_cohorts) if c == "filipino" and gender_map.get(sid) == "male")
    f_sea_cnt = sum(1 for sid, c in zip(bank_ids, bank_cohorts) if c == "sea" and gender_map.get(sid) == "female")
    m_sea_cnt = sum(1 for sid, c in zip(bank_ids, bank_cohorts) if c == "sea" and gender_map.get(sid) == "male")

    stats = {
        "schema": "filipino-knn-codebook-prior-v2",
        "npz_path": out_npz_path.as_posix(),
        "npz_bytes": npz_bytes,
        "npz_mib": round(npz_bytes / (1024 * 1024), 4),
        "npz_sha256": _sha256_file(out_npz_path),
        "bank_size": int(len(bank_paths)),
        "ctx_feat_shape": list(ctx_feat.shape),
        "ctx_feat_dtype": str(ctx_feat.dtype),
        "n_filipino_encoded": int(n_ph_done),
        "n_sea_encoded": int(n_sea_done),
        "n_ffhq_encoded": int(n_ffhq_done),
        "gender_counts": {
            "filipino_female": f_ph_cnt,
            "filipino_male": m_ph_cnt,
            "sea_female": f_sea_cnt,
            "sea_male": m_sea_cnt,
        },
        "filipino_weight": float(filipino_weight),
        "sea_weight": float(sea_weight),
        "effective_filipino_share": round(
            float(bank_weights[:n_ph_done].sum() / max(1e-6, float(bank_weights.sum()))),
            4,
        ),
        "eps": float(eps),
        "lam": float(lam),
        "delta_min": round(float(delta.min()), 4),
        "delta_max": round(float(delta.max()), 4),
        "delta_std": round(float(delta.std()), 4),
        "max_abs_cell_mean": round(float(np.abs(delta.mean(axis=1)).max()), 6),
        "mean_kl_all_cells": round(float(kl_per_cell.mean()), 5),
        "zone_mean_kl": zone_summary,
        "top_12_kl_cells": top_cell_info,
        "runtime_loader_verified": True,
    }
    scratch_stats = REPO_ROOT / "scratch" / "friday-benchmark" / "filipino_codebook_prior_v1_stats.json"
    scratch_stats.parent.mkdir(parents=True, exist_ok=True)
    scratch_stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print("\n=== Visible-Context k-NN Empirical-Bayes Filipino Prior v2 Summary ===")
    print(f"  NPZ: {out_npz_path} ({stats['npz_mib']} MiB / {npz_bytes} B, sha256={stats['npz_sha256'][:16]}...)")
    print(f"  Bank: N={len(bank_paths)} (PH={n_ph_done} [{f_ph_cnt}F/{m_ph_cnt}M], SEA={n_sea_done} [{f_sea_cnt}F/{m_sea_cnt}M]), ctx_feat={ctx_feat.shape} {ctx_feat.dtype}")
    print(f"  Global fallback delta: range=[{stats['delta_min']}, {stats['delta_max']}], std={stats['delta_std']}")
    print("  allow_pickle=False & completion_runtime._load_codebook_prior(): PASS")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate Filipino+SEA face bank & build codebook prior NPZ.")
    ap.add_argument("--stage", choices=("curate", "compute", "all"), default="all")
    ap.add_argument("--cohort-dir", type=Path, default=REPO_ROOT / "scratch/friday-benchmark/filipino_cohort")
    ap.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "scratch/friday-benchmark/cache")
    ap.add_argument("--ffhq-dir", type=Path, default=REPO_ROOT / "dataset/thumbnails128x128")
    ap.add_argument(
        "--r2-ckpt",
        type=Path,
        default=REPO_ROOT / "integrated_app/models/completion/codeformer_completion_r2.pth",
    )
    ap.add_argument(
        "--out-npz",
        type=Path,
        default=REPO_ROOT / "integrated_app/models/completion/filipino_codebook_prior_v1.npz",
    )
    ap.add_argument(
        "--attribution-json",
        type=Path,
        default=REPO_ROOT / "integrated_app/third_party/codeformer_completion/FILIPINO_PRIOR_ATTRIBUTION.json",
    )
    ap.add_argument("--target-filipino", type=int, default=280)
    ap.add_argument("--target-sea", type=int, default=1200)
    ap.add_argument("--encode-budget-sec", type=float, default=480.0)
    ap.add_argument("--max-ffhq", type=int, default=1000)
    ap.add_argument("--filipino-weight", type=float, default=4.0)
    ap.add_argument("--sea-weight", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    args.cohort_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("curate", "all"):
        ph_records = curate_filipino_wikimedia(args.cohort_dir, target_count=args.target_filipino)
        sea_records = curate_fairface_sea(args.cohort_dir, args.cache_dir, target_count=args.target_sea)
        split_manifest, manifest_sha256 = build_splits_and_attribution(
            args.cohort_dir, args.attribution_json, ph_records, sea_records
        )
    else:
        split_path = args.cohort_dir / "split_manifest.json"
        if not split_path.exists():
            raise RuntimeError(f"Missing {split_path}; run --stage curate first.")
        raw = split_path.read_bytes()
        split_manifest = json.loads(raw.decode("utf-8"))
        manifest_sha256 = _sha256_bytes(raw)

    if args.stage in ("compute", "all"):
        compute_codebook_prior(
            split_manifest,
            manifest_sha256,
            args.ffhq_dir,
            args.r2_ckpt,
            args.out_npz,
            filipino_weight=args.filipino_weight,
            sea_weight=args.sea_weight,
            eps=args.eps,
            lam=args.lam,
            encode_budget_sec=args.encode_budget_sec,
            max_ffhq=args.max_ffhq,
            num_threads=args.threads,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
