#!/usr/bin/env python3
"""Curate zero-leakage V3.1 training pack for Covering Detector V3.1 (ResUNetV2-w24).

Builds under scratch/emp-upgrade-v5/kaggle_stage/forensic-dgp-detector-v31-train/:
  - v3_train.zip             (133 split=='train' records + internal_val_split.json [18 group-disjoint])
  - v31_hard_negatives.zip   (1,200 BiSeNet+OFIQ clean-face-verified real hard negatives: 1,050 train / 150 val_internal)
  - v2_prod_init.pth         (copy of prod covering_detector_segmenter_v1.pth, SHA-256 verified)

Enforces strict zero overlap against ALL 249+ forbidden evaluation assets:
  - dataset/detector_supported_review_v3 validation (25) & test (7) + source_sha256/image_sha256/group
  - test_images/review files/*.zip (20 zips, all image members)
  - test_images/internet_samples/covering/* (29 incl. control_01..04)
  - test_images/internet_samples/restoration/* (36)
  - scratch/cctv-browser-eval/outputs/masked_0{3,4,5}_restoration.zip (3 zips, all image members)
  - filipino_cohort val (128 images)
  - v3_train (133 images, dedup-only against mined hard negatives)

Rejection rule: file_sha256 OR rgb256_sha256 OR group OR hamming(dHash, forbidden_dHash) <= 4.
Fail-closed post-zip re-verification writes scratch/emp-upgrade-v5/kaggle_detector_v3/leakage_audit_v31.json.

Usage:
  venv\\Scripts\\python.exe -B scripts\\curate_v31_training_pack.py
  venv\\Scripts\\python.exe -B scripts\\curate_v31_training_pack.py --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
IMPL_PARENT = REPO_ROOT / "integrated_app"
if str(IMPL_PARENT) not in sys.path:
    sys.path.insert(0, str(IMPL_PARENT))

SEED = 2026031
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

PROD_V2_PATH = REPO_ROOT / "integrated_app" / "models" / "completion" / "covering_detector_segmenter_v1.pth"
EXPECTED_V2_FILE_SHA = "8e825e22f94ef54f1e8b9aabb25d1a2dbf7b8cae0e870c0398f07f3d689d1e5a"
EXPECTED_V2_LOGICAL_SHA = "ca9d6dbb5136683c342560ecac29037cb631f073b92c4e2660980fc441be408a"

V3_DIR = REPO_ROOT / "dataset" / "detector_supported_review_v3"
COHORT_ZIP = REPO_ROOT / "scratch" / "kaggle-r3-ph-bundle" / "filipino_cohort.zip"
FFHQ_DIR = REPO_ROOT / "dataset" / "thumbnails128x128"
ASIAN_DIR = REPO_ROOT / "dataset" / "asian_faces"
SURVFACE_ZIP = REPO_ROOT / "dataset" / "cctv_survface_raw" / "QMUL-SurvFace-v1.zip"
CHOKEPOINT_DIR = REPO_ROOT / "dataset" / "cctv_chokepoint_raw_v1"

REVIEW_ZIPS_DIR = REPO_ROOT / "test_images" / "review files"
COVERING_SAMPLES_DIR = REPO_ROOT / "test_images" / "internet_samples" / "covering"
RESTORATION_SAMPLES_DIR = REPO_ROOT / "test_images" / "internet_samples" / "restoration"
MASKED_OUT_DIR = REPO_ROOT / "scratch" / "cctv-browser-eval" / "outputs"

STAGE_DIR = REPO_ROOT / "scratch" / "emp-upgrade-v5" / "kaggle_stage" / "forensic-dgp-detector-v31-train"
AUDIT_JSON = REPO_ROOT / "scratch" / "emp-upgrade-v5" / "kaggle_detector_v3" / "leakage_audit_v31.json"
QA_DIR = REPO_ROOT / "scratch" / "emp-upgrade-v5" / "kaggle_detector_v31" / "qa_sheets"

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_EYE_INNER_MASK: Optional[np.ndarray] = None


def _get_inner_face_mask() -> np.ndarray:
    global _EYE_INNER_MASK
    if _EYE_INNER_MASK is None:
        yy, xx = np.mgrid[:256, :256]
        _EYE_INNER_MASK = (((xx - 128.0) / 68.0) ** 2 + ((yy - 134.0) / 84.0) ** 2) <= 1.0
    return _EYE_INNER_MASK


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def logical_state_sha256(params: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(params.items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(str(value.dtype).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def compute_rgb256_and_dhash(img: Image.Image) -> Tuple[np.ndarray, str, int]:
    rgb256 = np.asarray(img.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.uint8)
    rgb256_sha = sha256_bytes(rgb256.tobytes())
    gray = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    diff = (gray[:, 1:] > gray[:, :-1]).reshape(-1)
    bits = 0
    for b in diff:
        bits = (bits << 1) | int(b)
    return rgb256, rgb256_sha, bits


def min_dhash_dist(h: int, bank_arr: np.ndarray) -> int:
    if bank_arr.size == 0:
        return 64
    xor_vals = np.bitwise_xor(bank_arr, np.uint64(h))
    raw_bytes = xor_vals.view(np.uint8).reshape(-1, 8)
    dists = _POPCOUNT_LUT[raw_bytes].sum(axis=1)
    return int(dists.min())


def _safe_under_dir(base_dir: Path, raw_rel: Any) -> Optional[Path]:
    if not raw_rel or not isinstance(raw_rel, str):
        return None
    base_res = base_dir.resolve()
    cand = (base_res / raw_rel).resolve()
    if not cand.is_relative_to(base_res):
        raise RuntimeError(f"Manifest path escapes root {base_res}: {raw_rel!r}")
    return cand


def _jpeg_q95_bytes(rgb256: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(rgb256, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
    )
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def _valid_png_bytes(valid01: np.ndarray) -> bytes:
    im = Image.fromarray((valid01.astype(np.uint8) > 0).astype(np.uint8) * 255, mode="L")
    bio = io.BytesIO()
    im.save(bio, format="PNG", bits=1, optimize=True)
    return bio.getvalue()


_IMAGE_DECODE_ERRORS = (OSError, ValueError, Image.UnidentifiedImageError, Image.DecompressionBombError)
MAX_XML_BYTES = 16 * 1024 * 1024


def _parse_xml_safe(xml_bytes: bytes) -> ET.Element:
    """Parse archive XML safely: bound byte size and reject DTD/ENTITY/external-entity at expat parser level."""
    if not isinstance(xml_bytes, (bytes, bytearray)) or len(xml_bytes) > MAX_XML_BYTES:
        raise ValueError(f"XML payload missing or exceeds {MAX_XML_BYTES} byte limit.")
    try:
        import defusedxml.ElementTree as SafeET  # type: ignore
        return SafeET.fromstring(xml_bytes)
    except ImportError:
        pass
    import xml.parsers.expat as expat

    def _forbid(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("Refusing XML payload containing DTD, ENTITY, or external entity declarations.")

    checker = expat.ParserCreate()
    checker.StartDoctypeDeclHandler = _forbid
    checker.EntityDeclHandler = _forbid
    checker.UnparsedEntityDeclHandler = _forbid
    checker.NotationDeclHandler = _forbid
    checker.ExternalEntityRefHandler = _forbid
    checker.Parse(bytes(xml_bytes), True)
    return ET.fromstring(bytes(xml_bytes))


class ForbiddenRegistry:
    """Exact SHA-256, decoded RGB256 SHA-256, group, and 64-bit dHash registry."""

    def __init__(self) -> None:
        self.file_shas: Set[str] = set()
        self.rgb256_shas: Set[str] = set()
        self.source_shas: Set[str] = set()
        self.groups: Set[str] = set()
        self.dhashes: List[int] = []
        self._dhash_arr: Optional[np.ndarray] = None
        self.source_counts: Dict[str, int] = {}

    def _add_image_bytes(self, raw: bytes, extra_sha: Optional[str] = None) -> bool:
        self.file_shas.add(sha256_bytes(raw))
        if extra_sha:
            self.file_shas.add(str(extra_sha))
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im_rgb = im.convert("RGB")
        except _IMAGE_DECODE_ERRORS as exc:
            raise RuntimeError(f"Failed decoding forbidden eval image bytes: {exc}") from exc
        _, rsha, dh = compute_rgb256_and_dhash(im_rgb)
        self.rgb256_shas.add(rsha)
        self.dhashes.append(dh)
        self._dhash_arr = None
        return True

    def finalize(self) -> None:
        self._dhash_arr = np.array(sorted(set(self.dhashes)), dtype=np.uint64)

    def check_hit(
        self,
        *,
        file_sha: str,
        rgb256_sha: str,
        dhash: int,
        group: Optional[str] = None,
        source_sha: Optional[str] = None,
        dhash_thr: int = 4,
    ) -> Optional[str]:
        if file_sha in self.file_shas:
            return "file_sha256"
        if rgb256_sha in self.rgb256_shas:
            return "rgb256_sha256"
        if source_sha and source_sha in self.source_shas:
            return "source_sha256"
        if group and group in self.groups:
            return "group"
        if self._dhash_arr is None:
            self.finalize()
        assert self._dhash_arr is not None
        dist = min_dhash_dist(dhash, self._dhash_arr)
        if dist <= dhash_thr:
            return f"dhash_dist_{dist}"
        return None


def build_forbidden_registry() -> Tuple[ForbiddenRegistry, Set[str], Set[str]]:
    """Build forbidden eval registry + v3_train dedup hashes (file_sha, rgb256_sha)."""
    reg = ForbiddenRegistry()
    v3_train_file_shas: Set[str] = set()
    v3_train_rgb_shas: Set[str] = set()

    # 1. v3 validation (25) & test (7)
    m = json.loads((V3_DIR / "manifest.json").read_text(encoding="utf-8"))
    cnt_vt = 0
    for rec in m["supported_records"]:
        ip = _safe_under_dir(V3_DIR, rec.get("image"))
        if ip is None or not ip.is_file():
            continue
        raw = ip.read_bytes()
        if rec.get("split") == "train":
            v3_train_file_shas.add(sha256_bytes(raw))
            if rec.get("image_sha256"):
                v3_train_file_shas.add(str(rec["image_sha256"]))
            with Image.open(io.BytesIO(raw)) as im:
                _, rsha, _ = compute_rgb256_and_dhash(im)
            v3_train_rgb_shas.add(rsha)
        else:
            reg._add_image_bytes(raw, extra_sha=rec.get("image_sha256"))
            if rec.get("source_sha256"):
                reg.source_shas.add(str(rec["source_sha256"]))
            if rec.get("group"):
                reg.groups.add(str(rec["group"]))
            cnt_vt += 1
    reg.source_counts["v3_val_test"] = cnt_vt

    # 2. test_images/review files/*.zip (20 zips, all image members)
    cnt_rev = 0
    for zp in sorted(REVIEW_ZIPS_DIR.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if Path(name).suffix.lower() in IMG_EXTS:
                    reg._add_image_bytes(zf.read(name))
                    cnt_rev += 1
    reg.source_counts["review_zip_members"] = cnt_rev

    # 3. test_images/internet_samples/covering/* (29 incl. control_01..04)
    cnt_cov = 0
    for p in sorted(COVERING_SAMPLES_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            reg._add_image_bytes(p.read_bytes())
            cnt_cov += 1
    reg.source_counts["internet_covering"] = cnt_cov

    # 4. test_images/internet_samples/restoration/* (36)
    cnt_res = 0
    for p in sorted(RESTORATION_SAMPLES_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            reg._add_image_bytes(p.read_bytes())
            cnt_res += 1
    reg.source_counts["internet_restoration"] = cnt_res

    # 5. scratch/cctv-browser-eval/outputs/masked_0{3,4,5}_restoration.zip
    cnt_msk = 0
    for case in ("masked_03", "masked_04", "masked_05"):
        zp = MASKED_OUT_DIR / f"{case}_restoration.zip"
        if not zp.is_file():
            raise RuntimeError(f"Missing required forbidden zip: {zp}")
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if Path(name).suffix.lower() in IMG_EXTS:
                    reg._add_image_bytes(zf.read(name))
                    cnt_msk += 1
    reg.source_counts["masked_03_04_05_zip_members"] = cnt_msk

    # 6. filipino_cohort val (128 images)
    cnt_coh_val = 0
    with zipfile.ZipFile(COHORT_ZIP) as zf:
        cm = json.loads(zf.read("manifest.json").decode("utf-8"))
        for s in cm["samples"]:
            if s.get("split") in ("val", "validation"):
                reg._add_image_bytes(zf.read(s["path"].replace("\\", "/")))
                cnt_coh_val += 1
    reg.source_counts["cohort_val"] = cnt_coh_val

    reg.finalize()
    return reg, v3_train_file_shas, v3_train_rgb_shas


def _build_v3_train_zip_and_internal_val(reg: ForbiddenRegistry) -> Dict[str, Any]:
    raw = json.loads((V3_DIR / "manifest.json").read_text(encoding="utf-8"))
    all_recs = raw["supported_records"]
    train_recs = [r for r in all_recs if r.get("split") == "train"]
    val_recs = [r for r in all_recs if r.get("split") in ("val", "validation")]
    test_recs = [r for r in all_recs if r.get("split") == "test"]
    other_recs = [r for r in all_recs if r.get("split") not in ("train", "val", "validation", "test")]
    if other_recs:
        raise RuntimeError(f"Unexpected v3 splits: {[r.get('split') for r in other_recs]}")

    # Select 18 group-disjoint singleton internal real-val records (12 covered stratified by size, 6 uncovered).
    # Keep the 2 strong_lens_reflection records strictly in train so real glare supervision runs all 40 epochs.
    group_counts = Counter(r.get("group") for r in train_recs)
    cov_singletons: List[Tuple[int, str]] = []
    uncov_singletons: List[str] = []
    for r in train_recs:
        if group_counts[r.get("group")] != 1:
            continue
        if r.get("glare_stratum") == "strong_lens_reflection":
            continue
        img_rel = str(r["image"]).replace("\\", "/")
        if r.get("kind") == "covered":
            mp = _safe_under_dir(V3_DIR, r["mask"])
            vp = _safe_under_dir(V3_DIR, r.get("valid")) if r.get("valid") else None
            assert mp is not None
            with Image.open(mp) as im:
                m_arr = np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127
            if vp is not None and vp.is_file():
                with Image.open(vp) as im:
                    v_arr = np.asarray(im.convert("L").resize((256, 256), Image.NEAREST)) > 127
            else:
                v_arr = np.ones((256, 256), dtype=bool)
            cov_singletons.append((int((m_arr & v_arr).sum()), img_rel))
        else:
            uncov_singletons.append(img_rel)

    cov_singletons.sort(key=lambda x: (x[0], x[1]))
    uncov_singletons.sort()
    rng = np.random.default_rng(SEED)

    # 3 tertiles x 4 covered = 12
    n_cov = len(cov_singletons)
    t1, t2 = n_cov // 3, (2 * n_cov) // 3
    selected_cov: List[str] = []
    for bucket in (cov_singletons[:t1], cov_singletons[t1:t2], cov_singletons[t2:]):
        if len(bucket) < 4:
            raise RuntimeError(f"Insufficient covered singleton bucket size: {len(bucket)}")
        picks = rng.choice(len(bucket), size=4, replace=False)
        for pi in sorted(picks.tolist()):
            selected_cov.append(bucket[pi][1])

    picks_u = rng.choice(len(uncov_singletons), size=6, replace=False)
    selected_uncov = [uncov_singletons[pi] for pi in sorted(picks_u.tolist())]
    val_internal_images = sorted(selected_cov + selected_uncov)
    assert len(val_internal_images) == 18

    internal_val_meta = {
        "seed": SEED,
        "count": len(val_internal_images),
        "covered_count": len(selected_cov),
        "uncovered_count": len(selected_uncov),
        "strategy": "group-disjoint singleton v3_train (3-tertile mask-size stratified covered + random uncovered; excludes 2 strong_lens_reflection glare rows so real glare stays in train)",
        "val_internal_images": val_internal_images,
        "val_internal_covered": sorted(selected_cov),
        "val_internal_uncovered": sorted(selected_uncov),
    }

    keep_fields = (
        "image", "mask", "valid", "image_sha256", "mask_sha256", "valid_sha256",
        "source_sha256", "group", "split", "kind", "audit_stratum", "glare_stratum",
        "data_origin", "reviewed", "annotation_quality",
    )

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    v3_zip = STAGE_DIR / "v3_train.zip"
    sanitized_recs = []
    copied_files = 0
    with zipfile.ZipFile(v3_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        written: Set[str] = set()
        for r in train_recs:
            ip = _safe_under_dir(V3_DIR, r["image"])
            mp = _safe_under_dir(V3_DIR, r["mask"])
            vp = _safe_under_dir(V3_DIR, r.get("valid")) if r.get("valid") else None
            for p in (ip, mp, vp):
                if p is not None and not p.is_file():
                    raise FileNotFoundError(f"Missing v3 train file: {p}")
            assert ip is not None and mp is not None
            raw_img = ip.read_bytes()
            with Image.open(io.BytesIO(raw_img)) as im:
                _, rsha, dh = compute_rgb256_and_dhash(im)
            # Check exact SHA / rgb256_sha / source_sha / group against forbidden val/test
            fsha = sha256_bytes(raw_img)
            if (
                fsha in reg.file_shas
                or rsha in reg.rgb256_shas
                or (r.get("source_sha256") and str(r["source_sha256"]) in reg.source_shas)
                or (r.get("group") and str(r["group"]) in reg.groups)
            ):
                raise RuntimeError(f"ZERO-LEAKAGE VIOLATION in v3_train: {r['image']}")
            # Log dHash proximity for audit (do NOT drop genuine reviewed train rows if near-duplicate threshold flags, fail-closed on <=2!)
            d_min = min_dhash_dist(dh, reg._dhash_arr if reg._dhash_arr is not None else np.array([], dtype=np.uint64))
            if d_min <= 4:
                raise RuntimeError(f"ZERO-LEAKAGE dHash VIOLATION (dist={d_min}) in v3_train: {r['image']}")

            for field, p in (("image", ip), ("mask", mp), ("valid", vp)):
                if p is None:
                    continue
                rel = str(r[field]).replace("\\", "/")
                if rel not in written:
                    zf.write(p, arcname=rel)
                    written.add(rel)
                    copied_files += 1
            sanitized_recs.append({k: r[k] for k in keep_fields if k in r})

        manifest_out = {
            "format": "detector-supported-review-v31-train-only",
            "zero_leakage_verified": True,
            "train_count": len(sanitized_recs),
            "internal_val_count": len(val_internal_images),
            "covered_count": sum(1 for r in sanitized_recs if r.get("kind") == "covered"),
            "uncovered_count": sum(1 for r in sanitized_recs if r.get("kind") != "covered"),
            "excluded_validation_count": len(val_recs),
            "excluded_test_count": len(test_recs),
            "supported_records": sanitized_recs,
        }
        zf.writestr("manifest.json", json.dumps(manifest_out, indent=2, allow_nan=False))
        zf.writestr("internal_val_split.json", json.dumps(internal_val_meta, indent=2, allow_nan=False))

    return {
        "zip_path": str(v3_zip),
        "zip_bytes": int(v3_zip.stat().st_size),
        "zip_sha256": sha256_file(v3_zip),
        "train_records": len(sanitized_recs),
        "covered": manifest_out["covered_count"],
        "uncovered": manifest_out["uncovered_count"],
        "copied_files": copied_files,
        "excluded_validation": len(val_recs),
        "excluded_test": len(test_recs),
        "internal_val_split": internal_val_meta,
    }


def _copy_and_verify_v2_init() -> Dict[str, Any]:
    if not PROD_V2_PATH.is_file():
        raise FileNotFoundError(f"Missing prod V2 init checkpoint: {PROD_V2_PATH}")
    dst = STAGE_DIR / "v2_prod_init.pth"
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROD_V2_PATH, dst)
    fsha = sha256_file(dst)
    if fsha != EXPECTED_V2_FILE_SHA:
        raise RuntimeError(f"Prod V2 file SHA mismatch: got {fsha}, expected {EXPECTED_V2_FILE_SHA}")
    data = torch.load(dst, map_location="cpu", weights_only=True)
    lsha = logical_state_sha256(data["segmenter"])
    if lsha != EXPECTED_V2_LOGICAL_SHA:
        raise RuntimeError(f"Prod V2 logical_state_sha256 mismatch: got {lsha}, expected {EXPECTED_V2_LOGICAL_SHA}")
    return {
        "path": str(dst),
        "bytes": int(dst.stat().st_size),
        "file_sha256": fsha,
        "logical_state_sha256": lsha,
        "width": int(data["width"]),
        "tensor_count": len(data["segmenter"]),
    }


def _image_pixel_features(rgb: np.ndarray) -> Dict[str, float]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    h, w = L.shape
    l_mean = float(L.mean())
    l_left = float(L[:, : w // 2].mean())
    l_right = float(L[:, w // 2 :].mean())
    p10, p90 = np.percentile(L, [10.0, 90.0])
    # Chin/jaw texture proxy for beard detection
    y0, y1 = int(h * 0.62), int(h * 0.90)
    x0, x1 = int(w * 0.25), int(w * 0.75)
    chin = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    chin_lap = float(cv2.Laplacian(chin, cv2.CV_32F).var())
    chin_l = float(L[y0:y1, x0:x1].mean())
    cheek_l = float(L[int(h * 0.42) : int(h * 0.60), int(w * 0.28) : int(w * 0.72)].mean())
    # Eye-region contrast proxy (dark makeup/smoky eye/glasses rims)
    eye = cv2.cvtColor(rgb[int(h * 0.32) : int(h * 0.50), int(w * 0.22) : int(w * 0.78)], cv2.COLOR_RGB2GRAY).astype(np.float32)
    eye_lap = float(cv2.Laplacian(eye, cv2.CV_32F).var())
    return {
        "l_mean": l_mean,
        "l_asym": abs(l_left - l_right),
        "l_spread": float(p90 - p10),
        "chin_lap": chin_lap,
        "beard_drop": cheek_l - chin_l,
        "chin_l": chin_l,
        "eye_lap": eye_lap,
    }


def _verify_clean_face_onnx(
    rgb256: np.ndarray,
    valid01: np.ndarray,
    ac_mod: Any,
    *,
    cctv_or_shadow_mode: bool,
) -> Optional[Dict[str, Any]]:
    res = ac_mod._run_onnx_models(rgb256)
    if res is None:
        return None
    bprob, px = res
    if not (np.isfinite(bprob).all() and np.isfinite(px).all()):
        return None
    obs = valid01 > 0
    seg = np.argmax(bprob, axis=0)
    bface = (seg == 1) & obs
    bface_px = int(bface.sum())
    eyes_mask = np.isin(seg, (4, 5)) & obs
    nose_mask = (seg == 10) & obs
    lips_mask = np.isin(seg, (11, 12, 13)) & obs
    eyes_px = int(eyes_mask.sum())
    nose_px = int(nose_mask.sum())
    lips_px = int(lips_mask.sum())
    inner_m = _get_inner_face_mask() & obs
    px_inner = float(px[inner_m].mean()) if inner_m.any() else 0.0

    lab = cv2.cvtColor(rgb256, cv2.COLOR_RGB2LAB).astype(np.float32)
    ycrcb = cv2.cvtColor(rgb256, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    skin = ac_mod._skin_mask(lab, ycrcb)
    l_ref, a_ref, b_ref = ac_mod._reference_skin_lab(lab, skin, obs, inner_m, bface=bface, seg=seg, px=px)
    skin = ac_mod._skin_mask(lab, ycrcb, ref_skin_lab=(l_ref, a_ref, b_ref))

    both_eyes_vis = (
        int(((seg == 4) & obs).sum()) >= 25 and float(px[(seg == 4) & obs].mean()) >= 0.55
        and int(((seg == 5) & obs).sum()) >= 25 and float(px[(seg == 5) & obs].mean()) >= 0.55
    )
    _, onnx_opaque_eye, _, _ = ac_mod._detect_onnx_eyewear(
        bprob, seg, px, bface, obs, skin,
        both_eyes_visible=both_eyes_vis, lab=lab, l_ref=l_ref, a_ref=a_ref, b_ref=b_ref,
    )
    if onnx_opaque_eye.any():
        return None

    seg6_mask = (seg == 6) & obs
    seg6_px = int(seg6_mask.sum())
    is_clear_glasses = False
    glare_in_clear = 0
    if seg6_px >= 200:
        is_clear_glasses, _ = ac_mod._classify_clear_glasses_lenses(
            seg6_mask, bprob, px, skin, lab, l_ref=l_ref, a_ref=a_ref, b_ref=b_ref,
        )
        g_core = cv2.erode(seg6_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
        if g_core.any():
            chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
            glare_px = (
                (lab[..., 0] >= max(215.0, l_ref + 50.0))
                & (chroma < 18.0)
                & ((bprob[4] + bprob[5]) < 0.20)
            ) & g_core
            glare_in_clear = int(glare_px.sum())

    eyes_visible = eyes_px >= 60 and float(px[eyes_mask].mean()) >= 0.55
    nose_visible = nose_px >= 250 and float(px[nose_mask].mean()) >= 0.45
    lips_visible = lips_px >= 140 and float(px[lips_mask].mean()) >= 0.45

    if cctv_or_shadow_mode:
        ok = (
            bface_px >= 4000
            and px_inner >= 0.40
            and (nose_px >= 150 or eyes_px >= 40)
            and lips_px >= 80
        )
    else:
        eye_ok = eyes_visible or (seg6_px >= 200 and is_clear_glasses and glare_in_clear <= 10)
        ok = bface_px >= 8000 and nose_visible and lips_visible and eye_ok
    if not ok:
        return None
    return {
        "bface_px": bface_px,
        "px_inner": round(px_inner, 4),
        "eyes_px": eyes_px,
        "nose_px": nose_px,
        "lips_px": lips_px,
        "seg6_px": seg6_px,
        "clear_glasses": bool(seg6_px >= 200 and is_clear_glasses and glare_in_clear <= 10),
        "l_ref": round(float(l_ref), 1),
        "glare_in_clear": glare_in_clear,
    }


def _batch_v2_pmax(v2_model: torch.nn.Module, rgbs: List[np.ndarray], batch_size: int = 32) -> List[float]:
    if not rgbs:
        return []
    out: List[float] = []
    with torch.inference_mode():
        for i in range(0, len(rgbs), batch_size):
            chunk = rgbs[i : i + batch_size]
            arr = np.stack([r.astype(np.float32) / np.float32(255.0) for r in chunk], axis=0)
            x = torch.from_numpy(arr).permute(0, 3, 1, 2)
            probs = torch.sigmoid(v2_model(x))
            if not bool(torch.isfinite(probs).all()):
                raise RuntimeError("Non-finite probability from frozen V2 model during curation")
            pmax = probs.flatten(1).max(dim=1).values.cpu().numpy().tolist()
            out.extend(float(v) for v in pmax)
    return out


def _save_contact_sheet(images: List[np.ndarray], out_path: Path, cols: int = 10, max_items: int = 100, tile: int = 96) -> None:
    if not images:
        return
    sel = images[:max_items]
    rows = int(math.ceil(len(sel) / cols))
    canvas = Image.new("RGB", (cols * tile, rows * tile), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, rgb in enumerate(sel):
        r, c = divmod(idx, cols)
        im = Image.fromarray(rgb).resize((tile - 2, tile - 2), Image.BILINEAR)
        canvas.paste(im, (c * tile + 1, r * tile + 1))
        draw.text((c * tile + 4, r * tile + 2), str(idx), fill=(255, 255, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88)


def _mine_ffhq(
    reg: ForbiddenRegistry,
    tr_fshas: Set[str],
    tr_rshas: Set[str],
    ac_mod: Any,
    v2_model: torch.nn.Module,
    rng: np.random.Generator,
) -> Tuple[List[Dict[str, Any]], Counter]:
    t0 = time.perf_counter()
    all_pngs = sorted(FFHQ_DIR.glob("*.png"))
    order = rng.permutation(len(all_pngs))
    # Pre-scan 5,500 random FFHQ thumbnails cheaply (128x128 decode takes ~25s)
    scan_n = min(5500, len(all_pngs))
    dark_cands, beard_cands, dskin_cands, v2_pool = [], [], [], []
    rejected_leak = Counter()

    for idx in order[:scan_n]:
        p = all_pngs[int(idx)]
        raw = p.read_bytes()
        fsha = sha256_bytes(raw)
        if fsha in tr_fshas or fsha in reg.file_shas:
            rejected_leak["pre_file_sha"] += 1
            continue
        with Image.open(io.BytesIO(raw)) as im:
            rgb128 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        feat = _image_pixel_features(rgb128)
        entry = (p, fsha, feat)
        is_dark = feat["l_mean"] < 95.0 or feat["l_asym"] >= 35.0 or feat["l_spread"] > 125.0
        is_beard = feat["chin_lap"] >= 380.0 and (feat["beard_drop"] >= 18.0 or feat["chin_l"] < 110.0)
        is_dskin = feat["l_mean"] < 108.0 or feat["eye_lap"] >= 450.0
        if is_dark:
            dark_cands.append((feat["l_spread"] + feat["l_asym"] - feat["l_mean"], entry))
        if is_beard:
            beard_cands.append((feat["chin_lap"] + max(0.0, feat["beard_drop"]) * 12.0, entry))
        if is_dskin:
            dskin_cands.append((max(0.0, 120.0 - feat["l_mean"]) * 8.0 + feat["eye_lap"] * 0.25, entry))
        v2_pool.append(entry)

    dark_cands.sort(key=lambda x: -x[0])
    beard_cands.sort(key=lambda x: -x[0])
    dskin_cands.sort(key=lambda x: -x[0])

    # Score a deterministic 1,800-image FFHQ pool with batched V2 to mine high-prob FPs & glasses candidates
    rng_v2_idx = np.arange(len(v2_pool))
    v2_sub = [v2_pool[int(i)] for i in rng_v2_idx[: min(1800, len(v2_pool))]]
    v2_rgbs = []
    for p, _, _ in v2_sub:
        with Image.open(p) as im:
            v2_rgbs.append(np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.uint8))
    v2_scores = _batch_v2_pmax(v2_model, v2_rgbs, batch_size=32)
    v2_fp_cands = sorted(zip(v2_scores, v2_sub), key=lambda x: -x[0])
    # Clear glasses often have higher eye_lap; also collect top eye_lap candidates
    glasses_cands = sorted(v2_pool, key=lambda e: -e[2]["eye_lap"])
    print(f"[FFHQ] Pre-scanned {scan_n} ({time.perf_counter()-t0:.1f}s); dark={len(dark_cands)} beard={len(beard_cands)} dskin={len(dskin_cands)} v2_max={v2_fp_cands[0][0]:.3f}", flush=True)

    admitted: List[Dict[str, Any]] = []
    used_fsha: Set[str] = set()
    used_rsha: Set[str] = set()
    stratum_quotas = {
        "ffhq_dark_shadow": 180,
        "ffhq_beards": 150,
        "ffhq_clear_glasses": 100,
        "ffhq_dark_skin_makeup": 100,
        "ffhq_v2_fp_mined": 70,
    }
    stratum_counts: Counter = Counter()
    valid_full = np.ones((256, 256), dtype=np.uint8)
    onnx_cache: Dict[str, Tuple[np.ndarray, str, int, Optional[Dict[str, Any]], float]] = {}

    def _try_admit(p: Path, fsha: str, target_stratum: str, cctv_mode: bool, require_clear_glasses: bool = False, min_v2: float = 0.0, v2_hint: Optional[float] = None) -> bool:
        if fsha in used_fsha or fsha in tr_fshas:
            return False
        if fsha in onnx_cache:
            rgb256, rsha, dh, meta, vp = onnx_cache[fsha]
        else:
            raw = p.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                rgb256, rsha, dh = compute_rgb256_and_dhash(im)
            if rsha in tr_rshas:
                rejected_leak["train_rgb256_dedup"] += 1
                return False
            hit = reg.check_hit(file_sha=fsha, rgb256_sha=rsha, dhash=dh)
            if hit is not None:
                rejected_leak[hit] += 1
                return False
            meta = _verify_clean_face_onnx(rgb256, valid_full, ac_mod, cctv_or_shadow_mode=cctv_mode)
            vp = v2_hint if v2_hint is not None else (_batch_v2_pmax(v2_model, [rgb256], batch_size=1)[0] if meta is not None else 0.0)
            onnx_cache[fsha] = (rgb256, rsha, dh, meta, vp)
        if meta is None or rsha in used_rsha:
            return False
        if require_clear_glasses and not meta["clear_glasses"]:
            return False
        if vp < min_v2:
            return False
        used_fsha.add(fsha)
        used_rsha.add(rsha)
        stratum_counts[target_stratum] += 1
        admitted.append({
            "rgb256": rgb256,
            "valid01": None,
            "source_pool": "ffhq",
            "stratum": target_stratum,
            "subject_id": f"ffhq_{p.stem}",
            "file_sha256": fsha,
            "rgb256_sha256": rsha,
            "dhash": f"{dh:016x}",
            "v2_pmax": round(vp, 4),
            **meta,
        })
        return True

    # 1. V2 FP mined (p_max >= 0.25 first, then fallback top p_max)
    for vp, (p, fsha, _) in v2_fp_cands:
        if stratum_counts["ffhq_v2_fp_mined"] >= stratum_quotas["ffhq_v2_fp_mined"]:
            break
        if vp < 0.25:
            break
        _try_admit(p, fsha, "ffhq_v2_fp_mined", cctv_mode=False, min_v2=0.25, v2_hint=vp)

    # 2. Clear glasses (scan eye_lap-ranked + opportunistically capture from other passes too)
    for p, fsha, _ in glasses_cands[:1100]:
        if stratum_counts["ffhq_clear_glasses"] >= stratum_quotas["ffhq_clear_glasses"]:
            break
        _try_admit(p, fsha, "ffhq_clear_glasses", cctv_mode=False, require_clear_glasses=True)

    # 3. Dark shadow
    for _, (p, fsha, _) in dark_cands:
        if stratum_counts["ffhq_dark_shadow"] >= stratum_quotas["ffhq_dark_shadow"]:
            break
        _try_admit(p, fsha, "ffhq_dark_shadow", cctv_mode=True)

    # 4. Beards
    for _, (p, fsha, _) in beard_cands:
        if stratum_counts["ffhq_beards"] >= stratum_quotas["ffhq_beards"]:
            break
        _try_admit(p, fsha, "ffhq_beards", cctv_mode=False)

    # 5. Dark skin / heavy makeup
    for _, (p, fsha, _) in dskin_cands:
        if stratum_counts["ffhq_dark_skin_makeup"] >= stratum_quotas["ffhq_dark_skin_makeup"]:
            break
        _try_admit(p, fsha, "ffhq_dark_skin_makeup", cctv_mode=False)

    # Backfill any shortfall up to 600 strictly from highest-V2-prob remaining verified-clean FFHQ candidates
    if len(admitted) < 600:
        for vp, (p, fsha, _) in v2_fp_cands:
            if len(admitted) >= 600:
                break
            _try_admit(p, fsha, "ffhq_v2_fp_mined", cctv_mode=True, min_v2=0.0, v2_hint=vp)
    if len(admitted) < 600:
        for p, fsha, _ in v2_pool:
            if len(admitted) >= 600:
                break
            _try_admit(p, fsha, "ffhq_dark_shadow", cctv_mode=True)

    print(f"[FFHQ] Admitted {len(admitted)} ({dict(stratum_counts)}) leak_rej={dict(rejected_leak)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return admitted[:600], rejected_leak


def _mine_asian(
    reg: ForbiddenRegistry,
    tr_fshas: Set[str],
    tr_rshas: Set[str],
    ac_mod: Any,
    rt_mod: Any,
    v2_model: torch.nn.Module,
    rng: np.random.Generator,
) -> Tuple[List[Dict[str, Any]], Counter]:
    t0 = time.perf_counter()
    all_imgs = sorted(p for p in ASIAN_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    order = rng.permutation(len(all_imgs))
    scan_n = min(1400, len(all_imgs))
    shadow_cands, glasses_cands, all_entries = [], [], []
    rejected_leak = Counter()

    for idx in order[:scan_n]:
        p = all_imgs[int(idx)]
        raw = p.read_bytes()
        fsha = sha256_bytes(raw)
        if fsha in tr_fshas or fsha in reg.file_shas:
            rejected_leak["pre_file_sha"] += 1
            continue
        with Image.open(io.BytesIO(raw)) as im:
            nat = np.asarray(im.convert("RGB"), dtype=np.uint8)
        feat = _image_pixel_features(nat)
        entry = (p, fsha, feat)
        all_entries.append(entry)
        if feat["l_mean"] < 110.0 or feat["l_asym"] >= 28.0 or feat["l_spread"] > 120.0:
            shadow_cands.append((feat["l_spread"] + feat["l_asym"] - feat["l_mean"], entry))
        glasses_cands.append((feat["eye_lap"], entry))

    shadow_cands.sort(key=lambda x: -x[0])
    glasses_cands.sort(key=lambda x: -x[0])

    # Run prepare_crop + V2 batch score on first 500 entries for v2_fp_mined
    v2_sub = all_entries[: min(500, len(all_entries))]
    prep_cache: Dict[str, Tuple[np.ndarray, np.ndarray, str, int]] = {}
    v2_rgbs, v2_meta = [], []
    for p, fsha, _ in v2_sub:
        with Image.open(p) as im:
            nat = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rgb256, obs256, _, _ = rt_mod.prepare_crop(nat)
        if float(obs256.mean()) < 0.55:
            continue
        pil256 = Image.fromarray(rgb256)
        _, rsha, dh = compute_rgb256_and_dhash(pil256)
        # Also hash native image for extra leakage guard
        with Image.open(p) as im_n:
            _, nat_rsha, nat_dh = compute_rgb256_and_dhash(im_n)
        if rsha in tr_rshas or nat_rsha in tr_rshas:
            rejected_leak["train_rgb256_dedup"] += 1
            continue
        hit = reg.check_hit(file_sha=fsha, rgb256_sha=nat_rsha, dhash=nat_dh) or reg.check_hit(file_sha=fsha, rgb256_sha=rsha, dhash=dh)
        if hit is not None:
            rejected_leak[hit] += 1
            continue
        prep_cache[fsha] = (rgb256, obs256.astype(np.uint8), rsha, dh)
        v2_rgbs.append(rgb256)
        v2_meta.append((p, fsha))
    v2_scores = _batch_v2_pmax(v2_model, v2_rgbs, batch_size=32)
    v2_fp_cands = sorted(zip(v2_scores, v2_meta), key=lambda x: -x[0])

    admitted: List[Dict[str, Any]] = []
    used_fsha: Set[str] = set()
    used_rsha: Set[str] = set()
    stratum_counts: Counter = Counter()

    def _try_admit(p: Path, fsha: str, stratum: str, cctv_mode: bool, v2_hint: Optional[float] = None) -> bool:
        if fsha in used_fsha or fsha in tr_fshas:
            return False
        if fsha not in prep_cache:
            with Image.open(p) as im:
                nat = np.asarray(im.convert("RGB"), dtype=np.uint8)
                _, nat_rsha, nat_dh = compute_rgb256_and_dhash(im)
            rgb256, obs256, _, _ = rt_mod.prepare_crop(nat)
            if float(obs256.mean()) < 0.55:
                return False
            _, rsha, dh = compute_rgb256_and_dhash(Image.fromarray(rgb256))
            if rsha in tr_rshas or nat_rsha in tr_rshas:
                rejected_leak["train_rgb256_dedup"] += 1
                return False
            hit = reg.check_hit(file_sha=fsha, rgb256_sha=nat_rsha, dhash=nat_dh) or reg.check_hit(file_sha=fsha, rgb256_sha=rsha, dhash=dh)
            if hit is not None:
                rejected_leak[hit] += 1
                return False
            prep_cache[fsha] = (rgb256, obs256.astype(np.uint8), rsha, dh)
        rgb256, obs256, rsha, dh = prep_cache[fsha]
        if rsha in used_rsha:
            return False
        meta = _verify_clean_face_onnx(rgb256, obs256, ac_mod, cctv_or_shadow_mode=cctv_mode)
        if meta is None:
            return False
        vp = v2_hint if v2_hint is not None else _batch_v2_pmax(v2_model, [rgb256], batch_size=1)[0]
        used_fsha.add(fsha)
        used_rsha.add(rsha)
        stratum_counts[stratum] += 1
        admitted.append({
            "rgb256": rgb256,
            "valid01": obs256,
            "source_pool": "asian",
            "stratum": stratum,
            "subject_id": f"asian_{p.stem}",
            "file_sha256": fsha,
            "rgb256_sha256": rsha,
            "dhash": f"{dh:016x}",
            "v2_pmax": round(vp, 4),
            **meta,
        })
        return True

    for _, (p, fsha, _) in shadow_cands:
        if stratum_counts["asian_shadow"] >= 100:
            break
        _try_admit(p, fsha, "asian_shadow", cctv_mode=True)
    for _, (p, fsha, _) in glasses_cands:
        if stratum_counts["asian_glasses_bangs"] >= 80:
            break
        _try_admit(p, fsha, "asian_glasses_bangs", cctv_mode=False)
    for vp, (p, fsha) in v2_fp_cands:
        if stratum_counts["asian_v2_fp_mined"] >= 70:
            break
        _try_admit(p, fsha, "asian_v2_fp_mined", cctv_mode=True, v2_hint=vp)
    if len(admitted) < 250:
        for p, fsha, _ in all_entries:
            if len(admitted) >= 250:
                break
            _try_admit(p, fsha, "asian_shadow", cctv_mode=True)

    print(f"[ASIAN] Admitted {len(admitted)} ({dict(stratum_counts)}) leak_rej={dict(rejected_leak)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return admitted[:250], rejected_leak


def _mine_survface(
    target_count: int,
    reg: ForbiddenRegistry,
    tr_fshas: Set[str],
    tr_rshas: Set[str],
    ac_mod: Any,
    v2_model: torch.nn.Module,
    rng: np.random.Generator,
    exclude_ids: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Counter]:
    t0 = time.perf_counter()
    admitted: List[Dict[str, Any]] = []
    used_ids: Set[str] = set(exclude_ids or ())
    used_fsha: Set[str] = set()
    used_rsha: Set[str] = set()
    rejected_leak = Counter()

    with zipfile.ZipFile(SURVFACE_ZIP) as zf:
        # STRICTLY training_set/ ONLY! Never touch val_set / test_set / gallery / probe!
        by_id: Dict[str, List[str]] = {}
        for name in zf.namelist():
            norm = name.replace("\\", "/")
            if "/training_set/" not in norm:
                continue
            if Path(norm).suffix.lower() not in IMG_EXTS:
                continue
            parts = norm.split("/")
            # Expected: QMUL-SurvFace/training_set/<subject_id>/<file>.jpg
            try:
                ts_idx = parts.index("training_set")
                sid = parts[ts_idx + 1]
            except (ValueError, IndexError):
                continue
            if sid in used_ids:
                continue
            by_id.setdefault(sid, []).append(name)

        id_list = sorted(by_id.keys())
        order = rng.permutation(len(id_list))
        scanned = 0
        attempted = 0
        decode_errors = 0
        cands_for_onnx: List[Tuple[float, str, str, np.ndarray, str, int]] = []
        # SurvFace has ~1% images >= 36px across 5,319 IDs, so scan full ID list (up to 3 frames/ID)
        for oi in order:
            if len(cands_for_onnx) >= target_count * 3:
                break
            sid = id_list[int(oi)]
            choices = sorted(by_id[sid])
            rng_c = rng.permutation(len(choices))[:3]
            found_for_id = False
            for ci in rng_c:
                chosen = choices[int(ci)]
                raw = zf.read(chosen)
                fsha = sha256_bytes(raw)
                if fsha in tr_fshas or fsha in reg.file_shas:
                    rejected_leak["pre_file_sha"] += 1
                    continue
                attempted += 1
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im_rgb = im.convert("RGB")
                except _IMAGE_DECODE_ERRORS:
                    decode_errors += 1
                    continue
                w, h = im_rgb.size
                if w < 36 or h < 36:
                    continue
                rgb256, rsha, dh = compute_rgb256_and_dhash(im_rgb)
                if rsha in tr_rshas:
                    rejected_leak["train_rgb256_dedup"] += 1
                    continue
                hit = reg.check_hit(file_sha=fsha, rgb256_sha=rsha, dhash=dh)
                if hit is not None:
                    rejected_leak[hit] += 1
                    continue
                feat = _image_pixel_features(rgb256)
                priority = (120.0 - feat["l_mean"]) * 0.6 + feat["l_asym"] * 0.8 + (feat["l_spread"] * 0.4)
                cands_for_onnx.append((priority, sid, fsha, rgb256, rsha, dh))
                found_for_id = True
                break
            if found_for_id:
                scanned += 1

        if attempted > 0 and decode_errors == attempted:
            raise RuntimeError(f"[SURVFACE] All {attempted} image decode attempts failed.")
        cands_for_onnx.sort(key=lambda x: -x[0])
        valid_full = np.ones((256, 256), dtype=np.uint8)
        for _, sid, fsha, rgb256, rsha, dh in cands_for_onnx:
            if len(admitted) >= target_count:
                break
            if sid in used_ids or fsha in used_fsha or rsha in used_rsha:
                continue
            meta = _verify_clean_face_onnx(rgb256, valid_full, ac_mod, cctv_or_shadow_mode=True)
            if meta is None:
                continue
            vp = _batch_v2_pmax(v2_model, [rgb256], batch_size=1)[0]
            if vp >= 0.55:
                continue
            used_ids.add(sid)
            used_fsha.add(fsha)
            used_rsha.add(rsha)
            admitted.append({
                "rgb256": rgb256,
                "valid01": None,
                "source_pool": "survface",
                "stratum": "survface_cctv",
                "subject_id": f"survface_{sid}",
                "file_sha256": fsha,
                "rgb256_sha256": rsha,
                "dhash": f"{dh:016x}",
                "v2_pmax": round(vp, 4),
                **meta,
            })

    print(f"[SURVFACE] Scanned {scanned} IDs (decode_errors={decode_errors}) -> admitted {len(admitted)}/{target_count} leak_rej={dict(rejected_leak)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return admitted, rejected_leak


def _mine_chokepoint(
    target_count: int,
    reg: ForbiddenRegistry,
    tr_fshas: Set[str],
    tr_rshas: Set[str],
    ac_mod: Any,
    v2_model: torch.nn.Module,
    rng: np.random.Generator,
    time_budget_sec: float = 110.0,
) -> Tuple[List[Dict[str, Any]], Counter]:
    t0 = time.perf_counter()
    gt_xz = CHOKEPOINT_DIR / "groundtruth.tar.xz"
    seq_xz = CHOKEPOINT_DIR / "P1E_S1.tar.xz"
    if not (gt_xz.is_file() and seq_xz.is_file()):
        print("[CHOKEPOINT] Missing archives, skipping to SurvFace fallback", flush=True)
        return [], Counter()

    # Parse (camera, frame_num) -> list of (person_id, lx, ly, rx, ry, iod)
    targets: Dict[Tuple[str, str], List[Tuple[str, float, float, float, float, float]]] = {}
    per_person_cam_frames: Dict[Tuple[str, str], List[str]] = {}
    with tarfile.open(gt_xz, "r:xz") as tf:
        for cam in ("P1E_S1_C1", "P1E_S1_C2", "P1E_S1_C3"):
            xml_fh = tf.extractfile(f"groundtruth/{cam}.xml")
            if xml_fh is None:
                raise RuntimeError(f"[CHOKEPOINT] Missing groundtruth/{cam}.xml in {gt_xz.name}")
            xml_bytes = xml_fh.read(MAX_XML_BYTES + 1)
            if len(xml_bytes) > MAX_XML_BYTES:
                raise RuntimeError(f"[CHOKEPOINT] groundtruth/{cam}.xml exceeds {MAX_XML_BYTES} bytes")
            root = _parse_xml_safe(xml_bytes)
            for fr in root.findall("frame"):
                fnum = fr.attrib.get("number", "")
                for person in fr.findall("person"):
                    pid = person.attrib.get("id", "")
                    le = person.find("leftEye")
                    re = person.find("rightEye")
                    if le is None or re is None:
                        continue
                    lx, ly = float(le.attrib["x"]), float(le.attrib["y"])
                    rx, ry = float(re.attrib["x"]), float(re.attrib["y"])
                    iod = math.hypot(rx - lx, ry - ly)
                    if iod < 16.0:  # >= 40px face bbox proxy
                        continue
                    key = (cam, fnum)
                    targets.setdefault(key, []).append((pid, lx, ly, rx, ry, iod))
                    per_person_cam_frames.setdefault((pid, cam), []).append(fnum)

    # Pick evenly spaced frames per (person, cam) so we get diverse poses/subjects quickly
    wanted_frames: Set[Tuple[str, str]] = set()
    for (pid, cam), fnums in sorted(per_person_cam_frames.items()):
        fnums_s = sorted(fnums)
        idxs = np.linspace(0, len(fnums_s) - 1, num=min(5, len(fnums_s)), dtype=int)
        for ii in idxs:
            wanted_frames.add((cam, fnums_s[int(ii)]))

    admitted: List[Dict[str, Any]] = []
    used_fsha: Set[str] = set()
    used_rsha: Set[str] = set()
    per_pid_cnt: Counter = Counter()
    rejected_leak = Counter()
    max_per_pid = max(8, int(math.ceil(target_count / 18)))

    with tarfile.open(seq_xz, "r:xz") as outer_tf:
        for outer_member in outer_tf:
            if time.perf_counter() - t0 > time_budget_sec or len(admitted) >= target_count:
                break
            if not outer_member.isfile():
                continue
            # Handle nested P1E_S1_C1.tar.xz inside P1E_S1.tar.xz!
            inner_streams: List[Tuple[str, Any]] = []
            if outer_member.name.lower().endswith(".tar.xz"):
                inner_fh = outer_tf.extractfile(outer_member)
                if inner_fh is None:
                    continue
                with tarfile.open(fileobj=io.BytesIO(inner_fh.read()), mode="r:xz") as inner_tf:
                    cam_hint = Path(outer_member.name).name.replace(".tar.xz", "")
                    for member in inner_tf:
                        if time.perf_counter() - t0 > time_budget_sec or len(admitted) >= target_count:
                            break
                        if not member.isfile() or not member.name.lower().endswith(".jpg"):
                            continue
                        fnum = Path(member.name).stem
                        key = (cam_hint, fnum)
                        if key not in wanted_frames:
                            continue
                        fh = inner_tf.extractfile(member)
                        if fh is not None:
                            inner_streams.append((cam_hint, (key, fh.read())))
            elif outer_member.name.lower().endswith(".jpg"):
                parts = outer_member.name.replace("\\", "/").split("/")
                if len(parts) >= 2:
                    cam_hint = parts[-2]
                    fnum = Path(parts[-1]).stem
                    key = (cam_hint, fnum)
                    if key in wanted_frames:
                        fh = outer_tf.extractfile(outer_member)
                        if fh is not None:
                            inner_streams.append((cam_hint, (key, fh.read())))

            for cam, (key, raw_frame) in inner_streams:
                if time.perf_counter() - t0 > time_budget_sec or len(admitted) >= target_count:
                    break
                with Image.open(io.BytesIO(raw_frame)) as im:
                    frame = np.asarray(im.convert("RGB"), dtype=np.uint8)
                H, W = frame.shape[:2]
                for pid, lx, ly, rx, ry, iod in targets.get(key, []):
                    if len(admitted) >= target_count or per_pid_cnt[pid] >= max_per_pid:
                        continue
                    mx, my = 0.5 * (lx + rx), 0.5 * (ly + ry)
                    side = int(round(4.0 * iod))
                    if side < 48:
                        continue
                    cx = int(round(mx))
                    cy = int(round(my + 0.35 * iod))
                    x0, y0 = cx - side // 2, cy - side // 2
                    x1, y1 = x0 + side, y0 + side
                    canvas = np.full((side, side, 3), 128, dtype=np.uint8)
                    valid_s = np.zeros((side, side), dtype=np.uint8)
                    sx0, sy0 = max(0, x0), max(0, y0)
                    sx1, sy1 = min(W, x1), min(H, y1)
                    if sx1 <= sx0 or sy1 <= sy0:
                        continue
                    dx0, dy0 = sx0 - x0, sy0 - y0
                    canvas[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = frame[sy0:sy1, sx0:sx1]
                    valid_s[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = 1
                    if float(valid_s.mean()) < 0.70:
                        continue
                    rgb256, rsha, dh = compute_rgb256_and_dhash(Image.fromarray(canvas))
                    valid256 = cv2.resize(valid_s, (256, 256), interpolation=cv2.INTER_NEAREST)
                    fsha = sha256_bytes(_jpeg_q95_bytes(rgb256))
                    if fsha in tr_fshas or rsha in tr_rshas:
                        rejected_leak["train_dedup"] += 1
                        continue
                    hit = reg.check_hit(file_sha=fsha, rgb256_sha=rsha, dhash=dh)
                    if hit is not None:
                        rejected_leak[hit] += 1
                        continue
                    if fsha in used_fsha or rsha in used_rsha:
                        continue
                    meta = _verify_clean_face_onnx(rgb256, valid256, ac_mod, cctv_or_shadow_mode=True)
                    if meta is None:
                        continue
                    vp = _batch_v2_pmax(v2_model, [rgb256], batch_size=1)[0]
                    if vp >= 0.55:
                        continue
                    used_fsha.add(fsha)
                    used_rsha.add(rsha)
                    per_pid_cnt[pid] += 1
                    admitted.append({
                        "rgb256": rgb256,
                        "valid01": valid256,
                        "source_pool": "chokepoint",
                        "stratum": "chokepoint_cctv",
                        "subject_id": f"cp_{pid}",
                        "file_sha256": fsha,
                        "rgb256_sha256": rsha,
                        "dhash": f"{dh:016x}",
                        "v2_pmax": round(vp, 4),
                        **meta,
                    })

    print(f"[CHOKEPOINT] Admitted {len(admitted)}/{target_count} (unique_pids={len(per_pid_cnt)}) leak_rej={dict(rejected_leak)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return admitted, rejected_leak


def _assign_subject_disjoint_splits(records: List[Dict[str, Any]], val_quotas: Dict[str, int], rng: np.random.Generator) -> None:
    by_pool: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for rec in records:
        by_pool.setdefault(rec["source_pool"], {}).setdefault(rec["subject_id"], []).append(rec)
    for pool, sub_map in by_pool.items():
        q = int(val_quotas.get(pool, 0))
        sids = sorted(sub_map.keys())
        order = rng.permutation(len(sids))
        val_cnt = 0
        for oi in order:
            sid = sids[int(oi)]
            rows = sub_map[sid]
            if val_cnt + len(rows) <= q or (val_cnt == 0 and q > 0):
                for r in rows:
                    r["split"] = "val_internal"
                val_cnt += len(rows)
            else:
                for r in rows:
                    r["split"] = "train"


def verify_staged_pack(reg: Optional[ForbiddenRegistry] = None) -> Dict[str, Any]:
    if reg is None:
        reg, _, _ = build_forbidden_registry()

    v3_zip = STAGE_DIR / "v3_train.zip"
    hn_zip = STAGE_DIR / "v31_hard_negatives.zip"
    v2_init = STAGE_DIR / "v2_prod_init.pth"
    for p in (v3_zip, hn_zip, v2_init):
        if not p.is_file():
            raise RuntimeError(f"Missing staged artifact: {p}")

    # Verify v2_prod_init.pth
    v2_fsha = sha256_file(v2_init)
    if v2_fsha != EXPECTED_V2_FILE_SHA:
        raise RuntimeError(f"v2_prod_init.pth SHA mismatch: {v2_fsha}")
    v2_data = torch.load(v2_init, map_location="cpu", weights_only=True)
    v2_lsha = logical_state_sha256(v2_data["segmenter"])
    if v2_lsha != EXPECTED_V2_LOGICAL_SHA:
        raise RuntimeError(f"v2_prod_init.pth logical SHA mismatch: {v2_lsha}")

    # Verify v3_train.zip
    v3_hits = 0
    v3_dhash_hits = 0
    with zipfile.ZipFile(v3_zip) as zf:
        mc = json.loads(zf.read("manifest.json").decode("utf-8"))
        iv = json.loads(zf.read("internal_val_split.json").decode("utf-8"))
        recs = mc["supported_records"]
        if len(recs) != 133 or not all(r.get("split") == "train" for r in recs):
            raise RuntimeError("v3_train.zip manifest split invariant failed")
        if iv["count"] != 18 or len(iv["val_internal_images"]) != 18:
            raise RuntimeError("internal_val_split.json count != 18")
        for r in recs:
            raw = zf.read(r["image"].replace("\\", "/"))
            fsha = sha256_bytes(raw)
            with Image.open(io.BytesIO(raw)) as im:
                _, rsha, dh = compute_rgb256_and_dhash(im)
            hit = reg.check_hit(file_sha=fsha, rgb256_sha=rsha, dhash=dh, group=r.get("group"), source_sha=r.get("source_sha256"))
            if hit is not None:
                if hit.startswith("dhash_"):
                    v3_dhash_hits += 1
                else:
                    v3_hits += 1
                raise RuntimeError(f"POST-ZIP ZERO-LEAKAGE FAIL v3_train {r['image']}: {hit}")

    # Verify v31_hard_negatives.zip
    hn_hits = 0
    hn_dhash_hits = 0
    tr_sids: Set[str] = set()
    va_sids: Set[str] = set()
    pool_split_counts: Counter = Counter()
    with zipfile.ZipFile(hn_zip) as zf:
        hm = json.loads(zf.read("manifest.json").decode("utf-8"))
        hrecs = hm["records"]
        for r in hrecs:
            raw = zf.read(r["image"].replace("\\", "/"))
            fsha = sha256_bytes(raw)
            with Image.open(io.BytesIO(raw)) as im:
                _, rsha, dh = compute_rgb256_and_dhash(im)
            hit = reg.check_hit(file_sha=fsha, rgb256_sha=rsha, dhash=dh)
            if hit is not None:
                if hit.startswith("dhash_"):
                    hn_dhash_hits += 1
                else:
                    hn_hits += 1
                raise RuntimeError(f"POST-ZIP ZERO-LEAKAGE FAIL hard_neg {r['image']}: {hit}")
            sp = r["split"]
            sid = r["subject_id"]
            if sp == "train":
                tr_sids.add(sid)
            elif sp == "val_internal":
                va_sids.add(sid)
            else:
                raise RuntimeError(f"Unexpected hard_neg split: {sp}")
            pool_split_counts[f"{r['source_pool']}:{sp}"] += 1
        if tr_sids & va_sids:
            raise RuntimeError(f"Subject overlap between train and val_internal: {len(tr_sids & va_sids)}")

    total_new_bytes = v3_zip.stat().st_size + hn_zip.stat().st_size + v2_init.stat().st_size
    if total_new_bytes > 200 * 1024 * 1024:
        raise RuntimeError(f"Staged dataset exceeds 200 MB cap: {total_new_bytes}")

    return {
        "status": "PASS",
        "forbidden_registry_counts": reg.source_counts,
        "forbidden_unique_file_sha256": len(reg.file_shas),
        "forbidden_unique_rgb256_sha256": len(reg.rgb256_shas),
        "forbidden_unique_dhash": int(reg._dhash_arr.size) if reg._dhash_arr is not None else 0,
        "forbidden_groups": len(reg.groups),
        "v3_train_sha_or_group_hits": v3_hits,
        "v3_train_dhash_le4_hits": v3_dhash_hits,
        "hard_neg_sha_hits": hn_hits,
        "hard_neg_dhash_le4_hits": hn_dhash_hits,
        "hard_neg_train_val_subject_overlap": len(tr_sids & va_sids),
        "hard_neg_total": len(hrecs),
        "hard_neg_pool_split_counts": dict(sorted(pool_split_counts.items())),
        "total_new_upload_bytes": total_new_bytes,
        "total_new_upload_mib": round(total_new_bytes / (1024 * 1024), 2),
    }


def _patch_existing_pack(reg: ForbiddenRegistry, tr_fshas: Set[str], tr_rshas: Set[str]) -> int:
    """Keep verified clean FFHQ+Asian (<0.55 V2 prob -> zero poisoned glasses/hands/paper),
    then add crisp ChokePoint P1E_S1 CCTV portal faces + SurvFace >=36px training_set IDs."""
    t_all = time.perf_counter()
    from implementation import automatic_covering as ac_mod  # noqa: E402
    from implementation import covering_detector as cd_mod  # noqa: E402

    hn_zip = STAGE_DIR / "v31_hard_negatives.zip"
    if not hn_zip.is_file():
        raise FileNotFoundError(f"Cannot --patch-existing without {hn_zip}")
    kept: List[Dict[str, Any]] = []
    purged = Counter()
    with zipfile.ZipFile(hn_zip) as zf:
        hm = json.loads(zf.read("manifest.json").decode("utf-8"))
        for r in hm["records"]:
            if r["source_pool"] not in ("ffhq", "asian"):
                continue
            # Strictly purge high-prob V2 hits (sunglasses, hands, paper, microphones!)
            if float(r.get("v2_pmax", 1.0)) >= 0.55:
                purged[f"{r['stratum']}:v2_ge_055"] += 1
                continue
            rgb256 = np.asarray(Image.open(io.BytesIO(zf.read(r["image"]))).convert("RGB"), dtype=np.uint8)
            valid01 = None
            if r.get("valid"):
                valid01 = (np.asarray(Image.open(io.BytesIO(zf.read(r["valid"]))).convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
            kept.append({
                "rgb256": rgb256,
                "valid01": valid01,
                "source_pool": r["source_pool"],
                "stratum": r["stratum"],
                "subject_id": r["subject_id"],
                "file_sha256": r.get("orig_file_sha256", r["file_sha256"]),
                "rgb256_sha256": r["rgb256_sha256"],
                "dhash": r["dhash"],
                "v2_pmax": r["v2_pmax"],
                "bface_px": r["bface_px"],
                "clear_glasses": r["clear_glasses"],
            })
    print(f"[PATCH] Kept {len(kept)} ultra-clean FFHQ+Asian (v2_pmax < 0.55); purged={dict(purged)}", flush=True)

    v2_model = cd_mod.load_frozen_detector(PROD_V2_PATH)
    rng = np.random.default_rng(SEED + 99)
    cp_recs, rej_cp = _mine_chokepoint(180, reg, tr_fshas, tr_rshas, ac_mod, v2_model, rng, time_budget_sec=180.0)
    sf_recs, rej_sf = _mine_survface(150, reg, tr_fshas, tr_rshas, ac_mod, v2_model, rng)

    all_hn = kept + cp_recs + sf_recs
    val_quotas = {
        "ffhq": min(65, max(10, sum(1 for r in kept if r["source_pool"] == "ffhq") // 8)),
        "asian": min(28, max(5, sum(1 for r in kept if r["source_pool"] == "asian") // 8)),
        "chokepoint": min(20, max(0, len(cp_recs) // 8)),
        "survface": min(18, max(0, len(sf_recs) // 8)),
    }
    _assign_subject_disjoint_splits(all_hn, val_quotas, rng)

    _save_contact_sheet([r["rgb256"] for r in kept if r["source_pool"] == "ffhq" and r["stratum"] == "ffhq_clear_glasses"], QA_DIR / "ffhq_clear_glasses_clean_qa.jpg")
    _save_contact_sheet([r["rgb256"] for r in kept if r["source_pool"] == "ffhq" and r["stratum"] == "ffhq_dark_shadow"], QA_DIR / "ffhq_dark_shadow_clean_qa.jpg")
    _save_contact_sheet([r["rgb256"] for r in cp_recs], QA_DIR / "chokepoint_qa.jpg")
    _save_contact_sheet([r["rgb256"] for r in sf_recs], QA_DIR / "survface_qa.jpg")

    manifest_recs: List[Dict[str, Any]] = []
    with zipfile.ZipFile(hn_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx, rec in enumerate(all_hn):
            img_rel = f"images/{rec['source_pool']}/{idx:05d}.jpg"
            img_bytes = _jpeg_q95_bytes(rec["rgb256"])
            zf.writestr(img_rel, img_bytes)
            valid_rel: Optional[str] = None
            if rec["valid01"] is not None:
                valid_rel = f"valid/{rec['source_pool']}/{idx:05d}.png"
                zf.writestr(valid_rel, _valid_png_bytes(rec["valid01"]))
            manifest_recs.append({
                "image": img_rel,
                "valid": valid_rel,
                "source_pool": rec["source_pool"],
                "stratum": rec["stratum"],
                "subject_id": rec["subject_id"],
                "split": rec["split"],
                "kind": "uncovered",
                "file_sha256": sha256_bytes(img_bytes),
                "orig_file_sha256": rec["file_sha256"],
                "rgb256_sha256": rec["rgb256_sha256"],
                "dhash": rec["dhash"],
                "v2_pmax": rec["v2_pmax"],
                "bface_px": rec["bface_px"],
                "clear_glasses": rec["clear_glasses"],
            })
        hn_manifest = {
            "format": "covering-detector-v31-hard-negatives",
            "seed": SEED,
            "poison_purge_rule": "v2_pmax < 0.55 on all pools",
            "total_records": len(manifest_recs),
            "train_count": sum(1 for r in manifest_recs if r["split"] == "train"),
            "val_internal_count": sum(1 for r in manifest_recs if r["split"] == "val_internal"),
            "stratum_counts": dict(sorted(Counter(r["stratum"] for r in manifest_recs).items())),
            "pool_counts": dict(sorted(Counter(r["source_pool"] for r in manifest_recs).items())),
            "records": manifest_recs,
        }
        zf.writestr("manifest.json", json.dumps(hn_manifest, indent=2, allow_nan=False))

    verify_res = verify_staged_pack(reg)
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8")) if AUDIT_JSON.is_file() else {}
    audit.update({
        "generated_at_epoch": int(time.time()),
        "patched_elapsed_sec": round(time.perf_counter() - t_all, 1),
        "verify": verify_res,
        "hard_negatives": {
            "zip_path": str(hn_zip),
            "zip_bytes": int(hn_zip.stat().st_size),
            "zip_sha256": sha256_file(hn_zip),
            "poison_purge_rule": "v2_pmax < 0.55 on all pools",
            "purged_counts": dict(purged),
            "total_records": hn_manifest["total_records"],
            "train_count": hn_manifest["train_count"],
            "val_internal_count": hn_manifest["val_internal_count"],
            "pool_counts": hn_manifest["pool_counts"],
            "stratum_counts": hn_manifest["stratum_counts"],
            "rejected_counts": {"chokepoint": dict(rej_cp), "survface": dict(rej_sf)},
        },
        "qa_sheets": [
            str(QA_DIR / "ffhq_clear_glasses_clean_qa.jpg"),
            str(QA_DIR / "ffhq_dark_shadow_clean_qa.jpg"),
            str(QA_DIR / "chokepoint_qa.jpg"),
            str(QA_DIR / "survface_qa.jpg"),
        ],
    })
    AUDIT_JSON.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    print("[PATCH V3.1 PASS]", json.dumps(verify_res, indent=2, allow_nan=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--patch-existing", action="store_true")
    args = ap.parse_args()

    reg, tr_fshas, tr_rshas = build_forbidden_registry()
    print(f"[FORBIDDEN] {reg.source_counts} | file_shas={len(reg.file_shas)} rgb256_shas={len(reg.rgb256_shas)} dhashes={reg._dhash_arr.size} groups={len(reg.groups)}", flush=True)

    if args.verify_only:
        res = verify_staged_pack(reg)
        print("[VERIFY-ONLY PASS]", json.dumps(res, indent=2, allow_nan=False), flush=True)
        return 0
    if args.patch_existing:
        return _patch_existing_pack(reg, tr_fshas, tr_rshas)

    t_all = time.perf_counter()
    from implementation import automatic_covering as ac_mod  # noqa: E402
    from implementation import covering_detector as cd_mod  # noqa: E402
    from implementation import runtime as rt_mod  # noqa: E402

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    v3_info = _build_v3_train_zip_and_internal_val(reg)
    v2_info = _copy_and_verify_v2_init()
    print(f"[V3+V2] v3_train.zip={v3_info['zip_bytes']/1e6:.2f}MB ({v3_info['train_records']} recs, {v3_info['internal_val_split']['count']} int-val) | v2_init={v2_info['bytes']/1e6:.2f}MB", flush=True)

    v2_model = cd_mod.load_frozen_detector(PROD_V2_PATH)
    rng = np.random.default_rng(SEED)

    ffhq_recs, rej_ffhq = _mine_ffhq(reg, tr_fshas, tr_rshas, ac_mod, v2_model, rng)
    asian_recs, rej_asian = _mine_asian(reg, tr_fshas, tr_rshas, ac_mod, rt_mod, v2_model, rng)
    cp_recs, rej_cp = _mine_chokepoint(100, reg, tr_fshas, tr_rshas, ac_mod, v2_model, rng, time_budget_sec=110.0)
    sf_target = 250 + max(0, 100 - len(cp_recs))
    sf_recs, rej_sf = _mine_survface(sf_target, reg, tr_fshas, tr_rshas, ac_mod, v2_model, rng)

    all_hn = ffhq_recs + asian_recs + sf_recs + cp_recs
    cp_val_q = min(10, len(cp_recs) // 10) if cp_recs else 0
    val_quotas = {
        "ffhq": 75,
        "asian": 30,
        "survface": 35 + (10 - cp_val_q),
        "chokepoint": cp_val_q,
    }
    _assign_subject_disjoint_splits(all_hn, val_quotas, rng)

    # Save QA contact sheets
    _save_contact_sheet([r["rgb256"] for r in ffhq_recs], QA_DIR / "ffhq_qa.jpg")
    _save_contact_sheet([r["rgb256"] for r in asian_recs], QA_DIR / "asian_qa.jpg")
    _save_contact_sheet([r["rgb256"] for r in (sf_recs[:60] + cp_recs[:40])], QA_DIR / "cctv_qa.jpg")

    # Package v31_hard_negatives.zip
    hn_zip = STAGE_DIR / "v31_hard_negatives.zip"
    manifest_recs: List[Dict[str, Any]] = []
    with zipfile.ZipFile(hn_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx, rec in enumerate(all_hn):
            img_rel = f"images/{rec['source_pool']}/{idx:05d}.jpg"
            img_bytes = _jpeg_q95_bytes(rec["rgb256"])
            zf.writestr(img_rel, img_bytes)
            valid_rel: Optional[str] = None
            if rec["valid01"] is not None:
                valid_rel = f"valid/{rec['source_pool']}/{idx:05d}.png"
                zf.writestr(valid_rel, _valid_png_bytes(rec["valid01"]))
            manifest_recs.append({
                "image": img_rel,
                "valid": valid_rel,
                "source_pool": rec["source_pool"],
                "stratum": rec["stratum"],
                "subject_id": rec["subject_id"],
                "split": rec["split"],
                "kind": "uncovered",
                "file_sha256": sha256_bytes(img_bytes),
                "orig_file_sha256": rec["file_sha256"],
                "rgb256_sha256": rec["rgb256_sha256"],
                "dhash": rec["dhash"],
                "v2_pmax": rec["v2_pmax"],
                "bface_px": rec["bface_px"],
                "clear_glasses": rec["clear_glasses"],
            })
        hn_manifest = {
            "format": "covering-detector-v31-hard-negatives",
            "seed": SEED,
            "total_records": len(manifest_recs),
            "train_count": sum(1 for r in manifest_recs if r["split"] == "train"),
            "val_internal_count": sum(1 for r in manifest_recs if r["split"] == "val_internal"),
            "stratum_counts": dict(sorted(Counter(r["stratum"] for r in manifest_recs).items())),
            "pool_counts": dict(sorted(Counter(r["source_pool"] for r in manifest_recs).items())),
            "records": manifest_recs,
        }
        zf.writestr("manifest.json", json.dumps(hn_manifest, indent=2, allow_nan=False))

    verify_res = verify_staged_pack(reg)
    audit = {
        "generated_at_epoch": int(time.time()),
        "seed": SEED,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "verify": verify_res,
        "v3_train": v3_info,
        "v2_prod_init": v2_info,
        "hard_negatives": {
            "zip_path": str(hn_zip),
            "zip_bytes": int(hn_zip.stat().st_size),
            "zip_sha256": sha256_file(hn_zip),
            "total_records": hn_manifest["total_records"],
            "train_count": hn_manifest["train_count"],
            "val_internal_count": hn_manifest["val_internal_count"],
            "pool_counts": hn_manifest["pool_counts"],
            "stratum_counts": hn_manifest["stratum_counts"],
            "rejected_counts": {
                "ffhq": dict(rej_ffhq),
                "asian": dict(rej_asian),
                "chokepoint": dict(rej_cp),
                "survface": dict(rej_sf),
            },
        },
        "qa_sheets": [
            str(QA_DIR / "ffhq_qa.jpg"),
            str(QA_DIR / "asian_qa.jpg"),
            str(QA_DIR / "cctv_qa.jpg"),
        ],
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    print("[CURATE V3.1 PASS]", json.dumps(verify_res, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
