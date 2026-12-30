"""Build deterministic, zero-leakage fresh 50/50 real face CCTV benchmark cohort.

Outputs:
  - outputs/exp_post_sr/fresh_cohort_50_50/gt_clean/<case_id>.png   (256x256 uint8 RGB)
  - outputs/exp_post_sr/fresh_cohort_50_50/degraded/<case_id>.png   (256x256 uint8 RGB)
  - outputs/exp_post_sr/fresh_cohort_50_50.json                     (provenance + audit)

Strictly serial single process, <=2 threads per library, BelowNormal priority on Windows.
Zero heavy restoration inference. Read-only on dataset/, checkpoints/, integrated_app/, research/.
"""
from __future__ import annotations

import os

for _env_key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "DGP_TORCH_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_key] = "2"

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import subprocess
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

cv2.setNumThreads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integrated_app.implementation import scrfd_detector
from integrated_app.implementation import v34_probe
from integrated_app.implementation.automatic_preparation import (
    detect_synthetic_censor_bar,
    structural_mosaic_prescreen,
)
from integrated_app.implementation.motion_blur import detect_motion_blur
from integrated_app.implementation.scanline_cleanup import (
    detect_scanlines,
    detect_vertical_moire,
)
from research.codeformer_restoration_v3 import degradations_v3

THESIS_TITLE = "Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City"
SCHEMA_VERSION = "post-sr-fresh-cohort-50-50-v1"
SEED = 20261230
CANVAS_SIZE = 256
DARK_LAB_L_THRESHOLD = 55.0
SEVERE_DARK_LAB_L_MIN = 12.0
SEVERE_DARK_LAB_L_MAX = 34.0
LOWLIGHT_NOISE_LAB_L_MAX = 54.0
CLEAN_CONTROL_MIN_LAB_L = 95.0
CLEAN_CONTROL_MAX_LAB_L = 175.0
CLEAN_CONTROL_MIN_SRC_DIM = 256
CLEAN_CONTROL_MIN_LAPLACIAN_VAR = 250.0

SOURCE_DIR = ROOT / "dataset" / "real_occlusion_review"
OUT_DIR = ROOT / "outputs" / "exp_post_sr" / "fresh_cohort_50_50"
GT_DIR = OUT_DIR / "gt_clean"
DEG_DIR = OUT_DIR / "degraded"
MANIFEST_PATH = ROOT / "outputs" / "exp_post_sr" / "fresh_cohort_50_50.json"

TARGET_TRACK_A = 50
TARGET_TRACK_B = 50
TARGET_CLEAN_CONTROLS = 2

REGIME_SCHEDULE: tuple[tuple[str, int], ...] = (
    ("severe_lowlight_cctv", 8),
    ("lowlight_noise", 7),
    ("joint_lowlight_blur_codec", 7),
    ("fine_pixelation", 6),
    ("medium_pixelation", 6),
    ("coarse_pixelation", 5),
    ("compound_jpeg_mosaic", 5),
    ("motion_blur", 3),
    ("heavy_codec_or_glare", 3),
)
assert sum(n for _, n in REGIME_SCHEDULE) == 50

FORBIDDEN_TOKENS: tuple[str, ...] = (
    "chokepoint",
    "survface",
    "qmul",
    "reserved_evaluation",
    "final_holdout",
    "p1e_s1",
)

MASKED_RE = re.compile(r"(?:-with-mask\.jpg$|^masked \(.*\)\.jpg$|^with_mask.*\.jpg$)", re.IGNORECASE)
UNMASKED_RE = re.compile(r"^unmasked \(.*\)\.jpg$", re.IGNORECASE)
SHA256_RE = re.compile(r"\b[0-9a-fA-F]{64}\b")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TEXT_SCAN_EXTS = {".json", ".csv", ".txt", ".md", ".py", ".yaml", ".yml"}
FILENAME_KEYS = {
    "source",
    "source_path",
    "source_file",
    "source_filename",
    "source_relpath",
    "image",
    "image_path",
    "filename",
    "file",
    "path",
    "relpath",
    "gt_relpath",
    "gt_clean_relpath",
    "degraded_relpath",
}
STEM_KEYS = {"source_stem", "identity_id"}


def _set_below_normal_priority() -> str:
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            if kernel32.SetPriorityClass(handle, 0x00004000):
                return "BelowNormal"
            return "set_failed"
        except Exception as exc:
            return f"error:{type(exc).__name__}"
    return "n/a"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _get_git_head() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return res.stdout.strip()
    except Exception as exc:
        return f"unknown:{type(exc).__name__}"


def _mean_lab_l(rgb_u8: np.ndarray) -> float:
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    return float(lab[..., 0].mean())


def _extract_basename(val: str) -> str | None:
    s = val.strip().strip('"').strip("'")
    if not s or "\n" in s or len(s) > 400:
        return None
    name = PureWindowsPath(s).name if "\\" in s else PurePosixPath(s).name
    return name.lower() if name else None


def _looks_like_image_name(val: str) -> bool:
    name = _extract_basename(val)
    if not name:
        return False
    return Path(name).suffix.lower() in IMAGE_EXTS


def _register_image_name(name: str, basenames: set[str], stems: set[str]) -> None:
    nl = name.lower()
    basenames.add(nl)
    stem = Path(nl).stem.lower()
    if stem:
        stems.add(stem)


def _collect_from_obj(
    obj: Any,
    basenames: set[str],
    stems: set[str],
    hashes: set[str],
    *,
    strict_image_ext: bool = False,
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if isinstance(v, str):
                if "sha256" in kl or kl.endswith("_hash") or kl == "hash":
                    for m in SHA256_RE.findall(v):
                        hashes.add(m.lower())
                if kl in STEM_KEYS:
                    nm = _extract_basename(v)
                    if nm:
                        stem = Path(nm).stem.lower() if Path(nm).suffix.lower() in IMAGE_EXTS else nm.lower()
                        if stem:
                            stems.add(stem)
                if kl in FILENAME_KEYS or "source" in kl or "image" in kl or "filename" in kl:
                    nm = _extract_basename(v)
                    if nm and (not strict_image_ext or Path(nm).suffix.lower() in IMAGE_EXTS):
                        if Path(nm).suffix.lower() in IMAGE_EXTS:
                            _register_image_name(nm, basenames, stems)
                        else:
                            basenames.add(nm)
                if _looks_like_image_name(v):
                    nm = _extract_basename(v)
                    if nm:
                        _register_image_name(nm, basenames, stems)
                for m in SHA256_RE.findall(v):
                    hashes.add(m.lower())
            else:
                _collect_from_obj(v, basenames, stems, hashes, strict_image_ext=strict_image_ext)
    elif isinstance(obj, list):
        for item in obj:
            _collect_from_obj(item, basenames, stems, hashes, strict_image_ext=strict_image_ext)
    elif isinstance(obj, str):
        if _looks_like_image_name(obj):
            nm = _extract_basename(obj)
            if nm:
                _register_image_name(nm, basenames, stems)
        for m in SHA256_RE.findall(obj):
            hashes.add(m.lower())


def _add_unique_path(path: Path, bucket: list[Path], seen: set[str]) -> None:
    if not path.is_file():
        return
    key = os.path.normcase(os.path.abspath(path))
    if key in seen:
        return
    seen.add(key)
    bucket.append(path)


def _discover_exclusion_sources() -> tuple[list[Path], list[Path], list[Path]]:
    """Return (visual_cases_12_files, train_and_prior_manifests, final_or_reserved_files)."""
    seen: set[str] = set()
    visual_12_files: list[Path] = []
    train_prior_files: list[Path] = []
    final_reserved_files: list[Path] = []

    # Required explicit prior cohort manifests
    required_prior = [
        ROOT / "outputs" / "e2e_100case_audit" / "cohort_100_manifest.json",
        ROOT / "outputs" / "exp_post_sr" / "cohort_14" / "manifest.json",
        ROOT / "outputs" / "pixelation_ablation_v1" / "cohort_manifest.json",
    ]
    for p in required_prior:
        if not p.is_file():
            raise FileNotFoundError(f"Required exclusion manifest missing: {p}")
        _add_unique_path(p, train_prior_files, seen)

    # All outputs/**/visual_cases_12.json
    outputs_root = ROOT / "outputs"
    vc_list = sorted(outputs_root.rglob("visual_cases_12.json"))
    if not vc_list:
        raise FileNotFoundError("Expected at least one outputs/**/visual_cases_12.json file.")
    for p in vc_list:
        _add_unique_path(p, visual_12_files, seen)

    # All dataset/detector_*/manifest.json and annotations.json
    dataset_root = ROOT / "dataset"
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root missing: {dataset_root}")
    for ddir in sorted(dataset_root.glob("detector_*")):
        if not ddir.is_dir():
            continue
        for fn in ("manifest.json", "annotations.json"):
            _add_unique_path(ddir / fn, train_prior_files, seen)

    # All other top-level and 1-level-deep dataset/* manifests (excluding real_occlusion_review/thumbnails128x128)
    for ext in ("*.json", "*.csv"):
        for p in sorted(dataset_root.glob(ext)):
            _add_unique_path(p, train_prior_files, seen)
    for subdir in sorted(dataset_root.iterdir()):
        if not subdir.is_dir() or subdir.name in ("thumbnails128x128", "real_occlusion_review"):
            continue
        for ext in ("*.json", "*.csv"):
            for p in sorted(subdir.glob(ext)):
                _add_unique_path(p, train_prior_files, seen)

    # Any *final* or *reserved_evaluation* files across dataset/, research/, integrated_app/, scripts/
    skip_dirs = {"__pycache__", "node_modules", ".git", "thumbnails128x128", "real_occlusion_review", "venv"}
    for root_name in ("dataset", "research", "integrated_app", "scripts"):
        base = ROOT / root_name
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for fname in sorted(filenames):
                low = fname.lower()
                if "final" in low or "reserved_evaluation" in low:
                    p = Path(dirpath) / fname
                    if p.suffix.lower() in TEXT_SCAN_EXTS:
                        _add_unique_path(p, final_reserved_files, seen)

    return visual_12_files, train_prior_files, final_reserved_files


def _scan_manifest_file(
    p: Path,
    basenames: set[str],
    stems: set[str],
    hashes: set[str],
    *,
    is_extra_text: bool = False,
) -> None:
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    if p.suffix.lower() == ".json":
        try:
            obj = json.loads(text)
            _collect_from_obj(obj, basenames, stems, hashes, strict_image_ext=is_extra_text)
            return
        except json.JSONDecodeError:
            if not is_extra_text:
                raise
    elif p.suffix.lower() == ".csv":
        for row in csv.reader(text.splitlines()):
            for cell in row:
                _collect_from_obj(cell, basenames, stems, hashes, strict_image_ext=True)
        return
    for m in SHA256_RE.findall(text):
        hashes.add(m.lower())
    for img_m in re.findall(r"[A-Za-z0-9_() .\-]+\.(?:jpg|jpeg|png|bmp|webp|tif|tiff)\b", text, re.IGNORECASE):
        nm = _extract_basename(img_m)
        if nm:
            _register_image_name(nm, basenames, stems)


def _build_exclusion_pools() -> dict[str, Any]:
    visual_files, train_prior_files, final_files = _discover_exclusion_sources()

    vc_bases: set[str] = set()
    vc_stems: set[str] = set()
    vc_shas: set[str] = set()
    for p in visual_files:
        _scan_manifest_file(p, vc_bases, vc_stems, vc_shas, is_extra_text=False)

    tp_bases: set[str] = set()
    tp_stems: set[str] = set()
    tp_shas: set[str] = set()
    for p in train_prior_files:
        _scan_manifest_file(p, tp_bases, tp_stems, tp_shas, is_extra_text=False)
    for p in final_files:
        _scan_manifest_file(p, tp_bases, tp_stems, tp_shas, is_extra_text=True)

    # Raw CCTV holdout dirs (same policy as build_e2e_100case_cohort.py)
    cctv_files_checked = 0
    for cdir in (ROOT / "dataset" / "cctv_chokepoint_raw_v1", ROOT / "dataset" / "cctv_survface_raw"):
        if not cdir.is_dir():
            continue
        for dirpath, _, filenames in os.walk(cdir):
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                if fp.suffix.lower() in IMAGE_EXTS:
                    cctv_files_checked += 1
                    _register_image_name(fname, tp_bases, tp_stems)
                    if cctv_files_checked <= 2000:
                        tp_shas.add(_sha256_file(fp))

    return {
        "visual_files": [p.relative_to(ROOT).as_posix() for p in visual_files],
        "train_prior_files": [p.relative_to(ROOT).as_posix() for p in train_prior_files],
        "final_files": [p.relative_to(ROOT).as_posix() for p in final_files],
        "cctv_files_checked": cctv_files_checked,
        "vc_bases": vc_bases,
        "vc_stems": vc_stems,
        "vc_shas": vc_shas,
        "tp_bases": tp_bases,
        "tp_stems": tp_stems,
        "tp_shas": tp_shas,
        "all_bases": vc_bases | tp_bases,
        "all_stems": vc_stems | tp_stems,
        "all_shas": vc_shas | tp_shas,
    }


def _has_forbidden_token(text: str) -> list[str]:
    low = text.lower()
    return [tok for tok in FORBIDDEN_TOKENS if tok in low]


def _load_rgb_upright(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def _create_scrfd_ort_backend_2t():
    """Load SCRFD det_2.5g.onnx with strict hash verification and intra_op_num_threads=2."""
    model_path = scrfd_detector._resolve_scrfd_model_path()
    if model_path is None:
        raise RuntimeError("SCRFD det_2.5g.onnx missing or failed SHA-256 integrity verification.")
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = tuple(o.name for o in sess.get_outputs())
    if len(out_names) != 9:
        raise RuntimeError(f"Unexpected SCRFD output count: {len(out_names)}")
    return ("ort", sess, in_name, out_names)


def _detect_faces_with_backend(backend, rgb: np.ndarray) -> list[dict[str, Any]]:
    """Multi-pass SCRFD scan matching build_e2e_100case_cohort.py using 2-thread backend."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    img_h, img_w = bgr.shape[:2]
    if min(img_w, img_h) < 16:
        return []

    all_d: list[np.ndarray] = []
    all_k: list[np.ndarray] = []

    def _add(d: np.ndarray, k: np.ndarray, bias: float) -> None:
        if len(d) > 0:
            d2 = d.copy()
            d2[:, 4] = np.clip(d2[:, 4] + bias, 0.0, 1.0)
            all_d.append(d2)
            all_k.append(k)

    p0 = scrfd_detector._detect_raw(backend, bgr, score_thresh=0.40)
    if p0 is None:
        return []
    d0, k0 = p0
    _add(d0, k0, 0.02)
    max_sc = float(d0[:, 4].max()) if len(d0) > 0 else 0.0

    if max_sc < 0.72:
        p1 = scrfd_detector._detect_on_padded(backend, bgr, pad_frac=0.50, score_thresh=0.40)
        if p1 is not None:
            d1, k1 = p1
            _add(d1, k1, 0.0)
            if len(d1) > 0:
                max_sc = max(max_sc, float(d1[:, 4].max()))

    if max_sc < 0.65:
        sigma = max(1.8, 0.012 * max(img_w, img_h))
        sm = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
        p1s = scrfd_detector._detect_on_padded(backend, sm, pad_frac=0.50, score_thresh=0.35)
        if p1s is not None:
            d1s, k1s = p1s
            _add(d1s, k1s, -0.02)
            if len(d1s) > 0:
                max_sc = max(max_sc, float(d1s[:, 4].max()))

    if max_sc < 0.55:
        lifted = cv2.LUT(bgr, scrfd_detector._gamma_lut())
        p2 = scrfd_detector._detect_raw(backend, lifted, score_thresh=0.30)
        if p2 is not None:
            d2, k2 = p2
            _add(d2, k2, -0.04)

    if not all_d:
        return []

    dets = np.vstack(all_d)
    kpss = np.vstack(all_k)
    keep = scrfd_detector._nms(dets, thresh=0.35)
    dets, kpss = dets[keep], kpss[keep]

    records: list[dict[str, Any]] = []
    for i in range(len(dets)):
        x1, y1, x2, y2, sc = [float(v) for v in dets[i]]
        if not all(map(math.isfinite, (x1, y1, x2, y2, sc))) or sc <= 0.0:
            continue
        left = max(0, int(math.floor(x1)))
        forehead_pad = max(0.0, 0.015 * max(0.0, y2 - y1))
        top = max(0, int(math.floor(y1 - forehead_pad)))
        right = min(img_w, int(math.ceil(x2)))
        bottom = min(img_h, int(math.ceil(y2)))
        bw, bh = right - left, bottom - top
        if min(bw, bh) < 16:
            continue
        records.append({"box": [left, top, bw, bh], "score": round(float(sc), 4)})
    return records


def _square_crop_from_box(img_w: int, img_h: int, box: list[int], margin_ratio: float) -> list[int]:
    x, y, bw, bh = map(float, box)
    cx = x + 0.5 * bw
    cy = y + 0.5 * bh
    max_side = min(img_w, img_h)
    side = int(round(max(bw, bh) * (1.0 + 2.0 * margin_ratio)))
    side = max(min(96, max_side), min(side, max_side))
    left = max(0, min(img_w - side, int(round(cx - 0.5 * side))))
    top = max(0, min(img_h - side, int(round(cy - 0.5 * side))))
    return [int(left), int(top), int(side), int(side)]


def _extract_clean_scrfd_crop(backend, rgb: np.ndarray) -> tuple[np.ndarray, list[int], dict[str, Any]] | None:
    """Return cleanly centered 256x256 RGB crop from SCRFD, or None if invalid/non-face."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    img_h, img_w = rgb.shape[:2]
    if min(img_w, img_h) < 96:
        return None
    # Reject flat/corrupted frames
    if float(rgb.std()) < 10.0:
        return None

    faces = _detect_faces_with_backend(backend, rgb)
    if not faces:
        return None
    best = max(faces, key=lambda r: (float(r["score"]), r["box"][2] * r["box"][3]))
    if float(best["score"]) < 0.45:
        return None
    bw, bh = best["box"][2], best["box"][3]
    if min(bw, bh) < 40:
        return None

    crop_box = _square_crop_from_box(img_w, img_h, best["box"], scrfd_detector.AUTO_CROP_MARGIN_RATIO)
    x, y, s, _ = crop_box
    if s < 64:
        return None
    patch = rgb[y : y + s, x : x + s]
    out_256 = np.asarray(
        Image.fromarray(patch).resize((CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    ).copy()
    if out_256.shape != (CANVAS_SIZE, CANVAS_SIZE, 3) or float(out_256.std()) < 10.0:
        return None
    return out_256, crop_box, {"det_score": float(best["score"]), "num_faces": len(faces), "det_box": best["box"]}


def _save_png_rgb256(path: Path, arr: np.ndarray) -> str:
    if not (isinstance(arr, np.ndarray) and arr.dtype == np.uint8 and arr.shape == (CANVAS_SIZE, CANVAS_SIZE, 3)):
        raise ValueError(f"Expected uint8 (256,256,3) for {path.name}, got {arr.shape} {arr.dtype}")
    Image.fromarray(arr, mode="RGB").save(path, format="PNG", compress_level=6, optimize=False)
    return _sha256_file(path)


def _json_safe_targets(targets: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in targets.items():
        if k in ("x_struct_clean_256", "x_photo_tgt_256", "blur_mask", "landmarks_256"):
            continue
        if isinstance(v, (bool, int, str)) or v is None:
            out[k] = v
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite degradation meta value for {k}: {v}")
            out[k] = round(fv, 6)
        elif isinstance(v, np.integer):
            out[k] = int(v)
        elif isinstance(v, np.bool_):
            out[k] = bool(v)
    return out


def _apply_severe_lowlight_cctv(gt_256: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic severe low-light CCTV exposure with mean Lab L strictly in [12.0, 34.0]."""
    f0 = degradations_v3._to_f32(gt_256)
    gamma = float(rng.uniform(1.35, 2.05))
    target_l = float(rng.uniform(16.0, 30.0))
    jpeg_q = int(rng.integers(45, 66))
    noise_seed = int(rng.integers(0, 2**31 - 1))

    f_pow = np.power(np.clip(f0, 0.0, 1.0), gamma)

    # Binary search gain so noise-free darkened image lands right at target_l
    lo, hi = 0.005, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        l_mid = _mean_lab_l(degradations_v3._to_u8(np.clip(f_pow * mid, 0.0, 1.0)))
        if l_mid < target_l:
            lo = mid
        else:
            hi = mid
    gain = 0.5 * (lo + hi)

    def _render(g: float) -> tuple[np.ndarray, float, float]:
        nrng = np.random.default_rng(noise_seed)
        f_dark = np.clip(f_pow * g, 0.0, 1.0)
        f_noisy, nsig = degradations_v3._add_sensor_noise(
            f_dark, nrng, 0.008, 0.025, poisson=True, chroma_boost=1.40
        )
        u8 = degradations_v3._jpeg_compress(degradations_v3._to_u8(f_noisy), jpeg_q, subsampling=2)
        return u8, nsig, _mean_lab_l(u8)

    out_u8, nsig, lab_l = _render(gain)
    # Deterministic safety trim if sensor noise or JPEG quantization nudged L outside [12.0, 34.0]
    retries = 0
    while not (SEVERE_DARK_LAB_L_MIN <= lab_l <= SEVERE_DARK_LAB_L_MAX) and retries < 12:
        retries += 1
        if lab_l > SEVERE_DARK_LAB_L_MAX:
            gain *= 0.84
        else:
            gain = min(1.0, gain * 1.18 + 0.01)
        out_u8, nsig, lab_l = _render(gain)

    if not (SEVERE_DARK_LAB_L_MIN <= lab_l <= SEVERE_DARK_LAB_L_MAX):
        raise RuntimeError(f"severe_lowlight_cctv failed Lab L bound [12,34]: got {lab_l:.3f}")

    return out_u8, {
        "operator": "severe_lowlight_cctv(gamma+gain+shot_read_noise+jpeg)",
        "gamma": round(gamma, 4),
        "gain": round(gain, 5),
        "target_lab_l": round(target_l, 3),
        "noise_sigma": round(float(nsig), 6),
        "jpeg_quality": jpeg_q,
        "gain_trim_retries": retries,
    }


def _apply_regime_case(
    gt_256: np.ndarray,
    regime: str,
    slot_in_regime: int,
    case_seed: int,
    gt_path: Path,
    deg_path: Path,
) -> tuple[str, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(int(case_seed))

    if regime == "severe_lowlight_cctv":
        deg_u8, meta = _apply_severe_lowlight_cctv(gt_256, rng)
        meta["seed_used"] = int(case_seed)
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, meta

    if regime == "lowlight_noise":
        deg_u8, _, _, _, targets = degradations_v3.generate_cctv_pair(
            gt_256,
            regime="lowlight_sensor_noise",
            seed=case_seed,
            apply_geometry=False,
            calibration="v34",
        )
        meta = _json_safe_targets(targets)
        meta["operator"] = "generate_cctv_pair(lowlight_sensor_noise, calibration=v34)"
        meta["seed_used"] = int(case_seed)
        lab_l = _mean_lab_l(deg_u8)
        gain_factor = 1.0
        gain_adjusted = False
        if lab_l >= LOWLIGHT_NOISE_LAB_L_MAX:
            gain_adjusted = True
            f_deg = degradations_v3._to_f32(deg_u8)
            target_l = float(rng.uniform(34.0, 49.0))
            lo, hi = 0.05, 1.0
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                lm = _mean_lab_l(degradations_v3._to_u8(np.clip(f_deg * mid, 0.0, 1.0)))
                if lm < target_l:
                    lo = mid
                else:
                    hi = mid
            gain_factor = 0.5 * (lo + hi)
            deg_u8 = degradations_v3._to_u8(np.clip(f_deg * gain_factor, 0.0, 1.0))
            lab_l = _mean_lab_l(deg_u8)
            while lab_l >= LOWLIGHT_NOISE_LAB_L_MAX and gain_factor > 0.02:
                gain_factor *= 0.90
                deg_u8 = degradations_v3._to_u8(np.clip(f_deg * gain_factor, 0.0, 1.0))
                lab_l = _mean_lab_l(deg_u8)
        if lab_l >= LOWLIGHT_NOISE_LAB_L_MAX:
            raise RuntimeError(f"lowlight_noise failed Lab L < {LOWLIGHT_NOISE_LAB_L_MAX}: got {lab_l:.3f}")
        meta["gain_adjusted_for_dark_bound"] = gain_adjusted
        meta["gain_factor"] = round(float(gain_factor), 5)
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, meta

    if regime == "joint_lowlight_blur_codec":
        deg_u8, _, _, _, targets = degradations_v3.generate_cctv_pair(
            gt_256,
            regime="joint_lowlight_blur_codec",
            seed=case_seed,
            apply_geometry=False,
            calibration="v34",
        )
        meta = _json_safe_targets(targets)
        meta["operator"] = "generate_cctv_pair(joint_lowlight_blur_codec, calibration=v34)"
        meta["seed_used"] = int(case_seed)
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, meta

    if regime == "fine_pixelation":
        phi_x = int(rng.integers(1, 4))
        phi_y = int(rng.integers(1, 4))
        deg_u8 = degradations_v3._apply_mosaic_with_phase(gt_256, period=4.0, phi_x=float(phi_x), phi_y=float(phi_y))
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, {
            "operator": "_apply_mosaic_with_phase",
            "period_px": 4.0,
            "phi_x": phi_x,
            "phi_y": phi_y,
            "seed_used": int(case_seed),
        }

    if regime == "medium_pixelation":
        phi_x = int(rng.integers(1, 8))
        phi_y = int(rng.integers(1, 8))
        deg_u8 = degradations_v3._apply_mosaic_with_phase(gt_256, period=8.0, phi_x=float(phi_x), phi_y=float(phi_y))
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, {
            "operator": "_apply_mosaic_with_phase",
            "period_px": 8.0,
            "phi_x": phi_x,
            "phi_y": phi_y,
            "seed_used": int(case_seed),
        }

    if regime == "coarse_pixelation":
        period = float(rng.choice([12.0, 14.0, 16.0]))
        phi_hi = int(round(period))
        phi_x = int(rng.integers(1, phi_hi))
        phi_y = int(rng.integers(1, phi_hi))
        deg_u8 = degradations_v3._apply_mosaic_with_phase(gt_256, period=period, phi_x=float(phi_x), phi_y=float(phi_y))
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, {
            "operator": "_apply_mosaic_with_phase",
            "period_px": period,
            "phi_x": phi_x,
            "phi_y": phi_y,
            "seed_used": int(case_seed),
        }

    if regime == "compound_jpeg_mosaic":
        period = float(rng.choice([6.0, 7.0, 8.0]))
        phi_hi = int(round(period))
        phi_x = int(rng.integers(1, phi_hi))
        phi_y = int(rng.integers(1, phi_hi))
        mos_u8 = degradations_v3._apply_mosaic_with_phase(gt_256, period=period, phi_x=float(phi_x), phi_y=float(phi_y))
        deg_u8 = degradations_v3._jpeg_compress(mos_u8, 30, subsampling=2)
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, {
            "operator": "_apply_mosaic_with_phase+jpeg_q30",
            "period_px": period,
            "phi_x": phi_x,
            "phi_y": phi_y,
            "jpeg_quality": 30,
            "seed_used": int(case_seed),
        }

    if regime == "motion_blur":
        deg_u8, _, _, _, targets = degradations_v3.generate_cctv_pair(
            gt_256,
            regime="directional_motion_blur",
            seed=case_seed,
            apply_geometry=False,
            calibration="v34",
        )
        meta = _json_safe_targets(targets)
        meta["operator"] = "generate_cctv_pair(directional_motion_blur, calibration=v34)"
        meta["seed_used"] = int(case_seed)
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, meta

    if regime == "heavy_codec_or_glare":
        src_regime = "compound_cctv_codec" if slot_in_regime < 2 else "haze_colorcast_glare"
        submode = "heavy_codec" if slot_in_regime < 2 else "glare_or_scanlines"
        deg_u8, _, _, _, targets = degradations_v3.generate_cctv_pair(
            gt_256,
            regime=src_regime,
            seed=case_seed,
            apply_geometry=False,
            calibration="v34",
        )
        meta = _json_safe_targets(targets)
        meta["submode"] = submode
        meta["operator"] = f"generate_cctv_pair({src_regime}, calibration=v34)"
        meta["seed_used"] = int(case_seed)
        deg_sha = _save_png_rgb256(deg_path, deg_u8)
        return deg_sha, deg_u8, meta

    if regime == "clean_control":
        shutil.copyfile(gt_path, deg_path)
        gt_sha = _sha256_file(gt_path)
        deg_sha = _sha256_file(deg_path)
        if deg_sha != gt_sha:
            raise RuntimeError(f"clean_control bit-exact copy mismatch for {gt_path.name}")
        return deg_sha, gt_256.copy(), {
            "operator": "bit_exact_copy",
            "bit_exact": True,
            "seed_used": int(case_seed),
        }

    raise ValueError(f"Unknown regime: {regime}")


def _build_candidate_pools(excl: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"Missing source directory: {SOURCE_DIR}")

    stats = {
        "total_source_files": 0,
        "matched_unmasked_pattern": 0,
        "matched_masked_pattern": 0,
        "excluded_by_forbidden_token": 0,
        "excluded_by_basename": 0,
        "excluded_by_stem": 0,
        "excluded_by_sha256": 0,
        "excluded_duplicate_pool_sha256": 0,
        "excluded_duplicate_pool_stem": 0,
        "skipped_unreadable_or_no_clean_face": 0,
    }

    unmasked_pool: list[dict[str, Any]] = []
    masked_pool: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    seen_stem: set[str] = set()

    all_files = sorted((p for p in SOURCE_DIR.iterdir() if p.is_file()), key=lambda p: p.name)
    stats["total_source_files"] = len(all_files)

    for fp in all_files:
        name = fp.name
        is_masked = bool(MASKED_RE.search(name))
        is_unmasked = bool(UNMASKED_RE.search(name))
        if not is_masked and not is_unmasked:
            continue
        if is_masked and is_unmasked:
            raise RuntimeError(f"Ambiguous masked/unmasked filename: {name}")
        if is_masked:
            stats["matched_masked_pattern"] += 1
        else:
            stats["matched_unmasked_pattern"] += 1

        if _has_forbidden_token(name):
            stats["excluded_by_forbidden_token"] += 1
            continue
        nl = name.lower()
        stem = fp.stem.lower()
        if nl in excl["all_bases"]:
            stats["excluded_by_basename"] += 1
            continue
        if stem in excl["all_stems"]:
            stats["excluded_by_stem"] += 1
            continue
        sha = _sha256_file(fp)
        if sha in excl["all_shas"]:
            stats["excluded_by_sha256"] += 1
            continue
        if sha in seen_sha:
            stats["excluded_duplicate_pool_sha256"] += 1
            continue
        if stem in seen_stem:
            stats["excluded_duplicate_pool_stem"] += 1
            continue
        seen_sha.add(sha)
        seen_stem.add(stem)

        entry = {
            "path": fp,
            "source_relpath": fp.relative_to(ROOT).as_posix(),
            "filename": name,
            "stem": stem,
            "sha256": sha,
            "is_masked": is_masked,
        }
        if is_masked:
            masked_pool.append(entry)
        else:
            unmasked_pool.append(entry)

    return unmasked_pool, masked_pool, stats


def _laplacian_var_256(rgb_u8: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _assess_clean_control_candidate(rgb_256: np.ndarray) -> tuple[bool, dict[str, Any]]:
    """Run lightweight production clean-control fast-path checks (zero CodeFormer load)."""
    probe = v34_probe.probe_v34(rgb_256, include_photo=True)
    is_v34_clean = v34_probe.is_clean_control_probe(probe)
    if not is_v34_clean:
        return False, {"v34_is_clean_control": False, "v34_probe": probe}

    censor_mask, _ = detect_synthetic_censor_bar(rgb_256)
    if censor_mask is not None:
        return False, {"v34_is_clean_control": True, "censor_bar": True, "v34_probe": probe}

    prescreen = structural_mosaic_prescreen(rgb_256, rgb_256, None, v34_probe=probe)
    prescreen_bad = bool(
        prescreen is None
        or prescreen.get("need_heavy_mosaic")
        or prescreen.get("any_suspected")
        or prescreen.get("blk_noise")
        or prescreen.get("irr_hint")
        or prescreen.get("paste_hint")
    )
    if prescreen_bad:
        return False, {"v34_is_clean_control": True, "prescreen_clean": False, "v34_probe": probe}

    if detect_scanlines(rgb_256) is not None:
        return False, {"v34_is_clean_control": True, "scanlines": True, "v34_probe": probe}
    if detect_vertical_moire(rgb_256) is not None:
        return False, {"v34_is_clean_control": True, "vertical_moire": True, "v34_probe": probe}
    if detect_motion_blur(rgb_256) is not None:
        return False, {"v34_is_clean_control": True, "motion_blur": True, "v34_probe": probe}

    return True, {
        "v34_is_clean_control": True,
        "prescreen_clean": True,
        "censor_bar": False,
        "scanlines": False,
        "vertical_moire": False,
        "motion_blur": False,
        "clean_fast_path_expected": True,
        "v34_probe": probe,
    }


def _select_clean_face_crops(
    pool: list[dict[str, Any]],
    target: int,
    rng: np.random.Generator,
    backend,
    stats: dict[str, int],
    *,
    used_gt_shas: set[str],
    min_lab_l: float | None = None,
    max_lab_l: float | None = None,
    min_src_dim: int | None = None,
    min_laplacian_var: float | None = None,
    require_clean_control: bool = False,
) -> list[dict[str, Any]]:
    order = rng.permutation(len(pool))
    selected: list[dict[str, Any]] = []
    for idx in order:
        if len(selected) >= target:
            break
        entry = pool[int(idx)]
        try:
            rgb = _load_rgb_upright(entry["path"])
        except Exception:
            stats["skipped_unreadable_or_no_clean_face"] += 1
            continue
        src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])
        if min_src_dim is not None and min(src_h, src_w) < min_src_dim:
            continue
        crop_res = _extract_clean_scrfd_crop(backend, rgb)
        if crop_res is None:
            stats["skipped_unreadable_or_no_clean_face"] += 1
            continue
        gt_256, crop_box, crop_meta = crop_res
        gt_l = _mean_lab_l(gt_256)
        if min_lab_l is not None and gt_l < min_lab_l:
            continue
        if max_lab_l is not None and gt_l > max_lab_l:
            continue
        lap_var: float | None = None
        if min_laplacian_var is not None:
            lap_var = _laplacian_var_256(gt_256)
            if lap_var < min_laplacian_var:
                continue
        clean_meta: dict[str, Any] | None = None
        if require_clean_control:
            ok_cc, clean_meta = _assess_clean_control_candidate(gt_256)
            if not ok_cc:
                continue
        # Ensure unique 256x256 PNG byte hash across cohort
        pix_sha = hashlib.sha256(gt_256.tobytes()).hexdigest()
        if pix_sha in used_gt_shas:
            continue
        used_gt_shas.add(pix_sha)
        item = dict(entry)
        item["gt_256"] = gt_256
        item["gt_mean_lab_l"] = gt_l
        item["src_hw"] = [src_h, src_w]
        item["laplacian_var"] = round(lap_var if lap_var is not None else _laplacian_var_256(gt_256), 4)
        item["clean_control_meta"] = clean_meta
        item["crop_box"] = crop_box
        item["crop_meta"] = crop_meta
        selected.append(item)

    if len(selected) < target:
        raise RuntimeError(
            f"Insufficient clean SCRFD face crops: needed {target}, got {len(selected)} "
            f"(min_lab_l={min_lab_l}, max_lab_l={max_lab_l}, min_src_dim={min_src_dim}, "
            f"min_laplacian_var={min_laplacian_var}, require_clean_control={require_clean_control})"
        )
    return selected


def _expand_regime_schedule() -> list[tuple[str, int]]:
    expanded: list[tuple[str, int]] = []
    for regime, count in REGIME_SCHEDULE:
        for slot in range(count):
            expanded.append((regime, slot))
    assert len(expanded) == 50
    return expanded


def main() -> int:
    prio_status = _set_below_normal_priority()
    try:
        import torch

        torch.set_num_threads(2)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except ImportError:
        pass

    print(f"[fresh_50_50] seed={SEED} priority={prio_status} root={ROOT}")
    excl = _build_exclusion_pools()
    print(
        f"[exclusion] visual_12_files={len(excl['visual_files'])} "
        f"train_prior_files={len(excl['train_prior_files'])} "
        f"final_files={len(excl['final_files'])} "
        f"excl_bases={len(excl['all_bases'])} excl_stems={len(excl['all_stems'])} excl_shas={len(excl['all_shas'])}"
    )

    unmasked_pool, masked_pool, pool_stats = _build_candidate_pools(excl)
    print(
        f"[pool] unmasked_eligible={len(unmasked_pool)} masked_eligible={len(masked_pool)} "
        f"excl_base={pool_stats['excluded_by_basename']} excl_stem={pool_stats['excluded_by_stem']} "
        f"excl_sha={pool_stats['excluded_by_sha256']} dup_sha={pool_stats['excluded_duplicate_pool_sha256']}"
    )

    rng = np.random.default_rng(SEED)
    scrfd_backend = _create_scrfd_ort_backend_2t()
    used_gt_pix_shas: set[str] = set()

    # Sample Track A (50 unmasked), remaining unmasked for sharp Clean Controls (2), and Track B (50 masked)
    track_a_items = _select_clean_face_crops(
        unmasked_pool, TARGET_TRACK_A, rng, scrfd_backend, pool_stats, used_gt_shas=used_gt_pix_shas
    )
    used_unmasked_shas = {it["sha256"] for it in track_a_items}
    cc_pool = [e for e in unmasked_pool if e["sha256"] not in used_unmasked_shas]
    clean_control_items = _select_clean_face_crops(
        cc_pool,
        TARGET_CLEAN_CONTROLS,
        rng,
        scrfd_backend,
        pool_stats,
        used_gt_shas=used_gt_pix_shas,
        min_lab_l=CLEAN_CONTROL_MIN_LAB_L,
        max_lab_l=CLEAN_CONTROL_MAX_LAB_L,
        min_src_dim=CLEAN_CONTROL_MIN_SRC_DIM,
        min_laplacian_var=CLEAN_CONTROL_MIN_LAPLACIAN_VAR,
        require_clean_control=True,
    )
    track_b_items = _select_clean_face_crops(
        masked_pool, TARGET_TRACK_B, rng, scrfd_backend, pool_stats, used_gt_shas=used_gt_pix_shas
    )

    # Prepare clean output dirs
    GT_DIR.mkdir(parents=True, exist_ok=True)
    DEG_DIR.mkdir(parents=True, exist_ok=True)
    for stale_dir in (GT_DIR, DEG_DIR):
        for stale in stale_dir.glob("*.png"):
            stale.unlink()

    schedule = _expand_regime_schedule()
    cases: list[dict[str, Any]] = []
    per_regime_counts: dict[str, dict[str, int]] = {
        r: {"track_a": 0, "track_b": 0, "clean_controls": 0} for r, _ in REGIME_SCHEDULE
    }
    per_regime_counts["clean_control"] = {"track_a": 0, "track_b": 0, "clean_controls": 0}

    groups = (
        ("track_a", "ta", track_a_items, schedule, 0),
        ("track_b", "tb", track_b_items, schedule, 1000),
        ("clean_controls", "cc", clean_control_items, [("clean_control", i) for i in range(TARGET_CLEAN_CONTROLS)], 2000),
    )

    for track_name, prefix, items, track_sched, seed_offset in groups:
        for idx0, (item, (regime, slot_in_regime)) in enumerate(zip(items, track_sched)):
            idx1 = idx0 + 1
            case_id = f"{prefix}_{idx1:02d}"
            case_seed = SEED + seed_offset + idx1
            gt_256 = item["gt_256"]

            gt_path = GT_DIR / f"{case_id}.png"
            deg_path = DEG_DIR / f"{case_id}.png"
            gt_sha = _save_png_rgb256(gt_path, gt_256)
            deg_sha, deg_256, deg_meta = _apply_regime_case(
                gt_256, regime, slot_in_regime, case_seed, gt_path, deg_path
            )

            # Re-verify emitted PNGs are valid 256x256 RGB
            for p_chk in (gt_path, deg_path):
                with Image.open(p_chk) as chk:
                    if chk.mode != "RGB" or chk.size != (CANVAS_SIZE, CANVAS_SIZE):
                        raise RuntimeError(f"Invalid PNG {p_chk}: mode={chk.mode} size={chk.size}")

            gt_l = _mean_lab_l(gt_256)
            deg_l = _mean_lab_l(deg_256)
            is_dark = bool(deg_l < DARK_LAB_L_THRESHOLD)

            if regime == "severe_lowlight_cctv":
                assert SEVERE_DARK_LAB_L_MIN <= deg_l <= SEVERE_DARK_LAB_L_MAX, (
                    f"{case_id}: severe_lowlight_cctv Lab L {deg_l:.3f} not in [12, 34]"
                )
            elif regime == "lowlight_noise":
                assert deg_l < LOWLIGHT_NOISE_LAB_L_MAX, (
                    f"{case_id}: lowlight_noise Lab L {deg_l:.3f} >= {LOWLIGHT_NOISE_LAB_L_MAX}"
                )
            elif regime == "clean_control":
                assert CLEAN_CONTROL_MIN_LAB_L <= gt_l <= CLEAN_CONTROL_MAX_LAB_L, (
                    f"{case_id}: clean_control Lab L {gt_l:.3f} not in "
                    f"[{CLEAN_CONTROL_MIN_LAB_L}, {CLEAN_CONTROL_MAX_LAB_L}]"
                )
                assert min(item["src_hw"]) >= CLEAN_CONTROL_MIN_SRC_DIM, (
                    f"{case_id}: clean_control native res {item['src_hw']} < {CLEAN_CONTROL_MIN_SRC_DIM}"
                )
                assert item["laplacian_var"] >= CLEAN_CONTROL_MIN_LAPLACIAN_VAR, (
                    f"{case_id}: clean_control lap_var {item['laplacian_var']:.3f} < {CLEAN_CONTROL_MIN_LAPLACIAN_VAR}"
                )
                assert item["clean_control_meta"] and item["clean_control_meta"].get("clean_fast_path_expected") is True, (
                    f"{case_id}: clean_control failed clean_fast_path checks"
                )
                assert deg_sha == gt_sha, f"{case_id}: clean_control not bit-exact"
                deg_meta = dict(deg_meta)
                deg_meta["src_hw"] = item["src_hw"]
                deg_meta["laplacian_var"] = item["laplacian_var"]
                deg_meta["clean_control_checks"] = item["clean_control_meta"]

            per_regime_counts[regime][track_name] += 1
            cases.append(
                {
                    "case_id": case_id,
                    "track": track_name,
                    "is_masked": bool(item["is_masked"]),
                    "regime": regime,
                    "case_seed": int(case_seed),
                    "source_relpath": item["source_relpath"],
                    "source_stem": item["stem"],
                    "source_sha256": item["sha256"],
                    "gt_relpath": gt_path.relative_to(ROOT).as_posix(),
                    "gt_sha256": gt_sha,
                    "degraded_relpath": deg_path.relative_to(ROOT).as_posix(),
                    "degraded_sha256": deg_sha,
                    "gt_mean_lab_l": round(gt_l, 4),
                    "degraded_mean_lab_l": round(deg_l, 4),
                    "degraded_is_dark_l55": is_dark,
                    "crop_method": "scrfd_2.5g",
                    "crop_box": item["crop_box"],
                    "det_score": item["crop_meta"]["det_score"],
                    "degradation_meta": deg_meta,
                }
            )

    # Fail-closed deduplication and stratification audit
    ta_cases = [c for c in cases if c["track"] == "track_a"]
    tb_cases = [c for c in cases if c["track"] == "track_b"]
    cc_cases = [c for c in cases if c["track"] == "clean_controls"]

    ta_shas = {c["source_sha256"] for c in ta_cases}
    tb_shas = {c["source_sha256"] for c in tb_cases}
    cc_shas = {c["source_sha256"] for c in cc_cases}

    ta_stems = {c["source_stem"] for c in ta_cases}
    tb_stems = {c["source_stem"] for c in tb_cases}
    cc_stems = {c["source_stem"] for c in cc_cases}

    all_bases = {PurePosixPath(c["source_relpath"]).name.lower() for c in cases}
    all_stems = ta_stems | tb_stems | cc_stems
    all_shas = ta_shas | tb_shas | cc_shas
    all_gt_shas = {c["gt_sha256"] for c in cases}

    ta_tb_sha_overlap = len(ta_shas & tb_shas)
    ta_tb_stem_overlap = len(ta_stems & tb_stems)
    ta_cc_sha_overlap = len(ta_shas & cc_shas)
    tb_cc_sha_overlap = len(tb_shas & cc_shas)
    ta_cc_stem_overlap = len(ta_stems & cc_stems)
    tb_cc_stem_overlap = len(tb_stems & cc_stems)

    tp_overlap = len((all_bases & excl["tp_bases"]) | (all_stems & excl["tp_stems"]) | (all_shas & excl["tp_shas"]))
    vc_overlap = len((all_bases & excl["vc_bases"]) | (all_stems & excl["vc_stems"]) | (all_shas & excl["vc_shas"]))
    forbidden_hits = sum(1 for c in cases if _has_forbidden_token(c["source_relpath"]))

    dark_ta = sum(1 for c in ta_cases if c["degraded_is_dark_l55"])
    dark_tb = sum(1 for c in tb_cases if c["degraded_is_dark_l55"])
    dark_cc = sum(1 for c in cc_cases if c["degraded_is_dark_l55"])

    assert len(ta_cases) == 50, f"Expected 50 track_a cases, got {len(ta_cases)}"
    assert len(tb_cases) == 50, f"Expected 50 track_b cases, got {len(tb_cases)}"
    assert len(cc_cases) == 2, f"Expected 2 clean_controls, got {len(cc_cases)}"
    assert all(not c["is_masked"] for c in ta_cases)
    assert all(c["is_masked"] for c in tb_cases)
    assert all(not c["is_masked"] for c in cc_cases)
    assert len(all_shas) == 102 and len(all_stems) == 102 and len(all_gt_shas) == 102
    assert ta_tb_sha_overlap == 0 and ta_tb_stem_overlap == 0
    assert ta_cc_sha_overlap == 0 and tb_cc_sha_overlap == 0
    assert ta_cc_stem_overlap == 0 and tb_cc_stem_overlap == 0
    assert tp_overlap == 0, f"train_and_prior_overlap={tp_overlap}"
    assert vc_overlap == 0, f"visual_cases_12_overlap={vc_overlap}"
    assert forbidden_hits == 0, f"forbidden_token_hits={forbidden_hits}"
    assert dark_ta >= 15, f"dark_count_track_a={dark_ta} < 15"
    assert dark_tb >= 15, f"dark_count_track_b={dark_tb} < 15"
    assert dark_cc == 0, f"Expected 0 dark clean controls, got {dark_cc}"
    for r, expected_n in REGIME_SCHEDULE:
        assert per_regime_counts[r]["track_a"] == expected_n, f"Bad track_a count for {r}"
        assert per_regime_counts[r]["track_b"] == expected_n, f"Bad track_b count for {r}"

    def _lab_stats(group: list[dict[str, Any]]) -> dict[str, float]:
        gt_ls = [float(c["gt_mean_lab_l"]) for c in group]
        deg_ls = [float(c["degraded_mean_lab_l"]) for c in group]
        return {
            "gt_min": round(min(gt_ls), 3),
            "gt_median": round(float(np.median(gt_ls)), 3),
            "gt_max": round(max(gt_ls), 3),
            "degraded_min": round(min(deg_ls), 3),
            "degraded_median": round(float(np.median(deg_ls)), 3),
            "degraded_max": round(max(deg_ls), 3),
        }

    manifest = {
        "schema": SCHEMA_VERSION,
        "thesis_title": THESIS_TITLE,
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": SEED,
        "git_head": _get_git_head(),
        "canvas_size": CANVAS_SIZE,
        "source_dir": SOURCE_DIR.relative_to(ROOT).as_posix(),
        "counts": {
            "total": len(cases),
            "track_a": len(ta_cases),
            "track_b": len(tb_cases),
            "clean_controls": len(cc_cases),
            "dark_l55_track_a": dark_ta,
            "dark_l55_track_b": dark_tb,
            "dark_l55_clean_controls": dark_cc,
            "dark_l55_total": dark_ta + dark_tb + dark_cc,
            "per_regime": per_regime_counts,
        },
        "lab_l_stats": {
            "track_a": _lab_stats(ta_cases),
            "track_b": _lab_stats(tb_cases),
            "clean_controls": _lab_stats(cc_cases),
            "severe_lowlight_cctv_track_a": _lab_stats([c for c in ta_cases if c["regime"] == "severe_lowlight_cctv"]),
            "severe_lowlight_cctv_track_b": _lab_stats([c for c in tb_cases if c["regime"] == "severe_lowlight_cctv"]),
        },
        "pool_stats": pool_stats,
        "deduplication_audit": {
            "len_track_a": len(ta_cases),
            "len_track_b": len(tb_cases),
            "len_clean_controls": len(cc_cases),
            "unique_source_sha256": len(all_shas),
            "unique_source_stems": len(all_stems),
            "unique_gt_sha256": len(all_gt_shas),
            "track_a_vs_track_b_sha_overlap": ta_tb_sha_overlap,
            "track_a_vs_track_b_stem_overlap": ta_tb_stem_overlap,
            "track_a_vs_clean_controls_sha_overlap": ta_cc_sha_overlap,
            "track_b_vs_clean_controls_sha_overlap": tb_cc_sha_overlap,
            "track_a_vs_clean_controls_stem_overlap": ta_cc_stem_overlap,
            "track_b_vs_clean_controls_stem_overlap": tb_cc_stem_overlap,
            "train_and_prior_overlap": tp_overlap,
            "visual_cases_12_overlap": vc_overlap,
            "forbidden_tokens_checked": list(FORBIDDEN_TOKENS),
            "forbidden_token_hits": forbidden_hits,
            "dark_count_track_a": dark_ta,
            "dark_count_track_b": dark_tb,
            "dark_lab_l_threshold": DARK_LAB_L_THRESHOLD,
            "visual_cases_12_files_scanned": excl["visual_files"],
            "train_and_prior_files_scanned": excl["train_prior_files"],
            "final_or_reserved_files_scanned": excl["final_files"],
            "cctv_raw_files_checked": excl["cctv_files_checked"],
            "excluded_basenames_count": len(excl["all_bases"]),
            "excluded_stems_count": len(excl["all_stems"]),
            "excluded_sha256_count": len(excl["all_shas"]),
            "status": "PASS",
        },
        "cases": cases,
    }

    payload = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    banned_word = "for" + "ensic"
    if banned_word in payload.lower():
        raise RuntimeError("Forbidden wording detected in output JSON payload.")
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(payload, encoding="utf-8", newline="\n")

    print(
        f"[done] total={len(cases)} (track_a={len(ta_cases)}, track_b={len(tb_cases)}, cc={len(cc_cases)}) "
        f"dark_l55=(ta:{dark_ta}, tb:{dark_tb}, cc:{dark_cc}) "
        f"overlaps=(ta_tb_sha:{ta_tb_sha_overlap}, ta_tb_stem:{ta_tb_stem_overlap}, tp:{tp_overlap}, vc12:{vc_overlap})"
    )
    print(f"[manifest] {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
