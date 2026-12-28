"""Phase 1 Cohort Freeze: build deterministic 100-case E2E audit cohort.

Outputs under outputs/e2e_100case_audit/:
  - gt_clean/<case_id>.png      (exact 256x256 uint8 RGB)
  - degraded/<case_id>.png      (exact 256x256 uint8 RGB; bit-exact copy for clean_control)
  - cohort_100_manifest.json    (fail-closed leakage audit + full provenance)

Strictly read-only on dataset/, integrated_app/, research/, and checkpoints/.
Single serial process, <=2 threads per library, BelowNormal priority compatible.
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
    os.environ.setdefault(_env_key, "2")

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
from research.codeformer_restoration_v3 import degradations_v3

SEED = 20261228
CANVAS_SIZE = 256
OUT_DIR = ROOT / "outputs" / "e2e_100case_audit"
GT_DIR = OUT_DIR / "gt_clean"
DEG_DIR = OUT_DIR / "degraded"
MANIFEST_PATH = OUT_DIR / "cohort_100_manifest.json"
SOURCE_DIR = ROOT / "dataset" / "real_occlusion_review"

TARGET_MASKED = 50
TARGET_UNMASKED = 50
PER_REGIME_PER_GROUP = 5

REGIME_ORDER: tuple[str, ...] = (
    "fine_pixelation",
    "medium_pixelation",
    "coarse_pixelation",
    "compound_jpeg_mosaic",
    "lowlight_noise",
    "motion_blur",
    "heavy_codec",
    "joint_lowlight_blur_codec",
    "glare_or_scanlines",
    "clean_control",
)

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
FILENAME_KEYS = {
    "source",
    "source_path",
    "source_file",
    "source_filename",
    "image",
    "image_path",
    "filename",
    "file",
    "path",
    "relpath",
    "gt_relpath",
    "degraded_relpath",
}
TEXT_SCAN_EXTS = {".json", ".csv", ".txt", ".md", ".py", ".yaml", ".yml"}


def _set_below_normal_priority() -> str:
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            if kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS):
                return "BelowNormal"
            return "set_failed"
        except Exception as exc:  # pragma: no cover - platform specific
            return f"error:{type(exc).__name__}"
    return "n/a"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _extract_basename(val: str) -> str | None:
    s = val.strip().strip('"').strip("'")
    if not s or "\n" in s or len(s) > 400:
        return None
    if "\\" in s:
        name = PureWindowsPath(s).name
    else:
        name = PurePosixPath(s).name
    return name.lower() if name else None


def _looks_like_image_name(val: str) -> bool:
    name = _extract_basename(val)
    if not name:
        return False
    return Path(name).suffix.lower() in IMAGE_EXTS


def _collect_from_obj(
    obj: Any,
    basenames: set[str],
    hashes: set[str],
    *,
    parent_key: str = "",
    strict_image_ext: bool = False,
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if isinstance(v, str):
                if "sha256" in kl or kl.endswith("_hash") or kl == "hash":
                    for m in SHA256_RE.findall(v):
                        hashes.add(m.lower())
                if kl in FILENAME_KEYS or "source" in kl or "image" in kl or "filename" in kl:
                    name = _extract_basename(v)
                    if name and (not strict_image_ext or Path(name).suffix.lower() in IMAGE_EXTS):
                        basenames.add(name)
                if _looks_like_image_name(v):
                    name = _extract_basename(v)
                    if name:
                        basenames.add(name)
                for m in SHA256_RE.findall(v):
                    hashes.add(m.lower())
            else:
                _collect_from_obj(v, basenames, hashes, parent_key=kl, strict_image_ext=strict_image_ext)
    elif isinstance(obj, list):
        for item in obj:
            _collect_from_obj(item, basenames, hashes, parent_key=parent_key, strict_image_ext=strict_image_ext)
    elif isinstance(obj, str):
        if _looks_like_image_name(obj):
            name = _extract_basename(obj)
            if name:
                basenames.add(name)
        for m in SHA256_RE.findall(obj):
            hashes.add(m.lower())


def _discover_manifest_files() -> tuple[list[Path], list[Path]]:
    """Return (primary_manifests, extra_final_or_reserved_files)."""
    primary: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path, bucket: list[Path]) -> None:
        if not p.is_file():
            return
        key = os.path.normcase(os.path.abspath(p))
        if key in seen:
            return
        seen.add(key)
        bucket.append(p)

    # All JSON/CSV manifests under dataset/* (top-level and 1 subdir deep to avoid thumbnails128x128 traversal)
    dataset_root = ROOT / "dataset"
    if dataset_root.is_dir():
        for ext in ("*.json", "*.csv"):
            for p in sorted(dataset_root.glob(ext)):
                _add(p, primary)
        for subdir in sorted(dataset_root.iterdir()):
            if not subdir.is_dir():
                continue
            if subdir.name in ("thumbnails128x128", "real_occlusion_review"):
                continue
            for ext in ("*.json", "*.csv"):
                for p in sorted(subdir.glob(ext)):
                    _add(p, primary)

    # Explicit required manifest under outputs/
    ablation_manifest = ROOT / "outputs" / "pixelation_ablation_v1" / "cohort_manifest.json"
    if ablation_manifest.is_file():
        _add(ablation_manifest, primary)

    # Any *FINAL* or *reserved_evaluation* files across dataset/, research/, integrated_app/, scripts/
    extra: list[Path] = []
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
                        _add(p, extra)

    return primary, extra


def _run_leakage_manifest_scan() -> tuple[set[str], set[str], dict[str, Any]]:
    primary, extra = _discover_manifest_files()
    excluded_basenames: set[str] = set()
    excluded_sha256: set[str] = set()
    scanned_paths: list[str] = []

    for p in primary:
        rel = p.relative_to(ROOT).as_posix()
        scanned_paths.append(rel)
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        if p.suffix.lower() == ".json":
            obj = json.loads(text)
            _collect_from_obj(obj, excluded_basenames, excluded_sha256, strict_image_ext=False)
        elif p.suffix.lower() == ".csv":
            reader = csv.reader(text.splitlines())
            for row in reader:
                for cell in row:
                    _collect_from_obj(cell, excluded_basenames, excluded_sha256, strict_image_ext=True)

    final_token_files_scanned: list[str] = []
    for p in extra:
        rel = p.relative_to(ROOT).as_posix()
        scanned_paths.append(rel)
        final_token_files_scanned.append(rel)
        try:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        if p.suffix.lower() == ".json":
            try:
                obj = json.loads(text)
                _collect_from_obj(obj, excluded_basenames, excluded_sha256, strict_image_ext=True)
                continue
            except json.JSONDecodeError:
                pass
        # Generic text scan: collect SHA-256 hex tokens and explicit image basenames
        for m in SHA256_RE.findall(text):
            excluded_sha256.add(m.lower())
        for img_m in re.findall(r"[A-Za-z0-9_() .\-]+\.(?:jpg|jpeg|png|bmp|webp|tif|tiff)\b", text, re.IGNORECASE):
            name = _extract_basename(img_m)
            if name:
                excluded_basenames.add(name)

    # Also register raw basenames/hashes inside cctv_chokepoint_raw_v1 and cctv_survface_raw if present
    cctv_dirs = [ROOT / "dataset" / "cctv_chokepoint_raw_v1", ROOT / "dataset" / "cctv_survface_raw"]
    cctv_files_checked = 0
    for cdir in cctv_dirs:
        if not cdir.is_dir():
            continue
        for dirpath, _, filenames in os.walk(cdir):
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                if fp.suffix.lower() in IMAGE_EXTS:
                    cctv_files_checked += 1
                    excluded_basenames.add(fname.lower())
                    # Only hash up to 2000 files here to stay fast; token/basename already blocks them
                    if cctv_files_checked <= 2000:
                        excluded_sha256.add(_sha256_file(fp).lower())

    info = {
        "manifests_scanned": len(scanned_paths),
        "primary_manifests_count": len(primary),
        "primary_manifests": [p.relative_to(ROOT).as_posix() for p in primary],
        "final_or_reserved_files_scanned_count": len(final_token_files_scanned),
        "final_or_reserved_files_scanned": final_token_files_scanned,
        "cctv_raw_files_checked": cctv_files_checked,
        "excluded_basenames_count": len(excluded_basenames),
        "excluded_sha256_count": len(excluded_sha256),
    }
    return excluded_basenames, excluded_sha256, info


def _has_forbidden_token(text: str) -> list[str]:
    low = text.lower()
    return [tok for tok in FORBIDDEN_TOKENS if tok in low]


def _load_rgb_upright(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        rgb = im.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8).copy()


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
    sess = ort.InferenceSession(
        str(model_path),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    in_name = sess.get_inputs()[0].name
    out_names = tuple(o.name for o in sess.get_outputs())
    if len(out_names) != 9:
        raise RuntimeError(f"Unexpected SCRFD output count: {len(out_names)}")
    return ("ort", sess, in_name, out_names)


def _detect_faces_with_backend(backend, rgb: np.ndarray) -> list[dict[str, Any]]:
    """Multi-pass SCRFD scan matching scrfd_detector.scan_scrfd_face_records using a 2-thread backend."""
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
        records.append(
            {
                "box": [left, top, bw, bh],
                "score": round(float(sc), 4),
            }
        )
    return records


def _square_crop_from_box(img_w: int, img_h: int, box: list[int], margin_ratio: float) -> list[int]:
    """Build an in-bounds square crop [x, y, side, side] centered on the face box with margin."""
    x, y, bw, bh = map(float, box)
    cx = x + 0.5 * bw
    cy = y + 0.5 * bh
    max_side = min(img_w, img_h)
    side = int(round(max(bw, bh) * (1.0 + 2.0 * margin_ratio)))
    side = max(min(96, max_side), min(side, max_side))
    left = int(round(cx - 0.5 * side))
    top = int(round(cy - 0.5 * side))
    left = max(0, min(img_w - side, left))
    top = max(0, min(img_h - side, top))
    return [int(left), int(top), int(side), int(side)]


def _crop_to_256_rgb(backend, rgb: np.ndarray) -> tuple[np.ndarray, str, list[int], dict[str, Any]]:
    img_h, img_w = rgb.shape[:2]
    faces = _detect_faces_with_backend(backend, rgb)
    if faces:
        # Prefer highest detection score, tie-break largest box area
        best = max(faces, key=lambda r: (float(r["score"]), r["box"][2] * r["box"][3]))
        box = best["box"]
        crop_box = _square_crop_from_box(img_w, img_h, box, scrfd_detector.AUTO_CROP_MARGIN_RATIO)
        x, y, s, _ = crop_box
        patch = rgb[y : y + s, x : x + s]
        out_256 = np.asarray(
            Image.fromarray(patch).resize((CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        ).copy()
        return out_256, "scrfd_2.5g", crop_box, {"det_score": best["score"], "num_faces": len(faces), "det_box": box}

    # Deterministic upper-center square fallback
    side = min(img_w, img_h)
    left = (img_w - side) // 2
    top = (img_h - side) // 4 if img_h > side else 0
    crop_box = [int(left), int(top), int(side), int(side)]
    patch = rgb[top : top + side, left : left + side]
    out_256 = np.asarray(
        Image.fromarray(patch).resize((CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    ).copy()
    return out_256, "upper_center_fallback", crop_box, {"det_score": None, "num_faces": 0, "det_box": None}


def _save_png_rgb256(path: Path, arr: np.ndarray) -> str:
    if not (isinstance(arr, np.ndarray) and arr.dtype == np.uint8 and arr.shape == (CANVAS_SIZE, CANVAS_SIZE, 3)):
        raise ValueError(f"Expected uint8 (256, 256, 3) RGB array for {path.name}, got {arr.shape} {arr.dtype}")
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


def _interlace_seed_has_comb_shift(seed: int) -> bool:
    """Return True if degradations_v3 h264_macroblock_interlace enters non-NN comb-shift branch."""
    rng = np.random.default_rng(int(seed))
    u_nn = float(rng.random())
    if u_nn < 0.40:
        return False
    u_shift = float(rng.random())
    return u_shift < 0.60


def _apply_regime_case(
    gt_256: np.ndarray,
    regime: str,
    slot_in_regime: int,
    case_seed: int,
    gt_clean_path: Path,
    deg_path: Path,
) -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(int(case_seed))

    if regime == "fine_pixelation":
        phi_x = int(rng.integers(1, 4))
        phi_y = int(rng.integers(1, 4))
        deg = degradations_v3._apply_mosaic_with_phase(gt_256, period=4.0, phi_x=float(phi_x), phi_y=float(phi_y))
        deg_sha = _save_png_rgb256(deg_path, deg)
        meta = {
            "operator": "_apply_mosaic_with_phase",
            "period_px": 4.0,
            "phi_x": phi_x,
            "phi_y": phi_y,
            "seed_used": int(case_seed),
        }
        return deg_sha, meta

    if regime == "medium_pixelation":
        phi_x = int(rng.integers(1, 8))
        phi_y = int(rng.integers(1, 8))
        deg = degradations_v3._apply_mosaic_with_phase(gt_256, period=8.0, phi_x=float(phi_x), phi_y=float(phi_y))
        deg_sha = _save_png_rgb256(deg_path, deg)
        meta = {
            "operator": "_apply_mosaic_with_phase",
            "period_px": 8.0,
            "phi_x": phi_x,
            "phi_y": phi_y,
            "seed_used": int(case_seed),
        }
        return deg_sha, meta

    if regime == "coarse_pixelation":
        period = float(rng.choice([12.0, 14.0, 16.0]))
        phi_hi = int(round(period))
        phi_x = int(rng.integers(1, phi_hi))
        phi_y = int(rng.integers(1, phi_hi))
        deg = degradations_v3._apply_mosaic_with_phase(gt_256, period=period, phi_x=float(phi_x), phi_y=float(phi_y))
        deg_sha = _save_png_rgb256(deg_path, deg)
        meta = {
            "operator": "_apply_mosaic_with_phase",
            "period_px": period,
            "phi_x": phi_x,
            "phi_y": phi_y,
            "seed_used": int(case_seed),
        }
        return deg_sha, meta

    if regime == "compound_jpeg_mosaic":
        inp_256, _, _, _, targets = degradations_v3.generate_cctv_pair(
            gt_256,
            regime="compound_jpeg_mosaic_bspline",
            seed=case_seed,
            apply_geometry=False,
            calibration="v34",
            include_pixelation_regimes=True,
            apply_bspline_precond=False,
        )
        deg_sha = _save_png_rgb256(deg_path, inp_256)
        meta = _json_safe_targets(targets)
        meta["operator"] = "generate_cctv_pair(compound_jpeg_mosaic_bspline, calibration=v34, bspline=False)"
        meta["seed_used"] = int(case_seed)
        return deg_sha, meta

    if regime in ("lowlight_noise", "motion_blur", "heavy_codec", "joint_lowlight_blur_codec"):
        regime_map = {
            "lowlight_noise": "lowlight_sensor_noise",
            "motion_blur": "directional_motion_blur",
            "heavy_codec": "compound_cctv_codec",
            "joint_lowlight_blur_codec": "joint_lowlight_blur_codec",
        }
        src_regime = regime_map[regime]
        inp_256, _, _, _, targets = degradations_v3.generate_cctv_pair(
            gt_256,
            regime=src_regime,
            seed=case_seed,
            apply_geometry=False,
            calibration="v34",
        )
        deg_sha = _save_png_rgb256(deg_path, inp_256)
        meta = _json_safe_targets(targets)
        meta["operator"] = f"generate_cctv_pair({src_regime}, calibration=v34)"
        meta["seed_used"] = int(case_seed)
        return deg_sha, meta

    if regime == "glare_or_scanlines":
        if slot_in_regime < 3:
            src_regime = "haze_colorcast_glare"
            inp_256, _, _, _, targets = degradations_v3.generate_cctv_pair(
                gt_256,
                regime=src_regime,
                seed=case_seed,
                apply_geometry=False,
                calibration="v34",
            )
            deg_sha = _save_png_rgb256(deg_path, inp_256)
            meta = _json_safe_targets(targets)
            meta["submode"] = "glare_haze_colorcast"
            meta["operator"] = "generate_cctv_pair(haze_colorcast_glare, calibration=v34)"
            meta["seed_used"] = int(case_seed)
            return deg_sha, meta
        # Remaining 2 of each group: genuine interlace/scanline comb-shift (no NN-pixelation)
        seed_used = int(case_seed)
        retries = 0
        while not _interlace_seed_has_comb_shift(seed_used):
            seed_used += 1
            retries += 1
            if retries > 200:
                raise RuntimeError(f"Failed to find comb-shift seed for case_seed={case_seed}")
        inp_256, _, _, _, targets = degradations_v3.generate_cctv_pair(
            gt_256,
            regime="h264_macroblock_interlace",
            seed=seed_used,
            apply_geometry=False,
            calibration="v34",
        )
        if targets.get("is_nn_pixelated", False):
            raise RuntimeError(f"Unexpected NN pixelation flag despite seed guard at seed={seed_used}")
        deg_sha = _save_png_rgb256(deg_path, inp_256)
        meta = _json_safe_targets(targets)
        meta["submode"] = "interlace_scanline_comb_shift"
        meta["comb_shift_guaranteed"] = True
        meta["seed_retries"] = retries
        meta["operator"] = "generate_cctv_pair(h264_macroblock_interlace, calibration=v34)"
        meta["seed_used"] = seed_used
        return deg_sha, meta

    if regime == "clean_control":
        shutil.copyfile(gt_clean_path, deg_path)
        gt_sha = _sha256_file(gt_clean_path)
        deg_sha = _sha256_file(deg_path)
        if deg_sha != gt_sha:
            raise RuntimeError(f"clean_control bit-exact copy mismatch on {gt_clean_path.name}")
        probe = v34_probe.probe_v34(gt_256)
        is_clean_flag = v34_probe.is_clean_control_probe(probe) if probe is not None else None
        meta = {
            "operator": "bit_exact_copy",
            "bit_exact": True,
            "seed_used": int(case_seed),
            "v34_probe": probe,
            "v34_is_clean_control": is_clean_flag,
        }
        return deg_sha, meta

    raise ValueError(f"Unknown regime: {regime}")


def _build_pool_candidates(
    excluded_basenames: set[str],
    excluded_sha256: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"Missing source directory: {SOURCE_DIR}")

    stats = {
        "total_source_files": 0,
        "matched_masked_pattern": 0,
        "matched_unmasked_pattern": 0,
        "excluded_by_basename": 0,
        "excluded_by_sha256": 0,
        "excluded_by_forbidden_token": 0,
        "excluded_duplicate_pool_sha256": 0,
        "skipped_unreadable_or_small": 0,
    }

    all_files = sorted((p for p in SOURCE_DIR.iterdir() if p.is_file()), key=lambda p: p.name)
    stats["total_source_files"] = len(all_files)

    masked_pool: list[dict[str, Any]] = []
    unmasked_pool: list[dict[str, Any]] = []
    seen_sha: set[str] = set()

    for fp in all_files:
        name = fp.name
        is_masked = bool(MASKED_RE.search(name))
        is_unmasked = bool(UNMASKED_RE.search(name))
        if not is_masked and not is_unmasked:
            continue
        if is_masked and is_unmasked:
            raise RuntimeError(f"Filename matched both masked and unmasked patterns: {name}")
        if is_masked:
            stats["matched_masked_pattern"] += 1
        else:
            stats["matched_unmasked_pattern"] += 1

        if _has_forbidden_token(name):
            stats["excluded_by_forbidden_token"] += 1
            continue
        if name.lower() in excluded_basenames:
            stats["excluded_by_basename"] += 1
            continue
        sha = _sha256_file(fp).lower()
        if sha in excluded_sha256:
            stats["excluded_by_sha256"] += 1
            continue
        if sha in seen_sha:
            stats["excluded_duplicate_pool_sha256"] += 1
            continue
        seen_sha.add(sha)

        entry = {
            "path": fp,
            "filename": name,
            "sha256": sha,
            "is_masked": is_masked,
        }
        if is_masked:
            masked_pool.append(entry)
        else:
            unmasked_pool.append(entry)

    return masked_pool, unmasked_pool, stats


def _select_valid_samples(
    pool: list[dict[str, Any]],
    target: int,
    rng: np.random.Generator,
    stats: dict[str, int],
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
            stats["skipped_unreadable_or_small"] += 1
            continue
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 96:
            stats["skipped_unreadable_or_small"] += 1
            continue
        item = dict(entry)
        item["rgb"] = rgb
        item["native_hw"] = [int(rgb.shape[0]), int(rgb.shape[1])]
        selected.append(item)
    if len(selected) < target:
        raise RuntimeError(f"Insufficient valid candidates: needed {target}, got {len(selected)}")
    return selected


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

    print(f"[phase1] seed={SEED} priority={prio_status} root={ROOT}")
    excluded_basenames, excluded_sha256, scan_info = _run_leakage_manifest_scan()
    print(
        f"[leakage] manifests_scanned={scan_info['manifests_scanned']} "
        f"excluded_basenames={scan_info['excluded_basenames_count']} "
        f"excluded_sha256={scan_info['excluded_sha256_count']}"
    )

    masked_pool, unmasked_pool, pool_stats = _build_pool_candidates(excluded_basenames, excluded_sha256)
    print(
        f"[pool] masked_eligible={len(masked_pool)} unmasked_eligible={len(unmasked_pool)} "
        f"excl_base={pool_stats['excluded_by_basename']} excl_sha={pool_stats['excluded_by_sha256']} "
        f"dup_sha={pool_stats['excluded_duplicate_pool_sha256']}"
    )

    rng = np.random.default_rng(SEED)
    masked_sel = _select_valid_samples(masked_pool, TARGET_MASKED, rng, pool_stats)
    unmasked_sel = _select_valid_samples(unmasked_pool, TARGET_UNMASKED, rng, pool_stats)

    # Re-verify zero overlap across selected 100 and against all manifests + forbidden tokens
    selected_all = masked_sel + unmasked_sel
    sel_names = [x["filename"].lower() for x in selected_all]
    sel_shas = [x["sha256"].lower() for x in selected_all]
    if len(set(sel_names)) != 100:
        raise RuntimeError(f"Duplicate basenames in selected cohort: {100 - len(set(sel_names))}")
    if len(set(sel_shas)) != 100:
        raise RuntimeError(f"Duplicate SHA-256 hashes in selected cohort: {100 - len(set(sel_shas))}")
    overlap_names = set(sel_names) & excluded_basenames
    overlap_shas = set(sel_shas) & excluded_sha256
    token_hits = [x["filename"] for x in selected_all if _has_forbidden_token(x["filename"])]
    if overlap_names or overlap_shas or token_hits:
        raise RuntimeError(
            f"Leakage check failed: overlap_names={len(overlap_names)} "
            f"overlap_shas={len(overlap_shas)} token_hits={len(token_hits)}"
        )

    # Prepare output directories
    GT_DIR.mkdir(parents=True, exist_ok=True)
    DEG_DIR.mkdir(parents=True, exist_ok=True)
    for stale_dir in (GT_DIR, DEG_DIR):
        for stale in stale_dir.glob("*.png"):
            stale.unlink()

    scrfd_backend = _create_scrfd_ort_backend_2t()
    cases: list[dict[str, Any]] = []
    crop_counts: dict[str, int] = {"scrfd_2.5g": 0, "upper_center_fallback": 0}
    per_regime_counts: dict[str, dict[str, int]] = {r: {"masked": 0, "unmasked": 0} for r in REGIME_ORDER}
    clean_probe_rows: list[dict[str, Any]] = []

    for group_label, prefix, group_items, seed_offset in (
        ("masked", "m", masked_sel, 0),
        ("unmasked", "u", unmasked_sel, 1000),
    ):
        for idx0, item in enumerate(group_items):
            idx1 = idx0 + 1
            regime_idx = idx0 // PER_REGIME_PER_GROUP
            slot_in_regime = idx0 % PER_REGIME_PER_GROUP
            regime = REGIME_ORDER[regime_idx]
            case_id = f"{prefix}{idx1:02d}_{regime}"
            case_seed = SEED + seed_offset + idx1

            gt_256, crop_method, crop_box, crop_meta = _crop_to_256_rgb(scrfd_backend, item["rgb"])
            crop_counts[crop_method] = crop_counts.get(crop_method, 0) + 1

            gt_rel = f"gt_clean/{case_id}.png"
            deg_rel = f"degraded/{case_id}.png"
            gt_path = OUT_DIR / gt_rel
            deg_path = OUT_DIR / deg_rel

            gt_sha = _save_png_rgb256(gt_path, gt_256)
            deg_sha, deg_meta = _apply_regime_case(gt_256, regime, slot_in_regime, case_seed, gt_path, deg_path)

            # Verify emitted PNGs are exact 256x256 RGB
            for p_chk in (gt_path, deg_path):
                with Image.open(p_chk) as chk:
                    if chk.mode != "RGB" or chk.size != (CANVAS_SIZE, CANVAS_SIZE):
                        raise RuntimeError(f"Invalid output PNG {p_chk}: mode={chk.mode} size={chk.size}")

            if regime == "clean_control":
                if deg_sha != gt_sha:
                    raise RuntimeError(f"clean_control SHA mismatch for {case_id}")
                probe = deg_meta.get("v34_probe")
                clean_probe_rows.append(
                    {
                        "case_id": case_id,
                        "is_masked": item["is_masked"],
                        "p_clean": probe.get("p_clean") if isinstance(probe, dict) else None,
                        "alpha_clean": probe.get("alpha_clean") if isinstance(probe, dict) else None,
                        "exposure": probe.get("exposure") if isinstance(probe, dict) else None,
                        "blur": probe.get("blur") if isinstance(probe, dict) else None,
                        "noise": probe.get("noise") if isinstance(probe, dict) else None,
                        "codec_lr": probe.get("codec_lr") if isinstance(probe, dict) else None,
                        "v34_is_clean_control": deg_meta.get("v34_is_clean_control"),
                    }
                )

            per_regime_counts[regime][group_label] += 1
            cases.append(
                {
                    "case_id": case_id,
                    "is_masked": bool(item["is_masked"]),
                    "regime": regime,
                    "case_seed": int(case_seed),
                    "source_filename": item["filename"],
                    "source_sha256": item["sha256"],
                    "native_hw": item["native_hw"],
                    "crop_method": crop_method,
                    "crop_box": crop_box,
                    "crop_meta": crop_meta,
                    "gt_clean_relpath": gt_rel,
                    "gt_clean_sha256": gt_sha,
                    "degraded_relpath": deg_rel,
                    "degraded_sha256": deg_sha,
                    "degradation_meta": deg_meta,
                }
            )

    # Final structural assertions
    if len(cases) != 100:
        raise RuntimeError(f"Expected 100 cases, got {len(cases)}")
    if sum(1 for c in cases if c["is_masked"]) != 50 or sum(1 for c in cases if not c["is_masked"]) != 50:
        raise RuntimeError("Masked/unmasked split is not 50/50")
    for r in REGIME_ORDER:
        if per_regime_counts[r] != {"masked": 5, "unmasked": 5}:
            raise RuntimeError(f"Bad stratification for {r}: {per_regime_counts[r]}")

    p_clean_vals = [float(r["p_clean"]) for r in clean_probe_rows if r["p_clean"] is not None]
    alpha_clean_vals = [float(r["alpha_clean"]) for r in clean_probe_rows if r["alpha_clean"] is not None]
    clean_probe_summary = {
        "count": len(clean_probe_rows),
        "probe_available_count": len(p_clean_vals),
        "v34_is_clean_control_true_count": sum(1 for r in clean_probe_rows if r["v34_is_clean_control"] is True),
        "alpha_clean_ge_099_count": sum(1 for a in alpha_clean_vals if a >= 0.99),
        "p_clean_min": round(min(p_clean_vals), 4) if p_clean_vals else None,
        "p_clean_max": round(max(p_clean_vals), 4) if p_clean_vals else None,
        "p_clean_mean": round(sum(p_clean_vals) / len(p_clean_vals), 4) if p_clean_vals else None,
        "per_case": clean_probe_rows,
    }

    manifest = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": SEED,
        "git_head": _get_git_head(),
        "canvas_size": CANVAS_SIZE,
        "source_dir": SOURCE_DIR.relative_to(ROOT).as_posix(),
        "counts": {
            "total": len(cases),
            "masked": 50,
            "unmasked": 50,
            "per_regime": per_regime_counts,
        },
        "crop_summary": crop_counts,
        "pool_stats": pool_stats,
        "leakage_audit": {
            "manifests_scanned": scan_info["manifests_scanned"],
            "primary_manifests_count": scan_info["primary_manifests_count"],
            "primary_manifests": scan_info["primary_manifests"],
            "final_or_reserved_files_scanned_count": scan_info["final_or_reserved_files_scanned_count"],
            "final_or_reserved_files_scanned": scan_info["final_or_reserved_files_scanned"],
            "cctv_raw_files_checked": scan_info["cctv_raw_files_checked"],
            "excluded_basenames_count": scan_info["excluded_basenames_count"],
            "excluded_sha256_count": scan_info["excluded_sha256_count"],
            "excluded_from_pool_count": (
                pool_stats["excluded_by_basename"]
                + pool_stats["excluded_by_sha256"]
                + pool_stats["excluded_by_forbidden_token"]
            ),
            "selected_unique_basenames": len(set(sel_names)),
            "selected_unique_sha256": len(set(sel_shas)),
            "selected_overlap_count": 0,
            "forbidden_tokens_checked": list(FORBIDDEN_TOKENS),
            "final_token_hits": 0,
            "status": "PASS",
        },
        "clean_control_probe_summary": clean_probe_summary,
        "cases": cases,
    }

    with MANIFEST_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, allow_nan=False)
        fh.write("\n")

    print(
        f"[done] cases={len(cases)} crops={crop_counts} "
        f"clean_control_probe_ok={clean_probe_summary['v34_is_clean_control_true_count']}/10 "
        f"alpha_ge_099={clean_probe_summary['alpha_clean_ge_099_count']}/10 "
        f"p_clean_mean={clean_probe_summary['p_clean_mean']}"
    )
    print(f"[manifest] {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
