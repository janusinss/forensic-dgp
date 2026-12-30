#!/usr/bin/env python3
"""GPU T4 Post-SR Polish Runner (Rounds 1-3) for 50/50 Fresh Cohort.

Thesis Title:
    Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City

Runs on Kaggle GPU T4 (CUDA FP32) with fail-closed SHA-256 verification of all
7 pinned production assets plus the 2 Real-ESRGAN compact SR checkpoints:
  - Stage 0: Authoritative native 256x256 pass (or SHA-256 verified cache reuse)
      * Track A (50 unmasked) + Clean Controls (2): Stage 1 V3.5.1 R1 Auto
      * Track B (50 occluded/masked): Stage 1 V3.5.1 R1 Auto -> Stage 2A -> Stage 2B
  - Parameterized Post-SR arms read from --round-config JSON:
      * type="native_256"
      * type="bicubic_4x"
      * type="srvgg" (dni_weight, color_mode, blend_alpha, halo_damp_tau, dark_l_tone)
  - Evaluation: ArcFace (w600k_r50.onnx, INTER_AREA -> 112x112), eDifFIQA-T,
    Laplacian variance energy, dark-frame stratification (Lab L < 55 vs >= 55),
    worst-5 failure-mode lists, 12+12 stratified visual PNG exports, and zipping.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import zipfile

THESIS_TITLE = "Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City"
SCHEMA_VERSION = "post-sr-polish-round-v1"
CACHE_SCHEMA_VERSION = "post-sr-native-256-cache-v1"

# Pinned SHA-256 digests for all 7 production assets (fail-closed at startup).
PINNED_PROD_ASSETS: Dict[str, Tuple[str, str]] = {
    "v34_precond_modules.npz": (
        "integrated_app/models/implementation/v34_precond_modules.npz",
        "1b8267cdeb1da7f4ee86dbf84a43f645981c643896a8db5c85303ed648586a55",
    ),
    "codeformer.pth": (
        "integrated_app/models/implementation/codeformer.pth",
        "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
    ),
    "codeformer_completion_r2.pth": (
        "integrated_app/models/completion/codeformer_completion_r2.pth",
        "ed9f92baf06a73090343ad00cdc23b8493c9dde738a90cde9bdb650e69fee07c",
    ),
    "covering_detector_segmenter_v1.pth": (
        "integrated_app/models/completion/covering_detector_segmenter_v1.pth",
        "8c522e6abfac29502dac091c534b1dd51115367174da72c381accd4cfadb8f28",
    ),
    "ediffiqa_tiny_jun2024.onnx": (
        "integrated_app/models/detection/ediffiqa_tiny_jun2024.onnx",
        "9426c899cc0f01665240cb7d9e7f98e18e24e456c178326c771a43da289bfc6a",
    ),
    "face_detection_yunet_2023mar.onnx": (
        "integrated_app/implementation/assets/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "v351_r1_lora.npz": (
        "integrated_app/implementation/assets/v351_r1_lora.npz",
        "bb34f9d38d61e72e6a929b0d0cc255965cbc7ea529977d6ade0677bb2ec76f7e",
    ),
}

# Pinned SRVGGNetCompact checkpoints (fail-closed at startup).
PINNED_SR_MODELS: Dict[str, Tuple[int, str]] = {
    "realesr-general-x4v3.pth": (
        4_885_111,
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    ),
    "realesr-general-wdn-x4v3.pth": (
        4_885_111,
        "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
    ),
}

EXPECTED_V351_FLAT_SHA = "0d78258e8af1d5e0c31929aa4e2b78aebe67ac780c27d8fbb9e5fac21bb76c33"
EXPECTED_V351_CANONICAL_SHA = "09b39dac8c89edfe3a03903b600adfef81753322f44fcc4fc87e4a564aa75218"

ID_FLIP_HIGH_CONF = 0.35
ID_FLIP_REL_DROP = -0.15
DARK_LAB_L_THRESHOLD = 55.0
SUPPORTED_COLOR_MODES = frozenset({"rgb", "y_only", "lab_l"})
SUPPORTED_DARK_STAGES = frozenset({"post_sr", "pre_sr"})
_ROUND_ID_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,80}$")


# ---------------------------------------------------------------------------
# Logging, I/O, Hashing & Path Helpers
# ---------------------------------------------------------------------------


def _ensure_import_paths(weights_root: Path) -> None:
    app_root = weights_root / "integrated_app"
    for p in (str(weights_root.resolve()), str(app_root.resolve())):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def _log(msg: str, progress_log: Optional[Path] = None) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if progress_log is not None:
        progress_log.parent.mkdir(parents=True, exist_ok=True)
        with progress_log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_rgb256(path: Path) -> Any:
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.shape != (256, 256, 3):
        raise ValueError(f"Expected (256, 256, 3) RGB image at {path}, got {arr.shape}")
    return arr


def _save_png_rgb(path: Path, rgb_u8: Any) -> None:
    import numpy as np
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb_u8, dtype=np.uint8), mode="RGB").save(path, format="PNG")


def _save_png_mask(path: Path, mask_u8: Any) -> None:
    import numpy as np
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(mask_u8, dtype=np.uint8), mode="L").save(path, format="PNG")


def _encode_png_bytes(rgb_u8: Any) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _decode_data_url(data_url: str) -> bytes:
    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("Invalid data URL payload.")
    _, b64 = data_url.split(",", 1)
    return base64.b64decode(b64)


def _decode_png_rgb256(data: bytes) -> Any:
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.shape != (256, 256, 3):
        raise ValueError(f"Expected (256, 256, 3) decoded PNG, got {arr.shape}")
    return arr


def _mean_lab_l(rgb_u8: Any) -> float:
    import cv2
    import numpy as np

    lab = cv2.cvtColor(np.asarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2LAB)
    return float(lab[..., 0].mean())


def _laplacian_var(rgb_u8: Any) -> float:
    import cv2
    import numpy as np

    gray = cv2.cvtColor(np.asarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    val = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return val if math.isfinite(val) else 0.0


def _mae_u8(a: Any, b: Any) -> float:
    import numpy as np

    aa = np.asarray(a, dtype=np.float64) / 255.0
    bb = np.asarray(b, dtype=np.float64) / 255.0
    return float(np.abs(aa - bb).mean())


def _max_abs_diff_u8(a: Any, b: Any) -> int:
    import numpy as np

    aa = np.asarray(a, dtype=np.int16)
    bb = np.asarray(b, dtype=np.int16)
    if aa.shape != bb.shape:
        raise ValueError(f"Shape mismatch in max_abs_diff: {aa.shape} vs {bb.shape}")
    return int(np.max(np.abs(aa - bb))) if aa.size else 0


def _mean_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(sum(clean) / len(clean)), 6) if clean else None


def _min_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(min(clean)), 6) if clean else None


def _max_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(max(clean)), 6) if clean else None


def _safe_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _zip_directory(src_dir: Path, zip_path: Path) -> Dict[str, Any]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_name(f"{zip_path.name}.tmp")
    count = 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(p for p in src_dir.rglob("*") if p.is_file()):
            if fp.resolve() == zip_path.resolve() or fp.resolve() == tmp.resolve():
                continue
            zf.write(fp, arcname=fp.relative_to(src_dir).as_posix())
            count += 1
    os.replace(tmp, zip_path)
    return {
        "path": str(zip_path),
        "bytes": int(zip_path.stat().st_size),
        "sha256": _sha256_file(zip_path),
        "file_count": count,
    }


# ---------------------------------------------------------------------------
# Fail-Closed Pin Verification
# ---------------------------------------------------------------------------


def verify_pinned_assets(weights_root: Path, sr_models_dir: Path) -> Dict[str, Any]:
    """Verify all 7 pinned production assets and both SRVGGNetCompact checkpoints."""
    report: Dict[str, Any] = {"production": {}, "sr_models": {}}
    for name, (rel_path, expected_sha) in PINNED_PROD_ASSETS.items():
        fp = weights_root / rel_path
        if not fp.exists() and not fp.is_symlink():
            raise FileNotFoundError(f"Missing pinned production asset '{name}': {fp}")
        if name == "ediffiqa_tiny_jun2024.onnx" and fp.is_symlink():
            raise ValueError(f"ediffiqa_tiny_jun2024.onnx must be a regular file (not symlink): {fp}")
        if not fp.is_file():
            raise FileNotFoundError(f"Pinned production asset '{name}' is not a regular file: {fp}")
        actual_sha = _sha256_file(fp)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for '{name}' ({fp}): expected {expected_sha}, got {actual_sha}"
            )
        report["production"][name] = {
            "path": str(fp),
            "bytes": int(fp.stat().st_size),
            "sha256": actual_sha,
            "verified": True,
            "is_symlink": bool(fp.is_symlink()),
        }

    for name, (expected_bytes, expected_sha) in PINNED_SR_MODELS.items():
        fp = sr_models_dir / name
        if not fp.is_file() or fp.is_symlink():
            raise FileNotFoundError(f"Missing or non-regular pinned SR model '{name}': {fp}")
        actual_bytes = int(fp.stat().st_size)
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Size mismatch for SR model '{name}' ({fp}): expected {expected_bytes}, got {actual_bytes}"
            )
        actual_sha = _sha256_file(fp)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for SR model '{name}' ({fp}): expected {expected_sha}, got {actual_sha}"
            )
        report["sr_models"][name] = {
            "path": str(fp),
            "bytes": actual_bytes,
            "sha256": actual_sha,
            "verified": True,
        }
    return report


# ---------------------------------------------------------------------------
# Round Config Validation & Arm Schema
# ---------------------------------------------------------------------------


def validate_round_config(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate parameterized post-SR polish round config JSON fail-closed."""
    if not isinstance(cfg, Mapping):
        raise ValueError("Round config must be a JSON object.")
    round_id = str(cfg.get("round_id", "")).strip()
    if not _ROUND_ID_RE.match(round_id):
        raise ValueError(f"Invalid round_id {round_id!r}; expected {_ROUND_ID_RE.pattern}")
    raw_arms = cfg.get("arms")
    if not isinstance(raw_arms, list) or not raw_arms:
        raise ValueError("Round config must define a non-empty 'arms' list.")

    seen_names: set[str] = set()
    arms: List[Dict[str, Any]] = []
    for idx, raw in enumerate(raw_arms):
        if not isinstance(raw, Mapping):
            raise ValueError(f"arms[{idx}] must be an object.")
        name = str(raw.get("name", "")).strip()
        if not _SAFE_NAME_RE.match(name):
            raise ValueError(f"arms[{idx}].name invalid: {name!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate arm name: {name!r}")
        seen_names.add(name)
        arm_type = str(raw.get("type", "")).strip()
        label = str(raw.get("label") or name)
        if arm_type in ("native_256", "bicubic_4x"):
            arms.append({"name": name, "label": label, "type": arm_type})
            continue
        if arm_type != "srvgg":
            raise ValueError(f"Unsupported arm type {arm_type!r} for arm {name!r}")

        dni_weight = float(raw.get("dni_weight", 0.5))
        if not (math.isfinite(dni_weight) and 0.0 <= dni_weight <= 1.0):
            raise ValueError(f"Arm {name!r}: dni_weight must be in [0.0, 1.0], got {dni_weight!r}")
        color_mode = str(raw.get("color_mode", "rgb")).strip().lower()
        if color_mode not in SUPPORTED_COLOR_MODES:
            raise ValueError(f"Arm {name!r}: color_mode must be in {sorted(SUPPORTED_COLOR_MODES)}, got {color_mode!r}")
        blend_alpha = float(raw.get("blend_alpha", 1.0))
        if not (math.isfinite(blend_alpha) and 0.0 < blend_alpha <= 1.0):
            raise ValueError(f"Arm {name!r}: blend_alpha must be in (0.0, 1.0], got {blend_alpha!r}")

        halo_raw = raw.get("halo_damp_tau", None)
        halo_damp_tau: Optional[float] = None
        if halo_raw is not None:
            halo_damp_tau = float(halo_raw)
            if not (math.isfinite(halo_damp_tau) and halo_damp_tau >= 0.0):
                raise ValueError(f"Arm {name!r}: halo_damp_tau must be >= 0.0 or null, got {halo_raw!r}")

        dark_raw = raw.get("dark_l_tone", None)
        dark_l_tone: Optional[Dict[str, Any]] = None
        if dark_raw is not None:
            if not isinstance(dark_raw, Mapping):
                raise ValueError(f"Arm {name!r}: dark_l_tone must be an object or null.")
            enabled = bool(dark_raw.get("enabled", False))
            if enabled:
                l_thresh = float(dark_raw.get("l_thresh", DARK_LAB_L_THRESHOLD))
                gamma = float(dark_raw.get("gamma", 0.78))
                clahe_clip = float(dark_raw.get("clahe_clip", 1.5))
                tg_raw = dark_raw.get("tile_grid", [4, 4])
                if (
                    not isinstance(tg_raw, (list, tuple))
                    or len(tg_raw) != 2
                    or int(tg_raw[0]) < 1
                    or int(tg_raw[1]) < 1
                ):
                    raise ValueError(f"Arm {name!r}: dark_l_tone.tile_grid must be [h, w] >= 1.")
                apply_stage = str(dark_raw.get("apply_stage", "post_sr")).strip().lower()
                if apply_stage not in SUPPORTED_DARK_STAGES:
                    raise ValueError(
                        f"Arm {name!r}: dark_l_tone.apply_stage must be in {sorted(SUPPORTED_DARK_STAGES)}."
                    )
                blend = float(dark_raw.get("blend", 1.0))
                if not (
                    math.isfinite(l_thresh)
                    and 0.0 < l_thresh <= 255.0
                    and math.isfinite(gamma)
                    and 0.2 <= gamma <= 3.0
                    and math.isfinite(clahe_clip)
                    and 0.0 <= clahe_clip <= 10.0
                    and math.isfinite(blend)
                    and 0.0 < blend <= 1.0
                ):
                    raise ValueError(f"Arm {name!r}: dark_l_tone parameters out of safe bounds.")
                dark_l_tone = {
                    "enabled": True,
                    "l_thresh": l_thresh,
                    "gamma": gamma,
                    "clahe_clip": clahe_clip,
                    "tile_grid": [int(tg_raw[0]), int(tg_raw[1])],
                    "apply_stage": apply_stage,
                    "blend": blend,
                }

        base_arm = raw.get("base_arm")
        arms.append(
            {
                "name": name,
                "label": label,
                "type": "srvgg",
                "dni_weight": dni_weight,
                "color_mode": color_mode,
                "blend_alpha": blend_alpha,
                "halo_damp_tau": halo_damp_tau,
                "dark_l_tone": dark_l_tone,
                "base_arm": str(base_arm).strip() if base_arm else None,
            }
        )

    return {
        "round_id": round_id,
        "description": str(cfg.get("description", "")),
        "arms": arms,
        "save_visual_samples": bool(cfg.get("save_visual_samples", True)),
        "visual_per_track": int(cfg.get("visual_per_track", 12)),
    }


# ---------------------------------------------------------------------------
# Cohort Manifest Loader
# ---------------------------------------------------------------------------


def _resolve_cohort_img(cohort_dir: Path, raw_path: Any) -> Path:
    p = Path(str(raw_path))
    if p.is_file():
        return p
    rel = cohort_dir / p
    if rel.is_file():
        return rel
    # Handle paths written relative to repo root such as outputs/exp_post_sr/fresh_cohort_50_50/gt_clean/ta_01.png
    parts = p.parts
    if len(parts) >= 2:
        tail2 = cohort_dir / parts[-2] / parts[-1]
        if tail2.is_file():
            return tail2
    tail1 = cohort_dir / p.name
    if tail1.is_file():
        return tail1
    return rel


def load_fresh_cohort(manifest_path: Path, cohort_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("cases"), list):
        raw_cases = raw["cases"]
        meta = {k: v for k, v in raw.items() if k != "cases"}
    elif isinstance(raw, dict) and any(k in raw for k in ("track_a", "track_b", "clean_controls")):
        raw_cases = []
        for track_key in ("track_a", "track_b", "clean_controls"):
            for item in raw.get(track_key) or []:
                rec = dict(item)
                rec.setdefault("track", track_key)
                raw_cases.append(rec)
        meta = {k: v for k, v in raw.items() if k not in ("track_a", "track_b", "clean_controls")}
    elif isinstance(raw, list):
        raw_cases = raw
        meta = {}
    else:
        raise ValueError(f"Unsupported manifest structure: {manifest_path}")

    if not raw_cases:
        raise ValueError(f"No cases found in manifest: {manifest_path}")

    cases: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, rec in enumerate(raw_cases):
        if not isinstance(rec, Mapping):
            raise ValueError(f"Case index {idx} is not a JSON object.")
        cid = str(rec.get("case_id") or "").strip()
        if not cid:
            raise ValueError(f"Case index {idx} missing case_id.")
        if cid in seen_ids:
            raise ValueError(f"Duplicate case_id in manifest: {cid}")
        seen_ids.add(cid)

        track_raw = str(rec.get("track") or "").strip().lower()
        is_clean = bool(
            rec.get("is_clean_control", False)
            or track_raw in ("clean_control", "clean_controls")
            or cid.startswith("cc_")
        )
        is_masked = bool(rec.get("is_masked", False) or track_raw == "track_b" or cid.startswith("tb_"))
        if is_clean:
            track = "clean_controls"
        elif is_masked:
            track = "track_b"
        else:
            track = "track_a"

        deg_raw = rec.get("degraded_relpath") or rec.get("degraded_path") or rec.get("degraded")
        gt_raw = rec.get("gt_relpath") or rec.get("gt_clean_relpath") or rec.get("gt_path") or rec.get("gt")
        if not deg_raw or not gt_raw:
            raise ValueError(f"Case {cid} missing degraded/gt path fields.")
        deg_path = _resolve_cohort_img(cohort_dir, deg_raw)
        gt_path = _resolve_cohort_img(cohort_dir, gt_raw)
        if not deg_path.is_file():
            raise FileNotFoundError(f"Case {cid} degraded image not found: {deg_path}")
        if not gt_path.is_file():
            raise FileNotFoundError(f"Case {cid} gt_clean image not found: {gt_path}")

        actual_deg_sha = _sha256_file(deg_path)
        actual_gt_sha = _sha256_file(gt_path)
        if rec.get("degraded_sha256") and rec["degraded_sha256"] != actual_deg_sha:
            raise ValueError(f"Case {cid} degraded SHA-256 mismatch vs manifest.")
        if rec.get("gt_sha256") and rec["gt_sha256"] != actual_gt_sha:
            raise ValueError(f"Case {cid} gt SHA-256 mismatch vs manifest.")

        cases.append(
            {
                "case_id": cid,
                "track": track,
                "is_masked": is_masked,
                "is_clean_control": is_clean,
                "regime": str(rec.get("regime") or ("clean_control" if is_clean else "unknown")),
                "degraded_path": deg_path,
                "gt_path": gt_path,
                "degraded_sha256": actual_deg_sha,
                "gt_sha256": actual_gt_sha,
                "source_stem": str(rec.get("source_stem") or ""),
                "source_sha256": str(rec.get("source_sha256") or ""),
            }
        )
    return meta, cases


# ---------------------------------------------------------------------------
# CUDA FP32 Production Adapters (Stage 1 V3.5.1 R1 + Stage 2B Completion R2)
# ---------------------------------------------------------------------------


def build_cuda_v351_net_adapter(device: str, weights_root: Path) -> Any:
    """Build warm CUDA/CPU FP32 PreConditionedCodeFormerV34 + merged V3.5.1 R1 LoRA adapter."""
    import numpy as np
    import torch
    from implementation import architecture_v34 as arch_v34
    from implementation import runtime as rt
    from third_party.codeformer.codeformer_arch import CodeFormer

    dev = torch.device(device)
    cf_path = weights_root / "integrated_app" / "models" / "implementation" / "codeformer.pth"
    v34_path = weights_root / "integrated_app" / "models" / "implementation" / "v34_precond_modules.npz"
    lora_path = weights_root / "integrated_app" / "implementation" / "assets" / "v351_r1_lora.npz"

    saved_cf = torch.load(cf_path, map_location="cpu", weights_only=True, mmap=True)
    if not (isinstance(saved_cf, dict) and set(saved_cf) == {"params_ema"}):
        raise ValueError("Exact official CodeFormer inference format {'params_ema': ...} required.")
    cf_sd = saved_cf["params_ema"]
    if len(cf_sd) != 515:
        raise ValueError(f"Expected 515-tensor CodeFormer backbone, got {len(cf_sd)}")

    arrays_v34 = rt.inspect_v34_npz(v34_path.read_bytes())
    lora_arrays, lora_meta = rt.inspect_v351_lora_npz(lora_path.read_bytes())
    merged_cf_sd = rt._apply_v351_lora_merge_to_codeformer_sd(cf_sd, lora_arrays, lora_meta)

    flat_sha = rt.merged_codeformer_flat_sha256(merged_cf_sd)
    if flat_sha != EXPECTED_V351_FLAT_SHA:
        raise ValueError(f"Merged V3.5.1 R1 flat SHA-256 mismatch: expected {EXPECTED_V351_FLAT_SHA}, got {flat_sha}")
    canon_sha = rt.numpy_state_sha({k: v.detach().contiguous().numpy() for k, v in merged_cf_sd.items()})
    if canon_sha != EXPECTED_V351_CANONICAL_SHA:
        raise ValueError(
            f"Merged V3.5.1 R1 canonical SHA-256 mismatch: expected {EXPECTED_V351_CANONICAL_SHA}, got {canon_sha}"
        )

    class _V351CudaNetAdapter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            base = CodeFormer(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=list(rt.SITES),
                fix_modules=None,
            )
            base.load_state_dict(merged_cf_sd, strict=True)
            self.v34 = arch_v34.PreConditionedCodeFormerV34(base=base)
            self.v34.v3.load_state_dict(
                {name: torch.from_numpy(value.copy()) for name, value in arrays_v34.items()},
                strict=True,
            )
            self.to(device=dev, dtype=torch.float32)
            self.eval()
            self.requires_grad_(False)
            self._forward_lock = threading.Lock()
            self.last_forward_sites: Tuple[str, ...] = ()
            self.last_base_calls = 0
            self.last_telemetry: Dict[str, Any] = {}
            self.last_y_512: Optional[np.ndarray] = None
            self.provenance = {
                "model": "v3",
                "arch_variant": "v34",
                "backbone_variant": "v351_r1",
                "codeformer_merged_flat_sha256": flat_sha,
                "codeformer_state_sha": canon_sha,
                "lora_state_sha": rt.V351_LORA_STATE,
                "device": str(dev),
                "precision": "float32",
            }
            self._expected_tensors = len(tuple(self.parameters()))

        def _validate_fast_invariants(self) -> None:
            if torch.is_grad_enabled() or torch.is_inference_mode_enabled():
                raise ValueError("Use torch.no_grad; gradient/inference_mode runtime refused.")
            if self.training:
                raise ValueError("Frozen V3.5.1 R1 runtime must remain in eval mode.")
            params = tuple(self.parameters())
            if len(params) != self._expected_tensors:
                raise ValueError(f"Expected {self._expected_tensors} parameters, got {len(params)}")
            if any(p.requires_grad or p.dtype != torch.float32 for p in params):
                raise ValueError("All V3.5.1 R1 parameters must remain frozen FP32.")

        def restore_canvas(
            self,
            canvas: np.ndarray,
            observed: Optional[np.ndarray] = None,
            *,
            verify_weights: bool = False,
            auto_pixelation: bool = False,
            clean_control: Optional[bool] = None,
        ) -> np.ndarray:
            del verify_weights
            if not (isinstance(canvas, np.ndarray) and canvas.shape == (256, 256, 3) and canvas.dtype == np.uint8):
                raise ValueError("256x256 uint8 RGB canvas required.")
            obs_np = np.ones((256, 256), dtype=bool) if observed is None else observed
            if not (isinstance(obs_np, np.ndarray) and obs_np.shape == (256, 256) and obs_np.dtype == bool):
                raise ValueError("256x256 bool observed mask required.")
            if not self._forward_lock.acquire(blocking=False):
                raise ValueError("Nested/concurrent forward refused.")
            self.last_forward_sites = ()
            self.last_base_calls = 0
            self.last_telemetry = {}
            self.last_y_512 = None
            try:
                self._validate_fast_invariants()
                if auto_pixelation and clean_control is True:
                    result_f32 = canvas.astype(np.float32) / np.float32(255.0)
                    self.last_forward_sites = rt.SITES
                    self.last_base_calls = 0
                    self.last_telemetry = {
                        "arch_variant": "v34",
                        "backbone_variant": "v351_r1",
                        "v34_state_sha": rt.V34_STATE,
                        "pixelation_grid_period_px": None,
                        "pixelation_grid_confidence": 0.0,
                        "pixelation_prefilter": "clean_noop",
                        "pixelation_ddnm_sigma": 0.0,
                    }
                    return result_f32

                pix_period_px = None
                pix_confidence = 0.0
                pix_prefilter = "none"
                pix_ddnm_sigma = 0.0
                grid_info = None
                jpeg_detected = False
                prep_canvas = canvas

                if auto_pixelation:
                    grid_info = rt.estimate_pixelation_grid(canvas, observed=obs_np)
                    pix_confidence = float(grid_info["confidence"])
                    if grid_info["suspected"]:
                        pix_period_px = float(grid_info["period_eff"]) if grid_info["period_eff"] > 0.0 else None
                        if grid_info["high_confidence"]:
                            jpeg_info = rt.detect_pixelation_jpeg_blockiness(canvas, grid_info)
                            jpeg_detected = bool(jpeg_info["jpeg_detected"])
                        prep_canvas, prep_meta = rt.prepare_pixelation_bspline(
                            canvas,
                            pixelation_detected=True,
                            clean_control=False,
                            grid_params=grid_info,
                            jpeg_detected=jpeg_detected,
                        )
                        pix_prefilter = str(prep_meta["prefilter"])

                with torch.autocast(device_type=dev.type, enabled=False):
                    inp_t = (
                        torch.from_numpy(prep_canvas.transpose(2, 0, 1).copy())
                        .to(device=dev, dtype=torch.float32)[None]
                        / 255.0
                    )
                    obs_t = torch.from_numpy(obs_np.astype(np.float32)).to(device=dev, dtype=torch.float32)[None, None]
                    out = self.v34(inp_t, obs_t)
                    v34_raw = out["y_256"][0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32, copy=True)
                    y_512_t = out.get("y_512")
                    if y_512_t is not None:
                        self.last_y_512 = (
                            y_512_t[0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32, copy=True)
                        )
                    telemetry: Dict[str, Any] = {
                        "arch_variant": "v34",
                        "backbone_variant": "v351_r1",
                        "w_pred": float(out["w_pred"].detach().cpu().item()),
                        "g_photo": float(out["g_photo"].detach().cpu().item()),
                        "g_pre": float(out["g_pre"].detach().cpu().item()),
                        "alpha_clean": float(out["alpha_clean"].detach().cpu().item()),
                        "v34_state_sha": rt.V34_STATE,
                    }

                if not (
                    v34_raw.shape == (256, 256, 3)
                    and v34_raw.dtype == np.float32
                    and np.isfinite(v34_raw).all()
                    and 0.0 <= float(v34_raw.min()) <= float(v34_raw.max()) <= 1.0
                ):
                    raise ValueError("Invalid V3.5.1 R1 output schema.")

                result_f32 = v34_raw
                if auto_pixelation and grid_info is not None:
                    if grid_info["suspected"] and grid_info["high_confidence"]:
                        result_f32, pix_ddnm_sigma = rt.apply_adaptive_ddnm_projection(
                            v34_raw,
                            canvas,
                            grid_info,
                            sigma=None,
                            jpeg_detected=jpeg_detected,
                            bilateral_guard=True,
                        )
                        if not obs_np.all():
                            result_f32 = result_f32.copy()
                            result_f32[~obs_np] = canvas[~obs_np].astype(np.float32) / np.float32(255.0)
                    elif grid_info["suspected"]:
                        pix_ddnm_sigma = 0.0
                        if not obs_np.all():
                            result_f32 = result_f32.copy()
                            result_f32[~obs_np] = canvas[~obs_np].astype(np.float32) / np.float32(255.0)
                    elif clean_control is None:
                        deg_preds = out.get("deg_preds") or {}
                        p_clean_val = float(out["p_clean"].detach().cpu().item()) if "p_clean" in out else 0.0
                        g_pre_val = float(telemetry["g_pre"])
                        w_pred_val = float(telemetry["w_pred"])
                        max_deg_val = (
                            max(
                                float(deg_preds[k].detach().cpu().item())
                                for k in ("exposure", "blur", "noise", "codec_lr")
                                if k in deg_preds
                            )
                            if deg_preds
                            else 1.0
                        )
                        if rt.is_implicit_clean_noop_metrics(p_clean_val, max_deg_val, g_pre_val, w_pred_val):
                            result_f32 = canvas.astype(np.float32) / np.float32(255.0)
                            pix_prefilter = "clean_noop"
                            pix_ddnm_sigma = 0.0

                result_f32 = np.clip(result_f32.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
                telemetry["pixelation_grid_period_px"] = pix_period_px
                telemetry["pixelation_grid_confidence"] = pix_confidence
                telemetry["pixelation_prefilter"] = pix_prefilter
                telemetry["pixelation_ddnm_sigma"] = float(pix_ddnm_sigma)

                self.last_forward_sites = rt.SITES
                self.last_base_calls = 1
                self.last_telemetry = telemetry
                return result_f32
            finally:
                self._forward_lock.release()

    with torch.no_grad():
        adapter = _V351CudaNetAdapter()
        smoke = adapter.restore_canvas(np.full((256, 256, 3), 128, dtype=np.uint8), np.ones((256, 256), dtype=bool))
        if not (smoke.shape == (256, 256, 3) and np.isfinite(smoke).all()):
            raise RuntimeError("V3.5.1 R1 CUDA adapter smoke check failed.")
    return adapter


def build_cuda_completion_adapter(device: str, weights_root: Path) -> Any:
    """Build warm CUDA/CPU FP32 codeformer_completion_r2.pth adapter enforcing outside-mask exactness."""
    import torch
    from implementation import completion_runtime as cr
    from third_party.codeformer_completion.codeformer_arch import CodeFormer

    dev = torch.device(device)
    ckpt = weights_root / "integrated_app" / "models" / "completion" / "codeformer_completion_r2.pth"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if not (isinstance(state, dict) and set(state) == {"params_ema"} and isinstance(state["params_ema"], dict)):
        raise ValueError("Completion asset must contain only {'params_ema': ...}.")
    params = state["params_ema"]
    if len(params) != 497:
        raise ValueError(f"Expected complete 497-tensor R2 state, got {len(params)}.")

    logical = hashlib.sha256()
    for name, value in sorted(params.items()):
        v_c = value.detach().contiguous()
        logical.update(name.encode())
        logical.update(str(tuple(v_c.shape)).encode())
        logical.update(str(v_c.dtype).encode())
        logical.update(v_c.numpy().tobytes())
    if logical.hexdigest() != cr.LOGICAL_SHA256:
        raise ValueError(
            f"Completion logical SHA-256 mismatch: expected {cr.LOGICAL_SHA256}, got {logical.hexdigest()}"
        )

    net = CodeFormer(
        dim_embd=512,
        codebook_size=512,
        n_head=8,
        n_layers=9,
        connect_list=["32", "64", "128"],
    )
    net.load_state_dict(params, strict=True)
    net = net.to(device=dev, dtype=torch.float32).eval().requires_grad_(False)

    class _CudaCompletionAdapter(cr.CompletionAdapter):
        def __init__(self, model_obj: Any, target_dev: torch.device) -> None:
            super().__init__(model_obj)
            self._dev = target_dev

        def __call__(
            self,
            image: Any,
            mask: Any,
            forward_event: Any = None,
            *,
            hook_cfg: Any = None,
            skin_mask: Any = None,
        ) -> Any:
            img_d = image.to(device=self._dev, dtype=torch.float32)
            msk_d = mask.to(device=self._dev, dtype=torch.float32)
            skin_d = skin_mask.to(device=self._dev, dtype=torch.float32) if skin_mask is not None else None
            out_d = super().__call__(img_d, msk_d, forward_event=forward_event, hook_cfg=hook_cfg, skin_mask=skin_d)
            out_cpu = out_d.detach().cpu().to(dtype=torch.float32)
            outside = (mask == 0).expand_as(image)
            out_cpu[outside] = image[outside]
            return out_cpu

    return _CudaCompletionAdapter(net, dev)


_FBCNN_LOCK = threading.Lock()
_FBCNN_CACHE: Dict[str, Any] = {}


def _build_in_process_fbcnn_deblocker(device_str: str) -> Callable[[Any], Any]:
    def _run_deblock(crop: Any) -> Any:
        import numpy as np
        import torch
        from implementation import jpeg_deblocking as jd

        ckpt = jd.checkpoint_path()
        if not ckpt.is_file():
            return None
        key = f"{ckpt.resolve()}::{device_str}"
        with _FBCNN_LOCK:
            model = _FBCNN_CACHE.get(key)
            if model is None and key not in _FBCNN_CACHE:
                try:
                    if int(ckpt.stat().st_size) != jd.CHECKPOINT_BYTES or _sha256_file(ckpt) != jd.CHECKPOINT_SHA256:
                        raise ValueError("FBCNN checkpoint mismatch")
                    from third_party.fbcnn.network import FBCNN

                    state = torch.load(ckpt, map_location="cpu", weights_only=True)
                    dev = torch.device(device_str)
                    m = FBCNN().eval().to(device=dev, dtype=torch.float32)
                    m.load_state_dict(state, strict=True)
                    m.requires_grad_(False)
                    model = (m, dev)
                except Exception:
                    model = False
                _FBCNN_CACHE[key] = model
        if not model:
            return None
        m, dev = model
        arr = np.asarray(crop, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return None
        with torch.no_grad():
            t = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device=dev, dtype=torch.float32) / 255.0
            out, _ = m(t)
        if not torch.isfinite(out).all().item():
            return None
        rgb = out[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().detach().cpu().numpy()
        return rgb if rgb.shape == arr.shape else None

    return _run_deblock


def _in_process_detect_face_details(pil_image: Any) -> List[Dict[str, Any]]:
    import cv2
    import numpy as np
    from implementation import capture_worker as cw

    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return list(cw.scan_face_records(bgr) or [])


def _in_process_detect_faces(pil_image: Any) -> List[List[int]]:
    return [r["box"] for r in _in_process_detect_face_details(pil_image) if isinstance(r, dict) and "box" in r]


_STAGE1_PATCH_LOCK = threading.Lock()


def run_stage1_auto(rgb_256: Any, cuda_v351_net: Any, *, device: str = "cuda") -> Tuple[Any, Dict[str, Any]]:
    """Run live production Stage 1 Auto (V3.5.1 R1, enable_post_sr=False)."""
    from implementation import app as app_mod
    from implementation import capture_api as cap_mod
    from implementation import jpeg_deblocking as jd_mod
    from implementation import model_worker as mw
    from implementation.post_sr import is_clean_noop_restoration
    from implementation.runtime import model_contract

    contents = _encode_png_bytes(rgb_256)
    in_proc_deblock = _build_in_process_fbcnn_deblocker(device)

    def _cuda_one_forward(
        in_contents: bytes,
        model: str,
        *,
        exclude_mask: Any = None,
        auto_pixelation: Optional[bool] = None,
        clean_control: Optional[bool] = None,
        **extra_kwargs: Any,
    ) -> Tuple[bytes, bytes, Dict[str, Any]]:
        del extra_kwargs
        import numpy as np
        import torch
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="post_sr_s1_") as tmp_dir_s:
            tmp_dir = Path(tmp_dir_s)
            in_path = tmp_dir / "input.bin"
            in_path.write_bytes(in_contents)
            out_dir = tmp_dir / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            job: Dict[str, Any] = {
                "input_path": str(in_path),
                "model": model,
                "output_dir": str(out_dir),
                "deliver_512": False,
                "full_context_feather": True,
            }
            if auto_pixelation is not None:
                job["auto_pixelation"] = bool(auto_pixelation)
            if clean_control is not None:
                job["clean_control"] = bool(clean_control)
            if exclude_mask is not None:
                excl_bool = np.asarray(exclude_mask, dtype=bool)
                if bool(excl_bool.any()):
                    em_path = tmp_dir / "exclude_mask.png"
                    Image.fromarray(excl_bool.astype(np.uint8) * np.uint8(255), mode="L").save(
                        em_path, format="PNG"
                    )
                    job["exclude_mask_path"] = str(em_path)

            contract = model_contract(model, backbone_variant="v351_r1")
            counters = {"forward_attempts": 0, "forward_returns": 0}
            with torch.no_grad():
                res = mw._execute_request(job, contract, out_dir, counters, warm_net=cuda_v351_net)

            raw_bytes = Path(res["raw_path"]).read_bytes()
            png_bytes = Path(res["png_path"]).read_bytes()
            worker_meta = dict(res["metadata"])
            if res.get("full_bg_png_path") and Path(res["full_bg_png_path"]).is_file():
                worker_meta["_full_background_png_bytes"] = Path(res["full_bg_png_path"]).read_bytes()
            if res.get("face_alpha_png_path") and Path(res["face_alpha_png_path"]).is_file():
                worker_meta["_face_alpha_png_bytes"] = Path(res["face_alpha_png_path"]).read_bytes()
            return raw_bytes, png_bytes, worker_meta

    t0 = time.monotonic()
    with _STAGE1_PATCH_LOCK:
        orig_one_forward = app_mod.one_forward
        orig_det_details = cap_mod.detect_face_details
        orig_det_faces = cap_mod.detect_faces
        orig_default_det_faces = cap_mod._DEFAULT_DETECT_FACES
        orig_default_det_details = cap_mod._DEFAULT_DETECT_FACE_DETAILS
        orig_run_deblock = jd_mod.run_deblock
        app_mod.one_forward = _cuda_one_forward
        cap_mod.detect_face_details = _in_process_detect_face_details
        cap_mod.detect_faces = _in_process_detect_faces
        cap_mod._DEFAULT_DETECT_FACES = _in_process_detect_faces
        cap_mod._DEFAULT_DETECT_FACE_DETAILS = _in_process_detect_face_details
        jd_mod.run_deblock = in_proc_deblock
        try:
            response = app_mod._execute_restore_pipeline(
                started=t0,
                contents=contents,
                input_review="picture_upload",
                restoration="auto",
                preparation_mode="automatic",
                protect=None,
                apply=None,
                radius=1.0,
                preview_id="",
                confirmed=False,
                include_bundle=False,
                model="v3",
                capture_id="",
                owner=None,
                picture_crop="",
                match_blur=False,
                include_smoothed_frame=False,
                apply_periodic_filter=True,
                prefilter_token="",
                enable_post_sr=False,
            )
        finally:
            app_mod.one_forward = orig_one_forward
            cap_mod.detect_face_details = orig_det_details
            cap_mod.detect_faces = orig_det_faces
            cap_mod._DEFAULT_DETECT_FACES = orig_default_det_faces
            cap_mod._DEFAULT_DETECT_FACE_DETAILS = orig_default_det_details
            jd_mod.run_deblock = orig_run_deblock

    elapsed = round(time.monotonic() - t0, 4)
    if response.get("full_background_result"):
        out_bytes = _decode_data_url(response["full_background_result"])
        handoff_source = "restoration_full_bg"
    else:
        out_bytes = _decode_data_url(response["result"])
        handoff_source = "restoration"
    out_rgb = _decode_png_rgb256(out_bytes)

    meta = response.get("metadata") or {}
    auto_dec = meta.get("automatic_preparation") or {}
    worker_del = meta.get("worker_delivery") or {}
    is_noop = bool(is_clean_noop_restoration("auto", meta))
    return out_rgb, {
        "backbone_variant": "v351_r1",
        "route": str(auto_dec.get("route", "unknown")),
        "reason": str(auto_dec.get("reason", "")),
        "handoff_source": handoff_source,
        "alpha_clean": _safe_float(worker_del.get("alpha_clean")),
        "pixelation_prefilter": str(worker_del.get("pixelation_prefilter", "none")),
        "pixelation_ddnm_sigma": _safe_float(worker_del.get("pixelation_ddnm_sigma")),
        "base_calls": int(worker_del.get("base_calls", 0)),
        "is_clean_noop": is_noop,
        "seconds": elapsed,
    }


def run_stage2a_2b(
    rgb_256: Any,
    cuda_comp_adapter: Any,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Run live production Stage 2A auto mask + Stage 2B completion R2 (s1_then_s2 path)."""
    import numpy as np
    from implementation import automatic_covering as ac
    from implementation import completion_runtime as cr
    from implementation import covering_detector as cd

    obs = np.ones((256, 256), dtype=bool)
    t0 = time.monotonic()
    v2_prob = cd.predict_in_process_v2(rgb_256)
    learned_v2_active = v2_prob is not None
    prob = v2_prob if learned_v2_active else np.zeros((256, 256), dtype=np.float32)
    _, base_prop, _ = cd.proposal_from_probability(prob, obs)
    proposed, auto_meta = ac.detect_face_covering(
        rgb_256,
        prob,
        base_prop,
        obs,
        learned_v2=learned_v2_active,
    )
    mask_u8 = np.where(np.asarray(proposed, dtype=np.uint8) > 0, np.uint8(255), np.uint8(0))
    mask_u8[~obs] = 0
    vis = cr.visibility_check256(
        np.where(obs, mask_u8, 255),
        observed=obs,
        rgb=(rgb_256 if bool(mask_u8.any()) else None),
    )
    prov = cd.provenance()
    auto_px = int((mask_u8 > 0).sum())
    mask_area_pct = round(100.0 * auto_px / max(1, int(obs.sum())), 4)
    mask_review_required = bool(prov.get("mask_review_required", False))
    vis_rejected = bool(vis.get("rejected", False))

    if auto_px == 0:
        out_rgb = rgb_256.copy()
        s2b_ran = False
        skip_reason = "empty_mask"
        outside_changed = 0
    elif vis_rejected:
        out_rgb = rgb_256.copy()
        s2b_ran = False
        skip_reason = "visibility_rejected"
        outside_changed = 0
    else:
        orig_loader = cr.load_frozen_cpu_completion
        cr.load_frozen_cpu_completion = lambda: cuda_comp_adapter
        try:
            res = cr.complete(rgb_256, mask_u8)
        finally:
            cr.load_frozen_cpu_completion = orig_loader
        out_rgb = np.asarray(res["output_rgb"], dtype=np.uint8)
        s2b_ran = True
        skip_reason = None
        outside_changed = int(np.sum(np.asarray(rgb_256, dtype=np.uint8)[mask_u8 == 0] != out_rgb[mask_u8 == 0]))

    if outside_changed != 0:
        raise RuntimeError(f"Track B Stage 2B modified {outside_changed} bytes outside mask!")
    if not mask_review_required:
        raise RuntimeError("Track B Stage 2A mask_review_required must be True!")

    elapsed = round(time.monotonic() - t0, 4)
    return out_rgb, mask_u8, {
        "stage2a_detected": bool(auto_px > 0),
        "auto_detected_pixels": auto_px,
        "mask_area_pct": mask_area_pct,
        "mask_review_required": mask_review_required,
        "visibility_rejected": vis_rejected,
        "visibility_rejection_reason": str(vis.get("rejection_reason") or ""),
        "families_triggered": list(auto_meta.get("families_triggered") or []),
        "stage2b_ran": s2b_ran,
        "stage2b_skip_reason": skip_reason,
        "outside_mask_changed_bytes": outside_changed,
        "seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# Stage 0: Authoritative Native 256x256 Pass + SHA-256 Verified Cache
# ---------------------------------------------------------------------------


def _load_verified_native_cache(
    cache_dir: Path,
    cases: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Dict[str, Any]]]:
    manifest_p = cache_dir / "native_256_manifest.json"
    if not manifest_p.is_file():
        return None
    cache_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    if cache_doc.get("schema") != CACHE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported native cache schema in {manifest_p}: {cache_doc.get('schema')!r}")
    entries = cache_doc.get("cases")
    if not isinstance(entries, Mapping):
        raise ValueError(f"Invalid native cache manifest format in {manifest_p}")

    expected_ids = {c["case_id"] for c in cases}
    if set(entries.keys()) != expected_ids:
        raise ValueError(
            f"Native cache case_id set mismatch: missing={sorted(expected_ids - set(entries.keys()))[:5]}, "
            f"extra={sorted(set(entries.keys()) - expected_ids)[:5]}"
        )

    loaded: Dict[str, Dict[str, Any]] = {}
    for c in cases:
        cid = c["case_id"]
        rec = entries[cid]
        if rec.get("degraded_sha256") != c["degraded_sha256"]:
            raise ValueError(f"Native cache degraded_sha256 mismatch for {cid}")
        if rec.get("gt_sha256") != c["gt_sha256"]:
            raise ValueError(f"Native cache gt_sha256 mismatch for {cid}")
        png_p = cache_dir / f"{cid}.png"
        if not png_p.is_file():
            raise FileNotFoundError(f"Native cache PNG missing for {cid}: {png_p}")
        actual_png_sha = _sha256_file(png_p)
        if rec.get("native_png_sha256") != actual_png_sha:
            raise ValueError(f"Native cache PNG SHA-256 mismatch for {cid}")
        native_rgb = _read_rgb256(png_p)
        if c["track"] == "track_b":
            s2_info = rec.get("stage2") or {}
            if int(s2_info.get("outside_mask_changed_bytes", -1)) != 0:
                raise ValueError(f"Cached Track B case {cid} violated outside_mask_changed_bytes == 0")
            if not bool(s2_info.get("mask_review_required", False)):
                raise ValueError(f"Cached Track B case {cid} violated mask_review_required == True")
        loaded[cid] = {
            "native_rgb": native_rgb,
            "native_png_sha256": actual_png_sha,
            "native_mean_lab_l": float(rec["native_mean_lab_l"]),
            "degraded_mean_lab_l": float(rec["degraded_mean_lab_l"]),
            "is_clean_noop": bool(rec.get("is_clean_noop", False)),
            "stage1": dict(rec.get("stage1") or {}),
            "stage2": dict(rec.get("stage2") or {}) if rec.get("stage2") else None,
        }
    return loaded


def run_or_load_stage0_native(
    *,
    cases: Sequence[Mapping[str, Any]],
    weights_root: Path,
    native_cache_dir: Optional[Path],
    out_dir: Path,
    device: str,
    progress_log: Optional[Path],
) -> Tuple[Dict[str, Dict[str, Any]], bool, Optional[Dict[str, Any]]]:
    """Return (native_map, used_cache, cache_zip_info)."""
    if native_cache_dir is not None and (native_cache_dir / "native_256_manifest.json").is_file():
        _log(f"STAGE0_CACHE_VERIFY dir={native_cache_dir}", progress_log)
        loaded = _load_verified_native_cache(native_cache_dir, cases)
        if loaded is not None:
            _log(f"STAGE0_CACHE_HIT cases={len(loaded)} (all SHA-256 verified)", progress_log)
            return loaded, True, None

    save_cache_dir = native_cache_dir if native_cache_dir is not None else (out_dir / "native_256_cache")
    save_cache_dir.mkdir(parents=True, exist_ok=True)
    _log(f"STAGE0_LIVE_START device={device} cases={len(cases)}", progress_log)

    cuda_v351_net = build_cuda_v351_net_adapter(device, weights_root)
    cuda_comp_adapter = build_cuda_completion_adapter(device, weights_root)
    _log(f"STAGE0_MODELS_READY v351_flat={EXPECTED_V351_FLAT_SHA[:12]} r2_loaded=True", progress_log)

    # Execute clean_controls first so any 0.00000 MAE violation fails fast,
    # then materialize manifest_cases and native_map in deterministic track order.
    track_order = {"track_a": 0, "track_b": 1, "clean_controls": 2}
    manifest_order = sorted(cases, key=lambda c: track_order.get(c["track"], 99))
    exec_order = [c for c in manifest_order if c["track"] == "clean_controls"] + [
        c for c in manifest_order if c["track"] != "clean_controls"
    ]

    manifest_cases_by_id: Dict[str, Any] = {}
    native_map_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, c in enumerate(exec_order, start=1):
        cid = c["case_id"]
        deg_rgb = _read_rgb256(c["degraded_path"])
        deg_l = _mean_lab_l(deg_rgb)

        s1_rgb, s1_info = run_stage1_auto(deg_rgb, cuda_v351_net, device=device)
        s2_info: Optional[Dict[str, Any]] = None
        if c["is_clean_control"]:
            cc_mae = _mae_u8(deg_rgb, s1_rgb)
            if cc_mae != 0.0:
                s1_diag = {
                    k: s1_info.get(k)
                    for k in ("restoration_applied", "route", "reason", "is_clean_noop")
                }
                err_msg = (
                    f"Clean control {cid} failed exact 0.00000 MAE: got {cc_mae:.8f}; "
                    f"s1_info={json.dumps(s1_diag, sort_keys=True)}"
                )
                _log(f"STAGE0_CLEAN_CONTROL_FAIL {err_msg}", progress_log)
                raise RuntimeError(err_msg)
            native_rgb = s1_rgb
            is_clean_noop = True
        elif c["track"] == "track_b":
            native_rgb, mask_u8, s2_info = run_stage2a_2b(s1_rgb, cuda_comp_adapter)
            _save_png_mask(save_cache_dir / f"{cid}_mask.png", mask_u8)
            is_clean_noop = False
        else:
            native_rgb = s1_rgb
            is_clean_noop = bool(s1_info.get("is_clean_noop", False))

        native_l = _mean_lab_l(native_rgb)
        out_png = save_cache_dir / f"{cid}.png"
        _save_png_rgb(out_png, native_rgb)
        native_png_sha = _sha256_file(out_png)

        rec = {
            "case_id": cid,
            "track": c["track"],
            "regime": c["regime"],
            "degraded_sha256": c["degraded_sha256"],
            "gt_sha256": c["gt_sha256"],
            "native_png_sha256": native_png_sha,
            "degraded_mean_lab_l": round(deg_l, 4),
            "native_mean_lab_l": round(native_l, 4),
            "is_clean_noop": is_clean_noop,
            "stage1": s1_info,
            "stage2": s2_info,
        }
        manifest_cases_by_id[cid] = rec
        native_map_by_id[cid] = {
            "native_rgb": native_rgb,
            "native_png_sha256": native_png_sha,
            "native_mean_lab_l": native_l,
            "degraded_mean_lab_l": deg_l,
            "is_clean_noop": is_clean_noop,
            "stage1": s1_info,
            "stage2": s2_info,
        }
        if idx % 10 == 0 or idx == len(exec_order):
            _log(f"STAGE0_PROGRESS {idx}/{len(exec_order)} ({c['track']} / {c['regime']})", progress_log)

    manifest_cases: Dict[str, Any] = {c["case_id"]: manifest_cases_by_id[c["case_id"]] for c in manifest_order}
    native_map: Dict[str, Dict[str, Any]] = {c["case_id"]: native_map_by_id[c["case_id"]] for c in manifest_order}

    cache_manifest = {
        "schema": CACHE_SCHEMA_VERSION,
        "thesis_title": THESIS_TITLE,
        "backbone_variant": "v351_r1",
        "v351_merged_flat_sha256": EXPECTED_V351_FLAT_SHA,
        "v351_merged_canonical_sha256": EXPECTED_V351_CANONICAL_SHA,
        "case_count": len(manifest_cases),
        "cases": manifest_cases,
    }
    _atomic_write_json(save_cache_dir / "native_256_manifest.json", cache_manifest)
    cache_zip_info = _zip_directory(save_cache_dir, out_dir / "native_256_cache.zip")
    _log(
        f"STAGE0_COMPLETE cases={len(manifest_cases)} cache_zip={cache_zip_info['bytes'] / (1024 * 1024):.2f}MB",
        progress_log,
    )
    del cuda_v351_net, cuda_comp_adapter
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return native_map, False, cache_zip_info


# ---------------------------------------------------------------------------
# SRVGGNetCompact DNI Loader & Post-SR Transform Ops
# ---------------------------------------------------------------------------


def _build_srvgg_class() -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class _SRVGGNetCompact(nn.Module):
        def __init__(
            self,
            num_in_ch: int = 3,
            num_out_ch: int = 3,
            num_feat: int = 64,
            num_conv: int = 32,
            upscale: int = 4,
            act_type: str = "prelu",
        ) -> None:
            super().__init__()
            self.upscale = upscale
            self.body = nn.ModuleList()
            self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat) if act_type == "prelu" else nn.ReLU(inplace=True))
            for _ in range(num_conv):
                self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                self.body.append(nn.PReLU(num_parameters=num_feat) if act_type == "prelu" else nn.ReLU(inplace=True))
            self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x
            for layer in self.body:
                out = layer(out)
            out = self.upsampler(out)
            base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
            return out + base

    return _SRVGGNetCompact


class _SRVGGModelCache:
    """Caches CUDA FP32 SRVGGNetCompact models keyed by dni_weight."""

    def __init__(self, sr_models_dir: Path, device: str) -> None:
        import torch

        self.device = torch.device(device)
        self.sd_main = torch.load(sr_models_dir / "realesr-general-x4v3.pth", map_location="cpu", weights_only=True)["params"]
        self.sd_wdn = torch.load(sr_models_dir / "realesr-general-wdn-x4v3.pth", map_location="cpu", weights_only=True)["params"]
        if set(self.sd_main.keys()) != set(self.sd_wdn.keys()):
            raise ValueError("State-dict key mismatch between realesr-general-x4v3 and wdn-x4v3.")
        self._cls = _build_srvgg_class()
        self._models: Dict[str, Any] = {}

    def get_model(self, dni_weight: float) -> Any:
        import torch

        key = f"{float(dni_weight):.6f}"
        if key not in self._models:
            w = float(dni_weight)
            if abs(w - 1.0) < 1e-9:
                sd = {k: v.float() for k, v in self.sd_main.items()}
            elif abs(w) < 1e-9:
                sd = {k: v.float() for k, v in self.sd_wdn.items()}
            else:
                sd = {k: (w * self.sd_main[k].float() + (1.0 - w) * self.sd_wdn[k].float()) for k in self.sd_main}
            model = self._cls(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu")
            model.load_state_dict(sd, strict=True)
            model.to(device=self.device, dtype=torch.float32)
            model.eval()
            model.requires_grad_(False)
            # Warmup once on CUDA
            with torch.no_grad():
                _ = model(torch.zeros((1, 3, 256, 256), device=self.device, dtype=torch.float32))
            self._models[key] = model
        return self._models[key]

    def infer_4x(self, rgb_u8: Any, dni_weight: float) -> Any:
        import numpy as np
        import torch

        model = self.get_model(dni_weight)
        arr = np.asarray(rgb_u8, dtype=np.uint8)
        inp = np.ascontiguousarray(arr.astype(np.float32) / np.float32(255.0), dtype=np.float32)
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, enabled=False):
                x = torch.from_numpy(inp.transpose(2, 0, 1))[None].to(device=self.device, dtype=torch.float32)
                y = model(x)[0].clamp_(0.0, 1.0).detach().cpu().numpy()
        if not np.isfinite(y).all():
            raise RuntimeError("SRVGGNetCompact produced non-finite output.")
        return np.clip(np.rint(np.transpose(y, (1, 2, 0)) * 255.0), 0.0, 255.0).astype(np.uint8)


def apply_dark_l_tone(rgb_u8: Any, cfg: Mapping[str, Any]) -> Any:
    """Apply gamma + clipped CLAHE strictly to OpenCV Lab L channel (a, b bit-identical)."""
    import cv2
    import numpy as np

    gamma = float(cfg["gamma"])
    clahe_clip = float(cfg["clahe_clip"])
    tg_h, tg_w = int(cfg["tile_grid"][0]), int(cfg["tile_grid"][1])
    blend = float(cfg["blend"])

    lab = cv2.cvtColor(np.asarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2LAB)
    l_orig = lab[..., 0].astype(np.float32)
    l_norm = np.clip(l_orig / 255.0, 0.0, 1.0)
    l_gamma = np.clip(np.rint(np.power(l_norm, gamma) * 255.0), 0.0, 255.0).astype(np.uint8)
    if clahe_clip > 0.0:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(tg_h, tg_w))
        l_toned = clahe.apply(l_gamma).astype(np.float32)
    else:
        l_toned = l_gamma.astype(np.float32)
    l_out = np.clip(np.rint(blend * l_toned + (1.0 - blend) * l_orig), 0.0, 255.0).astype(np.uint8)
    lab_out = lab.copy()
    lab_out[..., 0] = l_out
    # lab_out[..., 1:] remains strictly identical to lab[..., 1:].
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)


def _clamp_halo_channel(sr_ch: Any, bic_ch: Any, tau: float) -> Any:
    import cv2
    import numpy as np

    kernel = np.ones((3, 3), dtype=np.uint8)
    bic_u8 = np.asarray(bic_ch, dtype=np.uint8)
    lo = cv2.erode(bic_u8, kernel, borderType=cv2.BORDER_REPLICATE).astype(np.float32) - float(tau)
    hi = cv2.dilate(bic_u8, kernel, borderType=cv2.BORDER_REPLICATE).astype(np.float32) + float(tau)
    return np.clip(sr_ch.astype(np.float32), np.maximum(0.0, lo), np.minimum(255.0, hi))


def apply_srvgg_arm(
    native_rgb: Any,
    bic4_rgb: Any,
    sr_cache: _SRVGGModelCache,
    arm: Mapping[str, Any],
    *,
    native_mean_lab_l: float,
    is_clean_noop: bool,
) -> Tuple[Any, bool]:
    """Execute one parameterized srvgg arm. Returns (output_rgb_u8, dark_gate_triggered)."""
    import cv2
    import numpy as np

    dark_cfg = arm.get("dark_l_tone")
    dark_triggered = bool(
        dark_cfg is not None
        and dark_cfg.get("enabled", False)
        and (not is_clean_noop)
        and (native_mean_lab_l < float(dark_cfg["l_thresh"]))
    )

    inp_rgb = native_rgb
    if dark_triggered and dark_cfg["apply_stage"] == "pre_sr":
        inp_rgb = apply_dark_l_tone(native_rgb, dark_cfg)

    sr_rgb = sr_cache.infer_4x(inp_rgb, float(arm["dni_weight"]))
    color_mode = str(arm["color_mode"])
    alpha = float(arm["blend_alpha"])
    halo_tau = arm.get("halo_damp_tau")

    if color_mode == "rgb":
        if alpha < 1.0:
            work = np.clip(
                np.rint(alpha * sr_rgb.astype(np.float32) + (1.0 - alpha) * bic4_rgb.astype(np.float32)),
                0.0,
                255.0,
            ).astype(np.uint8)
        else:
            work = sr_rgb
        if halo_tau is not None:
            sr_ycrcb = cv2.cvtColor(work, cv2.COLOR_RGB2YCrCb)
            bic_ycrcb = cv2.cvtColor(bic4_rgb, cv2.COLOR_RGB2YCrCb)
            y_clamped = _clamp_halo_channel(sr_ycrcb[..., 0], bic_ycrcb[..., 0], float(halo_tau))
            sr_ycrcb[..., 0] = np.clip(np.rint(y_clamped), 0.0, 255.0).astype(np.uint8)
            out_rgb = cv2.cvtColor(sr_ycrcb, cv2.COLOR_YCrCb2RGB)
        else:
            out_rgb = work
    elif color_mode == "y_only":
        sr_y = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
        bic_ycrcb = cv2.cvtColor(bic4_rgb, cv2.COLOR_RGB2YCrCb)
        bic_y = bic_ycrcb[..., 0].astype(np.float32)
        y_mix = alpha * sr_y + (1.0 - alpha) * bic_y if alpha < 1.0 else sr_y
        if halo_tau is not None:
            y_mix = _clamp_halo_channel(y_mix, bic_ycrcb[..., 0], float(halo_tau))
        out_ycrcb = bic_ycrcb.copy()
        out_ycrcb[..., 0] = np.clip(np.rint(y_mix), 0.0, 255.0).astype(np.uint8)
        out_rgb = cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2RGB)
    elif color_mode == "lab_l":
        sr_l = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        bic_lab = cv2.cvtColor(bic4_rgb, cv2.COLOR_RGB2LAB)
        bic_l = bic_lab[..., 0].astype(np.float32)
        l_mix = alpha * sr_l + (1.0 - alpha) * bic_l if alpha < 1.0 else sr_l
        if halo_tau is not None:
            l_mix = _clamp_halo_channel(l_mix, bic_lab[..., 0], float(halo_tau))
        out_lab = bic_lab.copy()
        out_lab[..., 0] = np.clip(np.rint(l_mix), 0.0, 255.0).astype(np.uint8)
        out_rgb = cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)
    else:
        raise ValueError(f"Unsupported color_mode: {color_mode!r}")

    if dark_triggered and dark_cfg["apply_stage"] == "post_sr":
        out_rgb = apply_dark_l_tone(out_rgb, dark_cfg)

    return out_rgb, dark_triggered


# ---------------------------------------------------------------------------
# Evaluators (ArcFace w600k_r50.onnx + eDifFIQA-T)
# ---------------------------------------------------------------------------


def _resolve_arcface_onnx(weights_root: Path) -> Path:
    candidates = [
        Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx",
        weights_root / "models" / "buffalo_l" / "w600k_r50.onnx",
        weights_root / "integrated_app" / "models" / "detection" / "w600k_r50.onnx",
    ]
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        raise FileNotFoundError(
            "Missing ArcFace evaluator w600k_r50.onnx in ~/.insightface/models/buffalo_l/ or weights_root."
        )
    return found


class ArcFaceORT:
    """Exact w600k_r50.onnx evaluator using cv2.INTER_AREA -> 112x112."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.onnx_path = onnx_path
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def embed(self, rgb_u8: Any) -> Any:
        import cv2
        import numpy as np

        chip = cv2.resize(np.asarray(rgb_u8, dtype=np.uint8), (112, 112), interpolation=cv2.INTER_AREA)
        blob = (chip.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None], dtype=np.float32)
        raw = self.sess.run([self.out_name], {self.in_name: blob})[0][0].astype(np.float32)
        norm = float(np.linalg.norm(raw))
        if not (norm > 1e-12 and np.isfinite(raw).all()):
            raise RuntimeError("Invalid ArcFace embedding norm or non-finite output.")
        return raw / norm


def _cosine(a: Any, b: Any) -> float:
    import numpy as np

    val = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    if not math.isfinite(val):
        raise RuntimeError("Non-finite cosine similarity.")
    return float(np.clip(val, -1.0, 1.0))


def _score_fiqa_batch(rgb_list: Sequence[Any]) -> List[Optional[float]]:
    from implementation.fiqa_scorer import score_face_crops_fiqa

    out = score_face_crops_fiqa(rgb_list)
    return [float(x) if x is not None and math.isfinite(float(x)) else None for x in out]


# ---------------------------------------------------------------------------
# Slice Aggregation & Failure-Mode Stratification
# ---------------------------------------------------------------------------


def _summarize_slice(
    rows: Sequence[Mapping[str, Any]],
    *,
    is_track_b: bool,
    normal_slice_max_abs_diff_vs_base: Optional[int] = None,
) -> Dict[str, Any]:
    deltas = [r["delta_arcface_vs_native256"] for r in rows if r.get("delta_arcface_vs_native256") is not None]
    worst_min_rec = min(
        (r for r in rows if r.get("delta_arcface_vs_native256") is not None),
        key=lambda r: r["delta_arcface_vs_native256"],
        default=None,
    )
    worst_abs_rec = max(
        (r for r in rows if r.get("delta_arcface_vs_native256") is not None),
        key=lambda r: abs(r["delta_arcface_vs_native256"]),
        default=None,
    )
    lap_ratios = [r["lap1024_ratio_vs_bic4"] for r in rows if r.get("lap1024_ratio_vs_bic4") is not None]
    summary: Dict[str, Any] = {
        "n": len(rows),
        "mean_delta_arcface": _mean_opt(deltas),
        "worst_delta_arcface": {
            "min_signed": round(float(worst_min_rec["delta_arcface_vs_native256"]), 6) if worst_min_rec else None,
            "min_signed_case_id": worst_min_rec["case_id"] if worst_min_rec else None,
            "max_abs": round(float(abs(worst_abs_rec["delta_arcface_vs_native256"])), 6) if worst_abs_rec else None,
            "max_abs_signed": round(float(worst_abs_rec["delta_arcface_vs_native256"]), 6) if worst_abs_rec else None,
            "max_abs_case_id": worst_abs_rec["case_id"] if worst_abs_rec else None,
        },
        "self_cos_mean": _mean_opt([r.get("self_cos") for r in rows]),
        "self_cos_min": _min_opt([r.get("self_cos") for r in rows]),
        "new_identity_flips": sum(1 for r in rows if r.get("new_identity_flip")),
        "new_identity_flips_rel_drop": sum(1 for r in rows if r.get("new_identity_flip_rel_drop")),
        "ediffiqa_mean": _mean_opt([r.get("ediffiqa") for r in rows]),
        "ediffiqa_delta_vs_native256": _mean_opt([r.get("ediffiqa_delta_vs_native256") for r in rows]),
        "ediffiqa_delta_vs_bic4": _mean_opt([r.get("ediffiqa_delta_vs_bic4") for r in rows]),
        "lap1024_mean": _mean_opt([r.get("lap1024") for r in rows]),
        "lap1024_ratio_vs_bic4": _mean_opt(lap_ratios),
        "dark_gate_triggered_count": sum(1 for r in rows if r.get("dark_gate_triggered")),
        "normal_slice_max_abs_diff_vs_base": normal_slice_max_abs_diff_vs_base,
        "latency_mean_ms": _mean_opt([r.get("latency_ms") for r in rows]),
    }
    if is_track_b:
        summary["outside_mask_changed_bytes_max"] = _max_opt(
            [r.get("outside_mask_changed_bytes") for r in rows]
        )
    return summary


def _worst_5_arcface(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    ranked = sorted(
        (r for r in rows if r.get("delta_arcface_vs_native256") is not None),
        key=lambda r: r["delta_arcface_vs_native256"],
    )[:5]
    return [
        {
            "case_id": r["case_id"],
            "regime": r["regime"],
            "delta_arcface_vs_native256": r["delta_arcface_vs_native256"],
            "self_cos": r["self_cos"],
            "native_mean_lab_l": r["native_mean_lab_l"],
            "degraded_mean_lab_l": r["degraded_mean_lab_l"],
            "ediffiqa": r["ediffiqa"],
            "ediffiqa_delta_vs_bic4": r["ediffiqa_delta_vs_bic4"],
        }
        for r in ranked
    ]


def _worst_5_fiqa_dark(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    dark_rows = [
        r for r in rows
        if (r["native_mean_lab_l"] < DARK_LAB_L_THRESHOLD or r["degraded_mean_lab_l"] < DARK_LAB_L_THRESHOLD)
        and r.get("ediffiqa") is not None
    ]
    ranked = sorted(dark_rows, key=lambda r: r["ediffiqa"])[:5]
    return [
        {
            "case_id": r["case_id"],
            "regime": r["regime"],
            "ediffiqa": r["ediffiqa"],
            "ediffiqa_delta_vs_bic4": r["ediffiqa_delta_vs_bic4"],
            "native_mean_lab_l": r["native_mean_lab_l"],
            "degraded_mean_lab_l": r["degraded_mean_lab_l"],
            "delta_arcface_vs_native256": r["delta_arcface_vs_native256"],
            "dark_gate_triggered": r["dark_gate_triggered"],
        }
        for r in ranked
    ]


def _select_stratified_visual_ids(
    track_cases: Sequence[Mapping[str, Any]],
    native_map: Mapping[str, Mapping[str, Any]],
    worst_case_ids: Sequence[str],
    limit: int = 12,
) -> List[str]:
    """Select up to `limit` diverse cases covering dark, pixelation, codec/blur, and worst regimes."""
    by_id = {c["case_id"]: c for c in track_cases}
    picked: List[str] = []

    def _add(cid: str) -> None:
        if cid in by_id and cid not in picked and len(picked) < limit:
            picked.append(cid)

    # 1. Include up to 2 worst ArcFace cases first.
    for cid in worst_case_ids[:2]:
        _add(cid)
    # 2. Cover darkest native Lab L frames.
    darkest = sorted(track_cases, key=lambda c: native_map[c["case_id"]]["native_mean_lab_l"])
    for c in darkest[:3]:
        _add(c["case_id"])
    # 3. Cover distinct regime buckets.
    regime_order = (
        "severe_lowlight_cctv",
        "lowlight_noise",
        "joint_lowlight_blur_codec",
        "coarse_pixelation",
        "medium_pixelation",
        "fine_pixelation",
        "compound_jpeg_mosaic",
        "motion_blur",
        "heavy_codec_or_glare",
    )
    for reg in regime_order:
        match = next((c for c in track_cases if c["regime"] == reg and c["case_id"] not in picked), None)
        if match is not None:
            _add(match["case_id"])
    # 4. Fill remaining slots deterministically.
    for c in track_cases:
        _add(c["case_id"])
    return picked


def _find_matching_base_arm(arm: Mapping[str, Any], prior_arms: Sequence[Mapping[str, Any]]) -> Optional[str]:
    if arm.get("base_arm"):
        return str(arm["base_arm"])
    if not arm.get("dark_l_tone"):
        return None
    for cand in prior_arms:
        if (
            cand["type"] == "srvgg"
            and not cand.get("dark_l_tone")
            and abs(float(cand["dni_weight"]) - float(arm["dni_weight"])) < 1e-9
            and cand["color_mode"] == arm["color_mode"]
            and abs(float(cand["blend_alpha"]) - float(arm["blend_alpha"])) < 1e-9
            and cand.get("halo_damp_tau") == arm.get("halo_damp_tau")
        ):
            return str(cand["name"])
    return None


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def run_polish_round(args: argparse.Namespace) -> Dict[str, Any]:
    weights_root = Path(args.weights_root).resolve()
    sr_models_dir = Path(args.sr_models_dir).resolve()
    cohort_dir = Path(args.cohort_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    round_cfg_path = Path(args.round_config).resolve()
    out_dir = Path(args.out_dir).resolve()
    progress_log = Path(args.progress_log).resolve() if args.progress_log else None
    native_cache_dir = Path(args.native_cache_dir).resolve() if args.native_cache_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)

    _ensure_import_paths(weights_root)
    import cv2
    import numpy as np
    import torch
    from implementation.fiqa_scorer import reset_fiqa_cache

    t_start = time.monotonic()
    round_cfg = validate_round_config(json.loads(round_cfg_path.read_text(encoding="utf-8")))
    round_id = round_cfg["round_id"]
    _log(f"POLISH_START round={round_id} device={args.device} arms={len(round_cfg['arms'])}", progress_log)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False.")

    # 1. Fail-closed verification of all 7 production assets + 2 SR checkpoints.
    pin_report = verify_pinned_assets(weights_root, sr_models_dir)
    arc_onnx = _resolve_arcface_onnx(weights_root)
    _log("PINNED_ASSETS_VERIFIED (7/7 production + 2/2 SR models)", progress_log)

    # 2. Load fresh cohort manifest + verify image hashes.
    cohort_meta, cases = load_fresh_cohort(manifest_path, cohort_dir)
    track_a = [c for c in cases if c["track"] == "track_a"]
    track_b = [c for c in cases if c["track"] == "track_b"]
    clean_controls = [c for c in cases if c["track"] == "clean_controls"]
    _log(
        f"COHORT_LOADED total={len(cases)} track_a={len(track_a)} track_b={len(track_b)} clean={len(clean_controls)}",
        progress_log,
    )

    # 3. Stage 0: Authoritative native 256x256 pass or SHA-256 verified cache hit.
    native_map, used_cache, cache_zip_info = run_or_load_stage0_native(
        cases=cases,
        weights_root=weights_root,
        native_cache_dir=native_cache_dir,
        out_dir=out_dir,
        device=args.device,
        progress_log=progress_log,
    )

    # 4. Warm evaluators + compute anchor embeddings & bicubic 4x baselines.
    reset_fiqa_cache()
    fiqa_probe = _score_fiqa_batch([np.full((256, 256, 3), 128, dtype=np.uint8)])[0]
    if fiqa_probe is None:
        raise RuntimeError("eDifFIQA-T probe returned None (check ediffiqa_tiny_jun2024.onnx is a regular file).")
    arc = ArcFaceORT(arc_onnx)
    _log(f"EVALUATORS_READY fiqa_probe={fiqa_probe:.6f} arcface={arc_onnx.name}", progress_log)

    gt_embs: Dict[str, Any] = {}
    native_embs: Dict[str, Any] = {}
    native_cos_gt: Dict[str, float] = {}
    native_fiqa: Dict[str, Optional[float]] = {}
    bic4_cache: Dict[str, Any] = {}
    bic4_fiqa: Dict[str, Optional[float]] = {}
    bic4_lap: Dict[str, float] = {}

    native_imgs_for_fiqa = [native_map[c["case_id"]]["native_rgb"] for c in cases]
    native_fiqa_vals = _score_fiqa_batch(native_imgs_for_fiqa)
    bic4_imgs_for_fiqa = []
    for c in cases:
        cid = c["case_id"]
        gt_rgb = _read_rgb256(c["gt_path"])
        nat_rgb = native_map[cid]["native_rgb"]
        gt_embs[cid] = arc.embed(gt_rgb)
        native_embs[cid] = arc.embed(nat_rgb)
        native_cos_gt[cid] = _cosine(gt_embs[cid], native_embs[cid])
        bic4 = cv2.resize(nat_rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC)
        bic4_cache[cid] = bic4
        bic4_lap[cid] = _laplacian_var(bic4)
        bic4_imgs_for_fiqa.append(bic4)
    bic4_fiqa_vals = _score_fiqa_batch(bic4_imgs_for_fiqa)
    for c, nf, bf in zip(cases, native_fiqa_vals, bic4_fiqa_vals):
        cid = c["case_id"]
        native_fiqa[cid] = nf
        bic4_fiqa[cid] = bf

    # 5. Execute all parameterized arms.
    sr_cache = _SRVGGModelCache(sr_models_dir, args.device)
    arm_results: Dict[str, Any] = {}
    # Keep normal-slice outputs for exact dark_l_tone bit-identity verification (<= 2x normal frames per base arm).
    normal_outputs_by_arm: Dict[str, Dict[str, Any]] = {}
    visual_outputs_by_track_arm: Dict[str, Dict[str, Dict[str, Any]]] = {"track_a": {}, "track_b": {}}
    visual_ids_by_track: Dict[str, List[str]] = {}
    prior_arms: List[Mapping[str, Any]] = []
    save_visuals = bool(round_cfg["save_visual_samples"])
    vis_per_track = int(round_cfg["visual_per_track"])

    for arm in round_cfg["arms"]:
        arm_name = arm["name"]
        arm_type = arm["type"]
        t_arm = time.monotonic()
        _log(f"ARM_START name={arm_name} type={arm_type}", progress_log)

        base_arm_name = _find_matching_base_arm(arm, prior_arms)
        base_normal_imgs = normal_outputs_by_arm.get(base_arm_name) if base_arm_name else None
        normal_max_diff_a: Optional[int] = None
        normal_max_diff_b: Optional[int] = None
        if base_normal_imgs is not None:
            normal_max_diff_a = 0
            normal_max_diff_b = 0

        arm_rows_by_track: Dict[str, List[Dict[str, Any]]] = {"track_a": [], "track_b": [], "clean_controls": []}
        raw_clean_rows: List[Dict[str, Any]] = []
        keep_normal_for_this_arm = arm_type == "srvgg" and not arm.get("dark_l_tone")
        if keep_normal_for_this_arm:
            normal_outputs_by_arm[arm_name] = {}

        # Generate images for all cases in this arm, score FIQA in batch per track.
        out_imgs: Dict[str, Any] = {}
        dark_flags: Dict[str, bool] = {}
        lat_ms: Dict[str, float] = {}
        raw_clean_imgs: Dict[str, Any] = {}

        for c in cases:
            cid = c["case_id"]
            nat_rgb = native_map[cid]["native_rgb"]
            nat_l = native_map[cid]["native_mean_lab_l"]
            is_noop = native_map[cid]["is_clean_noop"]
            bic4 = bic4_cache[cid]

            t0 = time.perf_counter()
            if arm_type == "native_256":
                out_rgb = nat_rgb
                d_trig = False
            elif arm_type == "bicubic_4x":
                out_rgb = bic4
                d_trig = False
            else:
                if is_noop:
                    out_rgb = nat_rgb
                    d_trig = False
                else:
                    out_rgb, d_trig = apply_srvgg_arm(
                        nat_rgb,
                        bic4,
                        sr_cache,
                        arm,
                        native_mean_lab_l=nat_l,
                        is_clean_noop=False,
                    )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            out_imgs[cid] = out_rgb
            dark_flags[cid] = d_trig
            lat_ms[cid] = round(dt_ms, 3)

            # For clean controls, also evaluate raw un-bypassed arm output to quantify bypass value.
            if c["track"] == "clean_controls":
                if arm_type == "native_256":
                    raw_clean_imgs[cid] = nat_rgb
                elif arm_type == "bicubic_4x":
                    raw_clean_imgs[cid] = bic4
                else:
                    raw_img, _ = apply_srvgg_arm(
                        nat_rgb,
                        bic4,
                        sr_cache,
                        arm,
                        native_mean_lab_l=nat_l,
                        is_clean_noop=True,  # Dark gate stays off on clean frames even un-bypassed
                    )
                    raw_clean_imgs[cid] = raw_img

            # Track exact normal-slice pixel invariance for dark_l_tone verification.
            if nat_l >= DARK_LAB_L_THRESHOLD and c["track"] in ("track_a", "track_b"):
                if keep_normal_for_this_arm:
                    normal_outputs_by_arm[arm_name][cid] = out_rgb
                if base_normal_imgs is not None and cid in base_normal_imgs:
                    diff_val = _max_abs_diff_u8(out_rgb, base_normal_imgs[cid])
                    if c["track"] == "track_a":
                        normal_max_diff_a = max(normal_max_diff_a or 0, diff_val)
                    else:
                        normal_max_diff_b = max(normal_max_diff_b or 0, diff_val)

        # Score FIQA + ArcFace + Lap1024.
        ordered_imgs = [out_imgs[c["case_id"]] for c in cases]
        fiqa_vals = _score_fiqa_batch(ordered_imgs)

        for c, fiqa_v in zip(cases, fiqa_vals):
            cid = c["case_id"]
            out_rgb = out_imgs[cid]
            arm_emb = arc.embed(out_rgb)
            cos_gt = _cosine(gt_embs[cid], arm_emb)
            cos_nat = native_cos_gt[cid]
            self_cos = _cosine(native_embs[cid], arm_emb)
            delta_cos = cos_gt - cos_nat
            new_flip = bool(cos_nat >= ID_FLIP_HIGH_CONF and cos_gt < ID_FLIP_HIGH_CONF)
            rel_drop = bool(delta_cos <= ID_FLIP_REL_DROP)
            lap_v = _laplacian_var(out_rgb)
            lap_ratio = (lap_v / bic4_lap[cid]) if bic4_lap[cid] > 1e-12 else None
            nf = native_fiqa[cid]
            bf = bic4_fiqa[cid]
            s2 = native_map[cid]["stage2"]
            row = {
                "case_id": cid,
                "track": c["track"],
                "regime": c["regime"],
                "degraded_mean_lab_l": round(native_map[cid]["degraded_mean_lab_l"], 4),
                "native_mean_lab_l": round(native_map[cid]["native_mean_lab_l"], 4),
                "arcface_cos_native256": round(cos_nat, 6),
                "arcface_cos_arm": round(cos_gt, 6),
                "delta_arcface_vs_native256": round(delta_cos, 6),
                "self_cos": round(self_cos, 6),
                "new_identity_flip": new_flip,
                "new_identity_flip_rel_drop": rel_drop,
                "ediffiqa": round(fiqa_v, 6) if fiqa_v is not None else None,
                "ediffiqa_delta_vs_native256": round(fiqa_v - nf, 6) if (fiqa_v is not None and nf is not None) else None,
                "ediffiqa_delta_vs_bic4": round(fiqa_v - bf, 6) if (fiqa_v is not None and bf is not None) else None,
                "lap1024": round(lap_v, 4),
                "lap1024_ratio_vs_bic4": round(lap_ratio, 6) if lap_ratio is not None else None,
                "dark_gate_triggered": dark_flags[cid],
                "latency_ms": lat_ms[cid],
                "outside_mask_changed_bytes": int(s2["outside_mask_changed_bytes"]) if s2 else None,
            }
            arm_rows_by_track[c["track"]].append(row)

        # Evaluate raw un-bypassed clean controls.
        raw_clean_fiqa = _score_fiqa_batch([raw_clean_imgs[c["case_id"]] for c in clean_controls]) if clean_controls else []
        for c, fiqa_rc in zip(clean_controls, raw_clean_fiqa):
            cid = c["case_id"]
            r_img = raw_clean_imgs[cid]
            r_emb = arc.embed(r_img)
            cos_gt = _cosine(gt_embs[cid], r_emb)
            cos_nat = native_cos_gt[cid]
            self_cos = _cosine(native_embs[cid], r_emb)
            lap_v = _laplacian_var(r_img)
            nf = native_fiqa[cid]
            bf = bic4_fiqa[cid]
            raw_clean_rows.append(
                {
                    "case_id": cid,
                    "regime": c["regime"],
                    "degraded_mean_lab_l": round(native_map[cid]["degraded_mean_lab_l"], 4),
                    "native_mean_lab_l": round(native_map[cid]["native_mean_lab_l"], 4),
                    "delta_arcface_vs_native256": round(cos_gt - cos_nat, 6),
                    "self_cos": round(self_cos, 6),
                    "new_identity_flip": bool(cos_nat >= ID_FLIP_HIGH_CONF and cos_gt < ID_FLIP_HIGH_CONF),
                    "ediffiqa": round(fiqa_rc, 6) if fiqa_rc is not None else None,
                    "ediffiqa_delta_vs_native256": round(fiqa_rc - nf, 6) if (fiqa_rc is not None and nf is not None) else None,
                    "ediffiqa_delta_vs_bic4": round(fiqa_rc - bf, 6) if (fiqa_rc is not None and bf is not None) else None,
                    "lap1024": round(lap_v, 4),
                    "lap1024_ratio_vs_bic4": round(lap_v / bic4_lap[cid], 6) if bic4_lap[cid] > 1e-12 else None,
                    "dark_gate_triggered": False,
                    "latency_ms": lat_ms[cid],
                }
            )

        # Build per-track + dark/normal slices.
        def _build_track_block(track_key: str, normal_max_diff: Optional[int]) -> Dict[str, Any]:
            rows = arm_rows_by_track[track_key]
            is_tb = track_key == "track_b"
            dark_nat = [r for r in rows if r["native_mean_lab_l"] < DARK_LAB_L_THRESHOLD]
            norm_nat = [r for r in rows if r["native_mean_lab_l"] >= DARK_LAB_L_THRESHOLD]
            dark_deg = [r for r in rows if r["degraded_mean_lab_l"] < DARK_LAB_L_THRESHOLD]
            norm_deg = [r for r in rows if r["degraded_mean_lab_l"] >= DARK_LAB_L_THRESHOLD]
            return {
                "all": _summarize_slice(rows, is_track_b=is_tb, normal_slice_max_abs_diff_vs_base=normal_max_diff),
                "dark_native_l55": _summarize_slice(dark_nat, is_track_b=is_tb),
                "normal_native_l55": _summarize_slice(
                    norm_nat, is_track_b=is_tb, normal_slice_max_abs_diff_vs_base=normal_max_diff
                ),
                "dark_degraded_l55": _summarize_slice(dark_deg, is_track_b=is_tb),
                "normal_degraded_l55": _summarize_slice(norm_deg, is_track_b=is_tb),
                "worst_5_arcface_cases": _worst_5_arcface(rows),
                "worst_5_fiqa_dark_cases": _worst_5_fiqa_dark(rows),
            }

        track_a_block = _build_track_block("track_a", normal_max_diff_a)
        track_b_block = _build_track_block("track_b", normal_max_diff_b)
        if arm_type == "bicubic_4x":
            bypassed_mae_max: Optional[float] = None
        else:
            cc_maes: List[float] = []
            for c in clean_controls:
                cid = c["case_id"]
                nat_rgb = native_map[cid]["native_rgb"]
                out_rgb = out_imgs[cid]
                assert out_rgb.shape == nat_rgb.shape, (
                    f"Bypassed clean control shape mismatch for arm={arm_name} case={cid}: "
                    f"{out_rgb.shape} vs {nat_rgb.shape}"
                )
                cc_maes.append(_mae_u8(nat_rgb, out_rgb))
            bypassed_mae_max = _max_opt(cc_maes)

        cc_block = {
            "bypassed": _summarize_slice(arm_rows_by_track["clean_controls"], is_track_b=False),
            "raw_unbypassed": _summarize_slice(raw_clean_rows, is_track_b=False),
            "bypassed_mae_max": bypassed_mae_max,
        }

        # Pick stratified visual IDs once (using worst cases from first learned SR arm or anchor).
        if save_visuals:
            for trk, trk_cases, trk_block in (
                ("track_a", track_a, track_a_block),
                ("track_b", track_b, track_b_block),
            ):
                if trk not in visual_ids_by_track and arm_type == "srvgg":
                    worst_ids = [x["case_id"] for x in trk_block["worst_5_arcface_cases"]]
                    visual_ids_by_track[trk] = _select_stratified_visual_ids(
                        trk_cases, native_map, worst_ids, limit=vis_per_track
                    )
                if trk in visual_ids_by_track:
                    visual_outputs_by_track_arm[trk][arm_name] = {
                        cid: out_imgs[cid] for cid in visual_ids_by_track[trk]
                    }

        arm_results[arm_name] = {
            "spec": arm,
            "base_arm_compared": base_arm_name,
            "elapsed_seconds": round(time.monotonic() - t_arm, 2),
            "track_a": track_a_block,
            "track_b": track_b_block,
            "clean_controls": cc_block,
            "cases": {
                "track_a": arm_rows_by_track["track_a"],
                "track_b": arm_rows_by_track["track_b"],
                "clean_controls_bypassed": arm_rows_by_track["clean_controls"],
                "clean_controls_raw_unbypassed": raw_clean_rows,
            },
        }
        prior_arms.append(arm)
        _log(
            f"ARM_DONE name={arm_name} ta_dArc={track_a_block['all']['mean_delta_arcface']} "
            f"ta_fiqa={track_a_block['all']['ediffiqa_mean']} tb_dArc={track_b_block['all']['mean_delta_arcface']} "
            f"tb_fiqa={track_b_block['all']['ediffiqa_mean']} elapsed={arm_results[arm_name]['elapsed_seconds']}s",
            progress_log,
        )

    # 6. Export stratified 12+12 visual sample PNGs.
    visual_manifest: Dict[str, Any] = {"track_a": [], "track_b": []}
    if save_visuals:
        # Fallback if round config had no srvgg arms.
        for trk, trk_cases in (("track_a", track_a), ("track_b", track_b)):
            if trk not in visual_ids_by_track:
                visual_ids_by_track[trk] = _select_stratified_visual_ids(
                    trk_cases, native_map, [], limit=vis_per_track
                )
        vis_dir = out_dir / "visual_samples"
        case_lookup = {c["case_id"]: c for c in cases}
        bicubic_arm_names = [a["name"] for a in round_cfg["arms"] if a["type"] == "bicubic_4x"]
        for trk in ("track_a", "track_b"):
            for cid in visual_ids_by_track[trk]:
                c = case_lookup[cid]
                cdir = vis_dir / trk / cid
                _save_png_rgb(cdir / "gt.png", _read_rgb256(c["gt_path"]))
                _save_png_rgb(cdir / "degraded.png", _read_rgb256(c["degraded_path"]))
                _save_png_rgb(cdir / "native_256.png", native_map[cid]["native_rgb"])
                saved_arms: List[str] = []
                for b_arm_name in bicubic_arm_names:
                    if cid not in visual_outputs_by_track_arm[trk].get(b_arm_name, {}):
                        _save_png_rgb(cdir / f"{b_arm_name}.png", bic4_cache[cid])
                        saved_arms.append(b_arm_name)
                for arm_name, img_map in visual_outputs_by_track_arm[trk].items():
                    if cid in img_map:
                        _save_png_rgb(cdir / f"{arm_name}.png", img_map[cid])
                        saved_arms.append(arm_name)
                visual_manifest[trk].append(
                    {
                        "case_id": cid,
                        "regime": c["regime"],
                        "degraded_mean_lab_l": round(native_map[cid]["degraded_mean_lab_l"], 4),
                        "native_mean_lab_l": round(native_map[cid]["native_mean_lab_l"], 4),
                        "arms_saved": saved_arms,
                    }
                )
        _atomic_write_json(vis_dir / "visual_samples_manifest.json", visual_manifest)
        _log(
            f"VISUALS_SAVED track_a={len(visual_manifest['track_a'])} track_b={len(visual_manifest['track_b'])}",
            progress_log,
        )

    # 7. Write main receipt JSON and zip out_dir cleanly.
    stage2_summary = {
        "track_b_total": len(track_b),
        "stage2a_detected_count": sum(1 for c in track_b if (native_map[c["case_id"]]["stage2"] or {}).get("stage2a_detected")),
        "stage2b_ran_count": sum(1 for c in track_b if (native_map[c["case_id"]]["stage2"] or {}).get("stage2b_ran")),
        "mean_mask_area_pct": _mean_opt(
            [(native_map[c["case_id"]]["stage2"] or {}).get("mask_area_pct") for c in track_b]
        ),
        "outside_mask_changed_bytes_max": _max_opt(
            [(native_map[c["case_id"]]["stage2"] or {}).get("outside_mask_changed_bytes") for c in track_b]
        ),
        "mask_review_required_all_true": all(
            bool((native_map[c["case_id"]]["stage2"] or {}).get("mask_review_required", False)) for c in track_b
        )
        if track_b
        else True,
    }

    receipt: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "thesis_title": THESIS_TITLE,
        "round_id": round_id,
        "description": round_cfg["description"],
        "device": args.device,
        "cuda_name": torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else None,
        "wall_clock_seconds": round(time.monotonic() - t_start, 2),
        "cohort_manifest": str(manifest_path),
        "cohort_counts": {
            "total": len(cases),
            "track_a": len(track_a),
            "track_b": len(track_b),
            "clean_controls": len(clean_controls),
            "track_a_dark_native_l55": sum(1 for c in track_a if native_map[c["case_id"]]["native_mean_lab_l"] < DARK_LAB_L_THRESHOLD),
            "track_a_dark_degraded_l55": sum(1 for c in track_a if native_map[c["case_id"]]["degraded_mean_lab_l"] < DARK_LAB_L_THRESHOLD),
            "track_b_dark_native_l55": sum(1 for c in track_b if native_map[c["case_id"]]["native_mean_lab_l"] < DARK_LAB_L_THRESHOLD),
            "track_b_dark_degraded_l55": sum(1 for c in track_b if native_map[c["case_id"]]["degraded_mean_lab_l"] < DARK_LAB_L_THRESHOLD),
        },
        "cohort_meta": cohort_meta,
        "stage0": {
            "used_native_cache": used_cache,
            "backbone_variant": "v351_r1",
            "v351_merged_flat_sha256": EXPECTED_V351_FLAT_SHA,
            "v351_merged_canonical_sha256": EXPECTED_V351_CANONICAL_SHA,
            "cache_zip": cache_zip_info,
            "track_b_stage2_summary": stage2_summary,
        },
        "pinned_assets": pin_report,
        "round_config": round_cfg,
        "arms": arm_results,
        "visual_samples": visual_manifest,
    }

    receipt_path = out_dir / f"sr_polish_{round_id}.json"
    _atomic_write_json(receipt_path, receipt)
    out_zip_info = _zip_directory(out_dir, out_dir.parent / f"{out_dir.name}_results.zip")
    _log(
        f"POLISH_COMPLETE round={round_id} wall={receipt['wall_clock_seconds']}s "
        f"receipt={receipt_path.name} zip={out_zip_info['path']} ({out_zip_info['bytes'] / (1024 * 1024):.2f}MB)",
        progress_log,
    )
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GPU T4 Post-SR Polish Runner (50/50 Fresh Cohort)")
    p.add_argument("--cohort-dir", required=True, type=str)
    p.add_argument("--manifest", required=True, type=str)
    p.add_argument("--weights-root", required=True, type=str)
    p.add_argument("--sr-models-dir", required=True, type=str)
    p.add_argument("--round-config", required=True, type=str)
    p.add_argument("--native-cache-dir", type=str, default=None)
    p.add_argument("--out-dir", required=True, type=str)
    p.add_argument("--progress-log", type=str, default=None)
    p.add_argument("--error-log", type=str, default=None)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        run_polish_round(args)
    except Exception:
        tb = traceback.format_exc()
        if args.error_log:
            err_p = Path(args.error_log)
            err_p.parent.mkdir(parents=True, exist_ok=True)
            err_p.write_text(tb, encoding="utf-8")
        if args.progress_log:
            _log(f"POLISH_FAILED\n{tb}", Path(args.progress_log))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
