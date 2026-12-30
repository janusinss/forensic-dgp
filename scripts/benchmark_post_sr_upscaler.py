#!/usr/bin/env python3
"""Empirical 3-Way Post-SR Benchmark & Visual Contact Sheet Generator.

Thesis Title:
    Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City

Benchmarks 5 post-super-resolution arms on a deterministic 14-case cohort
(12 degraded + 2 clean controls, all 256x256 RGB V3.5.1 R1 outputs):
  1. bicubic_x2 (512x512 baseline)
  2. bicubic_x4 (1024x1024 baseline)
  3. span_x4_ch48 (1024x1024, ONNXRuntime CPU FP32)
  4. realesr_general_x4v3_dni05 (1024x1024, PyTorch CPU FP32, DNI 0.5*x4v3 + 0.5*wdn)
  5. realesr_general_x4v3_dni10 (1024x1024, PyTorch CPU FP32, DNI 1.0*x4v3)

Strict Laptop Zero-Lag Execution:
  - Single process, OMP/MKL/OPENBLAS/NUMEXPR=2, DGP_TORCH_THREADS=2
  - torch.set_num_threads(2), cv2.setNumThreads(2)
  - ORT SessionOptions(intra_op_num_threads=2, inter_op_num_threads=1)
  - Windows BelowNormal process priority (best-effort)

Strict Title Lock:
  Zero occurrence of forbidden legacy terminology in any banner, JSON field, or filename.
"""
from __future__ import annotations

import os

# Lock BLAS / OpenMP / PyTorch thread counts BEFORE importing numerical libraries.
for _env_key, _env_val in (
    ("OMP_NUM_THREADS", "2"),
    ("MKL_NUM_THREADS", "2"),
    ("OPENBLAS_NUM_THREADS", "2"),
    ("NUMEXPR_NUM_THREADS", "2"),
    ("DGP_TORCH_THREADS", "2"),
):
    os.environ.setdefault(_env_key, _env_val)

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
import psutil
import torch
from torch import nn
from torch.nn import functional as F

# Enforce thread caps explicitly after library import.
torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
cv2.setNumThreads(2)

THESIS_TITLE = "Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City"
SCHEMA_VERSION = "post-sr-benchmark-v1"

ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_APP_DIR = ROOT / "integrated_app"
EXP_DIR = ROOT / "outputs" / "exp_post_sr"
MODELS_DIR = EXP_DIR / "models"
COHORT_DIR = EXP_DIR / "cohort_14"
SR_SAMPLES_DIR = EXP_DIR / "sr_samples"
V351_R1_SAMPLES = ROOT / "outputs" / "v351_goal" / "round_r1" / "samples" / "round_v351_r1"
PIX_COHORT_MANIFEST = ROOT / "outputs" / "pixelation_ablation_v1" / "cohort_manifest.json"
E2E_DIR = ROOT / "outputs" / "e2e_100case_audit"
ARCFACE_ONNX_DEFAULT = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"

OUT_JSON_DEFAULT = EXP_DIR / "sr_benchmark.json"
OUT_PNG_DEFAULT = EXP_DIR / "visual_sr_comparison.png"

# Pinned model provenance verified prior to loading.
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "spanx4_ch48.onnx": {
        "bytes": 1_718_983,
        "sha256": "486f68040a15a9a8abc4d9f02bbf72426469a5769b789b3ccdf952cb29dd26af",
        "url": "https://storage.googleapis.com/ailia-models/span/spanx4_ch48.onnx",
        "arch": "SPAN (arXiv:2311.12770) ch48 x4 ONNX",
    },
    "realesr-general-x4v3.pth": {
        "bytes": 4_885_111,
        "sha256": "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "arch": "SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')",
    },
    "realesr-general-wdn-x4v3.pth": {
        "bytes": 4_885_111,
        "sha256": "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        "arch": "SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')",
    },
}

# Gate thresholds (fail-closed)
GATE_LATENCY_MAX_MS = 1500.0
GATE_ABS_MEAN_DELTA_ARCFACE_MAX = 0.005
GATE_MODEL_SIZE_MAX_MB = 10.0
ID_FLIP_HIGH_CONF = 0.35
ID_FLIP_DROP_MAX = -0.15

# Canonical palette for contact sheet
BG_COLOR = (12, 18, 32)
PANEL_BG = (20, 29, 47)
HEADER_BG = (17, 24, 39)
BORDER_COLOR = (51, 65, 85)
GROUP_COLORS = {
    "Pix-80": (56, 189, 248),
    "DEV-Syn": (251, 191, 36),
    "SCface/CCTV": (74, 222, 128),
}
TEXT_PRIMARY = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
ACCENT_CYAN = (34, 211, 238)


@dataclass(frozen=True)
class CohortEntry:
    case_id: str
    short_label: str
    group: str
    split: str  # "degraded" or "clean_control"
    source_kind: str  # "v351_r1_sample" or "e2e_degraded_restored_v351_r1"
    source_relpath: str
    gt_relpath: Optional[str]
    gt_kind: str  # "exact_gt", "same_id_clean_proxy", or "none_native_scface"
    pair_id: Optional[str] = None
    identity_id: Optional[str] = None


COHORT_14_SPEC: Tuple[CohortEntry, ...] = (
    # --- 4 Pix-80 (degraded) ---
    CohortEntry(
        case_id="coarse_p12_16__clean_01_studio_male__p12",
        short_label="clean_01_male | p12",
        group="Pix-80",
        split="degraded",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/coarse_p12_16__clean_01_studio_male__p12.png",
        gt_relpath="outputs/pixelation_ablation_v1/cohort/gt/clean_01_studio_male.png",
        gt_kind="exact_gt",
        identity_id="clean_01_studio_male",
    ),
    CohortEntry(
        case_id="coarse_p12_16__clean_02_studio_glasses_female__p16",
        short_label="clean_02_female | p16",
        group="Pix-80",
        split="degraded",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/coarse_p12_16__clean_02_studio_glasses_female__p16.png",
        gt_relpath="outputs/pixelation_ablation_v1/cohort/gt/clean_02_studio_glasses_female.png",
        gt_kind="exact_gt",
        identity_id="clean_02_studio_glasses_female",
    ),
    CohortEntry(
        case_id="compound_or_lowlight__clean_02_studio_glasses_female__compound_jpeg_p6",
        short_label="clean_02_female | jpeg+p6",
        group="Pix-80",
        split="degraded",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/compound_or_lowlight__clean_02_studio_glasses_female__compound_jpeg_p6.png",
        gt_relpath="outputs/pixelation_ablation_v1/cohort/gt/clean_02_studio_glasses_female.png",
        gt_kind="exact_gt",
        identity_id="clean_02_studio_glasses_female",
    ),
    CohortEntry(
        case_id="compound_or_lowlight__clean_02_studio_glasses_female__compound_jpeg_p8",
        short_label="clean_02_female | jpeg+p8",
        group="Pix-80",
        split="degraded",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/compound_or_lowlight__clean_02_studio_glasses_female__compound_jpeg_p8.png",
        gt_relpath="outputs/pixelation_ablation_v1/cohort/gt/clean_02_studio_glasses_female.png",
        gt_kind="exact_gt",
        identity_id="clean_02_studio_glasses_female",
    ),
    # --- 4 DEV-Syn (degraded) ---
    CohortEntry(
        case_id="compound_or_lowlight__ffhq_09968__global_defocus_blur",
        short_label="ffhq_09968 | defocus_blur",
        group="DEV-Syn",
        split="degraded",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/compound_or_lowlight__ffhq_09968__global_defocus_blur.png",
        # Verified: local dataset/thumbnails128x128/09968.png and asian_face_09968.jpg are different identities.
        # Same-identity clean reference proxy from v35_pilot baseline on clean FFHQ 09968 (cos=0.7964 vs blurred R1).
        gt_relpath="outputs/v35_pilot/phase4/samples/baseline/compound_or_lowlight__ffhq_09968__clear.png",
        gt_kind="same_id_clean_proxy",
        identity_id="ffhq_09968",
    ),
    CohortEntry(
        case_id="u21_lowlight_noise",
        short_label="u21 | lowlight_noise",
        group="DEV-Syn",
        split="degraded",
        source_kind="e2e_degraded_restored_v351_r1",
        source_relpath="outputs/e2e_100case_audit/degraded/u21_lowlight_noise.png",
        gt_relpath="outputs/e2e_100case_audit/gt_clean/u21_lowlight_noise.png",
        gt_kind="exact_gt",
        identity_id="u21_lowlight_noise",
    ),
    CohortEntry(
        case_id="u26_motion_blur",
        short_label="u26 | motion_blur",
        group="DEV-Syn",
        split="degraded",
        source_kind="e2e_degraded_restored_v351_r1",
        source_relpath="outputs/e2e_100case_audit/degraded/u26_motion_blur.png",
        gt_relpath="outputs/e2e_100case_audit/gt_clean/u26_motion_blur.png",
        gt_kind="exact_gt",
        identity_id="u26_motion_blur",
    ),
    CohortEntry(
        case_id="u31_heavy_codec",
        short_label="u31 | heavy_codec",
        group="DEV-Syn",
        split="degraded",
        source_kind="e2e_degraded_restored_v351_r1",
        source_relpath="outputs/e2e_100case_audit/degraded/u31_heavy_codec.png",
        gt_relpath="outputs/e2e_100case_audit/gt_clean/u31_heavy_codec.png",
        gt_kind="exact_gt",
        identity_id="u31_heavy_codec",
    ),
    # --- 4 SCface / CCTV (degraded) ---
    CohortEntry(
        case_id="dev_native_scface__scface_001_0",
        short_label="scface_001_0 (native)",
        group="SCface/CCTV",
        split="degraded",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/dev_native_scface__scface_001_0.png",
        gt_relpath=None,
        gt_kind="none_native_scface",
        pair_id="scface_001",
        identity_id="scface_001",
    ),
    CohortEntry(
        case_id="dev_native_scface__scface_001_1",
        short_label="scface_001_1 (native)",
        group="SCface/CCTV",
        split="degraded",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/dev_native_scface__scface_001_1.png",
        gt_relpath=None,
        gt_kind="none_native_scface",
        pair_id="scface_001",
        identity_id="scface_001",
    ),
    CohortEntry(
        case_id="dev_native_scface__scface_002_0",
        short_label="scface_002_0 (native)",
        group="SCface/CCTV",
        split="degraded",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/dev_native_scface__scface_002_0.png",
        gt_relpath=None,
        gt_kind="none_native_scface",
        identity_id="scface_002",
    ),
    CohortEntry(
        case_id="u36_joint_lowlight_blur_codec",
        short_label="u36 | joint_ll_blur_codec",
        group="SCface/CCTV",
        split="degraded",
        source_kind="e2e_degraded_restored_v351_r1",
        source_relpath="outputs/e2e_100case_audit/degraded/u36_joint_lowlight_blur_codec.png",
        gt_relpath="outputs/e2e_100case_audit/gt_clean/u36_joint_lowlight_blur_codec.png",
        gt_kind="exact_gt",
        identity_id="u36_joint_lowlight_blur_codec",
    ),
    # --- 2 Clean Controls ---
    CohortEntry(
        case_id="clean_controls__clean_01_studio_male__clean_control",
        short_label="clean_01_male | control",
        group="CleanControl",
        split="clean_control",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/clean_controls__clean_01_studio_male__clean_control.png",
        gt_relpath="outputs/pixelation_ablation_v1/cohort/gt/clean_01_studio_male.png",
        gt_kind="exact_gt",
        identity_id="clean_01_studio_male",
    ),
    CohortEntry(
        case_id="clean_controls__clean_02_studio_glasses_female__clean_control",
        short_label="clean_02_female | control",
        group="CleanControl",
        split="clean_control",
        source_kind="v351_r1_sample",
        source_relpath="outputs/v351_goal/round_r1/samples/round_v351_r1/clean_controls__clean_02_studio_glasses_female__clean_control.png",
        gt_relpath="outputs/pixelation_ablation_v1/cohort/gt/clean_02_studio_glasses_female.png",
        gt_kind="exact_gt",
        identity_id="clean_02_studio_glasses_female",
    ),
)


class SRVGGNetCompact(nn.Module):
    """Exact upstream Real-ESRGAN SRVGGNetCompact architecture (zero basicsr dependency)."""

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
        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.num_feat = num_feat
        self.num_conv = num_conv
        self.upscale = upscale
        self.act_type = act_type

        def _make_act() -> nn.Module:
            if act_type == "relu":
                return nn.ReLU(inplace=True)
            if act_type == "prelu":
                return nn.PReLU(num_parameters=num_feat)
            if act_type == "leakyrelu":
                return nn.LeakyReLU(negative_slope=0.1, inplace=True)
            raise ValueError(f"Unsupported act_type: {act_type}")

        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(_make_act())
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(_make_act())
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


def _set_below_normal_priority() -> str:
    try:
        proc = psutil.Process()
        if os.name == "nt" and hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            return "BELOW_NORMAL_PRIORITY_CLASS"
        proc.nice(10)
        return "nice_10"
    except Exception as exc:
        return f"unchanged ({type(exc).__name__})"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_pinned_models() -> Dict[str, Dict[str, Any]]:
    verified: Dict[str, Dict[str, Any]] = {}
    for fname, spec in MODEL_SPECS.items():
        path = MODELS_DIR / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing pinned model: {path}")
        size = path.stat().st_size
        if size != spec["bytes"]:
            raise ValueError(f"Size mismatch for {fname}: got {size}, expected {spec['bytes']}")
        sha = _sha256_file(path)
        if sha != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {fname}: got {sha}, expected {spec['sha256']}")
        verified[fname] = {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": int(size),
            "mb": round(size / (1024.0 * 1024.0), 6),
            "sha256": sha,
            "url": spec["url"],
            "arch": spec["arch"],
            "verified": True,
        }
    return verified


def _load_rgb_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _save_rgb_u8(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(path, format="PNG")


def _rss_mb() -> Tuple[float, Optional[float]]:
    mem = psutil.Process().memory_info()
    rss = mem.rss / (1024.0 * 1024.0)
    peak_wset = getattr(mem, "peak_wset", None)
    peak = (peak_wset / (1024.0 * 1024.0)) if peak_wset is not None else None
    return float(rss), (float(peak) if peak is not None else None)


def _make_ort_session(model_path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def _count_onnx_params(onnx_path: Path) -> Optional[int]:
    try:
        import onnx

        model = onnx.load(str(onnx_path))
        total = 0
        for init in model.graph.initializer:
            prod = 1
            for d in init.dims:
                prod *= int(d)
            total += prod
        return int(total)
    except Exception:
        return None


def _build_cohort_14(*, rebuild: bool = False) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Validate every GT path and populate outputs/exp_post_sr/cohort_14/."""
    COHORT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Fail-closed verification of all source & GT files before running any model.
    for entry in COHORT_14_SPEC:
        src_p = ROOT / entry.source_relpath
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing cohort source for {entry.case_id}: {src_p}")
        if entry.gt_relpath is not None:
            gt_p = ROOT / entry.gt_relpath
            if not gt_p.is_file():
                raise FileNotFoundError(f"Missing cohort GT for {entry.case_id}: {gt_p}")

    # Cross-check Pixelation-80 GT mappings against cohort_manifest.json.
    pix_manifest = json.loads(PIX_COHORT_MANIFEST.read_text(encoding="utf-8"))
    pix_gt_map = {c["case_id"]: c["gt_path"] for c in pix_manifest["cases"]}
    for entry in COHORT_14_SPEC:
        if entry.group == "Pix-80":
            pix_key = entry.case_id.split("__", 1)[1]
            expected_gt = pix_gt_map.get(pix_key)
            if expected_gt != entry.gt_relpath:
                raise ValueError(
                    f"Pix-80 GT mismatch for {entry.case_id}: manifest={expected_gt} vs spec={entry.gt_relpath}"
                )

    need_restore = [
        entry
        for entry in COHORT_14_SPEC
        if entry.source_kind == "e2e_degraded_restored_v351_r1"
        and (rebuild or not (COHORT_DIR / f"{entry.case_id}.png").is_file())
    ]

    v351_meta: Optional[Dict[str, Any]] = None
    if need_restore:
        print(f"[cohort] Restoring {len(need_restore)} degraded E2E cases ONCE via promoted V3.5.1 R1...")
        prev_sys_path = list(sys.path)
        prev_cwd = os.getcwd()
        restorer = None
        try:
            sys.path.insert(0, str(INTEGRATED_APP_DIR))
            os.chdir(str(INTEGRATED_APP_DIR))
            from implementation.runtime import load_frozen_cpu_restorer, model_contract

            contract = model_contract("v3")
            v351_meta = {
                "backbone_variant": contract.get("backbone_variant"),
                "codeformer_state_sha": contract.get("codeformer_state_sha"),
                "codeformer_merged_flat_sha256": contract.get("codeformer_merged_flat_sha256"),
                "v34_state_sha": contract.get("v34_state_sha"),
                "lora_state_sha": contract.get("lora_state_sha"),
                "restored_cases": [],
            }
            restorer = load_frozen_cpu_restorer("v3")
            with torch.no_grad():
                for entry in need_restore:
                    src_u8 = _load_rgb_u8(ROOT / entry.source_relpath)
                    if src_u8.shape != (256, 256, 3):
                        raise ValueError(f"Expected 256x256 RGB for {entry.case_id}, got {src_u8.shape}")
                    t0 = time.perf_counter()
                    out_f32 = restorer.restore_canvas(
                        src_u8,
                        observed=None,
                        verify_weights=False,
                        auto_pixelation=True,
                        clean_control=False,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    out_u8 = np.clip(np.rint(np.asarray(out_f32, dtype=np.float32) * 255.0), 0.0, 255.0).astype(np.uint8)
                    _save_rgb_u8(COHORT_DIR / f"{entry.case_id}.png", out_u8)
                    v351_meta["restored_cases"].append(
                        {
                            "case_id": entry.case_id,
                            "elapsed_ms": round(dt_ms, 2),
                            "w_pred": round(float(restorer.last_telemetry.get("w_pred", 0.0)), 6),
                            "alpha_clean": round(float(restorer.last_telemetry.get("alpha_clean", 0.0)), 6),
                            "pixelation_prefilter": restorer.last_telemetry.get("pixelation_prefilter"),
                        }
                    )
                    print(f"  restored {entry.case_id} in {dt_ms:.1f} ms")
        finally:
            del restorer
            os.chdir(prev_cwd)
            sys.path[:] = prev_sys_path

    # Copy pre-existing V3.5.1 R1 sample images verbatim.
    records: List[Dict[str, Any]] = []
    for entry in COHORT_14_SPEC:
        dst_p = COHORT_DIR / f"{entry.case_id}.png"
        if entry.source_kind == "v351_r1_sample":
            if rebuild or not dst_p.is_file():
                shutil.copy2(ROOT / entry.source_relpath, dst_p)
        img = _load_rgb_u8(dst_p)
        if img.shape != (256, 256, 3):
            raise ValueError(f"Cohort image {dst_p} expected (256,256,3), got {img.shape}")
        records.append(
            {
                "case_id": entry.case_id,
                "short_label": entry.short_label,
                "group": entry.group,
                "split": entry.split,
                "source_kind": entry.source_kind,
                "source_relpath": entry.source_relpath,
                "cohort_png_relpath": dst_p.relative_to(ROOT).as_posix(),
                "cohort_png_sha256": _sha256_file(dst_p),
                "gt_relpath": entry.gt_relpath,
                "gt_sha256": _sha256_file(ROOT / entry.gt_relpath) if entry.gt_relpath else None,
                "gt_kind": entry.gt_kind,
                "pair_id": entry.pair_id,
                "identity_id": entry.identity_id,
            }
        )

    manifest = {
        "schema": "post-sr-cohort-14-v1",
        "thesis_title": THESIS_TITLE,
        "count_total": len(records),
        "count_degraded": sum(1 for r in records if r["split"] == "degraded"),
        "count_clean_controls": sum(1 for r in records if r["split"] == "clean_control"),
        "v351_restoration_meta": v351_meta,
        "cases": records,
    }
    (COHORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return records, v351_meta


class ArcFaceORT:
    """Exact InsightFace w600k_r50.onnx CPU evaluator using INTER_AREA -> 112x112."""

    def __init__(self, onnx_path: Path) -> None:
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ArcFace ONNX model: {onnx_path}")
        self.onnx_path = onnx_path
        self.sess = _make_ort_session(onnx_path)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def embed(self, rgb_u8: np.ndarray) -> np.ndarray:
        chip = cv2.resize(np.asarray(rgb_u8, dtype=np.uint8), (112, 112), interpolation=cv2.INTER_AREA)
        blob = (chip.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None], dtype=np.float32)
        raw = self.sess.run([self.out_name], {self.in_name: blob})[0][0].astype(np.float32)
        norm = float(np.linalg.norm(raw))
        if not (norm > 1e-12 and np.isfinite(raw).all()):
            raise RuntimeError("Invalid ArcFace embedding norm or non-finite output")
        return raw / norm


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    val = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    if not math.isfinite(val):
        raise RuntimeError("Non-finite cosine similarity")
    return float(np.clip(val, -1.0, 1.0))


def _is_id_flip(cos_v351: float, cos_sr: float) -> bool:
    return bool(
        (cos_v351 >= ID_FLIP_HIGH_CONF and cos_sr < ID_FLIP_HIGH_CONF)
        or ((cos_sr - cos_v351) <= ID_FLIP_DROP_MAX)
    )


def _laplacian_var(rgb_u8: np.ndarray) -> float:
    gray = cv2.cvtColor(np.asarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    val = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return val if math.isfinite(val) else 0.0


def _score_fiqa(rgb_list: Sequence[np.ndarray]) -> List[Optional[float]]:
    prev_sys = list(sys.path)
    try:
        if str(INTEGRATED_APP_DIR) not in sys.path:
            sys.path.insert(0, str(INTEGRATED_APP_DIR))
        from implementation.fiqa_scorer import score_face_crops_fiqa

        out = score_face_crops_fiqa(rgb_list)
        return [float(x) if x is not None and math.isfinite(float(x)) else None for x in out]
    finally:
        sys.path[:] = prev_sys


def _build_arm_runners(verified_models: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Construct the 5 arm runners lazily inside one process."""
    runners: List[Dict[str, Any]] = []

    # 1. Bicubic 2x
    runners.append(
        {
            "name": "bicubic_x2",
            "label": "Bicubic 2x",
            "scale": 2,
            "runtime": "opencv_cpu",
            "is_learned": False,
            "model_bytes": 0,
            "model_mb": 0.0,
            "model_bytes_two_file": 0,
            "model_mb_two_file": 0.0,
            "param_count": 0,
            "loader": lambda: (lambda img: cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC)),
        }
    )

    # 2. Bicubic 4x
    runners.append(
        {
            "name": "bicubic_x4",
            "label": "Bicubic 4x",
            "scale": 4,
            "runtime": "opencv_cpu",
            "is_learned": False,
            "model_bytes": 0,
            "model_mb": 0.0,
            "model_bytes_two_file": 0,
            "model_mb_two_file": 0.0,
            "param_count": 0,
            "loader": lambda: (lambda img: cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_CUBIC)),
        }
    )

    # 3. SPAN x4 ch48 ONNX
    span_path = MODELS_DIR / "spanx4_ch48.onnx"
    span_params = _count_onnx_params(span_path)
    span_bytes = int(verified_models["spanx4_ch48.onnx"]["bytes"])

    def _load_span() -> Callable[[np.ndarray], np.ndarray]:
        sess = _make_ort_session(span_path)
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

        def _run(img_u8: np.ndarray) -> np.ndarray:
            x = np.ascontiguousarray(
                np.transpose(img_u8.astype(np.float32) / np.float32(255.0), (2, 0, 1))[None],
                dtype=np.float32,
            )
            y = sess.run([out_name], {in_name: x})[0][0]
            y = np.transpose(np.clip(y, 0.0, 1.0), (1, 2, 0))
            return np.clip(np.rint(y * 255.0), 0.0, 255.0).astype(np.uint8)

        return _run

    runners.append(
        {
            "name": "span_x4_ch48",
            "label": "SPAN x4 (ch48)",
            "scale": 4,
            "runtime": "onnxruntime_cpu_fp32",
            "is_learned": True,
            "model_bytes": span_bytes,
            "model_mb": round(span_bytes / (1024.0 * 1024.0), 4),
            "model_bytes_two_file": span_bytes,
            "model_mb_two_file": round(span_bytes / (1024.0 * 1024.0), 4),
            "param_count": span_params,
            "loader": _load_span,
        }
    )

    # Helper for Real-ESRGAN compact SRVGGNetCompact (DNI 0.5 and 1.0)
    x4v3_path = MODELS_DIR / "realesr-general-x4v3.pth"
    wdn_path = MODELS_DIR / "realesr-general-wdn-x4v3.pth"
    x4v3_bytes = int(verified_models["realesr-general-x4v3.pth"]["bytes"])
    wdn_bytes = int(verified_models["realesr-general-wdn-x4v3.pth"]["bytes"])

    def _make_srvgg_loader(dni_weight: float) -> Callable[[], Callable[[np.ndarray], np.ndarray]]:
        def _load() -> Callable[[np.ndarray], np.ndarray]:
            sd_main = torch.load(x4v3_path, map_location="cpu", weights_only=True)["params"]
            if abs(dni_weight - 1.0) < 1e-9:
                sd = sd_main
            else:
                sd_wdn = torch.load(wdn_path, map_location="cpu", weights_only=True)["params"]
                if set(sd_main.keys()) != set(sd_wdn.keys()):
                    raise ValueError("State-dict key mismatch between x4v3 and wdn-x4v3")
                sd = {
                    k: (dni_weight * sd_main[k].float() + (1.0 - dni_weight) * sd_wdn[k].float())
                    for k in sd_main
                }
            model = SRVGGNetCompact(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_conv=32,
                upscale=4,
                act_type="prelu",
            )
            model.load_state_dict(sd, strict=True)
            model.eval()
            model.requires_grad_(False)

            def _run(img_u8: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    x = torch.from_numpy(
                        np.ascontiguousarray(
                            np.transpose(img_u8.astype(np.float32) / np.float32(255.0), (2, 0, 1))[None],
                            dtype=np.float32,
                        )
                    )
                    y = model(x)[0].clamp_(0.0, 1.0).numpy()
                y = np.transpose(y, (1, 2, 0))
                return np.clip(np.rint(y * 255.0), 0.0, 255.0).astype(np.uint8)

            return _run

        return _load

    # 4. realesr-general-x4v3 (dni=0.5)
    runners.append(
        {
            "name": "realesr_general_x4v3_dni05",
            "label": "realesr-general-x4v3 (dni=0.5)",
            "scale": 4,
            "runtime": "pytorch_cpu_fp32",
            "is_learned": True,
            # Single pre-blended checkpoint weighs the same as x4v3 (4.66 MB); 2-file raw pair is 9.32 MB.
            "model_bytes": x4v3_bytes,
            "model_mb": round(x4v3_bytes / (1024.0 * 1024.0), 4),
            "model_bytes_two_file": x4v3_bytes + wdn_bytes,
            "model_mb_two_file": round((x4v3_bytes + wdn_bytes) / (1024.0 * 1024.0), 4),
            "param_count": 1_213_296,
            "loader": _make_srvgg_loader(0.5),
        }
    )

    # 5. realesr-general-x4v3 (dni=1.0)
    runners.append(
        {
            "name": "realesr_general_x4v3_dni10",
            "label": "realesr-general-x4v3 (dni=1.0)",
            "scale": 4,
            "runtime": "pytorch_cpu_fp32",
            "is_learned": True,
            "model_bytes": x4v3_bytes,
            "model_mb": round(x4v3_bytes / (1024.0 * 1024.0), 4),
            "model_bytes_two_file": x4v3_bytes,
            "model_mb_two_file": round(x4v3_bytes / (1024.0 * 1024.0), 4),
            "param_count": 1_213_296,
            "loader": _make_srvgg_loader(1.0),
        }
    )

    return runners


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


def _render_contact_sheet(
    degraded_records: Sequence[Mapping[str, Any]],
    v351_imgs: Mapping[str, np.ndarray],
    arm_outputs: Mapping[str, Mapping[str, np.ndarray]],
    arm_metrics: Mapping[str, Mapping[str, Any]],
    winner_name: Optional[str],
    out_png: Path,
) -> Dict[str, Any]:
    """Render 12-row x 6-col visual contact sheet with 1:1 native-res 1024px zoom strip."""
    panel_sz = 256
    zoom_crop_sz = 128  # 1:1 native pixels from 1024x1024 (no downscaling!)
    zoom_arms = (
        ("bicubic_x4", "Bic"),
        ("span_x4_ch48", "SPAN"),
        ("realesr_general_x4v3_dni05", "d0.5"),
        ("realesr_general_x4v3_dni10", "d1.0"),
    )
    zoom_strip_w = zoom_crop_sz * len(zoom_arms)  # 512px
    zoom_strip_h = zoom_crop_sz * 2  # 256px (eye row + mouth row)

    left_label_w = 210
    pad_x = 10
    pad_y = 10
    header_h = 88
    col_header_h = 46
    row_h = panel_sz + 8

    # 5 face columns (256px each) + 1 zoom strip column (512px)
    face_cols = [
        ("v351", "V3.5.1 R1 (256px)"),
        ("bicubic_x4", "Bicubic 4x (1024->256)"),
        ("span_x4_ch48", "SPAN x4 ch48"),
        ("realesr_general_x4v3_dni05", "realesr-x4v3 (dni=0.5)"),
        ("realesr_general_x4v3_dni10", "realesr-x4v3 (dni=1.0)"),
    ]

    canvas_w = (
        pad_x
        + left_label_w
        + pad_x
        + len(face_cols) * (panel_sz + pad_x)
        + zoom_strip_w
        + pad_x
    )
    canvas_h = header_h + col_header_h + len(degraded_records) * (row_h + pad_y) + 34

    img = Image.new("RGB", (canvas_w, canvas_h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(22, bold=True)
    f_sub = _load_font(13, bold=False)
    f_col = _load_font(14, bold=True)
    f_col_sm = _load_font(11, bold=False)
    f_row = _load_font(13, bold=True)
    f_row_sm = _load_font(11, bold=False)
    f_badge = _load_font(10, bold=True)

    # Top title banner
    draw.rectangle([0, 0, canvas_w, header_h], fill=HEADER_BG)
    draw.line([0, header_h, canvas_w, header_h], fill=ACCENT_CYAN, width=2)
    draw.text((18, 14), THESIS_TITLE, fill=TEXT_PRIMARY, font=f_title)
    subtitle = (
        "Empirical Post-SR Upscaler Benchmark (12 Degraded Cases: 4 Pix-80 | 4 DEV-Syn | 4 SCface/CCTV)  "
        "|  All SR Arms 1024x1024  |  Right Strip: 1:1 Native Pixels (Zero Downscaling)"
    )
    draw.text((18, 46), subtitle, fill=TEXT_MUTED, font=f_sub)
    win_txt = f"Winner (fail-closed gates): {winner_name}" if winner_name else "Winner (fail-closed gates): NONE"
    draw.text((18, 65), win_txt, fill=(74, 222, 128) if winner_name else (248, 113, 113), font=f_col_sm)

    # Column headers
    y_col = header_h + 6
    x = pad_x + left_label_w + pad_x
    for key, label in face_cols:
        is_win = key == winner_name
        hdr_fill = (16, 48, 42) if is_win else PANEL_BG
        border = (74, 222, 128) if is_win else BORDER_COLOR
        draw.rectangle([x, y_col, x + panel_sz, y_col + col_header_h - 6], fill=hdr_fill, outline=border, width=2 if is_win else 1)
        title_str = f"{label} *" if is_win else label
        draw.text((x + 8, y_col + 5), title_str, fill=TEXT_PRIMARY, font=f_col)
        if key == "v351":
            sub_str = "Native baseline input"
        else:
            m = arm_metrics[key]
            fiqa = m["ediffiqa_t"]
            p50 = m["cpu_fp32_p50_ms"]
            sub_str = f"p50={p50:.0f}ms | FIQA={fiqa:.4f}" if fiqa is not None else f"p50={p50:.0f}ms"
        draw.text((x + 8, y_col + 23), sub_str, fill=TEXT_MUTED, font=f_col_sm)
        x += panel_sz + pad_x

    # Zoom strip header
    draw.rectangle([x, y_col, x + zoom_strip_w, y_col + col_header_h - 6], fill=PANEL_BG, outline=ACCENT_CYAN, width=1)
    draw.text((x + 8, y_col + 5), "1:1 Native 1024px Eye (top) + Mouth (bottom) Zoom Strip", fill=ACCENT_CYAN, font=f_col)
    draw.text((x + 8, y_col + 23), "Bicubic 4x  |  SPAN x4 ch48  |  x4v3 dni=0.5  |  x4v3 dni=1.0  (128x128 native px each)", fill=TEXT_MUTED, font=f_col_sm)

    # Canonical FFHQ-aligned centers in 1024x1024 coords (eye band centered around left/right eye, mouth centered)
    # Using exact 128x128 native crop (no resizing!):
    # Left eye center (approx x=352, y=424) -> [288:416, 360:488]
    # Mouth center    (approx x=512, y=716) -> [448:576, 652:780]
    eye_box = (288, 360, 288 + zoom_crop_sz, 360 + zoom_crop_sz)
    mouth_box = (448, 652, 448 + zoom_crop_sz, 652 + zoom_crop_sz)

    y_row = header_h + col_header_h + 6
    for idx, rec in enumerate(degraded_records):
        cid = rec["case_id"]
        group = rec["group"]
        gcol = GROUP_COLORS.get(group, TEXT_MUTED)

        # Left label box
        draw.rectangle([pad_x, y_row, pad_x + left_label_w, y_row + panel_sz], fill=PANEL_BG, outline=BORDER_COLOR, width=1)
        draw.rectangle([pad_x, y_row, pad_x + 6, y_row + panel_sz], fill=gcol)
        draw.text((pad_x + 14, y_row + 12), f"#{idx+1:02d}  {group}", fill=gcol, font=f_col)
        draw.text((pad_x + 14, y_row + 34), rec["short_label"], fill=TEXT_PRIMARY, font=f_row)
        gt_note = {
            "exact_gt": "GT: exact paired",
            "same_id_clean_proxy": "GT: clean proxy*",
            "none_native_scface": "GT: native (no GT)",
        }.get(rec["gt_kind"], rec["gt_kind"])
        draw.text((pad_x + 14, y_row + 58), gt_note, fill=TEXT_MUTED, font=f_row_sm)

        # Per-case ArcFace self-cos summary for learned SR arms
        y_stat = y_row + 86
        for key, tag in (("span_x4_ch48", "SPAN"), ("realesr_general_x4v3_dni05", "d0.5"), ("realesr_general_x4v3_dni10", "d1.0")):
            pc = arm_metrics[key]["per_case_by_id"][cid]
            d_gt = pc["delta_arcface_vs_gt"]
            sc = pc["roundtrip_self_cos"]
            txt = f"{tag}: self={sc:.3f}" + (f" dGT={d_gt:+.3f}" if d_gt is not None else "")
            draw.text((pad_x + 14, y_stat), txt, fill=TEXT_MUTED, font=f_row_sm)
            y_stat += 18

        # Small note about zoom crop coords
        draw.text((pad_x + 14, y_row + panel_sz - 34), "Top strip: L-eye 128px", fill=TEXT_MUTED, font=f_row_sm)
        draw.text((pad_x + 14, y_row + panel_sz - 18), "Bot strip: Mouth 128px", fill=TEXT_MUTED, font=f_row_sm)

        # Face panels
        x = pad_x + left_label_w + pad_x
        for key, _ in face_cols:
            if key == "v351":
                panel_arr = v351_imgs[cid]
            else:
                sr_arr = arm_outputs[key][cid]
                panel_arr = cv2.resize(sr_arr, (panel_sz, panel_sz), interpolation=cv2.INTER_AREA)
            panel_pil = Image.fromarray(panel_arr, mode="RGB")
            img.paste(panel_pil, (x, y_row))
            border = (74, 222, 128) if key == winner_name else BORDER_COLOR
            draw.rectangle([x, y_row, x + panel_sz - 1, y_row + panel_sz - 1], outline=border, width=2 if key == winner_name else 1)
            x += panel_sz + pad_x

        # 1:1 native-resolution Eye + Mouth Zoom Strip (zero downscaling!)
        zx = x
        for z_idx, (arm_key, z_label) in enumerate(zoom_arms):
            sr_arr = arm_outputs[arm_key][cid]
            ex0, ey0, ex1, ey1 = eye_box
            mx0, my0, mx1, my1 = mouth_box
            eye_patch = sr_arr[ey0:ey1, ex0:ex1]
            mouth_patch = sr_arr[my0:my1, mx0:mx1]
            tx = zx + z_idx * zoom_crop_sz
            img.paste(Image.fromarray(eye_patch, mode="RGB"), (tx, y_row))
            img.paste(Image.fromarray(mouth_patch, mode="RGB"), (tx, y_row + zoom_crop_sz))
            # Crisp subtle dividers & badge
            draw.rectangle([tx, y_row, tx + zoom_crop_sz - 1, y_row + zoom_crop_sz - 1], outline=BORDER_COLOR, width=1)
            draw.rectangle([tx, y_row + zoom_crop_sz, tx + zoom_crop_sz - 1, y_row + zoom_strip_h - 1], outline=BORDER_COLOR, width=1)
            badge_bg = (16, 48, 42) if arm_key == winner_name else (15, 23, 42)
            draw.rectangle([tx + 2, y_row + 2, tx + 38, y_row + 15], fill=badge_bg)
            draw.text((tx + 5, y_row + 3), z_label, fill=(74, 222, 128) if arm_key == winner_name else TEXT_PRIMARY, font=f_badge)

        draw.rectangle([zx, y_row, zx + zoom_strip_w - 1, y_row + zoom_strip_h - 1], outline=ACCENT_CYAN, width=1)
        y_row += row_h + pad_y

    # Footer note
    footer = (
        "*ffhq_09968 uses same-identity clean proxy (outputs/v35_pilot/phase4/samples/baseline/compound_or_lowlight__ffhq_09968__clear.png); "
        "excluded from exact-GT aggregate gates (n=8) and reported separately (n=9).  "
        "Zoom strip uses unscaled 1:1 native pixels from 1024x1024 outputs."
    )
    draw.text((18, canvas_h - 24), footer, fill=TEXT_MUTED, font=f_col_sm)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG", compress_level=6)
    return {
        "path": out_png.relative_to(ROOT).as_posix(),
        "width": int(img.width),
        "height": int(img.height),
        "bytes": int(out_png.stat().st_size),
    }


def _assert_no_forbidden_word(payload: str, label: str) -> None:
    if "forensic" in payload.lower():
        raise AssertionError(f"Forbidden title token detected in {label}")


def run_benchmark(
    *,
    rebuild_cohort: bool = False,
    save_sr_samples: bool = True,
    out_json: Path = OUT_JSON_DEFAULT,
    out_png: Path = OUT_PNG_DEFAULT,
) -> Dict[str, Any]:
    prio = _set_below_normal_priority()
    rss_start, peak_start = _rss_mb()
    print(f"[init] {THESIS_TITLE}")
    print(f"[init] python={sys.executable} | priority={prio} | cuda={torch.cuda.is_available()} | rss={rss_start:.1f} MB")

    verified_models = _verify_pinned_models()
    print("[init] Pinned models verified (size + SHA-256).")

    cohort_records, v351_meta = _build_cohort_14(rebuild=rebuild_cohort)
    degraded_records = [r for r in cohort_records if r["split"] == "degraded"]
    clean_records = [r for r in cohort_records if r["split"] == "clean_control"]
    print(f"[cohort] Loaded {len(cohort_records)} cases ({len(degraded_records)} degraded, {len(clean_records)} clean controls).")

    # Load all 256x256 V3.5.1 R1 cohort images and paired GT images.
    v351_imgs: Dict[str, np.ndarray] = {
        r["case_id"]: _load_rgb_u8(ROOT / r["cohort_png_relpath"]) for r in cohort_records
    }
    gt_imgs: Dict[str, np.ndarray] = {
        r["case_id"]: _load_rgb_u8(ROOT / r["gt_relpath"]) for r in cohort_records if r["gt_relpath"]
    }

    # Precompute ArcFace embeddings for V3.5.1 R1 and GT images (identical INTER_AREA -> 112x112).
    arcface = ArcFaceORT(ARCFACE_ONNX_DEFAULT)
    arc_v351: Dict[str, np.ndarray] = {cid: arcface.embed(im) for cid, im in v351_imgs.items()}
    arc_gt: Dict[str, np.ndarray] = {cid: arcface.embed(im) for cid, im in gt_imgs.items()}
    cos_v351_vs_gt: Dict[str, float] = {cid: _cosine(arc_v351[cid], arc_gt[cid]) for cid in arc_gt}
    scface_v351_pair_cos = _cosine(
        arc_v351["dev_native_scface__scface_001_0"],
        arc_v351["dev_native_scface__scface_001_1"],
    )

    # Baseline V3.5.1 R1 FIQA & Laplacian on 12 degraded + 2 clean controls
    deg_ids = [r["case_id"] for r in degraded_records]
    cc_ids = [r["case_id"] for r in clean_records]
    v351_fiqa_deg = _score_fiqa([v351_imgs[cid] for cid in deg_ids])
    v351_fiqa_cc = _score_fiqa([v351_imgs[cid] for cid in cc_ids])
    v351_fiqa_deg_mean = float(np.mean([v for v in v351_fiqa_deg if v is not None]))
    v351_fiqa_cc_mean = float(np.mean([v for v in v351_fiqa_cc if v is not None]))
    v351_lap_256_deg_mean = float(np.mean([_laplacian_var(v351_imgs[cid]) for cid in deg_ids]))

    print(
        f"[baseline] V3.5.1 R1 (256px): ediffiqa_t={v351_fiqa_deg_mean:.6f} "
        f"| scface_001_pair_cos={scface_v351_pair_cos:.6f} | lap256={v351_lap_256_deg_mean:.2f}"
    )

    runners = _build_arm_runners(verified_models)
    arm_results: Dict[str, Dict[str, Any]] = {}
    arm_outputs_for_sheet: Dict[str, Dict[str, np.ndarray]] = {}
    bicubic_x4_lap1024_mean: Optional[float] = None
    bicubic_x4_lap256_mean: Optional[float] = None
    bicubic_x4_fiqa_mean: Optional[float] = None

    for spec in runners:
        arm_name = spec["name"]
        print(f"\n[arm] Running {arm_name} ({spec['runtime']}, scale={spec['scale']}x)...")
        rss_before, _ = _rss_mb()
        fn = spec["loader"]()
        rss_after_load, _ = _rss_mb()

        # 2 warmup passes on first degraded image (excluded from timings)
        warm_img = v351_imgs[deg_ids[0]]
        for _ in range(2):
            _ = fn(warm_img)

        deg_outputs: Dict[str, np.ndarray] = {}
        deg_latencies_ms: List[float] = []
        peak_rss_during_arm = rss_after_load

        for rec in degraded_records:
            cid = rec["case_id"]
            inp = v351_imgs[cid]
            t0 = time.perf_counter()
            out_u8 = fn(inp)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            expected_sz = 256 * spec["scale"]
            if out_u8.shape != (expected_sz, expected_sz, 3):
                raise RuntimeError(f"{arm_name} produced wrong shape {out_u8.shape}, expected {(expected_sz, expected_sz, 3)}")
            deg_outputs[cid] = out_u8
            deg_latencies_ms.append(dt_ms)
            r_now, _ = _rss_mb()
            if r_now > peak_rss_during_arm:
                peak_rss_during_arm = r_now

        # 2 clean controls evaluated separately
        cc_outputs: Dict[str, np.ndarray] = {}
        cc_latencies_ms: List[float] = []
        for rec in clean_records:
            cid = rec["case_id"]
            inp = v351_imgs[cid]
            t0 = time.perf_counter()
            out_u8 = fn(inp)
            cc_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            cc_outputs[cid] = out_u8

        # Optionally save native SR outputs for cold inspection
        if save_sr_samples and spec["scale"] == 4:
            out_dir = SR_SAMPLES_DIR / arm_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for cid, arr in deg_outputs.items():
                _save_rgb_u8(out_dir / f"{cid}.png", arr)

        if spec["scale"] == 4:
            arm_outputs_for_sheet[arm_name] = deg_outputs

        # Compute FIQA scores on native SR outputs
        fiqa_deg = _score_fiqa([deg_outputs[cid] for cid in deg_ids])
        fiqa_cc = _score_fiqa([cc_outputs[cid] for cid in cc_ids])
        fiqa_deg_mean = float(np.mean([v for v in fiqa_deg if v is not None]))
        fiqa_cc_mean = float(np.mean([v for v in fiqa_cc if v is not None]))

        # Compute per-case biometric drift, sharpness & downsampled 256px fidelity
        per_case: List[Dict[str, Any]] = []
        per_case_by_id: Dict[str, Dict[str, Any]] = {}
        self_cos_deg: List[float] = []
        deltas_exact_gt: List[float] = []
        deltas_incl_proxy: List[float] = []
        flips_exact_gt = 0
        flips_incl_proxy = 0
        lap_native_vals: List[float] = []
        lap_256_vals: List[float] = []
        mae_256_vs_v351_vals: List[float] = []

        for idx, rec in enumerate(degraded_records):
            cid = rec["case_id"]
            sr_u8 = deg_outputs[cid]
            emb_sr = arcface.embed(sr_u8)
            self_c = _cosine(emb_sr, arc_v351[cid])
            self_cos_deg.append(self_c)

            cos_gt_sr: Optional[float] = None
            cos_gt_base: Optional[float] = None
            delta_gt: Optional[float] = None
            is_flip = False
            if cid in arc_gt:
                cos_gt_base = cos_v351_vs_gt[cid]
                cos_gt_sr = _cosine(emb_sr, arc_gt[cid])
                delta_gt = cos_gt_sr - cos_gt_base
                is_flip = _is_id_flip(cos_gt_base, cos_gt_sr)
                deltas_incl_proxy.append(delta_gt)
                if is_flip:
                    flips_incl_proxy += 1
                if rec["gt_kind"] == "exact_gt":
                    deltas_exact_gt.append(delta_gt)
                    if is_flip:
                        flips_exact_gt += 1

            lap_nat = _laplacian_var(sr_u8)
            sr_256 = cv2.resize(sr_u8, (256, 256), interpolation=cv2.INTER_AREA)
            lap_256 = _laplacian_var(sr_256)
            mae_256 = float(np.abs(sr_256.astype(np.float32) - v351_imgs[cid].astype(np.float32)).mean() / 255.0)
            lap_native_vals.append(lap_nat)
            lap_256_vals.append(lap_256)
            mae_256_vs_v351_vals.append(mae_256)

            row = {
                "case_id": cid,
                "group": rec["group"],
                "gt_kind": rec["gt_kind"],
                "latency_ms": round(deg_latencies_ms[idx], 3),
                "roundtrip_self_cos": round(self_c, 6),
                "cos_gt_v351": round(cos_gt_base, 6) if cos_gt_base is not None else None,
                "cos_gt_sr": round(cos_gt_sr, 6) if cos_gt_sr is not None else None,
                "delta_arcface_vs_gt": round(delta_gt, 6) if delta_gt is not None else None,
                "new_identity_flip": bool(is_flip),
                "ediffiqa_t": round(fiqa_deg[idx], 6) if fiqa_deg[idx] is not None else None,
                "ediffiqa_t_v351": round(v351_fiqa_deg[idx], 6) if v351_fiqa_deg[idx] is not None else None,
                "laplacian_var_native": round(lap_nat, 4),
                "laplacian_var_256": round(lap_256, 4),
                "mae_256_vs_v351": round(mae_256, 6),
            }
            per_case.append(row)
            per_case_by_id[cid] = row

        # Real SCface same-ID pair check
        emb_sc0 = arcface.embed(deg_outputs["dev_native_scface__scface_001_0"])
        emb_sc1 = arcface.embed(deg_outputs["dev_native_scface__scface_001_1"])
        scface_pair_cos = _cosine(emb_sc0, emb_sc1)
        scface_pair_delta = scface_pair_cos - scface_v351_pair_cos
        scface_pair_flip = _is_id_flip(scface_v351_pair_cos, scface_pair_cos)

        # Clean controls separately
        cc_per_case: List[Dict[str, Any]] = []
        cc_self_cos: List[float] = []
        cc_deltas: List[float] = []
        for idx, rec in enumerate(clean_records):
            cid = rec["case_id"]
            sr_u8 = cc_outputs[cid]
            emb_sr = arcface.embed(sr_u8)
            sc = _cosine(emb_sr, arc_v351[cid])
            cg_b = cos_v351_vs_gt[cid]
            cg_s = _cosine(emb_sr, arc_gt[cid])
            d = cg_s - cg_b
            cc_self_cos.append(sc)
            cc_deltas.append(d)
            cc_per_case.append(
                {
                    "case_id": cid,
                    "latency_ms": round(cc_latencies_ms[idx], 3),
                    "roundtrip_self_cos": round(sc, 6),
                    "cos_gt_v351": round(cg_b, 6),
                    "cos_gt_sr": round(cg_s, 6),
                    "delta_arcface_vs_gt": round(d, 6),
                    "ediffiqa_t": round(fiqa_cc[idx], 6) if fiqa_cc[idx] is not None else None,
                }
            )

        p50_ms = float(np.percentile(deg_latencies_ms, 50.0))
        p95_ms = float(np.percentile(deg_latencies_ms, 95.0))
        mean_ms = float(np.mean(deg_latencies_ms))
        lap_nat_mean = float(np.mean(lap_native_vals))
        lap_256_mean = float(np.mean(lap_256_vals))

        if arm_name == "bicubic_x4":
            bicubic_x4_lap1024_mean = lap_nat_mean
            bicubic_x4_lap256_mean = lap_256_mean
            bicubic_x4_fiqa_mean = fiqa_deg_mean

        # Release model references promptly to keep laptop RAM low.
        del fn
        _, proc_peak_wset = _rss_mb()

        arm_results[arm_name] = {
            "name": arm_name,
            "label": spec["label"],
            "scale": spec["scale"],
            "output_hw": [256 * spec["scale"], 256 * spec["scale"]],
            "runtime": spec["runtime"],
            "is_learned": spec["is_learned"],
            "model_bytes": spec["model_bytes"],
            "model_mb": spec["model_mb"],
            "model_bytes_two_file": spec["model_bytes_two_file"],
            "model_mb_two_file": spec["model_mb_two_file"],
            "param_count": spec["param_count"],
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_fp32_p50_ms": round(p50_ms, 3),
            "cpu_fp32_p95_ms": round(p95_ms, 3),
            "cpu_fp32_mean_ms": round(mean_ms, 3),
            "rss_before_mb": round(rss_before, 2),
            "rss_after_load_mb": round(rss_after_load, 2),
            "rss_delta_mb": round(max(0.0, peak_rss_during_arm - rss_before), 2),
            "peak_rss_mb": round(peak_rss_during_arm, 2),
            "process_peak_wset_mb": round(proc_peak_wset, 2) if proc_peak_wset is not None else None,
            "roundtrip_self_cos_mean": round(float(np.mean(self_cos_deg)), 6),
            "roundtrip_self_cos_min": round(float(np.min(self_cos_deg)), 6),
            # Exact GT-paired degraded cases (n=8: 4 Pix-80 + u21 + u26 + u31 + u36)
            "exact_gt_paired_count": len(deltas_exact_gt),
            "mean_delta_arcface": round(float(np.mean(deltas_exact_gt)), 6),
            "worst_case_delta_arcface": round(float(np.min(deltas_exact_gt)), 6),
            "max_abs_delta_arcface": round(float(np.max(np.abs(deltas_exact_gt))), 6),
            "new_identity_flips_exact_gt": int(flips_exact_gt),
            # Including ffhq_09968 same-identity clean proxy (n=9)
            "incl_proxy_paired_count": len(deltas_incl_proxy),
            "mean_delta_arcface_incl_proxy": round(float(np.mean(deltas_incl_proxy)), 6),
            "worst_case_delta_arcface_incl_proxy": round(float(np.min(deltas_incl_proxy)), 6),
            "max_abs_delta_arcface_incl_proxy": round(float(np.max(np.abs(deltas_incl_proxy))), 6),
            "new_identity_flips_incl_proxy": int(flips_incl_proxy),
            # Real SCface 001 pair
            "scface_001_pair_cos_v351": round(scface_v351_pair_cos, 6),
            "scface_001_pair_cos_sr": round(scface_pair_cos, 6),
            "scface_001_pair_delta": round(scface_pair_delta, 6),
            "scface_001_pair_flip": bool(scface_pair_flip),
            # Combined flip count across exact GT + SCface pair
            "new_identity_flips": int(flips_exact_gt + (1 if scface_pair_flip else 0)),
            "ediffiqa_t": round(fiqa_deg_mean, 6),
            "delta_ediffiqa_vs_v351": round(fiqa_deg_mean - v351_fiqa_deg_mean, 6),
            "laplacian_var_native": round(lap_nat_mean, 4),
            "laplacian_var_256": round(lap_256_mean, 4),
            "laplacian_var_ratio_256_vs_v351": round(lap_256_mean / max(v351_lap_256_deg_mean, 1e-12), 6),
            "mae_256_vs_v351": round(float(np.mean(mae_256_vs_v351_vals)), 6),
            "clean_controls": {
                "count": len(cc_per_case),
                "roundtrip_self_cos_mean": round(float(np.mean(cc_self_cos)), 6),
                "mean_delta_arcface": round(float(np.mean(cc_deltas)), 6),
                "ediffiqa_t": round(fiqa_cc_mean, 6),
                "delta_ediffiqa_vs_v351": round(fiqa_cc_mean - v351_fiqa_cc_mean, 6),
                "per_case": cc_per_case,
            },
            "per_case": per_case,
            "per_case_by_id": per_case_by_id,
        }
        print(
            f"  p50={p50_ms:.1f}ms p95={p95_ms:.1f}ms | peak_rss={peak_rss_during_arm:.1f}MB | "
            f"self_cos={np.mean(self_cos_deg):.4f} (min {np.min(self_cos_deg):.4f}) | "
            f"dArcGT={np.mean(deltas_exact_gt):+.5f} flips={flips_exact_gt + int(scface_pair_flip)} | "
            f"FIQA={fiqa_deg_mean:.5f} (dV351={fiqa_deg_mean - v351_fiqa_deg_mean:+.5f}) | "
            f"lapNat={lap_nat_mean:.1f}"
        )

    assert bicubic_x4_lap1024_mean is not None and bicubic_x4_lap256_mean is not None and bicubic_x4_fiqa_mean is not None

    # Populate relative metrics vs bicubic_x4 and fail-closed gates
    gate_matrix: Dict[str, Dict[str, Any]] = {}
    for arm_name, res in arm_results.items():
        res["delta_ediffiqa_vs_bicubic_x4"] = round(res["ediffiqa_t"] - bicubic_x4_fiqa_mean, 6)
        res["laplacian_var_ratio_vs_bicubic_x4"] = round(
            res["laplacian_var_native"] / max(bicubic_x4_lap1024_mean, 1e-12), 6
        )
        res["laplacian_var_ratio_256_vs_bicubic_x4"] = round(
            res["laplacian_var_256"] / max(bicubic_x4_lap256_mean, 1e-12), 6
        )

        g_lat = bool(res["cpu_fp32_p50_ms"] <= GATE_LATENCY_MAX_MS)
        g_bio = bool(
            abs(res["mean_delta_arcface"]) <= GATE_ABS_MEAN_DELTA_ARCFACE_MAX
            and res["new_identity_flips"] == 0
        )
        g_bio_incl_proxy = bool(
            abs(res["mean_delta_arcface_incl_proxy"]) <= GATE_ABS_MEAN_DELTA_ARCFACE_MAX
            and res["new_identity_flips_incl_proxy"] == 0
            and not res["scface_001_pair_flip"]
        )
        g_size_single = bool(res["model_mb"] <= GATE_MODEL_SIZE_MAX_MB)
        g_size_two_file = bool(res["model_mb_two_file"] <= GATE_MODEL_SIZE_MAX_MB)
        g_size = bool(g_size_single and g_size_two_file)
        g_fiqa = bool(res["ediffiqa_t"] >= bicubic_x4_fiqa_mean)
        all_passed = bool(g_lat and g_bio and g_size and g_fiqa)

        gate_matrix[arm_name] = {
            "is_learned": res["is_learned"],
            "gate_latency_le_1500ms": g_lat,
            "gate_biometric_drift": g_bio,
            "gate_biometric_drift_incl_proxy": g_bio_incl_proxy,
            "gate_model_size_le_10mb": g_size,
            "gate_model_size_single_file_le_10mb": g_size_single,
            "gate_model_size_two_file_le_10mb": g_size_two_file,
            "gate_fiqa_ge_bicubic": g_fiqa,
            "all_gates_passed": all_passed,
            "values": {
                "cpu_fp32_p50_ms": res["cpu_fp32_p50_ms"],
                "mean_delta_arcface": res["mean_delta_arcface"],
                "mean_delta_arcface_incl_proxy": res["mean_delta_arcface_incl_proxy"],
                "new_identity_flips": res["new_identity_flips"],
                "model_mb": res["model_mb"],
                "model_mb_two_file": res["model_mb_two_file"],
                "ediffiqa_t": res["ediffiqa_t"],
                "bicubic_x4_ediffiqa_t": round(bicubic_x4_fiqa_mean, 6),
            },
        }

    # Winner selection strictly among learned SR candidates passing ALL 4 gates
    passing_candidates = [
        arm_results[name]
        for name, gm in gate_matrix.items()
        if gm["is_learned"] and gm["all_gates_passed"]
    ]
    passing_candidates.sort(
        key=lambda r: (
            -float(r["ediffiqa_t"]),
            abs(float(r["mean_delta_arcface"])),
            float(r["cpu_fp32_p50_ms"]),
        )
    )
    winner_name = passing_candidates[0]["name"] if passing_candidates else None

    # Render contact sheet
    sheet_info = _render_contact_sheet(
        degraded_records=degraded_records,
        v351_imgs=v351_imgs,
        arm_outputs=arm_outputs_for_sheet,
        arm_metrics=arm_results,
        winner_name=winner_name,
        out_png=out_png,
    )
    print(f"\n[sheet] Saved {sheet_info['path']} ({sheet_info['width']}x{sheet_info['height']}, {sheet_info['bytes']} B)")

    # Strip internal lookup map before serializing JSON
    arms_clean: Dict[str, Any] = {}
    for arm_name, res in arm_results.items():
        arms_clean[arm_name] = {k: v for k, v in res.items() if k != "per_case_by_id"}

    payload: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "thesis_title": THESIS_TITLE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_executable": sys.executable,
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
            "opencv_version": cv2.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "thread_caps": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
                "DGP_TORCH_THREADS": os.environ.get("DGP_TORCH_THREADS"),
                "torch_num_threads": torch.get_num_threads(),
                "ort_intra_op_num_threads": 2,
                "ort_inter_op_num_threads": 1,
            },
            "process_priority": prio,
            "rss_start_mb": round(rss_start, 2),
            "peak_wset_start_mb": round(peak_start, 2) if peak_start is not None else None,
        },
        "models_verified": verified_models,
        "arcface_backbone": {
            "path": str(ARCFACE_ONNX_DEFAULT),
            "preprocessing": "cv2.resize(..., (112, 112), INTER_AREA), RGB float32, (x - 127.5) / 127.5, NCHW",
            "id_flip_rule": "cos_v351 >= 0.35 and cos_sr < 0.35 OR (cos_sr - cos_v351) <= -0.15",
        },
        "cohort": {
            "dir": COHORT_DIR.relative_to(ROOT).as_posix(),
            "count_total": len(cohort_records),
            "count_degraded": len(degraded_records),
            "count_clean_controls": len(clean_records),
            "exact_gt_degraded_count": sum(1 for r in degraded_records if r["gt_kind"] == "exact_gt"),
            "proxy_gt_degraded_count": sum(1 for r in degraded_records if r["gt_kind"] == "same_id_clean_proxy"),
            "native_scface_count": sum(1 for r in degraded_records if r["gt_kind"] == "none_native_scface"),
            "v351_restoration_meta": v351_meta,
            "cases": cohort_records,
        },
        "baseline_v351_r1_256": {
            "output_hw": [256, 256],
            "ediffiqa_t": round(v351_fiqa_deg_mean, 6),
            "ediffiqa_t_clean_controls": round(v351_fiqa_cc_mean, 6),
            "laplacian_var_256": round(v351_lap_256_deg_mean, 4),
            "scface_001_pair_cos": round(scface_v351_pair_cos, 6),
            "cos_vs_gt_per_case": {k: round(v, 6) for k, v in cos_v351_vs_gt.items()},
        },
        "gate_thresholds": {
            "gate_latency_le_1500ms": GATE_LATENCY_MAX_MS,
            "gate_abs_mean_delta_arcface_le": GATE_ABS_MEAN_DELTA_ARCFACE_MAX,
            "gate_new_identity_flips_eq": 0,
            "gate_model_size_le_10mb": GATE_MODEL_SIZE_MAX_MB,
            "gate_fiqa_ge_bicubic": round(bicubic_x4_fiqa_mean, 6),
        },
        "arms": arms_clean,
        "gate_matrix": gate_matrix,
        "recommended_winner": winner_name,
        "winner_selection_rule": (
            "Among learned SR candidates passing ALL 4 fail-closed gates, rank by highest ediffiqa_t, "
            "then lowest |mean_delta_arcface|, then lowest cpu_fp32_p50_ms."
        ),
        "visual_contact_sheet": sheet_info,
    }

    text = json.dumps(payload, indent=2)
    _assert_no_forbidden_word(text, "sr_benchmark.json")
    _assert_no_forbidden_word(str(out_json), "out_json path")
    _assert_no_forbidden_word(str(out_png), "out_png path")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(text, encoding="utf-8")
    print(f"[json] Saved {out_json.relative_to(ROOT).as_posix()} ({len(text)} bytes)")
    print(f"[done] Recommended winner: {winner_name}")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=f"Post-SR Upscaler Benchmark — {THESIS_TITLE}")
    parser.add_argument("--rebuild-cohort", action="store_true", help="Re-run V3.5.1 R1 restoration for the 4 E2E cases")
    parser.add_argument("--no-save-samples", action="store_true", help="Skip saving 1024px SR sample PNGs")
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    parser.add_argument("--out-png", type=Path, default=OUT_PNG_DEFAULT)
    args = parser.parse_args(argv)
    run_benchmark(
        rebuild_cohort=args.rebuild_cohort,
        save_sr_samples=not args.no_save_samples,
        out_json=args.out_json,
        out_png=args.out_png,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
