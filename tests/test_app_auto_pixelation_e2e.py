"""End-to-end regression suite for Phase 2-4 Auto Pixelation wiring & Kaggle V3.4.1 offload pack.

Covers:
1. 3-case real `model_worker.run_request()` smoke suite (reusing ONE warm `load_frozen_cpu_restorer("v3")`
   at 2 CPU threads and BelowNormal Windows priority):
   - Case 1: Tilted (~10 deg) & off-center `P=8` native-grid mosaic `(phi_x=3, phi_y=5)` BEFORE vs AFTER
     (`auto_pixelation=False` vs `auto_pixelation=True`) across real Sim(2) FFHQ alignment.
   - Case 2: Coarse `P=16` native-grid mosaic `(phi_x=5, phi_y=7)` BEFORE vs AFTER.
   - Case 3: Clean control (`clean_control=True`) bit-exact `0.00000` MAE no-op + `exclude_mask_path`
     bit-exact invariance (`outside_mask_changed_bytes == 0`) on a pixelated `P=8` run.
2. Fast `app.py` Step 2 Auto handoff contract (mock `one_forward` spy, 0 V3.4 forwards):
   - Rectilinear `P=8` portrait -> `adaptive_bspline_ddnm_v2`, `legacy_gaussian_skipped=True`, unblurred native crop.
   - Clean control portrait -> `clean_control_v34_fast_path`, `auto_pixelation=False, clean_control=True`.
   - Specialized non-rectilinear mosaic -> preserves Step 2 prep with `auto_pixelation=False`.
   - Legacy 2-arg mock `_fake_one_forward(contents, model)` works without `TypeError`.
3. Kaggle 2xT4 notebook, `scripts/eval_v341_gate_inputs.py`, and `scripts/launch_v341_pixelation_l4.sh` checks.

CLI helper (never invoked during `unittest` discovery):
    python -B tests/test_app_auto_pixelation_e2e.py --emit-receipt outputs/worker_pixelation_wiring_v1/smoke_3case_receipt.json
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import ctypes
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

# Laptop zero-lag thread caps before importing numpy/scipy/torch.
for _env_key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "DGP_TORCH_THREADS",
):
    os.environ[_env_key] = "2"

import cv2
import numpy as np
from PIL import Image
from fastapi import UploadFile

REPO_ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_APP_ROOT = REPO_ROOT / "integrated_app"
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(INTEGRATED_APP_ROOT) in sys.path:
    sys.path.remove(str(INTEGRATED_APP_ROOT))
sys.path.insert(0, str(INTEGRATED_APP_ROOT))

from implementation import app as controller
from implementation import automatic_preparation
from implementation import model_worker
from implementation import runtime
from implementation.preparation import png as encode_png

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
COHORT_MANIFEST_PATH = REPO_ROOT / "outputs" / "pixelation_ablation_v1" / "cohort_manifest.json"
DEFAULT_GT_PATH = REPO_ROOT / "outputs" / "pixelation_ablation_v1" / "cohort" / "gt" / "clean_01_studio_male.png"
KAGGLE_NOTEBOOK_PATH = REPO_ROOT / "scripts" / "kaggle_v341_pixelation_2xT4.ipynb"
EVAL_GATE_SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_v341_gate_inputs.py"
LAUNCH_L4_SCRIPT_PATH = REPO_ROOT / "scripts" / "launch_v341_pixelation_l4.sh"

EXPECTED_CODEFORMER_SHA256 = "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"
EXPECTED_WARM_INIT_SHA256 = "1b8267cdeb1da7f4ee86dbf84a43f645981c643896a8db5c85303ed648586a55"


def _apply_laptop_zero_lag_policy(*, configure_torch: bool = False) -> None:
    """Enforce 2 CPU threads and BelowNormal priority on Windows."""
    for env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "DGP_TORCH_THREADS",
    ):
        os.environ[env_key] = "2"
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    if configure_torch:
        import torch

        torch.set_num_threads(2)


_apply_laptop_zero_lag_policy(configure_torch=False)


def _load_rgb256(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.shape != (256, 256, 3):
        raise ValueError(f"Expected 256x256x3 RGB at {path}, got {arr.shape}")
    return arr


def _make_tilted_offcenter_face(clean_u8: np.ndarray, *, angle_deg: float = 10.0, dx: float = 10.0, dy: float = -6.0) -> np.ndarray:
    """Apply a deterministic ~10 deg rotation + off-center shift so Sim(2) FFHQ alignment is non-identity."""
    h, w = clean_u8.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 0.94)
    mat[0, 2] += dx
    mat[1, 2] += dy
    warped = cv2.warpAffine(
        clean_u8,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return warped.astype(np.uint8, copy=False)


def _make_native_grid_mosaic(gt_u8: np.ndarray, *, period: int, phi_x: int, phi_y: int) -> tuple[np.ndarray, dict]:
    """Synthesize deterministic native-grid cell-averaged mosaic matching runtime._cell_average_project_fast."""
    grid_params = {
        "period_x": float(period),
        "period_y": float(period),
        "phi_x": float(phi_x),
        "phi_y": float(phi_y),
        "high_confidence": True,
    }
    gt_f32 = gt_u8.astype(np.float32) / np.float32(255.0)
    proj_f32 = runtime._cell_average_project_fast(gt_f32, grid_params)
    mosaic_u8 = np.clip(np.rint(proj_f32 * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    return mosaic_u8, grid_params


def _mae_f32(pred_f32: np.ndarray, gt_u8: np.ndarray) -> float:
    gt_f32 = gt_u8.astype(np.float32) / np.float32(255.0)
    return float(np.mean(np.abs(pred_f32.astype(np.float64) - gt_f32.astype(np.float64))))


def _block_consistency_mse(pred_f32: np.ndarray, obs_u8: np.ndarray, grid_params: dict) -> float:
    obs_f32 = obs_u8.astype(np.float32) / np.float32(255.0)
    ax = runtime._cell_average_project_fast(pred_f32.astype(np.float32, copy=False), grid_params)
    ay = runtime._cell_average_project_fast(obs_f32, grid_params)
    diff = ax.astype(np.float64) - ay.astype(np.float64)
    return float(np.mean(diff * diff))


def _load_worker_outputs(res: dict) -> dict:
    """Load restored RGB arrays and serialized result.json size from a model_worker.run_request() return dict."""
    png_path = Path(res["png_path"])
    raw_path = Path(res["raw_path"])
    full_bg_path = Path(res["full_bg_png_path"]) if "full_bg_png_path" in res else None
    status_path = png_path.parent / "status.json"

    with Image.open(png_path) as im:
        restored_png_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    raw_f32 = np.load(raw_path, allow_pickle=False)
    full_bg_u8 = None
    if full_bg_path is not None and full_bg_path.is_file():
        with Image.open(full_bg_path) as im:
            full_bg_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    status_doc = json.loads(status_path.read_text(encoding="utf-8"))
    result_json_bytes = len((json.dumps(res, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return {
        "restored_png_u8": restored_png_u8,
        "raw_f32": raw_f32,
        "full_bg_u8": full_bg_u8,
        "status": status_doc,
        "result_json_bytes": result_json_bytes,
        "metadata": res["metadata"],
    }


def _evaluate_worker_run(
    warm_restorer,
    work_dir: Path,
    run_name: str,
    input_u8: np.ndarray,
    *,
    auto_pixelation: bool,
    clean_control: bool | None = None,
    exclude_mask_u8: np.ndarray | None = None,
) -> dict:
    """Execute one real `model_worker.run_request()` call reusing `warm_restorer`."""
    in_path = work_dir / f"{run_name}_input.png"
    out_dir = work_dir / f"{run_name}_out"
    Image.fromarray(input_u8, mode="RGB").save(in_path, format="PNG")
    req = {
        "input_path": str(in_path),
        "model": "v3",
        "output_dir": str(out_dir),
        "auto_pixelation": bool(auto_pixelation),
    }
    if clean_control is not None:
        req["clean_control"] = bool(clean_control)
    if exclude_mask_u8 is not None:
        mask_path = work_dir / f"{run_name}_exclude_mask.png"
        Image.fromarray(exclude_mask_u8, mode="L").save(mask_path, format="PNG")
        req["exclude_mask_path"] = str(mask_path)

    t0 = time.monotonic()
    with patch.object(model_worker, "load_frozen_cpu_restorer", return_value=warm_restorer):
        res = model_worker.run_request(req)
    elapsed = time.monotonic() - t0
    loaded = _load_worker_outputs(res)
    loaded["elapsed_sec"] = round(elapsed, 3)
    loaded["result"] = res
    return loaded


def _run_3case_smoke(warm_restorer, work_dir: Path, gt_path: Path = DEFAULT_GT_PATH) -> dict:
    """Run the 3-case BEFORE/AFTER real `model_worker.run_request()` smoke suite."""
    gt_clean = _load_rgb256(gt_path)

    # Case 1: Tilted/off-center P=8 native-grid mosaic (phi_x=3, phi_y=5)
    gt_tilted = _make_tilted_offcenter_face(gt_clean, angle_deg=10.0, dx=10.0, dy=-6.0)
    obs_p8_tilted, grid_p8 = _make_native_grid_mosaic(gt_tilted, period=8, phi_x=3, phi_y=5)
    c1_before = _evaluate_worker_run(warm_restorer, work_dir, "case1_p8_before", obs_p8_tilted, auto_pixelation=False)
    c1_after = _evaluate_worker_run(warm_restorer, work_dir, "case1_p8_after", obs_p8_tilted, auto_pixelation=True)

    c1_before_eval = (
        c1_before["full_bg_u8"].astype(np.float32) / np.float32(255.0)
        if c1_before["full_bg_u8"] is not None
        else c1_before["raw_f32"]
    )
    c1_after_eval = (
        c1_after["full_bg_u8"].astype(np.float32) / np.float32(255.0)
        if c1_after["full_bg_u8"] is not None
        else c1_after["raw_f32"]
    )
    c1_before_mae = _mae_f32(c1_before_eval, gt_tilted)
    c1_after_mae = _mae_f32(c1_after_eval, gt_tilted)
    c1_before_bmse = _block_consistency_mse(c1_before_eval, obs_p8_tilted, grid_p8)
    c1_after_bmse = _block_consistency_mse(c1_after_eval, obs_p8_tilted, grid_p8)

    # Case 2: Coarse P=16 native-grid mosaic (phi_x=5, phi_y=7)
    obs_p16, grid_p16 = _make_native_grid_mosaic(gt_clean, period=16, phi_x=5, phi_y=7)
    c2_before = _evaluate_worker_run(warm_restorer, work_dir, "case2_p16_before", obs_p16, auto_pixelation=False)
    c2_after = _evaluate_worker_run(warm_restorer, work_dir, "case2_p16_after", obs_p16, auto_pixelation=True)

    c2_before_eval = (
        c2_before["full_bg_u8"].astype(np.float32) / np.float32(255.0)
        if c2_before["full_bg_u8"] is not None
        else c2_before["raw_f32"]
    )
    c2_after_eval = (
        c2_after["full_bg_u8"].astype(np.float32) / np.float32(255.0)
        if c2_after["full_bg_u8"] is not None
        else c2_after["raw_f32"]
    )
    c2_before_mae = _mae_f32(c2_before_eval, gt_clean)
    c2_after_mae = _mae_f32(c2_after_eval, gt_clean)
    c2_before_bmse = _block_consistency_mse(c2_before_eval, obs_p16, grid_p16)
    c2_after_bmse = _block_consistency_mse(c2_after_eval, obs_p16, grid_p16)

    # Case 3a: Clean control bit-exact 0.00000 MAE no-op
    c3_clean = _evaluate_worker_run(
        warm_restorer, work_dir, "case3_clean_control", gt_clean, auto_pixelation=False, clean_control=True
    )
    gt_clean_f32 = gt_clean.astype(np.float32) / np.float32(255.0)
    c3_png_mae = _mae_f32(c3_clean["restored_png_u8"].astype(np.float32) / np.float32(255.0), gt_clean)
    c3_full_bg_mae = (
        _mae_f32(c3_clean["full_bg_u8"].astype(np.float32) / np.float32(255.0), gt_clean)
        if c3_clean["full_bg_u8"] is not None
        else None
    )
    c3_raw_mae = float(np.mean(np.abs(c3_clean["raw_f32"].astype(np.float64) - gt_clean_f32.astype(np.float64))))
    c3_png_exact = bool(np.array_equal(c3_clean["restored_png_u8"], gt_clean))
    c3_full_bg_exact = bool(c3_clean["full_bg_u8"] is not None and np.array_equal(c3_clean["full_bg_u8"], gt_clean))
    c3_raw_exact = bool(np.array_equal(c3_clean["raw_f32"], gt_clean_f32))

    # Case 3b: exclude_mask_path bit-exact invariance on pixelated P=8 (auto_pixelation=True)
    obs_p8_upright, _ = _make_native_grid_mosaic(gt_clean, period=8, phi_x=3, phi_y=5)
    exclude_mask_u8 = np.zeros((256, 256), dtype=np.uint8)
    exclude_mask_u8[0:28, :] = 255  # top border band
    exclude_mask_u8[180:232, 0:48] = 255  # bottom-left patch
    exclude_bool = exclude_mask_u8 > 0

    c3_excl = _evaluate_worker_run(
        warm_restorer,
        work_dir,
        "case3_p8_exclude_mask",
        obs_p8_upright,
        auto_pixelation=True,
        exclude_mask_u8=exclude_mask_u8,
    )
    excl_changed_restoration_png = int(np.count_nonzero(c3_excl["restored_png_u8"][exclude_bool] != obs_p8_upright[exclude_bool]))
    excl_changed_full_bg_png = (
        int(np.count_nonzero(c3_excl["full_bg_u8"][exclude_bool] != obs_p8_upright[exclude_bool]))
        if c3_excl["full_bg_u8"] is not None
        else None
    )

    return {
        "gt_source": str(gt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "case1_tilted_p8": {
            "grid_truth": {"period": 8, "phi_x": 3, "phi_y": 5, "angle_deg": 10.0, "dx": 10.0, "dy": -6.0},
            "before": c1_before,
            "after": c1_after,
            "metrics": {
                "before_mae": round(c1_before_mae, 6),
                "after_mae": round(c1_after_mae, 6),
                "mae_delta": round(c1_after_mae - c1_before_mae, 6),
                "before_block_mse": round(c1_before_bmse, 8),
                "after_block_mse": round(c1_after_bmse, 8),
                "block_mse_ratio": round(c1_after_bmse / max(c1_before_bmse, 1e-12), 4),
            },
        },
        "case2_coarse_p16": {
            "grid_truth": {"period": 16, "phi_x": 5, "phi_y": 7},
            "before": c2_before,
            "after": c2_after,
            "metrics": {
                "before_mae": round(c2_before_mae, 6),
                "after_mae": round(c2_after_mae, 6),
                "mae_delta": round(c2_after_mae - c2_before_mae, 6),
                "before_block_mse": round(c2_before_bmse, 8),
                "after_block_mse": round(c2_after_bmse, 8),
                "block_mse_ratio": round(c2_after_bmse / max(c2_before_bmse, 1e-12), 4),
            },
        },
        "case3_clean_and_exclude_mask": {
            "clean_control": c3_clean,
            "clean_metrics": {
                "restoration_png_mae": c3_png_mae,
                "restoration_full_bg_mae": c3_full_bg_mae,
                "raw_npy_mae": c3_raw_mae,
                "restoration_png_bit_exact": c3_png_exact,
                "restoration_full_bg_bit_exact": c3_full_bg_exact,
                "raw_npy_bit_exact": c3_raw_exact,
            },
            "exclude_mask_run": c3_excl,
            "exclude_mask_metrics": {
                "exclude_mask_pixels": int(exclude_bool.sum()),
                "outside_mask_changed_bytes_restoration_png": excl_changed_restoration_png,
                "outside_mask_changed_bytes_full_bg_png": excl_changed_full_bg_png,
                "outside_mask_changed_bytes": (
                    excl_changed_restoration_png + (excl_changed_full_bg_png or 0)
                ),
            },
        },
    }


def _summarize_run_for_receipt(run_data: dict) -> dict:
    meta = run_data["metadata"]
    return {
        "elapsed_sec": run_data["elapsed_sec"],
        "result_json_bytes": run_data["result_json_bytes"],
        "status_phase": run_data["status"].get("phase"),
        "forward_attempts": meta.get("forward_attempts"),
        "forward_returns": meta.get("forward_returns"),
        "pixelation_prefilter": meta.get("pixelation_prefilter"),
        "pixelation_grid_period_px": meta.get("pixelation_grid_period_px"),
        "pixelation_grid_confidence": meta.get("pixelation_grid_confidence"),
        "pixelation_ddnm_sigma": meta.get("pixelation_ddnm_sigma"),
        "ffhq_alignment": meta.get("ffhq_alignment"),
        "face_isolation_applied": (meta.get("face_isolation") or {}).get("applied"),
    }


def collect_3case_smoke_receipt(out_json_path: str | Path) -> dict:
    """Run the 3-case smoke suite once and emit a structured JSON receipt to `out_json_path`."""
    _apply_laptop_zero_lag_policy(configure_torch=True)
    t_start = time.monotonic()
    warm_restorer = runtime.load_frozen_cpu_restorer("v3")
    load_sec = round(time.monotonic() - t_start, 3)

    with tempfile.TemporaryDirectory(prefix="smoke_3case_receipt_") as td:
        smoke = _run_3case_smoke(warm_restorer, Path(td))

    total_sec = round(time.monotonic() - t_start, 3)
    receipt = {
        "schema_version": "1.0",
        "suite": "worker_pixelation_wiring_v1_3case_smoke",
        "cpu_threads": 2,
        "gt_source": smoke["gt_source"],
        "warm_restorer_load_sec": load_sec,
        "total_wall_sec": total_sec,
        "cases": {
            "case1_tilted_p8": {
                "grid_truth": smoke["case1_tilted_p8"]["grid_truth"],
                "before": _summarize_run_for_receipt(smoke["case1_tilted_p8"]["before"]),
                "after": _summarize_run_for_receipt(smoke["case1_tilted_p8"]["after"]),
                "metrics": smoke["case1_tilted_p8"]["metrics"],
            },
            "case2_coarse_p16": {
                "grid_truth": smoke["case2_coarse_p16"]["grid_truth"],
                "before": _summarize_run_for_receipt(smoke["case2_coarse_p16"]["before"]),
                "after": _summarize_run_for_receipt(smoke["case2_coarse_p16"]["after"]),
                "metrics": smoke["case2_coarse_p16"]["metrics"],
            },
            "case3_clean_and_exclude_mask": {
                "clean_control": _summarize_run_for_receipt(smoke["case3_clean_and_exclude_mask"]["clean_control"]),
                "clean_metrics": smoke["case3_clean_and_exclude_mask"]["clean_metrics"],
                "exclude_mask_run": _summarize_run_for_receipt(smoke["case3_clean_and_exclude_mask"]["exclude_mask_run"]),
                "exclude_mask_metrics": smoke["case3_clean_and_exclude_mask"]["exclude_mask_metrics"],
            },
        },
    }
    out_path = Path(out_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return receipt


class TestModelWorkerAutoPixelationSmoke(unittest.TestCase):
    """Real `model_worker.run_request()` 3-case smoke suite with warm V3.4 CPU restorer."""

    @classmethod
    def setUpClass(cls) -> None:
        _apply_laptop_zero_lag_policy(configure_torch=True)
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="test_worker_auto_pix_")
        cls.work_dir = Path(cls._tmpdir.name)
        cls.warm_restorer = runtime.load_frozen_cpu_restorer("v3")
        cls.smoke = _run_3case_smoke(cls.warm_restorer, cls.work_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_case1_tilted_offcenter_p8_activates_bspline_ddnm_and_improves_metrics(self) -> None:
        c1 = self.smoke["case1_tilted_p8"]
        before_meta = c1["before"]["metadata"]
        after_meta = c1["after"]["metadata"]
        metrics = c1["metrics"]

        self.assertLess(c1["before"]["result_json_bytes"], 65536)
        self.assertLess(c1["after"]["result_json_bytes"], 65536)
        self.assertEqual(c1["after"]["status"]["phase"], "complete")
        self.assertEqual(after_meta["forward_attempts"], 1)
        self.assertEqual(after_meta["forward_returns"], 1)

        # BEFORE (auto_pixelation=False) must not run pixelation prefilter or DDNM
        self.assertEqual(before_meta["pixelation_prefilter"], "none")
        self.assertEqual(before_meta["pixelation_ddnm_sigma"], 0.0)

        # AFTER (auto_pixelation=True) must activate native-grid B-spline + DDNM across real Sim(2) alignment
        self.assertEqual(after_meta["pixelation_prefilter"], "bspline_c2")
        self.assertIsNotNone(after_meta["pixelation_grid_period_px"])
        self.assertLessEqual(abs(after_meta["pixelation_grid_period_px"] - 8.0), 0.5)
        self.assertGreaterEqual(after_meta["pixelation_grid_confidence"], 1.65)
        self.assertAlmostEqual(after_meta["pixelation_ddnm_sigma"], 0.8, places=4)
        self.assertTrue(
            after_meta["ffhq_alignment"].get("applied"),
            f"Expected real non-identity Sim(2) FFHQ alignment, got: {after_meta['ffhq_alignment']}",
        )

        # Strict improvement in MAE and block-consistency MSE vs auto_pixelation=False
        self.assertLess(
            metrics["after_mae"],
            metrics["before_mae"],
            f"Expected tilted P=8 AFTER MAE < BEFORE MAE, got {metrics}",
        )
        self.assertLess(
            metrics["after_block_mse"],
            metrics["before_block_mse"],
            f"Expected tilted P=8 AFTER block MSE < BEFORE block MSE, got {metrics}",
        )

    def test_case2_coarse_p16_activates_bspline_ddnm_and_improves_metrics(self) -> None:
        c2 = self.smoke["case2_coarse_p16"]
        before_meta = c2["before"]["metadata"]
        after_meta = c2["after"]["metadata"]
        metrics = c2["metrics"]

        self.assertLess(c2["before"]["result_json_bytes"], 65536)
        self.assertLess(c2["after"]["result_json_bytes"], 65536)
        self.assertEqual(c2["after"]["status"]["phase"], "complete")
        self.assertEqual(after_meta["forward_attempts"], 1)
        self.assertEqual(after_meta["forward_returns"], 1)

        self.assertEqual(before_meta["pixelation_prefilter"], "none")
        self.assertEqual(before_meta["pixelation_ddnm_sigma"], 0.0)

        self.assertEqual(after_meta["pixelation_prefilter"], "bspline_c2")
        self.assertIsNotNone(after_meta["pixelation_grid_period_px"])
        self.assertLessEqual(abs(after_meta["pixelation_grid_period_px"] - 16.0), 1.0)
        self.assertGreaterEqual(after_meta["pixelation_grid_confidence"], 1.65)
        self.assertAlmostEqual(after_meta["pixelation_ddnm_sigma"], 0.8, places=4)

        self.assertLess(
            metrics["after_mae"],
            metrics["before_mae"],
            f"Expected coarse P=16 AFTER MAE < BEFORE MAE, got {metrics}",
        )
        self.assertLess(
            metrics["after_block_mse"],
            metrics["before_block_mse"],
            f"Expected coarse P=16 AFTER block MSE < BEFORE block MSE, got {metrics}",
        )

    def test_case3_clean_control_is_bit_exact_zero_mae_noop(self) -> None:
        c3 = self.smoke["case3_clean_and_exclude_mask"]
        clean_run = c3["clean_control"]
        clean_meta = clean_run["metadata"]
        clean_metrics = c3["clean_metrics"]

        self.assertLess(clean_run["result_json_bytes"], 65536)
        self.assertEqual(clean_run["status"]["phase"], "complete")
        self.assertEqual(clean_meta["forward_attempts"], 1)
        self.assertEqual(clean_meta["forward_returns"], 1)
        self.assertEqual(clean_meta["pixelation_prefilter"], "clean_noop")
        self.assertEqual(clean_meta["pixelation_ddnm_sigma"], 0.0)

        self.assertEqual(clean_metrics["restoration_png_mae"], 0.0)
        self.assertEqual(clean_metrics["restoration_full_bg_mae"], 0.0)
        self.assertEqual(clean_metrics["raw_npy_mae"], 0.0)
        self.assertTrue(clean_metrics["restoration_png_bit_exact"])
        self.assertTrue(clean_metrics["restoration_full_bg_bit_exact"])
        self.assertTrue(clean_metrics["raw_npy_bit_exact"])

    def test_case3_exclude_mask_preserves_zero_changed_bytes_on_pixelated_run(self) -> None:
        c3 = self.smoke["case3_clean_and_exclude_mask"]
        excl_run = c3["exclude_mask_run"]
        excl_meta = excl_run["metadata"]
        excl_metrics = c3["exclude_mask_metrics"]

        self.assertLess(excl_run["result_json_bytes"], 65536)
        self.assertEqual(excl_run["status"]["phase"], "complete")
        self.assertEqual(excl_meta["pixelation_prefilter"], "bspline_c2")
        self.assertAlmostEqual(excl_meta["pixelation_ddnm_sigma"], 0.8, places=4)
        self.assertGreater(excl_metrics["exclude_mask_pixels"], 0)
        self.assertEqual(
            excl_metrics["outside_mask_changed_bytes_restoration_png"],
            0,
            f"restoration.png mutated pixels inside exclude_mask: {excl_metrics}",
        )
        self.assertEqual(
            excl_metrics["outside_mask_changed_bytes_full_bg_png"],
            0,
            f"restoration_full_bg.png mutated pixels inside exclude_mask: {excl_metrics}",
        )
        self.assertEqual(excl_metrics["outside_mask_changed_bytes"], 0)


class TestAppAutoPixelationHandoff(unittest.TestCase):
    """Fast `app.py` Step 2 Auto handoff contract tests (mock `one_forward` spy, 0 V3.4 forwards)."""

    def setUp(self) -> None:
        controller._frozen_frame_pixelation.cache_clear()
        self.addCleanup(controller._frozen_frame_pixelation.cache_clear)
        self.old_state = dict(controller.STATE)
        controller.STATE.update(
            neural_forward_attempts=0,
            neural_forward_returns=0,
            active_worker=False,
            uncertain=False,
            last_worker_pid=None,
        )
        self._tmpdir = tempfile.TemporaryDirectory(prefix="test_app_handoff_")
        self.root = Path(self._tmpdir.name).resolve()
        self._root_patch = patch.object(controller, "ROOT", self.root)
        self._root_patch.start()
        self.addCleanup(self._root_patch.stop)
        self.addCleanup(self._tmpdir.cleanup)
        self.addCleanup(self._restore_state)
        self.gt_clean = _load_rgb256(DEFAULT_GT_PATH)

    def _restore_state(self) -> None:
        controller.STATE.clear()
        controller.STATE.update(self.old_state)

    @staticmethod
    def _upload(contents: bytes, filename: str = "portrait.png") -> UploadFile:
        return UploadFile(filename=filename, file=io.BytesIO(contents))

    @staticmethod
    def _make_dummy_forward_result(contents: bytes) -> tuple[bytes, bytes, dict]:
        rgb = controller.decode_original(contents)
        canvas, _, _, _ = runtime.prepare_crop(rgb)
        raw = canvas.astype(np.float32) / np.float32(255.0)
        buf = io.BytesIO()
        np.save(buf, raw, allow_pickle=False)
        return buf.getvalue(), encode_png(canvas), {"mock_spy": True}

    def _run_restore(self, contents: bytes, **overrides) -> dict:
        values = dict(
            file=self._upload(contents),
            input_review="picture_upload",
            restoration="auto",
            preparation_mode="automatic",
            protect_mask=None,
            apply_mask=None,
            radius=1,
            preview_id="",
            confirmed=False,
            include_bundle=False,
            model="v3",
        )
        values.update(overrides)
        return asyncio.run(controller.restore(**values))

    def test_rectilinear_p8_skips_legacy_gaussian_and_hands_off_native_crop(self) -> None:
        p8_rgb, _ = _make_native_grid_mosaic(self.gt_clean, period=8, phi_x=3, phi_y=5)
        p8_bytes = encode_png(p8_rgb)
        calls: list[dict] = []

        def _spy_one_forward(contents, model, *, exclude_mask=None, auto_pixelation=None, clean_control=None):
            calls.append(
                {
                    "contents": contents,
                    "model": model,
                    "exclude_mask": exclude_mask,
                    "auto_pixelation": auto_pixelation,
                    "clean_control": clean_control,
                }
            )
            return self._make_dummy_forward_result(contents)

        with patch.object(controller, "one_forward", side_effect=_spy_one_forward):
            resp = self._run_restore(p8_bytes)

        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(call["model"], "v3")
        self.assertIs(call["auto_pixelation"], True)
        self.assertIs(call["clean_control"], False)

        # Native unblurred crop pixels must reach the worker unchanged (no legacy PIXELATION_RADIUS_AT256 double-blur)
        forwarded_rgb = controller.decode_original(call["contents"])
        np.testing.assert_array_equal(forwarded_rgb, p8_rgb)

        meta = resp["metadata"]
        auto_dec = meta["automatic_preparation"]
        self.assertEqual(auto_dec["route"], "adaptive_bspline_ddnm_v2")
        self.assertTrue(auto_dec["legacy_gaussian_skipped"])
        self.assertFalse(meta["preparation_applied"])

    def test_clean_control_portrait_routes_to_fast_path_with_clean_control_true(self) -> None:
        clean_bytes = encode_png(self.gt_clean)
        calls: list[dict] = []

        def _spy_one_forward(contents, model, *, exclude_mask=None, auto_pixelation=None, clean_control=None):
            calls.append(
                {
                    "contents": contents,
                    "model": model,
                    "exclude_mask": exclude_mask,
                    "auto_pixelation": auto_pixelation,
                    "clean_control": clean_control,
                }
            )
            return self._make_dummy_forward_result(contents)

        with patch.object(controller, "one_forward", side_effect=_spy_one_forward):
            resp = self._run_restore(clean_bytes)

        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertIs(call["auto_pixelation"], False)
        self.assertIs(call["clean_control"], True)
        auto_dec = resp["metadata"]["automatic_preparation"]
        self.assertEqual(auto_dec["route"], "direct")
        self.assertEqual(auto_dec["reason"], "clean_control_v34_fast_path")

    def test_specialized_non_rectilinear_mosaic_preserves_step2_and_disables_worker_auto_pixelation(self) -> None:
        p8_rgb, _ = _make_native_grid_mosaic(self.gt_clean, period=8, phi_x=3, phi_y=5)
        p8_bytes = encode_png(p8_rgb)
        calls: list[dict] = []

        def _spy_one_forward(contents, model, *, exclude_mask=None, auto_pixelation=None, clean_control=None):
            calls.append(
                {
                    "contents": contents,
                    "model": model,
                    "exclude_mask": exclude_mask,
                    "auto_pixelation": auto_pixelation,
                    "clean_control": clean_control,
                }
            )
            return self._make_dummy_forward_result(contents)

        # Simulate a specialized non-rectilinear (rotated/geometric) mosaic detected by Step 2 prepare_source.
        smoothed_rgb = cv2.GaussianBlur(p8_rgb, (0, 0), 2.0)
        mask_png = encode_png(np.full((256, 256), 255, dtype=np.uint8))
        specialized_report = {
            "policy": "geometric-mosaic-v1",
            "geometric_mosaic_pattern": "hexagonal_rotated",
            "rotation_correction_degrees": 18.5,
            "Gaussian_radius_at256": automatic_preparation.PIXELATION_RADIUS_AT256,
            "native_size": [256, 256],
        }
        evidence = {
            "full-image-pixelation-mask.png": mask_png,
            "full-image-smoothed.png": encode_png(smoothed_rgb),
        }

        with (
            patch.object(
                automatic_preparation,
                "prepare_source",
                return_value=(smoothed_rgb, specialized_report, evidence),
            ),
            patch.object(controller, "one_forward", side_effect=_spy_one_forward),
        ):
            resp = self._run_restore(p8_bytes)

        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertIs(call["auto_pixelation"], False)
        self.assertIsNone(call["clean_control"])
        meta = resp["metadata"]
        auto_dec = meta["automatic_preparation"]
        self.assertNotEqual(auto_dec.get("route"), "adaptive_bspline_ddnm_v2")
        self.assertTrue(meta["preparation_applied"])

    def test_legacy_two_arg_mock_one_forward_succeeds_without_type_error(self) -> None:
        p8_rgb, _ = _make_native_grid_mosaic(self.gt_clean, period=8, phi_x=3, phi_y=5)
        p8_bytes = encode_png(p8_rgb)
        seen_args: list[tuple[int, str]] = []

        def _fake_one_forward(contents, model):
            seen_args.append((len(contents), model))
            return self._make_dummy_forward_result(contents)

        # Direct _call_one_forward check
        res_direct = controller._call_one_forward(
            _fake_one_forward,
            p8_bytes,
            "v3",
            exclude_mask=np.zeros((256, 256), dtype=bool),
            auto_pixelation=True,
            clean_control=False,
        )
        self.assertEqual(len(res_direct), 3)

        # End-to-end restore() check with strict 2-arg function mock on both rectilinear P=8 and clean control
        with patch.object(controller, "one_forward", side_effect=_fake_one_forward):
            resp_p8 = self._run_restore(p8_bytes)
            resp_clean = self._run_restore(encode_png(self.gt_clean))

        self.assertEqual(len(seen_args), 3)
        self.assertEqual(resp_p8["metadata"]["automatic_preparation"]["route"], "adaptive_bspline_ddnm_v2")
        self.assertEqual(resp_clean["metadata"]["automatic_preparation"]["route"], "direct")
        self.assertEqual(resp_clean["metadata"]["automatic_preparation"]["reason"], "clean_control_v34_fast_path")


class TestKagglePackAndGateScripts(unittest.TestCase):
    """Static + dry-run CLI checks for Kaggle 2xT4 notebook, eval_v341_gate_inputs.py, and launch_v341_pixelation_l4.sh."""

    def test_kaggle_2xt4_notebook_structure_syntax_and_guards(self) -> None:
        self.assertTrue(KAGGLE_NOTEBOOK_PATH.is_file(), f"Missing notebook: {KAGGLE_NOTEBOOK_PATH}")
        nb = json.loads(KAGGLE_NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(nb.get("nbformat_minor"), 5)

        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 3, f"Expected 3 toggleable code cells, found {len(code_cells)}")

        sources = ["".join(c.get("source", [])) for c in code_cells]
        for idx, (toggle, src) in enumerate(zip(("RUN_CELL_A", "RUN_CELL_B", "RUN_CELL_C"), sources)):
            self.assertIn(toggle, src, f"Code cell {idx} missing toggle {toggle}")
            tree = ast.parse(src, filename=f"{KAGGLE_NOTEBOOK_PATH.name}#cell{idx}")
            compile(tree, filename=f"{KAGGLE_NOTEBOOK_PATH.name}#cell{idx}", mode="exec")

        combined = "\n".join(sources)
        self.assertIn(EXPECTED_CODEFORMER_SHA256, combined)
        self.assertIn(EXPECTED_WARM_INIT_SHA256, combined)
        self.assertIn("ZeroLeakageSplitGuard", combined)
        self.assertIn("eval_v341_gate_inputs.py", combined)
        self.assertIn("gate_v341_candidate.py", combined)
        self.assertIn("is_bf16_supported", combined)

    def test_eval_v341_gate_inputs_dry_run_and_zero_leakage_rejection(self) -> None:
        self.assertTrue(EVAL_GATE_SCRIPT_PATH.is_file(), f"Missing script: {EVAL_GATE_SCRIPT_PATH}")
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"

        with tempfile.TemporaryDirectory(prefix="eval_v341_dry_run_") as td:
            proc = subprocess.run(
                [sys.executable, "-B", str(EVAL_GATE_SCRIPT_PATH), "--dry-run", "--out-dir", td],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Dry-run failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
            plan = json.loads(proc.stdout)
            self.assertIs(plan.get("dry_run"), True)
            self.assertIs(plan.get("torch_loaded"), False)
            self.assertEqual(plan.get("gate_schema_check"), "passed")
            self.assertEqual(plan.get("zero_leakage_guard"), "passed")

        # Must reject FINAL and reserved_evaluation paths fail-closed
        for forbidden_args in (
            ["--dry-run", "--out-dir", "outputs/FINAL/forbidden_check"],
            ["--dry-run", "--cohort-manifest", "outputs/reserved_evaluation/manifest.json"],
        ):
            with self.subTest(forbidden_args=forbidden_args):
                bad_proc = subprocess.run(
                    [sys.executable, "-B", str(EVAL_GATE_SCRIPT_PATH), *forbidden_args],
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertNotEqual(
                    bad_proc.returncode,
                    0,
                    f"Expected non-zero exit for forbidden path {forbidden_args}, got 0",
                )

    def test_launch_v341_pixelation_l4_sh_lf_only_bash_syntax_and_eval_order(self) -> None:
        self.assertTrue(LAUNCH_L4_SCRIPT_PATH.is_file(), f"Missing launcher: {LAUNCH_L4_SCRIPT_PATH}")
        raw = LAUNCH_L4_SCRIPT_PATH.read_bytes()
        self.assertNotIn(b"\r", raw, "launch_v341_pixelation_l4.sh must be LF-only (no CR bytes)")

        text = raw.decode("utf-8")
        non_comment_lines = [
            (idx, line) for idx, line in enumerate(text.splitlines(), start=1)
            if not line.lstrip().startswith("#")
        ]
        eval_lines = [idx for idx, line in non_comment_lines if "scripts/eval_v341_gate_inputs.py" in line]
        gate_lines = [idx for idx, line in non_comment_lines if "scripts/gate_v341_candidate.py" in line]
        self.assertTrue(eval_lines, "launch_v341_pixelation_l4.sh must invoke scripts/eval_v341_gate_inputs.py")
        self.assertTrue(gate_lines, "launch_v341_pixelation_l4.sh must invoke scripts/gate_v341_candidate.py")
        self.assertLess(
            eval_lines[0],
            gate_lines[0],
            f"scripts/eval_v341_gate_inputs.py (line {eval_lines[0]}) must be invoked before "
            f"scripts/gate_v341_candidate.py (line {gate_lines[0]})",
        )

        bash_candidates = [
            Path(r"C:\Program Files\Git\bin\bash.exe"),
            Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
        ]
        which_bash = shutil.which("bash")
        if which_bash and "system32" not in which_bash.lower():
            bash_candidates.insert(0, Path(which_bash))
        elif which_bash:
            bash_candidates.append(Path(which_bash))
        bash_bin = next((p for p in bash_candidates if p.is_file()), None)
        self.assertIsNotNone(bash_bin, "Could not find bash executable to validate launch_v341_pixelation_l4.sh")

        proc = subprocess.run(
            [str(bash_bin), "-n", str(LAUNCH_L4_SCRIPT_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"bash -n failed:\n{proc.stderr}\n{proc.stdout}")


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit 3-case model_worker auto-pixelation smoke receipt.")
    parser.add_argument("--emit-receipt", type=Path, required=True, help="Output JSON path for smoke_3case_receipt.json")
    args = parser.parse_args(argv)
    receipt = collect_3case_smoke_receipt(args.emit_receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    if "--emit-receipt" in sys.argv:
        raise SystemExit(_cli_main())
    unittest.main()
