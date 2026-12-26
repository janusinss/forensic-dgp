"""Deterministic CPU regression tests for promoted Adaptive DDNM v2 in runtime.py.

Compatible with both `unittest` and `pytest`. Exercises:
1. Clean-control exact 0.00000 MAE no-op (explicit `clean_control=True` and implicit
   `auto_pixelation=True, clean_control=None` across cohort clean controls incl. `clean_04_child_bw`,
   plus 0/8 grid detector FP across all 8 clean controls).
2. Non-pixelated CCTV degraded crop zero-regression bit-exact parity (`auto_pixelation=True`
   vs `auto_pixelation=False`).
3. Period-adaptive DDNM sigma schedule, strict block-consistency MSE monotonicity, exact identity
   fallbacks, finite `[0.0, 1.0]` float32 guarantees, and fail-closed `ValueError` guards.
4. Coarse `P=16` bilateral anti-ringing reduction and Phase 2 receipt + contact sheet compliance.
5. Promoted runtime telemetry (`< 4096` bytes JSON), partial `observed` mask exact preservation,
   low-confidence `gaussian_fallback` (`sigma=0.0`), lazy import hygiene, frozen SHA-256 pins,
   and clean frozen-path git diff.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_APP_ROOT = REPO_ROOT / "integrated_app"
if str(INTEGRATED_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(INTEGRATED_APP_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from implementation import runtime
from implementation.quality import compute_edge_ringing_index

COHORT_MANIFEST_PATH = REPO_ROOT / "outputs" / "pixelation_ablation_v1" / "cohort_manifest.json"
PHASE2_RECEIPT_PATH = REPO_ROOT / "outputs" / "pixelation_ablation_v2" / "ablation_v2_receipt.json"
CONTACT_SHEETS_DIR = REPO_ROOT / "outputs" / "pixelation_ablation_v2" / "contact_sheets"

EXPECTED_DGP_SHA256 = "ae314c965daccd9cf003fadad9139ffc1d65f98b12e3fba6f0bc105a88ac1e4e"
EXPECTED_CODEFORMER_SHA256 = "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"
EXPECTED_V34_NPZ_SHA256 = "65541ac31b50becafec3db34cca8936ab92c5958b0afd75244d85ecd0e0e88b1"

EXPECTED_TELEMETRY_KEYS = (
    "pixelation_grid_period_px",
    "pixelation_grid_confidence",
    "pixelation_prefilter",
    "pixelation_ddnm_sigma",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_rgb_u8(rel_path: str) -> np.ndarray:
    img_path = REPO_ROOT / rel_path
    with Image.open(img_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    assert arr.shape == (256, 256, 3), f"Expected 256x256x3 RGB at {img_path}, got {arr.shape}"
    return arr


def _load_manifest() -> dict:
    return json.loads(COHORT_MANIFEST_PATH.read_text(encoding="utf-8"))


def _first_case_for_stratum(manifest: dict, stratum_key: str) -> dict:
    for case in manifest["cases"]:
        if case["stratum_key"] == stratum_key:
            return case
    raise KeyError(f"Stratum {stratum_key!r} not found in cohort_manifest.json")


def _block_consistency_mse(pred_f32: np.ndarray, obs_u8: np.ndarray, grid_params: dict) -> float:
    ax = runtime._cell_average_project_fast(pred_f32, grid_params)
    ay = runtime._cell_average_project_fast(obs_u8, grid_params)
    diff = ax.astype(np.float64) - ay.astype(np.float64)
    return float(np.mean(diff * diff))


def _make_non_pixelated_cctv_degraded(clean_u8: np.ndarray) -> np.ndarray:
    """Create a realistic non-pixelated CCTV degraded crop (Gaussian blur + sensor noise)."""
    rng = np.random.default_rng(20261226)
    f = clean_u8.astype(np.float32) / np.float32(255.0)
    blurred = gaussian_filter(f, sigma=(2.2, 2.2, 0.0), mode="nearest")
    noisy = blurred + rng.normal(0.0, 0.045, size=blurred.shape).astype(np.float32)
    # Darken slightly to mimic low-light CCTV while avoiding any periodic mosaic grid
    degraded = np.clip(noisy * np.float32(0.78), 0.0, 1.0)
    return np.clip(np.rint(degraded * 255.0), 0, 255).astype(np.uint8)


class TestAdaptiveDDNMRuntimeUnit(unittest.TestCase):
    """Fast deterministic unit, receipt, lazy-import, and frozen-asset checks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = _load_manifest()

    def test_compute_adaptive_pixelation_sigma_schedule_and_jpeg_damping(self) -> None:
        # Fine (P <= 5): 0.90, JPEG 0.75x -> 0.675
        for p in (3.0, 4.0, 4.5, 5.0):
            self.assertAlmostEqual(runtime.compute_adaptive_pixelation_sigma(p, jpeg_detected=False), 0.90, places=6)
            self.assertAlmostEqual(runtime.compute_adaptive_pixelation_sigma(p, jpeg_detected=True), 0.675, places=6)

        # Medium (5 < P <= 9): 0.80, JPEG 0.75x -> 0.60
        for p in (5.01, 6.0, 7.5, 8.0, 9.0):
            self.assertAlmostEqual(runtime.compute_adaptive_pixelation_sigma(p, jpeg_detected=False), 0.80, places=6)
            self.assertAlmostEqual(runtime.compute_adaptive_pixelation_sigma(p, jpeg_detected=True), 0.60, places=6)

        # Coarse (P > 9): 0.80, JPEG 0.75x -> 0.60
        for p in (9.01, 10.0, 12.0, 16.0):
            self.assertAlmostEqual(runtime.compute_adaptive_pixelation_sigma(p, jpeg_detected=False), 0.80, places=6)
            self.assertAlmostEqual(runtime.compute_adaptive_pixelation_sigma(p, jpeg_detected=True), 0.60, places=6)

        # Fail-closed on invalid periods
        for bad_p in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                runtime.compute_adaptive_pixelation_sigma(bad_p)

    def test_apply_adaptive_ddnm_projection_monotonicity_and_identities(self) -> None:
        case_p8 = _first_case_for_stratum(self.manifest, "p8")
        obs_u8 = _load_rgb_u8(case_p8["input_path"])
        grid = runtime.estimate_pixelation_grid(obs_u8)
        self.assertTrue(grid["suspected"])
        self.assertTrue(grid["high_confidence"])

        # Synthetic restoration proposal intentionally perturbed from cell means
        base_f32 = obs_u8.astype(np.float32) / np.float32(255.0)
        x_cf = np.clip(
            gaussian_filter(base_f32, sigma=(4.5, 4.5, 0.0), mode="nearest") * np.float32(0.92) + np.float32(0.04),
            0.0,
            1.0,
        ).astype(np.float32)

        sigmas = (0.0, 0.5, 0.75, 1.0)
        mses = []
        for s in sigmas:
            out_f32, used_s = runtime.apply_adaptive_ddnm_projection(
                x_cf, obs_u8, grid, sigma=s, jpeg_detected=False, bilateral_guard=False
            )
            self.assertEqual(out_f32.dtype, np.float32)
            self.assertEqual(out_f32.shape, (256, 256, 3))
            self.assertTrue(bool(np.isfinite(out_f32).all()))
            self.assertGreaterEqual(float(out_f32.min()), 0.0)
            self.assertLessEqual(float(out_f32.max()), 1.0)
            self.assertAlmostEqual(used_s, s, places=6)
            if s == 0.0:
                np.testing.assert_array_equal(out_f32, x_cf)
            mses.append(_block_consistency_mse(out_f32, obs_u8, grid))

        for prev, nxt in zip(mses, mses[1:]):
            self.assertLess(nxt, prev, f"Block-consistency MSE must strictly decrease across {sigmas}: {mses}")

        # Exact identity on grid_params=None and high_confidence=False
        out_none, s_none = runtime.apply_adaptive_ddnm_projection(x_cf, obs_u8, None)
        np.testing.assert_array_equal(out_none, x_cf)
        self.assertEqual(s_none, 0.0)

        low_conf_grid = dict(grid, high_confidence=False)
        out_low, s_low = runtime.apply_adaptive_ddnm_projection(x_cf, obs_u8, low_conf_grid)
        np.testing.assert_array_equal(out_low, x_cf)
        self.assertEqual(s_low, 0.0)

    def test_apply_adaptive_ddnm_projection_fail_closed_guards(self) -> None:
        valid_x = np.full((64, 64, 3), np.float32(0.5), dtype=np.float32)
        valid_obs = np.full((64, 64, 3), 120, dtype=np.uint8)
        valid_grid = {
            "period_x": 8.0,
            "period_y": 8.0,
            "phi_x": 0.0,
            "phi_y": 0.0,
            "high_confidence": True,
        }

        # NaN / Inf / out-of-range in x_cf_f32
        for bad_val in (np.nan, np.inf, -np.inf, -0.01, 1.01):
            bad_x = valid_x.copy()
            bad_x[4, 4, 0] = np.float32(bad_val)
            with self.assertRaises(ValueError):
                runtime.apply_adaptive_ddnm_projection(bad_x, valid_obs, valid_grid, sigma=0.8)

        # NaN / Inf in obs_u8 (float input)
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_obs = np.full((64, 64, 3), np.float32(0.5), dtype=np.float32)
            bad_obs[2, 2, 1] = np.float32(bad_val)
            with self.assertRaises(ValueError):
                runtime.apply_adaptive_ddnm_projection(valid_x, bad_obs, valid_grid, sigma=0.8)

        # Invalid sigma < 0, sigma > 1.5, NaN, Inf (both with valid grid and None grid)
        for bad_sigma in (-0.1, -1e-6, 1.5001, 2.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                runtime.apply_adaptive_ddnm_projection(valid_x, valid_obs, valid_grid, sigma=bad_sigma)
            with self.assertRaises(ValueError):
                runtime.apply_adaptive_ddnm_projection(valid_x, valid_obs, None, sigma=bad_sigma)

        # Boundary sigmas 0.0 and 1.5 succeed
        out0, s0 = runtime.apply_adaptive_ddnm_projection(valid_x, valid_obs, valid_grid, sigma=0.0)
        self.assertEqual(s0, 0.0)
        np.testing.assert_array_equal(out0, valid_x)
        out15, s15 = runtime.apply_adaptive_ddnm_projection(valid_x, valid_obs, valid_grid, sigma=1.5)
        self.assertAlmostEqual(s15, 1.5, places=6)
        self.assertTrue(bool(np.isfinite(out15).all()))

    def test_estimate_pixelation_grid_zero_fp_across_all_8_clean_controls(self) -> None:
        identities = self.manifest["identities"]
        self.assertEqual(len(identities), 8)
        fp_ids = []
        for ident in identities:
            clean_u8 = _load_rgb_u8(ident["gt_png_path"])
            grid = runtime.estimate_pixelation_grid(clean_u8)
            if grid["suspected"] or grid["high_confidence"]:
                fp_ids.append((ident["id"], grid))
        self.assertEqual(fp_ids, [], f"Expected 0/8 clean-control grid FP, got: {fp_ids}")

    def test_phase2_receipt_winner_gates_and_contact_sheets(self) -> None:
        self.assertTrue(PHASE2_RECEIPT_PATH.is_file(), f"Missing Phase 2 receipt: {PHASE2_RECEIPT_PATH}")
        receipt = json.loads(PHASE2_RECEIPT_PATH.read_text(encoding="utf-8"))

        winner = "v2g_f090_m080_c080_bilat_uf"
        self.assertEqual(receipt["winner_arm"], winner)
        gate_entry = receipt["gate_matrix"][winner]
        self.assertTrue(gate_entry["all_pass"], f"Winner {winner} did not pass all gates: {gate_entry}")
        self.assertEqual(gate_entry["gates_passed"], 5)

        self.assertTrue(gate_entry["gate1_arcface_ge_06006"]["pass"])
        self.assertGreaterEqual(float(gate_entry["gate1_arcface_ge_06006"]["value"]), 0.6006)

        self.assertTrue(gate_entry["gate2_mae_le_00316"]["pass"])
        self.assertLessEqual(float(gate_entry["gate2_mae_le_00316"]["value"]), 0.0316)

        self.assertTrue(gate_entry["gate3_coarse_ring_lt_04151"]["pass"])
        self.assertLess(float(gate_entry["gate3_coarse_ring_lt_04151"]["value"]), 0.4151)

        self.assertTrue(gate_entry["gate4_compound_ssim7_ge_07430"]["pass"])
        self.assertGreaterEqual(float(gate_entry["gate4_compound_ssim7_ge_07430"]["value"]), 0.7430)

        g5 = gate_entry["gate5_clean_and_lat"]
        self.assertTrue(g5["pass"])
        self.assertEqual(float(g5["clean_mae"]), 0.0)
        self.assertEqual(int(g5["clean_fp_count"]), 0)
        self.assertLessEqual(float(g5["post_ms_p95"]), 500.0)

        expected_sheets = (
            "contact_fine_p4.png",
            "contact_medium_p8.png",
            "contact_coarse_p16.png",
            "contact_compound_jpeg_p8.png",
        )
        for name in expected_sheets:
            sheet_path = CONTACT_SHEETS_DIR / name
            self.assertTrue(sheet_path.is_file(), f"Missing contact sheet: {sheet_path}")
            self.assertGreater(sheet_path.stat().st_size, 1024, f"Contact sheet unexpectedly small: {sheet_path}")
            with Image.open(sheet_path) as im:
                self.assertEqual(im.mode, "RGB", f"Expected RGB PNG for {name}, got {im.mode}")
                self.assertEqual(im.size, (1352, 314), f"Unexpected contact sheet size for {name}: {im.size}")

    def test_lazy_import_of_runtime_loads_no_heavy_ml_packages(self) -> None:
        code = (
            "import sys; "
            "import implementation.runtime; "
            "forbidden = [m for m in ('torch', 'numpy', 'cv2', 'scipy') if m in sys.modules]; "
            "assert not forbidden, f'Heavy modules imported at top level: {forbidden}'"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(INTEGRATED_APP_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Lazy import check failed:\n{proc.stdout}\n{proc.stderr}")

    def test_frozen_checkpoint_sha256_pins_and_git_diff_clean(self) -> None:
        dgp_path = REPO_ROOT / "checkpoints" / "dgp_epoch_5.pth"
        cf_path = INTEGRATED_APP_ROOT / "models" / "implementation" / "codeformer.pth"
        v34_path = INTEGRATED_APP_ROOT / "models" / "implementation" / "v34_precond_modules.npz"

        self.assertEqual(_sha256_file(dgp_path), EXPECTED_DGP_SHA256)
        self.assertEqual(_sha256_file(cf_path), EXPECTED_CODEFORMER_SHA256)
        self.assertEqual(_sha256_file(v34_path), EXPECTED_V34_NPZ_SHA256)

        proc = subprocess.run(
            [
                "git",
                "diff",
                "--",
                "checkpoints",
                "dataset",
                "download-site",
                "integrated_app/models",
                "integrated_app/static",
                "integrated_app/templates",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"git diff failed: {proc.stderr}")
        self.assertEqual(proc.stdout.strip(), "", f"Frozen paths modified:\n{proc.stdout[:500]}")


class TestAdaptiveDDNMRuntimeLiveCPU(unittest.TestCase):
    """Live CPU integration tests using one warm FrozenCPURestorer in setUpClass."""

    @classmethod
    def setUpClass(cls) -> None:
        import torch

        torch.set_num_threads(4)
        cls.torch = torch
        cls.manifest = _load_manifest()
        cls.restorer = runtime.load_frozen_cpu_restorer("v3")
        cls._p16_cache: dict | None = None

    @classmethod
    def _get_p16_live_run(cls) -> dict:
        """Run real V3.4 + promoted auto_pixelation once on P=16 and capture real x_cf_f32."""
        if cls._p16_cache is not None:
            return cls._p16_cache
        case_p16 = _first_case_for_stratum(cls.manifest, "p16")
        obs_u8 = _load_rgb_u8(case_p16["input_path"])
        captured: dict = {}
        orig_ddnm = runtime.apply_adaptive_ddnm_projection

        def _spy_ddnm(x_cf_f32, obs_in, grid_params, **kwargs):
            captured["x_cf_f32"] = x_cf_f32.copy()
            captured["grid_params"] = dict(grid_params)
            return orig_ddnm(x_cf_f32, obs_in, grid_params, **kwargs)

        with patch.object(runtime, "apply_adaptive_ddnm_projection", side_effect=_spy_ddnm):
            with cls.torch.no_grad():
                out_f32 = cls.restorer.restore_canvas(obs_u8, verify_weights=False, auto_pixelation=True)
                tel = dict(cls.restorer.last_telemetry)

        cls._p16_cache = {
            "obs_u8": obs_u8,
            "out_f32": out_f32,
            "telemetry": tel,
            "x_cf_f32": captured["x_cf_f32"],
            "grid_params": captured["grid_params"],
        }
        return cls._p16_cache

    def _assert_telemetry_contract(self, telemetry: dict) -> None:
        for key in EXPECTED_TELEMETRY_KEYS:
            self.assertIn(key, telemetry, f"Missing telemetry key {key!r}")
        encoded = json.dumps(telemetry).encode("utf-8")
        self.assertLess(len(encoded), 4096, f"Telemetry exceeds 4096-byte IPC budget: {len(encoded)} bytes")

    def test_clean_control_explicit_and_implicit_exact_zero_mae(self) -> None:
        identities = self.manifest["identities"]
        id_map = {ident["id"]: ident for ident in identities}
        self.assertIn("clean_04_child_bw", id_map)

        with self.torch.no_grad():
            # 1. Explicit clean_control=True short-circuits before V3.4 forward
            sample_clean = _load_rgb_u8(id_map["clean_04_child_bw"]["gt_png_path"])
            out_explicit = self.restorer.restore_canvas(
                sample_clean, verify_weights=False, auto_pixelation=True, clean_control=True
            )
            expected_f32 = sample_clean.astype(np.float32) / np.float32(255.0)
            mae_explicit = float(np.mean(np.abs(out_explicit.astype(np.float64) - expected_f32.astype(np.float64))))
            self.assertEqual(mae_explicit, 0.0)
            self.assertEqual(self.restorer.last_base_calls, 0)
            self._assert_telemetry_contract(self.restorer.last_telemetry)
            self.assertEqual(self.restorer.last_telemetry["pixelation_prefilter"], "clean_noop")
            self.assertEqual(self.restorer.last_telemetry["pixelation_ddnm_sigma"], 0.0)
            self.assertIsNone(self.restorer.last_telemetry["pixelation_grid_period_px"])

            # 2. Implicit auto_pixelation=True, clean_control=None across 4 diverse cohort clean controls
            # (including borderline clean_04_child_bw; all 8 clean controls verified 0/8 FP in unit suite)
            selected_ids = (
                "clean_04_child_bw",
                "clean_02_studio_glasses_female",
                "clean_05_elderly_glasses",
                "test_face_5_default",
            )
            for ident_id in selected_ids:
                ident = id_map[ident_id]
                clean_u8 = _load_rgb_u8(ident["gt_png_path"])
                out_imp = self.restorer.restore_canvas(
                    clean_u8, verify_weights=False, auto_pixelation=True, clean_control=None
                )
                ref_f32 = clean_u8.astype(np.float32) / np.float32(255.0)
                mae = float(np.mean(np.abs(out_imp.astype(np.float64) - ref_f32.astype(np.float64))))
                self.assertEqual(mae, 0.0, f"Non-zero clean MAE on {ident['id']}: {mae}")
                self._assert_telemetry_contract(self.restorer.last_telemetry)
                self.assertEqual(
                    self.restorer.last_telemetry["pixelation_prefilter"],
                    "clean_noop",
                    f"Expected clean_noop on {ident['id']}, got {self.restorer.last_telemetry}",
                )
                self.assertEqual(self.restorer.last_telemetry["pixelation_ddnm_sigma"], 0.0)

    def test_non_pixelated_cctv_zero_regression_and_stock_parity(self) -> None:
        clean_u8 = _load_rgb_u8(self.manifest["identities"][0]["gt_png_path"])
        cctv_u8 = _make_non_pixelated_cctv_degraded(clean_u8)

        grid = runtime.estimate_pixelation_grid(cctv_u8)
        self.assertFalse(grid["suspected"], f"Non-pixelated CCTV triggered pixelation detector: {grid}")

        with self.torch.no_grad():
            out_stock = self.restorer.restore_canvas(cctv_u8, verify_weights=False, auto_pixelation=False)
            stock_tel = dict(self.restorer.last_telemetry)
            out_auto = self.restorer.restore_canvas(cctv_u8, verify_weights=False, auto_pixelation=True)
            auto_tel = dict(self.restorer.last_telemetry)

        max_abs_diff = float(np.max(np.abs(out_auto - out_stock)))
        self.assertEqual(max_abs_diff, 0.0, f"Non-pixelated CCTV regressed by max_abs_diff={max_abs_diff}")
        np.testing.assert_array_equal(out_auto, out_stock)

        self._assert_telemetry_contract(stock_tel)
        self.assertIsNone(stock_tel["pixelation_grid_period_px"])
        self.assertEqual(stock_tel["pixelation_grid_confidence"], 0.0)
        self.assertEqual(stock_tel["pixelation_prefilter"], "none")
        self.assertEqual(stock_tel["pixelation_ddnm_sigma"], 0.0)

        self._assert_telemetry_contract(auto_tel)
        self.assertIsNone(auto_tel["pixelation_grid_period_px"])
        self.assertEqual(auto_tel["pixelation_prefilter"], "none")
        self.assertEqual(auto_tel["pixelation_ddnm_sigma"], 0.0)

    def test_coarse_p16_bilateral_guard_strictly_reduces_ringing(self) -> None:
        p16 = self._get_p16_live_run()
        obs_u8 = p16["obs_u8"]
        grid = p16["grid_params"]
        x_cf_f32 = p16["x_cf_f32"]
        self.assertTrue(grid["suspected"] and grid["high_confidence"])
        self.assertGreaterEqual(grid["period_eff"], 15.0)

        no_guard_f32, s_no = runtime.apply_adaptive_ddnm_projection(
            x_cf_f32, obs_u8, grid, sigma=None, jpeg_detected=False, bilateral_guard=False
        )
        with_guard_f32, s_yes = runtime.apply_adaptive_ddnm_projection(
            x_cf_f32, obs_u8, grid, sigma=None, jpeg_detected=False, bilateral_guard=True
        )
        self.assertAlmostEqual(s_no, 0.80, places=6)
        self.assertAlmostEqual(s_yes, 0.80, places=6)
        np.testing.assert_array_equal(with_guard_f32, p16["out_f32"])

        no_guard_u8 = np.clip(np.rint(no_guard_f32 * 255.0), 0, 255).astype(np.uint8)
        with_guard_u8 = np.clip(np.rint(with_guard_f32 * 255.0), 0, 255).astype(np.uint8)
        ring_no = float(compute_edge_ringing_index(no_guard_u8))
        ring_yes = float(compute_edge_ringing_index(with_guard_u8))
        self.assertLess(
            ring_yes,
            ring_no,
            f"Expected bilateral_guard=True to reduce ringing on P=16: with={ring_yes:.4f} vs without={ring_no:.4f}",
        )

    def test_promoted_runtime_telemetry_partial_mask_and_fallback(self) -> None:
        # 1. p4 with letterbox-style partial observed mask (16px neutral-128 border):
        #    verifies p4 telemetry (bspline_c2, sigma=0.9) AND exact ~observed preservation
        case_p4 = _first_case_for_stratum(self.manifest, "p4")
        full_p4 = _load_rgb_u8(case_p4["input_path"])
        obs = np.zeros((256, 256), dtype=bool)
        obs[16:240, 16:240] = True
        canvas_p4 = np.full((256, 256, 3), 128, dtype=np.uint8)
        canvas_p4[16:240, 16:240] = full_p4[16:240, 16:240]
        outside_expected = canvas_p4[~obs].astype(np.float32) / np.float32(255.0)

        with self.torch.no_grad():
            raw_p4 = self.restorer.restore_canvas(
                canvas_p4, observed=obs, verify_weights=False, auto_pixelation=True
            )
            tel_p4 = dict(self.restorer.last_telemetry)

        self.assertEqual(raw_p4.dtype, np.float32)
        self.assertEqual(raw_p4.shape, (256, 256, 3))
        self.assertTrue(bool(np.isfinite(raw_p4).all()))
        self.assertGreaterEqual(float(raw_p4.min()), 0.0)
        self.assertLessEqual(float(raw_p4.max()), 1.0)
        self._assert_telemetry_contract(tel_p4)
        self.assertEqual(tel_p4["pixelation_prefilter"], "bspline_c2")
        self.assertAlmostEqual(float(tel_p4["pixelation_ddnm_sigma"]), 0.9, places=6)
        self.assertIsNotNone(tel_p4["pixelation_grid_period_px"])
        self.assertLessEqual(abs(float(tel_p4["pixelation_grid_period_px"]) - 4.0), 0.75)
        self.assertGreaterEqual(float(tel_p4["pixelation_grid_confidence"]), 1.65)

        deliv_raw, deliv_u8 = runtime.delivered_views(raw_p4, canvas_p4, obs)
        np.testing.assert_array_equal(raw_p4[~obs], outside_expected)
        np.testing.assert_array_equal(deliv_raw[~obs], outside_expected)
        self.assertEqual(int(np.count_nonzero(deliv_u8[~obs] != canvas_p4[~obs])), 0)

        # 2. compound_jpeg_p8 (bspline_jpeg_blend50, sigma=0.6) and p16 (bspline_c2, sigma=0.8)
        specs = (
            ("compound_jpeg_p8", "bspline_jpeg_blend50", 0.6, 8.0),
            ("p16", "bspline_c2", 0.8, 16.0),
        )
        with self.torch.no_grad():
            for stratum_key, exp_prefilter, exp_sigma, exp_period in specs:
                if stratum_key == "p16":
                    p16 = self._get_p16_live_run()
                    out_f32 = p16["out_f32"]
                    tel = p16["telemetry"]
                else:
                    case = _first_case_for_stratum(self.manifest, stratum_key)
                    obs_u8 = _load_rgb_u8(case["input_path"])
                    out_f32 = self.restorer.restore_canvas(obs_u8, verify_weights=False, auto_pixelation=True)
                    tel = self.restorer.last_telemetry
                self.assertEqual(out_f32.dtype, np.float32)
                self.assertEqual(out_f32.shape, (256, 256, 3))
                self.assertTrue(bool(np.isfinite(out_f32).all()))
                self.assertGreaterEqual(float(out_f32.min()), 0.0)
                self.assertLessEqual(float(out_f32.max()), 1.0)

                self._assert_telemetry_contract(tel)
                self.assertEqual(tel["pixelation_prefilter"], exp_prefilter, f"Stratum {stratum_key}: {tel}")
                self.assertAlmostEqual(float(tel["pixelation_ddnm_sigma"]), exp_sigma, places=6)
                self.assertIsNotNone(tel["pixelation_grid_period_px"])
                self.assertLessEqual(abs(float(tel["pixelation_grid_period_px"]) - exp_period), 0.75)
                self.assertGreaterEqual(float(tel["pixelation_grid_confidence"]), 1.65)

        # 3. Low-confidence suspected input exercises gaussian_fallback with sigma=0.0 & preserves ~observed
        low_conf_grid = {
            "period_x": 0.0,
            "period_y": 0.0,
            "period_eff": 6.0,
            "phi_x": 0.0,
            "phi_y": 0.0,
            "confidence": 1.1,
            "high_confidence": False,
            "suspected": True,
        }
        fb_u8, fb_meta = runtime.prepare_pixelation_bspline(
            canvas_p4, pixelation_detected=True, clean_control=False, grid_params=low_conf_grid
        )
        self.assertEqual(fb_u8.shape, (256, 256, 3))
        self.assertEqual(fb_u8.dtype, np.uint8)
        self.assertEqual(fb_meta["prefilter"], "gaussian_fallback")

        with patch.object(runtime, "estimate_pixelation_grid", return_value=low_conf_grid):
            with self.torch.no_grad():
                raw_fb = self.restorer.restore_canvas(
                    canvas_p4, observed=obs, verify_weights=False, auto_pixelation=True
                )
                tel_fb = dict(self.restorer.last_telemetry)

        self._assert_telemetry_contract(tel_fb)
        self.assertEqual(tel_fb["pixelation_prefilter"], "gaussian_fallback")
        self.assertEqual(float(tel_fb["pixelation_ddnm_sigma"]), 0.0)
        self.assertAlmostEqual(float(tel_fb["pixelation_grid_period_px"]), 6.0, places=6)
        np.testing.assert_array_equal(raw_fb[~obs], outside_expected)
        _, deliv_fb_u8 = runtime.delivered_views(raw_fb, canvas_p4, obs)
        self.assertEqual(int(np.count_nonzero(deliv_fb_u8[~obs] != canvas_p4[~obs])), 0)


if __name__ == "__main__":
    unittest.main()
