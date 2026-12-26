"""Deterministic CPU regression tests for Pixelation Restoration Ablation v1.

Compatible with both `unittest` (`venv\\Scripts\\python.exe -B -m unittest tests.test_pixelation_ablation_v1 -v`)
and `pytest`. Exercises only read-only primitives from `scripts/benchmark_pixelation_ablation_v1.py`,
frozen `PreConditionedCodeFormerV34`, and persisted artifacts under `outputs/pixelation_ablation_v1/`.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import benchmark_pixelation_ablation_v1 as bench


def _make_synthetic_portrait_texture(size: int = 256) -> np.ndarray:
    """Create a deterministic, rich multi-frequency RGB portrait-like synthetic test image."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    yn = (yy - size * 0.5) / (size * 0.5)
    xn = (xx - size * 0.5) / (size * 0.5)

    # Smooth background gradient + face oval + eyes/mouth/brows + fine texture
    bg_r = 70.0 + 45.0 * (xn * 0.5 + 0.5) + 25.0 * np.sin(2.0 * np.pi * yy / 97.0)
    bg_g = 65.0 + 40.0 * (yn * 0.5 + 0.5) + 20.0 * np.cos(2.0 * np.pi * xx / 83.0)
    bg_b = 85.0 + 35.0 * (0.5 - 0.5 * xn) + 18.0 * np.sin(2.0 * np.pi * (xx + yy) / 113.0)

    r = bg_r.copy()
    g = bg_g.copy()
    b = bg_b.copy()

    # Face oval
    face_dist = (xn / 0.52) ** 2 + (yn / 0.68) ** 2
    face_mask = face_dist <= 1.0
    skin_shade = np.clip(1.0 - 0.25 * face_dist, 0.55, 1.0)
    r[face_mask] = 195.0 * skin_shade[face_mask] + 12.0 * np.sin(0.11 * xx[face_mask])
    g[face_mask] = 152.0 * skin_shade[face_mask] + 10.0 * np.cos(0.13 * yy[face_mask])
    b[face_mask] = 128.0 * skin_shade[face_mask] + 8.0 * np.sin(0.09 * (xx[face_mask] - yy[face_mask]))

    # High-contrast facial structures (eyes, nose bridge, mouth, hair band)
    left_eye = ((xn + 0.20) / 0.09) ** 2 + ((yn + 0.14) / 0.055) ** 2 <= 1.0
    right_eye = ((xn - 0.20) / 0.09) ** 2 + ((yn + 0.14) / 0.055) ** 2 <= 1.0
    mouth = (xn / 0.19) ** 2 + ((yn - 0.28) / 0.055) ** 2 <= 1.0
    hair = (yn < -0.45 + 0.15 * np.cos(3.0 * xn)) & (face_dist <= 1.15)
    collar = (yn > 0.62) & (np.abs(xn) < 0.72)

    for msk, col in (
        (left_eye, (36.0, 32.0, 34.0)),
        (right_eye, (36.0, 32.0, 34.0)),
        (mouth, (168.0, 72.0, 76.0)),
        (hair, (42.0, 34.0, 30.0)),
        (collar, (48.0, 74.0, 118.0)),
    ):
        r[msk], g[msk], b[msk] = col

    # Deterministic fine spatial variation so every block cell has distinct mean
    rng = np.random.default_rng(20261226)
    tex = gaussian_filter(rng.normal(0.0, 26.0, size=(size, size, 3)), sigma=(1.1, 1.1, 0.0))
    rgb = np.stack([r, g, b], axis=-1) + tex
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _circular_phase_error(est: float, true: float, period: float) -> float:
    diff = abs((est - true) % period)
    return min(diff, period - diff)


class TestCellCentroidBSplinePrep(unittest.TestCase):
    """Tests for Arm 1 mosaic grid estimator and cell-centroid C^2 B-spline prep."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.gt = _make_synthetic_portrait_texture(256)

    def test_integer_grid_period_and_phase_recovery(self) -> None:
        cases = (
            (4.0, 1.0, 3.0),
            (8.0, 3.0, 5.0),
            (12.0, 5.0, 7.0),
        )
        for period, phi_x, phi_y in cases:
            with self.subTest(period=period, phi_x=phi_x, phi_y=phi_y):
                obs = bench.apply_synthetic_mosaic(
                    self.gt, kind="integer", period=period, phi_x=phi_x, phi_y=phi_y
                )
                gp = bench.estimate_mosaic_grid(obs)
                self.assertTrue(gp["high_confidence"], f"Expected high_confidence for P={period}: {gp}")
                self.assertLessEqual(abs(gp["P_x"] - period), 0.5, f"P_x drift: {gp}")
                self.assertLessEqual(abs(gp["P_y"] - period), 0.5, f"P_y drift: {gp}")
                self.assertLessEqual(abs(gp["period_mean"] - period), 0.5, f"period_mean drift: {gp}")
                self.assertLessEqual(
                    _circular_phase_error(gp["phi_x"], phi_x, period),
                    0.5,
                    f"phi_x error too high for P={period}: {gp}",
                )
                self.assertLessEqual(
                    _circular_phase_error(gp["phi_y"], phi_y, period),
                    0.5,
                    f"phi_y error too high for P={period}: {gp}",
                )

                out, meta = bench.cell_centroid_bspline_prep(
                    obs, pixelation_detected=True, clean_control=False, grid_params=gp
                )
                self.assertEqual(meta["method"], "cell_centroid_bspline_c2")
                self.assertTrue(meta["high_confidence"])
                self.assertEqual(out.shape, obs.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertFalse(np.array_equal(out, obs))

    def test_fractional_grid_period_recovery(self) -> None:
        for period, phi_x, phi_y in ((4.5, 1.0, 2.0), (7.5, 2.0, 3.0)):
            with self.subTest(period=period, phi_x=phi_x, phi_y=phi_y):
                obs = bench.apply_synthetic_mosaic(
                    self.gt, kind="fractional", period=period, phi_x=phi_x, phi_y=phi_y
                )
                gp = bench.estimate_mosaic_grid(obs)
                self.assertTrue(gp["high_confidence"], f"Expected high_confidence for fractional P={period}: {gp}")
                self.assertLessEqual(abs(gp["P_x"] - period), 0.5, f"P_x drift: {gp}")
                self.assertLessEqual(abs(gp["P_y"] - period), 0.5, f"P_y drift: {gp}")
                self.assertLessEqual(abs(gp["period_mean"] - period), 0.5, f"period_mean drift: {gp}")

                out, meta = bench.cell_centroid_bspline_prep(
                    obs, pixelation_detected=True, clean_control=False, grid_params=gp
                )
                self.assertEqual(meta["method"], "cell_centroid_bspline_c2")
                self.assertTrue(meta["high_confidence"])
                self.assertEqual(out.shape, obs.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertFalse(np.array_equal(out, obs))

    def test_low_confidence_fallback_sigma_045_p(self) -> None:
        for p_val, expected_sigma in ((6.0, 0.45 * 6.0), (10.0, 0.45 * 10.0), (0.0, 0.45 * 4.0)):
            with self.subTest(period_mean=p_val):
                low_conf_gp = {
                    "P_x": p_val,
                    "P_y": p_val,
                    "phi_x": 0.0,
                    "phi_y": 0.0,
                    "period_mean": p_val,
                    "confidence": 0.8,
                    "high_confidence": False,
                }
                out, meta = bench.cell_centroid_bspline_prep(
                    self.gt,
                    pixelation_detected=True,
                    clean_control=False,
                    grid_params=low_conf_gp,
                )
                self.assertEqual(meta["method"], "fallback_gaussian_period_matched")
                self.assertFalse(meta["high_confidence"])
                self.assertAlmostEqual(meta["sigma"], round(expected_sigma, 4), places=4)
                expected = np.clip(
                    np.rint(
                        gaussian_filter(
                            self.gt.astype(np.float32),
                            sigma=(expected_sigma, expected_sigma, 0.0),
                        )
                    ),
                    0,
                    255,
                ).astype(np.uint8)
                self.assertTrue(np.array_equal(out, expected))

        # Auto-estimated low-confidence fallback on smooth non-mosaic image
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        smooth = np.stack(
            [
                np.clip(80.0 + 0.5 * xx, 0, 255),
                np.clip(90.0 + 0.4 * yy, 0, 255),
                np.clip(110.0 + 0.2 * (xx + yy) * 0.5, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        out_s, meta_s = bench.cell_centroid_bspline_prep(
            smooth, pixelation_detected=True, clean_control=False, grid_params=None
        )
        self.assertEqual(meta_s["method"], "fallback_gaussian_period_matched")
        self.assertFalse(meta_s["high_confidence"])
        self.assertEqual(out_s.shape, smooth.shape)
        self.assertEqual(out_s.dtype, np.uint8)

    def test_clean_control_bit_exact_noop(self) -> None:
        out_clean, meta_clean = bench.cell_centroid_bspline_prep(
            self.gt, pixelation_detected=True, clean_control=True
        )
        self.assertEqual(meta_clean["method"], "noop_clean_control")
        self.assertIsNot(out_clean, self.gt)
        self.assertTrue(np.array_equal(out_clean, self.gt))
        self.assertEqual(int(np.max(np.abs(out_clean.astype(np.int16) - self.gt.astype(np.int16)))), 0)

        out_nd, meta_nd = bench.cell_centroid_bspline_prep(
            self.gt, pixelation_detected=False, clean_control=False
        )
        self.assertEqual(meta_nd["method"], "noop_not_detected")
        self.assertIsNot(out_nd, self.gt)
        self.assertTrue(np.array_equal(out_nd, self.gt))
        self.assertEqual(int(np.max(np.abs(out_nd.astype(np.int16) - self.gt.astype(np.int16)))), 0)

        out_arm0, meta_arm0 = bench.arm0_prepare_v038(
            self.gt, pixelation_detected=False, clean_control=True
        )
        self.assertEqual(meta_arm0["method"], "noop_clean_control")
        self.assertTrue(np.array_equal(out_arm0, self.gt))


class TestDDNMSoftIBPProjection(unittest.TestCase):
    """Tests for Arm 4 One-Shot DDNM / Soft IBP data-consistency projection."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.gt = _make_synthetic_portrait_texture(256)
        cls.gt_f = cls.gt.astype(np.float32) / np.float32(255.0)
        rng = np.random.default_rng(999)
        # Simulated restoration output with realistic low-frequency drift from mosaic blocks
        drift = gaussian_filter(rng.normal(0.0, 0.18, size=(256, 256, 3)), sigma=(5.0, 5.0, 0.0)).astype(
            np.float32
        )
        cls.x_cf = np.clip(cls.gt_f + drift, 0.0, 1.0).astype(np.float32)

    def test_monotonic_block_consistency_reduction(self) -> None:
        grid_cases = (
            ("integer", 8.0, 3.0, 5.0),
            ("integer", 12.0, 5.0, 2.0),
            ("fractional", 4.5, 1.0, 2.0),
        )
        sigmas = (0.0, 0.50, 0.75, 1.00)
        for kind, period, phi_x, phi_y in grid_cases:
            with self.subTest(kind=kind, period=period, phi_x=phi_x, phi_y=phi_y):
                y_u8 = bench.apply_synthetic_mosaic(
                    self.gt, kind=kind, period=period, phi_x=phi_x, phi_y=phi_y
                )
                y_f = y_u8.astype(np.float32) / np.float32(255.0)
                gp = {"P_x": period, "P_y": period, "phi_x": phi_x, "phi_y": phi_y}

                mses = []
                l2s = []
                for sig in sigmas:
                    x_hat = bench.ddnm_soft_ibp_project(self.x_cf, y_f, gp, sig)
                    self.assertEqual(x_hat.shape, self.x_cf.shape)
                    self.assertEqual(x_hat.dtype, np.float32)
                    self.assertTrue(np.isfinite(x_hat).all())
                    self.assertGreaterEqual(float(x_hat.min()), 0.0)
                    self.assertLessEqual(float(x_hat.max()), 1.0)
                    bc = bench.compute_block_consistency(x_hat, y_f, gp)
                    mses.append(bc["block_consistency_mse"])
                    l2s.append(bc["block_consistency_l2"])

                for idx in range(len(sigmas) - 1):
                    self.assertGreater(
                        mses[idx],
                        mses[idx + 1],
                        f"MSE not strictly decreasing from sigma={sigmas[idx]} to {sigmas[idx + 1]}: {mses}",
                    )
                    self.assertGreater(
                        l2s[idx],
                        l2s[idx + 1],
                        f"L2 not strictly decreasing from sigma={sigmas[idx]} to {sigmas[idx + 1]}: {l2s}",
                    )

    def test_sigma_zero_returns_exact_x_cf(self) -> None:
        y_u8 = bench.apply_synthetic_mosaic(self.gt, kind="integer", period=8.0, phi_x=3.0, phi_y=5.0)
        y_f = y_u8.astype(np.float32) / np.float32(255.0)
        gp = {"P_x": 8.0, "P_y": 8.0, "phi_x": 3.0, "phi_y": 5.0}
        out0 = bench.ddnm_soft_ibp_project(self.x_cf, y_f, gp, 0.0)
        self.assertTrue(np.array_equal(out0, self.x_cf))
        self.assertEqual(float(np.max(np.abs(out0 - self.x_cf))), 0.0)
        self.assertIsNot(out0, self.x_cf)

    def test_fail_closed_on_nan_inf_and_invalid_sigma(self) -> None:
        y_f = self.gt_f.copy()
        gp = {"P_x": 8.0, "P_y": 8.0, "phi_x": 2.0, "phi_y": 2.0}

        x_nan = self.x_cf.copy()
        x_nan[10, 10, 0] = np.nan
        with self.assertRaises(ValueError):
            bench.ddnm_soft_ibp_project(x_nan, y_f, gp, 0.75)

        x_inf = self.x_cf.copy()
        x_inf[5, 5, 1] = np.inf
        with self.assertRaises(ValueError):
            bench.ddnm_soft_ibp_project(x_inf, y_f, gp, 0.75)

        y_nan = y_f.copy()
        y_nan[3, 4, 2] = np.nan
        with self.assertRaises(ValueError):
            bench.ddnm_soft_ibp_project(self.x_cf, y_nan, gp, 0.75)

        y_ninf = y_f.copy()
        y_ninf[0, 0, 0] = -np.inf
        with self.assertRaises(ValueError):
            bench.ddnm_soft_ibp_project(self.x_cf, y_ninf, gp, 0.75)

        with self.assertRaises(ValueError):
            bench.ddnm_soft_ibp_project(self.x_cf[:128, :128], y_f, gp, 0.75)

        for bad_sigma in (-0.01, -1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_sigma=bad_sigma):
                with self.assertRaises(ValueError):
                    bench.ddnm_soft_ibp_project(self.x_cf, y_f, gp, bad_sigma)

    def test_blind_ddnm_grid_never_falls_back_to_ground_truth(self) -> None:
        self.assertIsNone(bench.blind_ddnm_grid_or_none(None))
        self.assertIsNone(bench.blind_ddnm_grid_or_none({}))
        low_conf = {"P_x": 8.0, "P_y": 8.0, "phi_x": 3.0, "phi_y": 5.0, "high_confidence": False}
        self.assertIsNone(bench.blind_ddnm_grid_or_none(low_conf))

        high_conf = {"P_x": 8.0, "P_y": 8.0, "phi_x": 3.0, "phi_y": 5.0, "high_confidence": True}
        self.assertIs(bench.blind_ddnm_grid_or_none(high_conf), high_conf)

        # AST check on _process_single_case: ddnm_grid must come strictly from blind_ddnm_grid_or_none
        # and obs_grid_true must never feed ddnm_grid or ddnm_soft_ibp_project.
        src_path = REPO_ROOT / "scripts" / "benchmark_pixelation_ablation_v1.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        fn = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_process_single_case"
        )
        ddnm_grid_assigns = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "ddnm_grid" for t in node.targets)
        ]
        self.assertEqual(len(ddnm_grid_assigns), 1)
        assign_val = ddnm_grid_assigns[0].value
        self.assertIsInstance(assign_val, ast.Call)
        self.assertIsInstance(assign_val.func, ast.Name)
        self.assertEqual(assign_val.func.id, "blind_ddnm_grid_or_none")
        assign_names = {n.id for n in ast.walk(assign_val) if isinstance(n, ast.Name)}
        self.assertNotIn("obs_grid_true", assign_names)

        ddnm_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ddnm_soft_ibp_project"
        ]
        self.assertGreaterEqual(len(ddnm_calls), 1)
        for call in ddnm_calls:
            call_names = {n.id for n in ast.walk(call) if isinstance(n, ast.Name)}
            self.assertNotIn("obs_grid_true", call_names)

    def test_fractional_phase_shift_distinct_pixels_recovery_and_ddnm_monotonicity(self) -> None:
        sigmas = (0.0, 0.50, 0.75, 1.00)
        for period in (4.5, 7.5):
            with self.subTest(period=period):
                obs_00 = bench.apply_synthetic_mosaic(
                    self.gt, kind="fractional", period=period, phi_x=0.0, phi_y=0.0
                )
                obs_23 = bench.apply_synthetic_mosaic(
                    self.gt, kind="fractional", period=period, phi_x=2.0, phi_y=3.0
                )
                max_diff = int(np.max(np.abs(obs_23.astype(np.int16) - obs_00.astype(np.int16))))
                self.assertGreater(
                    max_diff,
                    0,
                    f"Fractional mosaic P={period} ignored phase shift (0,0) vs (2,3)!",
                )

                gp = bench.estimate_mosaic_grid(obs_23)
                self.assertTrue(gp["high_confidence"], f"Low confidence on fractional P={period}: {gp}")
                self.assertLessEqual(abs(gp["P_x"] - period), 0.5, f"P_x drift on P={period}: {gp}")
                self.assertLessEqual(abs(gp["P_y"] - period), 0.5, f"P_y drift on P={period}: {gp}")
                self.assertLessEqual(
                    _circular_phase_error(gp["phi_x"], 2.0, period),
                    0.5,
                    f"phi_x error too high on fractional P={period}: {gp}",
                )
                self.assertLessEqual(
                    _circular_phase_error(gp["phi_y"], 3.0, period),
                    0.5,
                    f"phi_y error too high on fractional P={period}: {gp}",
                )

                obs_23_f = obs_23.astype(np.float32) / np.float32(255.0)
                true_gp = {"P_x": period, "P_y": period, "phi_x": 2.0, "phi_y": 3.0}
                blind_mses = []
                true_mses = []
                for sig in sigmas:
                    x_hat = bench.ddnm_soft_ibp_project(self.x_cf, obs_23_f, gp, sig)
                    self.assertTrue(np.isfinite(x_hat).all())
                    blind_mses.append(
                        bench.compute_block_consistency(x_hat, obs_23_f, gp)["block_consistency_mse"]
                    )
                    true_mses.append(
                        bench.compute_block_consistency(x_hat, obs_23_f, true_gp)["block_consistency_mse"]
                    )
                for idx in range(len(sigmas) - 1):
                    self.assertGreater(
                        blind_mses[idx],
                        blind_mses[idx + 1],
                        f"Blind fractional MSE not strictly monotonic for P={period}: {blind_mses}",
                    )
                    self.assertGreater(
                        true_mses[idx],
                        true_mses[idx + 1],
                        f"True-grid fractional MSE not strictly monotonic for P={period}: {true_mses}",
                    )


class TestV34AblationHooks(unittest.TestCase):
    """Tests for read-only per-scale w_s and alpha_adain hooks on warm frozen V3.4."""

    @classmethod
    def setUpClass(cls) -> None:
        bench._ensure_sys_path()
        import torch

        torch.set_num_threads(4)
        torch.manual_seed(0)
        from implementation.runtime import load_frozen_cpu_restorer

        cls.torch = torch
        cls.restorer = load_frozen_cpu_restorer(model="v3")
        if cls.restorer.v34.__class__.__name__ != "PreConditionedCodeFormerV34":
            raise AssertionError(
                f"Expected PreConditionedCodeFormerV34, got {cls.restorer.v34.__class__.__name__}"
            )
        gt = _make_synthetic_portrait_texture(256)
        cls.obs_u8 = bench.apply_synthetic_mosaic(gt, kind="integer", period=8.0, phi_x=3.0, phi_y=5.0)
        cls.obs_mask = np.ones((256, 256), dtype=bool)
        with torch.no_grad():
            cls.stock_out = cls.restorer.restore_canvas(
                cls.obs_u8, cls.obs_mask, verify_weights=False
            )

    def _assert_zero_pre_hooks(self) -> None:
        for site in bench.SITES:
            self.assertEqual(
                len(self.restorer.base.fuse_convs_dict[site]._forward_pre_hooks),
                0,
                f"Lingering pre-hook on fuse_convs_dict[{site!r}]",
            )
        self.assertEqual(
            len(self.restorer.v34.masked_adain._forward_pre_hooks),
            0,
            "Lingering pre-hook on masked_adain",
        )

    def test_default_hooks_bit_exact_identical_to_stock(self) -> None:
        self._assert_zero_pre_hooks()
        for w_scales, alpha_adain in ((None, None), (None, 1.0)):
            with self.subTest(w_scales=w_scales, alpha_adain=alpha_adain):
                with self.torch.no_grad(), bench.v34_ablation_hooks(
                    self.restorer, w_scales=w_scales, alpha_adain=alpha_adain
                ):
                    self._assert_zero_pre_hooks()
                    out = self.restorer.restore_canvas(
                        self.obs_u8, self.obs_mask, verify_weights=False
                    )
                self._assert_zero_pre_hooks()
                self.assertEqual(float(np.max(np.abs(out - self.stock_out))), 0.0)
                self.assertTrue(np.array_equal(out, self.stock_out))

    def test_non_default_w_scales_and_alpha_adain_alter_output_and_cleanup(self) -> None:
        self._assert_zero_pre_hooks()

        # 1. Per-scale w_scales (W_SCALES_A)
        with self.torch.no_grad(), bench.v34_ablation_hooks(
            self.restorer, w_scales=bench.W_SCALES_A, alpha_adain=None
        ):
            for site in bench.SITES:
                self.assertEqual(len(self.restorer.base.fuse_convs_dict[site]._forward_pre_hooks), 1)
            self.assertEqual(len(self.restorer.v34.masked_adain._forward_pre_hooks), 0)
            out_w = self.restorer.restore_canvas(self.obs_u8, self.obs_mask, verify_weights=False)
        self._assert_zero_pre_hooks()
        self.assertTrue(np.isfinite(out_w).all())
        self.assertGreaterEqual(float(out_w.min()), 0.0)
        self.assertLessEqual(float(out_w.max()), 1.0)
        self.assertGreater(float(np.max(np.abs(out_w - self.stock_out))), 0.0)

        # 2. alpha_adain = 0.60
        with self.torch.no_grad(), bench.v34_ablation_hooks(
            self.restorer, w_scales=None, alpha_adain=0.60
        ):
            for site in bench.SITES:
                self.assertEqual(len(self.restorer.base.fuse_convs_dict[site]._forward_pre_hooks), 0)
            self.assertEqual(len(self.restorer.v34.masked_adain._forward_pre_hooks), 1)
            out_a = self.restorer.restore_canvas(self.obs_u8, self.obs_mask, verify_weights=False)
        self._assert_zero_pre_hooks()
        self.assertTrue(np.isfinite(out_a).all())
        self.assertGreaterEqual(float(out_a.min()), 0.0)
        self.assertLessEqual(float(out_a.max()), 1.0)
        self.assertGreater(float(np.max(np.abs(out_a - self.stock_out))), 0.0)

    def test_hooks_removed_in_finally_on_exception(self) -> None:
        self._assert_zero_pre_hooks()
        with self.assertRaisesRegex(RuntimeError, "synthetic-hook-abort"):
            with bench.v34_ablation_hooks(
                self.restorer, w_scales=bench.W_SCALES_A, alpha_adain=0.60
            ):
                for site in bench.SITES:
                    self.assertEqual(len(self.restorer.base.fuse_convs_dict[site]._forward_pre_hooks), 1)
                self.assertEqual(len(self.restorer.v34.masked_adain._forward_pre_hooks), 1)
                raise RuntimeError("synthetic-hook-abort")
        self._assert_zero_pre_hooks()

    def test_invalid_hook_args_fail_closed_with_zero_leaked_hooks(self) -> None:
        with self.assertRaises(ValueError):
            with bench.v34_ablation_hooks(self.restorer, w_scales={"32": 0.5}):
                pass
        self._assert_zero_pre_hooks()

        bad_w = {"32": 0.75, "64": 0.55, "128": 0.25, "256": -0.1}
        with self.assertRaises(ValueError):
            with bench.v34_ablation_hooks(self.restorer, w_scales=bad_w):
                pass
        self._assert_zero_pre_hooks()

        for bad_alpha in (-0.1, 1.5, float("nan")):
            with self.subTest(bad_alpha=bad_alpha):
                with self.assertRaises(ValueError):
                    with bench.v34_ablation_hooks(
                        self.restorer, w_scales=bench.W_SCALES_A, alpha_adain=bad_alpha
                    ):
                        pass
                self._assert_zero_pre_hooks()


class TestInvariantsAndSelector(unittest.TestCase):
    """Tests for Arm 6 selector hard gates, clean-control MAE, frozen git diff, and manifest pins."""

    def test_selector_enforces_hard_gates_before_fiqa_tiebreak(self) -> None:
        baseline = 0.00050

        # 1. Passing candidates tie-break strictly by highest eDifFIQA-T
        passing_pool = [
            {
                "name": "cand_low_fiqa",
                "edge_ringing_index": 0.20,
                "block_consistency_mse": 0.00020,
                "ediffiqa_t": 0.55,
            },
            {
                "name": "cand_high_fiqa",
                "edge_ringing_index": 0.34,
                "block_consistency_mse": 0.00049,
                "ediffiqa_t": 0.72,
            },
        ]
        chosen = bench.select_constrained_multi_objective(
            passing_pool, baseline_block_mse=baseline, ringing_cap=0.35
        )
        self.assertEqual(chosen["name"], "cand_high_fiqa")
        self.assertEqual(chosen["selection_reason"], "passed_both_max_fiqa")

        # 2. Negative test: higher-FIQA candidate violates edge_ringing_index > 0.35 -> MUST be rejected
        ringing_violator_pool = [
            {
                "name": "high_fiqa_ringing_violator",
                "edge_ringing_index": 0.351,
                "block_consistency_mse": 0.00010,
                "ediffiqa_t": 0.99,
            },
            {
                "name": "valid_safe_candidate",
                "edge_ringing_index": 0.350,
                "block_consistency_mse": 0.00050,
                "ediffiqa_t": 0.51,
            },
        ]
        chosen_r = bench.select_constrained_multi_objective(
            ringing_violator_pool, baseline_block_mse=baseline, ringing_cap=0.35
        )
        self.assertEqual(chosen_r["name"], "valid_safe_candidate")
        self.assertEqual(chosen_r["selection_reason"], "passed_both_max_fiqa")

        # 3. Negative test: higher-FIQA candidate violates block_consistency_mse > baseline -> MUST be rejected
        bmse_violator_pool = [
            {
                "name": "high_fiqa_bmse_violator",
                "edge_ringing_index": 0.12,
                "block_consistency_mse": 0.00051,
                "ediffiqa_t": 0.98,
            },
            {
                "name": "valid_consistent_candidate",
                "edge_ringing_index": 0.30,
                "block_consistency_mse": 0.00048,
                "ediffiqa_t": 0.50,
            },
        ]
        chosen_b = bench.select_constrained_multi_objective(
            bmse_violator_pool, baseline_block_mse=baseline, ringing_cap=0.35
        )
        self.assertEqual(chosen_b["name"], "valid_consistent_candidate")
        self.assertEqual(chosen_b["selection_reason"], "passed_both_max_fiqa")

        # 4. Fallback when none pass both gates: ringing-safe min block MSE
        fallback_ring_pool = [
            {
                "name": "ringing_bad_low_bmse",
                "edge_ringing_index": 0.42,
                "block_consistency_mse": 0.00005,
                "ediffiqa_t": 0.95,
            },
            {
                "name": "ringing_ok_high_bmse",
                "edge_ringing_index": 0.25,
                "block_consistency_mse": 0.00090,
                "ediffiqa_t": 0.90,
            },
            {
                "name": "ringing_ok_lower_bmse",
                "edge_ringing_index": 0.31,
                "block_consistency_mse": 0.00060,
                "ediffiqa_t": 0.45,
            },
        ]
        chosen_fb = bench.select_constrained_multi_objective(
            fallback_ring_pool, baseline_block_mse=baseline, ringing_cap=0.35
        )
        self.assertEqual(chosen_fb["name"], "ringing_ok_lower_bmse")
        self.assertEqual(chosen_fb["selection_reason"], "fallback_ringing_only_min_bmse")

        # 5. Empty candidates fail closed
        with self.assertRaises(ValueError):
            bench.select_constrained_multi_objective([], baseline_block_mse=baseline)

    def test_receipt_clean_control_mae_zero_and_selector_compliance(self) -> None:
        receipt_path = bench.OUTPUT_DIR / "ablation_receipt.json"
        manifest_path = bench.OUTPUT_DIR / "cohort_manifest.json"
        self.assertTrue(receipt_path.is_file(), f"Missing receipt: {receipt_path}")
        self.assertTrue(manifest_path.is_file(), f"Missing manifest: {manifest_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

        # Verify receipt pins current cohort_manifest.json SHA-256 and model digests
        self.assertEqual(
            receipt["cohort_summary"]["manifest_sha256"],
            bench.sha256_file(manifest_path),
        )
        dgp_path = REPO_ROOT / "checkpoints" / "dgp_epoch_5.pth"
        if dgp_path.is_file():
            self.assertEqual(
                receipt["models"].get("dgp_epoch_5_sha256"),
                bench.sha256_file(dgp_path),
            )

        ccv = receipt["clean_control_verification"]
        self.assertEqual(ccv["arm0_noop_mae"], 0.0)
        self.assertEqual(ccv["clean_fp_count"], 0)
        self.assertEqual(receipt["aggregates"]["Clean Controls"]["arm0_v038"]["mae"], 0.0)

        clean_cases = [c for c in receipt["cases"] if c["kind"] == "clean"]
        self.assertGreaterEqual(len(clean_cases), 8)
        for case in clean_cases:
            self.assertFalse(case["px_detected"], f"False positive pixelation on clean case {case['case_id']}")
            for arm_name, metrics in case["arms"].items():
                self.assertEqual(
                    metrics["mae"],
                    0.0,
                    f"Non-zero clean-control MAE on {case['case_id']} / {arm_name}: {metrics['mae']}",
                )
                self.assertTrue(metrics.get("clear_control_noop", False))

        # Verify every degraded case arm6_auto_selector strictly obeys blind selector constraints
        degraded_cases = [c for c in receipt["cases"] if c["kind"] != "clean"]
        self.assertGreaterEqual(len(degraded_cases), 80)
        sel_pool_names = (
            "arm0_v038", "arm1_bspline",
            "arm1_bspline_ddnm_050", "arm1_bspline_ddnm_075", "arm1_bspline_ddnm_100",
            "arm4a_ddnm_050", "arm4b_ddnm_075", "arm4c_ddnm_100",
            "arm5a_bspline_wa_a060", "arm5b_bspline_wb_a060", "arm5c_bspline_wa_a040",
            "arm5a_bspline_wa_a060_ddnm_050", "arm5a_bspline_wa_a060_ddnm_075", "arm5a_bspline_wa_a060_ddnm_100",
            "arm5b_bspline_wb_a060_ddnm_050", "arm5b_bspline_wb_a060_ddnm_075", "arm5b_bspline_wb_a060_ddnm_100",
            "arm5c_bspline_wa_a040_ddnm_050", "arm5c_bspline_wa_a040_ddnm_075", "arm5c_bspline_wa_a040_ddnm_100",
        )
        for case in degraded_cases:
            sel = case["arms"]["arm6_auto_selector"]
            reason = sel["selection_reason"]
            base_bmse_blind = float(case["arms"]["arm0_v038"]["block_consistency_mse_blind"])
            if reason == "passed_both_max_fiqa":
                self.assertLessEqual(float(sel["edge_ringing_index"]), 0.35 + 1e-12)
                self.assertLessEqual(float(sel["block_consistency_mse_blind"]), base_bmse_blind + 1e-12)
            elif reason == "fallback_ringing_only_min_bmse":
                self.assertLessEqual(float(sel["edge_ringing_index"]), 0.35 + 1e-12)

            replay_cands = [
                {
                    "name": n,
                    "edge_ringing_index": case["arms"][n]["edge_ringing_index"],
                    "block_consistency_mse": case["arms"][n]["block_consistency_mse_blind"],
                    "ediffiqa_t": case["arms"][n]["ediffiqa_t"],
                }
                for n in sel_pool_names
                if n in case["arms"]
            ]
            replayed = bench.select_constrained_multi_objective(
                replay_cands,
                baseline_block_mse=base_bmse_blind,
                ringing_cap=bench.RINGING_CAP,
            )
            self.assertEqual(
                replayed["name"],
                sel["selected_arm"],
                f"Blind Arm 6 replay mismatch on {case['case_id']}",
            )

    def test_arm6_selector_strictly_blind_no_gt_leakage(self) -> None:
        src_path = REPO_ROOT / "scripts" / "benchmark_pixelation_ablation_v1.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        fn = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_process_single_case"
        )

        # 1. Verify sel_candidates uses ONLY block_consistency_mse_blind (never GT block_consistency_mse / obs_grid_true)
        sel_cand_assigns = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "sel_candidates" for t in node.targets)
        ]
        self.assertEqual(len(sel_cand_assigns), 1)
        sel_val = sel_cand_assigns[0].value
        sel_names = {n.id for n in ast.walk(sel_val) if isinstance(n, ast.Name)}
        self.assertNotIn("obs_grid_true", sel_names)
        self.assertNotIn("bc", sel_names)

        dict_nodes = [n for n in ast.walk(sel_val) if isinstance(n, ast.Dict)]
        self.assertEqual(len(dict_nodes), 1)
        bmse_val_node = None
        for k_node, v_node in zip(dict_nodes[0].keys, dict_nodes[0].values):
            if isinstance(k_node, ast.Constant) and k_node.value == "block_consistency_mse":
                bmse_val_node = v_node
        self.assertIsNotNone(bmse_val_node, "sel_candidates dict missing block_consistency_mse key")
        bmse_consts = {n.value for n in ast.walk(bmse_val_node) if isinstance(n, ast.Constant)}
        self.assertIn("block_consistency_mse_blind", bmse_consts)
        self.assertNotIn("block_consistency_mse", bmse_consts)

        # 2. Verify select_constrained_multi_objective call uses baseline_block_mse from block_consistency_mse_blind
        sel_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "select_constrained_multi_objective"
        ]
        self.assertEqual(len(sel_calls), 1)
        sel_call = sel_calls[0]
        call_names = {n.id for n in ast.walk(sel_call) if isinstance(n, ast.Name)}
        self.assertNotIn("obs_grid_true", call_names)
        base_kw = next((kw for kw in sel_call.keywords if kw.arg == "baseline_block_mse"), None)
        self.assertIsNotNone(base_kw, "select_constrained_multi_objective missing baseline_block_mse kwarg")
        base_consts = {n.value for n in ast.walk(base_kw.value) if isinstance(n, ast.Constant)}
        self.assertIn("block_consistency_mse_blind", base_consts)
        self.assertNotIn("block_consistency_mse", base_consts)

        # 3. Verify bc_blind computes consistency strictly with ddnm_grid, never obs_grid_true
        bc_blind_assigns = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "bc_blind" for t in node.targets)
        ]
        self.assertGreaterEqual(len(bc_blind_assigns), 1)
        for assign in bc_blind_assigns:
            names = {n.id for n in ast.walk(assign.value) if isinstance(n, ast.Name)}
            self.assertNotIn("obs_grid_true", names)

    def test_receipt_ddnm_monotonicity_and_arm6_cumulative_latency(self) -> None:
        receipt_path = bench.OUTPUT_DIR / "ablation_receipt.json"
        self.assertTrue(receipt_path.is_file(), f"Missing receipt: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

        # 1. Verify 0/400 non-monotonic DDNM chains across all 80 degraded cases (both true & blind grids)
        degraded_cases = [c for c in receipt["cases"] if c["kind"] != "clean"]
        self.assertEqual(len(degraded_cases), 80)
        ddnm_chains = (
            ("arm0_v038", "arm4a_ddnm_050", "arm4b_ddnm_075", "arm4c_ddnm_100"),
            ("arm1_bspline", "arm1_bspline_ddnm_050", "arm1_bspline_ddnm_075", "arm1_bspline_ddnm_100"),
            ("arm5a_bspline_wa_a060", "arm5a_bspline_wa_a060_ddnm_050", "arm5a_bspline_wa_a060_ddnm_075", "arm5a_bspline_wa_a060_ddnm_100"),
            ("arm5b_bspline_wb_a060", "arm5b_bspline_wb_a060_ddnm_050", "arm5b_bspline_wb_a060_ddnm_075", "arm5b_bspline_wb_a060_ddnm_100"),
            ("arm5c_bspline_wa_a040", "arm5c_bspline_wa_a040_ddnm_050", "arm5c_bspline_wa_a040_ddnm_075", "arm5c_bspline_wa_a040_ddnm_100"),
        )
        total_chains = 0
        non_mono_true = 0
        non_mono_blind = 0
        for case in degraded_cases:
            arms = case["arms"]
            for chain in ddnm_chains:
                total_chains += 1
                true_vals = [float(arms[k]["block_consistency_mse"]) for k in chain]
                blind_vals = [float(arms[k]["block_consistency_mse_blind"]) for k in chain]
                if not all(true_vals[i] > true_vals[i + 1] for i in range(3)):
                    non_mono_true += 1
                if not all(blind_vals[i] > blind_vals[i + 1] for i in range(3)):
                    non_mono_blind += 1
        self.assertEqual(total_chains, 400)
        self.assertEqual(non_mono_true, 0, f"Found {non_mono_true}/400 non-monotonic true-grid DDNM chains")
        self.assertEqual(non_mono_blind, 0, f"Found {non_mono_blind}/400 non-monotonic blind-grid DDNM chains")

        # 2. Verify honest cumulative selector pool latency & selector_pool_accounting metadata
        acct = receipt.get("selector_pool_accounting")
        self.assertIsInstance(acct, dict, "Missing selector_pool_accounting metadata in ablation_receipt.json")
        self.assertIn("block_consistency_mse_blind", str(acct.get("gating_metric", "")))
        self.assertTrue(str(acct.get("timing_note", "")).strip())
        sel_p50 = float(acct["arm6_selected_arm_total_ms_p50"])
        sel_p95 = float(acct["arm6_selected_arm_total_ms_p95"])
        self.assertGreater(sel_p50, 0.0)
        self.assertGreater(sel_p95, 0.0)
        arm6_agg = receipt["aggregates"]["All Degraded"]["arm6_auto_selector"]
        self.assertGreaterEqual(float(arm6_agg["total_ms_p50"]), sel_p50)
        self.assertGreaterEqual(float(arm6_agg["total_ms_p95"]), sel_p95)

        for case in degraded_cases:
            arm6 = case["arms"]["arm6_auto_selector"]
            for field in ("selected_arm_prep_ms", "selected_arm_v34_ms", "selected_arm_post_ms", "selected_arm_total_ms"):
                self.assertIn(field, arm6, f"Missing {field} on arm6_auto_selector in {case['case_id']}")
            self.assertGreaterEqual(float(arm6["total_ms"]), float(arm6["selected_arm_total_ms"]))
            self.assertGreaterEqual(float(arm6["prep_ms"]), float(arm6["selected_arm_prep_ms"]))
            self.assertGreaterEqual(float(arm6["v34_ms"]), float(arm6["selected_arm_v34_ms"]))
            self.assertGreaterEqual(float(arm6["post_ms"]), float(arm6["selected_arm_post_ms"]))

    def test_frozen_paths_git_diff_is_strictly_empty(self) -> None:
        cmd = [
            "git",
            "diff",
            "--",
            "integrated_app/implementation/",
            ":(exclude)integrated_app/implementation/runtime.py",
            "integrated_app/models/",
            "integrated_app/static/",
            "integrated_app/templates/",
            "download-site/",
            "checkpoints/",
            "dataset/",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"git diff failed: {proc.stderr}")
        self.assertEqual(proc.stdout.strip(), "", f"Frozen paths were modified:\n{proc.stdout[:500]}")

    def test_cohort_manifest_identities_exclusion_and_sha256_pins(self) -> None:
        manifest_path = bench.OUTPUT_DIR / "cohort_manifest.json"
        self.assertTrue(manifest_path.is_file(), f"Missing cohort manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        identities = manifest["identities"]
        cases = manifest["cases"]
        self.assertGreaterEqual(manifest["identity_count"], 8)
        self.assertGreaterEqual(len(identities), 8)
        self.assertEqual(len(identities), manifest["identity_count"])
        self.assertEqual(len({m["id"] for m in identities}), len(identities))
        self.assertEqual(len({m["source_sha256"] for m in identities}), len(identities))
        self.assertEqual(len({m["gt_rgb8_sha256"] for m in identities}), len(identities))
        self.assertEqual(manifest["clean_fp_count"], 0)
        self.assertEqual(manifest["final_exclusion_proof"]["forbidden_token_hits"], 0)

        # Zero FINAL forbidden tokens across all identities and cases
        for ident in identities:
            blob = " ".join(
                str(ident.get(k, "")) for k in ("id", "namespace", "source_path", "gt_png_path")
            ).lower()
            for tok in bench.FORBIDDEN_FINAL_TOKENS:
                self.assertNotIn(tok, blob, f"Forbidden token {tok!r} found in identity {ident['id']}")

            src_path = REPO_ROOT / ident["source_path"]
            gt_path = REPO_ROOT / ident["gt_png_path"]
            self.assertTrue(src_path.is_file(), f"Missing source file: {src_path}")
            self.assertTrue(gt_path.is_file(), f"Missing GT file: {gt_path}")
            self.assertEqual(bench.sha256_file(src_path), ident["source_sha256"])
            self.assertEqual(bench.sha256_file(gt_path), ident["gt_png_sha256"])

        self.assertEqual(len(cases), manifest["case_count"])
        for case in cases:
            blob = " ".join(
                str(case.get(k, "")) for k in ("case_id", "identity_id", "gt_path", "input_path")
            ).lower()
            for tok in bench.FORBIDDEN_FINAL_TOKENS:
                self.assertNotIn(tok, blob, f"Forbidden token {tok!r} found in case {case['case_id']}")

            gt_path = REPO_ROOT / case["gt_path"]
            inp_path = REPO_ROOT / case["input_path"]
            self.assertTrue(gt_path.is_file(), f"Missing case GT file: {gt_path}")
            self.assertTrue(inp_path.is_file(), f"Missing case input file: {inp_path}")
            self.assertEqual(bench.sha256_file(gt_path), case["gt_sha256"])
            self.assertEqual(bench.sha256_file(inp_path), case["input_sha256"])


if __name__ == "__main__":
    unittest.main()
