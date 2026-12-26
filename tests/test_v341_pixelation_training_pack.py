"""Fail-closed CPU regression tests for the V3.4.1 Pixelation-Aware Preconditioner Training Pack.

Verifies:
1. `degradations_v3`: legacy 12-regime parity, bit-exact determinism, opt-in pixelation regimes
   (`pixelation_mosaic_bspline`, `compound_jpeg_mosaic_bspline`), and 100-seed RNG fuzz safety.
2. `datasets_v3` & `ZeroLeakageSplitGuard`: bit-exact legacy `StratifiedRoleBatchSampler`, balanced
   pixelation inclusion without starvation, fail-closed leakage rejection, and forbidden CCTV token filtering.
3. `losses_v3` & `train_v3`: `V34Stage2Loss` zero-by-default & pixelation-masked behavior, CLI flag parsing,
   and 1-step CPU forward+backward+step smoke test proving finite non-zero gradients ONLY on the 344 `v3`
   preconditioner params while all 515 frozen `codeformer` (`model.base`) params remain bit-exact unchanged.
4. `scripts/gate_v341_candidate.py` & `scripts/launch_v341_pixelation_l4.sh`: fail-closed promotion gate
   approval/rejection matrix, `.npz` schema validation, and LF launcher script invariants.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.codeformer_restoration_v3 import degradations_v3 as deg_mod
from research.codeformer_restoration_v3.architecture_v3 import (
    CodeFormerV3Restorer,
    v3_shapes,
)
from research.codeformer_restoration_v3.datasets_v3 import (
    FORBIDDEN_TRAIN_PATH_TOKENS,
    PIXELATION_REGIMES as DS_PIXELATION_REGIMES,
    REGIMES_12,
    REGIME_GROUPS,
    StratifiedRoleBatchSampler,
    V3RestorationDataset,
    ZeroLeakageSplitGuard,
    make_stratified_dataloader,
)
from research.codeformer_restoration_v3.losses_v3 import V34Stage2Loss
from research.codeformer_restoration_v3 import train_v3
from scripts.gate_v341_candidate import (
    DEFAULT_GATE_THRESHOLDS,
    _extract_pixelation_receipt_metrics,
    evaluate_promotion_gate,
    parse_args as parse_gate_args,
    validate_v34_npz_file,
)


def _make_synthetic_face_u8(size: int = 512, seed_offset: int = 0) -> np.ndarray:
    """Create a deterministic, high-contrast synthetic RGB face-like image (uint8 HxWx3)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    yn = (yy / max(size - 1, 1)) * 2.0 - 1.0
    xn = (xx / max(size - 1, 1)) * 2.0 - 1.0

    # Background + oval face skin tone + distinct eye/nose/mouth high-frequency features
    r = 0.25 + 0.15 * np.sin((xn + 0.1 * seed_offset) * 3.1) + 0.08 * yn
    g = 0.22 + 0.12 * np.cos((yn - 0.1 * seed_offset) * 2.7) + 0.06 * xn
    b = 0.28 + 0.10 * np.sin((xn - yn) * 4.0)

    face_mask = ((xn / 0.58) ** 2 + (yn / 0.72) ** 2) <= 1.0
    r = np.where(face_mask, 0.78 - 0.12 * xn * xn - 0.08 * yn, r)
    g = np.where(face_mask, 0.62 - 0.10 * xn * xn - 0.06 * yn, g)
    b = np.where(face_mask, 0.52 - 0.08 * xn * xn - 0.05 * yn, b)

    # Eyes (dark pupils + bright speculars)
    for ex in (-0.24, 0.24):
        eye = ((xn - ex) / 0.09) ** 2 + ((yn + 0.08) / 0.05) ** 2 <= 1.0
        r = np.where(eye, 0.12, r)
        g = np.where(eye, 0.10, g)
        b = np.where(eye, 0.10, b)
        spec = ((xn - (ex - 0.02)) ** 2 + (yn + 0.09) ** 2) <= 0.018 ** 2
        r = np.where(spec, 0.96, r)
        g = np.where(spec, 0.96, g)
        b = np.where(spec, 0.96, b)

    # Mouth + fine striped collar texture to exercise ringing/block consistency
    mouth = ((xn / 0.20) ** 2 + ((yn - 0.36) / 0.05) ** 2) <= 1.0
    r = np.where(mouth, 0.72, r)
    g = np.where(mouth, 0.24, g)
    b = np.where(mouth, 0.26, b)

    stripes = (np.sin(xn * 28.0) * np.cos(yn * 28.0)) * 0.06
    img = np.stack([r + stripes, g + stripes * 0.8, b + stripes * 0.6], axis=-1)
    return np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8)


def _write_clean_synthetic_manifests(manifests_dir: Path) -> None:
    """Populate a complete minimal set of clean zero-leakage manifests in `manifests_dir`."""
    manifests_dir.mkdir(parents=True, exist_ok=True)
    split_doc = {
        "train": [f"images1024/{i:05d}.png" for i in range(1, 9)],  # ffhq_00001..ffhq_00008
        "validation": [f"images1024/{i:05d}.png" for i in range(101, 105)],  # ffhq_00101..ffhq_00104
    }
    (manifests_dir / "split.json").write_text(json.dumps(split_doc), encoding="utf-8")

    # protocol validation claims ffhq_00007
    proto_doc = {
        "references": [
            {"id": "va_ffhq_00007", "source_file": "ffhq_00007.png", "role": "validation"},
            {"id": "tr_ffhq_00001", "source_file": "ffhq_00001.png", "role": "train"},
        ]
    }
    (manifests_dir / "cctv_dgp_vm_bundle_protocol.json").write_text(json.dumps(proto_doc), encoding="utf-8")

    # monitor_v2 claims ffhq_00008
    v2_doc = {"monitor_reference_order": ["ffhq_00008"]}
    (manifests_dir / "v2_data_manifest.json").write_text(json.dumps(v2_doc), encoding="utf-8")

    # evaluation_bundle_v1 claims ffhq_00006
    ev1_doc = {"cases": [{"id": "case_v1_0", "original_id": "ffhq_00006"}]}
    (manifests_dir / "evaluation_bundle_v1.json").write_text(json.dumps(ev1_doc), encoding="utf-8")

    qmul_dir = manifests_dir / "cctv_native_development_v2"
    qmul_dir.mkdir(parents=True, exist_ok=True)
    qmul_doc = {
        "cases": [
            {"global_person_id": "P_DEV_01", "role": "development"},
            {"global_person_id": "P_FIN_01", "role": "reserved_evaluation"},
        ]
    }
    (qmul_dir / "frozen_subset.json").write_text(json.dumps(qmul_doc), encoding="utf-8")

    choke_dir = manifests_dir / "cctv_chokepoint_native_development_v1"
    choke_dir.mkdir(parents=True, exist_ok=True)
    choke_doc = {
        "cases": [
            {"source_person_id": "C_DEV_01", "role": "development"},
            {"source_person_id": "C_FIN_01", "role": "reserved_evaluation"},
        ]
    }
    (choke_dir / "frozen_subset.json").write_text(json.dumps(choke_doc), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. degradations_v3 Determinism & Backward Compatibility
# ---------------------------------------------------------------------------


class TestDegradationsV3Pixelation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gt_512 = _make_synthetic_face_u8(512, seed_offset=0)

    def test_legacy_regimes_and_weights_unchanged(self) -> None:
        expected_12 = (
            "clear",
            "global_defocus_blur",
            "directional_motion_blur",
            "local_partial_blur",
            "compound_cctv_codec",
            "severe_lr_survface",
            "lowlight_sensor_noise",
            "joint_lowlight_blur_codec",
            "daylight_sensor_noise",
            "h264_macroblock_interlace",
            "haze_colorcast_glare",
            "mild_transition",
        )
        self.assertEqual(len(deg_mod.REGIMES), 12)
        self.assertEqual(deg_mod.REGIMES, expected_12)
        self.assertEqual(set(deg_mod.REGIME_WEIGHTS.keys()), set(expected_12))
        self.assertAlmostEqual(sum(deg_mod.REGIME_WEIGHTS.values()), 1.0, places=9)
        self.assertEqual(
            deg_mod.PIXELATION_REGIMES,
            ("pixelation_mosaic_bspline", "compound_jpeg_mosaic_bspline"),
        )
        self.assertEqual(deg_mod.REGIMES_WITH_PIXELATION, expected_12 + deg_mod.PIXELATION_REGIMES)
        for pix_r in deg_mod.PIXELATION_REGIMES:
            self.assertNotIn(pix_r, deg_mod.REGIMES)
            self.assertNotIn(pix_r, deg_mod.REGIME_WEIGHTS)

    def test_default_generate_cctv_pair_deterministic_and_excludes_pixelation(self) -> None:
        sampled_default = set()
        for seed in range(100, 140):
            out1 = deg_mod.generate_cctv_pair(
                self.gt_512,
                seed=seed,
                apply_geometry=False,
                calibration="v34",
            )
            out2 = deg_mod.generate_cctv_pair(
                self.gt_512,
                seed=seed,
                apply_geometry=False,
                calibration="v34",
                include_pixelation_regimes=False,
            )
            for idx in range(4):
                self.assertTrue(np.array_equal(out1[idx], out2[idx]), f"Mismatch at output {idx}, seed={seed}")
            t1, t2 = out1[4], out2[4]
            self.assertEqual(t1["regime"], t2["regime"])
            self.assertNotIn(t1["regime"], deg_mod.PIXELATION_REGIMES)
            self.assertFalse(t1["is_pixelation_regime"])
            self.assertEqual(t1["pixelation_period_px"], 0.0)
            self.assertFalse(t1["bspline_precond_applied"])
            sampled_default.add(t1["regime"])

        self.assertTrue(sampled_default.issubset(set(deg_mod.REGIMES)))

        # Opt-in include_pixelation_regimes=True actually samples PIXELATION_REGIMES
        pix_hits = 0
        for seed in range(200, 280):
            _, _, _, _, tgt = deg_mod.generate_cctv_pair(
                self.gt_512,
                seed=seed,
                apply_geometry=False,
                calibration="v34",
                include_pixelation_regimes=True,
                apply_bspline_precond=False,
            )
            if tgt["regime"] in deg_mod.PIXELATION_REGIMES:
                pix_hits += 1
        self.assertGreater(pix_hits, 0, "include_pixelation_regimes=True never sampled a pixelation regime in 80 seeds")

    def test_pixelation_regimes_bit_exact_determinism_and_metadata(self) -> None:
        period_bounds = {
            "pixelation_mosaic_bspline": (3.0, 16.0),
            "compound_jpeg_mosaic_bspline": (4.0, 12.0),
        }
        for regime, (p_lo, p_hi) in period_bounds.items():
            for apply_geom in (False, True):
                for use_bspline in (True, False):
                    seed = 7001 + (17 if regime == "compound_jpeg_mosaic_bspline" else 0) + (3 if apply_geom else 0)
                    a = deg_mod.generate_cctv_pair(
                        self.gt_512,
                        regime=regime,
                        seed=seed,
                        apply_geometry=apply_geom,
                        calibration="v34",
                        apply_bspline_precond=use_bspline,
                    )
                    b = deg_mod.generate_cctv_pair(
                        self.gt_512,
                        regime=regime,
                        seed=seed,
                        apply_geometry=apply_geom,
                        calibration="v34",
                        apply_bspline_precond=use_bspline,
                    )
                    inp_a, gt256_a, gt512_a, obs_a, tgt_a = a
                    inp_b, gt256_b, gt512_b, obs_b, tgt_b = b

                    self.assertTrue(np.array_equal(inp_a, inp_b))
                    self.assertTrue(np.array_equal(gt256_a, gt256_b))
                    self.assertTrue(np.array_equal(gt512_a, gt512_b))
                    self.assertTrue(np.array_equal(obs_a, obs_b))
                    self.assertTrue(np.array_equal(tgt_a["x_struct_clean_256"], tgt_b["x_struct_clean_256"]))
                    self.assertTrue(np.array_equal(tgt_a["x_photo_tgt_256"], tgt_b["x_photo_tgt_256"]))

                    self.assertEqual(inp_a.shape, (256, 256, 3))
                    self.assertEqual(gt256_a.shape, (256, 256, 3))
                    self.assertEqual(gt512_a.shape, (512, 512, 3))
                    self.assertEqual(obs_a.shape, (256, 256))
                    self.assertEqual(inp_a.dtype, np.uint8)
                    self.assertEqual(gt256_a.dtype, np.uint8)
                    self.assertEqual(gt512_a.dtype, np.uint8)
                    self.assertEqual(obs_a.dtype, np.bool_)
                    self.assertTrue(np.isfinite(inp_a.astype(np.float32)).all())
                    self.assertTrue(np.isfinite(gt512_a.astype(np.float32)).all())

                    self.assertEqual(tgt_a["regime"], regime)
                    self.assertTrue(tgt_a["is_nn_pixelated"])
                    self.assertTrue(tgt_a["is_pixelation_regime"])
                    self.assertFalse(tgt_a["is_clear"])
                    self.assertEqual(tgt_a["bspline_precond_applied"], use_bspline)

                    per = float(tgt_a["pixelation_period_px"])
                    self.assertTrue(math.isfinite(per))
                    self.assertGreaterEqual(per, p_lo)
                    self.assertLessEqual(per, p_hi)
                    self.assertGreaterEqual(float(tgt_a["pixelation_phi_x"]), 0.0)
                    self.assertLess(float(tgt_a["pixelation_phi_x"]), per)
                    self.assertGreaterEqual(float(tgt_a["pixelation_phi_y"]), 0.0)
                    self.assertLess(float(tgt_a["pixelation_phi_y"]), per)

    def test_pixelation_multi_seed_rng_fuzz_100_seeds(self) -> None:
        bspline_seen = {True: 0, False: 0}
        period_bounds = {
            "pixelation_mosaic_bspline": (3.0, 16.0),
            "compound_jpeg_mosaic_bspline": (4.0, 12.0),
        }
        # 100 seeds across both regimes (50 each) at 256x256 + 6 geometry-warped 512x512 checks
        for i in range(100):
            regime = deg_mod.PIXELATION_REGIMES[i % 2]
            p_lo, p_hi = period_bounds[regime]
            inp_256, gt_256, gt_512, obs, tgt = deg_mod.generate_cctv_pair(
                self.gt_512,
                regime=regime,
                seed=50000 + i,
                apply_geometry=False,
                calibration="v34",
            )
            self.assertEqual(inp_256.shape, (256, 256, 3))
            self.assertEqual(gt_256.shape, (256, 256, 3))
            self.assertEqual(gt_512.shape, (512, 512, 3))
            self.assertEqual(inp_256.dtype, np.uint8)
            self.assertTrue(obs.all())
            self.assertTrue(tgt["is_nn_pixelated"])
            self.assertTrue(tgt["is_pixelation_regime"])
            per = float(tgt["pixelation_period_px"])
            self.assertTrue(math.isfinite(per) and p_lo <= per <= p_hi)
            for k in ("exposure", "blur", "noise", "codec_lr", "grid", "severity", "sufficiency"):
                self.assertTrue(math.isfinite(float(tgt[k])), f"Non-finite {k} on seed {50000 + i}")
            bspline_seen[bool(tgt["bspline_precond_applied"])] += 1

        self.assertGreater(bspline_seen[True], 0)
        self.assertGreater(bspline_seen[False], 0)

        for i in range(6):
            regime = deg_mod.PIXELATION_REGIMES[i % 2]
            p_lo, p_hi = period_bounds[regime]
            inp_256, gt_256, gt_512, obs, tgt = deg_mod.generate_cctv_pair(
                self.gt_512,
                regime=regime,
                seed=60000 + i,
                apply_geometry=True,
                calibration="v34",
            )
            self.assertEqual(inp_256.shape, (256, 256, 3))
            self.assertEqual(gt_512.shape, (512, 512, 3))
            self.assertEqual(obs.shape, (256, 256))
            self.assertTrue(tgt["geometry_applied"])
            self.assertTrue(tgt["is_pixelation_regime"])
            self.assertTrue(p_lo <= float(tgt["pixelation_period_px"]) <= p_hi)


# ---------------------------------------------------------------------------
# 2. datasets_v3 & ZeroLeakageSplitGuard Enforcement
# ---------------------------------------------------------------------------


class TestDatasetsV3AndZeroLeakageGuard(unittest.TestCase):
    def test_stratified_sampler_legacy_parity_and_pixelation_balance(self) -> None:
        self.assertEqual(DS_PIXELATION_REGIMES, deg_mod.PIXELATION_REGIMES)

        # Bit-exact parity for include_pixelation_regimes=False across calibrations and epochs
        for cal in ("v30", "v34"):
            s_default = StratifiedRoleBatchSampler(num_samples=640, batch_size=16, seed=42, calibration=cal)
            s_explicit = StratifiedRoleBatchSampler(
                num_samples=640,
                batch_size=16,
                seed=42,
                calibration=cal,
                include_pixelation_regimes=False,
            )
            for ep in (0, 1):
                s_default.set_epoch(ep)
                s_explicit.set_epoch(ep)
                b_def = list(s_default)
                b_exp = list(s_explicit)
                self.assertEqual(b_def, b_exp)
                for batch in b_def:
                    for _, reg in batch:
                        self.assertNotIn(reg, DS_PIXELATION_REGIMES)

        # Opt-in include_pixelation_regimes=True balances pixelation alongside all 12 legacy regimes
        s_pix = StratifiedRoleBatchSampler(
            num_samples=1600,
            batch_size=16,
            seed=42,
            calibration="v34",
            include_pixelation_regimes=True,
        )
        counts: Dict[str, int] = {}
        lowlight_set = set(REGIME_GROUPS["lowlight_joint"])
        for batch in s_pix:
            self.assertEqual(len(batch), 16)
            regs = [r for _, r in batch]
            n_clear = sum(1 for r in regs if r == "clear")
            n_low = sum(1 for r in regs if r in lowlight_set)
            n_norm = 16 - n_clear - n_low
            self.assertEqual(n_clear, s_pix.n_clear)
            self.assertEqual(n_low, s_pix.n_lowlight)
            self.assertEqual(n_norm, s_pix.n_normal)
            for r in regs:
                counts[r] = counts.get(r, 0) + 1

        # Both pixelation regimes sampled and balanced; none of the 12 legacy regimes starved
        for pix_r in DS_PIXELATION_REGIMES:
            self.assertGreater(counts.get(pix_r, 0), 40, f"Pixelation regime {pix_r} under-sampled: {counts}")
        for leg_r in REGIMES_12:
            self.assertGreater(counts.get(leg_r, 0), 15, f"Legacy regime {leg_r} starved: {counts}")

    def test_zero_leakage_split_guard_and_dataset_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "manifests"
            _write_clean_synthetic_manifests(mdir)

            guard = ZeroLeakageSplitGuard(workspace_root=root, manifests_dir=mdir, strict_files=True)
            self.assertEqual(
                guard.allowed_train_ids,
                {"ffhq_00001", "ffhq_00002", "ffhq_00003", "ffhq_00004", "ffhq_00005"},
            )
            self.assertIn("ffhq_00101", guard.val_ids)
            self.assertIn("ffhq_00008", guard.monitor_v2_ids)
            self.assertIn("ffhq_00007", guard.protocol_val_ids)
            self.assertIn("ffhq_00006", guard.v1_guard_ids)
            self.assertIn("QMUL-SurvFace/global/P_FIN_01", guard.reserved_final_cctv_ids)
            self.assertIn("ChokePoint/P1/C_FIN_01", guard.reserved_final_cctv_ids)

            # Build image directory containing allowed train IDs + leaked VAL/monitor/guard + forbidden tokens
            img_dir = root / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            base_im = Image.fromarray(_make_synthetic_face_u8(64))

            for idx in (1, 2, 3, 4, 5, 6, 7, 8, 101, 102):
                base_im.save(img_dir / f"ffhq_{idx:05d}.png")
            for tok_idx, tok in enumerate(FORBIDDEN_TRAIN_PATH_TOKENS):
                sub = img_dir / tok
                sub.mkdir(parents=True, exist_ok=True)
                base_im.save(sub / f"extra_{tok_idx:03d}.png")

            ds = V3RestorationDataset(
                data_dir=img_dir,
                split_guard=guard,
                split="train",
                prepare_crop_prob=0.0,
                seed=123,
                calibration="v34",
                include_pixelation_regimes=True,
            )
            self.assertEqual(
                set(ds.sample_ids),
                {"ffhq_00001", "ffhq_00002", "ffhq_00003", "ffhq_00004", "ffhq_00005"},
            )

            # Verify returned fields for pixelation vs clear items
            pix_item = ds[(0, "pixelation_mosaic_bspline")]
            self.assertTrue(bool(pix_item["is_pixelation_regime"].item()))
            self.assertTrue(bool(pix_item["is_nn_pixelated"].item()))
            self.assertEqual(pix_item["pixelation_period_px"].dtype, torch.float32)
            per_val = float(pix_item["pixelation_period_px"].item())
            self.assertGreaterEqual(per_val, 3.0)
            self.assertLessEqual(per_val, 16.0)

            clr_item = ds[(0, "clear")]
            self.assertFalse(bool(clr_item["is_pixelation_regime"].item()))
            self.assertEqual(float(clr_item["pixelation_period_px"].item()), 0.0)

            # DataLoader collation check with num_workers=0
            loader, sampler = make_stratified_dataloader(
                ds,
                batch_size=4,
                num_workers=0,
                pin_memory=False,
                persistent_workers=False,
                seed=7,
                drop_last=True,
                calibration="v34",
                include_pixelation_regimes=True,
            )
            self.assertTrue(sampler.include_pixelation_regimes)
            batch = next(iter(loader))
            self.assertEqual(batch["x_in_256"].shape, (4, 3, 256, 256))
            self.assertEqual(batch["is_pixelation_regime"].dtype, torch.bool)
            self.assertEqual(batch["is_pixelation_regime"].shape, (4,))
            self.assertEqual(batch["pixelation_period_px"].dtype, torch.float32)
            self.assertEqual(batch["pixelation_period_px"].shape, (4,))

    def test_zero_leakage_split_guard_fail_closed_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "manifests"
            _write_clean_synthetic_manifests(mdir)

            guard = ZeroLeakageSplitGuard(workspace_root=root, manifests_dir=mdir, strict_files=True)

            # 1. Forbidden CCTV tokens always rejected by is_train_allowed
            for tok in ("chokepoint", "survface", "qmul", "reserved_evaluation", "final_holdout"):
                self.assertFalse(guard.is_train_allowed("sample_99999", f"data/{tok}/face.png"))
                self.assertFalse(guard.is_train_allowed(f"{tok}_face_001"))

            # 2. assert_zero_leakage rejects every leakage class fail-closed
            leaked_cases = [
                (["ffhq_00001", "ffhq_00101"], None),  # split validation leak
                (["ffhq_00001", "ffhq_00008"], None),  # monitor_v2 leak
                (["ffhq_00001", "ffhq_00007"], None),  # protocol validation leak
                (["ffhq_00001", "ffhq_00006"], None),  # v1 guard leak
                (["QMUL-SurvFace/global/P_DEV_01"], None),  # native CCTV dev leak
                (["QMUL-SurvFace/global/P_FIN_01"], None),  # reserved FINAL QMUL leak
                (["ChokePoint/P1/C_FIN_01"], None),  # reserved FINAL ChokePoint leak
                (["ffhq_00001"], ["ffhq_00001"]),  # TRAIN vs DEV-Syn overlap
                (["ffhq_00001"], ["ffhq_00008"]),  # DEV-Syn vs monitor_v2 overlap
                (["ffhq_00001"], ["ChokePoint/P1/C_FIN_01"]),  # DEV-Syn vs FINAL overlap
            ]
            for tr_ids, ds_ids in leaked_cases:
                with self.assertRaises(AssertionError, msg=f"Failed to reject leak train={tr_ids} dev={ds_ids}"):
                    guard.assert_zero_leakage(tr_ids, dev_syn_ids=ds_ids)

            # 3. Overlapping train/val ID in split.json rejected at construction
            bad_split_dir = root / "manifests_bad_split"
            _write_clean_synthetic_manifests(bad_split_dir)
            bad_split = {
                "train": ["images1024/00001.png", "images1024/00101.png"],
                "validation": ["images1024/00101.png"],
            }
            (bad_split_dir / "split.json").write_text(json.dumps(bad_split), encoding="utf-8")
            with self.assertRaises(AssertionError):
                ZeroLeakageSplitGuard(workspace_root=root, manifests_dir=bad_split_dir, strict_files=True)

            # 4. Overlapping DEV/FINAL CCTV ID in QMUL frozen_subset.json rejected at construction
            bad_cctv_dir = root / "manifests_bad_cctv"
            _write_clean_synthetic_manifests(bad_cctv_dir)
            bad_qmul = {
                "cases": [
                    {"global_person_id": "P_OVERLAP", "role": "development"},
                    {"global_person_id": "P_OVERLAP", "role": "reserved_evaluation"},
                ]
            }
            (bad_cctv_dir / "cctv_native_development_v2/frozen_subset.json").write_text(
                json.dumps(bad_qmul), encoding="utf-8"
            )
            with self.assertRaises(AssertionError):
                ZeroLeakageSplitGuard(workspace_root=root, manifests_dir=bad_cctv_dir, strict_files=True)

            # 5. Missing required manifest with strict_files=True fails closed (isolated root without fallback manifests/)
            missing_root = root / "isolated_missing_root"
            missing_dir = missing_root / "manifests_missing"
            _write_clean_synthetic_manifests(missing_dir)
            (missing_dir / "split.json").unlink()
            with self.assertRaises(FileNotFoundError):
                ZeroLeakageSplitGuard(workspace_root=missing_root, manifests_dir=missing_dir, strict_files=True)


# ---------------------------------------------------------------------------
# 3. losses_v3 & 1-Step CPU Smoke Forward+Backward Pass of train_v3.py
# ---------------------------------------------------------------------------


class TestLossesV3AndTrainV341Smoke(unittest.TestCase):
    @staticmethod
    def _make_synthetic_loss_inputs(batch_size: int = 2) -> Dict[str, Any]:
        torch.manual_seed(1234)
        gt = torch.full((batch_size, 3, 256, 256), 0.5, dtype=torch.float32)
        # Add smooth structure to gt, and stronger block offset + checkerboard overshoot to y_256
        yy = torch.linspace(0.0, 1.0, 256).view(1, 1, 256, 1)
        xx = torch.linspace(0.0, 1.0, 256).view(1, 1, 1, 256)
        gt = (0.35 + 0.30 * yy + 0.20 * xx).expand(batch_size, 3, 256, 256).clone()

        checker = ((torch.arange(256).view(1, 1, 256, 1) + torch.arange(256).view(1, 1, 1, 256)) % 2).float()
        y_base = (gt + 0.08 + 0.12 * (checker - 0.5)).clamp(0.0, 1.0)
        y_256 = y_base.clone().detach().requires_grad_(True)
        x_pad = gt.clone()
        x_photo = (gt + 0.01).clamp(0.0, 1.0).requires_grad_(True)
        x_pre = (gt + 0.02).clamp(0.0, 1.0).requires_grad_(True)
        g_photo = torch.full((batch_size,), 0.2, dtype=torch.float32, requires_grad=True)
        g_pre = torch.full((batch_size,), 0.8, dtype=torch.float32, requires_grad=True)
        p_clean = torch.full((batch_size,), 0.1, dtype=torch.float32, requires_grad=True)
        w_pred = torch.full((batch_size,), 0.75, dtype=torch.float32, requires_grad=True)
        obs = torch.ones((batch_size, 1, 256, 256), dtype=torch.float32)
        deg_targets = torch.tensor([[0.0, 0.3, 0.0, 0.7]] * batch_size, dtype=torch.float32)
        is_clear = torch.zeros((batch_size,), dtype=torch.bool)
        return {
            "outputs": {
                "y_256": y_256,
                "x_pad_256": x_pad,
                "x_photo_256": x_photo,
                "x_pre_256": x_pre,
                "g_photo": g_photo,
                "g_pre": g_pre,
                "p_clean": p_clean,
                "w_pred": w_pred,
            },
            "gt_256": gt,
            "obs": obs,
            "deg_targets": deg_targets,
            "is_clear": is_clear,
        }

    def test_v34_stage2_loss_pixelation_terms_and_masking(self) -> None:
        # (a) w_block_cons=0.0, w_anti_ring=0.0 -> exact 0.0 even on pixelation batch
        d0 = self._make_synthetic_loss_inputs(2)
        loss_off = V34Stage2Loss(w_block_cons=0.0, w_anti_ring=0.0)
        tot_off, m_off = loss_off(
            outputs=d0["outputs"],
            gt_256=d0["gt_256"],
            x_struct_clean=d0["gt_256"],
            observed_mask=d0["obs"],
            is_clear=d0["is_clear"],
            deg_targets=d0["deg_targets"],
            regimes=["pixelation_mosaic_bspline", "compound_jpeg_mosaic_bspline"],
            is_nn_pixelated=torch.tensor([True, True]),
            pixelation_periods=torch.tensor([8.0, 6.0]),
            is_pixelation_regime=torch.tensor([True, True]),
        )
        self.assertTrue(math.isfinite(float(tot_off.item())))
        self.assertEqual(m_off["l_block_cons"], 0.0)
        self.assertEqual(m_off["l_anti_ring"], 0.0)

        # (b) w_block_cons=0.25, w_anti_ring=0.15 on NON-pixelation batch -> exact 0.0
        d1 = self._make_synthetic_loss_inputs(2)
        loss_on = V34Stage2Loss(w_block_cons=0.25, w_anti_ring=0.15)
        tot_nonpix, m_nonpix = loss_on(
            outputs=d1["outputs"],
            gt_256=d1["gt_256"],
            x_struct_clean=d1["gt_256"],
            observed_mask=d1["obs"],
            is_clear=d1["is_clear"],
            deg_targets=d1["deg_targets"],
            regimes=["global_defocus_blur", "lowlight_sensor_noise"],
            is_nn_pixelated=torch.tensor([False, False]),
            pixelation_periods=torch.tensor([0.0, 0.0]),
            is_pixelation_regime=torch.tensor([False, False]),
        )
        self.assertEqual(m_nonpix["l_block_cons"], 0.0)
        self.assertEqual(m_nonpix["l_anti_ring"], 0.0)
        self.assertTrue(math.isfinite(float(tot_nonpix.item())))

        # (c) w_block_cons=0.25, w_anti_ring=0.15 on pixelation batch -> strictly finite > 0.0 + finite grads
        d2 = self._make_synthetic_loss_inputs(2)
        tot_pix, m_pix = loss_on(
            outputs=d2["outputs"],
            gt_256=d2["gt_256"],
            x_struct_clean=d2["gt_256"],
            observed_mask=d2["obs"],
            is_clear=d2["is_clear"],
            deg_targets=d2["deg_targets"],
            regimes=["pixelation_mosaic_bspline", "compound_jpeg_mosaic_bspline"],
            is_nn_pixelated=torch.tensor([True, True]),
            pixelation_periods=torch.tensor([8.0, 5.0]),
            is_pixelation_regime=torch.tensor([True, True]),
        )
        self.assertTrue(math.isfinite(m_pix["l_block_cons"]) and m_pix["l_block_cons"] > 0.0)
        self.assertTrue(math.isfinite(m_pix["l_anti_ring"]) and m_pix["l_anti_ring"] > 0.0)
        expected_delta = 0.25 * m_pix["l_block_cons"] + 0.15 * m_pix["l_anti_ring"]
        self.assertAlmostEqual(float(tot_pix.item()) - float(tot_off.item()), expected_delta, places=5)
        tot_pix.backward()
        y_grad = d2["outputs"]["y_256"].grad
        self.assertIsNotNone(y_grad)
        self.assertTrue(torch.isfinite(y_grad).all())
        self.assertGreater(float(y_grad.norm().item()), 0.0)

        # (d) Sample-level masking check: isolated pixelation terms produce grad ONLY on pix sample
        d3 = self._make_synthetic_loss_inputs(2)
        loss_pix_only = V34Stage2Loss(
            w_lpips=0.0,
            w_vgg_gram=0.0,
            w_arcface=0.0,
            w_charb=0.0,
            w_chroma=0.0,
            w_struct_clean=0.0,
            w_code=0.0,
            w_id_lock=0.0,
            w_clean_bce=0.0,
            w_clear_l1=0.0,
            w_w_reg=0.0,
            w_block_cons=0.25,
            w_anti_ring=0.15,
        )
        tot_mixed, m_mixed = loss_pix_only(
            outputs=d3["outputs"],
            gt_256=d3["gt_256"],
            observed_mask=d3["obs"],
            regimes=["global_defocus_blur", "pixelation_mosaic_bspline"],
            is_nn_pixelated=torch.tensor([False, True]),
            pixelation_periods=torch.tensor([0.0, 8.0]),
            is_pixelation_regime=torch.tensor([False, True]),
        )
        self.assertGreater(m_mixed["l_block_cons"], 0.0)
        self.assertGreater(m_mixed["l_anti_ring"], 0.0)
        tot_mixed.backward()
        yg = d3["outputs"]["y_256"].grad
        self.assertIsNotNone(yg)
        self.assertEqual(float(yg[0].abs().max().item()), 0.0)
        self.assertGreater(float(yg[1].abs().max().item()), 0.0)

    def test_train_v3_cli_parse_args_v341_flags(self) -> None:
        args_default = train_v3.parse_args(["--stage", "2v4", "--out-dir", "tmp_v34_default"])
        self.assertFalse(args_default.include_pixelation_regimes)
        self.assertEqual(args_default.w_block_cons, 0.0)
        self.assertEqual(args_default.w_anti_ring, 0.0)

        args_v341 = train_v3.parse_args(
            [
                "--stage",
                "2v4",
                "--arch-variant",
                "v34",
                "--calibration",
                "v34",
                "--out-dir",
                "tmp_v341",
                "--include-pixelation-regimes",
                "--w-block-cons",
                "0.25",
                "--w-anti-ring",
                "0.15",
            ]
        )
        self.assertTrue(args_v341.include_pixelation_regimes)
        self.assertAlmostEqual(args_v341.w_block_cons, 0.25, places=9)
        self.assertAlmostEqual(args_v341.w_anti_ring, 0.15, places=9)

    def test_train_v3_1step_cpu_smoke_v341_frozen_base_and_v3_grads(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)

        # Parse realistic CLI args and wire them into a real 1-step CPU forward+backward+step
        cli_args = train_v3.parse_args(
            [
                "--stage",
                "2v4",
                "--arch-variant",
                "v34",
                "--calibration",
                "v34",
                "--out-dir",
                "tmp_smoke_unused",
                "--include-pixelation-regimes",
                "--w-block-cons",
                "0.25",
                "--w-anti-ring",
                "0.15",
                "--grad-checkpoint",
                "--no-lpips",
                "--no-arcface",
            ]
        )
        self.assertTrue(cli_args.include_pixelation_regimes)

        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "train_imgs"
            img_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(_make_synthetic_face_u8(512, seed_offset=1)).save(img_dir / "ffhq_00001.png")

            ds = V3RestorationDataset(
                data_dir=img_dir,
                split_guard=None,
                split="train",
                prepare_crop_prob=0.0,
                seed=42,
                calibration="v34",
                include_pixelation_regimes=cli_args.include_pixelation_regimes,
            )
            sample0 = ds[(0, "compound_jpeg_mosaic_bspline")]
            batch: Dict[str, Any] = {}
            for key in sample0:
                if isinstance(sample0[key], torch.Tensor):
                    batch[key] = sample0[key].unsqueeze(0)
                else:
                    batch[key] = [sample0[key]]

        device = torch.device("cpu")
        model = CodeFormerV3Restorer(
            codeformer_weights_path=None,
            grad_checkpoint=True,
            arch_variant="v34",
        ).to(device)
        train_v3.configure_stage_trainability(model, "2v4")

        # Verify exact module & parameter counts (344 v3 preconditioner, 515 frozen codeformer base)
        self.assertEqual(set(model.v3.keys()), {"deg_encoder", "photo_net", "pre_net"})
        v3_params = list(model.v3.named_parameters())
        base_params = list(model.base.named_parameters())
        self.assertEqual(len(v3_params), 344)
        self.assertEqual(len(base_params), 515)
        self.assertTrue(all(p.requires_grad for _, p in v3_params))
        self.assertTrue(all(not p.requires_grad for _, p in base_params))

        base_before = {name: p.detach().clone() for name, p in base_params}
        v3_before = {name: p.detach().clone() for name, p in v3_params}

        opt, sched = train_v3.build_optimizer_and_scheduler(
            model, "2v4", max_steps=10, lr_override=1e-3, warmup_steps=0
        )
        loss_fn = V34Stage2Loss(
            lpips_model=None,
            arcface_model=None,
            device=device,
            w_code=0.0,  # skip frozen teacher encoding in CPU unit test; full CodeFormer fwd+bwd still runs
            w_block_cons=cli_args.w_block_cons,
            w_anti_ring=cli_args.w_anti_ring,
        )

        model.train()
        opt.zero_grad(set_to_none=True)
        metrics = train_v3.train_step_stage2_v34(
            model,
            loss_fn,
            batch,
            device=device,
            bf16=False,
            grad_accum=1,
        )

        # Finite loss & active pixelation loss terms
        self.assertTrue(math.isfinite(metrics["loss_total"]))
        self.assertTrue(math.isfinite(metrics["l_block_cons"]) and metrics["l_block_cons"] > 0.0)
        self.assertTrue(math.isfinite(metrics["l_anti_ring"]) and metrics["l_anti_ring"] >= 0.0)

        # Gradients: finite & present on all 344 v3 params; strictly None on all 515 frozen base params
        v3_grad_count = 0
        per_mod_grad_norm = {"deg_encoder": 0.0, "photo_net": 0.0, "pre_net": 0.0}
        for name, p in v3_params:
            self.assertIsNotNone(p.grad, f"Missing gradient on v3 param {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite gradient on v3 param {name}")
            v3_grad_count += 1
            mod_name = name.split(".", 1)[0]
            per_mod_grad_norm[mod_name] += float(p.grad.detach().norm().item())
        self.assertEqual(v3_grad_count, 344)
        for mod_name, gnorm in per_mod_grad_norm.items():
            self.assertGreater(gnorm, 0.0, f"Zero gradient norm on v3 module {mod_name}")

        for name, p in base_params:
            self.assertFalse(p.requires_grad, f"Frozen base param became trainable: {name}")
            self.assertIsNone(p.grad, f"Frozen base param received gradient: {name}")

        torch.nn.utils.clip_grad_norm_([p for _, p in v3_params], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        # Bit-exact immutability of all 515 frozen codeformer base weights after optimizer.step()
        for name, p in base_params:
            self.assertTrue(
                torch.equal(base_before[name], p.detach()),
                f"Frozen base weight changed after optimizer.step(): {name}",
            )

        # Verify v3 weights actually updated across all 3 preconditioner submodules
        per_mod_delta = {"deg_encoder": 0.0, "photo_net": 0.0, "pre_net": 0.0}
        for name, p in v3_params:
            mod_name = name.split(".", 1)[0]
            delta = float((p.detach() - v3_before[name]).abs().max().item())
            per_mod_delta[mod_name] = max(per_mod_delta[mod_name], delta)
        for mod_name, max_delta in per_mod_delta.items():
            self.assertGreater(max_delta, 0.0, f"v3 module {mod_name} did not update after optimizer.step()")


# ---------------------------------------------------------------------------
# 4. gate_v341_candidate.py & launch_v341_pixelation_l4.sh Fail-Closed Checks
# ---------------------------------------------------------------------------


class TestGateV341AndLauncher(unittest.TestCase):
    @staticmethod
    def _make_passing_pair() -> tuple[Dict[str, Any], Dict[str, Any]]:
        baseline = {
            "pixelation": {
                "all_degraded": {"arcface_cos": 0.6540, "mae": 0.0448},
            },
            "dev_syn": {
                "psnr_db": 28.50,
                "ssim7": 0.8500,
                "arcface_cos": 0.8200,
                "fiqa": 0.7100,
            },
            "dev_native": {
                "arcface_cos": 0.6750,
                "fiqa": 0.6200,
                "psnr_db": 26.20,
                "ssim7": 0.8000,
            },
        }
        candidate = {
            "npz_schema": {
                "valid": True,
                "variant": "v34",
                "tensor_count": 344,
                "finite": True,
                "sha256": "0" * 64,
            },
            "clean_control": {"mae": 0.0, "fp_count": 0},
            "identity_flip": {"flips": 0, "total": 600},
            "pixelation": {
                "all_degraded": {"arcface_cos": 0.6710, "mae": 0.0412},
                "coarse_ringing": 0.3980,
                "compound_ssim7": 0.7520,
            },
            "dev_syn": {
                "psnr_db": 28.55,
                "ssim7": 0.8510,
                "arcface_cos": 0.8220,
                "fiqa": 0.7120,
            },
            "dev_native": {
                "arcface_cos": 0.6790,
                "fiqa": 0.6240,
                "psnr_db": 26.22,
                "ssim7": 0.8010,
                "central_laplacian": 0.090,
            },
        }
        return candidate, baseline

    def test_gate_approves_strictly_improving_candidate(self) -> None:
        cand, base = self._make_passing_pair()
        res = evaluate_promotion_gate(cand, base)
        self.assertTrue(res["approved"], f"Expected approval, got reasons: {res['reasons']}")
        self.assertEqual(res["reasons"], [])
        self.assertTrue(all(v["passed"] for v in res["checks"].values()))

    def test_gate_rejects_every_individual_regression(self) -> None:
        base_cand, base_ref = self._make_passing_pair()

        def _assert_rejected(mut_cand: Dict[str, Any], expected_check: str, label: str) -> None:
            res = evaluate_promotion_gate(mut_cand, base_ref)
            self.assertFalse(res["approved"], f"Gate failed to reject {label}")
            self.assertGreater(len(res["reasons"]), 0, f"Gate returned empty reasons for {label}")
            self.assertIn(expected_check, res["checks"], f"Missing check {expected_check} for {label}")
            self.assertFalse(res["checks"][expected_check]["passed"], f"Check {expected_check} passed on {label}")
            self.assertTrue(
                any(expected_check in r for r in res["reasons"]),
                f"Expected reason mentioning {expected_check} for {label}, got {res['reasons']}",
            )

        # (a) clean-control MAE > 0.00000 OR clean_fp_count > 0
        c = copy.deepcopy(base_cand)
        c["clean_control"]["mae"] = 1e-5
        _assert_rejected(c, "clean_control", "clean_control mae > 0")

        c = copy.deepcopy(base_cand)
        c["clean_control"]["fp_count"] = 1
        _assert_rejected(c, "clean_control", "clean_control fp_count > 0")

        # (b) identity flips > 0 OR insufficient pair count
        c = copy.deepcopy(base_cand)
        c["identity_flip"]["flips"] = 1
        _assert_rejected(c, "identity_flip_guardrail", "identity_flip flips > 0")

        c = copy.deepcopy(base_cand)
        c["identity_flip"]["total"] = 599
        _assert_rejected(c, "identity_flip_guardrail", "identity_flip total < 600")

        # (c) pixelation ArcFace tie/regression or MAE tie/regression
        c = copy.deepcopy(base_cand)
        c["pixelation"]["all_degraded"]["arcface_cos"] = base_ref["pixelation"]["all_degraded"]["arcface_cos"]
        _assert_rejected(c, "pixelation_all_degraded_arcface", "pixelation arcface tie")

        c = copy.deepcopy(base_cand)
        c["pixelation"]["all_degraded"]["arcface_cos"] = base_ref["pixelation"]["all_degraded"]["arcface_cos"] - 0.002
        _assert_rejected(c, "pixelation_all_degraded_arcface", "pixelation arcface regression")

        c = copy.deepcopy(base_cand)
        c["pixelation"]["all_degraded"]["mae"] = base_ref["pixelation"]["all_degraded"]["mae"]
        _assert_rejected(c, "pixelation_all_degraded_mae", "pixelation mae tie")

        c = copy.deepcopy(base_cand)
        c["pixelation"]["all_degraded"]["mae"] = base_ref["pixelation"]["all_degraded"]["mae"] + 0.001
        _assert_rejected(c, "pixelation_all_degraded_mae", "pixelation mae regression")

        # (d) Coarse P=12-16 ringing exceeding cap (0.4151)
        c = copy.deepcopy(base_cand)
        c["pixelation"]["coarse_ringing"] = DEFAULT_GATE_THRESHOLDS["coarse_ringing_max"] + 0.0001
        _assert_rejected(c, "pixelation_coarse_ringing", "coarse ringing > cap")

        # (e) Compound SSIM7 < 0.7430
        c = copy.deepcopy(base_cand)
        c["pixelation"]["compound_ssim7"] = DEFAULT_GATE_THRESHOLDS["compound_ssim7_min"] - 0.0001
        _assert_rejected(c, "pixelation_compound_ssim7", "compound ssim7 < 0.7430")

        # (f) DEV-Syn regressions beyond tolerances
        for key, drop in (("psnr_db", 0.20), ("ssim7", 0.006), ("arcface_cos", 0.006), ("fiqa", 0.006)):
            c = copy.deepcopy(base_cand)
            c["dev_syn"][key] = base_ref["dev_syn"][key] - drop
            _assert_rejected(c, f"dev_syn_{key}", f"dev_syn {key} regression")

        # (f) DEV-Native-CCTV regressions beyond tolerances + central_laplacian out of band
        for key, drop in (("arcface_cos", 0.006), ("fiqa", 0.006), ("psnr_db", 0.20), ("ssim7", 0.006)):
            c = copy.deepcopy(base_cand)
            c["dev_native"][key] = base_ref["dev_native"][key] - drop
            _assert_rejected(c, f"dev_native_{key}", f"dev_native {key} regression")

        c = copy.deepcopy(base_cand)
        c["dev_native"]["central_laplacian"] = 0.060
        _assert_rejected(c, "dev_native_central_laplacian", "dev_native central_laplacian below floor")

        c = copy.deepcopy(base_cand)
        c["dev_native"]["central_laplacian"] = 0.120
        _assert_rejected(c, "dev_native_central_laplacian", "dev_native central_laplacian above cap")

        # Fail-closed on NaN / missing metric
        c = copy.deepcopy(base_cand)
        c["pixelation"]["coarse_ringing"] = float("nan")
        _assert_rejected(c, "pixelation_coarse_ringing", "NaN coarse_ringing")

        c = copy.deepcopy(base_cand)
        del c["npz_schema"]
        _assert_rejected(c, "npz_schema", "missing npz_schema")

    def test_validate_v34_npz_file_fail_closed_and_production_npz(self) -> None:
        base_cand, base_ref = self._make_passing_pair()

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)

            # (g1) Missing .npz
            missing_res = validate_v34_npz_file(td / "does_not_exist.npz")
            self.assertFalse(missing_res["valid"])
            self.assertEqual(missing_res["tensor_count"], 0)
            c = copy.deepcopy(base_cand)
            c["npz_schema"] = missing_res
            gate_missing = evaluate_promotion_gate(c, base_ref)
            self.assertFalse(gate_missing["approved"])
            self.assertFalse(gate_missing["checks"]["npz_schema"]["passed"])

            # (g2) Corrupt non-zip bytes
            corrupt_path = td / "corrupt.npz"
            corrupt_path.write_bytes(b"NOT_A_VALID_NPZ_ARCHIVE_BYTES")
            corrupt_res = validate_v34_npz_file(corrupt_path)
            self.assertFalse(corrupt_res["valid"])
            c = copy.deepcopy(base_cand)
            c["npz_schema"] = corrupt_res
            self.assertFalse(evaluate_promotion_gate(c, base_ref)["approved"])

            # (g3) Wrong schema / wrong tensor count
            wrong_path = td / "wrong_schema.npz"
            np.savez(wrong_path, dummy_a=np.zeros((4, 4), dtype=np.float32))
            wrong_res = validate_v34_npz_file(wrong_path)
            self.assertFalse(wrong_res["valid"])

            # (g4) Exact 344-tensor v34 schema with NaN value -> fail-closed invalid
            nan_arrays = {k: np.zeros(shape, dtype=np.float32) for k, shape in v3_shapes(arch_variant="v34").items()}
            first_key = sorted(nan_arrays.keys())[0]
            nan_arrays[first_key].flat[0] = np.nan
            nan_path = td / "nan_v34.npz"
            np.savez(nan_path, **nan_arrays)
            nan_res = validate_v34_npz_file(nan_path)
            self.assertFalse(nan_res["valid"])
            c = copy.deepcopy(base_cand)
            c["npz_schema"] = nan_res
            self.assertFalse(evaluate_promotion_gate(c, base_ref)["approved"])

            # (g5) Valid synthetic exact 344-tensor finite v34 .npz passes validation & gate
            good_arrays = {k: np.zeros(shape, dtype=np.float32) for k, shape in v3_shapes(arch_variant="v34").items()}
            good_path = td / "good_v34.npz"
            np.savez(good_path, **good_arrays)
            good_res = validate_v34_npz_file(good_path)
            self.assertTrue(good_res["valid"])
            self.assertEqual(good_res["variant"], "v34")
            self.assertEqual(good_res["tensor_count"], 344)
            self.assertTrue(good_res["finite"])
            self.assertEqual(len(good_res["sha256"]), 64)
            c = copy.deepcopy(base_cand)
            c["npz_schema"] = good_res
            self.assertTrue(evaluate_promotion_gate(c, base_ref)["approved"])

        # Production v34_precond_modules.npz (if present in repo) must pass schema validator
        prod_npz = ROOT / "integrated_app/models/implementation/v34_precond_modules.npz"
        if prod_npz.is_file():
            prod_res = validate_v34_npz_file(prod_npz)
            self.assertTrue(prod_res["valid"])
            self.assertEqual(prod_res["variant"], "v34")
            self.assertEqual(prod_res["tensor_count"], 344)
            self.assertTrue(prod_res["finite"])

    def test_launch_v341_pixelation_l4_script_invariants(self) -> None:
        launcher = ROOT / "scripts/launch_v341_pixelation_l4.sh"
        self.assertTrue(launcher.is_file(), f"Missing launcher script: {launcher}")
        raw = launcher.read_bytes()
        self.assertNotIn(b"\r", raw, "launch_v341_pixelation_l4.sh must use strict LF line endings (no CR)")
        text = raw.decode("utf-8")
        self.assertTrue(text.startswith("#!/usr/bin/env bash\n"))
        for required_token in (
            "set -euo pipefail",
            "--stage 2v4",
            "--include-pixelation-regimes",
            "v34_precond_modules.npz",
            "--stage soup",
            "${SOUP_OUT}/v3_modules_ema.npz",
            "outputs/pixelation_ablation_v2/ablation_v2_receipt.json",
            "gate_v341_candidate.py",
        ):
            self.assertIn(required_token, text, f"Launcher missing required token: {required_token}")
        self.assertNotIn(
            "${SOUP_OUT}/best_v3_modules_ema.npz",
            text,
            "Launcher must not reference non-existent soup artifact best_v3_modules_ema.npz",
        )
        # Ensure soup filename parity with train_v3.py
        train_v3_text = (ROOT / "research/codeformer_restoration_v3/train_v3.py").read_text(encoding="utf-8")
        self.assertIn('out_dir / "v3_modules_ema.npz"', train_v3_text)

    def test_extract_pixelation_receipt_metrics_on_real_receipts_and_fail_closed(self) -> None:
        v2_path = ROOT / "outputs/pixelation_ablation_v2/ablation_v2_receipt.json"
        v1_path = ROOT / "outputs/pixelation_ablation_v1/ablation_receipt.json"
        self.assertTrue(v2_path.is_file(), f"Missing real v2 receipt: {v2_path}")
        self.assertTrue(v1_path.is_file(), f"Missing real v1 receipt: {v1_path}")

        v2_doc = json.loads(v2_path.read_text(encoding="utf-8"))
        v2_pix, v2_clean = _extract_pixelation_receipt_metrics(v2_doc)
        self.assertAlmostEqual(v2_pix["all_degraded"]["arcface_cos"], 0.604633, places=6)
        self.assertAlmostEqual(v2_pix["all_degraded"]["mae"], 0.031273, places=6)
        self.assertAlmostEqual(v2_pix["coarse_ringing"], 0.383113, places=6)
        self.assertAlmostEqual(v2_pix["compound_ssim7"], 0.744291, places=6)
        self.assertAlmostEqual(v2_pix["post_ms_p95"], 246.47, places=2)
        self.assertEqual(v2_clean["mae"], 0.0)
        self.assertEqual(v2_clean["fp_count"], 0)
        self.assertIsNotNone(v2_pix["all_degraded"]["arcface_cos"])
        self.assertIsNotNone(v2_pix["all_degraded"]["mae"])
        self.assertIsNotNone(v2_pix["coarse_ringing"])
        self.assertIsNotNone(v2_pix["compound_ssim7"])
        self.assertIsNotNone(v2_pix["post_ms_p95"])

        # Real v1 receipt (uses best_combined_arm = arm1_bspline_ddnm_075)
        v1_doc = json.loads(v1_path.read_text(encoding="utf-8"))
        v1_pix, v1_clean = _extract_pixelation_receipt_metrics(v1_doc)
        self.assertAlmostEqual(v1_pix["all_degraded"]["arcface_cos"], 0.600634, places=6)
        self.assertAlmostEqual(v1_pix["all_degraded"]["mae"], 0.031592, places=6)
        self.assertAlmostEqual(v1_pix["coarse_ringing"], 0.415144, places=6)
        self.assertAlmostEqual(v1_pix["compound_ssim7"], 0.739074, places=6)
        self.assertAlmostEqual(v1_pix["post_ms_p95"], 471.1, places=2)
        self.assertEqual(v1_clean["mae"], 0.0)
        self.assertEqual(v1_clean["fp_count"], 0)

        # CLI defaults must point at v2 receipt and resolve winner_arm automatically (None)
        parsed = parse_gate_args(["--candidate-npz", "dummy.npz"])
        self.assertIsNone(parsed.pixelation_baseline_arm)
        self.assertEqual(parsed.pixelation_baseline_json.resolve(), v2_path.resolve())

        # Missing clean_fp_count must return None (NEVER fabricate 0) and fail closed in gate
        stripped = copy.deepcopy(v2_doc)
        stripped.get("clean_control_verification", {}).pop("clean_fp_count", None)
        stripped.pop("clean_fp_count", None)
        _, stripped_clean = _extract_pixelation_receipt_metrics(stripped)
        self.assertEqual(stripped_clean["mae"], 0.0)
        self.assertIsNone(stripped_clean["fp_count"])

        cand, base = self._make_passing_pair()
        cand["clean_control"] = stripped_clean
        gate_res = evaluate_promotion_gate(cand, base)
        self.assertFalse(gate_res["approved"])
        self.assertFalse(gate_res["checks"]["clean_control"]["passed"])

        # Explicit non-existent arm name must fail closed (return None metrics)
        bad_pix, _ = _extract_pixelation_receipt_metrics(v2_doc, arm_name="nonexistent_arm")
        self.assertIsNone(bad_pix["all_degraded"]["arcface_cos"])
        self.assertIsNone(bad_pix["all_degraded"]["mae"])


if __name__ == "__main__":
    unittest.main()
