"""Unit + 3,500-seed fuzz tests + 2-step CPU smoke test for R3-PH Filipino Completion training."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINER_PATH = REPO_ROOT / "scripts" / "train_r3_filipino_completion.py"
LAUNCHER_PATH = REPO_ROOT / "scripts" / "push_kaggle_r3_ph.py"
NOTEBOOK_PATH = REPO_ROOT / "scripts" / "kaggle_r3_ph_2xT4.ipynb"
ARCH_DIR = REPO_ROOT / "integrated_app" / "third_party" / "codeformer_completion"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


trainer = _load_module("train_r3_filipino_completion", TRAINER_PATH)
launcher = _load_module("push_kaggle_r3_ph", LAUNCHER_PATH)


class TestR3MaskAndAugmentationFuzz(unittest.TestCase):
    def test_safe_rng_guards_lo_gt_hi(self):
        rng = np.random.default_rng(7)
        self.assertEqual(trainer.safe_uniform(rng, 10.0, 5.0), 10.0)
        self.assertEqual(trainer.safe_uniform(rng, 3.5, 3.5), 3.5)
        self.assertEqual(trainer.safe_integers(rng, 8, 2), 8)
        self.assertEqual(trainer.safe_integers(rng, 4, 4), 4)
        self.assertEqual(trainer.safe_int_inclusive(rng, 9, 3), 9)
        self.assertEqual(trainer.safe_int_inclusive(rng, 5, 5), 5)

    def test_fuzz_3500_seeds_all_regimes_and_edge_resolutions(self):
        """Fuzz >= 3,500 seeds across all 4 regimes and edge resolutions (64, 128, 256, 512)."""
        resolutions = (64, 128, 256, 512)
        regimes = trainer.COVERING_REGIMES
        self.assertEqual(len(regimes), 4)

        total_seeds = 3600  # 900 seeds per regime (> 3,500 required)
        regime_counts = {r: 0 for r in regimes}

        # Prebuild synthetic RGB templates per edge resolution for photometric/CCTV fuzzing
        base_imgs = {}
        for res in resolutions:
            grad = np.linspace(25, 225, res, dtype=np.uint8)
            img = np.stack(
                [
                    np.broadcast_to(grad[None, :], (res, res)),
                    np.broadcast_to(grad[:, None], (res, res)),
                    np.full((res, res), 128, dtype=np.uint8),
                ],
                axis=-1,
            ).copy()
            base_imgs[res] = img

        for seed in range(total_seeds):
            rng = np.random.default_rng(seed + 100000)
            res = resolutions[seed % len(resolutions)]
            regime = regimes[(seed // len(resolutions)) % len(regimes)]
            mask, chosen = trainer.generate_covering_mask(res, res, rng, regime=regime)

            self.assertEqual(chosen, regime)
            self.assertEqual(mask.shape, (res, res))
            self.assertEqual(mask.dtype, np.uint8)
            uniq = set(np.unique(mask).tolist())
            self.assertTrue(uniq.issubset({0, 1}), f"Non-binary mask values {uniq} at seed={seed}")
            cov = float(mask.mean())
            self.assertGreater(cov, 0.0, f"Empty mask at seed={seed}, res={res}, regime={regime}")
            self.assertLessEqual(cov, 0.72, f"Over-covered mask ({cov:.3f}) at seed={seed}, res={res}, regime={regime}")
            regime_counts[chosen] += 1

            # Exercise full photometric + CCTV degradation across all edge resolutions
            if seed < 400:
                deg = trainer.apply_photometric_cctv_degradation(base_imgs[res], rng, prob=1.0)
                self.assertEqual(deg.shape, (res, res, 3))
                self.assertEqual(deg.dtype, np.float32)
                self.assertTrue(bool(np.isfinite(deg).all()), f"Non-finite degraded img at seed={seed}")
                self.assertGreaterEqual(float(deg.min()), 0.0)
                self.assertLessEqual(float(deg.max()), 1.0)

        self.assertEqual(sum(regime_counts.values()), total_seeds)
        for r in regimes:
            self.assertEqual(regime_counts[r], 900)


class TestR3ObjectivesAndCohort(unittest.TestCase):
    def test_manifest_loader_and_cohort_weighting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_ph = root / "ph_01.png"
            img_sea = root / "sea_01.png"
            img_val = root / "ph_val.png"
            for p in (img_ph, img_sea, img_val):
                Image.fromarray(np.full((64, 64, 3), 140, dtype=np.uint8)).save(p)

            manifest = {
                "samples": [
                    {"path": "ph_01.png", "cohort": "filipino", "split": "train"},
                    {"path": "sea_01.png", "cohort": "sea", "split": "train"},
                    {"path": "ph_val.png", "cohort": "filipino", "split": "val"},
                ]
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            tr = trainer.load_manifest_records(root, "train")
            va = trainer.load_manifest_records(root, "val")
            self.assertEqual(len(tr), 2)
            self.assertEqual(len(va), 1)
            by_cohort = {r["cohort"]: r["weight"] for r in tr}
            self.assertAlmostEqual(by_cohort["filipino"], 4.0)
            self.assertAlmostEqual(by_cohort["sea"], 1.0)

        # Also verify Phase 2 `split_manifest.json` schema with Windows-style paths
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            (root2 / "filipino").mkdir()
            (root2 / "sea").mkdir()
            Image.fromarray(np.full((64, 64, 3), 150, dtype=np.uint8)).save(root2 / "filipino" / "ph_001.png")
            Image.fromarray(np.full((64, 64, 3), 150, dtype=np.uint8)).save(root2 / "filipino" / "ph_002.png")
            Image.fromarray(np.full((64, 64, 3), 150, dtype=np.uint8)).save(root2 / "sea" / "sea_001.png")
            split_m = {
                "schema": "filipino-cohort-split-v1",
                "train_filipino": [r"C:\nonexistent\filipino_cohort\filipino\ph_001.png"],
                "val_filipino": [r"C:\nonexistent\filipino_cohort\filipino\ph_002.png"],
                "train_sea": [r"C:\nonexistent\filipino_cohort\sea\sea_001.png"],
                "val_sea": [],
            }
            (root2 / "split_manifest.json").write_text(json.dumps(split_m), encoding="utf-8")
            tr2 = trainer.load_manifest_records(root2, "train")
            va2 = trainer.load_manifest_records(root2, "val")
            self.assertEqual(len(tr2), 2)
            self.assertEqual(len(va2), 1)
            by_c2 = {r["cohort"]: r["weight"] for r in tr2}
            self.assertAlmostEqual(by_c2["filipino"], 4.0)
            self.assertAlmostEqual(by_c2["sea"], 1.0)

    def test_anatomy_boxes_and_lab_chroma_grad_finite(self):
        anat = trainer.build_anatomy_weight_map(512, 512, torch.device("cpu"), torch.float32, boost=0.5)
        self.assertEqual(tuple(anat.shape), (1, 1, 512, 512))
        # Center of mouth (y=0.73, x=0.50) and nose (y=0.54, x=0.50) must be 1.5x
        self.assertAlmostEqual(float(anat[0, 0, int(0.73 * 512), int(0.50 * 512)].item()), 1.5)
        self.assertAlmostEqual(float(anat[0, 0, int(0.54 * 512), int(0.50 * 512)].item()), 1.5)
        # Outer background corner must remain 1.0x
        self.assertAlmostEqual(float(anat[0, 0, 10, 10].item()), 1.0)

        # Differentiable LAB skin-chroma continuity loss at extreme RGB corners
        pred = torch.zeros((1, 3, 64, 64), dtype=torch.float32, requires_grad=True)
        clean = torch.full((1, 3, 64, 64), 0.75, dtype=torch.float32)
        mask = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
        mask[:, :, 30:56, 16:48] = 1.0
        ell = trainer.build_face_ellipse_mask(64, 64, torch.device("cpu"), torch.float32)
        anat64 = trainer.build_anatomy_weight_map(64, 64, torch.device("cpu"), torch.float32, boost=0.5)
        loss = trainer.lab_skin_chroma_continuity_loss(pred, clean, mask, ell, anat64)
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(bool(torch.isfinite(pred.grad).all().item()))
        self.assertGreater(float(pred.grad.abs().sum().item()), 0.0)


class TestR3CpuSmokeAndExport(unittest.TestCase):
    def test_two_step_cpu_smoke_and_497_tensor_export(self):
        """2-step CPU smoke test verifying exact 497-tensor FP32 params_ema strict=True load."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_out"
            argv = [
                "--data-dir", str(Path(tmp) / "nonexistent_cohort"),
                "--init-weights", "none",
                "--arch-dir", str(ARCH_DIR),
                "--output-dir", str(out_dir),
                "--device", "cpu",
                "--steps", "2",
                "--batch-size", "1",
                "--grad-accum", "1",
                "--num-workers", "0",
                "--log-every", "1",
                "--val-every", "2",
                "--save-every", "2",
                "--no-pretrained-perceptual",
                "--smoke-test",
                "--seed", "42",
            ]
            args = trainer.build_arg_parser().parse_args(argv)
            summary = trainer.train_r3_filipino(args)

            self.assertEqual(summary["steps"], 2)
            self.assertEqual(summary["exported_tensors"], 497)
            self.assertEqual(summary["frozen_vqgan_tensors"], 165)
            self.assertEqual(summary["frozen_vqgan_max_abs_diff"], 0.0)
            self.assertEqual(summary["perceptual_backend"], "laplacian_multiscale")

            latest_path = Path(summary["latest_checkpoint"])
            best_path = Path(summary["best_checkpoint"])
            self.assertTrue(latest_path.is_file())
            self.assertTrue(best_path.is_file())
            self.assertTrue((out_dir / "val_metrics.json").is_file())
            self.assertTrue((out_dir / "val_grid_step_00002.png").is_file())
            self.assertTrue((out_dir / "train_summary.json").is_file())

            # Exact completion_runtime.load_frozen_cpu_completion schema check
            ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
            self.assertIs(type(ckpt), dict)
            self.assertEqual(set(ckpt.keys()), {"params_ema"})
            params = ckpt["params_ema"]
            self.assertEqual(len(params), 497)
            for k, v in params.items():
                self.assertIsInstance(k, str)
                self.assertIsInstance(v, torch.Tensor)
                self.assertEqual(v.device.type, "cpu")
                self.assertEqual(v.dtype, torch.float32)
                self.assertTrue(bool(torch.isfinite(v).all().item()), f"Non-finite exported tensor {k}")

            # Verify drop-in strict=True load into canonical CodeFormer architecture
            fresh = trainer.build_r3_codeformer(arch_dir=ARCH_DIR, fix_modules=["quantize", "generator"])
            fresh.load_state_dict(params, strict=True)
            self.assertEqual(len(fresh.state_dict()), 497)

    def test_two_stage_r4_cpu_smoke_frozen_vqgan_bit_exact_and_gender_balance(self):
        """2-step two-stage (Stage-II code + Stage-III multi-regime SFT) CPU smoke test asserting max_abs_diff==0.0."""
        # 1. Gender-balanced sample weighting preserves 4x Filipino mass and 50/50 female/male split
        recs = [
            {"cohort": "filipino", "gender": "male", "weight": 4.0},
            {"cohort": "filipino", "gender": "male", "weight": 4.0},
            {"cohort": "filipino", "gender": "male", "weight": 4.0},
            {"cohort": "filipino", "gender": "female", "weight": 4.0},
            {"cohort": "sea", "gender": "male", "weight": 1.0},
            {"cohort": "sea", "gender": "female", "weight": 1.0},
        ]
        bal = trainer.compute_balanced_sample_weights(recs, gender_balance=True)
        ph_m = sum(bal[i] for i in (0, 1, 2))
        ph_f = bal[3]
        self.assertAlmostEqual(ph_m, ph_f, places=5)
        self.assertAlmostEqual(ph_m + ph_f, 16.0, places=5)

        # 2. Per-batch Stage-III regime sampler covers all 3 regimes
        rng = np.random.default_rng(123)
        counts = {"base_w1": 0, "large_sw_adain": 0, "sw0_adain": 0}
        for _ in range(300):
            rp, name = trainer.sample_stage3_regime_params(2, rng, torch.device("cpu"))
            self.assertEqual(tuple(rp.shape), (2, 4))
            counts[name] += 1
        self.assertGreater(counts["base_w1"], 80)
        self.assertGreater(counts["large_sw_adain"], 70)
        self.assertGreater(counts["sw0_adain"], 45)

        # 3. 1-step Stage-II + 1-step Stage-III CPU smoke test with grad_checkpoint verifying 165 frozen VQGAN tensors bit-exact
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "r4_smoke_out"
            init_ckpt = Path(tmp) / "init_r2_stub.pth"
            base_net = trainer.build_r3_codeformer(arch_dir=ARCH_DIR, fix_modules=["quantize", "generator"])
            init_state = {k: v.detach().cpu().float().clone() for k, v in base_net.state_dict().items()}
            torch.save({"params_ema": init_state}, init_ckpt)

            argv = [
                "--data-dir", str(Path(tmp) / "nonexistent_cohort"),
                "--init-weights", str(init_ckpt),
                "--arch-dir", str(ARCH_DIR),
                "--output-dir", str(out_dir),
                "--device", "cpu",
                "--two-stage",
                "--grad-checkpoint",
                "--stage2-steps", "1",
                "--stage3-steps", "1",
                "--batch-size", "1",
                "--grad-accum", "1",
                "--num-workers", "0",
                "--log-every", "1",
                "--val-every", "1",
                "--save-every", "2",
                "--no-pretrained-perceptual",
                "--smoke-test",
                "--seed", "42",
            ]
            args = trainer.build_arg_parser().parse_args(argv)
            summary = trainer.train_r3_filipino(args)

            self.assertTrue(summary["two_stage"])
            self.assertEqual(summary["steps"], 2)
            self.assertEqual(summary["exported_tensors"], 497)
            self.assertEqual(summary["frozen_vqgan_tensors"], 165)
            self.assertEqual(summary["frozen_vqgan_max_abs_diff"], 0.0)

            ckpt = torch.load(Path(summary["best_checkpoint"]), map_location="cpu", weights_only=True)
            params = ckpt["params_ema"]
            n_vq, max_diff = trainer.compute_frozen_vqgan_max_abs_diff(init_state, params)
            self.assertEqual(n_vq, 165)
            self.assertEqual(max_diff, 0.0)


class TestKagglePipelineIntegrity(unittest.TestCase):
    def test_launcher_uses_pure_stdlib_imports_only(self):
        tree = ast.parse(LAUNCHER_PATH.read_text(encoding="utf-8"))
        stdlib_names = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib_names, f"Non-stdlib import {top!r} in push_kaggle_r3_ph.py")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib_names, f"Non-stdlib import {top!r} in push_kaggle_r3_ph.py")

    def test_isolated_cli_refuses_app_venv(self):
        with self.assertRaises(ValueError):
            launcher._ensure_isolated_kaggle_cli(REPO_ROOT / "venv")

    def test_https_only_url_validation_and_redacted_signed_url_errors(self):
        client = launcher.KaggleRestClient("testuser", "KGAT_dummy_token")

        unsafe_urls = [
            "",
            "http://www.kaggle.com/api/v1/datasets/list",
            "file:///etc/passwd",
            "ftp://www.kaggle.com/file.zip",
            "https://127.0.0.1/api/v1/datasets/list",
            "https://[::1]/api/v1/datasets/list",
            "https://10.0.0.5/upload",
            "https://localhost/api/v1/datasets/list",
            "https://sub.localhost/api/v1/datasets/list",
            "https://box.local/api/v1/datasets/list",
            "https://user:pass@www.kaggle.com/api/v1/datasets/list",
            "//www.kaggle.com/api/v1/datasets/list",
        ]
        for bad_url in unsafe_urls:
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(ValueError):
                    launcher._require_https_url(bad_url)

        # request_json attaches Authorization and must reject unsafe URLs & non-Kaggle hosts before urlopen
        with mock.patch.object(launcher.urllib.request, "urlopen") as mock_urlopen:
            for bad_endpoint in (
                "http://www.kaggle.com/api/v1/datasets/list",
                "file:///etc/passwd",
                "ftp://www.kaggle.com/datasets",
                "https://127.0.0.1/api/v1/datasets/list",
                "https://evil.example/api/v1/datasets/list",
                "//evil.example/api/v1/datasets/list",
            ):
                with self.subTest(endpoint=bad_endpoint):
                    with self.assertRaises(ValueError):
                        client.request_json("GET", bad_endpoint)
            mock_urlopen.assert_not_called()

        # stream_upload_put must reject non-HTTPS/loopback and strip signed query tokens from KaggleApiError
        with tempfile.TemporaryDirectory() as tmp:
            payload_file = Path(tmp) / "blob.bin"
            payload_file.write_bytes(b"abc123")
            for bad_upload_url in (
                "http://storage.googleapis.com/bucket/blob?X-Goog-Signature=SECRET",
                "file:///tmp/blob.bin",
                "ftp://storage.googleapis.com/bucket/blob",
                "https://127.0.0.1/bucket/blob",
            ):
                with self.subTest(upload_url=bad_upload_url):
                    with self.assertRaises(ValueError):
                        client.stream_upload_put(bad_upload_url, payload_file)

            fake_resp = mock.MagicMock()
            fake_resp.status = 403
            fake_resp.read.return_value = b"AccessDenied"
            fake_conn = mock.MagicMock()
            fake_conn.getresponse.return_value = fake_resp
            signed_url = "https://storage.googleapis.com/kaggle-blobs/r3.zip?X-Goog-Signature=TOP_SECRET_TOKEN&Expires=999#frag"
            with mock.patch.object(launcher.http.client, "HTTPSConnection", return_value=fake_conn) as mock_https:
                with self.assertRaises(launcher.KaggleApiError) as ctx:
                    client.stream_upload_put(signed_url, payload_file)
                mock_https.assert_called_once()
            self.assertEqual(ctx.exception.url, "https://storage.googleapis.com/kaggle-blobs/r3.zip")
            self.assertNotIn("TOP_SECRET_TOKEN", str(ctx.exception))
            self.assertNotIn("X-Goog-Signature", str(ctx.exception))
            self.assertNotIn("#frag", str(ctx.exception))

            # download_kernel_output must reject non-HTTPS/file/ftp/loopback URLs before urlopen
            for bad_dl_url in (
                "http://storage.googleapis.com/out/model.pth",
                "file:///etc/passwd",
                "ftp://storage.googleapis.com/out/model.pth",
                "https://127.0.0.1/out/model.pth",
            ):
                with self.subTest(dl_url=bad_dl_url):
                    with mock.patch.object(
                        client,
                        "request_json",
                        return_value=(200, {"files": [{"url": bad_dl_url, "fileName": "model.pth"}]}),
                    ), mock.patch.object(launcher.urllib.request, "urlopen") as mock_dl_open:
                        with self.assertRaises(ValueError):
                            client.download_kernel_output("testuser", "test-kernel", Path(tmp) / "out")
                        mock_dl_open.assert_not_called()

    def test_notebook_json_schema_and_bundle_staging(self):
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 5)
        all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("train_r3_filipino_completion.py", all_src)
        self.assertIn("strict=True", all_src)
        self.assertIn("497", all_src)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cohort_dir = root / "cohort"
            cohort_dir.mkdir()
            Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(cohort_dir / "face0.png")
            (cohort_dir / "manifest.json").write_text(
                json.dumps([{"path": "face0.png", "cohort": "filipino", "split": "train"}]),
                encoding="utf-8",
            )
            fake_weights = root / "codeformer_completion_r2.pth"
            fake_weights.write_bytes(b"stub-weights")
            bundle_dir = root / "bundle"
            staged = launcher.stage_r3_bundle(
                bundle_dir,
                owner="janusdominic",
                dataset_slug="forensic-dgp-r3-ph-bundle",
                cohort_dir=cohort_dir,
                init_weights=fake_weights,
                train_script=TRAINER_PATH,
                arch_dir=ARCH_DIR,
            )
            self.assertEqual(staged["cohort_files_packed"], 2)
            self.assertTrue((bundle_dir / "dataset-metadata.json").is_file())
            self.assertTrue((bundle_dir / "filipino_cohort.zip").is_file())
            self.assertTrue((bundle_dir / "codeformer_completion.zip").is_file())
            self.assertTrue((bundle_dir / "train_r3_filipino_completion.py").is_file())


if __name__ == "__main__":
    unittest.main()
