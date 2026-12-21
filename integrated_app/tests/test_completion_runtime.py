"""Completion contracts use plain arrays/toy tensors; no trained model is run."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from implementation import completion_assets as assets
from implementation import completion_runtime as runtime
from implementation import completion_worker as worker

ROOT = Path(__file__).resolve().parents[1]


class CompletionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.arange(256 * 256 * 3, dtype=np.uint32).reshape(256, 256, 3).astype(np.uint8)
        self.mask = np.zeros((256, 256), np.uint8)
        self.mask[170:195, 110:146] = 1

    def test_import_and_empty_completion_need_no_torch_or_checkpoint(self):
        code = ("import sys,numpy as np;from implementation import completion_runtime as r;"
                "import implementation.completion_worker;import implementation.completion_assets;"
                "x=np.full((256,256,3),17,np.uint8);m=np.zeros((256,256),np.uint8);"
                "a=r.complete(x,m);assert a['metadata']['neural_calls']==0;"
                "assert np.array_equal(a['output_rgb'],x);assert 'torch' not in sys.modules")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_architecture_pins_and_only_line_endings_may_change(self):
        runtime.verify_architecture_sources()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "toy.py"
            path.write_bytes(b"value=1\n")
            expected = runtime.architecture_file_sha256(path)
            path.write_bytes(b"value=1\r\n")
            self.assertEqual(runtime.architecture_file_sha256(path), expected)
            path.write_bytes(b"value=2\n")
            self.assertNotEqual(runtime.architecture_file_sha256(path), expected)
            path.write_bytes(b"value=1\r")
            with self.assertRaises(ValueError):
                runtime.architecture_file_sha256(path)

    def test_manifest_separates_completion_from_restoration_and_rejects_drift(self):
        body = assets.load_manifest()
        self.assertEqual(body["component"], "reviewed-r2-face-completion")
        self.assertEqual(body["default_model"], "completion_r2")
        self.assertEqual(set(body["assets"]), {"completion_r2", "covering_detector"})
        self.assertEqual(body["assets"]["completion_r2"]["size"], 370773572)
        self.assertEqual(body["assets"]["completion_r2"]["filename"], "codeformer_completion_r2.pth")
        self.assertEqual(body["assets"]["completion_r2"]["sha256"],
                         "ed9f92baf06a73090343ad00cdc23b8493c9dde738a90cde9bdb650e69fee07c")
        self.assertEqual(body["assets"]["covering_detector"]["sha256"], assets.DETECTOR_SHA256)
        self.assertIsNone(body["assets"]["completion_r2"]["url"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            body["assets"]["completion_r2"]["sha256"] = "0" * 64
            path.write_text(json.dumps(body), encoding="utf-8")
            with self.assertRaises(assets.CompletionAssetError):
                assets.load_manifest(path)

    def test_contract_and_empty_bypass_bind_r2_provenance(self):
        contract = runtime.model_contract()
        self.assertEqual(contract["model_id"], "completion_r2")
        self.assertEqual(contract["model_label"], "Trained CodeFormer completion R2")
        self.assertEqual(contract["backend"], "codeformer-inpainting-finetune-r2")
        self.assertEqual(contract["weights_sha256"],
                         "ed9f92baf06a73090343ad00cdc23b8493c9dde738a90cde9bdb650e69fee07c")
        self.assertEqual(contract["logical_state_sha256"],
                         "300b13b8f01db17aa95ee95ca41dbbdfbd4e5e3257dd16657fcc7950d3351ea0")
        self.assertEqual(contract["training_protocol_sha256"],
                         "463c1977e9cd74f0a4fd0240df7a784f48b613043ef667714f1ef94adb4cd60a")
        self.assertEqual(contract["device"], "cpu")
        self.assertFalse(contract["model_qualified"])
        self.assertFalse(contract["hidden_identity_verified"])
        with patch.object(runtime, "load_frozen_cpu_completion", side_effect=AssertionError("must bypass")):
            result = runtime.complete(self.rgb, np.zeros_like(self.mask))
        for key, value in contract.items():
            self.assertEqual(result["metadata"][key], value)
        self.assertEqual(result["metadata"]["neural_calls"], 0)
        self.assertTrue(np.array_equal(result["output_rgb"], self.rgb))

    def test_r1_fingerprint_cannot_be_relabelled_as_r2(self):
        body = assets.load_manifest()
        self.assertIn("completion_r2", body["assets"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            body["assets"]["completion_r2"]["sha256"] = (
                "7ae2486739de0f3efa99cf721a0fcb755f8f56cf69e295412f74190d2fda37e0")
            path.write_text(json.dumps(body), encoding="utf-8")
            with self.assertRaises(assets.CompletionAssetError):
                assets.load_manifest(path)

    def test_missing_r2_never_falls_back_to_retained_r1(self):
        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder)
            old = models / "codeformer_completion_r1.pth"
            old.write_bytes(b"retain previous R1 model")
            with self.assertRaisesRegex(assets.CompletionAssetError, "codeformer_completion_r2.pth"):
                assets.asset_path("completion_r2", model_dir=models)
            self.assertEqual(old.read_bytes(), b"retain previous R1 model")

    def test_empty_mask_bypass_cannot_construct_a_model(self):
        with patch.object(runtime, "load_frozen_cpu_completion", side_effect=AssertionError("model must not load")):
            result = runtime.complete(self.rgb, np.zeros_like(self.mask))
        self.assertTrue(result["metadata"]["bypassed"])
        self.assertFalse(result["metadata"]["checkpoint_loaded"])
        self.assertTrue(np.array_equal(result["output_rgb"], self.rgb))

    def test_binary_mask_input_and_canvas_are_validated(self):
        for value in (2, 127):
            invalid = self.mask.copy(); invalid[0, 0] = value
            with self.assertRaises(ValueError):
                runtime.validate_arrays(self.rgb, invalid)
        mixed = self.mask.copy(); mixed[0, 0] = 255
        with self.assertRaises(ValueError):
            runtime.validate_arrays(self.rgb, mixed)
        for invalid in (self.rgb.astype(np.float32), self.rgb[:128], self.rgb[..., 0]):
            with self.assertRaises(ValueError):
                runtime.validate_arrays(invalid, self.mask)

    def test_padding_is_unavailable_and_cannot_be_removed(self):
        removal, bounds, review = runtime.validate_arrays(self.rgb, self.mask, [10, 0, 246, 256])
        self.assertFalse(review["rejected"])
        self.assertTrue(np.array_equal(removal, self.mask))
        mask = self.mask.copy(); mask[20, 0] = 1
        with self.assertRaises(ValueError):
            runtime.validate_arrays(self.rgb, mask, bounds)
        with self.assertRaises(runtime.CompletionRefused):
            runtime.validate_arrays(self.rgb, np.zeros_like(mask), [120, 0, 136, 256])

    def test_visibility_check_letterbox_observed_ratio_and_combo_mask(self):
        # Letterboxed crop (valid observed face >= 45%) with large lower mask should pass.
        observed = np.zeros((256, 256), dtype=bool)
        observed[:, 28:228] = True
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[130:225, 65:191] = 1
        unavailable = np.where(observed, removal * 255, 255).astype(np.uint8)
        vis = runtime.visibility_check256(unavailable, observed=observed)
        self.assertFalse(vis["rejected"])
        self.assertGreaterEqual(vis["observed_face_fraction"], 0.45)

        # Simultaneous sunglasses + surgical mask covering all 4 core features (eyes + nose + mouth)
        # must be hard-blocked under the calibrated face-ROI / core-feature gate.
        full_obs = np.ones((256, 256), dtype=bool)
        combo = np.zeros((256, 256), dtype=np.uint8)
        combo[84:133, 60:196] = 255  # eyes band
        combo[119:208, 82:174] = 255  # nose + mouth band
        vis_combo = runtime.visibility_check256(combo, observed=full_obs)
        self.assertGreaterEqual(len(vis_combo["obliterated_features"]), 3)
        self.assertTrue(vis_combo["rejected"])
        self.assertEqual(vis_combo["coverage_tier"], "blocked")

    def test_blend_inside_mask_preserves_outside_bytes_and_matches_seam_tone(self):
        # Clean skin canvas with slightly darker generated interior.
        rgb = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[100:180, 90:170] = 1
        observed = np.ones((256, 256), dtype=bool)
        generated = rgb.astype(np.float32) / np.float32(255.0)
        generated[removal != 0] = np.array([150, 115, 100], dtype=np.float32) / np.float32(255.0)

        blended = runtime._blend_inside_mask(rgb, generated, removal, observed)
        self.assertEqual(blended.dtype, np.float32)
        self.assertTrue(np.isfinite(blended).all())
        self.assertGreaterEqual(float(blended.min()), 0.0)
        self.assertLessEqual(float(blended.max()), 1.0)
        # Bit-exact outside mask preservation in both float32 and uint8 encoding.
        expected_out = rgb.astype(np.float32) / np.float32(255.0)
        self.assertTrue(np.array_equal(blended[removal == 0], expected_out[removal == 0]))
        encoded = runtime.encode_output(rgb, removal, blended)
        self.assertTrue(np.array_equal(encoded[removal == 0], rgb[removal == 0]))
        # Interior seam shifts closer to surrounding skin luminance.
        seam_l_before = float(generated[105:110, 120:140].mean())
        seam_l_after = float(blended[105:110, 120:140].mean())
        self.assertGreater(seam_l_after, seam_l_before)

        # Covering-bleed guard: bright blue covering pixel right inside mask edge must NOT bleed into seam or L1/L2/G3.
        rgb_cov = rgb.copy()
        rgb_cov[removal != 0] = (30, 110, 235)
        blended_cov = runtime._blend_inside_mask(rgb_cov, generated, removal, observed)
        # Outermost pixels (d=1..8) inside mask must stay near skin, zero blue covering bleed (B=235/255=0.92).
        self.assertLess(float(blended_cov[100:108, 120:140, 2].max()), 0.62)
        self.assertTrue(np.array_equal(blended_cov[removal == 0], expected_out[removal == 0]))

    def test_blend_harmonic_side_lighting_multiband_and_grain_matching(self):
        import cv2
        # 1. Strong left-to-right directional side lighting with flat generated interior.
        xx = np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :]
        grad_r = np.rint(215.0 - 95.0 * xx).clip(0, 255)
        grad_g = np.rint(175.0 - 80.0 * xx).clip(0, 255)
        grad_b = np.rint(155.0 - 70.0 * xx).clip(0, 255)
        rgb = np.repeat(np.stack([grad_r, grad_g, grad_b], axis=2), 256, axis=0).astype(np.uint8)
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[90:190, 76:180] = 1
        observed = np.ones((256, 256), dtype=bool)
        generated = rgb.astype(np.float32) / np.float32(255.0)
        generated[removal != 0] = np.array([155, 125, 110], dtype=np.float32) / np.float32(255.0)

        blended = runtime._blend_inside_mask(rgb, generated, removal, observed)
        expected_out = rgb.astype(np.float32) / np.float32(255.0)
        self.assertTrue(np.array_equal(blended[removal == 0], expected_out[removal == 0]))
        encoded = runtime.encode_output(rgb, removal, blended)
        self.assertTrue(np.array_equal(encoded[removal == 0], rgb[removal == 0]))

        # Harmonic field must track directional illumination: left interior brighter than right interior
        # (a global scalar Lab shift produces ~0.0; harmonic interpolation tracks >55% of the ~0.097 outer delta).
        left_in = float(blended[120:160, 82:96].mean())
        right_in = float(blended[120:160, 160:174].mean())
        self.assertGreater(left_in - right_in, 0.055)
        # Seam jump on both left and right edges decreases significantly vs raw generated.
        jump_before = abs(float(generated[120:160, 76:80].mean() - expected_out[120:160, 72:76].mean()))
        jump_after = abs(float(blended[120:160, 76:80].mean() - expected_out[120:160, 72:76].mean()))
        self.assertLess(jump_after, jump_before * 0.55)

        # 2. Sensor grain matching on grainy outer skin vs airbrushed interior.
        rng = np.random.default_rng(42)
        base_skin = np.full((256, 256, 3), (175, 140, 120), dtype=np.float32)
        noisy = np.clip(base_skin + rng.normal(0.0, 9.0, size=(256, 256, 3)), 0, 255).astype(np.uint8)
        gen_smooth = noisy.astype(np.float32) / np.float32(255.0)
        gen_smooth[removal != 0] = np.array([175, 140, 120], dtype=np.float32) / np.float32(255.0)
        blended_grain = runtime._blend_inside_mask(noisy, gen_smooth, removal, observed)
        self.assertTrue(np.array_equal(blended_grain[removal == 0], (noisy.astype(np.float32) / np.float32(255.0))[removal == 0]))
        lap_before = np.abs(cv2.Laplacian(cv2.cvtColor(gen_smooth, cv2.COLOR_RGB2GRAY), cv2.CV_32F)[110:170, 96:160]).mean()
        lap_after = np.abs(cv2.Laplacian(cv2.cvtColor(blended_grain, cv2.COLOR_RGB2GRAY), cv2.CV_32F)[110:170, 96:160]).mean()
        self.assertGreater(lap_after, lap_before + 0.01)

    def test_ffhq_umeyama_alignment_bypasses_canonical_and_aligns_rolled_face(self):
        import cv2
        import torch
        from implementation import app as restoration

        face_path = ROOT.parent / "test_images" / "face 1 - default.jpg"
        if not face_path.is_file():
            self.skipTest("face 1 - default.jpg fixture not present")
        with Image.open(face_path) as im:
            native = np.array(im.convert("RGB"))
        rgb, observed, _, geometry = restoration.prepare_crop(native)
        bounds = geometry["observed_bounds_256"]
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[148:204, 88:168] = 1

        # Tightened canonical bypass (|roll|<1.5, offset<=3.0, |scale-1|<=0.03):
        # face 1 has ~9px offset / ~5% scale drift so it now aligns; warping it by its own Sim(2)
        # matrix yields a genuinely canonical crop that bypasses alignment cleanly.
        orig_info = runtime._estimate_ffhq_alignment(rgb, removal, observed)
        self.assertTrue(orig_info["applied"])
        canonical_rgb = cv2.warpAffine(
            rgb, orig_info["matrix"], (256, 256), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        canonical_info = runtime._estimate_ffhq_alignment(canonical_rgb, removal, observed)
        self.assertFalse(canonical_info["applied"])

        # Synthetic 16-degree head roll must trigger Umeyama alignment and stay bit-exact outside mask.
        rot_mat = cv2.getRotationMatrix2D((127.5, 127.5), 16.0, 1.0)
        rolled = cv2.warpAffine(rgb, rot_mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rolled_info = runtime._estimate_ffhq_alignment(rolled, removal, observed)
        self.assertTrue(rolled_info["applied"])
        self.assertGreaterEqual(abs(rolled_info["roll_deg"]), 10.0)
        self.assertGreaterEqual(rolled_info["anchors_used"], 2)

        class IdentityToy:
            def __init__(self): self.calls = 0
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                self.calls += 1
                return (torch.zeros_like(x),)

        toy_adapter = runtime.CompletionAdapter(IdentityToy())
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=toy_adapter):
            res = runtime.complete(rolled, removal, prepared_bounds=bounds)
        self.assertEqual(res["metadata"]["neural_calls"], 1)
        self.assertTrue(res["metadata"]["ffhq_alignment"]["applied"])
        self.assertTrue(np.array_equal(res["output_rgb"][removal == 0], rolled[removal == 0]))
        expected_f = rolled.astype(np.float32) / np.float32(255.0)
        self.assertTrue(np.array_equal(res["completed_rgb"][removal == 0], expected_f[removal == 0]))

    def test_yunet_loader_rejects_sha256_mismatch_missing_and_cv2_error_fallback(self):
        import cv2
        import tempfile
        import torch

        old_cache = runtime._YUNET_BYTES_CACHE
        try:
            # 1) Missing YuNet file -> graceful None fallback.
            runtime._YUNET_BYTES_CACHE = None
            with patch.object(runtime.assets, "ordinary_file", side_effect=FileNotFoundError("missing")):
                self.assertIsNone(runtime._load_yunet_bytes())

            # 2) Linked / reparse-point file refused by ordinary_file -> graceful None fallback.
            runtime._YUNET_BYTES_CACHE = None
            with patch.object(
                runtime.assets,
                "ordinary_file",
                side_effect=runtime.assets.CompletionAssetError("reparse point refused"),
            ):
                self.assertIsNone(runtime._load_yunet_bytes())

            # 3) SHA-256 mismatch -> graceful None fallback.
            with tempfile.TemporaryDirectory() as tmpdir:
                tampered = Path(tmpdir) / "face_detection_yunet_2023mar.onnx"
                tampered.write_bytes(b"tampered-onnx-bytes")
                runtime._YUNET_BYTES_CACHE = None
                with patch.object(runtime.assets, "ordinary_file", return_value=tampered):
                    self.assertIsNone(runtime._load_yunet_bytes())

            # 4) Real cv2.error during YuNet inference -> clean None & completion bypasses alignment.
            runtime._YUNET_BYTES_CACHE = b"dummy-valid-bytes"
            with patch.object(cv2.FaceDetectorYN, "create", side_effect=cv2.error("simulated onnx fail")):
                self.assertIsNone(runtime._detect_yunet_landmarks_256(self.rgb))
                align_info = runtime._estimate_ffhq_alignment(self.rgb, self.mask, np.ones((256, 256), dtype=bool))
                self.assertFalse(align_info["applied"])

                class ZeroToy:
                    def eval(self): return self
                    def requires_grad_(self, _v): return self
                    def __call__(self, x, *, w, adain): return (torch.zeros_like(x),)

                toy = runtime.CompletionAdapter(ZeroToy())
                with patch.object(runtime, "load_frozen_cpu_completion", return_value=toy):
                    out = runtime.complete(self.rgb, self.mask)
                self.assertFalse(out["metadata"]["ffhq_alignment"]["applied"])
                self.assertTrue(np.array_equal(out["output_rgb"][self.mask == 0], self.rgb[self.mask == 0]))
        finally:
            runtime._YUNET_BYTES_CACHE = old_cache

    def test_nearly_hidden_face_refuses_before_loading(self):
        mask = np.ones_like(self.mask)
        with patch.object(runtime, "load_frozen_cpu_completion", side_effect=AssertionError("must not load")):
            with self.assertRaises(runtime.CompletionRefused):
                runtime.complete(self.rgb, mask)

    def test_png_rounding_and_outside_bytes_are_explicit(self):
        completed = np.full_like(self.rgb, .5, dtype=np.float32)
        final = runtime.encode_output(self.rgb, self.mask, completed)
        self.assertTrue(np.all(final[self.mask != 0] == 128))
        self.assertTrue(np.array_equal(final[self.mask == 0], self.rgb[self.mask == 0]))
        completed[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            runtime.encode_output(self.rgb, self.mask, completed)

    def test_adapter_matches_retained_math_and_uses_only_active_batch_members(self):
        import torch
        from torch.nn import functional as F

        class PlainToy:
            def __init__(self): self.calls = 0
            def eval(self): return self
            def requires_grad_(self, _value): return self
            def __call__(self, x, *, w, adain):
                self.calls += 1
                self.seen = x.clone()
                self.w, self.adain = w, adain
                return (x * .25,)

        images = torch.from_numpy(np.stack([self.rgb, self.rgb])).permute(0, 3, 1, 2).float() / 255
        masks = torch.from_numpy(np.stack([np.zeros_like(self.mask), self.mask]))[:, None].float()
        net = PlainToy(); adapter = runtime.CompletionAdapter(net)
        events = []
        actual = adapter(images, masks, forward_event=events.append)
        active = masks.sum((1, 2, 3)) > 0
        visible = 1 - masks[active]
        support = F.interpolate(visible, size=(512, 512), mode="bilinear", align_corners=False)
        x = F.interpolate(images[active] * visible, size=(512, 512), mode="bilinear", align_corners=False)
        x = x / support.clamp_min(1e-8)
        m = F.interpolate(masks[active], size=(512, 512), mode="nearest")
        x = (x * (1 - m) + m) * 2 - 1
        generated = ((x * .25 + 1) / 2).clamp(0, 1)
        generated = F.interpolate(generated, size=(256, 256), mode="bilinear", align_corners=False)
        expected = images.clone()
        expected[active] = images[active] * (1 - masks[active]) + generated * masks[active]
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(net.seen, x))
        self.assertEqual(net.calls, 1)
        self.assertEqual((net.w, net.adain), (1, False))
        self.assertEqual(events, ["entered", "returned"])
        self.assertTrue(torch.equal(actual[0], images[0]))

    def test_covered_rgb_cannot_leak_into_visible_interpolation_context(self):
        import torch
        class Capture:
            def eval(self): return self
            def requires_grad_(self, _value): return self
            def __call__(self, x, **_kwargs): self.input = x.clone(); return (torch.zeros_like(x),)
        first = self.rgb.copy(); second = self.rgb.copy()
        first[self.mask != 0] = 0; second[self.mask != 0] = 255
        seen = []
        for rgb in (first, second):
            net = Capture(); adapter = runtime.CompletionAdapter(net)
            adapter(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255,
                    torch.from_numpy(self.mask)[None, None].float())
            seen.append(net.input)
        self.assertTrue(torch.equal(*seen))

    def test_local_staging_preserves_wrong_existing_files(self):
        raw = b"toy safe asset"
        entry = {"filename": "toy.pth", "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder); source = base / "source"; source.write_bytes(raw)
            models = base / "models"
            with patch.object(assets, "load_manifest", return_value={"assets": {"toy": entry}}):
                installed = assets.stage_local("toy", source, model_dir=models)
                self.assertEqual(installed.read_bytes(), raw)
                installed.write_bytes(b"keep this failed asset")
                with self.assertRaises(assets.CompletionAssetError):
                    assets.stage_local("toy", source, model_dir=models)
                self.assertEqual(installed.read_bytes(), b"keep this failed asset")


class CompletionWorkerTests(unittest.TestCase):
    def prepare(self, base, full=False):
        rgb = np.full((256, 256, 3), [17, 99, 205], np.uint8)
        mask = np.full((256, 256), 255 if full else 0, np.uint8)
        Image.fromarray(rgb).save(base / "input.png")
        Image.fromarray(mask).save(base / "mask.png")
        request = {"input_path": "input.png", "mask_path": "mask.png", "output_dir": "output",
                   "prepared_bounds": [0, 0, 256, 256]}
        return request, rgb

    def test_empty_request_replays_four_fields_without_model(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder); request, rgb = self.prepare(base)
            result = worker.run_request(request, request_root=base)
            self.assertTrue(result["complete"])
            self.assertEqual(result["metadata"]["model_id"], "completion_r2")
            self.assertEqual(result["metadata"]["neural_attempts"], 0)
            self.assertEqual(result["metadata"]["neural_returns"], 0)
            with Image.open(result["png_path"]) as image:
                self.assertTrue(np.array_equal(np.array(image), rgb))
            with np.load(result["stages_path"], allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"input_rgb", "removal_mask", "completed_rgb", "output_rgb"})
                self.assertTrue(np.array_equal(data["output_rgb"], rgb))
            status = json.loads((base / "output/status.json").read_text())
            self.assertEqual(status["status"], "complete")
            self.assertEqual(status["component"], "completion_r2")
            with self.assertRaises(ValueError):
                worker.run_request(request, request_root=base)

    def test_cli_refusal_is_typed_separately_from_runtime_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder); request, _ = self.prepare(base, full=True)
            (base / "request.json").write_text(json.dumps(request), encoding="utf-8")
            result = subprocess.run([sys.executable, "-B", "-m", "implementation.completion_worker",
                                     "--request", str(base / "request.json"), "--result", str(base / "result.json")],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads((base / "result.json").read_text())["status"], "refused")
            self.assertFalse((base / "output/completion.png").exists())
            self.assertEqual(json.loads((base / "output/status.json").read_text())["neural_attempts"], 0)

    def test_paths_cannot_escape_request_and_wrong_png_modes_refuse(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder); request, rgb = self.prepare(base)
            request["input_path"] = "../outside.png"
            with self.assertRaises(ValueError):
                worker.run_request(request, request_root=base)
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder); request, rgb = self.prepare(base)
            Image.fromarray(rgb).save(base / "mask.png")
            with self.assertRaises(ValueError):
                worker.run_request(request, request_root=base)


class Phase2Landmarks106AlignmentTests(unittest.TestCase):
    def _load_face1(self):
        from implementation import app as restoration
        face_path = ROOT.parent / "test_images" / "face 1 - default.jpg"
        if not face_path.is_file():
            self.skipTest("face 1 - default.jpg fixture not present")
        with Image.open(face_path) as im:
            native = np.array(im.convert("RGB"))
        return restoration.prepare_crop(native)

    def test_import_and_empty_completion_load_no_torch_or_onnxruntime(self):
        code = (
            "import sys, numpy as np; from implementation import completion_runtime as r;"
            "x = np.full((256, 256, 3), 23, np.uint8); m = np.zeros((256, 256), np.uint8);"
            "out = r.complete(x, m); assert out['metadata']['neural_calls'] == 0;"
            "assert np.array_equal(out['output_rgb'], x);"
            "assert 'torch' not in sys.modules; assert 'onnxruntime' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_2d106det_5pt_alignment_without_yunet_and_bit_exact_outside_mask(self):
        import cv2
        import torch
        from implementation import automatic_covering as ac

        rgb, observed, _, geometry = self._load_face1()
        bounds = geometry["observed_bounds_256"]
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[148:204, 88:168] = 1

        pts106 = ac._run_landmarks_106(rgb)
        self.assertIsNotNone(pts106)
        self.assertEqual(pts106.shape, (106, 2))
        pts5 = ac.landmarks_5pt_from_106(pts106)
        self.assertIsNotNone(pts5)
        self.assertEqual(pts5.shape, (5, 2))
        self.assertEqual(pts5.dtype, np.float32)

        rot_mat = cv2.getRotationMatrix2D((127.5, 127.5), 16.0, 1.0)
        rolled = cv2.warpAffine(rgb, rot_mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        with patch.object(runtime, "_detect_yunet_landmarks_256", side_effect=AssertionError("YuNet must not run when 2d106det succeeds")):
            orig_info = runtime._estimate_ffhq_alignment(rgb, removal, observed)
            self.assertTrue(orig_info["applied"])
            canonical_rgb = cv2.warpAffine(
                rgb, orig_info["matrix"], (256, 256), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            canonical_info = runtime._estimate_ffhq_alignment(canonical_rgb, removal, observed)
            self.assertFalse(canonical_info["applied"])

            rolled_info = runtime._estimate_ffhq_alignment(rolled, removal, observed)
            self.assertTrue(rolled_info["applied"])
            self.assertGreaterEqual(abs(rolled_info["roll_deg"]), 10.0)
            self.assertGreaterEqual(rolled_info["anchors_used"], 2)

            class ZeroToy:
                def eval(self): return self
                def requires_grad_(self, _v): return self
                def __call__(self, x, *, w, adain): return (torch.zeros_like(x),)

            toy = runtime.CompletionAdapter(ZeroToy())
            with patch.object(runtime, "load_frozen_cpu_completion", return_value=toy):
                res = runtime.complete(rolled, removal, prepared_bounds=bounds)
        self.assertEqual(res["metadata"]["neural_calls"], 1)
        self.assertTrue(res["metadata"]["ffhq_alignment"]["applied"])
        self.assertTrue(np.array_equal(res["output_rgb"][removal == 0], rolled[removal == 0]))
        expected_f = rolled.astype(np.float32) / np.float32(255.0)
        self.assertTrue(np.array_equal(res["completed_rgb"][removal == 0], expected_f[removal == 0]))

    def test_alignment_falls_back_cleanly_to_yunet_when_2d106det_unavailable(self):
        import cv2
        import torch
        from implementation import automatic_covering as ac

        rgb, observed, _, geometry = self._load_face1()
        bounds = geometry["observed_bounds_256"]
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[148:204, 88:168] = 1
        rot_mat = cv2.getRotationMatrix2D((127.5, 127.5), 16.0, 1.0)
        rolled = cv2.warpAffine(rgb, rot_mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        class ZeroToy:
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain): return (torch.zeros_like(x),)

        toy = runtime.CompletionAdapter(ZeroToy())
        with patch.object(ac, "_run_landmarks_106", return_value=None), \
             patch.object(runtime, "_detect_yunet_landmarks_256", wraps=runtime._detect_yunet_landmarks_256) as yunet_spy, \
             patch.object(runtime, "load_frozen_cpu_completion", return_value=toy):
            info = runtime._estimate_ffhq_alignment(rolled, removal, observed)
            self.assertTrue(info["applied"])
            self.assertGreaterEqual(abs(info["roll_deg"]), 10.0)
            self.assertGreaterEqual(yunet_spy.call_count, 1)

            res = runtime.complete(rolled, removal, prepared_bounds=bounds)
        self.assertTrue(res["metadata"]["ffhq_alignment"]["applied"])
        self.assertTrue(np.array_equal(res["output_rgb"][removal == 0], rolled[removal == 0]))
        expected_f = rolled.astype(np.float32) / np.float32(255.0)
        self.assertTrue(np.array_equal(res["completed_rgb"][removal == 0], expected_f[removal == 0]))


class Phase3AdaptiveCompletionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)
        self.mask = np.zeros((256, 256), dtype=np.uint8)
        self.mask[140:200, 96:160] = 1
        self.observed = np.ones((256, 256), dtype=bool)

    def test_monochrome_guard_removes_tint_on_bw_and_preserves_color_and_outside_bytes(self):
        import cv2

        # 1. Grayscale / B&W portrait with strong pink/orange hallucinated chroma inside mask.
        bw_rgb = np.full((256, 256, 3), (128, 128, 128), dtype=np.uint8)
        bw_rgb[:, :128] = (110, 110, 110)
        bw_gen = bw_rgb.astype(np.float32) / np.float32(255.0)
        bw_gen[self.mask != 0] = np.array([215, 125, 115], dtype=np.float32) / np.float32(255.0)

        guarded = runtime._apply_monochrome_guard(bw_rgb, bw_gen, self.mask, self.observed)
        self.assertEqual(guarded.dtype, np.float32)
        orig_bw_f = bw_rgb.astype(np.float32) / np.float32(255.0)
        self.assertTrue(np.array_equal(guarded[self.mask == 0], orig_bw_f[self.mask == 0]))
        encoded = runtime.encode_output(bw_rgb, self.mask, guarded)
        self.assertTrue(np.array_equal(encoded[self.mask == 0], bw_rgb[self.mask == 0]))
        replay = np.rint(guarded * np.float32(255.0)).clip(0, 255).astype(np.uint8)
        replay[self.mask == 0] = bw_rgb[self.mask == 0]
        self.assertTrue(np.array_equal(encoded, replay))

        lab_before = cv2.cvtColor(
            np.rint(bw_gen * np.float32(255.0)).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB
        ).astype(np.float32)
        lab_after = cv2.cvtColor(encoded, cv2.COLOR_RGB2LAB).astype(np.float32)
        chroma_before = float(np.hypot(lab_before[..., 1][self.mask != 0] - 128.0, lab_before[..., 2][self.mask != 0] - 128.0).mean())
        chroma_after = float(np.hypot(lab_after[..., 1][self.mask != 0] - 128.0, lab_after[..., 2][self.mask != 0] - 128.0).mean())
        self.assertGreater(chroma_before, 25.0)
        self.assertLess(chroma_after, 6.0)

        # Full _blend_inside_mask also invokes monochrome guard and stays bit-exact outside mask.
        blended_bw = runtime._blend_inside_mask(bw_rgb, bw_gen, self.mask, self.observed)
        self.assertTrue(np.array_equal(blended_bw[self.mask == 0], orig_bw_f[self.mask == 0]))
        blended_bw_u8 = runtime.encode_output(bw_rgb, self.mask, blended_bw)
        lab_blended = cv2.cvtColor(blended_bw_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        chroma_blended = float(np.hypot(lab_blended[..., 1][self.mask != 0] - 128.0, lab_blended[..., 2][self.mask != 0] - 128.0).mean())
        self.assertLess(chroma_blended, 6.0)

        # 2. Color portrait: monochrome guard must be a strict no-op!
        color_gen = self.rgb.astype(np.float32) / np.float32(255.0)
        color_gen[self.mask != 0] = np.array([200, 130, 110], dtype=np.float32) / np.float32(255.0)
        color_after = runtime._apply_monochrome_guard(self.rgb, color_gen, self.mask, self.observed)
        self.assertTrue(np.array_equal(color_after, color_gen))

    def test_max_passes_3_early_stops_at_q1_threshold_and_on_missing_evaluator(self):
        import torch

        class CountingToy:
            def __init__(self):
                self.calls = 0
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                self.calls += 1
                return (torch.zeros_like(x),)

        net = CountingToy()
        adapter = runtime.CompletionAdapter(net)
        events = []
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(
                 runtime,
                 "_score_completion_candidate",
                 return_value=(82, {"score_0_100": 82, "factors": {"occluder_clear": 90}}, 0.71),
             ):
            res = runtime.complete(self.rgb, self.mask, forward_event=events.append, max_passes=3, q_threshold=78)

        self.assertEqual(net.calls, 1)
        self.assertEqual(res["metadata"]["neural_calls"], 1)
        self.assertEqual(events, ["entered", "returned"])
        rerank = res["metadata"]["adaptive_rerank"]
        self.assertTrue(rerank["enabled"])
        self.assertTrue(rerank["early_stopped"])
        self.assertEqual(rerank["passes"], 1)
        self.assertEqual(rerank["chosen"], "base_w1")
        self.assertEqual(rerank["pass1_Q"], 82)
        self.assertEqual(rerank["best_Q"], 82)
        self.assertTrue(np.array_equal(res["output_rgb"][self.mask == 0], self.rgb[self.mask == 0]))

        # Missing / failing evaluator degrades cleanly after Pass 1 (Q_1 is None -> early exit).
        net2 = CountingToy()
        adapter2 = runtime.CompletionAdapter(net2)
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter2), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch("implementation.automatic_covering.evaluate_completion_quality", side_effect=RuntimeError("ort missing")):
            res2 = runtime.complete(self.rgb, self.mask, max_passes=3, q_threshold=78)
        self.assertEqual(net2.calls, 1)
        self.assertEqual(res2["metadata"]["neural_calls"], 1)
        self.assertTrue(res2["metadata"]["adaptive_rerank"]["early_stopped"])
        self.assertIsNone(res2["metadata"]["adaptive_rerank"]["pass1_Q"])

    def test_max_passes_3_reranks_candidates_selects_best_and_returns_winner_artifacts(self):
        import torch

        class MultiPassToy:
            def __init__(self):
                self.calls = 0
                self.values = [-0.6, 0.5, 0.0]
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                val = self.values[min(self.calls, len(self.values) - 1)]
                self.calls += 1
                return (torch.full_like(x, val),)

        # Small/medium mask (<15%) triggers Pass 1 base_w1 -> Pass 2 d3_w1 -> Pass 3 mild_sw07_d3.
        net = MultiPassToy()
        adapter = runtime.CompletionAdapter(net)
        scores = [
            (61, {"score_0_100": 61, "factors": {"occluder_clear": 70}}, 0.50),
            (75, {"score_0_100": 75, "factors": {"occluder_clear": 80}}, 0.65),
            (68, {"score_0_100": 68, "factors": {"occluder_clear": 75}}, 0.60),
        ]
        events = []
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_score_completion_candidate", side_effect=scores):
            res = runtime.complete(self.rgb, self.mask, forward_event=events.append, max_passes=3, q_threshold=78)

        self.assertEqual(net.calls, 3)
        self.assertEqual(res["metadata"]["neural_calls"], 3)
        self.assertEqual(events, ["entered", "returned"] * 3)
        rerank = res["metadata"]["adaptive_rerank"]
        self.assertFalse(rerank["early_stopped"])
        self.assertEqual(rerank["passes"], 3)
        self.assertEqual(rerank["chosen"], "d3_w1")
        self.assertEqual(rerank["best_Q"], 75)
        self.assertEqual([c["config"] for c in rerank["candidates"]], ["base_w1", "d3_w1", "mild_sw07_d3"])
        # Winner raw512 must match Pass 2's output (0.5), NOT Pass 3's (0.0)!
        self.assertTrue(np.allclose(res["raw512"], 0.5, atol=1e-6))
        self.assertEqual(res["input512"].shape, (1, 3, 512, 512))
        # Outside-mask bit-exact in both uint8 & float32, and PNG replay exact.
        orig_f = self.rgb.astype(np.float32) / np.float32(255.0)
        self.assertTrue(np.array_equal(res["output_rgb"][self.mask == 0], self.rgb[self.mask == 0]))
        self.assertTrue(np.array_equal(res["completed_rgb"][self.mask == 0], orig_f[self.mask == 0]))
        self.assertTrue(np.array_equal(runtime.encode_output(self.rgb, self.mask, res["completed_rgb"]), res["output_rgb"]))

        # Large mask (>=15%) + occluder_clear < 65 triggers prog_from_c2, plus FIQA tie-break within 1 Q pt.
        big_mask = np.zeros((256, 256), dtype=np.uint8)
        big_mask[115:215, 70:186] = 1  # ~17.7%
        net_prog = MultiPassToy()
        adapter_prog = runtime.CompletionAdapter(net_prog)
        prog_scores = [
            (58, {"score_0_100": 58, "factors": {"occluder_clear": 50}}, 0.45),
            (72, {"score_0_100": 72, "factors": {"occluder_clear": 55}}, 0.40),
            (71, {"score_0_100": 71, "factors": {"occluder_clear": 80}}, 0.90),  # 71 + 5*0.9 = 75.5 > 72 + 5*0.4 = 74.0
        ]
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter_prog), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_score_completion_candidate", side_effect=prog_scores):
            res_prog = runtime.complete(self.rgb, big_mask, max_passes=3, q_threshold=78)
        self.assertEqual([c["config"] for c in res_prog["metadata"]["adaptive_rerank"]["candidates"]],
                         ["base_w1", "d3_w1", "prog_from_c2"])
        self.assertEqual(res_prog["metadata"]["adaptive_rerank"]["chosen"], "prog_from_c2")
        self.assertTrue(np.allclose(res_prog["raw512"], 0.0, atol=1e-6))
        self.assertTrue(np.array_equal(res_prog["output_rgb"][big_mask == 0], self.rgb[big_mask == 0]))

        # Large mask (>=15%, e.g. 21%) with high occluder_clear unlocks large_sw_adain (no longer locked to d6_w1).
        huge_mask = np.zeros((256, 256), dtype=np.uint8)
        huge_mask[105:220, 68:188] = 1  # ~21.0%
        net_large = MultiPassToy()
        adapter_large = runtime.CompletionAdapter(net_large)
        large_scores = [
            (60, {"score_0_100": 60, "factors": {"occluder_clear": 80}}, 0.50),
            (64, {"score_0_100": 64, "factors": {"occluder_clear": 82}}, 0.52),
            (76, {"score_0_100": 76, "factors": {"occluder_clear": 85}}, 0.60),
        ]
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter_large), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_score_completion_candidate", side_effect=large_scores):
            res_large = runtime.complete(self.rgb, huge_mask, max_passes=3, q_threshold=78)
        self.assertEqual([c["config"] for c in res_large["metadata"]["adaptive_rerank"]["candidates"]],
                         ["base_w1", "d3_w1", "large_sw_adain"])
        self.assertEqual(res_large["metadata"]["adaptive_rerank"]["chosen"], "large_sw_adain")

    def test_attach_r2_hooks_modifies_adain_and_sft_and_cleans_up_on_error(self):
        import torch
        from torch import nn

        class FuseToy(nn.Module):
            def forward(self, enc_feat, dec_feat):
                return dec_feat + enc_feat

        class HookableNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Module()
                self.encoder.blocks = nn.ModuleList([nn.Identity()])
                self.generator = nn.Module()
                self.generator.blocks = nn.ModuleList([nn.Identity()])
                self.fuse_convs_dict = nn.ModuleDict({"32": FuseToy(), "64": FuseToy(), "128": FuseToy()})
                self.last_gen_in = None
                self.should_fail = False

            def forward(self, lq, quant, enc32, dec32):
                _ = self.encoder.blocks[-1](lq)
                g_out = self.generator.blocks[0](quant)
                self.last_gen_in = g_out.clone()
                if self.should_fail:
                    raise RuntimeError("simulated forward boom")
                fused = self.fuse_convs_dict["32"](enc32, dec32)
                return g_out, fused

        net = HookableNet().eval()
        mask512 = torch.zeros((1, 1, 512, 512), dtype=torch.float32)
        mask512[:, :, 256:448, 128:384] = 1.0  # masked region in lower half

        lq = torch.full((1, 4, 16, 16), 2.0)
        lq[:, :, :, ::2] = 4.0
        quant = torch.full((1, 4, 16, 16), -1.0)
        quant[:, :, :, ::2] = -0.5
        enc32 = torch.ones((1, 4, 32, 32))
        dec32 = torch.zeros((1, 4, 32, 32))

        base_g, base_f = net(lq, quant, enc32, dec32)
        cfg = runtime.HookConfig("test_hooks", w_in_32=0.50, w_in_64=0.70, w_in_128=0.55, adain_alpha=0.5)
        with runtime.attach_r2_hooks(net, mask512, cfg):
            hooked_g, hooked_f = net(lq, quant, enc32, dec32)

        # AdaIN moved generator input toward lq visible statistics.
        self.assertFalse(torch.allclose(base_g, hooked_g))
        self.assertGreater(float(hooked_g.mean()), float(base_g.mean()))
        # SFT attenuated residual inside mask (down near 0.5) while keeping unmasked region near 1.0.
        self.assertAlmostEqual(float(hooked_f[0, 0, 2, 2].item()), 1.0, places=3)
        self.assertAlmostEqual(float(hooked_f[0, 0, 22, 16].item()), 0.5, places=3)
        # All hooks removed after clean exit.
        self.assertEqual(len(net.encoder.blocks[-1]._forward_hooks), 0)
        self.assertEqual(len(net.generator.blocks[0]._forward_pre_hooks), 0)
        for mod in net.fuse_convs_dict.values():
            self.assertEqual(len(mod._forward_hooks), 0)

        # Hooks MUST be removed even when forward raises RuntimeError!
        net.should_fail = True
        with self.assertRaisesRegex(RuntimeError, "simulated forward boom"):
            with runtime.attach_r2_hooks(net, mask512, cfg):
                net(lq, quant, enc32, dec32)
        self.assertEqual(len(net.encoder.blocks[-1]._forward_hooks), 0)
        self.assertEqual(len(net.generator.blocks[0]._forward_pre_hooks), 0)
        for mod in net.fuse_convs_dict.values():
            self.assertEqual(len(mod._forward_hooks), 0)

        # Bare toy module without encoder/generator/fuse_convs_dict degrades cleanly.
        with runtime.attach_r2_hooks(nn.Identity(), mask512, cfg):
            pass

    def test_max_passes_validation_rejects_invalid_values(self):
        for bad in (0, 4, -1, True, False, "3", 1.5, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    runtime.complete(self.rgb, np.zeros_like(self.mask), max_passes=bad)

    def test_completion_worker_enforces_max_passes_bounds_and_multipass(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            Image.fromarray(self.rgb).save(base / "input.png")
            Image.fromarray((self.mask * 255).astype(np.uint8)).save(base / "mask.png")

            for bad in (0, 4, True, "3"):
                req_bad = {
                    "input_path": "input.png",
                    "mask_path": "mask.png",
                    "output_dir": f"out_bad_{type(bad).__name__}_{bad}",
                    "prepared_bounds": [0, 0, 256, 256],
                    "max_passes": bad,
                }
                with self.assertRaises(ValueError):
                    worker.run_request(req_bad, request_root=base)

            def fake_complete_two(rgb, mask, bounds, *, forward_event=None, max_passes=1):
                for _ in range(2):
                    forward_event("entered")
                    forward_event("returned")
                return {
                    "output_rgb": rgb.copy(),
                    "completed_rgb": rgb.astype(np.float32) / np.float32(255.0),
                    "raw512": None,
                    "input512": None,
                    "metadata": {**runtime.model_contract(), "neural_calls": 2, "prepared_bounds": bounds},
                }

            req_ok = {
                "input_path": "input.png",
                "mask_path": "mask.png",
                "output_dir": "out_ok",
                "prepared_bounds": [0, 0, 256, 256],
                "max_passes": 2,
            }
            with patch.object(runtime, "complete", side_effect=fake_complete_two):
                res = worker.run_request(req_ok, request_root=base)
            self.assertTrue(res["complete"])
            self.assertEqual(res["metadata"]["neural_attempts"], 2)
            self.assertEqual(res["metadata"]["neural_returns"], 2)
            self.assertEqual(res["metadata"]["neural_calls"], 2)

            def fake_complete_overflow(rgb, mask, bounds, *, forward_event=None, max_passes=1):
                for _ in range(3):
                    forward_event("entered")
                    forward_event("returned")
                return {}

            req_over = {
                "input_path": "input.png",
                "mask_path": "mask.png",
                "output_dir": "out_overflow",
                "prepared_bounds": [0, 0, 256, 256],
                "max_passes": 2,
            }
            with patch.object(runtime, "complete", side_effect=fake_complete_overflow):
                with self.assertRaisesRegex(ValueError, "2 R2 forwards maximum"):
                    worker.run_request(req_over, request_root=base)

    def test_import_and_empty_completion_with_max_passes_3_load_no_torch_or_onnxruntime(self):
        code = (
            "import sys, numpy as np; from implementation import completion_runtime as r;"
            "import implementation.completion_worker;"
            "x = np.full((256, 256, 3), 29, np.uint8); m = np.zeros((256, 256), np.uint8);"
            "out = r.complete(x, m, max_passes=3); assert out['metadata']['neural_calls'] == 0;"
            "assert np.array_equal(out['output_rgb'], x);"
            "assert 'torch' not in sys.modules; assert 'onnxruntime' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_umeyama_2pt_eye_alignment_never_reflects_upside_down(self):
        """Rank-1 2-point eye-only Umeyama must always return a proper SO(2) rotation (det > 0)."""
        dst_2pt = runtime._FFHQ_5PT_256[:2].copy()
        eye_mid_dst = dst_2pt.mean(axis=0)
        for deg in (-30, -18, -11.5, -6, 0, 6, 11.5, 18, 30):
            rad = np.radians(deg)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            rot_in = np.array([[c, -s], [s, c]], dtype=np.float32)
            for scale in (0.85, 1.0, 1.135, 1.25):
                for shift in ((-18.0, 12.0), (0.0, 0.0), (14.0, -20.0)):
                    shift_v = np.array(shift, dtype=np.float32)
                    src_2pt = ((dst_2pt - eye_mid_dst) / scale) @ rot_in.T + eye_mid_dst + shift_v
                    mat = runtime._umeyama_similarity(src_2pt, dst_2pt)
                    self.assertIsNotNone(mat)
                    det = float(np.linalg.det(mat[:, :2]))
                    self.assertGreater(det, 0.0, f"Reflection detected (det={det}) at deg={deg}, scale={scale}")
                    # Endpoint reprojection must be exact.
                    ones = np.ones((2, 1), dtype=np.float32)
                    proj = np.hstack([src_2pt, ones]) @ mat.T
                    err = float(np.linalg.norm(proj - dst_2pt, axis=1).max())
                    self.assertLess(err, 1e-3, f"Reprojection error {err} too high")
                    # A chin/mouth point located anatomically below the eyes must remain BELOW eyes after warp!
                    src_chin = (np.array([[0.0, 65.0]], dtype=np.float32) / scale) @ rot_in.T + eye_mid_dst + shift_v
                    mapped_chin = np.hstack([src_chin, np.ones((1, 1), dtype=np.float32)]) @ mat.T
                    self.assertGreater(
                        float(mapped_chin[0, 1]),
                        float(eye_mid_dst[1]) + 40.0,
                        f"Face flipped upside down at deg={deg}, scale={scale}: chin y={mapped_chin[0, 1]}",
                    )


class Phase4CompletionRuntimeUpgradeTests(unittest.TestCase):
    def _make_eye_and_rim_scene(self, *, with_kn95: bool = False, touch_bridge: bool = False):
        import cv2

        rgb = np.full((256, 256, 3), (195, 155, 130), dtype=np.uint8)
        # Draw visible sclera + dark iris/pupil inside left and right eye zones.
        for cx in (96, 160):
            cv2.ellipse(rgb, (cx, 118), (11, 6), 0, 0, 360, (242, 242, 242), -1)
            cv2.circle(rgb, (cx, 118), 5, (14, 12, 12), -1)

        # Draw 2-3px thin dark glasses frame loop around both eyes + nose bridge.
        rim = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(rim, (72, 102), (118, 134), 1, thickness=2)
        cv2.rectangle(rim, (138, 102), (184, 134), 1, thickness=2)
        cv2.line(rim, (118, 114), (138, 114), 1, thickness=2)
        rgb[rim != 0] = (20, 20, 22)

        mask = rim.copy()
        solid_expected = np.zeros((256, 256), dtype=np.uint8)
        if with_kn95:
            solid_expected[148:218, 76:180] = 1
            rgb[solid_expected != 0] = (240, 240, 244)
            mask |= solid_expected
            if touch_bridge:
                # Connect thin rim bottom at nose bridge to KN95 top edge.
                cv2.line(mask, (128, 114), (128, 148), 1, thickness=2)
                rgb[115:148, 127:130] = (25, 25, 28)

        seg = np.ones((256, 256), dtype=np.uint8)  # skin=1
        for cx in (96, 160):
            cv2.ellipse(seg, (cx, 118), (12, 7), 0, 0, 360, 4 if cx < 128 else 5, -1)
        return rgb, mask, rim, solid_expected, seg

    def test_thin_rim_decoupling_preserves_eyes_bit_exact_and_blocks_iris_bleed(self):
        import torch

        rgb, rim_mask, _, _, seg = self._make_eye_and_rim_scene(with_kn95=False)
        observed = np.ones((256, 256), dtype=bool)

        thin, solid = runtime._split_thin_rim_components(rim_mask)
        self.assertTrue(np.array_equal(thin, rim_mask))
        self.assertFalse(solid.any())

        eye_protect = runtime._build_eye_protect_mask(rgb, thin, observed, seg=seg)
        # Both irises must be protected so skin-only local inpaint never samples dark iris pixels.
        self.assertTrue(eye_protect[118, 96])
        self.assertTrue(eye_protect[118, 160])
        self.assertFalse((eye_protect & (thin != 0)).any())

        cleaned_rgb, cleaned_f = runtime._remove_thin_rim_local(rgb, thin, observed, seg=seg)
        # Outside thin rim (including all iris/sclera/lash pixels) MUST be 100% bit-exact.
        self.assertTrue(np.array_equal(cleaned_rgb[thin == 0], rgb[thin == 0]))
        self.assertTrue(np.array_equal(cleaned_f[thin == 0], (rgb.astype(np.float32) / np.float32(255.0))[thin == 0]))
        # Thin rim pixels should be filled with warm skin (~195, 155, 130), NOT dark frame (20) or dark iris (14).
        self.assertGreater(float(cleaned_rgb[thin != 0, 0].mean()), 170.0)
        self.assertGreater(float(cleaned_rgb[thin != 0, 1].mean()), 130.0)

        class CaptureToy:
            def __init__(self):
                self.calls = 0
                self.seen_masks = []
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                self.calls += 1
                self.seen_masks.append(x.clone())
                return (torch.full_like(x, -0.9),)  # dark garbage R2 output must NOT corrupt thin-rim output

        net = CaptureToy()
        adapter = runtime.CompletionAdapter(net)
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_try_bisenet_seg_256", return_value=seg), \
             patch.object(runtime, "_score_completion_candidate", return_value=(85, {"score_0_100": 85}, 0.7)):
            res = runtime.complete(rgb, rim_mask, max_passes=3, q_threshold=78)

        # Single non-dilated call upholds worker/API neural_calls>=1 while returning exact eye-safe local removal.
        self.assertEqual(net.calls, 1)
        self.assertEqual(res["metadata"]["neural_calls"], 1)
        self.assertTrue(res["metadata"]["thin_rim_decoupled"]["thin_rim_only"])
        self.assertEqual(res["metadata"]["adaptive_rerank"]["chosen"], "thin_rim_local")
        self.assertTrue(np.array_equal(res["output_rgb"][rim_mask == 0], rgb[rim_mask == 0]))
        self.assertGreater(float(res["output_rgb"][rim_mask != 0, 0].mean()), 170.0)
        self.assertTrue(np.array_equal(runtime.encode_output(rgb, rim_mask, res["completed_rgb"]), res["output_rgb"]))

    def test_thin_rim_plus_kn95_decouples_before_r2_and_never_dilates_over_eyes(self):
        import torch

        for touch_bridge in (False, True):
            with self.subTest(touch_bridge=touch_bridge):
                rgb, mask, rim, solid_expected, seg = self._make_eye_and_rim_scene(
                    with_kn95=True, touch_bridge=touch_bridge
                )
                thin, solid = runtime._split_thin_rim_components(mask)
                # Partition must be exact and disjoint.
                self.assertFalse(((thin != 0) & (solid != 0)).any())
                self.assertTrue(np.array_equal((thin | solid), mask))
                self.assertGreater(int((thin & rim).sum()), int(0.85 * int(rim.sum())))
                self.assertGreater(int((solid & solid_expected).sum()), int(0.95 * int(solid_expected.sum())))

                seen_adapter_masks = []

                class SpyAdapter(runtime.CompletionAdapter):
                    def __call__(self, image, m, forward_event=None, *, hook_cfg=None, skin_mask=None):
                        seen_adapter_masks.append(m[0, 0].detach().cpu().numpy().copy())
                        return super().__call__(image, m, forward_event=forward_event, hook_cfg=hook_cfg, skin_mask=skin_mask)

                class SkinToy:
                    def eval(self): return self
                    def requires_grad_(self, _v): return self
                    def __call__(self, x, *, w, adain):
                        # Output warm skin in [-1, 1]
                        out = torch.zeros_like(x)
                        out[:, 0] = 0.50
                        out[:, 1] = 0.20
                        out[:, 2] = 0.02
                        return (out,)

                adapter = SpyAdapter(SkinToy())
                scores = [
                    (60, {"score_0_100": 60, "factors": {"occluder_clear": 80}}, 0.5),
                    (65, {"score_0_100": 65, "factors": {"occluder_clear": 82}}, 0.5),
                    (82, {"score_0_100": 82, "factors": {"occluder_clear": 88}}, 0.7),
                ]
                with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
                     patch.object(runtime, "_try_bisenet_seg_256", return_value=seg), \
                     patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
                     patch.object(runtime, "_score_completion_candidate", side_effect=scores):
                    res = runtime.complete(rgb, mask, max_passes=3, q_threshold=78)

                # R2 must NEVER receive thin upper-eye rim pixels in its mask, and eyes must stay untouched!
                self.assertEqual(len(seen_adapter_masks), 3)
                for m_seen in seen_adapter_masks:
                    self.assertEqual(int((m_seen[100:136, 70:186] > 0.5).sum()), 0)
                    self.assertEqual(float(m_seen[118, 96]), 0.0)
                    self.assertEqual(float(m_seen[118, 160]), 0.0)
                self.assertTrue(res["metadata"]["thin_rim_decoupled"]["applied"])
                self.assertFalse(res["metadata"]["thin_rim_decoupled"]["thin_rim_only"])
                self.assertTrue(np.array_equal(res["output_rgb"][mask == 0], rgb[mask == 0]))

    def test_try_bisenet_seg_catches_runtime_and_native_onnx_errors(self):
        rgb = np.full((256, 256, 3), (180, 140, 120), dtype=np.uint8)
        with patch("implementation.automatic_covering._run_onnx_models", side_effect=RuntimeError("boom")):
            self.assertIsNone(runtime._try_bisenet_seg_256(rgb))
        try:
            import onnxruntime as ort
            ort_fail = getattr(ort.capi.onnxruntime_pybind11_state, "Fail", None)
        except ImportError:
            ort_fail = None
        if ort_fail is not None:
            with patch("implementation.automatic_covering._run_onnx_models", side_effect=ort_fail("native ort fail")):
                self.assertIsNone(runtime._try_bisenet_seg_256(rgb))

    def test_unilateral_symmetry_alignment_filters_masked_landmarks_and_tightens_bypass(self):
        observed = np.ones((256, 256), dtype=bool)
        rgb = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)

        # 1. Negative: when 4 of 5 landmarks are inside mask_pad (even with high score=0.99),
        # alignment MUST bypass rather than using hallucinated inside-mask landmarks!
        heavy_mask = np.zeros((256, 256), dtype=np.uint8)
        heavy_mask[95:210, 75:185] = 1
        heavy_mask[175:200, 145:175] = 0  # only right mouth corner (idx 4) visible
        fake_pts = runtime._FFHQ_5PT_256.copy()
        fake_pts[:, 0] += 10.0  # shifted
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=None), \
             patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(fake_pts, 0.99)):
            info_none = runtime._estimate_ffhq_alignment(rgb, heavy_mask, observed)
        self.assertFalse(info_none["applied"])
        self.assertEqual(info_none["anchors_used"], 0)

        # 2. Positive: unilateral 1-eye-hidden mask (left eye + left mouth hidden, right eye + nose + right mouth visible).
        # Even if hidden left eye is wildly hallucinated (+40px off!), symmetry reflection across x_mid ignores it!
        half_mask = np.zeros((256, 256), dtype=np.uint8)
        half_mask[40:230, 15:124] = 1  # left half covered
        pts_uni = runtime._FFHQ_5PT_256.copy()
        pts_uni[:, 0] += 8.0  # shifted right by 8px -> must trigger alignment (> 3.0px bypass!)
        pts_uni[0] = np.array([40.0, 60.0], dtype=np.float32)  # hallucinated masked left eye!
        pts_uni[3] = np.array([35.0, 220.0], dtype=np.float32)  # hallucinated masked left mouth!
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=None), \
             patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(pts_uni, 0.90)):
            info_uni = runtime._estimate_ffhq_alignment(rgb, half_mask, observed)
        self.assertTrue(info_uni["applied"])
        self.assertTrue(info_uni["unilateral"])
        self.assertEqual(info_uni["anchors_used"], 4)
        self.assertLess(abs(info_uni["roll_deg"]), 2.0)
        self.assertAlmostEqual(info_uni["scale"], 1.0, delta=0.05)

        # 3. Tightened canonical bypass boundary: 1.5px offset bypasses, 4.5px offset aligns.
        small_mask = np.zeros((256, 256), dtype=np.uint8)
        small_mask[170:195, 110:146] = 1
        pts_near = runtime._FFHQ_5PT_256.copy()
        pts_near[:, 0] += 1.5
        pts_shift = runtime._FFHQ_5PT_256.copy()
        pts_shift[:, 0] += 4.5
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=None):
            with patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(pts_near, 0.95)):
                self.assertFalse(runtime._estimate_ffhq_alignment(rgb, small_mask, observed)["applied"])
            with patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(pts_shift, 0.95)):
                self.assertTrue(runtime._estimate_ffhq_alignment(rgb, small_mask, observed)["applied"])

    def test_unilateral_forehead_hair_exclusion_midline_bleed_guard_and_mirror_seed(self):
        import torch
        from torch import nn

        # 1. Dark temple hair bordering top-left forehead of a white-paper half-face mask must NOT
        # darken the generated forehead via outer_roi or Telea!
        rgb = np.full((256, 256, 3), (195, 155, 130), dtype=np.uint8)
        rgb[:105, :115] = (24, 20, 18)  # dark temple hair & background
        half_mask = np.zeros((256, 256), dtype=np.uint8)
        half_mask[55:215, 36:128] = 1
        rgb[half_mask != 0] = (245, 245, 245)  # white paper inside mask
        observed = np.ones((256, 256), dtype=bool)
        seg = np.ones((256, 256), dtype=np.uint8)
        seg[:105, :115] = 17  # hair class

        generated = rgb.astype(np.float32) / np.float32(255.0)
        generated[half_mask != 0] = np.array([195, 155, 130], dtype=np.float32) / np.float32(255.0)

        blended = runtime._blend_inside_mask(rgb, generated, half_mask, observed, seg=seg)
        # Top-left generated forehead (y=60..90, x=45..95) must stay warm skin, NOT dragged dark by hair!
        forehead_mean_r = float(blended[60:90, 45:95, 0].mean())
        self.assertGreater(forehead_mean_r, 0.65)
        self.assertTrue(np.array_equal(blended[half_mask == 0], (rgb.astype(np.float32) / np.float32(255.0))[half_mask == 0]))

        # 2. Mirror-seed hook inside attach_r2_hooks reflects visible half into unilateral masked tokens.
        class MirrorToy(nn.Module):
            def __init__(self):
                super().__init__()
                self.generator = nn.Module()
                self.generator.blocks = nn.ModuleList([nn.Identity()])
            def forward(self, quant):
                return self.generator.blocks[0](quant)

        net = MirrorToy().eval()
        mask512 = torch.zeros((1, 1, 512, 512), dtype=torch.float32)
        mask512[:, :, 64:448, 0:256] = 1.0  # left half masked
        quant = torch.zeros((1, 4, 16, 16), dtype=torch.float32)
        quant[:, :, :, 8:] = 2.0  # visible right half has feature value 2.0, masked left half is 0.0
        cfg = runtime.HookConfig("unilateral_mirror_sw", mirror_seed_midline=True, codebook_prior_enabled=False)
        with runtime.attach_r2_hooks(net, mask512, cfg):
            out = net(quant)
        # Masked left side received 0.30 * 2.0 = 0.60 from mirrored right side; right side stayed 2.0!
        self.assertAlmostEqual(float(out[0, 0, 8, 2].item()), 0.60, places=4)
        self.assertAlmostEqual(float(out[0, 0, 8, 13].item()), 2.00, places=4)
        self.assertEqual(len(net.generator.blocks[0]._forward_pre_hooks), 0)

        # 3. Unilateral mask routes Pass 2 to unilateral_mirror_sw (dilate_infer_px=0).
        class UniToy:
            def __init__(self): self.calls = 0
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                self.calls += 1
                return (torch.zeros_like(x),)

        adapter = runtime.CompletionAdapter(UniToy())
        uni_scores = [
            (58, {"score_0_100": 58, "factors": {"occluder_clear": 75}}, 0.5),
            (81, {"score_0_100": 81, "factors": {"occluder_clear": 88}}, 0.7),
        ]
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_try_bisenet_seg_256", return_value=seg), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_score_completion_candidate", side_effect=uni_scores):
            res_uni = runtime.complete(rgb, half_mask, max_passes=3, q_threshold=78)
        self.assertEqual([c["config"] for c in res_uni["metadata"]["adaptive_rerank"]["candidates"]],
                         ["base_w1", "unilateral_mirror_sw"])
        self.assertEqual(res_uni["metadata"]["adaptive_rerank"]["chosen"], "unilateral_mirror_sw")
        self.assertTrue(np.array_equal(res_uni["output_rgb"][half_mask == 0], rgb[half_mask == 0]))

    def test_anatomical_veto_blocks_early_stop_and_ranks_non_vetoed_strictly_above_vetoed(self):
        import torch

        rgb = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)
        kn95_mask = np.zeros((256, 256), dtype=np.uint8)
        kn95_mask[115:220, 68:188] = 1  # ~19.2%

        class ThreePassToy:
            def __init__(self):
                self.calls = 0
                self.vals = [-0.4, 0.2, 0.6]
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                v = self.vals[min(self.calls, len(self.vals) - 1)]
                self.calls += 1
                return (torch.full_like(x, v),)

        # Pass 1 has Q=88 (>=78!) BUT anatomical_veto=True -> MUST NOT early-stop!
        # Pass 2 also vetoed (Q=85, veto=True) -> MUST run Pass 3 (large_sw_adain)!
        # Pass 3 non-vetoed with lower raw Q=62 -> MUST WIN over vetoed Pass 1 (88) & Pass 2 (85)!
        net = ThreePassToy()
        adapter = runtime.CompletionAdapter(net)
        scores = [
            (88, {"score_0_100": 88, "anatomical_veto": True, "veto_reasons": ["missing_mouth"],
                  "factors": {"occluder_clear": 55}}, 0.90),
            (85, {"score_0_100": 85, "anatomical_veto": True, "veto_reasons": ["missing_nose"],
                  "factors": {"occluder_clear": 58}}, 0.85),
            (62, {"score_0_100": 62, "anatomical_veto": False, "veto_reasons": [],
                  "factors": {"occluder_clear": 82}}, 0.55),
        ]
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_try_bisenet_seg_256", return_value=None), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_score_completion_candidate", side_effect=scores):
            res = runtime.complete(rgb, kn95_mask, max_passes=3, q_threshold=78)

        self.assertEqual(net.calls, 3)
        rerank = res["metadata"]["adaptive_rerank"]
        self.assertFalse(rerank["early_stopped"])
        self.assertEqual([c["config"] for c in rerank["candidates"]], ["base_w1", "d3_w1", "large_sw_adain"])
        self.assertEqual(rerank["chosen"], "large_sw_adain")
        self.assertEqual(rerank["best_Q"], 62)
        self.assertTrue(rerank["candidates"][0]["anatomical_veto"])
        self.assertEqual(rerank["candidates"][0]["veto_reasons"], ["missing_mouth"])
        self.assertFalse(rerank["candidates"][2]["anatomical_veto"])
        self.assertTrue(np.allclose(res["raw512"], 0.6, atol=1e-6))

    def test_skin_matched_masked_adain_uses_visible_skin_only(self):
        import torch
        from torch import nn

        class SkinAdainNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Module()
                self.encoder.blocks = nn.ModuleList([nn.Identity()])
                self.generator = nn.Module()
                self.generator.blocks = nn.ModuleList([nn.Identity()])
            def forward(self, lq, quant):
                _ = self.encoder.blocks[-1](lq)
                return self.generator.blocks[0](quant)

        net = SkinAdainNet().eval()
        mask512 = torch.zeros((1, 1, 512, 512), dtype=torch.float32)
        mask512[:, :, 256:448, 128:384] = 1.0  # lower masked
        skin512 = torch.zeros((1, 1, 512, 512), dtype=torch.float32)
        skin512[:, :, 64:256, 128:384] = 1.0  # upper forehead skin only

        # Make non-skin background very dark (-10.0) and visible forehead skin warm (+3.0).
        lq = torch.full((1, 4, 16, 16), -10.0)
        lq[:, :, 2:8, 4:12] = 3.0
        quant = torch.zeros((1, 4, 16, 16))

        cfg = runtime.HookConfig("large_sw_adain", adain_alpha=0.55, codebook_prior_enabled=False)
        with runtime.attach_r2_hooks(net, mask512, cfg, skin_mask512=skin512):
            out_skin = net(lq, quant)
        with runtime.attach_r2_hooks(net, mask512, cfg, skin_mask512=None):
            out_all = net(lq, quant)

        # Skin-matched AdaIN pulls quant positive toward +3.0 skin, whereas unmatched pulls negative toward -10.0 bg!
        self.assertGreater(float(out_skin.mean()), 1.0)
        self.assertLess(float(out_all.mean()), -1.0)

    def test_filipino_codebook_prior_hook_positive_and_corrupt_negative_cases(self):
        import torch
        from torch import nn

        # Zero-hash-break check: codeformer_arch.py SHA-256 pin must remain intact!
        runtime.verify_architecture_sources()

        class IdxPredNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.idx_pred_layer = nn.Identity()
                self.should_fail = False
            def forward(self, query_emb):
                logits = self.idx_pred_layer(query_emb)
                if self.should_fail:
                    raise RuntimeError("idx boom")
                return logits

        net = IdxPredNet().eval()
        mask512 = torch.zeros((1, 1, 512, 512), dtype=torch.float32)
        # Mask top-left 4x4 grid of 16x16 cells (rows 0..3, cols 0..3 -> 128x128 px).
        mask512[:, :, 0:128, 0:128] = 1.0
        query = torch.zeros((256, 1, 512), dtype=torch.float32)

        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            # 1. Positive: valid NPZ applies lam * delta strictly inside masked 16x16 cells.
            delta = np.zeros((256, 512), dtype=np.float32)
            delta[:, 7] = 2.0
            delta[:, 11] = -1.5
            valid_path = base / "valid_prior.npz"
            np.savez(valid_path, delta=delta, lam=np.float32(0.5))

            cfg = runtime.HookConfig("prior_test", codebook_prior_path=valid_path)
            with runtime.attach_r2_hooks(net, mask512, cfg):
                out = net(query)
            # Cell (0, 0) -> flat idx 0 is masked -> +1.0 at ch 7, -0.75 at ch 11.
            self.assertAlmostEqual(float(out[0, 0, 7].item()), 1.0, places=5)
            self.assertAlmostEqual(float(out[0, 0, 11].item()), -0.75, places=5)
            # Cell (15, 15) -> flat idx 255 is unmasked -> strictly 0.0!
            self.assertEqual(float(out[255, 0, 7].item()), 0.0)
            self.assertEqual(float(out[255, 0, 11].item()), 0.0)
            self.assertEqual(len(net.idx_pred_layer._forward_hooks), 0)

            # Hook cleanup on forward exception.
            net.should_fail = True
            with self.assertRaisesRegex(RuntimeError, "idx boom"):
                with runtime.attach_r2_hooks(net, mask512, cfg):
                    net(query)
            self.assertEqual(len(net.idx_pred_layer._forward_hooks), 0)
            net.should_fail = False

            # Default lam=0.45 when omitted, and clamping lam=5.0 -> 2.0.
            default_lam_path = base / "default_lam.npz"
            np.savez(default_lam_path, delta=delta)
            loaded = runtime._load_codebook_prior(default_lam_path)
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(loaded[1], 0.45, places=5)

            high_lam_path = base / "high_lam.npz"
            np.savez(high_lam_path, delta=delta, lam=np.float32(5.0))
            loaded_hi = runtime._load_codebook_prior(high_lam_path)
            self.assertIsNotNone(loaded_hi)
            self.assertAlmostEqual(loaded_hi[1], 2.0, places=5)

            # 2. Negative cases: missing, corrupt bytes, pickled object, wrong shape, wrong dtype, NaN, |delta|>6.0.
            self.assertIsNone(runtime._load_codebook_prior(base / "does_not_exist.npz"))

            corrupt_path = base / "corrupt.npz"
            corrupt_path.write_bytes(b"not-a-valid-npz-archive")
            self.assertIsNone(runtime._load_codebook_prior(corrupt_path))

            pickled_path = base / "pickled.npz"
            np.savez(pickled_path, delta=np.array([{"evil": 1}], dtype=object))
            self.assertIsNone(runtime._load_codebook_prior(pickled_path))

            bad_shape = base / "bad_shape.npz"
            np.savez(bad_shape, delta=np.zeros((128, 512), dtype=np.float32))
            self.assertIsNone(runtime._load_codebook_prior(bad_shape))

            bad_dtype = base / "bad_dtype.npz"
            np.savez(bad_dtype, delta=np.zeros((256, 512), dtype=np.float64))
            self.assertIsNone(runtime._load_codebook_prior(bad_dtype))

            nan_delta = delta.copy()
            nan_delta[0, 0] = np.nan
            nan_path = base / "nan_delta.npz"
            np.savez(nan_path, delta=nan_delta)
            self.assertIsNone(runtime._load_codebook_prior(nan_path))

            oob_delta = delta.copy()
            oob_delta[3, 3] = 6.5
            oob_path = base / "oob_delta.npz"
            np.savez(oob_path, delta=oob_delta)
            self.assertIsNone(runtime._load_codebook_prior(oob_path))

            # Corrupt/missing prior degrades cleanly as a strict no-op in attach_r2_hooks.
            cfg_bad = runtime.HookConfig("prior_bad", codebook_prior_path=oob_path)
            with runtime.attach_r2_hooks(net, mask512, cfg_bad):
                out_bad = net(query)
            self.assertTrue(torch.equal(out_bad, query))
            self.assertEqual(len(net.idx_pred_layer._forward_hooks), 0)

    def test_load_codebook_prior_resolves_managed_model_dir_then_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            managed_dir = base / "managed_models"
            default_dir = base / "checkout_models"
            managed_dir.mkdir()
            default_dir.mkdir()

            managed_prior = managed_dir / "filipino_codebook_prior_v1.npz"
            default_prior = default_dir / "filipino_codebook_prior_v1.npz"

            delta_managed = np.full((256, 512), 0.25, dtype=np.float32)
            delta_default = np.full((256, 512), -0.50, dtype=np.float32)
            np.savez(managed_prior, delta=delta_managed, lam=np.float32(0.80))
            np.savez(default_prior, delta=delta_default, lam=np.float32(0.35))

            # 1. Managed assets.MODEL_DIR takes precedence over checkout DEFAULT_CODEBOOK_PRIOR_PATH.
            with patch.object(runtime.assets, "MODEL_DIR", managed_dir), \
                 patch.object(runtime, "DEFAULT_CODEBOOK_PRIOR_PATH", default_prior):
                loaded = runtime._load_codebook_prior(None)
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(float(loaded[0][0, 0]), 0.25, places=5)
            self.assertAlmostEqual(loaded[1], 0.80, places=5)

            # 2. When managed prior is absent, fall back cleanly to DEFAULT_CODEBOOK_PRIOR_PATH.
            managed_prior.unlink()
            with patch.object(runtime.assets, "MODEL_DIR", managed_dir), \
                 patch.object(runtime, "DEFAULT_CODEBOOK_PRIOR_PATH", default_prior):
                loaded_fb = runtime._load_codebook_prior(None)
            self.assertIsNotNone(loaded_fb)
            self.assertAlmostEqual(float(loaded_fb[0][0, 0]), -0.50, places=5)
            self.assertAlmostEqual(loaded_fb[1], 0.35, places=5)

            # 3. When managed prior exists but is corrupt, fail closed (None) instead of silently bypassing.
            managed_prior.write_bytes(b"corrupt-managed-npz")
            with patch.object(runtime.assets, "MODEL_DIR", managed_dir), \
                 patch.object(runtime, "DEFAULT_CODEBOOK_PRIOR_PATH", default_prior):
                self.assertIsNone(runtime._load_codebook_prior(None))

            # 4. When managed and default priors are absent, fall back cleanly to BUNDLED_CODEBOOK_PRIOR_PATH.
            managed_prior.unlink()
            default_prior.unlink()
            bundled_prior = base / "bundled_filipino_prior.npz"
            delta_bundled = np.full((256, 512), 0.15, dtype=np.float32)
            np.savez(bundled_prior, delta=delta_bundled, lam=np.float32(0.42))
            with patch.object(runtime.assets, "MODEL_DIR", managed_dir), \
                 patch.object(runtime, "DEFAULT_CODEBOOK_PRIOR_PATH", default_prior), \
                 patch.object(runtime, "BUNDLED_CODEBOOK_PRIOR_PATH", bundled_prior):
                loaded_bundled = runtime._load_codebook_prior(None)
            self.assertIsNotNone(loaded_bundled)
            self.assertAlmostEqual(float(loaded_bundled[0][0, 0]), 0.15, places=5)
            self.assertAlmostEqual(loaded_bundled[1], 0.42, places=5)

            # 5. When all three candidate paths are absent, return None cleanly.
            bundled_prior.unlink()
            with patch.object(runtime.assets, "MODEL_DIR", managed_dir), \
                 patch.object(runtime, "DEFAULT_CODEBOOK_PRIOR_PATH", default_prior), \
                 patch.object(runtime, "BUNDLED_CODEBOOK_PRIOR_PATH", bundled_prior):
                self.assertIsNone(runtime._load_codebook_prior(None))

            # 6. The shipped bundled prior in implementation/assets/ loads cleanly with k-NN bank.
            shipped = runtime._load_codebook_prior_bundle(runtime.BUNDLED_CODEBOOK_PRIOR_PATH)
            self.assertIsNotNone(shipped)
            self.assertIsNotNone(shipped.get("knn"))

    def test_thick_manual_glasses_rim_detaches_from_kn95_fringe_excluded_and_10pct_large_sw(self):
        import cv2
        import torch

        # 1. Thick 5px manual brush rim loop touching a solid KN95 lower mask must detach cleanly (>85% of rim).
        rgb = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)
        seg = np.ones((256, 256), dtype=np.uint8)
        seg[110:126, 86:106] = 4
        seg[110:126, 150:170] = 5
        rgb[114:122, 92:100] = (18, 16, 14)
        rgb[114:122, 156:164] = (18, 16, 14)

        rim = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(rim, (96, 118), (22, 17), 0, 0, 360, 1, thickness=7)
        cv2.ellipse(rim, (160, 118), (22, 17), 0, 0, 360, 1, thickness=7)
        cv2.line(rim, (118, 118), (138, 118), 1, thickness=6)
        cv2.line(rim, (128, 118), (128, 142), 1, thickness=6)  # bridge touching KN95

        kn95 = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(kn95, (128, 178), (54, 42), 0, 0, 360, 1, thickness=-1)
        mask = np.where((rim | kn95) > 0, 1, 0).astype(np.uint8)
        rim_upper_only = (rim > 0) & (kn95 == 0)

        thin, solid = runtime._split_thin_rim_components(mask)
        self.assertFalse(((thin != 0) & (solid != 0)).any())
        self.assertTrue(np.array_equal((thin | solid), mask))
        self.assertGreater(int((thin & rim_upper_only).sum()), int(0.85 * int(rim_upper_only.sum())))
        self.assertGreater(int((solid & (kn95 > 0)).sum()), int(0.95 * int((kn95 > 0).sum())))

        # 2. Bright white KN95 fringe + dark frame fringe bordering a thin rim must be excluded from Telea/outer_roi.
        rgb_fringe = rgb.copy()
        rgb_fringe[135:142, 70:186] = (248, 248, 248)  # bright white KN95 fringe right below rim
        rgb_fringe[95:100, 70:186] = (22, 18, 16)      # dark hair/frame fringe right above rim
        rgb_fringe[thin != 0] = (30, 30, 30)
        obs = np.ones((256, 256), dtype=bool)
        clean_rgb, clean_f = runtime._remove_thin_rim_local(rgb_fringe, thin, obs, seg=seg)
        self.assertTrue(np.array_equal(clean_rgb[thin == 0], rgb_fringe[thin == 0]))
        mean_r = float(clean_rgb[thin != 0, 0].mean())
        self.assertGreater(mean_r, 155.0)
        self.assertLess(mean_r, 215.0)

        # 3. KN95 mask at ~11.5% (<15% old threshold, >=10% new threshold) routes Pass 3 to large_sw_adain!
        kn95_11 = np.zeros((256, 256), dtype=np.uint8)
        kn95_11[132:208, 78:178] = 1  # 7600 / 65536 = 11.6%

        class SimpleToy:
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                return (torch.zeros_like(x),)

        adapter = runtime.CompletionAdapter(SimpleToy())
        scores = [
            (62, {"score_0_100": 62, "factors": {"occluder_clear": 82}}, 0.50),
            (66, {"score_0_100": 66, "factors": {"occluder_clear": 84}}, 0.52),
            (79, {"score_0_100": 79, "factors": {"occluder_clear": 88}}, 0.65),
        ]
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_try_bisenet_seg_256", return_value=seg), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_score_completion_candidate", side_effect=scores):
            res = runtime.complete(rgb, kn95_11, max_passes=3, q_threshold=78)
        self.assertEqual(
            [c["config"] for c in res["metadata"]["adaptive_rerank"]["candidates"]],
            ["base_w1", "d3_w1", "large_sw_adain"],
        )
        self.assertEqual(res["metadata"]["adaptive_rerank"]["chosen"], "large_sw_adain")

    def test_unilateral_alignment_reproj_10_5_vetoed_tiebreak_and_lower_corner_spill_guard(self):
        import torch

        observed = np.ones((256, 256), dtype=bool)
        rgb = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)
        half_mask = np.zeros((256, 256), dtype=np.uint8)
        half_mask[44:224, 24:124] = 1  # left half masked

        # 1. Exact 2-point Umeyama similarity must ALWAYS preserve orientation (det > 0, never rank-1 SVD reflection).
        for dy in (-4.0, -3.61, -2.91, 0.0, 2.5, 4.5):
            src2 = np.array([[102.0, 111.3], [151.3, 111.3 + dy]], dtype=np.float32)
            dst2 = runtime._FFHQ_5PT_256[[0, 1]]
            mat2 = runtime._umeyama_similarity(src2, dst2)
            self.assertIsNotNone(mat2)
            self.assertGreater(float(np.linalg.det(mat2[:, :2])), 0.0)

        # 2. Unilateral 4-pt alignment with reproj_err ~7.5px (<10.5) MUST apply; >=11.0 MUST reject.
        pts_ok = runtime._FFHQ_5PT_256.copy()
        pts_ok[:, 0] += 14.0
        pts_ok[1, 0] += 6.0   # slight eye-mouth perspective shear -> ~7.5px unilateral reproj_err
        pts_ok[4, 0] -= 9.0
        pts_ok[0] = [30.0, 50.0]
        pts_ok[3] = [30.0, 210.0]
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=None), \
             patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(pts_ok, 0.90)):
            info_ok = runtime._estimate_ffhq_alignment(rgb, half_mask, observed)
        self.assertTrue(info_ok["unilateral"])
        self.assertGreater(info_ok["reproj_err_px"], 6.0)
        self.assertLess(info_ok["reproj_err_px"], 10.5)
        self.assertTrue(info_ok["applied"])

        pts_bad = runtime._FFHQ_5PT_256.copy()
        pts_bad[:, 0] += 14.0
        pts_bad[1, 0] += 18.0
        pts_bad[4, 0] -= 18.0
        pts_bad[0] = [30.0, 50.0]
        pts_bad[3] = [30.0, 210.0]
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=None), \
             patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(pts_bad, 0.90)):
            info_bad = runtime._estimate_ffhq_alignment(rgb, half_mask, observed)
        self.assertTrue(info_bad["unilateral"])
        self.assertGreaterEqual(info_bad["reproj_err_px"], 10.5)
        self.assertFalse(info_bad["applied"])

        # 2. All-vetoed tiebreak: prefer fewest vetoes -> lowest spill -> unilateral_mirror_sw over base_w1 even if base_w1 has higher FIQA.
        class UniVetoToy:
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                return (torch.zeros_like(x),)

        adapter = runtime.CompletionAdapter(UniVetoToy())
        vetoed_scores = [
            (49, {"score_0_100": 49, "anatomical_veto": True, "veto_reasons": ["outside_jaw_skin_spill"],
                  "outside_jaw_spill_px": 143, "factors": {"anatomy": 20, "occluder_clear": 80}}, 0.55),
            (49, {"score_0_100": 49, "anatomical_veto": True, "veto_reasons": ["outside_jaw_skin_spill"],
                  "outside_jaw_spill_px": 140, "factors": {"anatomy": 20, "occluder_clear": 82}}, 0.51),
            (49, {"score_0_100": 49, "anatomical_veto": True, "veto_reasons": ["outside_jaw_skin_spill", "missing_nose"],
                  "outside_jaw_spill_px": 135, "factors": {"anatomy": 20, "occluder_clear": 78}}, 0.60),
        ]
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_try_bisenet_seg_256", return_value=None), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_score_completion_candidate", side_effect=vetoed_scores):
            res_v = runtime.complete(rgb, half_mask, max_passes=3, q_threshold=78)
        self.assertEqual(res_v["metadata"]["adaptive_rerank"]["chosen"], "unilateral_mirror_sw")

        # 3. Unilateral lower-corner outside-jawline spill guard: suppress pink cheek slab outside mirrored jaw hull.
        rgb_spill = np.full((256, 256, 3), (95, 100, 108), dtype=np.uint8)  # cool neutral backdrop
        seg_spill = np.zeros((256, 256), dtype=np.uint8)
        yy, xx = np.mgrid[:256, :256]
        face_oval = (((xx - 128.0) / 56.0) ** 2 + ((yy - 135.0) / 72.0) ** 2) <= 1.0
        rgb_spill[face_oval] = (195, 152, 132)
        seg_spill[face_oval] = 1
        # Left-half white paper mask extending into lower-left non-face corner outside jawline (x=28..128, y=55..222)
        paper_mask = np.zeros((256, 256), dtype=np.uint8)
        paper_mask[55:222, 28:128] = 1
        rgb_spill[paper_mask != 0] = (242, 242, 240)
        # Simulated CodeFormer output spilling warm pink cheek skin across the entire paper_mask including lower-left corner!
        gen_spill = rgb_spill.astype(np.float32) / np.float32(255.0)
        gen_spill[paper_mask != 0] = np.array([200, 148, 130], dtype=np.float32) / np.float32(255.0)

        uni_info = {"is_unilateral": True, "x_mid": 128.0, "occluded_side": "left"}
        blended_sp = runtime._blend_inside_mask(
            rgb_spill, gen_spill, paper_mask, observed, seg=seg_spill, unilateral_info=uni_info
        )
        # Lower-left outside-jaw corner (y=185..215, x=32..55) must be pulled toward neutral backdrop, NOT bright pink skin!
        corner_r = float(blended_sp[185:215, 32:55, 0].mean())
        cheek_r = float(blended_sp[130:160, 92:118, 0].mean())
        self.assertLess(corner_r, 0.55)
        self.assertGreater(cheek_r, 0.65)
        self.assertTrue(
            np.array_equal(blended_sp[paper_mask == 0], (rgb_spill.astype(np.float32) / np.float32(255.0))[paper_mask == 0])
        )

    def test_r3_polish_hair_not_painted_clipped_nose_midline_and_shadowed_eyelid_thin_rim(self):
        import cv2

        observed = np.ones((256, 256), dtype=bool)
        yy, xx = np.mgrid[:256, :256]

        # 1. Step 5 unilateral spill guard MUST ignore hair (seg==17) and skip when seg==0 < 40px,
        # so dark chocolate-brown hair is NEVER painted onto the lower-left jaw/cheek!
        rgb_hair = np.full((256, 256, 3), (45, 22, 12), dtype=np.uint8)  # dark brown hair everywhere outside face
        seg_hair = np.full((256, 256), 17, dtype=np.uint8)               # seg==17 hair (zero seg==0 pixels!)
        face_oval = (((xx - 128.0) / 56.0) ** 2 + ((yy - 135.0) / 72.0) ** 2) <= 1.0
        rgb_hair[face_oval] = (195, 152, 132)
        seg_hair[face_oval] = 1
        paper_mask = np.zeros((256, 256), dtype=np.uint8)
        paper_mask[55:222, 28:128] = 1
        rgb_hair[paper_mask != 0] = (242, 242, 240)
        gen_hair = rgb_hair.astype(np.float32) / np.float32(255.0)
        gen_hair[paper_mask != 0] = np.array([196, 150, 130], dtype=np.float32) / np.float32(255.0)

        uni_info = {"is_unilateral": True, "x_mid": 128.0, "occluded_side": "left"}
        blended_hair = runtime._blend_inside_mask(
            rgb_hair, gen_hair, paper_mask, observed, seg=seg_hair, unilateral_info=uni_info
        )
        # Lower-left corner must NOT be painted dark chocolate-brown [45,22,12] (R ~ 0.17)!
        self.assertGreater(float(blended_hair[185:215, 32:55, 0].mean()), 0.65)
        self.assertTrue(
            np.array_equal(blended_hair[paper_mask == 0], (rgb_hair.astype(np.float32) / np.float32(255.0))[paper_mask == 0])
        )

        # 2. Clipped-nose unilateral alignment MUST ignore clipped vis_nose (>25% clipped / narrow dx < 0.36*dy_em)
        # and compute exact anatomical midline x_mid = eye_x - 0.480 * dy_em with physiological scale in [0.75, 1.35].
        rgb_c5 = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)
        mask_c5 = np.zeros((256, 256), dtype=np.uint8)
        mask_c5[45:225, 20:115] = 1  # clips left half of nose
        seg_c5 = np.ones((256, 256), dtype=np.uint8)
        seg_c5[125:155, 100:124] = 10  # nose box: >50% clipped by mask_pad, remaining right nostril med_x ~ 121
        pts_c5 = np.array(
            [[96.5, 117.3], [135.0, 112.5], [110.6, 144.8], [107.5, 165.8], [135.4, 163.4]],
            dtype=np.float32,
        )
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=None), \
             patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(pts_c5, 0.92)):
            al_c5 = runtime._estimate_ffhq_alignment(rgb_c5, mask_c5, observed, seg=seg_c5)
        self.assertTrue(al_c5["unilateral"])
        self.assertTrue(al_c5["applied"])
        self.assertAlmostEqual(al_c5["x_mid"], 135.0 - 0.480 * (163.4 - 112.5), delta=0.5)
        self.assertGreaterEqual(al_c5["scale"], 0.75)
        self.assertLessEqual(al_c5["scale"], 1.35)

        # 3. Thin-rim local removal MUST retain shadowed eyelid skin (skin_l - 48 <= L < skin_l - 22)
        # so the rim blends locally into shadowed eyelids rather than bright cheek luminance!
        rgb_rim = np.full((256, 256, 3), (195, 155, 135), dtype=np.uint8)  # bright cheek L ~ 172
        # Shadowed upper eyelid / socket zone (L ~ 138, i.e., ~34 below bright cheek: inside [-48, -22]!)
        rgb_rim[82:124, 68:124] = (142, 112, 98)
        seg_rim = np.ones((256, 256), dtype=np.uint8)
        thin_rim = np.zeros((256, 256), dtype=np.uint8)
        thin_rim[98:102, 76:116] = 1
        rgb_rim[thin_rim != 0] = (28, 24, 22)  # dark glasses frame inside rim
        out_rim, _ = runtime._remove_thin_rim_local(rgb_rim, thin_rim, observed, seg=seg_rim)
        self.assertTrue(np.array_equal(out_rim[thin_rim == 0], rgb_rim[thin_rim == 0]))
        # Filled rim R must match local shadowed eyelid (~142), NOT bright cheek (~195)!
        rim_mean_r = float(out_rim[thin_rim != 0, 0].mean())
        self.assertLess(rim_mean_r, 160.0)
        self.assertGreater(rim_mean_r, 120.0)

        # Even when a large bright white KN95 mask (labeled seg==1) sits in the lower half,
        # exclude_mask=solid_kn95 MUST prevent KN95 luminance from poisoning skin_l_rim!
        rgb_kn95 = rgb_rim.copy()
        solid_kn95 = np.zeros((256, 256), dtype=np.uint8)
        solid_kn95[132:224, 56:200] = 1
        rgb_kn95[solid_kn95 != 0] = (242, 242, 240)
        out_rim_kn, _ = runtime._remove_thin_rim_local(
            rgb_kn95, thin_rim, observed, seg=seg_rim, exclude_mask=solid_kn95
        )
        self.assertTrue(np.array_equal(out_rim_kn[thin_rim == 0], rgb_kn95[thin_rim == 0]))
        self.assertLess(float(out_rim_kn[thin_rim != 0, 0].mean()), 160.0)

    def test_final_polish_tight_6px_jaw_spill_and_unilateral_midline_crossfade(self):
        observed = np.ones((256, 256), dtype=bool)
        yy, xx = np.mgrid[:256, :256]

        # 1. Tightened 6px mirrored jaw hull suppresses pale-pink cheek slab ~10px outside the jawline
        # (which the old 18px dilation missed) toward neutral seg==0 backdrop, keeping cheek intact & outside bit-exact.
        rgb = np.full((256, 256, 3), (206, 212, 218), dtype=np.uint8)  # bright neutral seg==0 room backdrop
        seg = np.zeros((256, 256), dtype=np.uint8)
        face_oval = (((xx - 128.0) / 50.0) ** 2 + ((yy - 135.0) / 68.0) ** 2) <= 1.0
        rgb[face_oval] = (190, 146, 126)
        seg[face_oval] = 1
        # Left-half white paper mask extending ~16px past the left cheek/jaw (left face edge at x~78; mask starts at x=58).
        paper_mask = np.zeros((256, 256), dtype=np.uint8)
        paper_mask[60:212, 58:128] = 1
        rgb[paper_mask != 0] = (232, 230, 230)
        # Simulated CodeFormer output spilling warm pink skin across entire paper_mask including 10-16px outside jawline.
        gen = rgb.astype(np.float32) / np.float32(255.0)
        gen[paper_mask != 0] = np.array([196, 148, 128], dtype=np.float32) / np.float32(255.0)

        uni_info = {"is_unilateral": True, "x_mid": 128.0, "occluded_side": "left"}
        blended = runtime._blend_inside_mask(rgb, gen, paper_mask, observed, seg=seg, unilateral_info=uni_info)
        # 10-16px outside jawline (x=60..68, y=155..195) must be neutral cool gray (~[206,212,218], B>=R-5), NOT warm pink (R-B ~ 68)!
        slab_rgb = blended[155:195, 60:68] * 255.0
        slab_warmth = float((slab_rgb[..., 0] - slab_rgb[..., 2]).mean())
        self.assertLess(slab_warmth, 15.0)
        # Inner cheek (x=96..118, y=135..165) must stay warm skin (R-B > 35).
        cheek_rgb = blended[135:165, 96:118] * 255.0
        self.assertGreater(float((cheek_rgb[..., 0] - cheek_rgb[..., 2]).mean()), 35.0)
        self.assertTrue(np.array_equal(blended[paper_mask == 0], (rgb.astype(np.float32) / np.float32(255.0))[paper_mask == 0]))

        # 2. Unilateral midline cross-fade softens vertical step across nose AND dark red lips (seg==12) strictly inside mask.
        rgb_mid = rgb.copy()
        seg_mid = seg.copy()
        # Darker visible right-side skin + dark red visible right lip (L < skin_L - 22)
        rgb_mid[face_oval & (xx >= 128)] = (165, 118, 96)
        rgb_mid[164:176, 128:152] = (115, 32, 22)
        seg_mid[164:176, 128:152] = 12
        rgb_mid[paper_mask != 0] = (232, 230, 230)
        gen_mid = rgb_mid.astype(np.float32) / np.float32(255.0)
        gen_mid[paper_mask != 0] = np.array([205, 158, 136], dtype=np.float32) / np.float32(255.0)
        gen_mid[164:176, 104:128] = np.array([162, 76, 62], dtype=np.float32) / np.float32(255.0)

        blended_mid = runtime._blend_inside_mask(rgb_mid, gen_mid, paper_mask, observed, seg=seg_mid, unilateral_info=uni_info)
        blended_no_uni = runtime._blend_inside_mask(
            rgb_mid, gen_mid, paper_mask, observed, seg=seg_mid, unilateral_info={"is_unilateral": False}
        )
        # Outside mask is strictly bit-exact.
        self.assertTrue(np.array_equal(blended_mid[paper_mask == 0], (rgb_mid.astype(np.float32) / np.float32(255.0))[paper_mask == 0]))
        # Right at the lip midline cut (x=127 inside mask vs x=128 outside mask, y=166..174), Step 6 cross-fade
        # sharply cuts the vertical jump vs both raw input and the non-unilateral baseline!
        import cv2
        raw_lip_jump = abs(162.0 - 115.0)
        blended_lip_jump = float(np.abs(blended_mid[166:174, 127, 0] - blended_mid[166:174, 128, 0]).mean() * 255.0)
        self.assertLess(blended_lip_jump, 0.70 * raw_lip_jump)
        no_uni_u8 = np.rint(np.clip(blended_no_uni, 0.0, 1.0) * 255.0).astype(np.uint8)
        no_uni_lab = cv2.cvtColor(no_uni_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        bl_u8 = np.rint(np.clip(blended_mid, 0.0, 1.0) * 255.0).astype(np.uint8)
        bl_lab = cv2.cvtColor(bl_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        no_uni_lip_de = float(np.linalg.norm(no_uni_lab[166:174, 127] - no_uni_lab[166:174, 128], axis=-1).mean())
        bl_lip_de = float(np.linalg.norm(bl_lab[166:174, 127] - bl_lab[166:174, 128], axis=-1).mean())
        self.assertLess(bl_lip_de, no_uni_lip_de - 8.0)

    def test_knn_codebook_prior_v2_retrieval_and_fallback(self):
        import torch
        from torch import nn

        class EncIdxNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Module()
                self.encoder.blocks = nn.ModuleList([nn.Identity()])
                self.idx_pred_layer = nn.Identity()

            def forward(self, lq, query_emb):
                _ = self.encoder.blocks[-1](lq)
                return self.idx_pred_layer(query_emb)

        net = EncIdxNet().eval()
        mask512 = torch.zeros((1, 1, 512, 512), dtype=torch.float32)
        # Mask lower half (rows 8..15 -> y=256..512), leaving upper face (rows 0..7) visible
        mask512[:, :, 256:512, :] = 1.0
        query = torch.zeros((256, 1, 512), dtype=torch.float32)

        # Synthetic 4-portrait k-NN bank: 2 female (+e0 -> token 10), 2 male (-e0 -> token 20)
        n_bank, d_dim = 4, 8
        delta_fb = np.zeros((256, 512), dtype=np.float32)
        delta_fb[:, 99] = 1.5
        p_ffhq = np.full((256, 512), 1.0 / 512.0, dtype=np.float16)
        vq_indices = np.zeros((n_bank, 256), dtype=np.uint16)
        vq_indices[0:2, :] = 10
        vq_indices[2:4, :] = 20
        ctx_feat = np.zeros((n_bank, 256, d_dim), dtype=np.int8)
        ctx_feat[0:2, :, 0] = 127
        ctx_feat[2:4, :, 0] = -127
        sample_weights = np.array([4.0, 4.0, 4.0, 4.0], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "knn_prior_v2.npz"
            np.savez_compressed(
                npz_path,
                delta=delta_fb,
                lam=np.float32(0.5),
                p_ffhq=p_ffhq,
                vq_indices=vq_indices,
                ctx_feat=ctx_feat,
                sample_weights=sample_weights,
                eps=np.float32(2e-3),
            )
            # Backward-compatible 2-tuple loader still returns (delta, lam)
            pair = runtime._load_codebook_prior(npz_path)
            self.assertIsNotNone(pair)
            self.assertEqual(pair[0].shape, (256, 512))
            self.assertAlmostEqual(pair[1], 0.5, places=5)

            cfg = runtime.HookConfig("knn_test", codebook_prior_path=npz_path)

            # 1. Female upper-face context (+e0) retrieves token 10 on masked chin cell (row 13, col 8 -> idx 216)
            lq_f = torch.zeros((1, d_dim, 16, 16), dtype=torch.float32)
            lq_f[:, 0, :, :] = 1.0
            with runtime.attach_r2_hooks(net, mask512, cfg):
                out_f = net(lq_f, query)
            self.assertGreater(float(out_f[216, 0, 10].item()), float(out_f[216, 0, 20].item()) + 0.5)
            # Unmasked upper-face cell (row 3, col 8 -> idx 56) stays strictly untouched (0.0)
            self.assertEqual(float(out_f[56, 0, 10].item()), 0.0)

            # 2. Male upper-face context (-e0) retrieves token 20 over token 10
            lq_m = torch.zeros((1, d_dim, 16, 16), dtype=torch.float32)
            lq_m[:, 0, :, :] = -1.0
            with runtime.attach_r2_hooks(net, mask512, cfg):
                out_m = net(lq_m, query)
            self.assertGreater(float(out_m[216, 0, 20].item()), float(out_m[216, 0, 10].item()) + 0.5)

            # 3. Nearly-full mask (<16 visible cells) smoothly falls back to static delta_fb (token 99)
            full_mask = torch.ones((1, 1, 512, 512), dtype=torch.float32)
            full_mask[:, :, 0:32, 0:32] = 0.0  # only 1 visible cell (< 16)
            with runtime.attach_r2_hooks(net, full_mask, cfg):
                out_fb = net(lq_f, query)
            self.assertAlmostEqual(float(out_fb[216, 0, 99].item()), 0.75, places=4)
            self.assertEqual(len(net.encoder.blocks[-1]._forward_hooks), 0)
            self.assertEqual(len(net.idx_pred_layer._forward_hooks), 0)

    def test_poisson_unilateral_lighting_mirror_and_zero_outside_mask_change(self):
        observed = np.ones((256, 256), dtype=bool)
        yy, xx = np.mgrid[:256, :256].astype(np.float32)

        # Visible right half has warm 3D cheekbone shading (bright center around x=156, y=140, cooler/darker outer cheek)
        rgb = np.full((256, 256, 3), (128, 128, 128), dtype=np.uint8)
        seg = np.zeros((256, 256), dtype=np.uint8)
        face_oval = (((xx - 128.0) / 56.0) ** 2 + ((yy - 135.0) / 72.0) ** 2) <= 1.0
        cheek_glow = np.exp(-(((xx - 154.0) / 22.0) ** 2 + ((yy - 142.0) / 24.0) ** 2))
        skin_r = np.rint(np.clip(165.0 + 48.0 * cheek_glow, 0, 255)).astype(np.uint8)
        skin_g = np.rint(np.clip(122.0 + 38.0 * cheek_glow, 0, 255)).astype(np.uint8)
        skin_b = np.rint(np.clip(100.0 + 28.0 * cheek_glow, 0, 255)).astype(np.uint8)
        rgb[face_oval] = np.stack([skin_r, skin_g, skin_b], axis=-1)[face_oval]
        seg[face_oval] = 1

        # Left-half white paper mask
        paper_mask = np.zeros((256, 256), dtype=np.uint8)
        paper_mask[55:218, 40:128] = 1
        rgb[paper_mask != 0] = (242, 242, 240)

        # Flat generated left cheek + crisp high-frequency lip stripe inside mask
        gen = rgb.astype(np.float32) / np.float32(255.0)
        gen[paper_mask != 0] = np.array([155, 115, 96], dtype=np.float32) / np.float32(255.0)
        gen[168:174, 102:128] = np.array([135, 58, 52], dtype=np.float32) / np.float32(255.0)

        uni_info = {"is_unilateral": True, "x_mid": 128.0, "occluded_side": "left"}
        blended = runtime._blend_inside_mask(rgb, gen, paper_mask, observed, seg=seg, unilateral_info=uni_info)
        encoded = runtime.encode_output(rgb, paper_mask, blended)

        # Hard invariant: strictly zero changed bytes outside mask in both float32 and uint8!
        self.assertTrue(np.array_equal(encoded[paper_mask == 0], rgb[paper_mask == 0]))
        self.assertTrue(np.array_equal(blended[paper_mask == 0], (rgb.astype(np.float32) / np.float32(255.0))[paper_mask == 0]))

        # Mirrored cheekbone glow at x=102, y=142 (mirror of x=154) must be brighter than flat generated 155/255=0.608
        mirrored_cheek_r = float(blended[134:150, 96:110, 0].mean())
        self.assertGreater(mirrored_cheek_r, 0.67)
        # Crisp high-frequency lip stripe remains distinct from surrounding cheek
        lip_g = float(blended[169:173, 106:124, 1].mean())
        self.assertLess(lip_g, mirrored_cheek_r - 0.20)

    def test_full_context_rgb_passthrough_hair_clipping_and_outside_mask_bit_exact(self):
        import torch

        yy, xx = np.mgrid[:256, :256]
        face_oval = (((xx - 128.0) / 48.0) ** 2 + ((yy - 134.0) / 64.0) ** 2) <= 1.0
        # Full-background context: dark hair + warm backdrop around a warm-skin face.
        context_rgb = np.full((256, 256, 3), (42, 34, 30), dtype=np.uint8)
        context_rgb[face_oval] = (186, 142, 120)
        # Stage-1 isolated canvas: everything outside face_oval stripped to #808080.
        isolated_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
        isolated_rgb[face_oval] = context_rgb[face_oval]

        # Removal mask overlaps BOTH left cheek skin AND upper-left hair/bg corner (like case_05).
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[55:195, 50:124] = 1
        isolated_rgb[removal != 0] = (238, 236, 235)
        context_rgb[removal != 0] = (238, 236, 235)

        seg_map = np.zeros((256, 256), dtype=np.uint8)
        seg_map[face_oval] = 1
        seg_map[(~face_oval) & (yy < 160)] = 17  # hair surrounding upper face

        seen_inputs = []

        class CaptureContextToy:
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                seen_inputs.append(x.detach().cpu().numpy().copy())
                # Output warm skin color (~[186, 142, 120] in [-1, 1]) everywhere
                out = torch.empty_like(x)
                out[:, 0] = (186.0 / 255.0) * 2.0 - 1.0
                out[:, 1] = (142.0 / 255.0) * 2.0 - 1.0
                out[:, 2] = (120.0 / 255.0) * 2.0 - 1.0
                return (out,)

        adapter = runtime.CompletionAdapter(CaptureContextToy())
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_try_bisenet_seg_256", return_value=seg_map):
            res = runtime.complete(isolated_rgb, removal, max_passes=1, context_rgb=context_rgb)

        self.assertTrue(res["metadata"]["full_context_used"])
        self.assertGreater(res["metadata"]["bg_stripped_pixels"], 2000)
        # Neural adapter must have seen dark hair context_rgb (42/255 -> ~-0.67), NOT #808080 (~0.004)!
        self.assertEqual(len(seen_inputs), 1)
        corner_r = float(seen_inputs[0][0, 0, :32, -32:].mean())
        self.assertLess(corner_r, -0.4)

        out_rgb = res["output_rgb"]
        comp_f = res["completed_rgb"]
        orig_f = isolated_rgb.astype(np.float32) / np.float32(255.0)
        # Bit-exact preservation outside removal mask in both uint8 and float32.
        self.assertTrue(np.array_equal(out_rgb[removal == 0], isolated_rgb[removal == 0]))
        self.assertTrue(np.array_equal(comp_f[removal == 0], orig_f[removal == 0]))
        self.assertTrue(np.array_equal(runtime.encode_output(isolated_rgb, removal, comp_f), out_rgb))

        # Inside removal mask, upper-left hair corner (seg==17, far from face_oval) must dissolve to #808080!
        hair_corner = out_rgb[60:80, 54:72]
        self.assertTrue(np.all(np.abs(hair_corner.astype(np.int16) - 128) <= 2))
        # Inside removal mask, inner left cheek (seg==1) must stay warm skin (R - B > 30), NOT #808080!
        cheek_in = out_rgb[125:155, 95:118].astype(np.float32)
        self.assertGreater(float((cheek_in[..., 0] - cheek_in[..., 2]).mean()), 30.0)

        # Non-stripped input (identical rgb & context_rgb) falls back cleanly with full_context_used == False.
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_try_bisenet_seg_256", return_value=seg_map):
            res_same = runtime.complete(context_rgb, removal, max_passes=1, context_rgb=context_rgb)
        self.assertFalse(res_same["metadata"]["full_context_used"])
        self.assertEqual(res_same["metadata"]["bg_stripped_pixels"], 0)

        # Invalid context_rgb shape/dtype is refused.
        with self.assertRaises(ValueError):
            runtime.complete(isolated_rgb, removal, context_rgb=context_rgb.astype(np.float32))
        with self.assertRaises(ValueError):
            runtime.complete(isolated_rgb, removal, context_rgb=context_rgb[:128])

    def test_worker_run_request_accepts_and_validates_context_path(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
            ctx = np.full((256, 256, 3), (45, 35, 30), dtype=np.uint8)
            mask = np.zeros((256, 256), dtype=np.uint8)
            Image.fromarray(rgb).save(base / "input.png")
            Image.fromarray(ctx).save(base / "context.png")
            Image.fromarray(mask).save(base / "mask.png")
            req = {
                "input_path": "input.png",
                "mask_path": "mask.png",
                "context_path": "context.png",
                "output_dir": "output",
                "prepared_bounds": [0, 0, 256, 256],
            }
            captured = {}
            orig_complete = runtime.complete

            def spy_complete(*args, **kwargs):
                captured["context_rgb"] = kwargs.get("context_rgb")
                return orig_complete(*args, **kwargs)

            with patch.object(worker.runtime, "complete", side_effect=spy_complete):
                res = worker.run_request(req, request_root=base)
            self.assertTrue(res["complete"])
            self.assertEqual(res["metadata"]["outside_mask_changed_bytes"], 0)
            self.assertIsNotNone(captured["context_rgb"])
            self.assertTrue(np.array_equal(captured["context_rgb"], ctx))

            # Escaping context_path must be refused.
            req_escape = {**req, "output_dir": "output_esc", "context_path": "../outside.png"}
            with self.assertRaises(ValueError):
                worker.run_request(req_escape, request_root=base)

    def test_split_thin_rim_components_skips_opaque_sunglasses_wings_but_splits_kn95_glasses(self):
        import cv2

        # Case A: Opaque eye-band sunglasses with thin temple wings (must NOT be hijacked by Pass 2)
        sunglasses = np.zeros((256, 256), dtype=np.uint8)
        sunglasses[78:116, 62:118] = 1
        sunglasses[78:116, 138:194] = 1
        sunglasses[88:102, 114:142] = 1  # bridge
        sunglasses[90:96, 28:64] = 1     # left thin temple wing
        sunglasses[90:96, 192:228] = 1   # right thin temple wing
        thin_sg, solid_sg = runtime._split_thin_rim_components(sunglasses)
        self.assertEqual(int(thin_sg.sum()), 0)
        self.assertTrue(np.array_equal(solid_sg, sunglasses))

        # Case B: Solid lower-face KN95 mask with attached thin clear-glasses loops (MUST split thin rims)
        kn95_glasses = np.zeros((256, 256), dtype=np.uint8)
        kn95_glasses[126:212, 76:180] = 1  # solid lower-face mask
        for x0, x1 in ((72, 118), (138, 184)):
            cv2.rectangle(kn95_glasses, (x0, 88), (x1, 128), 1, thickness=3)
        cv2.line(kn95_glasses, (118, 102), (138, 102), 1, thickness=3)
        thin_kg, solid_kg = runtime._split_thin_rim_components(kn95_glasses)
        self.assertGreater(int(thin_kg.sum()), 200)
        self.assertGreater(int(solid_kg[134:210, 78:178].sum()), 5000)
        self.assertTrue(np.array_equal((thin_kg | solid_kg), kn95_glasses))
        self.assertEqual(int((thin_kg & solid_kg).sum()), 0)

    def test_m1_onnx_pybind11_fallback_and_nan_inf_sanitization_in_blend_and_roi(self):
        import types

        rgb = np.full((256, 256, 3), (185, 145, 125), dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[140:190, 95:160] = 1
        observed = np.ones((256, 256), dtype=bool)
        orig_f = rgb.astype(np.float32) / np.float32(255.0)
        gen_f = orig_f.copy()
        gen_f[mask != 0] = np.array([175, 138, 120], dtype=np.float32) / np.float32(255.0)

        # Build or obtain an Exception subclass (NOT RuntimeError) registered in onnxruntime_pybind11_state.
        ort_fail = None
        try:
            import onnxruntime as ort
            ort_fail = getattr(ort.capi.onnxruntime_pybind11_state, "Fail", None)
        except ImportError:
            ort_fail = None

        if ort_fail is None:
            class FakeOrtFail(Exception):
                pass
            fake_pyb = types.SimpleNamespace(Fail=FakeOrtFail)
            fake_ort = types.SimpleNamespace(capi=types.SimpleNamespace(onnxruntime_pybind11_state=fake_pyb))
            ort_patch = patch.dict(sys.modules, {"onnxruntime": fake_ort})
            ort_fail = FakeOrtFail
        else:
            ort_patch = patch.dict(sys.modules, {})

        self.assertFalse(issubclass(ort_fail, RuntimeError))

        with ort_patch:
            self.assertIn(ort_fail, runtime._onnx_catch_errors())

            # 1) compute_face_roi_geometry catches native ORT pybind11 failure cleanly -> fallback geometry.
            with patch("implementation.automatic_covering._run_landmarks_106", side_effect=ort_fail("ort lms fail")), \
                 patch.object(runtime, "_detect_yunet_landmarks_256", return_value=None):
                geo = runtime.compute_face_roi_geometry(rgb, observed)
            self.assertEqual(geo["source"], "static_ellipse")
            self.assertEqual(geo["face_roi"].shape, (256, 256))

            # 2) _blend_inside_mask catches native ORT pybind11 failure cleanly.
            with patch("implementation.automatic_covering._load_onnx_sessions", return_value=object()), \
                 patch("implementation.automatic_covering._run_onnx_models", side_effect=ort_fail("ort seg fail")):
                out_err = runtime._blend_inside_mask(rgb, gen_f, mask, observed)
            self.assertTrue(np.isfinite(out_err).all())
            self.assertTrue(np.array_equal(out_err[mask == 0], orig_f[mask == 0]))

            # 3) _blend_inside_mask sanitizes NaN / +Inf / -Inf in bprob and px_b without propagating NaNs.
            bprob_bad = np.full((19, 256, 256), np.nan, dtype=np.float32)
            bprob_bad[1, :, :] = np.inf
            bprob_bad[0, :20, :] = -np.inf
            px_bad = np.full((256, 256), np.nan, dtype=np.float32)
            px_bad[100:160, 100:160] = np.inf
            px_bad[:20, :] = -np.inf
            with patch("implementation.automatic_covering._load_onnx_sessions", return_value=object()), \
                 patch("implementation.automatic_covering._run_onnx_models", return_value=(bprob_bad, px_bad)):
                out_nan = runtime._blend_inside_mask(rgb, gen_f, mask, observed)
            self.assertTrue(np.isfinite(out_nan).all())
            self.assertTrue(np.array_equal(out_nan[mask == 0], orig_f[mask == 0]))

            # 4) _blend_inside_mask ignores wrong-shaped ONNX outputs without crashing.
            with patch("implementation.automatic_covering._load_onnx_sessions", return_value=object()), \
                 patch("implementation.automatic_covering._run_onnx_models",
                       return_value=(np.zeros((19, 64, 64), dtype=np.float32), np.ones((64, 64), dtype=np.float32))):
                out_shape = runtime._blend_inside_mask(rgb, gen_f, mask, observed)
            self.assertTrue(np.isfinite(out_shape).all())
            self.assertTrue(np.array_equal(out_shape[mask == 0], orig_f[mask == 0]))

            # 5) _run_completion_candidate eye-dilation guard catches native ORT pybind11 failure cleanly.
            import torch
            class _ToyNet:
                def eval(self): return self
                def requires_grad_(self, _v): return self
                def __call__(self, x, *, w, adain):
                    return (torch.zeros_like(x),)
            adapter = runtime.CompletionAdapter(_ToyNet())
            calls = {"entered": 0, "returned": 0}
            with patch("implementation.automatic_covering._run_landmarks_106", side_effect=ort_fail("ort eye fail")):
                cand = runtime._run_completion_candidate(
                    adapter, rgb, orig_f, mask, mask, observed, None,
                    runtime.HookConfig("d3_w1", dilate_infer_px=3, codebook_prior_enabled=False),
                    lambda phase: calls.__setitem__(phase, calls[phase] + 1),
                    calls,
                    dilation_guard=None,
                )
            self.assertEqual(calls, {"entered": 1, "returned": 1})
            self.assertEqual(cand["output_rgb"].shape, (256, 256, 3))
            self.assertTrue(np.array_equal(cand["output_rgb"][mask == 0], rgb[mask == 0]))

    def test_b1_compute_face_roi_geometry_rejects_collapsed_or_drifted_106_hull(self):
        rgb = np.full((256, 256, 3), 150, dtype=np.uint8)
        obs = np.ones((256, 256), dtype=bool)
        # 1) Collapsed 2d106det hull (< 4000 px / height < 64 / width < 56) falls through to Tier 3 static_ellipse.
        small_hull = np.zeros((256, 256), dtype=bool)
        small_hull[100:145, 105:145] = True  # 1800 px, h=45, w=40
        valid_pts5 = np.array([[115.0, 112.0], [135.0, 112.0], [125.0, 125.0], [118.0, 136.0], [132.0, 136.0]], np.float32)
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=np.zeros((106, 2), np.float32)), \
             patch("implementation.automatic_covering.face_hull_from_106", return_value=small_hull), \
             patch("implementation.automatic_covering.landmarks_5pt_from_106", return_value=valid_pts5), \
             patch.object(runtime, "_detect_yunet_landmarks_256", return_value=None):
            geo = runtime.compute_face_roi_geometry(rgb, obs)
        self.assertEqual(geo["source"], "static_ellipse")

        # 2) Drifted 2d106det hull disagreeing with high-confidence YuNet (> 36 px eye shift) on a tight close-up
        # mask (covered >= 0.65, canvas_mask_frac <= 0.55) switches to yunet_ellipse inside visibility_check256.
        big_hull = np.zeros((256, 256), dtype=bool)
        big_hull[60:220, 50:210] = True
        drifted_pts5 = np.array([[96.0, 108.0], [170.0, 108.0], [130.0, 148.0], [100.0, 175.0], [160.0, 175.0]], np.float32)
        yunet_pts5 = np.array([[68.0, 32.0], [160.0, 30.0], [112.0, 70.0], [78.0, 120.0], [162.0, 116.0]], np.float32)
        mask_on_lower = np.zeros((256, 256), dtype=np.uint8)
        mask_on_lower[60:220, 50:210] = 255  # 39% of canvas, 100% of drifted 106 hull, 0% of true YuNet eyes at y~31!
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=np.zeros((106, 2), np.float32)), \
             patch("implementation.automatic_covering.face_hull_from_106", return_value=big_hull), \
             patch("implementation.automatic_covering.landmarks_5pt_from_106", return_value=drifted_pts5), \
             patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(yunet_pts5, 0.91)):
            vis_yn = runtime.visibility_check256(mask_on_lower, observed=obs, rgb=rgb)
        self.assertEqual(vis_yn["face_roi_source"], "yunet_ellipse")
        self.assertFalse(vis_yn["rejected"])
        self.assertEqual(vis_yn["coverage_tier"], "caution")

    def test_b1_visibility_check256_tight_closeup_eye_override_and_hard_blocks(self):
        obs = np.ones((256, 256), dtype=bool)
        rgb = np.full((256, 256, 3), 160, dtype=np.uint8)

        # 1) Tight close-up mask: >= 65% of detector-verified face ROI covered, both eyes unoccluded (<0.35),
        #    canvas_mask_frac <= 0.55. MUST unblock cleanly AND report truthful raw covered % without clamping!
        face_roi = np.zeros((256, 256), dtype=bool)
        face_roi[80:220, 60:196] = True  # 19,040 px
        bands = {
            "left_eye": (64, 82, 116, 112),
            "right_eye": (140, 82, 192, 112),
            "nose": (108, 120, 148, 162),
            "mouth": (86, 164, 170, 206),
        }
        fake_geo = {"face_roi": face_roi, "bands": bands, "source": "2d106det_hull"}
        closeup_mask = np.zeros((256, 256), dtype=np.uint8)
        closeup_mask[118:225, 55:201] = 255  # covers ~73% of face_roi, ~24% of canvas, 0% of both eyes!
        with patch.object(runtime, "compute_face_roi_geometry", return_value=fake_geo):
            vis_ok = runtime.visibility_check256(closeup_mask, observed=obs, rgb=rgb)
        self.assertFalse(vis_ok["rejected"])
        self.assertEqual(vis_ok["coverage_tier"], "caution")
        self.assertTrue(vis_ok["tight_closeup_override"])
        self.assertGreaterEqual(vis_ok["raw_face_roi_occlusion_pct"], 65.0)
        self.assertEqual(vis_ok["face_roi_occlusion_pct"], vis_ok["raw_face_roi_occlusion_pct"])
        self.assertGreaterEqual(vis_ok["face_covered_fraction"], 0.65)
        self.assertGreaterEqual(vis_ok["visible_feature_count"], 2)

        # 2) Negative control: static_ellipse fallback (>= 65% ROI covered) MUST stay hard-blocked
        #    even when upper/eye rows appear clear (never override hard gate without landmark confirmation).
        static_geo = runtime.compute_face_roi_geometry(None, obs)
        upper_clear_mask = np.zeros((256, 256), dtype=np.uint8)
        upper_clear_mask[33:80, 44:212] = 255    # forehead cap
        upper_clear_mask[116:245, 44:212] = 255  # lower mask (~80% static_ellipse)
        with patch.object(runtime, "compute_face_roi_geometry", return_value=static_geo):
            vis_upper = runtime.visibility_check256(upper_clear_mask, observed=obs, rgb=rgb)
        self.assertTrue(vis_upper["rejected"])
        self.assertEqual(vis_upper["coverage_tier"], "blocked")
        self.assertFalse(vis_upper["tight_closeup_override"])
        self.assertEqual(vis_upper["face_roi_occlusion_pct"], vis_upper["raw_face_roi_occlusion_pct"])
        self.assertGreaterEqual(vis_upper["face_roi_occlusion_pct"], 65.0)

        # 3) Negative control: giant mask (> 55% canvas) MUST remain hard-blocked even if eyes clear.
        giant_mask = np.zeros((256, 256), dtype=np.uint8)
        giant_mask[112:256, :] = 255  # 56.25% of canvas > 0.55
        with patch.object(runtime, "compute_face_roi_geometry", return_value=fake_geo):
            vis_giant = runtime.visibility_check256(giant_mask, observed=obs, rgb=rgb)
        self.assertTrue(vis_giant["rejected"])
        self.assertEqual(vis_giant["coverage_tier"], "blocked")
        self.assertFalse(vis_giant["tight_closeup_override"])

        # 4) Negative control: >= 3/4 core features obliterated MUST remain hard-blocked.
        combo_mask = closeup_mask.copy()
        combo_mask[82:112, 64:116] = 255  # obliterates left_eye too -> 3/4 features obliterated
        with patch.object(runtime, "compute_face_roi_geometry", return_value=fake_geo):
            vis_combo = runtime.visibility_check256(combo_mask, observed=obs, rgb=rgb)
        self.assertTrue(vis_combo["rejected"])
        self.assertEqual(vis_combo["coverage_tier"], "blocked")
        self.assertFalse(vis_combo["tight_closeup_override"])

        # 5) Negative control: sliver crop (insufficient_observed_face) MUST remain hard-blocked.
        sliver_obs = np.zeros((256, 256), dtype=bool)
        sliver_obs[:, 120:136] = True
        sliver_unavail = np.where(sliver_obs, 0, 255).astype(np.uint8)
        vis_sliver = runtime.visibility_check256(sliver_unavail, observed=sliver_obs, rgb=rgb)
        self.assertTrue(vis_sliver["rejected"])
        self.assertFalse(vis_sliver["tight_closeup_override"])

        # 6) Negative control: 20px horizontal eye censor bar (y=92:112) + lower mask (y=126:240) under static_ellipse
        #    MUST remain hard-blocked (cannot bypass 65% gate with zero visible core features via forehead rows).
        eyebar_mask = np.zeros((256, 256), dtype=np.uint8)
        eyebar_mask[92:112, 44:212] = 255
        eyebar_mask[126:240, 44:212] = 255
        with patch.object(runtime, "compute_face_roi_geometry", return_value=static_geo):
            vis_eyebar = runtime.visibility_check256(eyebar_mask, observed=obs, rgb=rgb)
        self.assertTrue(vis_eyebar["rejected"])
        self.assertEqual(vis_eyebar["coverage_tier"], "blocked")
        self.assertFalse(vis_eyebar["tight_closeup_override"])
        self.assertEqual(vis_eyebar["visible_feature_count"], 0)

        # 7) Negative control: narrow 10px pupil-slit censor bar (y=95:105) + cap + lower mask under static_ellipse
        #    MUST remain hard-blocked.
        narrow_bar_mask = np.zeros((256, 256), dtype=np.uint8)
        narrow_bar_mask[33:78, 44:212] = 255
        narrow_bar_mask[95:105, 44:212] = 255
        narrow_bar_mask[128:245, 44:212] = 255
        with patch.object(runtime, "compute_face_roi_geometry", return_value=static_geo):
            vis_narrow = runtime.visibility_check256(narrow_bar_mask, observed=obs, rgb=rgb)
        self.assertTrue(vis_narrow["rejected"])
        self.assertEqual(vis_narrow["coverage_tier"], "blocked")
        self.assertFalse(vis_narrow["tight_closeup_override"])

        # 8) Negative control: YuNet cross-check with NaN or bool y_score MUST NOT switch ROI source.
        fake_pts5_106 = np.array([[90, 180], [166, 180], [128, 200], [95, 225], [160, 225]], dtype=np.float32)
        fake_pts5_yn = np.array([[88, 92], [168, 92], [128, 134], [96, 172], [160, 172]], dtype=np.float32)
        fake_geo_pts = {**fake_geo, "pts5": fake_pts5_106}
        for bad_score in (float("nan"), True, None):
            with patch.object(runtime, "compute_face_roi_geometry", return_value=fake_geo_pts), \
                 patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(fake_pts5_yn, bad_score)):
                vis_bad_yn = runtime.visibility_check256(closeup_mask, observed=obs, rgb=rgb)
            self.assertEqual(vis_bad_yn["face_roi_source"], "2d106det_hull")

    def test_high_riding_symmetric_lower_mask_does_not_trigger_unilateral_mode(self):
        # Regression for comp_v31_04: symmetric bandana sitting 3-4px below an unmasked eyelid
        # grazed one eye center via 9x9 mask_pad and falsely activated unilateral=True + Step 5 grey bleed.
        rgb = np.full((256, 256, 3), (185, 145, 128), dtype=np.uint8)
        obs = np.ones((256, 256), dtype=bool)
        bandana = np.zeros((256, 256), dtype=np.uint8)
        bandana[102:232, 56:200] = 1  # symmetric lower-face bandana
        pts5 = runtime._FFHQ_5PT_256.copy()
        # Position left eye at y=97 (5px above mask -> outside 9x9 pad) and right eye at y=99 (3px above -> inside 9x9 pad!)
        pts5[0] = np.array([96.0, 97.0], dtype=np.float32)
        pts5[1] = np.array([160.0, 99.0], dtype=np.float32)
        pts5[2] = np.array([128.0, 136.0], dtype=np.float32)
        pts5[3] = np.array([102.0, 176.0], dtype=np.float32)
        pts5[4] = np.array([154.0, 176.0], dtype=np.float32)
        with patch("implementation.automatic_covering._run_landmarks_106", return_value=None), \
             patch.object(runtime, "_detect_yunet_landmarks_256", return_value=(pts5, 0.95)):
            info = runtime._estimate_ffhq_alignment(rgb, bandana, obs)
        self.assertFalse(info["unilateral"])
        self.assertEqual(info["anchors_used"], 2)

        # Defense-in-depth: _detect_unilateral_mask rejects stale align_uni=True on symmetric lower-face masks
        # and safely defaults non-finite/None/bool x_mid without raising TypeError or leaking NaN/Inf/bool.
        import math
        half_m = np.zeros((256, 256), dtype=np.uint8)
        half_m[60:220, 20:115] = 1  # genuinely asymmetric left-half mask (align_uni remains True!)
        for bad_x in (128.0, None, float("nan"), float("inf"), True):
            uni = runtime._detect_unilateral_mask(bandana, obs, alignment={"unilateral": True, "x_mid": bad_x})
            self.assertFalse(uni["is_unilateral"])
        for bad_x in (None, float("nan"), float("inf"), True):
            uni_asym = runtime._detect_unilateral_mask(half_m, obs, alignment={"unilateral": True, "x_mid": bad_x})
            self.assertTrue(uni_asym["is_unilateral"])
            self.assertTrue(math.isfinite(uni_asym["x_mid"]))
            self.assertGreaterEqual(uni_asym["x_mid"], 92.0)
            self.assertLessEqual(uni_asym["x_mid"], 164.0)


class Phase0BMaxClarityCompletionTests(unittest.TestCase):
    def setUp(self):
        self._clear_caches()
        self.addCleanup(self._clear_caches)

    @staticmethod
    def _clear_caches():
        try:
            from implementation import automatic_covering as ac
            if hasattr(ac, "_ONNX_CACHE") and isinstance(ac._ONNX_CACHE, dict):
                ac._ONNX_CACHE.clear()
        except ImportError:
            pass
        try:
            from implementation import fiqa_scorer as fs
            for attr in dir(fs):
                obj = getattr(fs, attr, None)
                if hasattr(obj, "cache_clear"):
                    obj.cache_clear()
        except ImportError:
            pass

    def test_p0b_1_cold_worker_onnx_matches_warm_worker_bit_exact(self):
        face_path = ROOT.parent / "test_images" / "face 1 - default.jpg"
        if not face_path.is_file():
            self.skipTest("face 1 - default.jpg fixture not present")

        with tempfile.TemporaryDirectory() as tmpdir:
            cold_npy = Path(tmpdir) / "cold.npy"
            warm_npy = Path(tmpdir) / "warm.npy"
            common_setup = (
                "import sys, numpy as np; from PIL import Image; "
                "from implementation import completion_runtime as r; "
                f"im = np.array(Image.open({str(face_path)!r}).convert('RGB').resize((256, 256))); "
                "mask = np.zeros((256, 256), dtype=np.uint8); mask[148:208, 86:170] = 1; "
                "obs = np.ones((256, 256), dtype=bool); "
                "gen = im.astype(np.float32) / np.float32(255.0); "
                "gen[mask != 0] = np.array([165, 130, 112], dtype=np.float32) / np.float32(255.0); "
            )
            cold_code = (
                common_setup
                + "assert 'onnxruntime' not in sys.modules, 'cold start had onnxruntime preloaded'; "
                + "out = r._blend_inside_mask(im, gen, mask, obs); "
                + f"np.save({str(cold_npy)!r}, out, allow_pickle=False)"
            )
            warm_code = (
                "import onnxruntime; from implementation import automatic_covering as ac; ac._load_onnx_sessions(); "
                + common_setup
                + "out = r._blend_inside_mask(im, gen, mask, obs); "
                + f"np.save({str(warm_npy)!r}, out, allow_pickle=False)"
            )
            res_cold = subprocess.run([sys.executable, "-B", "-c", cold_code], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res_cold.returncode, 0, res_cold.stderr)
            res_warm = subprocess.run([sys.executable, "-B", "-c", warm_code], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res_warm.returncode, 0, res_warm.stderr)

            cold_arr = np.load(cold_npy, allow_pickle=False)
            warm_arr = np.load(warm_npy, allow_pickle=False)
            self.assertTrue(np.array_equal(cold_arr, warm_arr), f"cold vs warm max diff={float(np.abs(cold_arr - warm_arr).max())}")

    def test_p0b_2_empty_mask_imports_neither_torch_nor_onnxruntime(self):
        code = (
            "import sys, numpy as np; from implementation import completion_runtime as r; "
            "x = np.full((256, 256, 3), 131, np.uint8); m = np.zeros((256, 256), np.uint8); "
            "obs = np.ones((256, 256), dtype=bool); "
            "out = r.complete(x, m); "
            "assert out['metadata']['neural_calls'] == 0; "
            "assert np.array_equal(out['output_rgb'], x); "
            "b = r._blend_inside_mask(x, x.astype(np.float32) / np.float32(255.0), m, obs); "
            "assert np.array_equal(b, x.astype(np.float32) / np.float32(255.0)); "
            "assert 'torch' not in sys.modules, 'torch leaked'; "
            "assert 'onnxruntime' not in sys.modules, 'onnxruntime leaked'"
        )
        res = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_p0b_3_bright_green_surgical_rim_rejected_by_skin_verified_poisson_ring(self):
        import cv2

        # Warm facial skin with bright green surgical rim wrapping the entire 4px raw_outer ring!
        skin_rgb = np.array([192, 148, 126], dtype=np.uint8)
        rgb = np.full((256, 256, 3), skin_rgb, dtype=np.uint8)
        observed = np.ones((256, 256), dtype=bool)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[144:204, 88:168] = 1
        # Paint a 4px bright-green surgical mask rim right outside mask boundary (covering raw_outer!).
        k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        rim_ring = (cv2.dilate(mask, k9) > 0) & (mask == 0)
        rgb[rim_ring] = (32, 224, 68)  # bright green rim (DeltaE_ab >> 14)

        # Mock BiSeNet skin probs & OFIQ px so face skin has bprob[1]=0.92, px=0.95 (even on rim_ring
        # to prove DeltaE_ab <= 14 rejects green rim even if BiSeNet mislabels rim edge as skin!).
        bprob = np.zeros((19, 256, 256), dtype=np.float32)
        bprob[1, 35:230, 50:206] = 0.92
        bprob[0] = 1.0 - bprob[1]
        px = np.full((256, 256), 0.95, dtype=np.float32)
        seg = np.argmax(bprob, axis=0).astype(np.uint8)

        gen = rgb.astype(np.float32) / np.float32(255.0)
        gen[mask != 0] = np.array([175, 134, 114], dtype=np.float32) / np.float32(255.0)

        with patch.object(runtime, "_ensure_bisenet_ofiq_loaded", return_value=object()), \
             patch("implementation.automatic_covering._run_onnx_models", return_value=(bprob, px)):
            blended = runtime._blend_inside_mask(rgb, gen, mask, observed, seg=seg)

        orig_f = rgb.astype(np.float32) / np.float32(255.0)
        # Bit-exact outside mask preservation (mask-only-v1).
        self.assertTrue(np.array_equal(blended[mask == 0], orig_f[mask == 0]))
        # Interior & inner seam MUST stay warm skin (R > G + 0.08), ZERO green surgical bleed!
        inner_seam = blended[145:155, 100:156]
        self.assertGreater(float((inner_seam[..., 0] - inner_seam[..., 1]).mean()), 0.08)
        self.assertLess(float(inner_seam[..., 1].max()), 0.68)

    def test_p0b_4_waxy_interior_triggers_clamped_pore_boost_with_eyes_and_outside_locked(self):
        import cv2

        rng = np.random.default_rng(1234)
        # Crisp textured outer skin (high s_out) vs waxy/smooth interior with subtle pore ripple (s_in < 0.80 * s_out).
        base = np.full((256, 256, 3), (186, 146, 126), dtype=np.float32)
        yy, xx = np.mgrid[:256, :256]
        outer_tex = (14.0 * np.sin(xx * 1.4) * np.cos(yy * 1.4) + rng.normal(0.0, 5.0, size=(256, 256)))[..., None]
        rgb = np.clip(base + outer_tex, 0, 255).astype(np.uint8)

        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[95:195, 76:180] = 1
        observed = np.ones((256, 256), dtype=bool)

        # Put BiSeNet eyes (4,5) + brows (2,3) inside upper part of mask to verify 7x7 eye_protect_guard locks them!
        seg = np.ones((256, 256), dtype=np.uint8)
        seg[104:112, 92:112] = 2  # left brow
        seg[104:112, 144:164] = 3  # right brow
        seg[115:125, 92:112] = 4  # left eye
        seg[115:125, 144:164] = 5  # right eye
        bprob = np.zeros((19, 256, 256), dtype=np.float32)
        for cls in (1, 2, 3, 4, 5):
            bprob[cls] = (seg == cls).astype(np.float32) * 0.92
        px = np.full((256, 256), 0.95, dtype=np.float32)

        # Waxy interior with gentle low-amplitude micro-texture (so L_hi is non-zero yet s_in << 0.80 * s_out).
        waxy_tex = (2.8 * np.sin(xx * 1.2) * np.cos(yy * 1.2))[..., None].astype(np.float32)
        gen = rgb.astype(np.float32) / np.float32(255.0)
        gen_in = np.clip((base + waxy_tex) / 255.0, 0.0, 1.0).astype(np.float32)
        gen[mask != 0] = gen_in[mask != 0]

        # Compare pore-boosted run (textured outer skin) vs non-boosted control (flat outer skin with identical eyes).
        rgb_flat_outer = np.full((256, 256, 3), (186, 146, 126), dtype=np.uint8)
        gen_flat_outer = gen.copy()
        gen_flat_outer[mask == 0] = rgb_flat_outer.astype(np.float32)[mask == 0] / np.float32(255.0)

        with patch.object(runtime, "_ensure_bisenet_ofiq_loaded", return_value=object()), \
             patch("implementation.automatic_covering._run_onnx_models", return_value=(bprob, px)):
            out_boosted = runtime._blend_inside_mask(rgb, gen, mask, observed, seg=seg)
            out_flat = runtime._blend_inside_mask(rgb_flat_outer, gen_flat_outer, mask, observed, seg=seg)

        orig_f = rgb.astype(np.float32) / np.float32(255.0)
        # Hard invariant: outside_mask_diff == 0.
        self.assertTrue(np.array_equal(out_boosted[mask == 0], orig_f[mask == 0]))
        encoded = runtime.encode_output(rgb, mask, out_boosted)
        self.assertTrue(np.array_equal(encoded[mask == 0], rgb[mask == 0]))

        # Cheek interior (inside mask & outside 7x7 eye guard) gets stronger high-pass detail than flat-outer baseline.
        cheek_slice = (slice(145, 185), slice(95, 160))
        lap_boosted = float(np.abs(cv2.Laplacian(cv2.cvtColor(out_boosted, cv2.COLOR_RGB2GRAY), cv2.CV_32F)[cheek_slice]).mean())
        lap_flat = float(np.abs(cv2.Laplacian(cv2.cvtColor(out_flat, cv2.COLOR_RGB2GRAY), cv2.CV_32F)[cheek_slice]).mean())
        self.assertGreater(lap_boosted, lap_flat * 1.10)

        # Eye pixels inside eye_protect_guard stay tightly bounded (no high-pass overshoot).
        eye_box = out_boosted[116:124, 94:110]
        self.assertTrue(np.isfinite(eye_box).all())
        self.assertLess(float(np.abs(eye_box - gen[116:124, 94:110]).max()), 0.12)

    def test_p0b_5_harmonic_skin_hole_fill_preserves_white_default_and_escalates_caution_tier(self):
        import torch

        class CaptureNet:
            def __init__(self):
                self.seen = []
            def eval(self): return self
            def requires_grad_(self, _v): return self
            def __call__(self, x, *, w, adain):
                self.seen.append(x.detach().cpu().numpy().copy())
                return (torch.zeros_like(x),)

        rgb = np.full((256, 256, 3), (186, 144, 122), dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[128:222, 66:190] = 1
        img_t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
        mask_t = torch.from_numpy(mask)[None, None].float()

        # 1) Default hook_cfg=None and explicit hole_fill_mode="white" are 100% bit-exact (+1.0 inside hole).
        net_none = CaptureNet()
        out_none = runtime.CompletionAdapter(net_none)(img_t, mask_t, hook_cfg=None)
        net_white = CaptureNet()
        out_white = runtime.CompletionAdapter(net_white)(
            img_t, mask_t, hook_cfg=runtime.HookConfig("white_cfg", codebook_prior_enabled=False, hole_fill_mode="white")
        )
        self.assertTrue(torch.equal(out_none, out_white))
        self.assertTrue(np.array_equal(net_none.seen[0], net_white.seen[0]))
        hole_512 = np.repeat(np.repeat(mask > 0, 2, axis=0), 2, axis=1)
        self.assertTrue(np.allclose(net_none.seen[0][0, :, hole_512], 1.0, atol=1e-6))

        # 2) hole_fill_mode="harmonic_skin" fills hole with warm skin (NOT +1.0 white) and never leaks covered RGB!
        rgb_a = rgb.copy(); rgb_a[mask != 0] = (0, 255, 0)
        rgb_b = rgb.copy(); rgb_b[mask != 0] = (0, 0, 255)
        net_ha, net_hb = CaptureNet(), CaptureNet()
        cfg_harm = runtime.HookConfig("harm_cfg", codebook_prior_enabled=False, hole_fill_mode="harmonic_skin")
        runtime.CompletionAdapter(net_ha)(
            torch.from_numpy(rgb_a).permute(2, 0, 1)[None].float() / 255.0, mask_t, hook_cfg=cfg_harm
        )
        runtime.CompletionAdapter(net_hb)(
            torch.from_numpy(rgb_b).permute(2, 0, 1)[None].float() / 255.0, mask_t, hook_cfg=cfg_harm
        )
        self.assertTrue(np.array_equal(net_ha.seen[0], net_hb.seen[0]))
        # Hole interior is warm skin (< 0.85 in [-1, 1], NOT +1.0 white flash!).
        self.assertLess(float(net_ha.seen[0][0, :, hole_512].max()), 0.85)
        self.assertGreater(float(net_ha.seen[0][0, 0, hole_512].mean()), float(net_ha.seen[0][0, 2, hole_512].mean()) + 0.15)

        # 3) Negative control: invalid hole_fill_mode raises ValueError.
        with self.assertRaises(ValueError):
            runtime.CompletionAdapter(CaptureNet())(
                img_t, mask_t, hook_cfg=runtime.HookConfig("bad_fill", codebook_prior_enabled=False, hole_fill_mode="invalid")
            )

        # 4) max_passes=None auto-escalates 1 -> 3 on caution tier (>=45% ROI occlusion) with harmonic_skin on Pass 3,
        #    while explicit max_passes=1 is strictly honored!
        caution_mask = np.zeros((256, 256), dtype=np.uint8)
        caution_mask[118:234, 54:202] = 1  # ~52% of static_ellipse face ROI -> caution tier!
        net_auto = CaptureNet()
        adapter_auto = runtime.CompletionAdapter(net_auto)
        low_scores = [
            (60, {"score_0_100": 60, "factors": {"occluder_clear": 82}}, 0.50),
            (65, {"score_0_100": 65, "factors": {"occluder_clear": 84}}, 0.52),
            (79, {"score_0_100": 79, "factors": {"occluder_clear": 88}}, 0.68),
        ]
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=adapter_auto), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}), \
             patch.object(runtime, "_score_completion_candidate", side_effect=low_scores):
            res_auto = runtime.complete(rgb, caution_mask, q_threshold=78)
        self.assertEqual(res_auto["metadata"]["neural_calls"], 3)
        self.assertEqual(
            [c["config"] for c in res_auto["metadata"]["adaptive_rerank"]["candidates"]],
            ["base_w1", "d3_w1", "large_sw_adain"],
        )
        # Pass 3 (large_sw_adain) received harmonic_skin pre-fill (NOT +1.0 white flash!).
        caution_hole_512 = np.repeat(np.repeat(caution_mask > 0, 2, axis=0), 2, axis=1)
        self.assertLess(float(net_auto.seen[2][0, :, caution_hole_512].max()), 0.85)

        # Explicit max_passes=1 stays 1 pass even on caution tier!
        net_one = CaptureNet()
        with patch.object(runtime, "load_frozen_cpu_completion", return_value=runtime.CompletionAdapter(net_one)), \
             patch.object(runtime, "_estimate_ffhq_alignment", return_value={"applied": False}):
            res_one = runtime.complete(rgb, caution_mask, max_passes=1)
        self.assertEqual(res_one["metadata"]["neural_calls"], 1)

    def test_p0_polish_chroma_ring_preserves_shaded_real_cheek_without_bright_chin_jump(self):
        # Bright lit forehead vs shaded real lower cheek (same warm chroma, L* drop ~40 OpenCV units).
        rgb = np.full((256, 256, 3), (192, 148, 126), dtype=np.uint8)
        rgb[135:, :] = (146, 108, 90)  # shaded cheek skin (same hue/chroma, ~40 L* darker!)
        observed = np.ones((256, 256), dtype=bool)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[148:208, 86:170] = 1

        bprob = np.zeros((19, 256, 256), dtype=np.float32)
        bprob[1, 35:230, 50:206] = 0.92
        bprob[0] = 1.0 - bprob[1]
        px = np.full((256, 256), 0.95, dtype=np.float32)
        seg = np.argmax(bprob, axis=0).astype(np.uint8)

        gen = rgb.astype(np.float32) / np.float32(255.0)
        # Match generated interior to shaded cheek tone
        gen[mask != 0] = np.array([146, 108, 90], dtype=np.float32) / np.float32(255.0)

        with patch.object(runtime, "_ensure_bisenet_ofiq_loaded", return_value=object()), \
             patch("implementation.automatic_covering._run_onnx_models", return_value=(bprob, px)):
            blended = runtime._blend_inside_mask(rgb, gen, mask, observed, seg=seg)

        orig_f = rgb.astype(np.float32) / np.float32(255.0)
        self.assertTrue(np.array_equal(blended[mask == 0], orig_f[mask == 0]))
        # Interior cheek must match shaded cheek (NOT get pulled up toward bright lit forehead!).
        cheek_in = blended[165:195, 105:155]
        shaded_luma = float((146 + 108 + 90) / (3.0 * 255.0))
        self.assertLess(abs(float(cheek_in.mean()) - shaded_luma), 0.035)


if __name__ == "__main__":
    unittest.main()
