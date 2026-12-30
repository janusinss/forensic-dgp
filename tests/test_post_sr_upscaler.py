"""Regression tests for opt-in display-only post-SR upscaler wiring."""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

for _env_key, _env_val in (
    ("OMP_NUM_THREADS", "2"),
    ("MKL_NUM_THREADS", "2"),
    ("OPENBLAS_NUM_THREADS", "2"),
    ("NUMEXPR_NUM_THREADS", "2"),
    ("DGP_TORCH_THREADS", "2"),
):
    os.environ.setdefault(_env_key, _env_val)

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "integrated_app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _synthetic_face_like_rgb256() -> np.ndarray:
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    r = np.clip(110.0 + 90.0 * np.sin(xx / 27.0) + 40.0 * np.cos(yy / 41.0), 0.0, 255.0)
    g = np.clip(100.0 + 80.0 * np.cos(xx / 31.0) + 50.0 * np.sin(yy / 29.0), 0.0, 255.0)
    b = np.clip(95.0 + 70.0 * np.sin((xx + yy) / 37.0), 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _decode_data_url_png(url: str) -> np.ndarray:
    prefix = "data:image/png;base64,"
    assert url.startswith(prefix), "expected PNG data URL"
    raw = base64.b64decode(url[len(prefix):], validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


class PostSRUpscalerTests(unittest.TestCase):
    def tearDown(self) -> None:
        from implementation import post_sr

        post_sr.reset_post_sr_cache()

    def test_lazy_import_and_default_off_no_torch(self) -> None:
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(APP_DIR)!r})\n"
            "import numpy as np\n"
            "from implementation import post_sr\n"
            "assert 'torch' not in sys.modules, 'torch imported at module import time'\n"
            "assert post_sr.DEFAULT_ENABLE_POST_SR is False\n"
            "img = np.arange(256*256*3, dtype=np.uint8).reshape(256, 256, 3)\n"
            "snap = img.copy()\n"
            "out, meta = post_sr.apply_post_sr(img, enable_post_sr=False, scale=4)\n"
            "assert 'torch' not in sys.modules, 'torch imported when enable_post_sr=False'\n"
            "assert post_sr.is_post_sr_loaded() is False\n"
            "assert out is not img\n"
            "assert np.array_equal(out, snap)\n"
            "assert np.array_equal(img, snap)\n"
            "assert meta['enabled'] is False and meta['applied'] is False\n"
            "assert meta['reason'] == 'disabled' and meta['scale'] == 1\n"
            "assert meta['display_only'] is True and meta['biometrics_native_256'] is True\n"
            "out2, meta2 = post_sr.apply_post_sr(img, enable_post_sr=True, scale=4, is_clean_noop=True)\n"
            "assert 'torch' not in sys.modules, 'torch imported on clean_noop bypass'\n"
            "assert post_sr.is_post_sr_loaded() is False\n"
            "assert float(np.mean(np.abs(out2.astype(np.float32) - snap.astype(np.float32)))) == 0.0\n"
            "assert meta2['enabled'] is True and meta2['applied'] is False\n"
            "assert meta2['reason'] == 'clean_noop_bypass' and meta2['scale'] == 1\n"
        )
        env = dict(os.environ)
        env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", DGP_TORCH_THREADS="2")
        proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_clean_noop_detection_helper(self) -> None:
        from implementation.post_sr import is_clean_noop_restoration

        self.assertTrue(is_clean_noop_restoration("off", {}))
        self.assertTrue(is_clean_noop_restoration("auto", {"pixelation_prefilter": "clean_noop"}))
        self.assertTrue(is_clean_noop_restoration("auto", {"neural_forward_returns": 0}))
        self.assertTrue(
            is_clean_noop_restoration("auto", {"auto_decision": {"route": "clean_control_v34_fast_path"}})
        )
        self.assertTrue(
            is_clean_noop_restoration("auto", {"automatic_preparation": {"reason": "clean_control_v34_fast_path"}})
        )
        self.assertFalse(
            is_clean_noop_restoration(
                "auto",
                {"neural_forward_returns": 1, "automatic_preparation": {"route": "direct", "reason": "degraded"}},
            )
        )

    def test_nested_worker_delivery_clean_noop_bypass(self) -> None:
        from implementation import post_sr

        nested_noop = {"worker_delivery": {"pixelation_prefilter": "clean_noop"}}
        self.assertTrue(post_sr.is_clean_noop_restoration("auto", nested_noop))
        self.assertTrue(
            post_sr.is_clean_noop_restoration("auto", {"worker_delivery": {"neural_forward_returns": 0}})
        )
        self.assertFalse(
            post_sr.is_clean_noop_restoration("auto", {"worker_delivery": {"pixelation_prefilter": "bspline_c2"}})
        )
        self.assertFalse(
            post_sr.is_clean_noop_restoration(
                "auto",
                {"worker_delivery": {"pixelation_prefilter": "bspline_c2", "neural_forward_returns": 1}},
            )
        )

        img = _synthetic_face_like_rgb256()
        snap = img.copy()
        is_noop = post_sr.is_clean_noop_restoration("auto", nested_noop)
        with mock.patch.object(post_sr, "_load_post_sr_model", side_effect=AssertionError("model must not load")):
            out, meta = post_sr.apply_post_sr(img, enable_post_sr=True, scale=4, is_clean_noop=is_noop)
        self.assertIsNot(out, img)
        self.assertEqual(float(np.mean(np.abs(out.astype(np.float32) - snap.astype(np.float32)))), 0.0)
        self.assertTrue(np.array_equal(img, snap))
        self.assertFalse(post_sr.is_post_sr_loaded())
        self.assertTrue(meta["enabled"])
        self.assertFalse(meta["applied"])
        self.assertEqual(meta["reason"], "clean_noop_bypass")
        self.assertEqual(meta["scale"], 1)

    def test_pinned_npz_copies_exist_and_are_ordinary(self) -> None:
        from implementation import post_sr

        app_npz = APP_DIR / "models" / "post_sr" / post_sr.POST_SR_FILENAME
        exp_npz = ROOT / "outputs" / "exp_post_sr" / "models" / post_sr.POST_SR_FILENAME
        for path in (app_npz, exp_npz):
            self.assertTrue(path.is_file(), f"Missing {path}")
            info = os.lstat(path)
            self.assertEqual(info.st_nlink, 1, f"Expected st_nlink==1 for {path}")
            self.assertFalse(path.is_symlink(), f"Expected non-symlink for {path}")
            self.assertEqual(info.st_size, post_sr.POST_SR_FILE["bytes"])
            self.assertLessEqual(info.st_size, 5_000_000)
            self.assertEqual(_sha256_file(path), post_sr.POST_SR_FILE["sha256"])
        self.assertEqual(post_sr.resolve_post_sr_model_path(), app_npz)

    def test_tamper_schema_and_scale_rejection(self) -> None:
        from implementation import post_sr

        app_npz = APP_DIR / "models" / "post_sr" / post_sr.POST_SR_FILENAME
        raw = app_npz.read_bytes()
        arrays = post_sr.inspect_post_sr_npz(raw)
        self.assertEqual(len(arrays), 101)

        with tempfile.TemporaryDirectory() as tmp:
            # 1-byte flip
            flipped = bytearray(raw)
            flipped[-100] ^= 0x01
            bad_path = Path(tmp) / post_sr.POST_SR_FILENAME
            bad_path.write_bytes(bytes(flipped))
            with self.assertRaises(ValueError):
                post_sr.resolve_post_sr_model_path(bad_path)
            with self.assertRaises(ValueError):
                post_sr.inspect_post_sr_npz(bytes(flipped))

            # NaN injection into one tensor
            nan_arrays = {k: v.copy() for k, v in arrays.items()}
            nan_arrays["body.0.bias"][0] = np.float32("nan")
            buf_nan = io.BytesIO()
            np.savez(buf_nan, **nan_arrays)
            with self.assertRaises(ValueError):
                post_sr.inspect_post_sr_npz(buf_nan.getvalue())

            # Zip path traversal entry
            buf_trav = io.BytesIO()
            with zipfile.ZipFile(buf_trav, "w", compression=zipfile.ZIP_STORED) as zf:
                with zipfile.ZipFile(io.BytesIO(raw), "r") as src:
                    for i, info in enumerate(src.infolist()):
                        name = "../" + info.filename if i == 0 else info.filename
                        zf.writestr(name, src.read(info.filename))
            with self.assertRaises(ValueError):
                post_sr.inspect_post_sr_npz(buf_trav.getvalue())

        # Invalid scales fail closed
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        for bad_scale in (1, 3, 8, 0, -4, True, "4"):
            with self.assertRaises(ValueError, msg=f"bad_scale={bad_scale!r}"):
                post_sr.apply_post_sr(rgb, enable_post_sr=False, scale=bad_scale)  # type: ignore[arg-type]

    def test_output_shapes_non_mutation_and_dni100_lab_l_exact_parity(self) -> None:
        from implementation import post_sr
        import cv2
        import torch
        from torch import nn
        from torch.nn import functional as F

        torch.set_num_threads(2)
        rgb = _synthetic_face_like_rgb256()
        rgb_before = rgb.copy()

        out4, meta4 = post_sr.apply_post_sr(rgb, enable_post_sr=True, scale=4)
        self.assertTrue(np.array_equal(rgb, rgb_before), "apply_post_sr mutated input array")
        self.assertEqual(out4.shape, (1024, 1024, 3))
        self.assertEqual(out4.dtype, np.uint8)
        self.assertTrue(meta4["enabled"] and meta4["applied"])
        self.assertEqual(meta4["scale"], 4)
        self.assertEqual(meta4["model_id"], "realesr_general_x4v3_lab_l_b50")
        self.assertEqual(meta4["color_mode"], "lab_l")
        self.assertEqual(meta4["blend_alpha"], 0.5)
        self.assertIs(meta4["dark_l_tone_enabled"], False)
        self.assertEqual(meta4["output_shape"], [1024, 1024])
        self.assertTrue(meta4["display_only"] and meta4["biometrics_native_256"])
        self.assertTrue(post_sr.is_post_sr_loaded())

        out2, meta2 = post_sr.apply_post_sr(rgb, enable_post_sr=True, scale=2)
        self.assertTrue(np.array_equal(rgb, rgb_before))
        self.assertEqual(out2.shape, (512, 512, 3))
        self.assertEqual(out2.dtype, np.uint8)
        self.assertEqual(meta2["scale"], 2)
        self.assertEqual(meta2["output_shape"], [512, 512])

        # Exact 0-LSB parity against single-file PyTorch realesr-general-x4v3.pth (dni=1.0) + Lab L 0.50 fusion
        pth_a = ROOT / "outputs" / "exp_post_sr" / "models" / "realesr-general-x4v3.pth"
        self.assertTrue(pth_a.is_file(), "Missing reference .pth file")
        self.assertEqual(
            _sha256_file(pth_a),
            "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        )

        ck_a = torch.load(str(pth_a), map_location="cpu", weights_only=True)
        pa = ck_a["params"]
        ref_state = {k: pa[k].float().contiguous() for k in sorted(pa)}

        ref_model = post_sr._build_srvgg_compact(torch, nn, F)
        ref_model.load_state_dict(ref_state, strict=True)
        ref_model.eval()
        loaded_model = post_sr._load_post_sr_model()

        inp_t = torch.from_numpy(
            np.ascontiguousarray(
                np.transpose(rgb.astype(np.float32) / np.float32(255.0), (2, 0, 1))[None],
                dtype=np.float32,
            )
        )
        with torch.no_grad():
            ref_out = ref_model(inp_t)
            npz_out = loaded_model(inp_t)
        self.assertTrue(bool(torch.isfinite(npz_out).all().item()))
        max_f32_diff = float((ref_out - npz_out).abs().max().item())
        self.assertLessEqual(max_f32_diff, 1e-6)
        sr_ref_u8 = (
            np.rint(np.clip(ref_out.squeeze(0).permute(1, 2, 0).numpy(), 0.0, 1.0) * 255.0)
            .clip(0, 255)
            .astype(np.uint8)
        )
        bic4_u8 = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC)
        sr_l = cv2.cvtColor(sr_ref_u8, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        bic_lab = cv2.cvtColor(bic4_u8, cv2.COLOR_RGB2LAB)
        ref_lab = bic_lab.copy()
        ref_lab[..., 0] = np.clip(
            np.rint(0.5 * sr_l + 0.5 * bic_lab[..., 0].astype(np.float32)), 0.0, 255.0
        ).astype(np.uint8)
        ref_u8 = cv2.cvtColor(ref_lab, cv2.COLOR_LAB2RGB)
        self.assertEqual(int(np.max(np.abs(out4.astype(np.int16) - ref_u8.astype(np.int16)))), 0)
        ref_2x = cv2.resize(ref_u8, (512, 512), interpolation=cv2.INTER_AREA)
        self.assertEqual(int(np.max(np.abs(out2.astype(np.int16) - ref_2x.astype(np.int16)))), 0)

    def test_lab_l_chroma_preservation_and_blend_formula(self) -> None:
        from implementation import post_sr
        import cv2

        bic4 = _synthetic_face_like_rgb256()
        sr_base = np.clip(bic4.astype(np.int16) + 25, 0, 255).astype(np.uint8)
        sr_base_lab = cv2.cvtColor(sr_base, cv2.COLOR_RGB2LAB)
        bic_lab = cv2.cvtColor(bic4, cv2.COLOR_RGB2LAB)

        # Verify exact OpenCV Lab L linear blend formula at default alpha=0.5 and custom alpha=0.35
        for alpha in (0.5, 0.35):
            fused = post_sr.fuse_sr_lab_l(sr_base, bic4, blend_alpha=alpha)
            exp_lab = bic_lab.copy()
            exp_lab[..., 0] = np.clip(
                np.rint(
                    alpha * sr_base_lab[..., 0].astype(np.float32)
                    + (1.0 - alpha) * bic_lab[..., 0].astype(np.float32)
                ),
                0.0,
                255.0,
            ).astype(np.uint8)
            expected_rgb = cv2.cvtColor(exp_lab, cv2.COLOR_LAB2RGB)
            self.assertEqual(int(np.max(np.abs(fused.astype(np.int16) - expected_rgb.astype(np.int16)))), 0)

        # Capture exact Lab buffer passed to LAB2RGB to prove a/b channels are bit-identical to bic4
        captured_labs: list[np.ndarray] = []
        orig_cvt = cv2.cvtColor

        def spy_cvt(src, code, *args, **kwargs):
            if code == cv2.COLOR_LAB2RGB:
                captured_labs.append(src.copy())
            return orig_cvt(src, code, *args, **kwargs)

        # Perturb SR chroma strongly while keeping SR Lab L channel matching
        sr_perturbed_lab = sr_base_lab.copy()
        sr_perturbed_lab[..., 1] = np.clip(sr_perturbed_lab[..., 1].astype(np.int16) + 40, 0, 255).astype(np.uint8)
        sr_perturbed_lab[..., 2] = np.clip(sr_perturbed_lab[..., 2].astype(np.int16) - 40, 0, 255).astype(np.uint8)
        sr_perturbed_rgb = cv2.cvtColor(sr_perturbed_lab, cv2.COLOR_LAB2RGB)

        with mock.patch("cv2.cvtColor", side_effect=spy_cvt):
            fused_a = post_sr.fuse_sr_lab_l(sr_base, bic4, blend_alpha=0.5)
            fused_b = post_sr.fuse_sr_lab_l(sr_perturbed_rgb, bic4, blend_alpha=0.5)

        self.assertEqual(len(captured_labs), 2)
        self.assertTrue(np.array_equal(captured_labs[0][..., 1:], bic_lab[..., 1:]))
        self.assertTrue(np.array_equal(captured_labs[1][..., 1:], bic_lab[..., 1:]))
        self.assertTrue(np.array_equal(captured_labs[0][..., 1:], captured_labs[1][..., 1:]))

        # Also prove zero RGB drift when SR chroma perturbation leaves uint8 Lab L unchanged
        sr_p_roundtrip_l = orig_cvt(sr_perturbed_rgb, cv2.COLOR_RGB2LAB)[..., 0]
        same_l_mask = sr_p_roundtrip_l == sr_base_lab[..., 0]
        self.assertTrue(bool(same_l_mask.any()), "Expected pixels with identical roundtripped L")
        self.assertEqual(
            int(np.max(np.abs(fused_a[same_l_mask].astype(np.int16) - fused_b[same_l_mask].astype(np.int16)))),
            0,
        )

    def test_dark_frame_gate_noop_on_normal_and_clean(self) -> None:
        from implementation import post_sr
        import cv2

        self.assertIs(post_sr.POST_SR_DARK_L_TONE_ENABLED, False)

        # Normal/bright frame (mean L >= 55.0) -> gate returns False
        bright = np.full((64, 64, 3), 140, dtype=np.uint8)
        gate_bright, mean_l_bright = post_sr.should_apply_dark_l_gate(bright, is_clean_noop=False)
        self.assertGreaterEqual(mean_l_bright, post_sr.POST_SR_DARK_L_THRESHOLD)
        self.assertFalse(gate_bright)

        # Dark frame (mean L < 55.0) with is_clean_noop=True -> gate returns False
        dark = np.full((64, 64, 3), 20, dtype=np.uint8)
        gate_dark_clean, mean_l_dark_clean = post_sr.should_apply_dark_l_gate(dark, is_clean_noop=True)
        self.assertLess(mean_l_dark_clean, post_sr.POST_SR_DARK_L_THRESHOLD)
        self.assertFalse(gate_dark_clean)

        # Non-clean dark frame (mean L < 55.0) -> gate returns True
        gate_dark, mean_l_dark = post_sr.should_apply_dark_l_gate(dark, is_clean_noop=False)
        self.assertLess(mean_l_dark, post_sr.POST_SR_DARK_L_THRESHOLD)
        self.assertTrue(gate_dark)

        # apply_post_sr MUST keep dark_l_tone_enabled=False even on a dark non-clean frame
        out_dark, meta_dark = post_sr.apply_post_sr(dark, enable_post_sr=True, scale=4, is_clean_noop=False)
        self.assertIs(meta_dark["dark_l_tone_enabled"], False)
        self.assertEqual(meta_dark["color_mode"], "lab_l")
        self.assertEqual(meta_dark["blend_alpha"], 0.5)
        self.assertEqual(out_dark.shape, (256, 256, 3))
        # Sanity check exact match against non-toned forward pass + Lab L fusion
        import torch
        model = post_sr._load_post_sr_model()
        inp_t = torch.from_numpy(
            np.ascontiguousarray(dark.astype(np.float32).transpose(2, 0, 1)[None] / np.float32(255.0))
        )
        with torch.no_grad():
            sr_t = model(inp_t)
        sr_u8 = (
            np.rint(np.clip(sr_t.squeeze(0).permute(1, 2, 0).numpy(), 0.0, 1.0) * 255.0)
            .clip(0, 255)
            .astype(np.uint8)
        )
        bic4 = cv2.resize(dark, (256, 256), interpolation=cv2.INTER_CUBIC)
        expected = post_sr.fuse_sr_lab_l(sr_u8, bic4, blend_alpha=0.5)
        self.assertEqual(int(np.max(np.abs(out_dark.astype(np.int16) - expected.astype(np.int16)))), 0)

    def test_completion_generate_preserves_outside_mask_zero_bytes(self) -> None:
        from implementation import completion_api as capi
        from implementation.completion_runtime import model_contract

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            original = _synthetic_face_like_rgb256()
            mask = np.zeros((256, 256), dtype=np.uint8)
            mask[96:160, 96:160] = 255
            mask_raw = capi.png(mask)
            observed = np.full((256, 256), 255, dtype=np.uint8)
            inp_raw = capi.png(original)

            # Build deterministic worker output with zero changes outside mask
            comp_raw = original.astype(np.float32) / np.float32(255.0)
            comp_raw[mask > 0] = np.clip(comp_raw[mask > 0] * 0.8 + 0.1, 0.0, 1.0)
            final = np.rint(comp_raw * np.float32(255.0)).clip(0, 255).astype(np.uint8)
            final[mask == 0] = original[mask == 0]
            comp_png = capi.png(final)

            def fake_run_worker(record, kind, m_raw=None):
                out_dir = tmp_path / f"worker-{os.urandom(4).hex()}"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "completion.png").write_bytes(comp_png)
                raw_buf = io.BytesIO()
                np.save(raw_buf, comp_raw, allow_pickle=False)
                raw_bytes = raw_buf.getvalue()
                (out_dir / "raw.npy").write_bytes(raw_bytes)
                stages_buf = io.BytesIO()
                np.savez(
                    stages_buf,
                    input_rgb=original,
                    removal_mask=mask // 255,
                    completed_rgb=comp_raw,
                    output_rgb=final,
                )
                stages_bytes = stages_buf.getvalue()
                (out_dir / "stages.npz").write_bytes(stages_bytes)
                contract = model_contract()
                receipt = {
                    **contract,
                    "neural_calls": 1,
                    "output_pins": {
                        "completion.png": {"filename": "completion.png", "bytes": len(comp_png), "sha256": capi.sha(comp_png)},
                        "raw.npy": {"filename": "raw.npy", "bytes": len(raw_bytes), "sha256": capi.sha(raw_bytes)},
                        "stages.npz": {"filename": "stages.npz", "bytes": len(stages_bytes), "sha256": capi.sha(stages_bytes)},
                    },
                    "source_pins": {
                        "input": {"sha256": record["pins"]["input.png"]},
                        "mask": {"sha256": capi.sha(m_raw)},
                    },
                }
                (out_dir / "receipt.json").write_bytes(capi.canonical(receipt))
                result = {
                    "png_path": str(out_dir / "completion.png"),
                    "raw_path": str(out_dir / "raw.npy"),
                    "stages_path": str(out_dir / "stages.npz"),
                    "metadata": receipt,
                }
                return out_dir, result, {"seconds": 0.1, "returncode": 0, "active_owned_processes": 0}

            sess_dir = tmp_path / "sess"
            sess_dir.mkdir()
            (sess_dir / "input.png").write_bytes(inp_raw)
            (sess_dir / "observed.png").write_bytes(capi.png(observed))
            sid = "a" * 32
            rid = "b" * 32
            record = {
                "path": sess_dir,
                "pins": {"input.png": capi.sha(inp_raw), "observed.png": capi.sha(capi.png(observed))},
                "proposals": {},
                "review": {"id": rid, "mask_sha256": capi.sha(mask_raw), "proposal_id": ""},
                "restoration": {"selection": "preconditioned_v34_codeformer", "model": "v3"},
                "input_source_name": "restoration-result.png",
            }
            with mock.patch.dict(capi.SESSIONS, {sid: record}, clear=False), \
                 mock.patch.object(capi, "run_worker", side_effect=fake_run_worker):
                resp_off = capi.generate(sid, mask_raw, rid, True, True)
                self.assertNotIn("post_sr_result", resp_off)
                self.assertNotIn("post_sr_metadata", resp_off)

                record["review"] = {"id": rid, "mask_sha256": capi.sha(mask_raw), "proposal_id": ""}
                resp_on = capi.generate(sid, mask_raw, rid, True, True, enable_post_sr=True, post_sr_scale=4)
                self.assertEqual(resp_on["result_png"], resp_off["result_png"])
                decoded_native = _decode_data_url_png(resp_on["result_png"])
                self.assertEqual(int(np.count_nonzero(decoded_native[mask == 0] != original[mask == 0])), 0)
                sr_img = _decode_data_url_png(resp_on["post_sr_result"])
                self.assertEqual(sr_img.shape, (1024, 1024, 3))
                self.assertTrue(resp_on["post_sr_metadata"]["applied"])
                self.assertTrue(resp_on["post_sr_metadata"]["biometrics_native_256"])

    def test_ui_html_js_and_module_contracts(self) -> None:
        html = (APP_DIR / "templates" / "implementation.html").read_text(encoding="utf-8")
        js = (APP_DIR / "static" / "implementation.js").read_text(encoding="utf-8")
        post_sr_src = (APP_DIR / "implementation" / "post_sr.py").read_text(encoding="utf-8")

        # Required HTML toggle, default unchecked, scale select, biometric note, result download
        self.assertIn('id="brush-enable-post-sr"', html)
        self.assertIn("Display Upscale (Experimental — Visual Only)", html)
        checkbox_m = re.search(r'<input[^>]*id="brush-enable-post-sr"[^>]*>', html)
        self.assertIsNotNone(checkbox_m)
        self.assertNotIn("checked", checkbox_m.group(0))
        self.assertIn('id="brush-post-sr-scale"', html)
        self.assertIn('value="2"', html)
        self.assertIn('value="4" selected', html)
        self.assertIn('id="brush-download-post-sr"', html)
        self.assertIn('id="brush-post-sr-note"', html)
        self.assertIn("Biometric metrics and review records apply to the native 256×256 restoration.", html)

        # Strict CSP & no inline styles / DOM sinks
        self.assertNotIn("style=", html)
        self.assertIsNone(re.search(r"\.style\.", js))
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML"):
            self.assertNotIn(sink, js)
        for token in ("brush-enable-post-sr", "brush-post-sr-scale", "brush-download-post-sr", "post_sr_result"):
            self.assertIn(token, js)

        # Module locks: zero forbidden word, zero research/ imports, zero top-level torch import
        self.assertNotIn("foren" + "sic", post_sr_src.lower())
        self.assertNotIn("research.", post_sr_src)
        self.assertNotIn("research/", post_sr_src)
        tree = ast.parse(post_sr_src)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "torch")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotEqual(node.module.split(".")[0], "torch")


if __name__ == "__main__":
    unittest.main()
