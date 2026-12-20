"""Portable input, V3.4 schema/parity, tamper rejection, and delivery contract tests."""
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from unittest.mock import patch

from implementation import runtime


class PortableRuntimeTests(unittest.TestCase):
    def test_architecture_source_hash_allows_only_line_ending_conversion(self):
        source = b"class FrozenModel:\n    pass\n"
        fingerprint = runtime.architecture_source_sha256(source)
        self.assertEqual(fingerprint, runtime.architecture_source_sha256(source.replace(b"\n", b"\r\n")))
        self.assertNotEqual(fingerprint, runtime.architecture_source_sha256(source.replace(b"pass", b"return")))
        self.assertNotEqual(fingerprint, runtime.architecture_source_sha256(source + b"\n"))
        with self.assertRaises(ValueError):
            runtime.architecture_source_sha256(b"class FrozenModel:\r    pass\n")
        self.assertIn("implementation.architecture_v34", runtime.ARCHITECTURE_SOURCES)
        for binding in runtime.ARCHITECTURE_SOURCES.values():
            self.assertEqual(runtime.architecture_file_sha256(runtime.ROOT / binding["path"]), binding["sha256"])

    def test_import_constructs_no_model_or_torch(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; import implementation.runtime; import implementation.model_worker; assert 'torch' not in sys.modules"],
            cwd=root, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exact_model_schema_and_selection(self):
        shapes = runtime.v34_shapes()
        self.assertEqual(len(shapes), 344)
        self.assertEqual(sum(math.prod(shape) for shape in shapes.values()), 2241395)
        contract = runtime.model_contract("v3")
        self.assertEqual(contract["frozen_tensors"], 859)
        self.assertEqual(contract["arch_variant"], "v34")
        self.assertEqual(contract["v34_state_sha"], runtime.V34_STATE)
        self.assertEqual(set(contract["assets"]), {"codeformer.pth", "v34_precond_modules.npz"})
        for invalid in ("v2", "u96", "u64", "successor"):
            with self.assertRaises(ValueError):
                runtime.model_contract(invalid)

    def test_bounded_input_decoding(self):
        stream = io.BytesIO()
        Image.new("RGB", (25, 35), (29, 133, 225)).save(stream, format="PNG")
        decoded = runtime.decode_crop(stream.getvalue())
        self.assertEqual(decoded.shape, (35, 25, 3))
        self.assertEqual(decoded.dtype, np.uint8)
        for contents in (b"", b"bad image", b"0" * (runtime.MAX_IMAGE_BYTES + 1)):
            with self.assertRaises(ValueError):
                runtime.decode_crop(contents)
        for image, format_name in ((Image.new("RGB", (1601, 1)), "PNG"), (Image.new("RGB", (1, 1)), "GIF")):
            stream = io.BytesIO()
            image.save(stream, format=format_name)
            with self.assertRaises(ValueError):
                runtime.decode_crop(stream.getvalue())

    def test_neutral_pad_geometry_and_exact_support_delivery(self):
        rgb = np.full((6, 2, 3), [7, 73, 231], dtype=np.uint8)
        canvas, observed, removal, geometry = runtime.prepare_crop(rgb)
        self.assertEqual(geometry["native_size"], [2, 6])
        self.assertEqual(geometry["native_center_offset"], [2, 0])
        self.assertEqual(canvas.shape, (256, 256, 3))
        self.assertFalse(removal.any())
        self.assertTrue((canvas[:, :40] == 128).all())
        proposed = np.full((256, 256, 3), np.float32(0.501), dtype=np.float32)
        raw, pixels = runtime.delivered_views(proposed, canvas, observed)
        np.testing.assert_array_equal(raw[~observed], canvas[~observed].astype(np.float32) / np.float32(255))
        np.testing.assert_array_equal(pixels[~observed], canvas[~observed])
        np.testing.assert_array_equal(pixels[observed], np.floor(proposed[observed] * np.float32(255)).astype(np.uint8))
        self.assertTrue((proposed == np.float32(0.501)).all())

    def test_invalid_delivery_refused(self):
        canvas, observed, _, _ = runtime.prepare_crop(np.zeros((3, 3, 3), dtype=np.uint8))
        for raw in (np.zeros((256, 256, 3), dtype=np.float64), np.full((256, 256, 3), np.nan, dtype=np.float32),
                    np.full((256, 256, 3), 1.1, dtype=np.float32)):
            with self.assertRaises(ValueError):
                runtime.delivered_views(raw, canvas, observed)

    def test_v34_npz_requires_exact_unique_finite_arrays(self):
        arrays = {name: np.zeros(shape, np.float32) for name, shape in runtime.v34_shapes().items()}
        stream = io.BytesIO()
        np.savez(stream, **arrays)
        parsed = runtime.inspect_v34_npz(stream.getvalue())
        self.assertEqual(set(parsed), set(arrays))
        self.assertEqual(runtime.numpy_state_sha(parsed), runtime.numpy_state_sha(arrays))
        arrays[next(iter(arrays))].flat[0] = np.nan
        stream = io.BytesIO()
        np.savez(stream, **arrays)
        with self.assertRaises(ValueError):
            runtime.inspect_v34_npz(stream.getvalue())
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("../array.npy", b"bad")
        with self.assertRaises(ValueError):
            runtime.inspect_v34_npz(stream.getvalue())

    def test_bad_image_failure_records_zero_forward_attempts(self):
        from implementation.model_worker import run_request
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            image = folder / "crop.png"
            image.write_bytes(b"invalid image")
            output = folder / "result"
            with self.assertRaises(ValueError):
                run_request({"input_path": str(image), "model": "v3", "output_dir": str(output)})
            status = json.loads((output / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["phase"], "loading")
            self.assertEqual(status["forward_attempts"], 0)
            self.assertEqual(status["forward_returns"], 0)
            self.assertTrue(status["failed"])
            self.assertFalse((output / "raw.npy").exists())
            self.assertFalse((output / "restoration.png").exists())

    def test_v34_real_cpu_forward_tamper_rejection_and_observed_preservation(self):
        cf_path = runtime.MODEL_DIR / "codeformer.pth"
        v34_path = runtime.MODEL_DIR / "v34_precond_modules.npz"
        if not (cf_path.is_file() and v34_path.is_file()):
            self.skipTest("V3.4 model weights not staged in MODEL_DIR.")
        import torch
        from implementation.architecture_v34 import PreConditionedCodeFormerV34, load_v34_modules_npz, v34_shapes

        self.assertEqual(runtime.v34_shapes(), v34_shapes())
        net = runtime.load_frozen_cpu_restorer("v3")
        self.assertEqual(net.validate_invariants(), {"pass": True, "frozen_tensors": 859, "model": "v3"})

        # Tamper rejection: flipping one byte inside v34_precond_modules.npz must fail load.
        with tempfile.TemporaryDirectory(dir=runtime.ROOT / "scratch") as tmp_dir:
            tamper_dir = Path(tmp_dir)
            shutil.copyfile(cf_path, tamper_dir / "codeformer.pth")
            raw_v34 = bytearray(v34_path.read_bytes())
            raw_v34[-1] ^= 0xFF
            (tamper_dir / "v34_precond_modules.npz").write_bytes(bytes(raw_v34))
            with self.assertRaises(ValueError):
                runtime.load_frozen_cpu_restorer("v3", model_dir=tamper_dir)

        # Real non-square crop CPU forward + exact ~observed neutral-128 preservation + parity
        rng = np.random.default_rng(2026)
        crop = rng.integers(20, 235, size=(120, 80, 3), dtype=np.uint8)
        canvas, observed, _, _ = runtime.prepare_crop(crop)
        self.assertFalse(observed.all())
        with torch.no_grad():
            raw = net.restore_canvas(canvas, observed=observed)
            raw_delivered, pixels_delivered = runtime.delivered_views(raw, canvas, observed)
            # Independent PreConditionedCodeFormerV34 parity check
            ref = PreConditionedCodeFormerV34().eval()
            ref.base.load_state_dict(torch.load(cf_path, map_location="cpu", weights_only=True)["params_ema"], strict=True)
            load_v34_modules_npz(v34_path, ref)
            inp_t = torch.from_numpy(canvas.transpose(2, 0, 1).copy()).to(dtype=torch.float32)[None] / 255.0
            obs_t = torch.from_numpy(observed.astype(np.float32))[None, None]
            ref_raw = ref(inp_t, obs_t)["y_256"][0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32)

        self.assertEqual(net.last_base_calls, 1)
        self.assertEqual(net.last_telemetry["arch_variant"], "v34")
        self.assertEqual(net.last_telemetry["v34_state_sha"], runtime.V34_STATE)
        for key in ("w_pred", "g_photo", "g_pre", "alpha_clean"):
            self.assertTrue(math.isfinite(net.last_telemetry[key]))
        np.testing.assert_array_equal(raw_delivered[~observed], canvas[~observed].astype(np.float32) / np.float32(255.0))
        np.testing.assert_array_equal(pixels_delivered[~observed], canvas[~observed])
        self.assertLessEqual(float(np.max(np.abs(raw - ref_raw))), 1e-6)


class Stage1AlignmentAndIsolationTests(unittest.TestCase):
    """Verify Stage-1 FFHQ Sim(2) align, post-V3.4 BiSeNet face+hair+cap isolation, and safe fallbacks."""

    @staticmethod
    def _make_106_from_5pt(pts5: np.ndarray) -> np.ndarray:
        """Build anatomically valid 106-pt array whose 5-pt indices [38, 88, 86, 52, 61] equal pts5."""
        pts = np.zeros((106, 2), dtype=np.float32)
        le, re, nose, lm, rm = pts5
        cx = float(0.5 * (le[0] + re[0]))
        cy = float(0.5 * (le[1] + rm[1]))
        dx = float(np.hypot(re[0] - le[0], re[1] - le[1]))
        # Jawline 0..32 ellipse arc around lower face.
        angles = np.linspace(0.0, np.pi, 33, dtype=np.float32)
        pts[0:33, 0] = cx - dx * 0.95 * np.cos(angles)
        pts[0:33, 1] = cy + dx * 1.15 * np.sin(angles) - dx * 0.10
        # Left brow 43..51 and right brow 97..105.
        for i in range(9):
            t = (i - 4) / 4.0
            pts[43 + i] = [le[0] + t * dx * 0.25, le[1] - dx * 0.22]
            pts[97 + i] = [re[0] + t * dx * 0.25, re[1] - dx * 0.22]
        # Fill remaining points inside face center so in_bounds check passes cleanly.
        for idx in range(106):
            if idx not in range(0, 33) and idx not in range(43, 52) and idx not in range(97, 106):
                pts[idx] = [cx, cy]
        pts[38] = le
        pts[88] = re
        pts[86] = nose
        pts[52] = lm
        pts[61] = rm
        return pts

    @staticmethod
    def _make_fake_net(capture: dict):
        class _FakeRestorer:
            def __init__(self):
                self.last_forward_sites = ("32", "64", "128", "256")
                self.last_base_calls = 1
                self.last_telemetry = {
                    "arch_variant": "v34",
                    "w_pred": 0.5,
                    "g_photo": 0.1,
                    "g_pre": 0.2,
                    "alpha_clean": 0.3,
                    "v34_state_sha": runtime.V34_STATE,
                }

            def restore_canvas(self, canvas, observed=None):
                capture["canvas"] = canvas.copy()
                capture["observed"] = None if observed is None else observed.copy()
                capture.setdefault("events", []).append("restore_canvas")
                # Return normalized canvas shifted slightly so restoration is distinguishable.
                return np.clip(canvas.astype(np.float32) / np.float32(255.0), np.float32(0.0), np.float32(1.0))

        return _FakeRestorer()

    def test_synthetic_non_face_bypasses_alignment_and_isolation(self):
        from implementation import model_worker

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            img_path = folder / "synthetic.png"
            # Non-square synthetic crop with neutral padding bars on left/right.
            crop = np.full((120, 80, 3), [42, 180, 95], dtype=np.uint8)
            Image.fromarray(crop).save(img_path, format="PNG")
            out_dir = folder / "out"
            capture = {}

            # No 106-pt landmarks, no YuNet, and BiSeNet returns all background (0 face pixels < 100).
            bprob_bg = np.zeros((19, 256, 256), dtype=np.float32)
            bprob_bg[0] = 1.0
            with (
                patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
                patch.object(model_worker, "_detect_yunet_5pt", return_value=None),
                patch.object(model_worker, "_run_bisenet_safe", return_value=bprob_bg),
                patch.object(model_worker, "load_frozen_cpu_restorer", return_value=self._make_fake_net(capture)),
            ):
                res = model_worker.run_request({"input_path": str(img_path), "model": "v3", "output_dir": str(out_dir)})

            meta = res["metadata"]
            self.assertFalse(meta["ffhq_alignment"]["applied"])
            self.assertFalse(meta["face_isolation"]["applied"])
            self.assertNotIn("full_bg_png_path", res)
            self.assertFalse((out_dir / "restoration_full_bg.png").exists())
            self.assertEqual(meta["forward_attempts"], 1)
            self.assertEqual(meta["forward_returns"], 1)
            # Observed pixels stayed [42, 180, 95] (NOT replaced by #808080 neutral gray).
            pixels = np.asarray(Image.open(out_dir / "restoration.png"))
            self.assertTrue((pixels[128, 128] == np.array([42, 180, 95])).all())

    def test_ffhq_sim2_align_post_v34_visible_face_guided_matte_isolation(self):
        from implementation import model_worker

        ffhq = np.asarray(model_worker._FFHQ_5PT_256_TUPLE, dtype=np.float32)
        # Rotate source landmarks by +14 deg and translate (+12, -8) so alignment MUST activate.
        ang = np.deg2rad(14.0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
        center = ffhq.mean(axis=0)
        tilted_5pt = ((ffhq - center) @ rot.T) + center + np.array([12.0, -8.0], dtype=np.float32)
        pts106_tilted = self._make_106_from_5pt(tilted_5pt)
        pts106_aligned = self._make_106_from_5pt(ffhq)

        # Build non-square input: bright magenta bg clutter outside face/hair/cap, dark hair/cap above brow.
        crop = np.full((256, 200, 3), [240, 10, 240], dtype=np.uint8)
        crop[20:215, 25:175] = [210, 170, 145]
        crop[20:95, 25:175] = [45, 35, 30]

        # Build BiSeNet seg + OFIQ visible-face probability px on post-V3.4 output:
        # face skin (1), hair above brow (17), cap above hair (18), wide glasses flare wing (6) sticking outside hull,
        # peripheral bg/neck wedge inside hull perimeter with px < 0.48, neck (14), collar (16),
        # AND central KN95 mask inside lower inner hull labeled class 16 (cloth) -> MUST stay intact for Step 5!
        bprob = np.zeros((19, 256, 256), dtype=np.float32)
        yy, xx = np.mgrid[:256, :256]
        bprob[0] = 1.0
        skin_zone = ((xx - 128) ** 2 + (yy - 135) ** 2) <= 44 ** 2
        hair_zone = ((xx - 128) ** 2 + (yy - 76) ** 2) <= 30 ** 2
        cap_zone = ((xx - 128) ** 2 + (yy - 44) ** 2) <= 22 ** 2
        glasses_in = (yy >= 112) & (yy <= 128) & (xx >= 88) & (xx <= 168)
        flare_wing_out = (yy >= 112) & (yy <= 128) & (xx >= 195) & (xx <= 222)  # horizontal flare wing outside hull
        neck_zone = (yy >= 226) & (yy < 240) & (xx >= 105) & (xx < 151)
        collar_zone = (yy >= 240) & (xx >= 70) & (xx < 186)
        kn95_inside_hull = (yy >= 152) & (yy <= 186) & (xx >= 104) & (xx <= 152)
        for cls_idx, mask in (
            (1, skin_zone),
            (17, hair_zone),
            (18, cap_zone),
            (6, glasses_in | flare_wing_out),
            (14, neck_zone),
            (16, collar_zone),
        ):
            bprob[:, mask] = 0.0
            bprob[cls_idx, mask] = 1.0
        bprob[:, kn95_inside_hull] = 0.0
        bprob[16, kn95_inside_hull] = 1.0

        px = np.zeros((256, 256), dtype=np.float32)
        px[skin_zone] = 0.92
        px[kn95_inside_hull] = 0.15  # occluded by KN95 mask inside central hull

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            img_path = folder / "tilted.png"
            Image.fromarray(crop).save(img_path, format="PNG")
            out_dir = folder / "out"
            capture = {}

            lms_calls = [(pts106_tilted, tilted_5pt), (pts106_aligned, ffhq)]

            def _fake_lms(_rgb):
                capture.setdefault("events", []).append("lms106")
                return lms_calls.pop(0) if lms_calls else (pts106_aligned, ffhq)

            def _fake_bisenet(_rgb):
                capture.setdefault("events", []).append("bisenet")
                return (bprob, px)

            with (
                patch.object(model_worker, "_detect_landmarks_106_safe", side_effect=_fake_lms),
                patch.object(model_worker, "_run_bisenet_safe", side_effect=_fake_bisenet),
                patch.object(model_worker, "_probe_v34_safe", return_value={"p_clean": 0.95, "blur": 0.0, "exposure": 0.0, "noise": 0.0}),
                patch.object(model_worker, "load_frozen_cpu_restorer", return_value=self._make_fake_net(capture)),
            ):
                res = model_worker.run_request({"input_path": str(img_path), "model": "v3", "output_dir": str(out_dir)})

            meta = res["metadata"]
            self.assertTrue(meta["ffhq_alignment"]["applied"])
            self.assertEqual(meta["ffhq_alignment"]["source"], "2d106det")
            self.assertGreater(abs(meta["ffhq_alignment"]["roll_deg"]), 10.0)
            self.assertTrue(meta["face_isolation"]["applied"])
            self.assertEqual(meta["face_isolation"]["stage"], "post_v34")
            self.assertEqual(meta["face_isolation"]["mode"], "visible_face_only_guided_matte")
            self.assertEqual(meta["face_isolation"]["bisenet_hair_pixels"], 0)
            self.assertEqual(meta["face_isolation"]["bisenet_hat_pixels"], 0)
            self.assertGreater(meta["face_isolation"]["flare_wing_sheared_px"], 100)
            self.assertTrue(meta["face_isolation"]["ofiq_px_used"])
            self.assertEqual(meta["forward_attempts"], 1)
            self.assertEqual(meta["forward_returns"], 1)

            # BiSeNet MUST execute AFTER V3.4 restore_canvas (never before).
            events = capture["events"]
            self.assertLess(events.index("restore_canvas"), events.index("bisenet"))

            # Direct check on _build_face_keep_mask: keeps central KN95 + in-hull glasses,
            # excludes outer hair (17), cap (18), horizontal flare wing outside hull, neck (14), collar (16).
            dummy_rgb = np.full((256, 256, 3), 120, dtype=np.uint8)
            with (
                patch.object(model_worker, "_run_bisenet_safe", return_value=(bprob, px)),
                patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(pts106_aligned, ffhq)),
            ):
                fk, fk_info = model_worker._build_face_keep_mask(dummy_rgb, np.ones((256, 256), dtype=bool), pts106_aligned, "2d106det")
            self.assertIsNotNone(fk)
            self.assertTrue(fk[168, 128])   # central KN95 inside inner hull preserved for Step 5
            self.assertTrue(fk[120, 128])   # glasses inside eye/brow hull preserved
            self.assertFalse(fk[120, 210])  # horizontal lens-flare wing outside hull sheared to 0 px
            self.assertFalse(fk[44, 128])   # outer cap/hat (18) removed from visible-face output
            self.assertFalse(fk[66, 128])   # outer hair blob (17) removed from visible-face output
            self.assertFalse(fk[232, 128])  # neck (14) excluded
            self.assertFalse(fk[245, 128])  # collar (16) excluded
            self.assertEqual(fk_info["bisenet_hair_pixels"], 0)
            self.assertEqual(fk_info["bisenet_hat_pixels"], 0)

            # Peripheral hull non-face leakage check: bg/neck wedge inside hull perimeter with px < 0.48 MUST be rejected.
            hull2 = model_worker._face_hull_safe(pts106_aligned, dilate_px=2, forehead_lift=0.29)
            bprob_perim = bprob.copy()
            px_perim = px.copy()
            jaw_edge = hull2 & (yy >= 165) & (xx <= 88)
            if jaw_edge.any():
                bprob_perim[:, jaw_edge] = 0.0
                bprob_perim[0, jaw_edge] = 1.0  # background/cabin wedge inside hull perimeter
                px_perim[jaw_edge] = 0.12
                with (
                    patch.object(model_worker, "_run_bisenet_safe", return_value=(bprob_perim, px_perim)),
                    patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(pts106_aligned, ffhq)),
                ):
                    fk_perim, _ = model_worker._build_face_keep_mask(dummy_rgb, np.ones((256, 256), dtype=bool), pts106_aligned, "2d106det")
                self.assertEqual(int((fk_perim & jaw_edge).sum()), 0)

            # Post-V3.4: restoration.png isolates bg + outer hair/cap to #808080 while restoration_full_bg.png preserves them.
            pixels_iso = np.asarray(Image.open(out_dir / "restoration.png"))
            full_bg_path = Path(res["full_bg_png_path"])
            self.assertTrue(full_bg_path.is_file())
            self.assertEqual(meta["face_isolation"]["full_bg_file_sha256"], hashlib.sha256(full_bg_path.read_bytes()).hexdigest())
            pixels_bg = np.asarray(Image.open(full_bg_path))

            # Background at (12, 40) and outer cap at (44, 128) are neutral #808080 in isolated view, preserved in full_bg!
            self.assertTrue(np.all(np.abs(pixels_iso[12, 40].astype(int) - 128) <= 2))
            self.assertTrue(np.all(np.abs(pixels_iso[44, 128].astype(int) - 128) <= 2))
            self.assertGreater(int(pixels_bg[12, 40, 0]), 220)
            self.assertLess(int(pixels_bg[12, 40, 1]), 30)
            self.assertLess(int(pixels_bg[44, 128, 0]), 70)

            # Verify bit-exact delivered_views contract on raw.npy + restoration.png.
            raw = np.load(out_dir / "raw.npy", allow_pickle=False)
            canvas, observed, _, _ = runtime.prepare_crop(crop)
            np.testing.assert_array_equal(raw[~observed], canvas[~observed].astype(np.float32) / np.float32(255.0))
            np.testing.assert_array_equal(pixels_iso[~observed], canvas[~observed])

    def test_native_coordinate_isolation_removes_outer_hair_and_preserves_full_bg(self):
        from implementation import model_worker

        ffhq = np.asarray(model_worker._FFHQ_5PT_256_TUPLE, dtype=np.float32)
        ang = np.deg2rad(-16.0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
        center = ffhq.mean(axis=0)
        tilted_5pt = ((ffhq - center) * np.float32(0.86) @ rot.T) + center
        pts106_tilted = self._make_106_from_5pt(tilted_5pt)

        # Full 256x256 crop with dark-brown outer hair extending to top-left corner (14, 18),
        # face skin in center, and blue collar at bottom.
        crop = np.full((256, 256, 3), [35, 22, 18], dtype=np.uint8)
        crop[70:200, 70:190] = [195, 160, 138]
        crop[225:, :] = [20, 40, 210]

        bprob_native = np.zeros((19, 256, 256), dtype=np.float32)
        bprob_native[0] = 1.0
        yy, xx = np.mgrid[:256, :256]
        face_mask = (yy >= 70) & (yy < 200) & (xx >= 70) & (xx < 190)
        hair_mask = (yy >= 4) & (yy < 160) & (xx >= 8) & (xx < 248) & (~face_mask)
        collar_mask = yy >= 225
        for cls_idx, mask in ((1, face_mask), (17, hair_mask), (16, collar_mask)):
            bprob_native[:, mask] = 0.0
            bprob_native[cls_idx, mask] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            img_path = folder / "tilted_hair.png"
            Image.fromarray(crop).save(img_path, format="PNG")
            out_dir = folder / "out"
            capture = {}

            with (
                patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(pts106_tilted, tilted_5pt)),
                patch.object(model_worker, "_run_bisenet_safe", return_value=bprob_native),
                patch.object(model_worker, "_probe_v34_safe", return_value={"p_clean": 0.95, "blur": 0.0, "exposure": 0.0, "noise": 0.0}),
                patch.object(model_worker, "load_frozen_cpu_restorer", return_value=self._make_fake_net(capture)),
            ):
                res = model_worker.run_request({"input_path": str(img_path), "model": "v3", "output_dir": str(out_dir)})

            self.assertTrue(res["metadata"]["ffhq_alignment"]["applied"])
            self.assertTrue(res["metadata"]["face_isolation"]["applied"])
            pixels_iso = np.asarray(Image.open(out_dir / "restoration.png"))
            pixels_bg = np.asarray(Image.open(res["full_bg_png_path"]))
            # Outer hair at (14, 18) and blue collar at (244, 128) are BOTH cleanly stripped to neutral #808080
            # in visible-face default output, while restoration_full_bg.png preserves outer hair intact!
            self.assertTrue(np.all(np.abs(pixels_iso[14, 18].astype(int) - 128) <= 3))
            self.assertTrue(np.all(np.abs(pixels_iso[244, 128].astype(int) - 128) <= 3))
            self.assertGreater(int(pixels_iso[135, 130, 0]), 175)  # visible face skin preserved
            self.assertLess(int(pixels_bg[14, 18, 0]), 60)         # outer hair preserved in full_bg

    def test_glare_damping_visibility_lift_and_clean_portrait_no_harm(self):
        from implementation import model_worker

        obs = np.ones((256, 256), dtype=bool)
        yy, xx = np.mgrid[:256, :256].astype(np.float32)
        face_oval = ((xx - 128.0) / 58.0) ** 2 + ((yy - 128.0) / 72.0) ** 2 <= 1.0
        alpha = face_oval.astype(np.float32)
        seg = np.zeros((256, 256), dtype=np.int64)
        seg[face_oval] = 1

        # 1) Pre-V3.4 specular glare + chromatic flare damping reduces >=242 hotspots on degraded face
        glared = np.full((256, 256, 3), [135, 112, 98], dtype=np.uint8)
        glared[85:115, 95:160] = [255, 252, 245]   # specular white blotch
        glared[115:132, 82:174] = [230, 252, 85]   # neon yellow/green lens flare
        deg_probe = {"p_clean": 0.0, "blur": 0.90, "exposure": 0.30, "noise": 0.10}
        damped, d_info = model_worker._damp_specular_glare_pre_v34(glared, obs, None, deg_probe)
        self.assertTrue(d_info["applied"])
        self.assertLess(d_info["sat242_px_after"], d_info["sat242_px_before"])

        # Clean portrait probe MUST bypass pre-V3.4 damping with 0% pixel change.
        clean_probe = {"p_clean": 0.96, "blur": 0.0, "exposure": 0.0, "noise": 0.0}
        clean_out, c_info = model_worker._damp_specular_glare_pre_v34(glared, obs, None, clean_probe)
        self.assertFalse(c_info["applied"])
        np.testing.assert_array_equal(clean_out, glared)

        # 2) Post-V3.4 visibility lift raises dim skin & compresses >=245 highlights, while clean probe is bit-exact no-op.
        dim_face = np.full((256, 256, 3), 0.28, dtype=np.float32)
        # Add gentle facial structure gradient so skin_l_std >= 3.0
        grad = 0.06 * np.sin(xx * 0.08) * np.cos(yy * 0.07)
        dim_face = np.clip(dim_face + grad[..., None], 0.0, 1.0).astype(np.float32)
        dim_face[85:105, 110:146] = np.float32(252.0 / 255.0)  # clipped highlight spot

        enh, e_info = model_worker._enhance_visible_face_post_v34(dim_face, alpha, seg, deg_probe, {"alpha_clean": 0.1})
        self.assertTrue(e_info["applied"])
        self.assertGreater(e_info["skin_l_med_after"], e_info["skin_l_med_before"] + 15.0)
        sat_before = int(((dim_face.max(axis=2) >= 245.0 / 255.0) & face_oval).sum())
        sat_after = int(((enh.max(axis=2) >= 245.0 / 255.0) & face_oval).sum())
        self.assertLess(sat_after, sat_before)

        enh_clean, ec_info = model_worker._enhance_visible_face_post_v34(dim_face, alpha, seg, clean_probe, {"alpha_clean": 0.9})
        self.assertFalse(ec_info["applied"])
        np.testing.assert_array_equal(enh_clean, dim_face)

    def test_canonical_bypass_and_bounded_onnx_runtime_exception_fallback(self):
        from implementation import automatic_covering, model_worker

        ffhq = np.asarray(model_worker._FFHQ_5PT_256_TUPLE, dtype=np.float32)
        pts106_canon = self._make_106_from_5pt(ffhq)
        canvas = np.full((256, 256, 3), 120, dtype=np.uint8)
        observed = np.ones((256, 256), dtype=bool)

        # Already canonical (roll=0, offset=0, scale=1) -> bypass Sim(2) warp.
        with patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(pts106_canon, ffhq)):
            _c, _o, mat, _p, info = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertIsNone(mat)
        self.assertFalse(info["applied"])

        # Moderate tilted CCTV perspective residual (~9.1 px < 11.5 px) -> MUST accept alignment!
        ang = np.deg2rad(-9.0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
        center = ffhq.mean(axis=0)
        tilted_9px = ((ffhq - center) @ rot.T) + center + np.array([8.0, -5.0], dtype=np.float32)
        tilted_9px[2] += np.array([15.0, -14.0], dtype=np.float32)
        tilted_9px[3] += np.array([-8.0, 9.0], dtype=np.float32)
        with patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, tilted_9px)):
            _c, _o, mat_ok, _p, info_ok = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertGreater(info_ok["reproj_err_px"], 6.0)
        self.assertLess(info_ok["reproj_err_px"], 11.5)
        self.assertIsNotNone(mat_ok)
        self.assertTrue(info_ok["applied"])

        # Wild outlier reprojection error (>= 11.5 px) -> bypass Sim(2) warp.
        bad_5pt = ffhq.copy()
        bad_5pt[0] += np.array([28.0, -28.0], dtype=np.float32)
        bad_5pt[4] += np.array([-28.0, 28.0], dtype=np.float32)
        with patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, bad_5pt)):
            _c, _o, mat_bad, _p, info_bad = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertIsNone(mat_bad)
        self.assertFalse(info_bad["applied"])
        self.assertGreaterEqual(info_bad["reproj_err_px"], 11.5)

        # Extreme roll (> 55 deg) -> bypass Sim(2) warp.
        ang_big = np.deg2rad(62.0)
        rot_big = np.array([[np.cos(ang_big), -np.sin(ang_big)], [np.sin(ang_big), np.cos(ang_big)]], dtype=np.float32)
        rolled_5pt = ((ffhq - center) @ rot_big.T) + center
        with patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, rolled_5pt)):
            _c, _o, mat_roll, _p, info_roll = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertIsNone(mat_roll)
        self.assertFalse(info_roll["applied"])

        # Degenerate scale (> 2.8) -> bypass Sim(2) warp.
        tiny_5pt = (ffhq - center) * np.float32(0.30) + center
        with patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, tiny_5pt)):
            _c, _o, mat_scale, _p, info_scale = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertIsNone(mat_scale)
        self.assertFalse(info_scale["applied"])

        # Real ONNX Runtime pybind11 exception + RuntimeError must be caught cleanly by bounded fallback.
        exc_list: list[Exception] = [RuntimeError("simulated ort failure")]
        try:
            from onnxruntime.capi import onnxruntime_pybind11_state as ort_state

            for name in ("Fail", "RuntimeException", "InvalidGraph", "NoSuchFile"):
                cls = getattr(ort_state, name, None)
                if isinstance(cls, type) and issubclass(cls, Exception):
                    exc_list.append(cls("simulated native ort pybind11 error"))
                    break
        except ImportError:
            pass

        for exc in exc_list:
            with self.subTest(exc_type=type(exc).__name__):
                with (
                    patch.object(automatic_covering, "_run_landmarks_106", side_effect=exc),
                    patch.object(automatic_covering, "_run_onnx_models", side_effect=exc),
                ):
                    self.assertEqual(model_worker._detect_landmarks_106_safe(canvas), (None, None))
                    self.assertIsNone(model_worker._run_bisenet_safe(canvas))

    def test_scrfd_consensus_rejects_bogus_2d106det_roll_and_drift_outliers(self):
        from implementation import model_worker

        ffhq = np.asarray(model_worker._FFHQ_5PT_256_TUPLE, dtype=np.float32)
        canvas = np.full((256, 256, 3), 130, dtype=np.uint8)
        observed = np.ones((256, 256), dtype=bool)
        center = ffhq.mean(axis=0)

        # SCRFD detects a clean near-upright face (-3.0 deg), while 2d106det hallucinates +21.5 deg roll.
        ang_scrfd = np.deg2rad(-3.0)
        rot_s = np.array([[np.cos(ang_scrfd), -np.sin(ang_scrfd)], [np.sin(ang_scrfd), np.cos(ang_scrfd)]], dtype=np.float32)
        scrfd_5pt = ((ffhq - center) @ rot_s.T) + center

        ang_bogus = np.deg2rad(21.5)
        rot_b = np.array([[np.cos(ang_bogus), -np.sin(ang_bogus)], [np.sin(ang_bogus), np.cos(ang_bogus)]], dtype=np.float32)
        bogus_5pt = ((ffhq - center) @ rot_b.T) + center
        bogus_106 = self._make_106_from_5pt(bogus_5pt)

        with (
            patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(scrfd_5pt, (60.0, 50.0, 136.0, 156.0))),
            patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(bogus_106, bogus_5pt)),
        ):
            _c, _o, mat, pts106_out, info = model_worker._prepare_ffhq_alignment(canvas, observed)

        self.assertEqual(info["source"], "scrfd")
        self.assertTrue(info["rejected_2d106det"])
        self.assertIsNone(pts106_out)
        # Because SCRFD is near-upright (-3.0 deg < 5.0 deg), alignment is cleanly bypassed (no bogus +21.5 deg warp!).
        self.assertIsNone(mat)
        self.assertFalse(info["applied"])
        self.assertEqual(info.get("bypass_reason"), "near_upright")

        # Eye-midpoint drift > 18 px must also reject 2d106det while keeping SCRFD alignment.
        drifted_5pt = scrfd_5pt + np.array([22.0, 6.0], dtype=np.float32)
        drifted_106 = self._make_106_from_5pt(drifted_5pt)
        with (
            patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(scrfd_5pt, (60.0, 50.0, 136.0, 156.0))),
            patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(drifted_106, drifted_5pt)),
        ):
            _c2, _o2, _m2, pts106_out2, info2 = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertTrue(info2["rejected_2d106det"])
        self.assertIsNone(pts106_out2)

    def test_three_quarter_yaw_and_tight_crop_eye_boundary_guards(self):
        from implementation import model_worker

        ffhq = np.asarray(model_worker._FFHQ_5PT_256_TUPLE, dtype=np.float32)
        canvas = np.full((256, 256, 3), 140, dtype=np.uint8)
        observed = np.ones((256, 256), dtype=bool)

        # 1) Upright 3/4 yaw (nose shifted +14 px -> yaw_ratio ~ 0.22 >= 0.16, |roll| < 5 deg) -> bypass warp!
        yaw_upright = ffhq.copy()
        yaw_upright[2, 0] += 14.0
        with (
            patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(yaw_upright, (60.0, 50.0, 136.0, 156.0))),
            patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
        ):
            _c, _o, mat, _p, info = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertGreaterEqual(info["yaw_ratio"], 0.16)
        self.assertEqual(info["alignment_mode"], "yaw_vertical_sim2")
        self.assertIsNone(mat)
        self.assertFalse(info["applied"])
        self.assertEqual(info.get("bypass_reason"), "yaw_near_upright")

        # 2) Tilted 3/4 yaw (+14 deg) -> uses yaw_vertical_sim2 (immune to horizontal foreshortening).
        center = yaw_upright.mean(axis=0)
        ang = np.deg2rad(14.0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
        yaw_tilted = ((yaw_upright - center) @ rot.T) + center
        with (
            patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(yaw_tilted, (60.0, 50.0, 136.0, 156.0))),
            patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
        ):
            _c2, _o2, mat2, _p2, info2 = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertEqual(info2["alignment_mode"], "yaw_vertical_sim2")
        self.assertIsNotNone(mat2)
        self.assertTrue(info2["applied"])

        # 3) Tight crop where alignment pushes an eye within < 28 px of observed edge -> bypass warp!
        tight_obs = np.zeros((256, 256), dtype=bool)
        tight_obs[:, 68:188] = True  # narrow 120px strip; far eye sits ~28px from right edge before shift
        shifted_tilted = ((ffhq - ffhq.mean(axis=0)) @ rot.T) + ffhq.mean(axis=0) + np.array([22.0, 0.0], dtype=np.float32)
        with (
            patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(shifted_tilted, (80.0, 50.0, 100.0, 150.0))),
            patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
        ):
            _c3, _o3, mat3, _p3, info3 = model_worker._prepare_ffhq_alignment(canvas, tight_obs)
        self.assertIsNone(mat3)
        self.assertFalse(info3["applied"])
        self.assertEqual(info3.get("bypass_reason"), "tight_crop_eye_boundary")

    def test_prewarp_replicate_fill_and_feathered_inverse_paste_zero_seam(self):
        from implementation import model_worker

        ffhq = np.asarray(model_worker._FFHQ_5PT_256_TUPLE, dtype=np.float32)
        ang = np.deg2rad(18.0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
        center = ffhq.mean(axis=0)
        tilted_5pt = ((ffhq - center) @ rot.T) + center

        # Warm-colored non-square crop (256x190) so prepare_crop adds gray (128,128,128) left/right bars.
        crop = np.full((256, 190, 3), [215, 165, 120], dtype=np.uint8)
        canvas, observed, _, _ = runtime.prepare_crop(crop)
        self.assertFalse(observed.all())

        # 1) Pre-warp replicate fill must prevent gray (128,128,128) bars from bleeding into aligned_canvas.
        with (
            patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(tilted_5pt, (55.0, 50.0, 145.0, 155.0))),
            patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
        ):
            aligned_canvas, aligned_obs, mat, _p, info = model_worker._prepare_ffhq_alignment(canvas, observed)
        self.assertTrue(info["applied"])
        self.assertIsNotNone(mat)
        # Every pixel in aligned_canvas (even corners outside aligned_obs) must stay warm [215,165,120], zero 128 gray bleed!
        self.assertGreater(int(aligned_canvas[..., 0].min()), 200)
        self.assertLess(int(aligned_canvas[..., 2].max()), 135)

        # 2) Feathered inverse paste: even if restored output shifts brightness by +40/255,
        #    the gradient across the rotated aligned_obs boundary in raw_full_bg must be smooth (no hard step seam!).
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            img_path = folder / "warm_tilted.png"
            Image.fromarray(crop).save(img_path, format="PNG")
            out_dir = folder / "out"

            class _BrightRestorer:
                def __init__(self):
                    self.last_forward_sites = ("256",)
                    self.last_base_calls = 1
                    self.last_telemetry = {"arch_variant": "v34", "w_pred": 0.5, "g_photo": 0.1, "g_pre": 0.2, "alpha_clean": 0.3, "v34_state_sha": runtime.V34_STATE}

                def restore_canvas(self, c_in, observed=None):
                    return np.clip(c_in.astype(np.float32) / np.float32(255.0) + np.float32(40.0 / 255.0), 0.0, 1.0)

            bprob_bg = np.zeros((19, 256, 256), dtype=np.float32)
            bprob_bg[0] = 1.0
            with (
                patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(tilted_5pt, (55.0, 50.0, 145.0, 155.0))),
                patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
                patch.object(model_worker, "_run_bisenet_safe", return_value=bprob_bg),
                patch.object(model_worker, "_probe_v34_safe", return_value={"p_clean": 0.95, "blur": 0.0, "exposure": 0.0, "noise": 0.0}),
                patch.object(model_worker, "load_frozen_cpu_restorer", return_value=_BrightRestorer()),
            ):
                model_worker.run_request({"input_path": str(img_path), "model": "v3", "output_dir": str(out_dir)})

            pixels = np.asarray(Image.open(out_dir / "restoration.png"))
            # ~observed padding remains bit-exact neutral gray (128,128,128).
            np.testing.assert_array_equal(pixels[~observed], canvas[~observed])
            # Inside observed (excluding 2px from observed border), max adjacent-pixel jump must be smooth (<= 8/255, not a 40/255 box seam!).
            obs_inner = observed.copy()
            obs_inner[:, :36] = False
            obs_inner[:, 220:] = False
            obs_inner[:3, :] = False
            obs_inner[-3:, :] = False
            dx = np.abs(np.diff(pixels[..., 0].astype(np.int16), axis=1))
            dy = np.abs(np.diff(pixels[..., 0].astype(np.int16), axis=0))
            max_step_x = int(dx[obs_inner[:, :-1] & obs_inner[:, 1:]].max())
            max_step_y = int(dy[obs_inner[:-1, :] & obs_inner[1:, :]].max())
            self.assertLessEqual(max(max_step_x, max_step_y), 8)

    def test_occluded_matte_collapse_guard_and_face_blur_variance(self):
        from implementation import model_worker

        yy, xx = np.mgrid[:256, :256]
        obs = np.ones((256, 256), dtype=bool)
        dummy_rgb = np.full((256, 256, 3), [170, 140, 120], dtype=np.uint8)
        dummy_rgb[::4, ::4] = [210, 180, 155]

        # 1) <100 px with glasses-only / insufficient visible face pixels returns insufficient_face_pixels.
        bprob_tiny = np.zeros((19, 256, 256), dtype=np.float32)
        bprob_tiny[0] = 1.0
        tiny_skin = (yy >= 120) & (yy < 128) & (xx >= 120) & (xx < 128)  # 64 px skin
        detached_glasses = (yy >= 40) & (yy < 55) & (xx >= 40) & (xx < 55)  # 225 px detached glasses -> filtered out
        bprob_tiny[0, tiny_skin | detached_glasses] = 0.0
        bprob_tiny[1, tiny_skin] = 1.0
        bprob_tiny[6, detached_glasses] = 1.0
        with (
            patch.object(model_worker, "_run_bisenet_safe", return_value=bprob_tiny),
            patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
            patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(None, None)),
            patch.object(model_worker, "_detect_yunet_5pt_and_box", return_value=(None, None)),
        ):
            fk_tiny, ps_tiny, _, _, info_tiny = model_worker._compute_visible_face_components(
                dummy_rgb, obs, None, "none"
            )
        self.assertIsNone(fk_tiny)
        self.assertIsNone(ps_tiny)
        self.assertFalse(info_tiny["applied"])
        self.assertEqual(info_tiny["reason"], "insufficient_face_pixels")

        # 2) Collapsed matte (1200 px, 1.8% < 8% and < 4000 px) aborts cleanly with occluded_matte_collapse_fallback.
        bprob_collapse = np.zeros((19, 256, 256), dtype=np.float32)
        bprob_collapse[0] = 1.0
        sliver = (yy >= 90) & (yy < 120) & (xx >= 100) & (xx < 140)  # 1200 px
        bprob_collapse[0, sliver] = 0.0
        bprob_collapse[1, sliver] = 1.0
        with (
            patch.object(model_worker, "_run_bisenet_safe", return_value=bprob_collapse),
            patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
        ):
            fk_col, ps_col, _, _, info_col = model_worker._compute_visible_face_components(
                dummy_rgb, obs, None, "none"
            )
        self.assertIsNone(fk_col)
        self.assertIsNone(ps_col)
        self.assertFalse(info_col["applied"])
        self.assertEqual(info_col["reason"], "occluded_matte_collapse_fallback")
        self.assertEqual(info_col["collapsed_face_keep_px"], 1200)
        self.assertLess(info_col["collapsed_face_keep_fraction"], 0.08)

        # 3) End-to-end run_request: collapsed matte preserves full canvas (no #808080 wipe) & omits face_blur_variance,
        #    while healthy matte (>= 4000 px & >= 8%) emits finite face_blur_variance inside eroded matte!
        bprob_healthy = np.zeros((19, 256, 256), dtype=np.float32)
        bprob_healthy[0] = 1.0
        healthy_mask = (yy >= 68) & (yy < 198) & (xx >= 68) & (xx < 188)  # 15600 px (~23.8%)
        bprob_healthy[0, healthy_mask] = 0.0
        bprob_healthy[1, healthy_mask] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            img_path = folder / "face.png"
            Image.fromarray(dummy_rgb).save(img_path, format="PNG")
            capture_a, capture_b = {}, {}

            with (
                patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
                patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(None, None)),
                patch.object(model_worker, "_detect_yunet_5pt_and_box", return_value=(None, None)),
                patch.object(model_worker, "_run_bisenet_safe", return_value=bprob_collapse),
                patch.object(model_worker, "_probe_v34_safe", return_value={"p_clean": 0.9, "blur": 0.0, "exposure": 0.0, "noise": 0.0}),
                patch.object(model_worker, "load_frozen_cpu_restorer", return_value=self._make_fake_net(capture_a)),
            ):
                res_col = model_worker.run_request({"input_path": str(img_path), "model": "v3", "output_dir": str(folder / "out_col")})
            self.assertFalse(res_col["metadata"]["face_isolation"]["applied"])
            self.assertEqual(res_col["metadata"]["face_isolation"]["reason"], "occluded_matte_collapse_fallback")
            self.assertNotIn("face_blur_variance", res_col["metadata"]["face_isolation"])
            self.assertNotIn("full_bg_png_path", res_col)
            px_col = np.asarray(Image.open(folder / "out_col" / "restoration.png"))
            self.assertGreater(int(px_col[10, 10, 0]), 155)  # full canvas preserved, not neutral 128

            with (
                patch.object(model_worker, "_detect_landmarks_106_safe", return_value=(None, None)),
                patch.object(model_worker, "_detect_scrfd_5pt_and_box", return_value=(None, None)),
                patch.object(model_worker, "_detect_yunet_5pt_and_box", return_value=(None, None)),
                patch.object(model_worker, "_run_bisenet_safe", return_value=bprob_healthy),
                patch.object(model_worker, "_probe_v34_safe", return_value={"p_clean": 0.9, "blur": 0.0, "exposure": 0.0, "noise": 0.0}),
                patch.object(model_worker, "load_frozen_cpu_restorer", return_value=self._make_fake_net(capture_b)),
            ):
                res_ok = model_worker.run_request({"input_path": str(img_path), "model": "v3", "output_dir": str(folder / "out_ok")})
            iso_ok = res_ok["metadata"]["face_isolation"]
            self.assertTrue(iso_ok["applied"])
            self.assertIn("face_blur_variance", iso_ok)
            self.assertIsInstance(iso_ok["face_blur_variance"], float)
            self.assertGreater(iso_ok["face_blur_variance"], 0.0)


if __name__ == "__main__":
    unittest.main()
