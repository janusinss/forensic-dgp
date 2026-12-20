"""Targeted post-defense unit tests: Operating Envelope, R1 alignment/LAB/moire, Step 5 gate & eye guards."""
from __future__ import annotations

import ast
import asyncio
import base64
import io
import json
from pathlib import Path
import unittest
import zipfile

import cv2
import numpy as np
from PIL import Image

from implementation import app as controller
from implementation import automatic_covering as ac
from implementation import completion_api
from implementation import completion_runtime as cr
from implementation import face_alignment_r1 as fa
from implementation import runtime as r1_runtime
from implementation import scanline_cleanup as sc
from implementation import skin_tone_policy as stp
from implementation.preparation import png as encode_png

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = REPO_ROOT / "integrated_app"
FILIPINO_PORTRAIT = REPO_ROOT / "test_images" / "883307605_872160035956443_8961643136430294767_n.jpg"
FILIPINO_KN95_SHOT = (
    REPO_ROOT / "test_outputs" / "filipino (2).png"
    if (REPO_ROOT / "test_outputs" / "filipino (2).png").is_file()
    else REPO_ROOT / "test_outputs" / "v1" / "filipino (2).png"
)


class _MemUpload:
    def __init__(self, data: bytes, filename: str = "sample.png"):
        self._data = data
        self.filename = filename

    async def read(self, size: int = -1) -> bytes:
        return self._data if size < 0 else self._data[:size]


def _decode_data_url_png(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def _synthetic_textured_face(h: int = 128, w: int = 128) -> np.ndarray:
    yy, xx = np.indices((h, w), dtype=np.float32)
    r = np.clip(145 + 22 * np.sin(xx * 0.25) + 15 * np.cos(yy * 0.22), 40, 220)
    g = np.clip(122 + 18 * np.cos(xx * 0.21) + 12 * np.sin(yy * 0.27), 35, 210)
    b = np.clip(102 + 15 * np.sin((xx + yy) * 0.19), 30, 200)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


class PostDefenseOperatingEnvelopeTests(unittest.TestCase):
    def test_low_native_resolution_23px_floor(self):
        tiny = _synthetic_textured_face(22, 22)
        orig, obs, _, _ = r1_runtime.prepare_crop(tiny)
        advisories, cond = controller.assess_operating_condition(
            tiny, orig, obs, signals={"blur_variance": 42.0}
        )
        codes = [a["code"] for a in advisories]
        self.assertIn("low_native_resolution", codes)
        self.assertEqual(cond["tier"], "out_of_scope_warning")
        self.assertEqual(cond["measurements"]["native_face_width_px"], 22)
        self.assertEqual(cond["thresholds"]["min_native_face_width_px"], 24)

        # Also catch a <=23px face box inside a slightly larger padded crop.
        padded = _synthetic_textured_face(36, 36)
        orig_p, obs_p, _, _ = r1_runtime.prepare_crop(padded)
        adv_p, cond_p = controller.assess_operating_condition(
            padded, orig_p, obs_p, signals={"blur_variance": 50.0}, face_box=[8, 8, 20, 22]
        )
        self.assertIn("low_native_resolution", [a["code"] for a in adv_p])
        self.assertEqual(cond_p["measurements"]["native_face_width_px"], 20)
        self.assertEqual(cond_p["tier"], "out_of_scope_warning")

    def test_crushed_luminance_floor_advisory(self):
        dark = np.full((128, 128, 3), 5, dtype=np.uint8)
        dark[10:20, 10:20] = 60  # non-constant so image is valid
        orig, obs, _, _ = r1_runtime.prepare_crop(dark)
        advisories, cond = controller.assess_operating_condition(
            dark, orig, obs, signals={"blur_variance": 25.0}
        )
        codes = [a["code"] for a in advisories]
        self.assertIn("crushed_luminance_floor", codes)
        self.assertEqual(cond["tier"], "out_of_scope_warning")
        self.assertGreaterEqual(cond["measurements"]["dark_crush_ratio"], 0.25)

    def test_behind_glass_and_mirror_glare_wording(self):
        img = _synthetic_textured_face(128, 128)
        orig, obs, _, _ = r1_runtime.prepare_crop(img)
        orig[70:170, 90:145] = 252  # strong clipped specular reflection across core face
        advisories, cond = controller.assess_operating_condition(
            img, orig, obs, signals={"blur_variance": 50.0}
        )
        glare_items = [a for a in advisories if a["code"] == "behind_glass_glare"]
        self.assertEqual(len(glare_items), 1)
        msg = glare_items[0]["message"].lower()
        self.assertIn("glass", msg)
        self.assertIn("windshield", msg)
        self.assertIn("mirror", msg)
        self.assertEqual(cond["tier"], "out_of_scope_warning")

    def test_screen_moire_and_steep_pose_trigger_out_of_scope(self):
        img = _synthetic_textured_face(128, 128)
        orig, obs, _, _ = r1_runtime.prepare_crop(img)
        advisories, cond = controller.assess_operating_condition(
            img,
            orig,
            obs,
            signals={"blur_variance": 40.0},
            r1_alignment_info={"roll_deg": 31.5, "yaw_proxy": 0.41},
            moire_report={"detected": True, "period_px": 6.0},
        )
        codes = [a["code"] for a in advisories]
        self.assertIn("steep_pose", codes)
        self.assertIn("screen_moire", codes)
        self.assertTrue(cond["measurements"]["screen_moire_detected"])
        self.assertEqual(cond["tier"], "out_of_scope_warning")

    def test_optimal_condition_zero_false_positives(self):
        img = _synthetic_textured_face(128, 128)
        orig, obs, _, _ = r1_runtime.prepare_crop(img)
        advisories, cond = controller.assess_operating_condition(
            img, orig, obs, signals={"blur_variance": 85.0}
        )
        self.assertEqual(advisories, [])
        self.assertEqual(cond["tier"], "optimal")
        self.assertEqual(cond["advisory_codes"], [])

        if FILIPINO_PORTRAIT.is_file():
            nat = np.asarray(Image.open(FILIPINO_PORTRAIT).convert("RGB"))
            o2, b2, _, _ = r1_runtime.prepare_crop(nat)
            adv2, cond2 = controller.assess_operating_condition(
                nat, o2, b2, signals={"blur_variance": 120.0}
            )
            self.assertNotIn("low_native_resolution", [a["code"] for a in adv2])
            self.assertNotIn("crushed_luminance_floor", [a["code"] for a in adv2])
            self.assertEqual(cond2["tier"], "optimal")

    def test_restore_audit_zip_contains_operating_condition(self):
        tiny = _synthetic_textured_face(20, 20)
        res = asyncio.run(
            controller.restore(
                file=_MemUpload(encode_png(tiny), "tiny.png"),
                protect_mask=None,
                apply_mask=None,
                model="v3",
                restoration="off",
                preparation_mode="bypass",
                radius=1.0,
                preview_id="",
                confirmed=False,
                capture_id="",
                picture_crop="",
                input_review="picture_upload",
                match_blur=False,
                include_bundle=True,
                include_smoothed_frame=False,
            )
        )
        self.assertIn("operating_condition", res["metadata"])
        self.assertEqual(res["metadata"]["operating_condition"]["tier"], "out_of_scope_warning")
        self.assertIn("low_native_resolution", res["metadata"]["operating_condition"]["advisory_codes"])
        zip_bytes = base64.b64decode(res["bundle"].split(",", 1)[1])
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            rest_json = json.loads(zf.read("restoration.json").decode("utf-8"))
        self.assertEqual(rest_json["operating_condition"]["tier"], "out_of_scope_warning")
        self.assertEqual(rest_json["operating_condition"]["measurements"]["native_crop_width_px"], 20)


class PostDefenseR1SafeguardTests(unittest.TestCase):
    def test_face_alignment_r1_lazy_imports_and_feathered_unwarp(self):
        src = Path(fa.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertNotIn("torch", top_imports)
        self.assertNotIn("onnxruntime", top_imports)

        # Synthetic shifted 5-pt landmarks -> align -> feathered unwarp preserves exterior padding.
        img = _synthetic_textured_face(256, 256)
        obs = np.zeros((256, 256), dtype=bool)
        obs[:, 20:236] = True
        img[~obs] = 128
        src_pts = fa._FFHQ_5PT_256 + np.array([12.0, -9.0], dtype=np.float32)
        mat = fa._umeyama_similarity(src_pts, fa._FFHQ_5PT_256)
        self.assertIsNotNone(mat)
        warped = fa.warp_to_ffhq_256(img, obs, mat)
        unwarped_f, _ = fa.unwarp_from_ffhq_256(
            warped.astype(np.float32) / 255.0, mat, obs, img
        )
        self.assertEqual(unwarped_f.shape, (256, 256, 3))
        self.assertTrue(np.isfinite(unwarped_f).all())
        self.assertTrue(np.allclose(unwarped_f[~obs], img[~obs].astype(np.float32) / 255.0, atol=1e-5))

    def test_skin_tone_policy_anchors_shift_and_preserves_monochrome(self):
        # Warm skin canvas shifted greenish -> LAB anchoring reduces deltaE_ab.
        obs = np.ones((256, 256), dtype=bool)
        ref_u8 = np.full((256, 256, 3), (185, 138, 112), dtype=np.uint8)
        shifted_f = np.full((256, 256, 3), (158 / 255.0, 152 / 255.0, 128 / 255.0), dtype=np.float32)
        anchored, rep = stp.preserve_r1_color_and_skin(shifted_f, ref_u8, obs)
        self.assertTrue(rep["applied"])
        self.assertLess(rep["delta_e_ab_after"], rep["delta_e_ab_before"])

        # Monochrome CCTV guard strongly suppresses false chroma on grayscale inputs.
        gray_u8 = np.full((256, 256, 3), 110, dtype=np.uint8)
        colored_f = np.full((256, 256, 3), (0.52, 0.41, 0.35), dtype=np.float32)
        mono_out, mono_rep = stp.preserve_r1_color_and_skin(colored_f, gray_u8, obs)
        self.assertTrue(mono_rep["monochrome_guarded"])
        in_spread = float((colored_f.max(axis=2) - colored_f.min(axis=2)).mean())
        out_spread = float((mono_out.max(axis=2) - mono_out.min(axis=2)).mean())
        self.assertLess(out_spread, 0.25 * in_spread)

    def test_vertical_moire_detector_stripes_and_clean_zero_fp(self):
        yy, xx = np.indices((256, 256), dtype=np.float32)
        striped = np.clip(128.0 + 26.0 * np.cos(2.0 * np.pi * xx / 6.0), 0, 255).astype(np.uint8)
        rgb_striped = np.stack([striped, striped, striped], axis=-1)
        det = sc.detect_vertical_moire(rgb_striped)
        self.assertIsNotNone(det)

        if FILIPINO_PORTRAIT.is_file():
            clean = np.asarray(Image.open(FILIPINO_PORTRAIT).convert("RGB"))
            self.assertIsNone(sc.detect_vertical_moire(clean))

    @unittest.skipUnless(FILIPINO_PORTRAIT.is_file(), "Requires bundled Filipino portrait test image.")
    def test_guardrail1_tilted_clear_photo_bit_exact_bypass(self):
        from unittest import mock

        rgb = np.asarray(Image.open(FILIPINO_PORTRAIT).convert("RGB"))
        h, w = rgb.shape[:2]
        tilted = cv2.warpAffine(
            rgb,
            cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 12.0, 1.0),
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        uploaded_bytes = encode_png(tilted)
        expected_256, _, _, _ = r1_runtime.prepare_crop(tilted)
        seen_selected = []

        def _fake_clean_forward(selected_bytes, _model):
            seen_selected.append(selected_bytes)
            arr256, _, _, _ = r1_runtime.prepare_crop(controller.decode_original(selected_bytes))
            buf = io.BytesIO()
            np.save(buf, arr256.astype(np.float32) / np.float32(255.0), allow_pickle=False)
            return buf.getvalue(), encode_png(arr256), {"mock": True}

        clean_prescreen = {
            "need_heavy_mosaic": False,
            "any_suspected": False,
            "blk_noise": False,
            "irr_hint": False,
            "paste_hint": False,
            "rot_hint": False,
            "max_grid_score": 0.0,
            "flat_n": 0.1,
            "v34_codec": 0.0,
        }
        with (
            mock.patch("implementation.v34_probe.is_clean_control_probe", return_value=True),
            mock.patch("implementation.automatic_preparation.structural_mosaic_prescreen", return_value=clean_prescreen),
            mock.patch("implementation.app.one_forward", side_effect=_fake_clean_forward),
        ):
            res = asyncio.run(
                controller.restore(
                    file=_MemUpload(uploaded_bytes, "tilted_clear.png"),
                    protect_mask=None,
                    apply_mask=None,
                    model="v3",
                    restoration="auto",
                    preparation_mode="automatic",
                    radius=1.0,
                    preview_id="",
                    confirmed=False,
                    capture_id="",
                    picture_crop="",
                    input_review="picture_upload",
                    match_blur=True,
                    include_bundle=False,
                    include_smoothed_frame=False,
                )
            )
        auto_dec = res["metadata"].get("automatic_preparation") or {}
        self.assertEqual(auto_dec.get("reason"), "clean_control_v34_fast_path")
        self.assertIsNone(res["metadata"].get("alignment"))
        self.assertIsNone(res["metadata"].get("r1_ffhq_alignment"))
        self.assertIsNone(res["metadata"].get("skin_tone_policy"))
        self.assertEqual(len(seen_selected), 1)
        self.assertEqual(seen_selected[0], uploaded_bytes, "Clean fast-path must not warp tilted input before V3.4.")
        orig_256 = _decode_data_url_png(res["original_input"])
        out_256 = _decode_data_url_png(res["result"])
        self.assertTrue(np.array_equal(orig_256, expected_256))
        self.assertTrue(np.array_equal(orig_256, out_256), "Clear tilted face must preserve 0.00000 MAE bit-exact.")


class PostDefenseStep5OcclusionGateTests(unittest.TestCase):
    def test_face_roi_tiers_and_operating_condition_merge(self):
        obs = np.ones((256, 256), dtype=bool)
        geo = cr.compute_face_roi_geometry(None, obs)
        face = geo["face_roi"]
        ys, xs = np.nonzero(face)
        order = np.argsort(ys)
        n_face = order.size

        def _mask_fraction(frac: float) -> np.ndarray:
            m = np.zeros((256, 256), dtype=np.uint8)
            k = int(round(frac * n_face))
            sel = order[n_face - k :]
            m[ys[sel], xs[sel]] = 255
            return m

        v_ok = cr.visibility_check256(_mask_fraction(0.35), observed=obs)
        self.assertFalse(v_ok["rejected"])
        self.assertEqual(v_ok["coverage_tier"], "ok")

        v_caution = cr.visibility_check256(_mask_fraction(0.56), observed=obs)
        self.assertFalse(v_caution["rejected"])
        self.assertEqual(v_caution["coverage_tier"], "caution")

        v_block = cr.visibility_check256(_mask_fraction(0.70), observed=obs)
        self.assertTrue(v_block["rejected"])
        self.assertEqual(v_block["coverage_tier"], "blocked")
        self.assertIn("Too little", v_block["rejection_reason"])

        # Obliterating 3 of 4 core feature boxes triggers hard block even when total face ROI < 65%.
        m_3feat = np.zeros((256, 256), dtype=np.uint8)
        for fname in ("left_eye", "right_eye", "nose"):
            x1, y1, x2, y2 = geo["bands"][fname]
            m_3feat[y1:y2, x1:x2] = 255
        v_3feat = cr.visibility_check256(m_3feat, observed=obs)
        self.assertTrue(v_3feat["rejected"])
        self.assertEqual(v_3feat["coverage_tier"], "blocked")
        self.assertGreaterEqual(len(v_3feat["obliterated_features"]), 3)

        # Merge into operating_condition escalates cleanly.
        r1_meta = {"operating_condition": {"tier": "optimal", "policy": "operating-envelope-v1", "advisory_codes": [], "measurements": {}}}
        m_caut = completion_api._merge_completion_operating_condition(r1_meta, v_caution)
        self.assertEqual(m_caut["tier"], "advisory")
        self.assertIn("moderate_high_occlusion_caution", m_caut["advisory_codes"])

        m_blk = completion_api._merge_completion_operating_condition(r1_meta, v_block)
        self.assertEqual(m_blk["tier"], "hard_blocked")
        self.assertIn("heavy_occlusion_blocked", m_blk["advisory_codes"])
        self.assertGreaterEqual(m_blk["measurements"]["face_roi_occlusion_pct"], 65.0)

    def test_eye_exclusion_polygon_protects_visible_eyes(self):
        pts106 = np.zeros((106, 2), dtype=np.float32)
        # Populate left eye (33..42) and right eye (87..96) polygons around canonical eye centers.
        angles = np.linspace(0, 2 * np.pi, 10, endpoint=False)
        for k, idx in enumerate(range(33, 43)):
            pts106[idx] = [96.0 + 10.0 * np.cos(angles[k]), 120.0 + 5.0 * np.sin(angles[k])]
        for k, idx in enumerate(range(87, 97)):
            pts106[idx] = [160.0 + 10.0 * np.cos(angles[k]), 120.0 + 5.0 * np.sin(angles[k])]
        eye_poly = ac._eye_exclusion_mask_from_106(pts106, dilate_px=4)
        self.assertTrue(eye_poly[120, 96])
        self.assertTrue(eye_poly[120, 160])
        self.assertFalse(eye_poly[185, 128])  # mouth/chin area untouched

    @unittest.skipUnless(FILIPINO_PORTRAIT.is_file(), "Requires bundled Filipino portrait test image.")
    def test_uncovered_zero_fp_and_completion_zero_exterior_diff(self):
        cr.verify_architecture_sources()
        rgb = np.asarray(Image.open(FILIPINO_PORTRAIT).convert("RGB"))
        sq, obs, _, _ = r1_runtime.prepare_crop(rgb)
        det_mask, _ = ac.detect_face_covering(
            sq, np.zeros((256, 256), np.float32), np.zeros((256, 256), np.uint8), obs
        )
        self.assertEqual(int((det_mask > 0).sum()), 0, "Uncovered Filipino portrait must have 0 FP.")

        # Small synthetic bar mask -> Step 5 completion keeps 100% of exterior pixels bit-exact.
        bar_img = sq.copy()
        bar_mask = np.zeros((256, 256), dtype=np.uint8)
        bar_img[112:128, 86:170] = (20, 20, 24)
        bar_mask[112:128, 86:170] = 1
        out = cr.complete(bar_img, bar_mask, max_passes=1)["output_rgb"]
        self.assertTrue(
            np.array_equal(out[bar_mask == 0], bar_img[bar_mask == 0]),
            "Step 5 completion must keep 0 px exterior diff.",
        )

    @unittest.skipUnless(FILIPINO_KN95_SHOT.is_file(), "Requires filipino (2).png KN95+glasses screenshot.")
    def test_kn95_plus_clear_glasses_hollow_cutout_and_hard_block(self):
        arr = np.asarray(Image.open(FILIPINO_KN95_SHOT).convert("RGB"))
        h, w = arr.shape[:2]
        sub = arr[: min(h, 355), : min(w, w // 3 + 20)]
        r, g, b = sub[..., 0].astype(int), sub[..., 1].astype(int), sub[..., 2].astype(int)
        is_content = (~((r < 35) & (g < 50) & (b < 45))) & (~((r > 240) & (g > 242) & (b > 238)))
        ys = np.flatnonzero(is_content.mean(axis=1) > 0.58)
        y0 = int(ys[0])
        xs = np.flatnonzero(is_content[ys[0] : min(ys[-1] + 1, ys[0] + 312), :].mean(axis=0) > 0.58)
        x0 = int(xs[0])
        side = min(int(xs[-1]) + 1 - x0, int(ys[-1]) + 1 - y0, 309)
        crop = arr[y0 + 5 : y0 + side - 5, x0 + 5 : x0 + side - 5]
        sq = np.asarray(Image.fromarray(crop).resize((256, 256), Image.Resampling.BILINEAR)).copy()
        is_gray = (np.abs(sq.astype(np.int16) - 128).max(axis=2) <= 9).mean(axis=0) > 0.75
        non_pad = np.flatnonzero(~is_gray)
        obs = np.zeros((256, 256), dtype=bool)
        obs[:, int(non_pad[0]) + 1 : int(non_pad[-1])] = True
        sq[~obs] = 128

        mask, meta = ac.detect_face_covering(
            sq, np.zeros((256, 256), np.float32), np.zeros((256, 256), np.uint8), obs
        )
        vis = meta["visibility"]
        self.assertTrue(vis["rejected"])
        self.assertEqual(vis["coverage_tier"], "blocked")
        self.assertGreaterEqual(vis["face_roi_occlusion_pct"], 65.0)
        # Verify clear-glasses hollow eye cutouts: at least one visible eye landmark center stays unmasked (0).
        pts106 = ac._run_landmarks_106(sq)
        if pts106 is not None:
            pts5 = ac.landmarks_5pt_from_106(pts106)
            re_x, re_y = int(round(pts5[0, 0])), int(round(pts5[0, 1]))
            le_x, le_y = int(round(pts5[1, 0])), int(round(pts5[1, 1]))
            self.assertEqual(int(mask[re_y, re_x]), 0, "Right clear-lens eye center should remain unmasked.")
            self.assertEqual(int(mask[le_y, le_x]), 0, "Left clear-lens eye center should remain unmasked.")

    def test_alignment_pre_step3_gates_tiny_blur_proportions_and_roll_only(self):
        img = _synthetic_textured_face(256, 256)
        # Add crisp facial feature contrast so landmark-ROI sharpness reflects a non-blurred face.
        cv2.circle(img, (96, 120), 10, (25, 22, 20), -1)
        cv2.circle(img, (160, 120), 10, (25, 22, 20), -1)
        cv2.line(img, (100, 186), (156, 186), (40, 28, 28), 3)
        cv2.line(img, (128, 125), (128, 160), (60, 48, 42), 2)
        obs = np.ones((256, 256), dtype=bool)
        geo_ok = {"native_size": [128, 128], "native_center_offset": [0, 0]}

        # 1) Tiny native crop (<= 28 px) skips alignment upfront -> unaligned_fallback.
        res_tiny = fa.estimate_r1_ffhq_alignment(
            img, obs, geometry={"native_size": [24, 26], "native_center_offset": [1, 0]}, blur_variance=12.0
        )
        self.assertFalse(res_tiny["applied"])
        self.assertEqual(res_tiny["route"], "unaligned_fallback")
        self.assertEqual(res_tiny["skip_reason"], "tiny_native_crop")

        # 2) Extreme blur (< 1.5 px^2) skips alignment upfront -> unaligned_fallback.
        res_blur = fa.estimate_r1_ffhq_alignment(img, obs, geometry=geo_ok, blur_variance=0.95)
        self.assertFalse(res_blur["applied"])
        self.assertEqual(res_blur["route"], "unaligned_fallback")
        self.assertEqual(res_blur["skip_reason"], "extreme_blur_unreliable_landmarks")

        # 3) Abnormal facial proportions (collapsed nose-mouth triangle) rejected upfront.
        bad_pts = np.array(
            [[96.0, 120.0], [160.0, 120.0], [128.0, 178.0], [100.0, 182.0], [156.0, 182.0]],
            dtype=np.float32,
        )
        ok_prop, reason = fa._validate_landmark_proportions(bad_pts)
        self.assertFalse(ok_prop)
        self.assertEqual(reason, "collapsed_nose_mouth_triangle")

        # 4) Marginal blur (1.5..4.5 px^2) with 12 deg tilt downgrades to roll_only (scale=1.0, offset=0.0).
        rot_m = cv2.getRotationMatrix2D((128.0, 128.0), -12.0, 1.0).astype(np.float32)
        tilted_pts = (np.hstack([fa._FFHQ_5PT_256, np.ones((5, 1), np.float32)]) @ rot_m.T).astype(np.float32)
        rec_tilted = {
            "score": 0.85,
            "box": [16, 16, 96, 96],
            "landmarks": (tilted_pts * 0.5).tolist(),
        }
        res_marg = fa.estimate_r1_ffhq_alignment(
            img, obs, face_record=rec_tilted, geometry=geo_ok, blur_variance=2.4
        )
        self.assertTrue(res_marg["applied"])
        self.assertEqual(res_marg["route"], "roll_only")
        self.assertEqual(res_marg["scale"], 1.0)
        self.assertEqual(res_marg["offset_px"], 0.0)
        self.assertGreater(abs(res_marg["roll_deg"]), 8.0)

        # 5) Same tilted landmarks on sharper crop (blur_variance=14.0) use full aligned_5pt.
        res_sharp = fa.estimate_r1_ffhq_alignment(
            img, obs, face_record=rec_tilted, geometry=geo_ok, blur_variance=14.0
        )
        self.assertTrue(res_sharp["applied"])
        self.assertEqual(res_sharp["route"], "aligned_5pt")

        # 6) Scale outside [0.75, 1.35] rejected upfront.
        tiny_lms = ((fa._FFHQ_5PT_256 - 128.0) * 0.55 + 128.0) * 0.5
        rec_scale = {"score": 0.90, "box": [24, 24, 80, 80], "landmarks": tiny_lms.tolist()}
        res_scale = fa.estimate_r1_ffhq_alignment(
            img, obs, face_record=rec_scale, geometry=geo_ok, blur_variance=12.0
        )
        self.assertFalse(res_scale["applied"])
        self.assertEqual(res_scale["route"], "unaligned_fallback")
        self.assertEqual(res_scale["skip_reason"], "out_of_safety_bounds")

    def test_alignment_post_restoration_consistency_catches_collapse(self):
        img = _synthetic_textured_face(256, 256)
        obs = np.ones((256, 256), dtype=bool)
        ok_chk = fa.verify_aligned_restoration_consistency(img, img, obs, pre_confidence=0.60)
        self.assertTrue(ok_chk["ok"])
        self.assertGreater(ok_chk["structural_corr"], 0.98)

        # Inverted/scrambled blob collapses structural correlation -> flags rare fallback.
        collapsed = (255 - img).astype(np.uint8)
        bad_chk = fa.verify_aligned_restoration_consistency(collapsed, img, obs, pre_confidence=0.60)
        self.assertFalse(bad_chk["ok"])
        self.assertEqual(bad_chk["reason"], "structural_correlation_collapse")

    def test_m2_fft2d_wedge_active_content_preserves_letterbox_without_ringing(self):
        yy, xx = np.indices((256, 256), dtype=np.float32)
        base = np.clip(120.0 + 30.0 * np.sin(yy / 24.0) + 18.0 * np.cos(xx / 28.0), 0, 255)
        stripes = 24.0 * np.cos(2.0 * np.pi * xx / 6.5)
        noisy = np.clip(base + stripes, 0, 255).astype(np.uint8)
        rgb = np.stack([noisy, noisy, noisy], axis=-1)
        clean_rgb = np.stack([base.astype(np.uint8)] * 3, axis=-1)
        # Add neutral-128 letterbox sidebars on left/right (24 px each)
        rgb[:, :24] = 128
        rgb[:, 232:] = 128

        out, rep = sc.prepare_vertical_moire(rgb)
        self.assertIsNotNone(out)
        self.assertIsNotNone(rep)
        self.assertEqual(rep["policy"], "vertical-moire-fft2d-wedge-v2")
        self.assertEqual(rep["method"], "2d_fft_wedge_notch")
        # Neutral-128 letterbox bars remain 100% bit-exact (zero FFT border ringing bleed).
        self.assertTrue(np.array_equal(out[:, :24], rgb[:, :24]))
        self.assertTrue(np.array_equal(out[:, 232:], rgb[:, 232:]))
        # Active interior stripe error drops sharply vs noisy input.
        mae_before = float(np.abs(rgb[:, 28:228].astype(np.float32) - clean_rgb[:, 28:228].astype(np.float32)).mean())
        mae_after = float(np.abs(out[:, 28:228].astype(np.float32) - clean_rgb[:, 28:228].astype(np.float32)).mean())
        self.assertLess(mae_after, 0.25 * mae_before)

    def test_osd_timestamp_guard_prevents_protect_auto_on_readable_face(self):
        from implementation import automatic_preparation as ap

        # Readable textured face inside a soft CCTV crop with a crisp digital OSD text strip at bottom.
        img = _synthetic_textured_face(256, 256)
        # Draw high-contrast crisp white/black digital OSD blocks in bottom 15% border.
        img[222:250, 20:236] = 18
        for x in range(28, 224, 18):
            img[226:246, x : x + 8] = 248
            img[232:240, x + 2 : x + 6] = 20
        box = [64, 48, 128, 136]
        fake_probe = {"blur": 0.94, "p_clean": 0.02, "noise": 0.05, "codec_lr": 0.1}
        dec = ap.decide(img, box, v34_probe=fake_probe)
        self.assertEqual(dec["route"], "direct", f"Readable face with OSD text must not route to protect_auto: {dec}")

    def test_step2_prefilter_preview_endpoint_and_ui_csp_contract(self):
        from fastapi import UploadFile

        # 1) Vertical LCD stripes -> detected=True, neural_calls=0, filtered preview returned.
        yy, xx = np.indices((220, 220), dtype=np.float32)
        v_img = np.clip(128.0 + 28.0 * np.cos(2.0 * np.pi * xx / 6.0), 0, 255).astype(np.uint8)
        v_rgb = np.stack([v_img, v_img, v_img], axis=-1)
        res_v = asyncio.run(
            controller.prefilter_preview(file=UploadFile(io.BytesIO(encode_png(v_rgb)), filename="lcd.png"))
        )
        self.assertTrue(res_v["detected"])
        self.assertEqual(res_v["neural_calls"], 0)
        self.assertEqual(res_v["filter_type"], "vertical_moire")
        self.assertTrue(res_v["filtered_preview"].startswith("data:image/png;base64,"))
        self.assertTrue(bool(res_v["preview_token"]))

        # 2) Horizontal scanlines -> detected=True, filter_type=horizontal_scanlines.
        h_img = np.clip(128.0 + 26.0 * np.sin(2.0 * np.pi * yy / 5.1), 0, 255).astype(np.uint8)
        h_rgb = np.stack([h_img, h_img, h_img], axis=-1)
        res_h = asyncio.run(
            controller.prefilter_preview(file=UploadFile(io.BytesIO(encode_png(h_rgb)), filename="scan.png"))
        )
        self.assertTrue(res_h["detected"])
        self.assertEqual(res_h["filter_type"], "horizontal_scanlines")

        # 3) Clean portrait -> detected=False (Step 2 UI remains 100% unchanged).
        if FILIPINO_PORTRAIT.is_file():
            clean_bytes = FILIPINO_PORTRAIT.read_bytes()
            res_c = asyncio.run(
                controller.prefilter_preview(file=UploadFile(io.BytesIO(clean_bytes), filename="clean.jpg"))
            )
            self.assertFalse(res_c["detected"])
            self.assertEqual(res_c["neural_calls"], 0)

        # 4) Verify Step 2 conditional markup & CSP (no inline style=, pinned asset versions intact).
        html = (APP_DIR / "templates" / "implementation.html").read_text(encoding="utf-8")
        self.assertIn('id="step2-prefilter-card" class="step2-prefilter-card hidden"', html)
        self.assertIn('id="options-prefilter-compare" class="options-prefilter-compare hidden"', html)
        self.assertIn('id="step2-apply-periodic-filter" type="checkbox" switch checked', html)
        self.assertIn("/static/viewport-workbench.css?v=37", html)
        self.assertIn("/static/completion.js?v=21", html)
        self.assertNotIn(" style=", html)

    @staticmethod
    def _extract_kn95_native_crop() -> np.ndarray:
        arr = np.asarray(Image.open(FILIPINO_KN95_SHOT).convert("RGB"))
        h, w = arr.shape[:2]
        sub = arr[: min(h, 355), : min(w, w // 3 + 20)]
        r, g, b = sub[..., 0].astype(int), sub[..., 1].astype(int), sub[..., 2].astype(int)
        is_content = (~((r < 35) & (g < 50) & (b < 45))) & (~((r > 240) & (g > 242) & (b > 238)))
        ys = np.flatnonzero(is_content.mean(axis=1) > 0.58)
        y0 = int(ys[0])
        xs = np.flatnonzero(is_content[ys[0] : min(ys[-1] + 1, ys[0] + 312), :].mean(axis=0) > 0.58)
        x0 = int(xs[0])
        side = min(int(xs[-1]) + 1 - x0, int(ys[-1]) + 1 - y0, 309)
        crop = arr[y0 + 5 : y0 + side - 5, x0 + 5 : x0 + side - 5]
        gp = np.abs(crop.astype(int) - 128).max(axis=2) <= 5
        nx = np.flatnonzero(gp.mean(axis=0) < 0.70)
        return crop[:, int(nx[0]) : int(nx[-1]) + 1] if len(nx) else crop

    @unittest.skipUnless(FILIPINO_KN95_SHOT.is_file(), "Requires filipino (2).png KN95+glasses screenshot.")
    def test_sharp_masked_kn95_no_step2_collapse_no_false_glare_and_step5_block(self):
        """Sharp KN95+glasses portrait keeps Step 2 sharp, avoids false glare, preserves eyes in Step 3, and blocks in Step 5."""
        nat = self._extract_kn95_native_crop()
        # 1) Full-frame sharp-background + picture_crop simulation (exact reproducer of v34_confirmed_localized_face_blur).
        H, W = 720, 720
        full = np.zeros((H, W, 3), dtype=np.uint8)
        yy, xx = np.indices((H, W), dtype=np.float32)
        full[..., 0] = np.clip(115 + 50 * np.sin(xx * 0.55) * np.cos(yy * 0.55), 0, 255).astype(np.uint8)
        full[..., 1] = np.clip(110 + 50 * np.cos(xx * 0.50) * np.sin(yy * 0.50), 0, 255).astype(np.uint8)
        full[..., 2] = np.clip(105 + 50 * np.sin((xx + yy) * 0.45), 0, 255).astype(np.uint8)
        nh, nw = nat.shape[:2]
        yo, xo = (H - nh) // 2, (W - nw) // 2
        full[yo : yo + nh, xo : xo + nw] = nat

        res = asyncio.run(
            controller.restore(
                file=_MemUpload(encode_png(full), "kn95_full.png"),
                protect_mask=None,
                apply_mask=None,
                model="v3",
                restoration="auto",
                preparation_mode="automatic",
                radius=1.0,
                preview_id="",
                confirmed=False,
                capture_id="",
                picture_crop=json.dumps([xo, yo, nw, nh]),
                input_review="picture_upload",
                match_blur=True,
                include_bundle=False,
                include_smoothed_frame=False,
            )
        )
        md = res["metadata"]
        auto_dec = md.get("automatic_preparation") or {}
        self.assertEqual(auto_dec.get("route"), "direct", f"Sharp masked face must not over-blur in Step 2: {auto_dec}")
        self.assertFalse(md.get("preparation_applied"))
        diag = md["output_diagnostics"]
        self.assertGreaterEqual(diag["before"]["blur_variance"], 40.0)
        self.assertIsNone(diag.get("prepared"))
        self.assertGreaterEqual(diag["after"]["blur_variance"], 0.80 * diag["before"]["blur_variance"])

        # White KN95 mask must NOT trigger behind_glass_glare.
        adv_codes = [a["code"] for a in md.get("input_advisories", [])]
        self.assertNotIn("behind_glass_glare", adv_codes)
        self.assertGreater(md["operating_condition"]["measurements"]["matte_lower_mask_excluded_ratio"], 0.15)

        # Step 3 preserves sharp upper eye/brow band cleanly.
        orig_256 = _decode_data_url_png(res["original_input"])
        out_256 = _decode_data_url_png(res["result"])
        _, obs, _, geo = r1_runtime.prepare_crop(nat)
        before_eye_lv, _ = controller._eye_band_sharpness_256(orig_256, obs, geometry=geo)
        after_eye_lv, _ = controller._eye_band_sharpness_256(out_256, obs, geometry=geo)
        self.assertIsNotNone(before_eye_lv)
        self.assertIsNotNone(after_eye_lv)
        self.assertGreaterEqual(after_eye_lv, 0.50 * before_eye_lv)

        # Step 5 covering check blocks KN95+glasses at >= 65% face ROI.
        _, cov_meta = ac.detect_face_covering(
            out_256, np.zeros((256, 256), np.float32), np.zeros((256, 256), np.uint8), obs
        )
        vis = cov_meta["visibility"]
        self.assertTrue(vis["rejected"])
        self.assertEqual(vis["coverage_tier"], "blocked")
        self.assertGreaterEqual(vis["face_roi_occlusion_pct"], 65.0)

        # True windshield glare control (case_13) must continue firing behind_glass_glare.
        case13 = REPO_ROOT / "outputs" / "post_defense_survey" / "pairs" / "case_13.png"
        if case13.is_file():
            c13 = np.asarray(Image.open(case13).convert("RGB"))
            c13_tile = c13[50:330, 0:280]
            o13, b13, _, _ = r1_runtime.prepare_crop(c13_tile)
            adv13, _ = controller.assess_operating_condition(c13_tile, o13, b13, signals={"blur_variance": 50.0})
            self.assertIn("behind_glass_glare", [a["code"] for a in adv13])

    @unittest.skipUnless(FILIPINO_KN95_SHOT.is_file(), "Requires filipino (2).png KN95+glasses screenshot.")
    def test_step2_catastrophic_sharpness_collapse_rollback_guard(self):
        """Non-mosaic Step 2 stage dropping sharp eyes by >80% is rolled back to untouched native input."""
        from unittest import mock
        from PIL import ImageFilter

        nat = self._extract_kn95_native_crop()
        uploaded = encode_png(nat)
        catastrophic_blur = np.asarray(Image.fromarray(nat).filter(ImageFilter.GaussianBlur(12.0)))

        def _bad_prepare(*_args, **_kwargs):
            return (
                encode_png(catastrophic_blur),
                {"automatic_protection": True, "changed_native_pixels": int(nat.shape[0] * nat.shape[1])},
                {"derived-native.png": encode_png(catastrophic_blur)},
                {"policy": "face-versus-surroundings-v1", "route": "protect_auto", "reason": "forced_collapse_test"},
            )

        def _fast_fwd(sel_bytes, _model):
            a256, _, _, _ = r1_runtime.prepare_crop(controller.decode_original(sel_bytes))
            buf = io.BytesIO()
            np.save(buf, a256.astype(np.float32) / np.float32(255.0), allow_pickle=False)
            return buf.getvalue(), encode_png(a256), {"mock": True}

        with (
            mock.patch("implementation.automatic_preparation.prepare", side_effect=_bad_prepare),
            mock.patch("implementation.app.one_forward", side_effect=_fast_fwd),
        ):
            res = asyncio.run(
                controller.restore(
                    file=_MemUpload(uploaded, "kn95_rollback.png"),
                    protect_mask=None,
                    apply_mask=None,
                    model="v3",
                    restoration="auto",
                    preparation_mode="automatic",
                    radius=1.0,
                    preview_id="",
                    confirmed=False,
                    capture_id="",
                    picture_crop="",
                    input_review="picture_upload",
                    match_blur=True,
                    include_bundle=False,
                    include_smoothed_frame=False,
                )
            )
        md = res["metadata"]
        auto_dec = md.get("automatic_preparation") or {}
        self.assertEqual(auto_dec.get("route"), "direct")
        self.assertEqual(auto_dec.get("reason"), "step2_sharpness_collapse_rollback")
        self.assertTrue(auto_dec.get("step2_sharpness_collapse_rollback"))
        self.assertGreater(auto_dec.get("eye_sharpness_drop_pct", 0.0), 80.0)
        self.assertFalse(md.get("preparation_applied"))
        self.assertEqual(md["selected_input_sha256"], controller.digest(uploaded))

    def test_missing_facial_features_detects_obliterated_eye_and_nose_skips_clean(self):
        from PIL import ImageFilter

        # 1) Clean fast-path always returns [] immediately.
        clean_img = _synthetic_textured_face(128, 128)
        orig_c, obs_c, _, geo_c = r1_runtime.prepare_crop(clean_img)
        self.assertEqual(
            controller.assess_missing_facial_features(orig_c, obs_c, signals={"blur_variance": 90.0}, clean_fast_path=True),
            [],
        )

        # 2) Severely blurred crop (sharpness ~3.31 px^2) populates operating_condition.missing_features + advisory.
        blur_face = np.asarray(Image.fromarray(clean_img).filter(ImageFilter.GaussianBlur(7.0)))
        orig_b, obs_b, _, geo_b = r1_runtime.prepare_crop(blur_face)
        adv_b, cond_b = controller.assess_operating_condition(
            blur_face,
            orig_b,
            obs_b,
            signals={"blur_variance": 3.31},
            geometry=geo_b,
        )
        mfs_b = cond_b.get("missing_features") or []
        self.assertGreaterEqual(len(mfs_b), 2, f"Expected missing/unreliable features on 3.31px^2 blur: {mfs_b}")
        self.assertIn("missing_facial_features", cond_b["advisory_codes"])
        self.assertTrue(any(a["code"] == "missing_facial_features" for a in adv_b))
        for mf in mfs_b:
            self.assertIn(mf["feature"], ("left_eye", "right_eye", "nose", "mouth"))
            self.assertIn(mf["status"], ("missing", "unreliable"))
            self.assertEqual(len(mf["bbox_norm"]), 4)

        # 3) Unilateral obliterated Left Eye on a sharp textured face flags left_eye without flagging right_eye!
        rng = np.random.default_rng(42)
        sharp_face = np.full((256, 256, 3), 135, dtype=np.uint8)
        # Add realistic high-contrast facial detail to right eye, nose, and mouth, leaving left eye flat/obliterated.
        yy, xx = np.indices((256, 256))
        sharp_face[66:116, 146:208] = np.clip(120 + 55 * np.sin(xx[66:116, 146:208] * 0.7) * np.cos(yy[66:116, 146:208] * 0.6), 20, 235).astype(np.uint8)[..., None]
        sharp_face[108:162, 102:154] = np.clip(125 + 48 * np.sin(xx[108:162, 102:154] * 0.65), 25, 230).astype(np.uint8)[..., None]
        sharp_face[168:212, 82:174] = np.clip(120 + 52 * np.cos(yy[168:212, 82:174] * 0.7), 20, 230).astype(np.uint8)[..., None]
        # Left eye region (66:116, 48:110) stays flat smudged skin tone (135) -> missing!
        obs_all = np.ones((256, 256), dtype=bool)
        mfs_u = controller.assess_missing_facial_features(
            sharp_face,
            obs_all,
            signals={"blur_variance": 60.0},
            face_box=[20, 20, 216, 216],
            geometry={"native_size": [256, 256], "native_center_offset": [0, 0]},
        )
        feat_names = {m["feature"]: m["status"] for m in mfs_u}
        self.assertEqual(feat_names.get("left_eye"), "missing")
        self.assertNotIn("right_eye", feat_names)

    def test_diagonal_lcd_grid_notch_suppresses_grid_and_preserves_letterbox(self):
        # Build letterboxed 256x256 image with 22-deg diagonal LCD pixel grid in active interior.
        yy, xx = np.indices((256, 256), dtype=np.float32)
        ang = np.deg2rad(22.0)
        u = xx * np.cos(ang) + yy * np.sin(ang)
        v = -xx * np.sin(ang) + yy * np.cos(ang)
        base = 128.0 + 30.0 * np.sin(xx * 0.04) + 22.0 * np.cos(yy * 0.05)
        grid = 24.0 * np.sin(2.0 * np.pi * u / 5.2) + 16.0 * np.sin(2.0 * np.pi * v / 5.2)
        active = np.stack([
            np.clip(base + grid, 0, 255),
            np.clip(base - 6.0 + 0.9 * grid, 0, 255),
            np.clip(base - 12.0 + 0.85 * grid, 0, 255),
        ], axis=-1).astype(np.uint8)
        img = np.full((256, 256, 3), 128, dtype=np.uint8)
        img[:, 24:232] = active[:, 24:232]

        rep = controller._detect_diagonal_lcd_grid_moire(img)
        self.assertIsNotNone(rep)
        self.assertGreaterEqual(rep["peak_snr"], 100.0)
        cleaned = controller._apply_diagonal_lcd_grid_notch(img, rep)
        # Neutral-128 letterbox sidebars stay 100% bit-exact.
        self.assertTrue(np.array_equal(cleaned[:, :24], img[:, :24]))
        self.assertTrue(np.array_equal(cleaned[:, 232:], img[:, 232:]))
        # Grid peak energy drops dramatically after notching.
        rep_after = controller._detect_diagonal_lcd_grid_moire(cleaned)
        if rep_after is not None:
            self.assertLess(rep_after["peak_snr"], rep["peak_snr"] * 0.25)

    def test_step2_prep_preview_all_presets_zero_neural_and_pixelate_degrid_restore(self):
        from unittest import mock
        from fastapi import UploadFile

        yy, xx = np.indices((200, 200), dtype=np.float32)
        base = 120.0 + 38.0 * np.sin(xx * 0.05) + 32.0 * np.cos(yy * 0.06)
        stripes = 22.0 * np.sin(2.0 * np.pi * xx / 4.0) + 14.0 * np.sin(2.0 * np.pi * yy / 4.0)
        striped = np.stack([
            np.clip(base + stripes, 0, 255),
            np.clip(base - 8.0 + 0.9 * stripes, 0, 255),
            np.clip(base - 14.0 + 0.85 * stripes, 0, 255),
        ], axis=-1).astype(np.uint8)
        raw_png = controller.png(striped)

        sharp_by_preset = {}
        for preset in controller.OPERATOR_PREP_PRESETS:
            body = asyncio.run(
                controller.prep_preview(
                    file=UploadFile(io.BytesIO(raw_png), filename="striped.png"),
                    prep_preset=preset,
                    prep_strength=3.5,
                )
            )
            self.assertEqual(body["neural_calls"], 0)
            self.assertEqual(body["preset"], preset)
            self.assertTrue(body["original_preview"].startswith("data:image/png;base64,"))
            self.assertTrue(body["prepared_preview"].startswith("data:image/png;base64,"))
            sharp_by_preset[preset] = body["prepared_sharpness"]
            if preset == "none":
                self.assertEqual(body["changed_pixels"], 0)
            elif preset in ("pixelate_degrid", "gaussian_blur", "mosaic_pixelation"):
                self.assertGreater(body["changed_pixels"], 1000)

        # Pixelate + Smooth (LCD De-Grid) and Gaussian Blur must smoothly suppress high-frequency LCD mesh.
        self.assertLess(sharp_by_preset["pixelate_degrid"], sharp_by_preset["none"] * 0.35)
        self.assertLess(sharp_by_preset["gaussian_blur"], sharp_by_preset["none"] * 0.35)

        # End-to-end /restore with prep_preset='pixelate_degrid' records operator_prep_preset cleanly (mocked worker).
        def fake_forward(sel_bytes, _model):
            arr256, _, _, _ = controller.prepare_crop(controller.decode_original(sel_bytes))
            buf = io.BytesIO()
            np.save(buf, arr256.astype(np.float32) / np.float32(255.0), allow_pickle=False)
            return buf.getvalue(), encode_png(arr256), {"mock": True}

        with mock.patch.object(controller, "one_forward", side_effect=fake_forward):
            res = asyncio.run(
                controller.restore(
                    file=UploadFile(io.BytesIO(raw_png), filename="striped.png"),
                    input_review="picture_upload",
                    restoration="auto",
                    preparation_mode="automatic",
                    protect_mask=None,
                    apply_mask=None,
                    radius=1.0,
                    preview_id="",
                    confirmed=False,
                    include_bundle=False,
                    model="v3",
                    capture_id="",
                    request=None,
                    picture_crop="",
                    match_blur=False,
                    include_smoothed_frame=False,
                    apply_periodic_filter=True,
                    prefilter_token="",
                    prep_preset="pixelate_degrid",
                    prep_strength=3.5,
                )
            )
        md = res["metadata"]
        self.assertEqual(md["automatic_preparation"]["route"], "operator_prep_preset")
        self.assertEqual(md["operator_prep_preset"]["preset"], "pixelate_degrid")
        self.assertAlmostEqual(md["operator_prep_preset"]["strength"], 3.5, places=1)

    def test_step5_missing_lower_lips_caps_completion_quality_score(self):
        from unittest import mock

        obs = np.ones((256, 256), dtype=bool)
        rgb = np.full((256, 256, 3), 150, dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[140:210, 88:168] = 255  # 5600 px in _LOWER_ZONE (>= 600)

        px_high = np.full((256, 256), 0.90, dtype=np.float32)

        # Case A: skin-only inside masked lower face, zero lips (seg 12/13) -> capped <= 68
        bprob_no_lips = np.zeros((19, 256, 256), dtype=np.float32)
        bprob_no_lips[1, :, :] = 0.95
        bprob_no_lips[10, 120:150, 114:142] = 1.5  # nose present, lips absent
        with mock.patch.object(ac, "_run_onnx_models", return_value=(bprob_no_lips, px_high)):
            q_no_lips = ac.evaluate_completion_quality(rgb, rgb, mask, obs)
        self.assertIsNotNone(q_no_lips)
        self.assertLessEqual(q_no_lips["score_0_100"], 68)
        self.assertTrue(any("mouth" in w.lower() for w in q_no_lips["warnings"]))

        # Case B: both nose (seg 10) and lips (seg 12) generated -> high score > 78
        rgb_ok = np.full((256, 256, 3), (195, 155, 130), dtype=np.uint8)
        # Symmetric lower-nose highlight + nostril shadow matching bprob_ok[10, 120:150, 114:142]
        rgb_ok[136:145, 122:134] = (224, 186, 162)
        rgb_ok[145:150, 116:140] = (112, 80, 68)
        # Symmetric warm reddish lips + lip-parting crease matching bprob_ok[12, 174:190, 108:148]
        rgb_ok[174:190, 108:148] = (188, 110, 106)
        rgb_ok[181:183, 112:144] = (118, 70, 68)
        bprob_ok = bprob_no_lips.copy()
        bprob_ok[12, 174:190, 108:148] = 1.5
        with mock.patch.object(ac, "_run_onnx_models", return_value=(bprob_ok, px_high)):
            q_ok = ac.evaluate_completion_quality(rgb_ok, rgb_ok, mask, obs)
        self.assertIsNotNone(q_ok)
        self.assertGreater(q_ok["score_0_100"], 78)

    def test_screen_moire_subpixel_degrid_gates_clean_and_lowers_w_pred_on_moire(self):
        yy, xx = np.indices((256, 256), dtype=np.float32)
        base = _synthetic_textured_face(256, 256).astype(np.float32)
        # Add realistic multi-scale facial contrast edges so structure stays >= 5.0 px^2 after sigma=1.5 smoothing.
        base[:44, :] = 24.0
        for row_s, row_e in ((58, 66), (76, 94), (112, 134), (164, 182), (210, 224)):
            base[row_s:row_e, 36:220] = np.clip(base[row_s:row_e, 36:220] - 95.0, 12.0, 240.0)
        for col_s, col_e in ((48, 64), (118, 138), (192, 208)):
            base[44:224, col_s:col_e] = np.clip(base[44:224, col_s:col_e] + 55.0, 12.0, 245.0)
        stipple = 18.0 * np.sin(2.0 * np.pi * xx / 2.6) * np.cos(2.0 * np.pi * yy / 2.6)
        stippled = np.clip(
            base + np.stack([stipple, 0.9 * stipple, 0.85 * stipple], axis=-1),
            0.0,
            255.0,
        ).astype(np.uint8)

        # Clean / low-w / low-g_pre / tiny crops must return (None, None)
        def _fake_good_probe(_img, include_photo=True):
            return {"w_pred": 0.83, "g_pre": 0.14, "p_clean": 0.0}

        for bad_probe in (
            {"w_pred": 0.91, "g_pre": 0.90, "p_clean": 0.90},
            {"w_pred": 0.72, "g_pre": 0.90, "p_clean": 0.0},
            {"w_pred": 0.91, "g_pre": 0.15, "p_clean": 0.0},
        ):
            out, rep = controller._apply_screen_moire_subpixel_degrid(
                stippled, bad_probe, probe_fn=_fake_good_probe
            )
            self.assertIsNone(out)
            self.assertIsNone(rep)

        tiny = stippled[:64, :64]
        out_t, rep_t = controller._apply_screen_moire_subpixel_degrid(
            tiny, {"w_pred": 0.92, "g_pre": 0.90, "p_clean": 0.0}, probe_fn=_fake_good_probe
        )
        self.assertIsNone(out_t)
        self.assertIsNone(rep_t)

        # High-w + high-g_pre + non-clean moire crop accepts smoothing when w_pred & g_pre drop cleanly
        out_ok, rep_ok = controller._apply_screen_moire_subpixel_degrid(
            stippled, {"w_pred": 0.92, "g_pre": 0.90, "p_clean": 0.0}, probe_fn=_fake_good_probe
        )
        self.assertIsNotNone(out_ok)
        self.assertIsNotNone(rep_ok)
        self.assertEqual(out_ok.shape, stippled.shape)
        self.assertEqual(out_ok.dtype, np.uint8)
        self.assertLessEqual(rep_ok["w_pred_after"], rep_ok["w_pred_before"] - 0.03)
        self.assertLessEqual(rep_ok["g_pre_after"], rep_ok["g_pre_before"] - 0.15)
        self.assertEqual(rep_ok["policy"], "screen-moire-subpixel-degrid-v1")

    def test_closed_loop_mosaic_sigma_recovers_from_harmonic_period_over_smoothing(self):
        from implementation import v34_probe

        # Build a realistic 256x256 7px-block pixelated face crop where sigma=7.5 collapses sharp_256 < 0.35.
        base = _synthetic_textured_face(256, 256).astype(np.float32)
        base[:48, :] = 22.0
        base[76:96, 56:112] = 28.0
        base[76:96, 144:200] = 28.0
        base[164:182, 84:172] = 48.0
        small = cv2.resize(np.clip(base, 0, 255).astype(np.uint8), (36, 36), interpolation=cv2.INTER_AREA)
        crop = cv2.resize(small, (256, 256), interpolation=cv2.INTER_NEAREST)

        def _fake_batch(imgs):
            out = []
            for im in imgs:
                sh = v34_probe._sharpness_256(im)
                out.append({
                    "exposure": 0.18,
                    "blur": 0.94 if sh < 1.5 else 0.72,
                    "noise": 0.01,
                    "codec_lr": 0.18 if sh < 1.5 else 0.45,
                    "p_clean": 0.0,
                })
            return out

        base_sh = v34_probe._sharpness_256(
            cv2.GaussianBlur(crop, (0, 0), sigmaX=7.5, sigmaY=7.5, borderType=cv2.BORDER_REFLECT_101)
        )
        self.assertLess(base_sh, 0.35)

        best_r, best_img, rep = v34_probe.choose_closed_loop_mosaic_sigma(
            crop, 7.5, detected_period=19.0, probe_batch_fn=_fake_batch
        )
        self.assertTrue(rep["refined"])
        self.assertLessEqual(best_r, 4.0)
        self.assertGreaterEqual(v34_probe._sharpness_256(best_img), 0.50)


if __name__ == "__main__":
    unittest.main()
