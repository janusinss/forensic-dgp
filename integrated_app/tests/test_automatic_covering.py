"""Unit and integration tests for Stage 2 automatic covering detection and anatomical veto gates."""
from __future__ import annotations

import io
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
from PIL import Image

from implementation import automatic_covering as ac
from implementation import runtime as restoration_runtime


def _test_images_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parents[1], here.parents[2], *here.parents[3:]):
        candidate = parent / "test_images"
        if candidate.is_dir():
            return candidate
    raise unittest.SkipTest("test_images fixture directory is not present")


def _make_bprob_from_seg(seg: np.ndarray, extra_probs: dict[int, tuple[np.ndarray, float]] | None = None) -> np.ndarray:
    """Construct clean 19-class BiSeNet probability tensor from integer class map."""
    bprob = np.zeros((19, 256, 256), dtype=np.float32)
    for cls in range(19):
        bprob[cls] = (seg == cls).astype(np.float32) * np.float32(0.95)
    if extra_probs:
        for cls, (mask, val) in extra_probs.items():
            bprob[cls][mask] = np.float32(val)
    return bprob


def _synthetic_valid_face_setup():
    """Build deterministic RGB256, BiSeNet seg/bprob, and high-visibility px for a clean anatomical face."""
    rgb = np.full((256, 256, 3), (45, 50, 58), dtype=np.uint8)
    face_mask = ac._INNER_FACE.copy()
    # Warm skin base inside face with realistic texture
    rng = np.random.default_rng(7)
    skin_noise = rng.integers(-4, 5, size=(256, 256, 3), dtype=np.int16)
    base_skin = np.array([210, 165, 140], dtype=np.int16)
    skin_img = np.clip(base_skin + skin_noise, 0, 255).astype(np.uint8)
    rgb[face_mask] = skin_img[face_mask]

    seg = np.zeros((256, 256), dtype=np.int64)
    seg[face_mask] = 1

    # Eyebrows (2, 3)
    seg[82:88, 78:112] = 2
    seg[82:88, 144:178] = 3
    rgb[82:88, 78:112] = (55, 42, 35)
    rgb[82:88, 144:178] = (55, 42, 35)

    # Eyes (4, 5): bright sclera + centered dark pupil in each eye
    seg[96:110, 82:108] = 4
    seg[96:110, 148:174] = 5
    rgb[96:110, 82:108] = (232, 232, 232)
    rgb[96:110, 148:174] = (232, 232, 232)
    rgb[99:107, 91:99] = (28, 25, 22)
    rgb[99:107, 157:165] = (28, 25, 22)

    # Nose (10): highlight ridge + darker lower nostril shadows (P90-P10 >= 18)
    seg[112:154, 118:138] = 10
    rgb[112:142, 124:132] = (228, 185, 162)
    rgb[144:152, 120:126] = (85, 62, 52)
    rgb[144:152, 130:136] = (85, 62, 52)

    # Lips + mouth interior (11, 12, 13) with reddish contrast vs cheek
    seg[170:176, 108:148] = 12
    seg[176:180, 112:144] = 11
    seg[180:186, 108:148] = 13
    rgb[170:176, 108:148] = (195, 95, 95)
    rgb[176:180, 112:144] = (70, 40, 42)
    rgb[180:186, 108:148] = (188, 92, 92)

    bprob = _make_bprob_from_seg(seg)
    px = np.where(face_mask, np.float32(0.92), np.float32(0.05)).astype(np.float32)
    obs = np.ones((256, 256), dtype=bool)
    return rgb, seg, bprob, px, obs


class ClearGlassesVsSunglassesTests(unittest.TestCase):
    def test_clear_glasses_photometric_lens_keeps_eyes_unmasked_even_when_ofiq_low(self):
        rgb, seg_base, _, _, obs = _synthetic_valid_face_setup()
        # Draw thin dark rectangular clear-glasses frames around the visible eyes
        for y0, y1, x0, x1 in ((88, 118, 72, 116), (88, 118, 140, 184)):
            cv2.rectangle(rgb, (x0, y0), (x1, y1), (22, 22, 24), thickness=2)
        cv2.line(rgb, (116, 100), (140, 100), (22, 22, 24), thickness=2)

        # Simulate BiSeNet seg==6 swallowing eyes AND OFIQ dropping px to 0.25 inside lenses
        seg = seg_base.copy()
        seg[88:119, 72:117] = 6
        seg[88:119, 140:185] = 6
        seg[98:102, 116:141] = 6
        bprob = _make_bprob_from_seg(seg)
        # Keep mild eye probability inside actual eye cores (0.22)
        bprob[4, 96:110, 82:108] = 0.22
        bprob[5, 96:110, 148:174] = 0.22
        px = np.where(ac._INNER_FACE, np.float32(0.88), np.float32(0.05)).astype(np.float32)
        px[88:119, 72:185] = np.float32(0.25)  # Below OFIQ clear thresholds (0.56 / 0.38)

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        skin = ac._skin_mask(lab, ycrcb)
        bface = np.isin(seg, (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)) & obs
        l_ref, a_ref, b_ref = ac._reference_skin_lab(lab, skin, obs, ac._INNER_FACE & obs, bface=bface, seg=seg, px=px)

        clear_rim, opaque_eye, clear_zone, clear_prot = ac._detect_onnx_eyewear(
            bprob, seg, px, bface, obs, skin, both_eyes_visible=False, lab=lab, l_ref=l_ref, a_ref=a_ref, b_ref=b_ref
        )
        self.assertTrue(clear_zone.any())
        self.assertFalse(opaque_eye.any())
        self.assertTrue(clear_rim.any())
        # Pupils and sclera inside eroded lens cores must remain completely unmasked in clear_rim
        self.assertEqual(int(clear_rim[97:109, 84:106].sum()), 0)
        self.assertEqual(int(clear_rim[97:109, 150:172].sum()), 0)
        self.assertTrue(clear_prot[99:107, 91:99].all())

    def test_clear_glasses_with_kn95_disables_shield_smooth_and_routes_base_mask(self):
        rgb, seg_base, _, _, obs = _synthetic_valid_face_setup()
        # Add white KN95 over lower face + thin clear glasses over eyes
        rgb[132:222, 66:190] = (242, 242, 244)
        for y0, y1, x0, x1 in ((88, 118, 72, 116), (88, 118, 140, 184)):
            cv2.rectangle(rgb, (x0, y0), (x1, y1), (20, 20, 22), thickness=2)
        seg = seg_base.copy()
        seg[88:119, 72:117] = 6
        seg[88:119, 140:185] = 6
        seg[132:222, 66:190] = 16
        bprob = _make_bprob_from_seg(seg)
        px = np.where(ac._INNER_FACE, np.float32(0.88), np.float32(0.05)).astype(np.float32)
        px[88:119, 72:185] = np.float32(0.30)
        px[132:222, 66:190] = np.float32(0.08)

        # Even if frozen base_proposed dumps solid seg==6 boxes into base_mask, _gate_base_mask must route them clear!
        base_proposed = np.zeros((256, 256), dtype=np.uint8)
        base_proposed[88:119, 72:185] = 255
        base_proposed[132:222, 66:190] = 255
        prob = np.where(base_proposed > 0, np.float32(0.85), np.float32(0.0)).astype(np.float32)

        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            mask, meta = ac.detect_face_covering(rgb, prob, base_proposed, obs)

        self.assertIn("eyewear_or_glare", meta["families_triggered"])
        self.assertFalse(any(a.startswith("shield_smooth(") for a in meta["p3_refiner_actions"]))
        # KN95 lower mask is detected solid while clear-lens eye cores remain hollow/unmasked
        self.assertGreater(int((mask[135:218, 75:180] > 0).sum()), 5000)
        self.assertEqual(int((mask[98:108, 86:104] > 0).sum()), 0)
        self.assertEqual(int((mask[98:108, 152:170] > 0).sum()), 0)

    def test_opaque_sunglasses_classified_solid_not_clear(self):
        rgb, seg_base, _, _, obs = _synthetic_valid_face_setup()
        # Solid pitch-dark sunglasses over both eyes
        rgb[88:118, 72:116] = (14, 14, 16)
        rgb[88:118, 140:184] = (14, 14, 16)
        seg = seg_base.copy()
        seg[88:119, 72:117] = 6
        seg[88:119, 140:185] = 6
        bprob = _make_bprob_from_seg(seg)
        px = np.where(ac._INNER_FACE, np.float32(0.88), np.float32(0.05)).astype(np.float32)
        px[88:119, 72:185] = np.float32(0.12)

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        skin = ac._skin_mask(lab, ycrcb)
        bface = np.isin(seg, (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)) & obs
        l_ref, a_ref, b_ref = ac._reference_skin_lab(lab, skin, obs, ac._INNER_FACE & obs, bface=bface, seg=seg, px=px)

        clear_rim, opaque_eye, clear_zone, _ = ac._detect_onnx_eyewear(
            bprob, seg, px, bface, obs, skin, both_eyes_visible=False, lab=lab, l_ref=l_ref, a_ref=a_ref, b_ref=b_ref
        )
        self.assertFalse(clear_zone.any())
        self.assertFalse(clear_rim.any())
        self.assertGreater(int(opaque_eye[92:114, 76:112].sum()), 700)
        self.assertGreater(int(opaque_eye[92:114, 144:180].sum()), 700)

    def test_real_mask_02_white_n95_clear_glasses_preserves_hollow_lenses(self):
        cov_path = _test_images_dir() / "internet_samples" / "covering" / "mask_02_white_n95_glasses.jpg"
        if not cov_path.is_file():
            self.skipTest("mask_02_white_n95_glasses.jpg not present")
        with Image.open(cov_path) as im:
            nat = np.asarray(im.convert("RGB"))
        rgb, obs, _, _ = restoration_runtime.prepare_crop(nat[203:203 + 821, 143:143 + 704])
        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        mask, meta = ac.detect_face_covering(rgb, zp, zb, obs)
        self.assertTrue(meta["onnx_used"])
        self.assertIn("eyewear_or_glare", meta["families_triggered"])
        self.assertIn("mask_or_scarf", meta["families_triggered"])
        self.assertFalse(any(a.startswith("shield_smooth(") for a in meta["p3_refiner_actions"]))
        bprob, _ = ac._run_onnx_models(rgb)
        seg = bprob.argmax(axis=0)
        g6 = (seg == 6) & obs
        g6_cov = float(((mask > 0) & g6).sum()) / float(max(1, int(g6.sum())))
        self.assertLess(g6_cov, 0.72)
        self.assertGreater(int((mask[135:230, 70:190] > 0).sum()), 5000)


class HalfFacePaperAsymmetryRecoveryTests(unittest.TestCase):
    def _load_face1(self):
        p = _test_images_dir() / "face 1 - default.jpg"
        with Image.open(p) as im:
            nat = np.asarray(im.convert("RGB"))
        rgb, obs, _, _ = restoration_runtime.prepare_crop(nat)
        return rgb, obs

    def test_half_face_white_paper_recovers_full_occluded_half_without_wall_leak(self):
        base_rgb, obs = self._load_face1()
        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        for side_name, col_slice, half_cond in (
            ("left_paper", slice(0, 128), ac._XX < 128),
            ("right_paper", slice(128, 256), ac._XX >= 128),
        ):
            with self.subTest(side=side_name):
                paper = base_rgb.copy()
                paper[:, col_slice] = (242, 242, 240)
                mask, meta = ac.detect_face_covering(paper, zp, zb, obs)
                self.assertTrue(meta["onnx_used"])
                self.assertEqual(set(np.unique(mask).tolist()).issubset({0, 255}), True)
                self.assertFalse(mask[~obs].any())
                inner_half = ac._INNER_FACE & obs & half_cond
                cov_frac = float(((mask > 0) & inner_half).sum()) / float(int(inner_half.sum()))
                self.assertGreaterEqual(cov_frac, 0.65)
                # Strictly clamped inside sym_hull / face margin — zero room-wall spill
                self.assertEqual(int(((mask > 0) & (~ac._FACE_MARGIN_ELLIPSE)).sum()), 0)

    def test_half_face_paper_fallback_when_pts106_is_none(self):
        base_rgb, obs = self._load_face1()
        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        paper = base_rgb.copy()
        paper[:, :128] = (244, 244, 242)
        with patch.object(ac, "_run_landmarks_106", return_value=None):
            mask, meta = ac.detect_face_covering(paper, zp, zb, obs)
        self.assertTrue(meta["onnx_used"])
        inner_left = ac._INNER_FACE & obs & (ac._XX < 128)
        cov_frac = float(((mask > 0) & inner_left).sum()) / float(int(inner_left.sum()))
        self.assertGreaterEqual(cov_frac, 0.60)
        self.assertEqual(int(((mask > 0) & (~ac._FACE_MARGIN_ELLIPSE)).sum()), 0)

    def test_p3_refiner_exempts_sym_hull_low_px_from_bg_pruning(self):
        _, seg, bprob, px, obs = _synthetic_valid_face_setup()
        # Simulate left half occluded as seg==0 with low px
        seg[:, :128] = 0
        bprob = _make_bprob_from_seg(seg)
        px[:, :128] = np.float32(0.10)
        skin = np.zeros((256, 256), dtype=bool)
        # Build synthetic 106-pt landmarks collapsed to right half
        pts106 = np.full((106, 2), [150.0, 140.0], dtype=np.float32)
        pts106[0:33, 0] = np.linspace(128.0, 195.0, 33)
        pts106[0:33, 1] = np.linspace(110.0, 220.0, 33)
        pts106[43:52, 0] = np.linspace(132.0, 170.0, 9)
        pts106[43:52, 1] = 85.0
        pts106[97:106, 0] = np.linspace(140.0, 180.0, 9)
        pts106[97:106, 1] = 85.0

        sym_exempt = ac._INNER_FACE & (ac._XX < 128) & (px < 0.45)
        # Proposed mask contains both the recovered sym_hull paper half AND an exterior room-wall blob
        raw_mask = sym_exempt.copy()
        raw_mask[40:90, 5:35] = True  # exterior seg==0 room-wall blob

        refined, _ = ac._refine_mask_p3(
            raw_mask, obs, bprob, seg, px, skin, pts106, hull_clip=None, sym_hull_exempt=sym_exempt
        )
        # Recovered half-face paper inside sym_hull is preserved while exterior wall blob is pruned
        self.assertGreater(int((refined & sym_exempt).sum()), int(sym_exempt.sum()) * 0.90)
        self.assertEqual(int(refined[40:90, 5:35].sum()), 0)


class AnatomicalVetoGateTests(unittest.TestCase):
    def test_clean_anatomical_completion_passes_without_veto(self):
        rgb, seg, bprob, px, obs = _synthetic_valid_face_setup()
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[140:200, 88:168] = 255
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertIsNotNone(q)
        self.assertFalse(q["anatomical_veto"])
        self.assertEqual(q["veto_reasons"], [])
        self.assertGreaterEqual(q["score_0_100"], 78)
        self.assertEqual(q["grade"], "high")
        self.assertEqual(set(q["factors"]), {"occluder_clear", "anatomy", "symmetry", "seam", "texture"})

    def test_veto_1_missing_mouth_and_low_contrast_lips(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Case A: blank skin blob (0 mouth/lip pixels)
        seg_no_mouth = seg.copy()
        seg_no_mouth[np.isin(seg_no_mouth, (11, 12, 13))] = 1
        rgb_no_mouth = rgb.copy()
        rgb_no_mouth[168:192, 100:156] = (210, 165, 140)
        bprob_no = _make_bprob_from_seg(seg_no_mouth)
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[145:210, 82:174] = 255
        with patch.object(ac, "_run_onnx_models", return_value=(bprob_no, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q = ac.evaluate_completion_quality(rgb, rgb_no_mouth, removal, obs)
        self.assertTrue(q["anatomical_veto"])
        self.assertIn("missing_mouth", q["veto_reasons"])
        self.assertLessEqual(q["factors"]["anatomy"], 20)
        self.assertLessEqual(q["score_0_100"], 49)
        self.assertEqual(q["grade"], "low")

        # Case B: hallucinated flat skin-colored lips failing Lab contrast (a_diff < 2.5 and std_L < 7.5)
        rgb_flat = rgb.copy()
        rgb_flat[145:215, 75:181] = (210, 165, 140)
        bprob_orig = _make_bprob_from_seg(seg)
        with patch.object(ac, "_run_onnx_models", return_value=(bprob_orig, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_flat = ac.evaluate_completion_quality(rgb, rgb_flat, removal, obs)
        self.assertTrue(q_flat["anatomical_veto"])
        self.assertIn("missing_mouth", q_flat["veto_reasons"])
        self.assertLessEqual(q_flat["score_0_100"], 49)
        self.assertEqual(q_flat["grade"], "low")

    def test_veto_2_duplicate_or_split_mouth(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        seg_dup = seg.copy()
        # Add a second separated mouth 24px lower
        seg_dup[198:208, 112:144] = 12
        bprob_dup = _make_bprob_from_seg(seg_dup)
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[145:212, 86:170] = 255
        with patch.object(ac, "_run_onnx_models", return_value=(bprob_dup, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertTrue(q["anatomical_veto"])
        self.assertIn("duplicate_or_split_mouth", q["veto_reasons"])
        self.assertLessEqual(q["factors"]["anatomy"], 20)
        self.assertLessEqual(q["score_0_100"], 49)
        self.assertEqual(q["grade"], "low")

    def test_veto_3_missing_nose_and_flat_lower_nose(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[110:166, 102:154] = 255

        # Case A: nose class erased
        seg_no_nose = seg.copy()
        seg_no_nose[seg_no_nose == 10] = 1
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_no_nose), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertTrue(q["anatomical_veto"])
        self.assertIn("missing_nose", q["veto_reasons"])
        self.assertLessEqual(q["score_0_100"], 49)
        self.assertEqual(q["grade"], "low")

        # Case B: nose class present but flat featureless lower nose (P90-P10 < 18.0)
        rgb_flat_nose = rgb.copy()
        rgb_flat_nose[136:168, 100:156] = (205, 162, 138)
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_flat = ac.evaluate_completion_quality(rgb, rgb_flat_nose, removal, obs)
        self.assertTrue(q_flat["anatomical_veto"])
        self.assertIn("missing_nose", q_flat["veto_reasons"])
        self.assertLessEqual(q_flat["score_0_100"], 49)

    def test_veto_4_outside_jaw_skin_spill(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Spill skin (seg==1) outside _FACE_ELLIPSE inside mask_bool
        seg_spill = seg.copy()
        spill_region = (~ac._FACE_ELLIPSE) & (ac._YY >= 170) & (ac._YY < 210) & (ac._XX >= 10) & (ac._XX < 45)
        seg_spill[spill_region] = 1
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[145:195, 95:161] = 255
        removal[spill_region] = 255
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_spill), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertTrue(q["anatomical_veto"])
        self.assertIn("outside_jaw_skin_spill", q["veto_reasons"])
        self.assertLessEqual(q["factors"]["anatomy"], 20)
        self.assertLessEqual(q["score_0_100"], 49)
        self.assertEqual(q["grade"], "low")

    def test_veto_5_missing_or_asymmetric_eye_on_thin_rim_mask(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Thin rim mask covering only 80px in _EYE_ZONE (catches thin rims < 250px old threshold!)
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[92:94, 76:116] = 255  # 80 px
        self.assertEqual(int((removal > 0).sum()), 80)

        # Case A: missing right eye
        seg_miss = seg.copy()
        seg_miss[seg_miss == 5] = 1
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_miss), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_miss = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertTrue(q_miss["anatomical_veto"])
        self.assertIn("missing_or_asymmetric_eye", q_miss["veto_reasons"])
        self.assertLessEqual(q_miss["score_0_100"], 49)

        # Case B: divergent pupil gaze (left pupil far-left, right pupil far-right -> |gaze_x_L - gaze_x_R| > 0.28)
        rgb_gaze = rgb.copy()
        rgb_gaze[96:110, 82:108] = (232, 232, 232)
        rgb_gaze[96:110, 148:174] = (232, 232, 232)
        rgb_gaze[99:107, 83:89] = (22, 20, 18)    # far left of left eye
        rgb_gaze[99:107, 167:173] = (22, 20, 18)  # far right of right eye
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_gaze = ac.evaluate_completion_quality(rgb, rgb_gaze, removal, obs)
        self.assertTrue(q_gaze["anatomical_veto"])
        self.assertIn("missing_or_asymmetric_eye", q_gaze["veto_reasons"])
        self.assertLessEqual(q_gaze["score_0_100"], 49)
        self.assertEqual(q_gaze["grade"], "low")

        # Case C: vertical eye misalignment (|cy_L - cy_R| > 10 px)
        seg_shift = seg.copy()
        seg_shift[seg_shift == 5] = 1
        seg_shift[110:124, 148:174] = 5
        rgb_shift = rgb.copy()
        rgb_shift[110:124, 148:174] = (232, 232, 232)
        rgb_shift[113:121, 157:165] = (28, 25, 22)
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_shift), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_shift = ac.evaluate_completion_quality(rgb, rgb_shift, removal, obs)
        self.assertTrue(q_shift["anatomical_veto"])
        self.assertIn("missing_or_asymmetric_eye", q_shift["veto_reasons"])

    def test_real_onnx_blank_skin_blob_vetoed_while_real_face_passes(self):
        p = _test_images_dir() / "face 1 - default.jpg"
        with Image.open(p) as im:
            nat = np.asarray(im.convert("RGB"))
        rgb, obs, _, _ = restoration_runtime.prepare_crop(nat)
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[132:205, 86:170] = 255
        masked_src = rgb.copy()
        masked_src[132:205, 86:170] = (240, 240, 240)

        q_real = ac.evaluate_completion_quality(masked_src, rgb, removal, obs)
        self.assertIsNotNone(q_real)
        self.assertFalse(q_real["anatomical_veto"])
        self.assertEqual(q_real["veto_reasons"], [])
        self.assertGreaterEqual(q_real["score_0_100"], 75)

        # Paint smooth blank skin over mouth + lower nose (simulating failed KN95 completion blob)
        cheek_color = np.median(rgb[135:155, 76:96].reshape(-1, 3), axis=0).astype(np.uint8)
        blank_blob = rgb.copy()
        blank_blob[132:205, 86:170] = cheek_color
        blank_blob = cv2.GaussianBlur(blank_blob, (9, 9), 0)
        blank_comp = rgb.copy()
        blank_comp[132:205, 86:170] = blank_blob[132:205, 86:170]

        q_blob = ac.evaluate_completion_quality(masked_src, blank_comp, removal, obs)
        self.assertIsNotNone(q_blob)
        self.assertTrue(q_blob["anatomical_veto"])
        self.assertIn("missing_mouth", q_blob["veto_reasons"])
        self.assertLessEqual(q_blob["factors"]["anatomy"], 20)
        self.assertLessEqual(q_blob["score_0_100"], 49)
        self.assertEqual(q_blob["grade"], "low")


class SafetyAndZeroFalsePositiveInvariantTests(unittest.TestCase):
    def test_zero_fp_across_all_review_zip_restored_faces(self):
        review_dir = _test_images_dir() / "review files"
        zips = sorted(review_dir.glob("*.zip"))
        if not zips:
            self.skipTest("review files/*.zip corpus not present")
        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        fp_names: list[str] = []
        for zp_path in zips:
            with zipfile.ZipFile(zp_path) as zf:
                with Image.open(io.BytesIO(zf.read("result.png"))) as im:
                    rgb256 = np.asarray(im.convert("RGB"))
                with Image.open(io.BytesIO(zf.read("original-native.png"))) as im:
                    orig_native = np.asarray(im.convert("RGB"))
            _, obs256, _, _ = restoration_runtime.prepare_crop(orig_native)
            mask, meta = ac.detect_face_covering(rgb256, zp, zb, obs256)
            self.assertEqual(mask.dtype, np.uint8)
            self.assertTrue(set(np.unique(mask).tolist()).issubset({0, 255}))
            if int((mask > 0).sum()) > 0:
                fp_names.append(f"{zp_path.name}:{int((mask > 0).sum())}")
        self.assertEqual(fp_names, [])

    def test_onnx_nan_logits_and_ort_pybind11_exception_fallback(self):
        import onnxruntime.capi.onnxruntime_pybind11_state as ort_state

        rgb = np.full((256, 256, 3), 128, dtype=np.uint8)

        class NanSess:
            def run(self, _outs, feed):
                x = next(iter(feed.values()))
                if x.shape[-1] == 512:
                    out = np.zeros((1, 19, 512, 512), dtype=np.float32)
                    out[0, 1] = np.nan
                    out[0, 0] = np.inf
                    return [out]
                out = np.full((1, 1, 224, 224), np.nan, dtype=np.float32)
                return [out]

        saved_cache = dict(ac._ONNX_CACHE)
        try:
            ac._ONNX_CACHE["sessions"] = (NanSess(), "in", "out", NanSess(), "in", "ofiq", 224)
            out = ac._run_onnx_models(rgb)
            self.assertIsNotNone(out)
            bprob, px = out
            self.assertTrue(np.isfinite(bprob).all())
            self.assertTrue(np.isfinite(px).all())
            self.assertGreaterEqual(float(px.min()), 0.0)
            self.assertLessEqual(float(px.max()), 1.0)

            class FailOrtSess:
                def run(self, _outs, _feed):
                    raise ort_state.Fail("simulated native ORT pybind11 failure")

            ac._ONNX_CACHE["sessions"] = (FailOrtSess(), "in", "out", FailOrtSess(), "in", "ofiq", 224)
            self.assertIsNone(ac._run_onnx_models(rgb))
        finally:
            ac._ONNX_CACHE.clear()
            ac._ONNX_CACHE.update(saved_cache)

    def test_clear_glasses_seg6_unmasked_eyes_does_not_false_veto_gate5(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Simulate BiSeNet labeling residual clear-glasses area as seg==6 (zeroing seg==4 and seg==5),
        # while channel 4 & 5 still hold underlying eye probabilities and pts106 eye cores stay unmasked.
        seg_g = seg.copy()
        seg_g[82:124, 68:188] = 6
        bprob_g = _make_bprob_from_seg(seg_g)
        bprob_g[6, 82:124, 68:188] = 0.72
        bprob_g[4, 96:110, 82:108] = 0.22
        bprob_g[5, 96:110, 148:174] = 0.22
        bprob_g[1, 82:124, 68:188] = np.where(
            (bprob_g[4, 82:124, 68:188] > 0.1) | (bprob_g[5, 82:124, 68:188] > 0.1), 0.04, 0.24
        )
        # Thin rim mask circling unmasked eyes (0 px overlap on eye cores!) + lower KN95 mask.
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[86:90, 74:114] = 255
        removal[114:118, 74:114] = 255
        removal[86:90, 142:182] = 255
        removal[114:118, 142:182] = 255
        removal[132:205, 86:170] = 255

        pts106 = np.full((106, 2), [128.0, 140.0], dtype=np.float32)
        theta_j = np.linspace(0.0, np.pi, 33)
        pts106[0:33, 0] = 128.0 - 74.0 * np.cos(theta_j)
        pts106[0:33, 1] = 115.0 + 112.0 * np.sin(theta_j)
        pts106[43:52, 0] = np.linspace(76.0, 112.0, 9)
        pts106[43:52, 1] = 84.0
        pts106[97:106, 0] = np.linspace(144.0, 180.0, 9)
        pts106[97:106, 1] = 84.0
        pts106[33:43, 0] = np.linspace(83.0, 107.0, 10)
        pts106[33:43, 1] = [103, 97, 97, 97, 103, 109, 109, 109, 103, 103]
        pts106[87:97, 0] = np.linspace(149.0, 173.0, 10)
        pts106[87:97, 1] = [103, 97, 97, 97, 103, 109, 109, 109, 103, 103]

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_g, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            q = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertIsNotNone(q)
        self.assertFalse(q["anatomical_veto"])
        self.assertEqual(q["veto_reasons"], [])
        self.assertGreaterEqual(q["score_0_100"], 75)
        self.assertIn("outside_jaw_spill_px", q)

        # Negative control: when removal ACTUALLY masks over an eye core (>=20px) and right eye is missing under seg==6,
        # missing_or_asymmetric_eye MUST still veto!
        removal_eye_cov = removal.copy()
        removal_eye_cov[96:110, 148:174] = 255
        bprob_miss = bprob_g.copy()
        bprob_miss[5] = 0.01
        bprob_miss[1, 96:110, 148:174] = 0.25
        with patch.object(ac, "_run_onnx_models", return_value=(bprob_miss, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            q_miss = ac.evaluate_completion_quality(rgb, rgb, removal_eye_cov, obs)
        self.assertTrue(q_miss["anatomical_veto"])
        self.assertIn("missing_or_asymmetric_eye", q_miss["veto_reasons"])

    def test_half_face_white_paper_mislabeled_seg1_and_seg17_recovers_full_half_zero_leak(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Left half covered by bright white paper (x < 126), while BiSeNet mislabels portions as seg==1, 14, and 17.
        paper_rgb = rgb.copy()
        paper_rgb[42:222, 42:126] = (232, 232, 230)
        seg_p = seg.copy()
        seg_p[42:82, 42:126] = 17   # top forehead paper mislabeled as hair
        seg_p[82:182, 42:126] = 1   # mid-face paper mislabeled as face skin
        seg_p[182:222, 42:126] = 14 # lower chin paper mislabeled as neck
        seg_p[100:160, 42:74] = 0   # outer left cheek paper as bg
        bprob_p = _make_bprob_from_seg(seg_p)
        px_p = px.copy()
        px_p[42:222, 42:126] = np.float32(0.05)

        pts106 = np.full((106, 2), [145.0, 140.0], dtype=np.float32)
        pts106[86] = [126.0, 142.0]
        pts106[0:16, 0] = np.linspace(112.0, 126.0, 16)
        pts106[0:16, 1] = np.linspace(112.0, 206.0, 16)
        pts106[16:33, 0] = np.linspace(126.0, 194.0, 17)
        pts106[16:33, 1] = np.linspace(206.0, 112.0, 17)
        pts106[43:52, 0] = np.linspace(116.0, 126.0, 9)
        pts106[43:52, 1] = 88.0
        pts106[97:106, 0] = np.linspace(142.0, 182.0, 9)
        pts106[97:106, 1] = 88.0

        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        with patch.object(ac, "_run_onnx_models", return_value=(bprob_p, px_p)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            mask, meta = ac.detect_face_covering(paper_rgb, zp, zb, obs)
        self.assertTrue(meta["onnx_used"])
        self.assertTrue(set(np.unique(mask).tolist()).issubset({0, 255}))
        target = ac._FACE_ELLIPSE & (ac._XX >= 42) & (ac._XX < 126) & (ac._YY >= 50) & (ac._YY < 218)
        recall = float(((mask > 0) & target).sum()) / float(max(1, int(target.sum())))
        self.assertGreaterEqual(recall, 0.90)
        # Zero room-background leak outside the straight-edged paper sheet and face margin
        paper_rect = (ac._XX >= 42) & (ac._XX < 126) & (ac._YY >= 42) & (ac._YY < 222)
        room_bg = (~paper_rect) & (~ac._FACE_MARGIN_ELLIPSE)
        self.assertEqual(int(((mask > 0) & room_bg).sum()), 0)

    def test_lower_chin_white_kn95_fringe_absorbed_when_lower_mask_detected(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Paint a bright white KN95 covering mouth+chin (y=134..206, x=80..176) plus a 3px white chin tip
        # at y=206..209, x=118..138 labeled seg==14 (neck) right below the anatomical jawline.
        kn_rgb = rgb.copy()
        kn_rgb[134:206, 80:176] = (238, 238, 236)
        kn_rgb[206:209, 118:138] = (240, 240, 238)
        seg_kn = seg.copy()
        seg_kn[134:206, 80:176] = 1  # KN95 body
        seg_kn[206:220, 100:156] = 14  # neck class on chin tip
        bprob_kn = _make_bprob_from_seg(seg_kn)
        px_kn = px.copy()
        px_kn[134:209, 80:176] = np.float32(0.05)

        pts106 = np.full((106, 2), [128.0, 140.0], dtype=np.float32)
        theta_j = np.linspace(0.0, np.pi, 33)
        pts106[0:33, 0] = 128.0 - 60.0 * np.cos(theta_j)
        pts106[0:33, 1] = 115.0 + 84.0 * np.sin(theta_j)  # chin_y ~ 199 (+6 dilate = 205, stops just above y=206..209)
        pts106[43:52, 0] = np.linspace(76.0, 112.0, 9)
        pts106[43:52, 1] = 84.0
        pts106[97:106, 0] = np.linspace(144.0, 180.0, 9)
        pts106[97:106, 1] = 84.0
        pts106[38] = [95.0, 103.0]
        pts106[88] = [161.0, 103.0]

        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        with patch.object(ac, "_run_onnx_models", return_value=(bprob_kn, px_kn)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            mask, _ = ac.detect_face_covering(kn_rgb, zp, zb, obs)
        chin_tip = mask[206:209, 118:138] > 0
        self.assertGreaterEqual(float(chin_tip.mean()), 0.85)

    def test_gate4_and_gate5_calibration_prevents_false_vetoes_while_catching_real_defects(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()

        # 1. Gate 4: minor cheek/ear mask-edge corner (~150 px, <280 px and <10% of mask) must NOT falsely veto,
        # while a genuine large outside-jaw skin-blob spill (>=400 px) MUST remain vetoed!
        seg_minor = seg.copy()
        minor_spill = (~ac._FACE_ELLIPSE) & (ac._YY >= 170) & (ac._YY < 185) & (ac._XX >= 10) & (ac._XX < 20)  # 150 px
        seg_minor[minor_spill] = 1
        removal_minor = np.zeros((256, 256), dtype=np.uint8)
        removal_minor[145:205, 85:171] = 255  # 5160 px
        removal_minor[minor_spill] = 255
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_minor), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_minor = ac.evaluate_completion_quality(rgb, rgb, removal_minor, obs)
        self.assertFalse(q_minor["anatomical_veto"])
        self.assertNotIn("outside_jaw_skin_spill", q_minor["veto_reasons"])
        self.assertEqual(q_minor["outside_jaw_spill_px"], 150)

        seg_huge = seg.copy()
        huge_spill = (~ac._FACE_ELLIPSE) & (ac._YY >= 165) & (ac._YY < 195) & (ac._XX >= 10) & (ac._XX < 30)  # 600 px
        seg_huge[huge_spill] = 1
        removal_huge = np.zeros((256, 256), dtype=np.uint8)
        removal_huge[135:210, 75:181] = 255  # 7950 px (600/8550 = 7.0% < 10%, yet >= 400 px huge spill -> MUST VETO!)
        removal_huge[huge_spill] = 255
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_huge), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_huge = ac.evaluate_completion_quality(rgb, rgb, removal_huge, obs)
        self.assertTrue(q_huge["anatomical_veto"])
        self.assertIn("outside_jaw_skin_spill", q_huge["veto_reasons"])
        self.assertLessEqual(q_huge["score_0_100"], 49)

        # 2. Gate 5: lower-face KN95 mask whose top nose-bridge overlaps y=126..133 (>=60 px of _EYE_ZONE, 0 eye pixels)
        # must NOT falsely veto unmasked asymmetric/3/4-view eyes, whereas masking actual eye-socket y<124 MUST veto!
        seg_asym_eye = seg.copy()
        seg_asym_eye[seg_asym_eye == 5] = 1  # unmasked eye parsing dropped right eye (like ph_0073)
        kn95_nose_tip = np.zeros((256, 256), dtype=np.uint8)
        kn95_nose_tip[126:212, 82:174] = 255  # overlaps y=126..133 by 736 px of _EYE_ZONE, 0 px of y<124 or eye cores!
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_asym_eye), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_kn95 = ac.evaluate_completion_quality(rgb, rgb, kn95_nose_tip, obs)
        self.assertNotIn("missing_or_asymmetric_eye", q_kn95["veto_reasons"])
        self.assertFalse(q_kn95["anatomical_veto"])

        eye_mask = kn95_nose_tip.copy()
        eye_mask[96:110, 148:174] = 255  # actually covers right eye core!
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_asym_eye), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_eye = ac.evaluate_completion_quality(rgb, rgb, eye_mask, obs)
        self.assertTrue(q_eye["anatomical_veto"])
        self.assertIn("missing_or_asymmetric_eye", q_eye["veto_reasons"])

    def test_v2_option1_fixes_nose_bridge_reflective_sunglasses_and_3ch_lab_guided_filter(self):
        # 1. 3-channel CIELAB fast guided filter returns finite [0,1] map preserving chromatic boundary
        guide = np.zeros((256, 256, 3), dtype=np.float32)
        guide[:, :128, 0] = 0.85
        guide[:, 128:, 1] = 0.75
        src = np.zeros((256, 256), dtype=np.float32)
        src[:, :128] = 1.0
        out_gf = ac._fast_guided_filter(guide, src, radius=4, eps=5e-3)
        self.assertEqual(out_gf.shape, (256, 256))
        self.assertTrue(np.isfinite(out_gf).all())
        self.assertGreater(float(out_gf[128, 100]), 0.90)
        self.assertLess(float(out_gf[128, 156]), 0.10)

        # 2. Anchored _skin_mask rejects bright warm-lit white KN95 pixels when ref_skin_lab is provided
        rgb, seg_base, _, px_base, obs = _synthetic_valid_face_setup()
        # Darker warm face skin (l_ref ~ 144) + bright warm-white KN95 (218, 210, 198 -> L~212)
        kn_rgb = np.clip(rgb.astype(np.int16) - 42, 0, 255).astype(np.uint8)
        kn_rgb[122:212, 76:180] = (224, 216, 205)
        lab_kn = cv2.cvtColor(kn_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycrcb_kn = cv2.cvtColor(kn_rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        skin_anchored = ac._skin_mask(lab_kn, ycrcb_kn, ref_skin_lab=(144.0, 143.0, 148.0))
        self.assertLess(float(skin_anchored[124:134, 110:146].mean()), 0.05)

        # 3. Reflective gold/green mirrored sunglasses classified OPAQUE (not clear glasses)
        sg_rgb, seg_sg, _, _, obs_sg = _synthetic_valid_face_setup()
        # Gold/green reflective lenses with bright specular glare
        sg_rgb[88:118, 72:116] = (95, 138, 62)
        sg_rgb[88:118, 140:184] = (95, 138, 62)
        sg_rgb[94:108, 82:104] = (238, 248, 195)
        sg_rgb[94:108, 150:172] = (238, 248, 195)
        seg_sg[88:119, 72:117] = 6
        seg_sg[88:119, 140:185] = 6
        bprob_sg = _make_bprob_from_seg(seg_sg)
        px_sg = np.where(ac._INNER_FACE, np.float32(0.88), np.float32(0.05)).astype(np.float32)
        px_sg[88:119, 72:185] = np.float32(0.26)
        lab_sg = cv2.cvtColor(sg_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycrcb_sg = cv2.cvtColor(sg_rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        skin_sg = ac._skin_mask(lab_sg, ycrcb_sg)
        bface_sg = np.isin(seg_sg, (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)) & obs_sg
        l_r, a_r, b_r = ac._reference_skin_lab(lab_sg, skin_sg, obs_sg, ac._INNER_FACE & obs_sg, bface=bface_sg, seg=seg_sg, px=px_sg)
        clear_rim, opaque_eye, clear_zone, _ = ac._detect_onnx_eyewear(
            bprob_sg, seg_sg, px_sg, bface_sg, obs_sg, skin_sg, both_eyes_visible=False, lab=lab_sg, l_ref=l_r, a_ref=a_r, b_ref=b_r
        )
        self.assertFalse(clear_zone.any())
        self.assertFalse(clear_rim.any())
        self.assertGreater(int(opaque_eye[92:114, 76:112].sum()), 700)
        self.assertGreater(int(opaque_eye[92:114, 144:180].sum()), 700)

    def test_learned_v2_gating_blocks_hair_neck_and_shadowed_jaw_fp(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        seg_fp = seg.copy()
        # Blonde hair on right side (seg==17), neck below chin (seg==14), and shaded visible jaw (seg==1)
        hair_zone = (ac._YY >= 50) & (ac._YY < 175) & (ac._XX >= 190) & (ac._XX < 230)
        neck_zone = (ac._YY >= 210) & (ac._YY < 252) & (ac._XX >= 90) & (ac._XX < 166)
        jaw_zone = (ac._YY >= 155) & (ac._YY < 195) & (ac._XX >= 72) & (ac._XX < 104) & (seg == 1)
        seg_fp[hair_zone] = 17
        seg_fp[neck_zone] = 14
        rgb_fp = rgb.copy()
        rgb_fp[hair_zone] = (218, 195, 135)
        rgb_fp[neck_zone] = (175, 135, 115)
        rgb_fp[jaw_zone] = (155, 118, 98)  # Naturally shaded jaw skin
        bprob_fp = _make_bprob_from_seg(seg_fp)
        px_fp = px.copy()
        px_fp[hair_zone] = np.float32(0.01)
        px_fp[neck_zone] = np.float32(0.05)
        px_fp[jaw_zone] = np.float32(0.88)

        pts106 = np.full((106, 2), [128.0, 140.0], dtype=np.float32)
        theta_j = np.linspace(0.0, np.pi, 33)
        pts106[0:33, 0] = 128.0 - 60.0 * np.cos(theta_j)
        pts106[0:33, 1] = 115.0 + 84.0 * np.sin(theta_j)
        pts106[43:52, 0] = np.linspace(76.0, 112.0, 9)
        pts106[43:52, 1] = 84.0
        pts106[97:106, 0] = np.linspace(144.0, 180.0, 9)
        pts106[97:106, 1] = 84.0
        pts106[38] = [95.0, 103.0]
        pts106[88] = [161.0, 103.0]

        prob_fp = np.zeros((256, 256), dtype=np.float32)
        prob_fp[hair_zone] = np.float32(0.92)
        prob_fp[neck_zone] = np.float32(0.96)
        prob_fp[jaw_zone] = np.float32(0.94)
        base_fp = np.zeros((256, 256), dtype=np.uint8)

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_fp, px_fp)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            mask, meta = ac.detect_face_covering(rgb_fp, prob_fp, base_fp, obs, learned_v2=True)
        self.assertEqual(int((mask > 0).sum()), 0)
        self.assertEqual(meta["auto_detected_pixels"], 0)

    def test_dark_skin_below_l42_produces_zero_fp(self):
        rgb, seg, bprob, px, obs = _synthetic_valid_face_setup()
        face_mask = ac._INNER_FACE.copy()
        dark_rgb = rgb.copy()
        # Very dark brown skin tone: RGB ~(48, 30, 22) -> OpenCV Lab L* ~ 35 (< 42)
        dark_rgb[face_mask & (seg == 1)] = (48, 30, 22)
        dark_rgb[seg == 10] = (54, 34, 25)
        dark_rgb[np.isin(seg, (12, 13))] = (58, 34, 32)
        lab_d = cv2.cvtColor(dark_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycrcb_d = cv2.cvtColor(dark_rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        self.assertLess(float(lab_d[..., 0][face_mask & (seg == 1)].mean()), 42.0)

        # Adaptive _skin_mask with dark l_ref must recognize dark skin below L=42.
        l_ref = float(np.median(lab_d[..., 0][face_mask & (seg == 1)]))
        a_ref = float(np.median(lab_d[..., 1][face_mask & (seg == 1)]))
        b_ref = float(np.median(lab_d[..., 2][face_mask & (seg == 1)]))
        skin_d = ac._skin_mask(lab_d, ycrcb_d, ref_skin_lab=(l_ref, a_ref, b_ref))
        self.assertGreaterEqual(float(skin_d[face_mask & (seg == 1)].mean()), 0.80)

        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            mask, meta = ac.detect_face_covering(dark_rgb, zp, zb, obs, learned_v2=True)
        self.assertEqual(int((mask > 0).sum()), 0)
        self.assertEqual(meta["auto_detected_pixels"], 0)

    def test_closed_shadowed_eyelid_produces_zero_fp(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Simulate closed, deeply shaded eyelids (seg==1, no open sclera/pupil, low OFIQ px)
        closed_rgb = rgb.copy()
        seg_cl = seg.copy()
        px_cl = px.copy()
        for y0, y1, x0, x1 in ((90, 114, 74, 114), (90, 114, 142, 182)):
            seg_cl[y0:y1, x0:x1] = 1
            # Shaded eyelid preserving subject skin chromaticity with lower luminance
            closed_rgb[y0:y1, x0:x1] = (92, 66, 52)
            px_cl[y0:y1, x0:x1] = np.float32(0.28)
        bprob_cl = _make_bprob_from_seg(seg_cl)
        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        with patch.object(ac, "_run_onnx_models", return_value=(bprob_cl, px_cl)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            mask, meta = ac.detect_face_covering(closed_rgb, zp, zb, obs, learned_v2=False)
        self.assertEqual(int((mask > 0).sum()), 0)
        self.assertEqual(meta["auto_detected_pixels"], 0)

    def test_v2_complementary_union_rescues_low_px_opt1_and_fills_holes(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Paint a full lower-face patterned/printed mask (y=132..210, x=74..182) with low XSeg px
        mask_zone = (ac._YY >= 132) & (ac._YY < 210) & (ac._XX >= 74) & (ac._XX < 182) & ac._INNER_FACE
        rgb_m = rgb.copy()
        rgb_m[mask_zone] = (235, 235, 238)
        # Simulated printed red lips on the mask (y=168..188, x=106..150)
        printed_lips = (ac._YY >= 168) & (ac._YY < 188) & (ac._XX >= 106) & (ac._XX < 150) & mask_zone
        rgb_m[printed_lips] = (185, 35, 45)
        seg_m = seg.copy()
        seg_m[mask_zone] = 1
        bprob_m = _make_bprob_from_seg(seg_m)
        px_m = px.copy()
        px_m[mask_zone] = np.float32(0.12)

        # Simulate ResUNetV2 only detecting the upper half of the mask with an interior hole
        prob_v2 = np.zeros((256, 256), dtype=np.float32)
        v2_partial = mask_zone & (ac._YY < 168)
        prob_v2[v2_partial] = np.float32(0.90)
        prob_v2[146:158, 118:138] = np.float32(0.10)  # interior Swiss-cheese hole
        base_v2 = (prob_v2 >= 0.5).astype(np.uint8) * 255

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_m, px_m)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            out_mask, meta = ac.detect_face_covering(rgb_m, prob_v2, base_v2, obs, learned_v2=True)

        out_bool = out_mask > 0
        self.assertIn("learned_v2", meta["families_triggered"])
        # Complementary union must rescue the lower half (including printed lips) that v2 missed
        lower_missed = mask_zone & (ac._YY >= 168) & (ac._YY < 204)
        self.assertGreaterEqual(float(out_bool[lower_missed].mean()), 0.80)
        # Interior hole inside fused lower-face mask must be filled
        self.assertGreaterEqual(float(out_bool[148:156, 120:136].mean()), 0.90)
        # Open visible eyes must remain completely unmasked
        self.assertEqual(int((out_bool & np.isin(seg_m, (4, 5))).sum()), 0)

    def test_bface_zero_non_face_scene_gates_learned_v2_and_glare_to_zero(self):
        # Non-face Kodak border / placard scene: bface=0, xseg_in_ellipse=0, bright glare patch + high v2 prob
        rgb_nf = np.full((256, 256, 3), (180, 165, 130), dtype=np.uint8)
        rgb_nf[92:112, 85:115] = (252, 252, 252)  # bright glare-like rectangle in eye band
        seg_nf = np.zeros((256, 256), dtype=np.int64)
        bprob_nf = _make_bprob_from_seg(seg_nf)
        px_nf = np.zeros((256, 256), dtype=np.float32)
        obs = np.ones((256, 256), dtype=bool)
        prob_v2 = np.zeros((256, 256), dtype=np.float32)
        prob_v2[40:220, 140:210] = np.float32(0.95)
        base_v2 = (prob_v2 >= 0.5).astype(np.uint8) * 255

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_nf, px_nf)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            mask, meta = ac.detect_face_covering(rgb_nf, prob_v2, base_v2, obs, learned_v2=True)

        self.assertEqual(int((mask > 0).sum()), 0)
        self.assertEqual(meta["auto_detected_pixels"], 0)
        self.assertEqual(meta["families_triggered"], [])

    def test_clear_glasses_specular_lens_glare_recovers_bright_reflection_without_touching_pupils(self):
        rgb, seg_base, _, _, obs = _synthetic_valid_face_setup()
        # Draw thin dark clear-glasses frames around visible eyes
        for y0, y1, x0, x1 in ((88, 120, 70, 118), (88, 120, 138, 186)):
            cv2.rectangle(rgb, (x0, y0), (x1, y1), (22, 22, 24), thickness=2)
        cv2.line(rgb, (118, 100), (138, 100), (22, 22, 24), thickness=2)
        # Add a sharp-edged bright achromatic specular reflection on the left lens (off the dark pupil)
        rgb[92:102, 74:86] = (242, 242, 244)

        seg = seg_base.copy()
        seg[88:121, 70:119] = 6
        seg[88:121, 138:187] = 6
        seg[98:102, 118:139] = 6
        bprob = _make_bprob_from_seg(seg)
        bprob[4, 96:110, 82:108] = 0.22
        bprob[5, 96:110, 148:174] = 0.22
        px = np.where(ac._INNER_FACE, np.float32(0.88), np.float32(0.05)).astype(np.float32)
        px[88:121, 70:187] = np.float32(0.45)

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        skin = ac._skin_mask(lab, ycrcb)
        bface = np.isin(seg, (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)) & obs
        l_ref, a_ref, b_ref = ac._reference_skin_lab(lab, skin, obs, ac._INNER_FACE & obs, bface=bface, seg=seg, px=px)

        clear_rim, opaque_eye, clear_zone, _ = ac._detect_onnx_eyewear(
            bprob, seg, px, bface, obs, skin, both_eyes_visible=False, lab=lab, l_ref=l_ref, a_ref=a_ref, b_ref=b_ref
        )
        self.assertTrue(clear_zone.any())
        self.assertFalse(opaque_eye.any())
        # Bright specular lens glare patch must be captured inside clear_rim
        self.assertGreaterEqual(float(clear_rim[93:101, 75:85].mean()), 0.70)
        # Dark pupils must remain completely unmasked
        self.assertEqual(int(clear_rim[99:107, 91:99].sum()), 0)
        self.assertEqual(int(clear_rim[99:107, 157:165].sum()), 0)

    def test_evaluate_completion_quality_warns_on_unmasked_residual_occluder(self):
        rgb, seg, bprob, px, obs = _synthetic_valid_face_setup()
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[132:156, 95:161] = 255
        # Leave a large unmasked residual occluder (px < 0.35 over >= 1500 px) in lower _FACE_ELLIPSE
        px_res = px.copy()
        px_res[160:210, 88:168] = np.float32(0.15)
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px_res)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            res = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertIsNotNone(res)
        self.assertTrue(any("outside the selected removal area" in w for w in res["warnings"]))

    def test_l4_corrupt_managed_onnx_fails_closed_without_repo_fallthrough(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        from implementation import managed_paths

        with tempfile.TemporaryDirectory() as tmp:
            local_app = Path(tmp)
            managed_app = local_app / "DGP" / "app"
            managed_occ = managed_app / "data" / "models" / "occlusion"
            managed_occ.mkdir(parents=True, exist_ok=True)
            (managed_app / "owner.json").write_text(json.dumps(managed_paths.MARKER), encoding="utf-8")

            repo_occ = local_app / "repo_occ"
            repo_occ.mkdir(parents=True, exist_ok=True)
            repo_lms = repo_occ / ac._LMS106_FILENAME
            repo_parser = repo_occ / ac._BISENET_QDQ_FILENAME
            repo_ofiq = repo_occ / ac._OFIQ_QDQ_FILENAME
            for p in (repo_lms, repo_parser, repo_ofiq):
                p.write_bytes(b"valid-repo-placeholder")

            env = {"LOCALAPPDATA": str(local_app), "DGP_MANAGED_ROOT": str(managed_app)}
            valid_repo_paths = {os.path.normcase(os.path.abspath(p)) for p in (repo_lms, repo_parser, repo_ofiq)}

            def _fake_verify(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
                return os.path.normcase(os.path.abspath(path)) in valid_repo_paths

            with patch.dict(os.environ, env), \
                 patch.object(ac, "_candidate_occlusion_dirs", return_value=[managed_occ, repo_occ]), \
                 patch.object(ac, "_verify_onnx_file", side_effect=_fake_verify):
                # 1) Absent in managed dir -> falls through cleanly to verified repo copy.
                self.assertEqual(ac._resolve_landmarks106_path(), repo_lms)
                self.assertEqual(ac._resolve_occlusion_model_dir(), repo_occ)

                # 2) Corrupt managed 2d106det.onnx -> MUST fail closed (None), never fall through to repo.
                bad_lms = managed_occ / ac._LMS106_FILENAME
                bad_lms.write_bytes(b"corrupt-managed-lms")
                self.assertIsNone(ac._resolve_landmarks106_path())
                bad_lms.unlink()

                # 3) Corrupt managed BiSeNet QDQ -> MUST fail closed (None), never fall through to repo.
                bad_bise = managed_occ / ac._BISENET_QDQ_FILENAME
                bad_bise.write_bytes(b"corrupt-managed-bisenet")
                self.assertIsNone(ac._resolve_occlusion_model_dir())
                bad_bise.unlink()

    def test_b2_calibrated_gate3_and_gate5_prevent_false_q49_while_catching_defects(self):
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        # Build realistic 106-pt landmarks matching _synthetic_valid_face_setup geometry.
        pts106 = np.full((106, 2), [128.0, 140.0], dtype=np.float32)
        theta_j = np.linspace(0.0, np.pi, 33)
        pts106[0:33, 0] = 128.0 - 74.0 * np.cos(theta_j)
        pts106[0:33, 1] = 115.0 + 112.0 * np.sin(theta_j)
        pts106[43:52, 0] = np.linspace(76.0, 112.0, 9)
        pts106[43:52, 1] = 84.0
        pts106[97:106, 0] = np.linspace(144.0, 180.0, 9)
        pts106[97:106, 1] = 84.0
        pts106[33:43, 0] = np.linspace(83.0, 107.0, 10)
        pts106[33:43, 1] = [103, 97, 97, 97, 103, 109, 109, 109, 103, 103]
        pts106[87:97, 0] = np.linspace(149.0, 173.0, 10)
        pts106[87:97, 1] = [103, 97, 97, 97, 103, 109, 109, 109, 103, 103]
        pts106[72:87, 0] = np.linspace(116.0, 140.0, 15)
        pts106[72:87, 1] = np.linspace(112.0, 156.0, 15)
        pts106[86] = [128.0, 152.0]

        # 1) Gate 3 positive (non-veto): sunglasses touching only top of nose bridge (< 25% of nose_band)
        # must NOT falsely fire missing_nose even if lower nose is low-contrast.
        sg_mask = np.zeros((256, 256), dtype=np.uint8)
        sg_mask[88:118, 70:186] = 255  # touches top nose rows y=106..117 (~16% of nose_band)
        rgb_soft = rgb.copy()
        rgb_soft[136:168, 100:156] = (205, 162, 138)
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            q_sg = ac.evaluate_completion_quality(rgb, rgb_soft, sg_mask, obs)
        self.assertNotIn("missing_nose", q_sg["veto_reasons"])

        # 2) Gate 3 soft lighting advisory: 10.5 <= ln_contrast < 18.0 adds warning WITHOUT hard Q=49 veto!
        rgb_mid_nose = rgb.copy()
        rgb_mid_nose[134:166, 100:156] = (196, 156, 134)
        rgb_mid_nose[134:146, 114:142] = (214, 172, 150)  # gentle lighting delta (~14 L* units in [10.5, 18.0))
        nose_mask = np.zeros((256, 256), dtype=np.uint8)
        nose_mask[110:166, 102:154] = 255
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            q_soft = ac.evaluate_completion_quality(rgb, rgb_mid_nose, nose_mask, obs)
        self.assertFalse(q_soft["anatomical_veto"])
        self.assertNotIn("missing_nose", q_soft["veto_reasons"])
        self.assertTrue(any("soft lighting contrast" in w for w in q_soft["warnings"]))
        self.assertGreaterEqual(q_soft["score_0_100"], 70)

        # 3) Gate 3 negative (true defect): completely flat blob (ln_contrast < 10.5) STILL vetoes missing_nose.
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            q_flat = ac.evaluate_completion_quality(rgb, rgb_soft, nose_mask, obs)
        self.assertTrue(q_flat["anatomical_veto"])
        self.assertIn("missing_nose", q_flat["veto_reasons"])
        self.assertLessEqual(q_flat["score_0_100"], 49)

        # 4) Gate 5 positive (non-veto): large lower-face mask grazing bottom of eye_socket_zone (y=118..123,
        # 0% of landmark eye boxes, < 35% of total mask) must NOT veto unmasked asymmetric eyes!
        seg_asym = seg.copy()
        seg_asym[seg_asym == 5] = 1
        lower_graze = np.zeros((256, 256), dtype=np.uint8)
        lower_graze[124:212, 74:182] = 255  # 9,504 px lower mask
        lower_graze[119:124, 114:142] = 255  # 140 px bridge graze inside eye_socket_zone (y<124), 0 px of le_box/re_box
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_asym), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            q_graze = ac.evaluate_completion_quality(rgb, rgb, lower_graze, obs)
        self.assertFalse(q_graze["anatomical_veto"])
        self.assertNotIn("missing_or_asymmetric_eye", q_graze["veto_reasons"])

    def test_b3_refine_manual_mask_hole_fill_spill_trim_edge_snap_and_validation(self):
        rgb = np.full((256, 256, 3), (190, 150, 130), dtype=np.uint8)
        # Sharp high-contrast blue surgical mask region inside face
        rgb[135:205, 86:170] = (35, 115, 220)
        obs = np.zeros((256, 256), dtype=bool)
        obs[8:248, 8:248] = True

        # Empty mask -> zero output and zero stats
        empty_out, empty_stats = ac.refine_manual_mask(np.zeros((256, 256), dtype=np.uint8), rgb, obs, face_roi=ac._FACE_ELLIPSE)
        self.assertEqual(int(empty_out.sum()), 0)
        self.assertEqual(empty_stats["pixels_before"], 0)
        self.assertEqual(empty_stats["pixels_after"], 0)

        # Paint mask with: interior pinhole, extreme bottom spill (y>232 outside face), stray exterior speck (<32px),
        # and a deliberate thin 2px glasses-rim stroke inside face.
        raw = np.zeros((256, 256), dtype=np.uint8)
        raw[136:204, 87:169] = 255
        raw[162:174, 120:136] = 0  # interior 192px pinhole
        raw[236:244, 14:30] = 255  # extreme bottom spill outside face_roi | _INNER_FACE
        raw[20:24, 20:24] = 255    # tiny 16px exterior speck outside face_roi | _INNER_FACE
        raw[92:94, 82:112] = 255   # thin 2px rim stroke inside face

        refined, stats = ac.refine_manual_mask(raw, rgb, obs, face_roi=ac._FACE_ELLIPSE)
        self.assertEqual(refined.dtype, np.uint8)
        self.assertTrue(set(np.unique(refined).tolist()).issubset({0, 255}))
        self.assertFalse(refined[~obs].any())
        # Interior pinhole filled
        self.assertGreater(stats["holes_filled_px"], 150)
        self.assertTrue((refined[162:174, 120:136] == 255).all())
        # Exterior bottom spill and tiny exterior speck trimmed
        self.assertGreater(stats["spill_trimmed_px"], 100)
        self.assertEqual(int(refined[236:244, 14:30].sum()), 0)
        self.assertEqual(int(refined[20:24, 20:24].sum()), 0)
        # Thin 2px rim stroke inside face preserved
        self.assertTrue((refined[92:94, 82:112] == 255).all())

        # Negative validation checks
        bad_mask = raw.copy()
        bad_mask[100, 100] = 127
        with self.assertRaises(ValueError):
            ac.refine_manual_mask(bad_mask, rgb, obs)
        with self.assertRaises(ValueError):
            ac.refine_manual_mask(raw, rgb[:128], obs)

    def test_b4_ofiq_lower_seed_floor_and_low_light_dark_mask_boost_zero_fp(self):
        rgb, seg, bprob, px_clean, obs = _synthetic_valid_face_setup()
        # 1) _expand_neural_seeds: 55px strong lower-zone seed accepted ONLY when OFIQ confirms px < 0.30.
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        prob = np.zeros((256, 256), dtype=np.float32)
        prob[160:165, 118:129] = np.float32(0.45)  # 55 px in _LOWER_ZONE (45 <= 55 < 80)
        px_occ = px_clean.copy()
        px_occ[150:190, 100:156] = np.float32(0.15)
        grown_occ, seed_px_occ = ac._expand_neural_seeds(lab, prob, ac._INNER_FACE & obs, obs, px=px_occ)
        self.assertGreater(seed_px_occ, 0)
        self.assertTrue(grown_occ.any())

        # Negative controls: same 55px seed on clean visible skin (px=0.88) OR beard_suppress MUST stay 0 px!
        grown_clean, seed_px_clean = ac._expand_neural_seeds(lab, prob, ac._INNER_FACE & obs, obs, px=px_clean)
        self.assertEqual(seed_px_clean, 0)
        self.assertFalse(grown_clean.any())
        beard_sup = ac._YY >= 145
        grown_beard, seed_px_beard = ac._expand_neural_seeds(
            lab, prob, ac._INNER_FACE & obs, obs, px=px_occ, beard_suppress=beard_sup
        )
        self.assertEqual(seed_px_beard, 0)
        self.assertFalse(grown_beard.any())

        # 2) Low-light dark-shadow black cloth mask (l_ref < 95, OFIQ lower-face < 0.35, not beard_guard)
        # detected while dim uncovered portrait (px_clean) stays 0 FP.
        dim_rgb = np.clip((rgb.astype(np.float32) * 0.35), 0, 255).astype(np.uint8)
        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px_clean)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            dim_clean_mask, _ = ac.detect_face_covering(dim_rgb, zp, zb, obs)
        self.assertEqual(int((dim_clean_mask > 0).sum()), 0)

        dim_masked = dim_rgb.copy()
        dim_masked[136:208, 84:172] = (10, 10, 12)  # dark cloth in deep shadow
        seg_no_lips = seg.copy()
        seg_no_lips[np.isin(seg_no_lips, (11, 12, 13))] = 1
        px_low_occ = px_clean.copy()
        px_low_occ[130:215, 76:180] = np.float32(0.10)
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_no_lips), px_low_occ)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            dim_occ_mask, dim_meta = ac.detect_face_covering(dim_masked, zp, zb, obs)
        self.assertIn("mask_or_scarf", dim_meta["families_triggered"])
        self.assertGreater(int((dim_occ_mask[136:208, 84:172] > 0).sum()), 3000)


class V31DarkShadowAndMaskedGateTests(unittest.TestCase):
    @staticmethod
    def _make_pts106() -> np.ndarray:
        pts106 = np.full((106, 2), [128.0, 140.0], dtype=np.float32)
        theta_j = np.linspace(0.0, np.pi, 33)
        pts106[0:33, 0] = 128.0 - 70.0 * np.cos(theta_j)
        pts106[0:33, 1] = 112.0 + 112.0 * np.sin(theta_j)
        pts106[43:52, 0] = np.linspace(76.0, 112.0, 9)
        pts106[43:52, 1] = 84.0
        pts106[97:106, 0] = np.linspace(144.0, 180.0, 9)
        pts106[97:106, 1] = 84.0
        pts106[33:43, 0] = np.linspace(83.0, 107.0, 10)
        pts106[33:43, 1] = [103, 97, 97, 97, 103, 109, 109, 109, 103, 103]
        pts106[87:97, 0] = np.linspace(149.0, 173.0, 10)
        pts106[87:97, 1] = [103, 97, 97, 97, 103, 109, 109, 109, 103, 103]
        pts106[38] = [95.0, 103.0]
        pts106[88] = [161.0, 103.0]
        pts106[86] = [128.0, 152.0]
        return pts106

    def _build_dark_masked_seg18_fixture(self):
        obs = np.zeros((256, 256), dtype=bool)
        obs[8:248, 8:248] = True
        rgb = np.full((256, 256, 3), (18, 18, 20), dtype=np.uint8)
        seg = np.full((256, 256), 18, dtype=np.int64)
        px = np.full((256, 256), np.float32(0.10), dtype=np.float32)

        # Tiny 180px warm skin anchor (bface=180 < 800, xseg_in_ellipse=180 < 200)
        # so _reference_skin_lab establishes realistic skin L* and delta_e >= 90 on dark cloth.
        rgb[80:90, 119:137] = (210, 165, 140)
        seg[80:90, 119:137] = 1
        px[80:90, 119:137] = np.float32(0.70)
        bprob = _make_bprob_from_seg(seg)

        pts106 = self._make_pts106()
        hull_clip = ac.face_hull_from_106(pts106, dilate_px=6, forehead_lift=0.25) & obs
        prob = np.zeros((256, 256), dtype=np.float32)
        target_mask = hull_clip & (seg == 18) & (ac._YY >= 100) & (ac._YY < 224)
        prob[target_mask] = np.float32(0.88)
        base_prop = (prob >= np.float32(0.50)).astype(np.uint8) * 255
        return rgb, bprob, px, obs, pts106, prob, base_prop

    def test_neural_dark_masked_face_seg18_with_pts106_recovers_covering(self):
        rgb, bprob, px, obs, pts106, prob, base_prop = self._build_dark_masked_seg18_fixture()
        self.assertGreaterEqual(int((prob >= 0.50).sum()), 7000)

        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            mask, meta = ac.detect_face_covering(rgb, prob, base_prop, obs, learned_v2=True)

        self.assertIn("learned_v2", meta["families_triggered"])
        self.assertGreaterEqual(int((mask > 0).sum()), 5000)
        self.assertGreaterEqual(float(meta["face_roi_occlusion_pct"]), 50.0)
        self.assertTrue(set(np.unique(mask).tolist()).issubset({0, 255}))
        self.assertFalse(mask[~obs].any())

    def test_neural_dark_masked_face_rejects_when_pts106_none_or_non_face(self):
        rgb, bprob, px, obs, _, prob, base_prop = self._build_dark_masked_seg18_fixture()

        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            mask, meta = ac.detect_face_covering(rgb, prob, base_prop, obs, learned_v2=True)

        self.assertEqual(int((mask > 0).sum()), 0)
        self.assertEqual(meta["auto_detected_pixels"], 0)
        self.assertEqual(meta["families_triggered"], [])

    def test_learned_v2_seg18_shadowed_skin_makeup_rejected_zero_fp(self):
        obs = np.ones((256, 256), dtype=bool)
        rgb = np.full((256, 256, 3), (45, 50, 58), dtype=np.uint8)
        seg = np.full((256, 256), 17, dtype=np.int64)
        px = np.full((256, 256), np.float32(0.05), dtype=np.float32)

        # Lit bface core (2,500 px, has_face=True, eyes/nose/lips all absent)
        lit_zone = (ac._YY >= 110) & (ac._YY < 160) & (ac._XX >= 103) & (ac._XX < 153)
        rgb[lit_zone] = (190, 145, 120)
        seg[lit_zone] = 1
        px[lit_zone] = np.float32(0.80)

        # Shadowed warm skin/makeup labeled seg==18 with skin >= 0.30 and dE < 75
        shadow_zone = ac._FACE_ELLIPSE & (~lit_zone) & (ac._YY >= 66) & (ac._YY < 216)
        rgb[shadow_zone] = (118, 82, 65)
        seg[shadow_zone] = 18
        px[shadow_zone] = np.float32(0.10)

        bprob = _make_bprob_from_seg(seg)
        prob = np.zeros((256, 256), dtype=np.float32)
        prob[shadow_zone] = np.float32(0.88)
        base_prop = (prob >= np.float32(0.50)).astype(np.uint8) * 255
        self.assertGreaterEqual(int((prob >= 0.50).sum()), 8000)

        pts106 = self._make_pts106()
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            mask, meta = ac.detect_face_covering(rgb, prob, base_prop, obs, learned_v2=True)

        self.assertEqual(int((mask > 0).sum()), 0)
        self.assertEqual(meta["auto_detected_pixels"], 0)

    def test_beard_guard_still_blocks_white_beard_while_opaque_sunglasses_rim_preserved(self):
        # Part 1: beard_guard=True (visible nose + lips) blocks lower-face thick white beard proposals.
        rgb, seg_base, _, px_base, obs = _synthetic_valid_face_setup()
        beard_rgb = rgb.copy()
        beard_zone = ac._INNER_FACE & (ac._YY >= 186) & (ac._YY < 226) & (ac._XX >= 72) & (ac._XX < 184)
        beard_rgb[beard_zone] = (235, 235, 232)
        seg_b = seg_base.copy()
        seg_b[beard_zone] = 1
        px_b = px_base.copy()
        px_b[beard_zone] = np.float32(0.25)
        bprob_b = _make_bprob_from_seg(seg_b)

        prob_b = np.zeros((256, 256), dtype=np.float32)
        prob_b[beard_zone] = np.float32(0.95)
        base_b = (prob_b >= np.float32(0.50)).astype(np.uint8) * 255
        pts106 = self._make_pts106()

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_b, px_b)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            beard_mask, beard_meta = ac.detect_face_covering(beard_rgb, prob_b, base_b, obs, learned_v2=True)

        self.assertEqual(int((beard_mask > 0).sum()), 0)
        self.assertEqual(beard_meta["auto_detected_pixels"], 0)

        # Part 2: bounded 5px onnx_opaque_eye top-rim survives hairline_suppress (y >= 64) while cap (y < 64) stays 0.
        sg_rgb, seg_sg, _, px_sg, obs_sg = _synthetic_valid_face_setup()
        # Hide open eyes while keeping nose visible -> hairline_suppress = (_YY < 80) & (seg != 6)
        seg_sg[np.isin(seg_sg, (4, 5))] = 1
        # Solid opaque sunglasses (seg==6) at y=80..112
        sg_rgb[80:112, 72:116] = (14, 14, 16)
        sg_rgb[80:112, 140:184] = (14, 14, 16)
        seg_sg[80:112, 72:116] = 6
        seg_sg[80:112, 140:184] = 6
        px_sg[80:112, 72:116] = np.float32(0.12)
        px_sg[80:112, 140:184] = np.float32(0.12)
        # 2px top-rim band at y=78..80 labeled seg==1 (inside hairline_suppress, y>=64, within 5px of onnx_opaque_eye)
        sg_rgb[78:80, 72:116] = (14, 14, 16)
        sg_rgb[78:80, 140:184] = (14, 14, 16)
        seg_sg[78:80, 72:116] = 1
        seg_sg[78:80, 140:184] = 1
        px_sg[78:80, 72:116] = np.float32(0.15)
        px_sg[78:80, 140:184] = np.float32(0.15)
        # Cap region above y=64 labeled seg==18 must remain 0
        sg_rgb[40:62, 72:184] = (20, 20, 22)
        seg_sg[40:62, 72:184] = 18
        px_sg[40:62, 72:184] = np.float32(0.10)

        bprob_sg = _make_bprob_from_seg(seg_sg)
        prob_sg = np.zeros((256, 256), dtype=np.float32)
        prob_sg[78:112, 72:116] = np.float32(0.90)
        prob_sg[78:112, 140:184] = np.float32(0.90)
        prob_sg[40:62, 72:184] = np.float32(0.90)
        base_sg = (prob_sg >= np.float32(0.50)).astype(np.uint8) * 255

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_sg, px_sg)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            sg_mask, sg_meta = ac.detect_face_covering(sg_rgb, prob_sg, base_sg, obs_sg, learned_v2=True)

        self.assertIn("learned_v2", sg_meta["families_triggered"])
        self.assertGreaterEqual(float((sg_mask[78:80, 76:112] > 0).mean()), 0.80)
        self.assertGreaterEqual(float((sg_mask[78:80, 144:180] > 0).mean()), 0.80)
        self.assertEqual(int((sg_mask[:64, :] > 0).sum()), 0)

    def test_chromatic_cloth_face_bypasses_beard_and_poisoned_lab_de(self):
        # Tight cool-blue balaclava cloth (Lab b* < 116, YCrCb skin=0, L* < 118) with hidden eyes
        # where cloth-draped nose/mouth contours fool BiSeNet into seg=1/10/12/13 and px=0.80.
        obs = np.ones((256, 256), dtype=bool)
        rgb = np.full((256, 256, 3), (28, 34, 46), dtype=np.uint8)
        face_mask = ac._INNER_FACE.copy()
        rgb[face_mask] = (42, 74, 128)  # Cool blue cloth: Lab b* ~ 98 < 116, L* ~ 82 < 118, YCrCb skin=0

        seg = np.zeros((256, 256), dtype=np.int64)
        seg[face_mask] = 1
        # Eyes hidden behind cloth/goggles (no seg 4/5 -> eyes_visible=False)
        seg[112:154, 118:138] = 10  # Hallucinated nose through cloth
        seg[168:176, 108:148] = 12  # Hallucinated upper lip through cloth
        seg[176:184, 108:148] = 13  # Hallucinated lower lip through cloth
        # Slight luminance shading on cloth nose/lips while staying cool blue
        rgb[112:154, 118:138] = (50, 84, 140)
        rgb[168:184, 108:148] = (46, 78, 134)

        bprob = _make_bprob_from_seg(seg)
        px = np.where(face_mask, np.float32(0.80), np.float32(0.05)).astype(np.float32)

        lower_cloth = face_mask & (ac._YY >= 140) & (ac._YY < 224)
        prob = np.zeros((256, 256), dtype=np.float32)
        prob[lower_cloth] = np.float32(0.90)
        base_prop = (prob >= np.float32(0.50)).astype(np.uint8) * 255
        pts106 = self._make_pts106()

        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            mask, meta = ac.detect_face_covering(rgb, prob, base_prop, obs, learned_v2=True)

        self.assertIn("learned_v2", meta["families_triggered"])
        # Lower-face cloth (including y >= 160 previously sliced by beard_guard and comp_de < 22) must survive intact.
        self.assertGreaterEqual(int((mask[160:224, :] > 0).sum()), 2500)
        self.assertGreaterEqual(float((mask[lower_cloth] > 0).mean()), 0.70)
        self.assertTrue(set(np.unique(mask).tolist()).issubset({0, 255}))

    def test_grayscale_bearded_face_keeps_beard_guard(self):
        # B&W grayscale portrait (R=G=B -> Lab b*=128.0) with visible eyes, nose, and lips
        # must NOT trigger chromatic-cloth bypass and must keep beard_guard suppressing beard FP.
        rgb, seg_base, _, px_base, obs = _synthetic_valid_face_setup()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bw_rgb = np.stack([gray, gray, gray], axis=-1)

        beard_zone = ac._INNER_FACE & (ac._YY >= 186) & (ac._YY < 226) & (ac._XX >= 72) & (ac._XX < 184)
        bw_rgb[beard_zone] = (38, 38, 38)
        seg_bw = seg_base.copy()
        seg_bw[beard_zone] = 1
        px_bw = px_base.copy()
        px_bw[beard_zone] = np.float32(0.25)
        bprob_bw = _make_bprob_from_seg(seg_bw)

        prob_bw = np.zeros((256, 256), dtype=np.float32)
        prob_bw[beard_zone] = np.float32(0.95)
        base_bw = (prob_bw >= np.float32(0.50)).astype(np.uint8) * 255
        pts106 = self._make_pts106()

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_bw, px_bw)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            mask, meta = ac.detect_face_covering(bw_rgb, prob_bw, base_bw, obs, learned_v2=True)

        self.assertEqual(int((mask > 0).sum()), 0)
        self.assertEqual(meta["auto_detected_pixels"], 0)

    def test_cool_blue_lit_bearded_face_with_sunglasses_keeps_beard_guard_zero_lower_fp(self):
        # Negative control for is_chromatic_cloth_face: a cool/blue-tinted (Lab b* < 116) unmasked bearded
        # face wearing opaque sunglasses (not eyes_visible) must NOT disable beard_guard or produce
        # lower-face beard false positives when the lower face has no neural cloth support.
        rgb, seg_base, _, px_base, obs = _synthetic_valid_face_setup()
        # Apply strong cool-blue lighting cast across entire face (Lab b* ~ 102 < 116, YCrCb skin ~ 0)
        cool_rgb = np.zeros_like(rgb)
        cool_rgb[..., 0] = np.clip(rgb[..., 0].astype(np.int16) - 95, 25, 110).astype(np.uint8)
        cool_rgb[..., 1] = np.clip(rgb[..., 1].astype(np.int16) - 55, 45, 130).astype(np.uint8)
        cool_rgb[..., 2] = np.clip(rgb[..., 2].astype(np.int16) + 25, 110, 200).astype(np.uint8)

        # Opaque sunglasses hiding eyes (seg==6, no seg 4/5 -> eyes_visible=False)
        seg_cool = seg_base.copy()
        seg_cool[np.isin(seg_cool, (4, 5))] = 1
        glasses_box = (ac._YY >= 90) & (ac._YY < 120) & (ac._XX >= 66) & (ac._XX < 190)
        seg_cool[glasses_box] = 6
        cool_rgb[glasses_box] = (18, 22, 30)

        # Dark beard on chin/jaw below visible nose and lips
        beard_zone = ac._INNER_FACE & (ac._YY >= 186) & (ac._YY < 226) & (ac._XX >= 72) & (ac._XX < 184)
        cool_rgb[beard_zone] = (20, 26, 44)
        seg_cool[beard_zone] = 1

        px_cool = px_base.copy()
        px_cool[glasses_box] = np.float32(0.10)
        px_cool[beard_zone] = np.float32(0.30)
        bprob_cool = _make_bprob_from_seg(seg_cool)

        # Neural detector predicts sunglasses cleanly (upper eye band) + small spurious chin-edge speck (<500px / <20%)
        prob_cool = np.zeros((256, 256), dtype=np.float32)
        prob_cool[glasses_box] = np.float32(0.92)
        prob_cool[205:218, 118:138] = np.float32(0.60)  # 260px beard speck -> must stay suppressed by beard_guard!
        base_cool = (prob_cool >= np.float32(0.50)).astype(np.uint8) * 255
        pts106 = self._make_pts106()

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_cool, px_cool)), \
             patch.object(ac, "_run_landmarks_106", return_value=pts106):
            for mode_lbl, lv2, p_in, b_in in (
                ("learned_v2_true", True, prob_cool, base_cool),
                ("learned_v2_false_with_prob", False, prob_cool, base_cool),
                ("learned_v2_false_zero_prob", False, np.zeros_like(prob_cool), np.zeros_like(base_cool)),
            ):
                with self.subTest(mode=mode_lbl):
                    mask, _ = ac.detect_face_covering(cool_rgb, p_in, b_in, obs, learned_v2=lv2)
                    # Sunglasses detected cleanly, while lower-face beard zone (y >= 170) has 0 false-positive pixels.
                    self.assertGreater(int((mask[glasses_box] > 0).sum()), 1500)
                    self.assertEqual(int((mask[170:230, :] > 0).sum()), 0)

    def test_refine_manual_mask_preserves_clear_eyes_inside_eyeglasses_rims(self):
        # Regression for comp_v31_05 & comp_v31_07: closed eyeglasses rim loops surround large clear-eye
        # interiors (> 160 px in eye band); refine_manual_mask must NOT flood-fill over clear visible eyes
        # while still filling small lower-face brush pinholes (<= 350 px).
        rgb = np.full((256, 256, 3), (188, 152, 136), dtype=np.uint8)
        rgb[145:210, 76:180] = (32, 34, 38)  # lower mask
        obs = np.ones((256, 256), dtype=bool)
        raw = np.zeros((256, 256), dtype=np.uint8)
        raw[145:210, 76:180] = 255
        raw[170:180, 120:134] = 0  # 140px lower-face pinhole -> MUST be filled
        # Draw hollow 3px eyeglasses frame surrounding two large clear-eye lens interiors (~600px each)
        raw[94:132, 68:116] = 255
        raw[98:128, 72:112] = 0    # 1200px left clear eye interior -> MUST stay 0!
        raw[94:132, 140:188] = 255
        raw[98:128, 144:184] = 0   # 1200px right clear eye interior -> MUST stay 0!
        raw[108:112, 116:140] = 255  # nose bridge

        refined, stats = ac.refine_manual_mask(raw, rgb, obs, face_roi=ac._FACE_ELLIPSE)
        # Lower pinhole filled
        self.assertTrue((refined[170:180, 120:134] == 255).all())
        # Both clear eye lens cores MUST stay unmasked!
        self.assertEqual(int(refined[104:122, 78:106].sum()), 0)
        self.assertEqual(int(refined[104:122, 150:178].sum()), 0)
        self.assertLess(stats["holes_filled_px"], 350)

        # Large enclosed lower-face void (e.g. bright monochrome N95 center y=132..182, 1600px) MUST be filled.
        n95_raw = np.zeros((256, 256), dtype=np.uint8)
        n95_raw[120:205, 70:186] = 255
        n95_raw[132:182, 96:160] = 0  # 3200px lower-face void extending well below eye band (y_bottom=182 > 145)
        n95_ref, n95_stats = ac.refine_manual_mask(n95_raw, rgb, obs, face_roi=ac._FACE_ELLIPSE)
        self.assertTrue((n95_ref[136:178, 100:156] == 255).all())
        self.assertGreaterEqual(n95_stats["holes_filled_px"], 3000)

    def test_lower_eyelid_graze_under_15pct_does_not_false_veto_missing_eye(self):
        # Regression for comp_v31_04: high-riding lower-face bandana grazing strictly >20px and <15% of eye core
        # pixels must not trigger missing_or_asymmetric_eye veto when eyes were unmasked, whereas covering >=15%
        # of eye core pixels MUST still trigger the veto.
        rgb, seg, _, px, obs = _synthetic_valid_face_setup()
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[109:215, 65:191] = 255  # overlaps bottom row (y=109) of both eyes (seg 4/5 span y=96..109)
        eye_px = int((np.isin(seg, (4, 5)) & obs).sum())
        graze_px = int(((removal > 0) & np.isin(seg, (4, 5)) & obs).sum())
        self.assertGreater(eye_px, 150)
        self.assertGreaterEqual(graze_px, 21)
        self.assertLess(graze_px, int(0.15 * eye_px))

        # Simulate BiSeNet mislabeling both untouched eyes as class 4 (seg==5 empty)
        seg_flip = seg.copy()
        seg_flip[seg_flip == 5] = 4
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_flip), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertNotIn("missing_or_asymmetric_eye", q["veto_reasons"])

        # Negative control: masking >= 15% of eye core pixels MUST still trigger missing_or_asymmetric_eye!
        removal_hit = removal.copy()
        removal_hit[105:110, 65:191] = 255
        hit_px = int(((removal_hit > 0) & np.isin(seg, (4, 5)) & obs).sum())
        self.assertGreaterEqual(hit_px, int(0.15 * eye_px))
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_flip), px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            q_hit = ac.evaluate_completion_quality(rgb, rgb, removal_hit, obs)
        self.assertIn("missing_or_asymmetric_eye", q_hit["veto_reasons"])

    def test_curate_v31_parse_xml_safe_blocks_utf8_and_utf16_dtd_entity_and_oversize(self):
        import importlib.util

        script_path = Path(__file__).resolve().parents[2] / "scripts" / "curate_v31_training_pack.py"
        if not script_path.is_file():
            self.skipTest("scripts/curate_v31_training_pack.py not present in standalone install layout")
        spec = importlib.util.spec_from_file_location("curate_v31_training_pack", str(script_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(mod._parse_xml_safe(b"<root><frame number='1'/></root>").tag, "root")
        dtd_xml = '<!DOCTYPE a [<!ENTITY x "hi">]><a>&x;</a>'
        for enc in ("utf-8", "utf-16", "utf-16-le", "utf-16-be"):
            with self.subTest(encoding=enc):
                with self.assertRaises(ValueError):
                    mod._parse_xml_safe(dtd_xml.encode(enc))
        with self.assertRaises(ValueError):
            mod._parse_xml_safe(b"x" * (mod.MAX_XML_BYTES + 1))


class V038MaxClarityCoveringTests(unittest.TestCase):
    def setUp(self):
        from implementation import fiqa_scorer
        fiqa_scorer.reset_fiqa_cache()
        self.addCleanup(fiqa_scorer.reset_fiqa_cache)

    def test_v038_masked_05_recovery_and_hysteresis_seg14_seg18_gates(self):
        # 1) Real masked_05 regression gate (>= 1,500 px detected) when fixture ZIP is present.
        repo_root = Path(__file__).resolve().parents[2]
        m5_zip = repo_root / "scratch" / "cctv-browser-eval" / "outputs" / "masked_05_restoration.zip"
        if m5_zip.is_file():
            from implementation import covering_detector as cd
            with zipfile.ZipFile(m5_zip) as zf:
                names = set(zf.namelist())
                res_name = "full-background-result.png" if "full-background-result.png" in names else "result.png"
                with Image.open(io.BytesIO(zf.read(res_name))) as im:
                    rgb_m5 = np.asarray(im.convert("RGB"))
                with Image.open(io.BytesIO(zf.read("original-native.png"))) as im:
                    orig_m5 = np.asarray(im.convert("RGB"))
            _, obs_m5, _, _ = restoration_runtime.prepare_crop(orig_m5)
            prob_m5 = cd.predict_in_process_v2(rgb_m5)
            if prob_m5 is not None:
                _, base_m5, _ = cd.proposal_from_probability(prob_m5, obs_m5)
                mask_m5, meta_m5 = ac.detect_face_covering(rgb_m5, prob_m5, base_m5, obs_m5, learned_v2=True)
                self.assertGreaterEqual(int((mask_m5 > 0).sum()), 1500)
                self.assertEqual(meta_m5["auto_detected_pixels"], int((mask_m5 > 0).sum()))
                self.assertTrue(set(np.unique(mask_m5).tolist()).issubset({0, 255}))
                self.assertFalse(mask_m5[~obs_m5].any())

        # 2) Synthetic hysteresis seed growth + relaxed 0.48 CC mean gate in lower occluded face.
        rgb, seg_base, _, px_base, obs = _synthetic_valid_face_setup()
        gaiter_core = ac._INNER_FACE & (ac._YY >= 145) & (ac._YY < 185) & (ac._XX >= 92) & (ac._XX < 164)
        gaiter_skirt = ac._INNER_FACE & (ac._YY >= 185) & (ac._YY < 208) & (ac._XX >= 92) & (ac._XX < 164)
        rgb_g = rgb.copy()
        rgb_g[gaiter_core | gaiter_skirt] = (24, 24, 28)
        seg_g = seg_base.copy()
        seg_g[np.isin(seg_g, (11, 12, 13))] = 1  # lips occluded (lips_px == 0)
        seg_g[gaiter_skirt] = 14  # BiSeNet chin-gaiter mislabeled as neck inside _INNER_FACE & y < 205
        px_g = px_base.copy()
        px_g[gaiter_core | gaiter_skirt] = np.float32(0.18)
        bprob_g = _make_bprob_from_seg(seg_g)

        prob_g = np.zeros((256, 256), dtype=np.float32)
        prob_g[gaiter_core] = np.float32(0.51)   # mean 0.51: below legacy 0.58, passes relaxed 0.48!
        prob_g[gaiter_skirt] = np.float32(0.36)  # connected prob >= 0.32 hysteresis growth!
        base_g = np.zeros((256, 256), dtype=np.uint8)

        with patch.object(ac, "_run_onnx_models", return_value=(bprob_g, px_g)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            mask_g, meta_g = ac.detect_face_covering(rgb_g, prob_g, base_g, obs, learned_v2=True)
        self.assertIn("learned_v2", meta_g["families_triggered"])
        self.assertGreaterEqual(float((mask_g[gaiter_core] > 0).mean()), 0.85)
        # Connected skirt inside y < 205 (seg==14) is rescued by hysteresis + narrowed hard_exterior_v2!
        skirt_inner = gaiter_skirt & (ac._YY < 205)
        self.assertGreaterEqual(float((mask_g[skirt_inner] > 0).mean()), 0.50)

        # Negative control: identical prob=0.51 on a clean face with visible lips MUST stay 0 px!
        prob_clean = np.zeros((256, 256), dtype=np.float32)
        prob_clean[gaiter_core] = np.float32(0.51)
        with patch.object(ac, "_run_onnx_models", return_value=(_make_bprob_from_seg(seg_base), px_base)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            mask_clean, _ = ac.detect_face_covering(rgb, prob_clean, base_g, obs, learned_v2=True)
        self.assertEqual(int((mask_clean > 0).sum()), 0)

        # 3) Narrowed seg18_shadow_rejected: dark non-skin lower gaiter (y >= 125, prob >= 0.45, px < 0.35)
        # survives even when attached to an upper warm-skin shadow blob, while upper warm-skin shadow is rejected.
        rgb_s18 = np.full((256, 256, 3), (45, 50, 58), dtype=np.uint8)
        seg_s18 = np.full((256, 256), 17, dtype=np.int64)
        px_s18 = np.full((256, 256), np.float32(0.08), dtype=np.float32)
        lit_band = (ac._YY >= 92) & (ac._YY < 124) & (ac._XX >= 92) & (ac._XX < 164)
        rgb_s18[lit_band] = (205, 162, 136)
        seg_s18[lit_band] = 1
        px_s18[lit_band] = np.float32(0.80)
        upper_shadow = ac._INNER_FACE & (ac._YY >= 70) & (ac._YY < 125) & (~lit_band)
        rgb_s18[upper_shadow] = (128, 92, 74)  # warm shaded skin
        seg_s18[upper_shadow] = 18
        dark_gaiter = ac._INNER_FACE & (ac._YY >= 128) & (ac._YY < 206) & (ac._XX >= 80) & (ac._XX < 176)
        rgb_s18[dark_gaiter] = (20, 20, 24)    # dark non-skin cloth gaiter
        seg_s18[dark_gaiter] = 18
        bprob_s18 = _make_bprob_from_seg(seg_s18)
        prob_s18 = np.zeros((256, 256), dtype=np.float32)
        prob_s18[upper_shadow | dark_gaiter] = np.float32(0.82)
        base_s18 = (prob_s18 >= np.float32(0.50)).astype(np.uint8) * 255
        with patch.object(ac, "_run_onnx_models", return_value=(bprob_s18, px_s18)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            mask_s18, _ = ac.detect_face_covering(rgb_s18, prob_s18, base_s18, obs, learned_v2=True)
        self.assertGreaterEqual(float((mask_s18[dark_gaiter] > 0).mean()), 0.70)
        self.assertLess(float((mask_s18[upper_shadow] > 0).mean()), 0.15)

    def test_v038_zero_fp_across_37_clean_faces(self):
        from implementation import covering_detector as cd

        ti_dir = _test_images_dir()
        review_zips = sorted((ti_dir / "review files").glob("*.zip"))
        clean_13 = (
            sorted(ti_dir.glob("face * - default.jpg"))
            + [ti_dir / f"synthetic_data_{i}.png" for i in (1, 2, 3, 4, 5, 7, 8, 9) if (ti_dir / f"synthetic_data_{i}.png").is_file()]
        )
        ctrl_4 = sorted((ti_dir / "internet_samples" / "covering").glob("control_*.jpg"))
        if not review_zips or not ctrl_4:
            self.skipTest("37-face clean control corpus not fully present")

        # Verify detector is loadable in this layout before running full corpus
        probe_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
        if cd.predict_in_process_v2(probe_rgb) is None:
            self.skipTest("Frozen covering detector checkpoint unavailable")

        fps: list[str] = []
        pre_fps: list[str] = []
        total_checked = 0

        for zp in review_zips:
            with zipfile.ZipFile(zp) as zf:
                names = set(zf.namelist())
                res_name = "full-background-result.png" if "full-background-result.png" in names else "result.png"
                with Image.open(io.BytesIO(zf.read(res_name))) as im:
                    rgb = np.asarray(im.convert("RGB"))
                with Image.open(io.BytesIO(zf.read("original-native.png"))) as im:
                    nat = np.asarray(im.convert("RGB"))
            _, obs, _, _ = restoration_runtime.prepare_crop(nat)
            prob = cd.predict_in_process_v2(rgb)
            _, base_prop, _ = cd.proposal_from_probability(prob, obs)
            mask, _ = ac.detect_face_covering(rgb, prob, base_prop, obs, learned_v2=True)
            total_checked += 1
            if int((mask > 0).sum()) > 0:
                fps.append(f"review:{zp.name}:{int((mask > 0).sum())}")
            ex = ac.prescreen_covering_exclude_mask(rgb, obs)
            if ex is not None:
                pre_fps.append(f"review:{zp.name}:{int(ex.sum())}")

        for grp, paths in (("clean13", clean_13), ("ctrl4", ctrl_4)):
            for p in paths:
                with Image.open(p) as im:
                    nat = np.asarray(im.convert("RGB"))
                rgb, obs, _, _ = restoration_runtime.prepare_crop(nat)
                prob = cd.predict_in_process_v2(rgb)
                _, base_prop, _ = cd.proposal_from_probability(prob, obs)
                mask, _ = ac.detect_face_covering(rgb, prob, base_prop, obs, learned_v2=True)
                total_checked += 1
                if int((mask > 0).sum()) > 0:
                    fps.append(f"{grp}:{p.name}:{int((mask > 0).sum())}")
                ex = ac.prescreen_covering_exclude_mask(rgb, obs)
                if ex is not None:
                    pre_fps.append(f"{grp}:{p.name}:{int(ex.sum())}")

        self.assertGreaterEqual(total_checked, 37)
        self.assertEqual(fps, [])
        self.assertEqual(pre_fps, [])

    def test_v038_thin_rim_collar_absorbs_nonskin_strap_and_zero_px_on_clean_skin(self):
        rgb, seg, bprob, px, obs = _synthetic_valid_face_setup()
        # Base lower-face mask (y=144..204, x=84..172)
        base_m = np.zeros((256, 256), dtype=bool)
        base_m[144:204, 84:172] = True

        # Paint a 3px blue surgical rim / ear-strap strictly inside the 4px outer collar on the RIGHT (x=172..175)
        strap_zone = (ac._YY >= 150) & (ac._YY < 190) & (ac._XX >= 172) & (ac._XX < 175)
        rgb_rim = rgb.copy()
        rgb_rim[base_m] = (30, 125, 220)
        rgb_rim[strap_zone] = (30, 125, 220)

        # Clean skin collar on the LEFT (x=81..84) stays untouched warm skin!
        clean_left_collar = (ac._YY >= 150) & (ac._YY < 190) & (ac._XX >= 81) & (ac._XX < 84)

        lab = cv2.cvtColor(rgb_rim, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycrcb = cv2.cvtColor(rgb_rim, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        skin = ac._skin_mask(lab, ycrcb)
        prob = np.zeros((256, 256), dtype=np.float32)
        prob[base_m] = np.float32(0.90)
        prob[strap_zone] = np.float32(0.32)         # >= 0.25 with non-skin dE_ab >= 16 -> ABSORB!
        prob[clean_left_collar] = np.float32(0.45)  # >= 0.25 BUT clean skin (dE_ab < 16) -> 0 px!

        refined, actions = ac._refine_mask_p3(
            base_m, obs, bprob, seg, px, skin, pts106=None, hull_clip=None, probability=prob, lab=lab
        )
        self.assertTrue(any(a.startswith("thin_rim_collar(+") for a in actions))
        self.assertGreaterEqual(float(refined[strap_zone].mean()), 0.95)
        self.assertEqual(int(refined[clean_left_collar].sum()), 0)
        # Eye pixels stay strictly protected (0 px)
        self.assertEqual(int((refined & np.isin(seg, (4, 5))).sum()), 0)

    def test_v038_evaluate_completion_quality_non_circular_metrics_and_warnings(self):
        from implementation import fiqa_scorer

        rgb, seg, bprob, px, obs = _synthetic_valid_face_setup()
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[140:200, 88:168] = 255

        # 1) Clean seamless completion: exact 5 factors keys + non-circular metrics populated.
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None), \
             patch.object(fiqa_scorer, "score_face_crop_fiqa", return_value=0.8123):
            q_clean = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertIsNotNone(q_clean)
        self.assertEqual(set(q_clean["factors"]), {"occluder_clear", "anatomy", "symmetry", "seam", "texture"})
        self.assertEqual(q_clean["fiqa_score"], 0.8123)
        self.assertIsNotNone(q_clean["seam_grad_ratio"])
        self.assertLessEqual(q_clean["seam_grad_ratio"], 1.45)
        self.assertIsNotNone(q_clean["waxy_ratio"])
        self.assertGreaterEqual(q_clean["waxy_ratio"], 0.70)
        self.assertLessEqual(q_clean["waxy_ratio"], 1.35)
        self.assertEqual(set(q_clean["non_circular_metrics"]), {"fiqa_score", "seam_grad_ratio", "waxy_ratio"})
        self.assertEqual(q_clean["non_circular_metrics"]["fiqa_score"], 0.8123)

        # 2) FIQA unavailable -> fiqa_score is None gracefully without crashing (with warning logged).
        with (
            patch.object(ac, "_run_onnx_models", return_value=(bprob, px)),
            patch.object(ac, "_run_landmarks_106", return_value=None),
            patch.object(fiqa_scorer, "score_face_crop_fiqa", side_effect=RuntimeError("onnx unavailable")),
            self.assertLogs("implementation.automatic_covering", level="WARNING") as cm_fiqa_rt,
        ):
            q_nofiqa = ac.evaluate_completion_quality(rgb, rgb, removal, obs)
        self.assertIsNotNone(q_nofiqa)
        self.assertIsNone(q_nofiqa["fiqa_score"])
        self.assertTrue(any("evaluate_completion_quality FIQA fallback" in m for m in cm_fiqa_rt.output))
        self.assertEqual(set(q_nofiqa["factors"]), {"occluder_clear", "anatomy", "symmetry", "seam", "texture"})

        # 3) Visible pasted seam along mask boundary -> seam_grad_ratio > 2.0 + warning + lowered factors["seam"].
        rgb_seam = rgb.copy()
        rgb_seam[140:200, 88:168] = np.clip(rgb_seam[140:200, 88:168].astype(np.int16) - 55, 0, 255).astype(np.uint8)
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None), \
             patch.object(fiqa_scorer, "score_face_crop_fiqa", return_value=0.65):
            q_seam = ac.evaluate_completion_quality(rgb, rgb_seam, removal, obs)
        self.assertGreater(q_seam["seam_grad_ratio"], 2.0)
        self.assertLess(q_seam["factors"]["seam"], q_clean["factors"]["seam"])
        self.assertTrue(any("seam_grad_ratio" in w for w in q_seam["warnings"]))

        # 4) Waxy over-smoothed interior inside mask -> waxy_ratio < 0.55 + warning + lowered factors["texture"].
        rgb_waxy = rgb.copy()
        blurred_in = cv2.GaussianBlur(rgb, (15, 15), 4.0)
        # Keep unmasked skin textured while smoothing completed interior skin
        m_bool = removal > 0
        rgb_waxy[m_bool & (seg == 1)] = blurred_in[m_bool & (seg == 1)]
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px)), \
             patch.object(ac, "_run_landmarks_106", return_value=None), \
             patch.object(fiqa_scorer, "score_face_crop_fiqa", return_value=0.70):
            q_waxy = ac.evaluate_completion_quality(rgb, rgb_waxy, removal, obs)
        self.assertLess(q_waxy["waxy_ratio"], 0.55)
        self.assertLess(q_waxy["factors"]["texture"], q_clean["factors"]["texture"])
        self.assertTrue(any("waxy_ratio" in w for w in q_waxy["warnings"]))

    def test_v038_prescreen_covering_exclude_mask_clean_vs_masked_and_unavailable(self):
        from implementation import covering_detector as cd

        rgb, seg, bprob, px, obs = _synthetic_valid_face_setup()

        # 1) Clean face -> returns None
        clean_prob = np.zeros((256, 256), dtype=np.float32)
        with patch.object(cd, "predict_in_process_v2", return_value=clean_prob):
            self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb, obs))

        # 2) Small spurious patch (< 250 px) -> returns None
        tiny_prob = np.zeros((256, 256), dtype=np.float32)
        tiny_prob[150:162, 120:135] = np.float32(0.90)  # 180 px < 250
        with patch.object(cd, "predict_in_process_v2", return_value=tiny_prob), \
             patch.object(ac, "_run_onnx_models", return_value=None):
            self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb, obs))

        # 3) Confident masked face (>= 250 px) -> returns (256, 256) bool exclude_mask strictly inside observed
        obs_crop = np.zeros((256, 256), dtype=bool)
        obs_crop[8:248, 8:248] = True
        masked_prob = np.zeros((256, 256), dtype=np.float32)
        masked_prob[140:205, 82:174] = np.float32(0.92)
        with patch.object(cd, "predict_in_process_v2", return_value=masked_prob), \
             patch.object(ac, "_run_onnx_models", return_value=None):
            ex = ac.prescreen_covering_exclude_mask(rgb, obs_crop)
        self.assertIsNotNone(ex)
        self.assertEqual(ex.shape, (256, 256))
        self.assertEqual(ex.dtype, np.bool_)
        self.assertGreaterEqual(int(ex.sum()), 250)
        self.assertFalse(ex[~obs_crop].any())

        # 4) Detector unavailable or invalid inputs -> returns None safely
        with patch.object(cd, "predict_in_process_v2", return_value=None):
            self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb, obs))
        with patch.object(cd, "predict_in_process_v2", side_effect=RuntimeError("detector offline")):
            self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb, obs))
        self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb[:128], obs))
        self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb, np.zeros((256, 256), dtype=bool)))

    def test_p0_polish_monochrome_clear_glasses_and_pts106_forehead_cap(self):
        # 1) Monochrome visible face with glare (g_mean_px >= 0.56, inner_vis_frac >= 0.40, med_l >= 80) stays clear.
        rgb_m = np.full((256, 256, 3), 150, dtype=np.uint8)
        rgb_m[96:128, 78:178] = 225  # bright glare across lens core
        lab_m = cv2.cvtColor(rgb_m, cv2.COLOR_RGB2LAB).astype(np.float32)
        skin_m = np.zeros((256, 256), dtype=bool)
        g_full = np.zeros((256, 256), dtype=bool)
        g_full[92:132, 74:182] = True
        bprob = np.zeros((19, 256, 256), dtype=np.float32)
        bprob[6, g_full] = 0.90
        px_clear = np.full((256, 256), np.float32(0.76), dtype=np.float32)
        is_clr, _ = ac._classify_clear_glasses_lenses(
            g_full, bprob, px_clear, skin_m, lab_m, l_ref=120.0, a_ref=128.0, b_ref=128.0, is_monochrome=True
        )
        self.assertTrue(is_clr)

        # 2) Monochrome dark sunglasses (low px, dark lens) still classify opaque (False).
        rgb_dark = np.full((256, 256, 3), 30, dtype=np.uint8)
        lab_dark = cv2.cvtColor(rgb_dark, cv2.COLOR_RGB2LAB).astype(np.float32)
        px_dark = np.full((256, 256), np.float32(0.20), dtype=np.float32)
        is_dark_clr, _ = ac._classify_clear_glasses_lenses(
            g_full, bprob, px_dark, skin_m, lab_dark, l_ref=120.0, a_ref=128.0, b_ref=128.0, is_monochrome=True
        )
        self.assertFalse(is_dark_clr)

        # 3) Empty BiSeNet brow_mask falls back to pts106 brow_y for forehead_cap_y.
        seg = np.ones((256, 256), dtype=np.int64)
        seg[70:132, 74:182] = 6
        bprob_s = _make_bprob_from_seg(seg)
        bface = np.isin(seg, (1, 6))
        obs = np.ones((256, 256), dtype=bool)
        pts106 = np.full((106, 2), [128.0, 140.0], dtype=np.float32)
        pts106[43:52, 1] = 96.0
        pts106[97:106, 1] = 96.0
        cr_m, oe_m, cz_m, _ = ac._detect_onnx_eyewear(
            bprob_s, seg, px_dark, bface, obs, skin_m, lab=lab_dark, l_ref=120.0, pts106=pts106
        )
        self.assertEqual(int((cr_m | oe_m | cz_m)[:92, :].sum()), 0)

    def test_p0_polish_both_eyes_occluded_with_nose_lips_disables_half_face_asym(self):
        obs = np.ones((256, 256), dtype=bool)
        seg = np.zeros((256, 256), dtype=np.int64)
        seg[70:215, 65:155] = 1
        seg[120:155, 112:142] = 10  # visible nose (>= 250 px)
        seg[168:186, 108:148] = 12  # visible lips (>= 200 px)
        px = np.zeros((256, 256), dtype=np.float32)
        px[70:215, 65:155] = np.float32(0.75)
        px[120:155, 112:142] = np.float32(0.75)
        px[168:186, 108:148] = np.float32(0.75)
        # Right half darkened (mimicking dark background wall behind slightly shifted face).
        px[:, 156:] = np.float32(0.02)
        pts106 = np.full((106, 2), [128.0, 140.0], dtype=np.float32)
        pts106[86] = [152.0, 140.0]
        pts106[0:16, 0] = np.linspace(68.0, 145.0, 16)
        pts106[0:16, 1] = np.linspace(110.0, 212.0, 16)
        pts106[16:33, 0] = np.linspace(145.0, 192.0, 17)
        pts106[16:33, 1] = np.linspace(212.0, 110.0, 17)
        pts106[43:52, 0] = np.linspace(86.0, 122.0, 9)
        pts106[43:52, 1] = 88.0
        pts106[97:106, 0] = np.linspace(142.0, 178.0, 9)
        pts106[97:106, 1] = 88.0
        bface = np.isin(seg, (1, 10, 12))
        hfa, _, _, _, _ = ac._build_symmetric_face_hull(
            pts106, bface, seg, px, seg == 4, seg == 5, False, False, seg == 10, obs
        )
        self.assertFalse(hfa)

    def test_p0_polish_thin_rim_collar_guards_lower_face_mono_and_block_cap(self):
        rgb, seg, bprob, px, obs = _synthetic_valid_face_setup()
        # 1) Forehead band (y < 95) never absorbed even with high prob & chroma dE.
        base_top = np.zeros((256, 256), dtype=bool)
        base_top[72:88, 96:160] = True
        rgb_top = rgb.copy()
        rgb_top[68:92, 92:164] = (30, 120, 220)
        lab_top = cv2.cvtColor(rgb_top, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycrcb_top = cv2.cvtColor(rgb_top, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        skin_top = ac._skin_mask(lab_top, ycrcb_top)
        prob_top = np.full((256, 256), np.float32(0.45), dtype=np.float32)
        ref_top, _ = ac._refine_mask_p3(
            base_top, obs, bprob, seg, px, skin_top, pts106=None, hull_clip=None, probability=prob_top, lab=lab_top, rgb=rgb_top
        )
        self.assertEqual(int((ref_top & (~base_top) & (ac._YY < 95)).sum()), 0)

        # 2) Monochrome input requires prob >= 0.38 (0.30 rejected, 0.45 absorbed).
        rgb_mono = np.full((256, 256, 3), 150, dtype=np.uint8)
        base_lo = np.zeros((256, 256), dtype=bool)
        base_lo[150:195, 92:164] = True
        strap = (ac._YY >= 155) & (ac._YY < 185) & (ac._XX >= 164) & (ac._XX < 167)
        rgb_mono[strap] = 25
        lab_mono = cv2.cvtColor(rgb_mono, cv2.COLOR_RGB2LAB).astype(np.float32)
        skin_mono = np.zeros((256, 256), dtype=bool)
        prob_lo = np.zeros((256, 256), dtype=np.float32)
        prob_lo[base_lo] = 0.90
        prob_lo[strap] = 0.30
        ref_rej, _ = ac._refine_mask_p3(
            base_lo, obs, bprob, seg, px, skin_mono, pts106=None, hull_clip=None, probability=prob_lo, lab=lab_mono, rgb=rgb_mono
        )
        self.assertEqual(int(ref_rej[strap].sum()), 0)
        prob_lo[strap] = 0.45
        ref_ok, _ = ac._refine_mask_p3(
            base_lo, obs, bprob, seg, px, skin_mono, pts106=None, hull_clip=None, probability=prob_lo, lab=lab_mono, rgb=rgb_mono
        )
        self.assertGreaterEqual(float(ref_ok[strap].mean()), 0.95)

        # 3) Truthful occlusion gating: thin_rim_collar respects hull_clip & excludes background/neck/cloth/hat
        # (0,14,16,18) and NEVER drops genuine ROI pixels to evade the 65.0% hard block threshold.
        roi_inner = ac._INNER_FACE & obs
        ys_r, xs_r = np.nonzero(roi_inner)
        target_pre = int(0.642 * int(roi_inner.sum()))
        # Fill left-to-right so the unmasked boundary runs vertically through lower cheeks (y >= 135, below eyes)
        order = np.argsort(xs_r)
        base_cap = np.zeros((256, 256), dtype=bool)
        base_cap[ys_r[order[:target_pre]], xs_r[order[:target_pre]]] = True
        rgb_cap = rgb.copy()
        # Paint only the adjacent 4px lower-cheek boundary blue so unmasked upper skin keeps warm reference Lab.
        blue_rim = (cv2.dilate(base_cap.astype(np.uint8), ac._ELLIPSE_9PX) > 0) & (~base_cap) & roi_inner & (ac._YY >= 135)
        rgb_cap[blue_rim] = (30, 120, 220)
        lab_cap = cv2.cvtColor(rgb_cap, cv2.COLOR_RGB2LAB).astype(np.float32)
        prob_cap = np.full((256, 256), np.float32(0.45), dtype=np.float32)
        seg_cap = seg.copy()
        bg_band = blue_rim & (ac._YY >= 185)
        seg_cap[bg_band] = 0  # background class inside collar must never be absorbed
        ref_cap, _ = ac._refine_mask_p3(
            base_cap, obs, bprob, seg_cap, px, skin_top, pts106=None, hull_clip=roi_inner, probability=prob_cap, lab=lab_cap, rgb=rgb_cap
        )
        post_pct = 100.0 * float(int((ref_cap & roi_inner).sum())) / float(int(roi_inner.sum()))
        self.assertGreaterEqual(post_pct, 65.0)
        self.assertEqual(int((ref_cap & (~base_cap) & (seg_cap == 0)).sum()), 0)

    def test_v038_prescreen_neural_gate_and_tiny_speck_suppression(self):
        from implementation import covering_detector as cd, fiqa_scorer
        from onnxruntime.capi import onnxruntime_pybind11_state as ort_state

        rgb, seg_base, _, px_base, obs = _synthetic_valid_face_setup()
        # 1) Blurry low-confidence neural map (mean < 0.78) must exit prescreen cleanly as None.
        weak_prob = np.zeros((256, 256), dtype=np.float32)
        weak_prob[140:175, 95:160] = np.float32(0.65)
        with patch.object(cd, "predict_in_process_v2", return_value=weak_prob):
            self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb, obs))

        # 2) Real onnxruntime pybind11 Fail & cv2.error fallbacks + non-finite prob warning in prescreen and evaluate_completion_quality.
        bprob = _make_bprob_from_seg(seg_base)
        for exc_obj in (ort_state.Fail("synthetic ort fail"), cv2.error("synthetic cv2 err"), RuntimeError("boom")):
            with (
                patch.object(cd, "predict_in_process_v2", side_effect=exc_obj),
                self.assertLogs("implementation.automatic_covering", level="WARNING") as cm_ps,
            ):
                self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb, obs))
            self.assertTrue(any("prescreen_covering_exclude_mask fallback" in m for m in cm_ps.output))
        nan_prob = np.full((256, 256), np.nan, dtype=np.float32)
        with (
            patch.object(cd, "predict_in_process_v2", return_value=nan_prob),
            self.assertLogs("implementation.automatic_covering", level="WARNING") as cm_nan,
        ):
            self.assertIsNone(ac.prescreen_covering_exclude_mask(rgb, obs))
        self.assertTrue(any("prescreen_covering_exclude_mask fallback (invalid_prob)" in m for m in cm_nan.output))
        mask_q = np.zeros((256, 256), dtype=np.uint8)
        mask_q[150:200, 90:166] = 255
        with (
            patch.object(ac, "_run_onnx_models", return_value=(bprob, px_base)),
            patch.object(fiqa_scorer, "score_face_crop_fiqa", side_effect=ort_state.Fail("synthetic ort fail")),
            self.assertLogs("implementation.automatic_covering", level="WARNING") as cm_fiqa,
        ):
            q_res = ac.evaluate_completion_quality(rgb, rgb, mask_q, obs)
        self.assertIsInstance(q_res, dict)
        self.assertIsNone(q_res["fiqa_score"])
        self.assertTrue(any("evaluate_completion_quality FIQA fallback" in m for m in cm_fiqa.output))

        # 3) Tiny <220 px low-confidence (<0.72) speck in learned_v2 must be suppressed to 0 px.
        speck_prob = np.zeros((256, 256), dtype=np.float32)
        speck_prob[118:130, 120:132] = np.float32(0.64)  # 144 px < 220, mean 0.64 < 0.72
        speck_base = (speck_prob >= np.float32(0.50)).astype(np.uint8) * 255
        with patch.object(ac, "_run_onnx_models", return_value=(bprob, px_base)), \
             patch.object(ac, "_run_landmarks_106", return_value=None):
            m_speck, _ = ac.detect_face_covering(rgb, speck_prob, speck_base, obs, learned_v2=True)
        self.assertEqual(int((m_speck > 0).sum()), 0)


if __name__ == "__main__":
    unittest.main()
