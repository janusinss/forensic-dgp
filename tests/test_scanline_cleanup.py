"""Check scanline suppression against a source with known pixel values."""

import unittest

import numpy as np

from implementation.scanline_cleanup import (
    clean_residual_scanline_comb,
    detect_and_clean_spatial_comb,
    detect_scanlines,
    detect_vertical_streaks,
    prepare_scanlines,
    prepare_vertical_streaks,
)


class ScanlineCleanupTests(unittest.TestCase):
    def test_reduces_horizontal_banding_and_rejects_unrelated_directions(self):
        y, x = np.indices((180, 216))
        clean = 128 + 25 * np.sin(x / 20) + 12 * np.cos(y / 30)
        scanlines = 24 * np.sin(2 * np.pi * y / 5.1)
        noisy = np.repeat(np.rint(clean + scanlines)[..., None].astype(np.uint8), 3, axis=2)
        clean = np.repeat(clean[..., None], 3, axis=2)
        prepared, report = prepare_scanlines(noisy)
        self.assertAlmostEqual(report['spacing_native_pixels'], 5.1, delta=.1)
        self.assertEqual(prepared.shape, noisy.shape)
        self.assertLess(np.mean(np.abs(prepared - clean)), .25 * np.mean(np.abs(noisy - clean)))
        self.assertIsNone(detect_scanlines(noisy.transpose(1, 0, 2)))
        self.assertIsNone(detect_scanlines(np.rint(clean).astype(np.uint8)))

    def test_residual_scanline_comb_cleanup_and_spatial_comb_gate(self):
        y, x = np.indices((160, 160))
        base = 120 + 28 * np.sin(x / 11) + 14 * np.cos(y / 17)
        clean = np.repeat(np.rint(base)[..., None].astype(np.uint8), 3, axis=2)
        out_clean, stats = clean_residual_scanline_comb(clean, source=clean)
        self.assertEqual(out_clean.shape, clean.shape)
        self.assertIn('comb_ela_masked_pixels', stats)
        self.assertIn('chroma_cleanup_pixels', stats)
        self.assertEqual(detect_and_clean_spatial_comb(clean), (None, None, {}))

        combed = clean.astype(np.int16)
        combed[::2, :, :] += 14
        combed[1::2, :, :] -= 14
        combed_u8 = np.clip(combed, 0, 255).astype(np.uint8)
        spatial_out, spatial_report, spatial_ev = detect_and_clean_spatial_comb(combed_u8)
        self.assertIsNotNone(spatial_out)
        self.assertIsNotNone(spatial_report)
        self.assertEqual(spatial_report['policy'], 'spatial-comb-ela-v1')
        self.assertIn('spatial-comb-cleaned.png', spatial_ev)

    def test_periodic_vertical_streaks_detection_cleanup_and_direction_gating(self):
        y, x = np.indices((216, 180))
        clean = 128 + 25 * np.sin(y / 20) + 12 * np.cos(x / 30)
        streaks = 24 * np.sin(2 * np.pi * x / 5.1)
        noisy = np.repeat(np.clip(np.rint(clean + streaks), 0, 255)[..., None].astype(np.uint8), 3, axis=2)
        clean_rgb = np.repeat(np.clip(np.rint(clean), 0, 255)[..., None].astype(np.uint8), 3, axis=2)

        # Horizontal detect_scanlines must stay None on vertical streaks.
        self.assertIsNone(detect_scanlines(noisy))
        report = detect_vertical_streaks(noisy)
        self.assertIsNotNone(report)
        self.assertEqual(report['mode'], 'periodic')
        self.assertGreaterEqual(report['directional_ratio'], 6.0)
        self.assertAlmostEqual(report['spacing_native_pixels'], 5.1, delta=0.1)

        prepared, prep_report = prepare_vertical_streaks(noisy)
        self.assertIsNotNone(prepared)
        self.assertEqual(prepared.shape, noisy.shape)
        self.assertEqual(prep_report['policy'], 'vertical-streak-notch-v1')
        self.assertLess(
            np.mean(np.abs(prepared.astype(np.float32) - clean_rgb.astype(np.float32))),
            0.30 * np.mean(np.abs(noisy.astype(np.float32) - clean_rgb.astype(np.float32))),
        )
        # Reject horizontal scanlines and clean image.
        self.assertIsNone(detect_vertical_streaks(noisy.transpose(1, 0, 2)))
        self.assertIsNone(detect_vertical_streaks(clean_rgb))

    def test_aperiodic_vertical_streaks_and_prepare_source_routing(self):
        from implementation.automatic_preparation import prepare_source

        y, x = np.indices((192, 192))
        clean_f = 135.0 + 18.0 * np.sin(x / 25.0) + 14.0 * np.cos(y / 28.0)
        # Add a sharp natural step edge (must NOT trigger aperiodic streak detector).
        clean_f[:, 120:] += 28.0
        clean = np.repeat(np.clip(np.rint(clean_f), 0, 255)[..., None].astype(np.uint8), 3, axis=2)
        self.assertIsNone(detect_vertical_streaks(clean))

        streaked = clean.astype(np.int16)
        for col, delta in ((62, -34), (91, 32), (92, 32), (138, -28)):
            streaked[:, col, :] += delta
        streaked_u8 = np.clip(streaked, 0, 255).astype(np.uint8)

        # Horizontal equivalent must be rejected by vertical detector.
        self.assertIsNone(detect_vertical_streaks(streaked_u8.transpose(1, 0, 2)))

        det = detect_vertical_streaks(streaked_u8)
        self.assertIsNotNone(det)
        self.assertEqual(det['mode'], 'aperiodic')
        self.assertGreaterEqual(det['directional_ratio'], 6.0)
        self.assertIn(62, det['streak_columns'])
        self.assertIn(91, det['streak_columns'])

        cleaned, rep = prepare_vertical_streaks(streaked_u8)
        self.assertIsNotNone(cleaned)
        self.assertEqual(rep['policy'], 'vertical-streak-aperiodic-v1')
        before_err = np.mean(np.abs(streaked_u8[:, [62, 91, 92, 138]].astype(np.float32) - clean[:, [62, 91, 92, 138]].astype(np.float32)))
        after_err = np.mean(np.abs(cleaned[:, [62, 91, 92, 138]].astype(np.float32) - clean[:, [62, 91, 92, 138]].astype(np.float32)))
        self.assertLess(after_err, 0.35 * before_err)

        # prepare_source wires vertical streaks when horizontal prepare_scanlines returns None.
        ps_out, ps_rep, ps_ev = prepare_source(streaked_u8)
        self.assertIsNotNone(ps_out)
        self.assertIsNotNone(ps_rep)
        self.assertEqual(ps_rep['policy'], 'vertical-streak-aperiodic-v1')
        self.assertIn('scanline-cleaned.png', ps_ev)
        self.assertIn('full_image_sha256', ps_rep)

    def test_periodic_vertical_streaks_period_10_6px_and_wide_aperiodic_kw21(self):
        # 1) Period ~10.6 px (f ~ 0.0943, below old 0.12 floor) periodic vertical streaks.
        y, x = np.indices((256, 256))
        clean_f = 128.0 + 20.0 * np.sin(y / 28.0) + 10.0 * np.cos(x / 42.0)
        streaks = 22.0 * np.sin(2.0 * np.pi * x / 10.6)
        noisy = np.repeat(np.clip(np.rint(clean_f + streaks), 0, 255)[..., None].astype(np.uint8), 3, axis=2)
        clean_rgb = np.repeat(np.clip(np.rint(clean_f), 0, 255)[..., None].astype(np.uint8), 3, axis=2)

        self.assertIsNone(detect_scanlines(noisy))
        det = detect_vertical_streaks(noisy)
        self.assertIsNotNone(det)
        self.assertEqual(det['mode'], 'periodic')
        self.assertAlmostEqual(det['spacing_native_pixels'], 10.6, delta=0.35)
        self.assertGreaterEqual(det['directional_ratio'], 6.0)
        self.assertGreaterEqual(det['supporting_strips'], 3)

        cleaned, rep = prepare_vertical_streaks(noisy)
        self.assertIsNotNone(cleaned)
        self.assertEqual(rep['policy'], 'vertical-streak-notch-v1')
        self.assertLess(
            np.mean(np.abs(cleaned.astype(np.float32) - clean_rgb.astype(np.float32))),
            0.35 * np.mean(np.abs(noisy.astype(np.float32) - clean_rgb.astype(np.float32))),
        )
        # Clean & horizontal transpose must remain None (no false positives).
        self.assertIsNone(detect_vertical_streaks(clean_rgb))
        self.assertIsNone(detect_vertical_streaks(noisy.transpose(1, 0, 2)))

        # 2) Wide aperiodic vertical bar (6px wide) missed by kw=9 but caught by kw=21.
        wide_base = 132.0 + 14.0 * np.cos(y / 30.0) + 8.0 * np.sin(x / 38.0)
        wide_clean = np.repeat(np.clip(np.rint(wide_base), 0, 255)[..., None].astype(np.uint8), 3, axis=2)
        self.assertIsNone(detect_vertical_streaks(wide_clean))

        wide_streaked = wide_clean.astype(np.int16)
        wide_streaked[:, 118:124, :] -= 30  # 6px-wide vertical bar (> kw=9 half-width, caught by kw=21)
        wide_streaked_u8 = np.clip(wide_streaked, 0, 255).astype(np.uint8)
        wide_det = detect_vertical_streaks(wide_streaked_u8)
        self.assertIsNotNone(wide_det)
        self.assertEqual(wide_det['mode'], 'aperiodic')
        self.assertEqual(wide_det['kernel_width'], 21)
        self.assertIn(120, wide_det['streak_columns'])

        wide_out, wide_rep = prepare_vertical_streaks(wide_streaked_u8)
        self.assertIsNotNone(wide_out)
        self.assertEqual(wide_rep['policy'], 'vertical-streak-aperiodic-v1')
        before_bar = np.mean(np.abs(wide_streaked_u8[:, 118:124].astype(np.float32) - wide_clean[:, 118:124].astype(np.float32)))
        after_bar = np.mean(np.abs(wide_out[:, 118:124].astype(np.float32) - wide_clean[:, 118:124].astype(np.float32)))
        self.assertLess(after_bar, 0.45 * before_bar)

    def test_periodic_vertical_streaks_phase_coherence_and_tilt_gate(self):
        rng = np.random.default_rng(1234)
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)

        # Tilted diagonal sine texture (~12.3 deg, matching policy_a1 sharp hair) must be rejected.
        diag = np.clip(
            135.0 + 44.0 * np.sin(0.55 * xx + 0.12 * yy) + rng.normal(0.0, 10.0, (256, 256)),
            0, 255,
        ).astype(np.uint8)
        self.assertIsNone(detect_vertical_streaks(np.stack([diag] * 3, axis=-1)))

        # Row-incoherent random-phase vertical sine wave must be rejected.
        phase = rng.uniform(0.0, 2.0 * np.pi, (256, 1)).astype(np.float32)
        incoh = np.clip(
            128.0 + 30.0 * np.sin(2.0 * np.pi * xx / 10.6 + phase) + rng.normal(0.0, 5.0, (256, 256)),
            0, 255,
        ).astype(np.uint8)
        self.assertIsNone(detect_vertical_streaks(np.stack([incoh] * 3, axis=-1)))

        # Slightly tilted (2.5 deg) T=10.6 px periodic vertical streaks must still be detected.
        rad = np.deg2rad(2.5)
        k = 2.0 * np.pi / 10.6
        tilted = np.clip(
            128.0 + 28.0 * np.sin(k * (xx * np.cos(rad) + yy * np.sin(rad))) + rng.normal(0.0, 5.0, (256, 256)),
            0, 255,
        ).astype(np.uint8)
        det = detect_vertical_streaks(np.stack([tilted] * 3, axis=-1))
        self.assertIsNotNone(det)
        self.assertEqual(det['mode'], 'periodic')
        self.assertGreaterEqual(det['vertical_phase_coherence'], 0.90)
        self.assertLessEqual(det['estimated_tilt_deg'], 3.5)

        # Tall frame (row_step > 1, 1080x256) with 2.0 deg tilt must stay alias-free and detected.
        yy_t, xx_t = np.mgrid[0:1080, 0:256].astype(np.float32)
        rad_t = np.deg2rad(2.0)
        tall = np.clip(
            128.0 + 28.0 * np.sin(k * (xx_t * np.cos(rad_t) + yy_t * np.sin(rad_t))) + rng.normal(0.0, 5.0, (1080, 256)),
            0, 255,
        ).astype(np.uint8)
        det_tall = detect_vertical_streaks(np.stack([tall] * 3, axis=-1))
        self.assertIsNotNone(det_tall)
        self.assertEqual(det_tall['mode'], 'periodic')
        self.assertLessEqual(det_tall['estimated_tilt_deg'], 3.0)

        # Tall frame (row_step > 1, 1080x256) with 12.3 deg diagonal texture must stay rejected (no stride aliasing).
        tall_diag = np.clip(
            135.0 + 44.0 * np.sin(0.55 * xx_t + 0.12 * yy_t) + rng.normal(0.0, 8.0, (1080, 256)),
            0, 255,
        ).astype(np.uint8)
        self.assertIsNone(detect_vertical_streaks(np.stack([tall_diag] * 3, axis=-1)))

    def test_vertical_streak_reports_always_include_spacing_native_pixels(self):
        y, x = np.indices((192, 192))
        base = 132.0 + 18.0 * np.sin(y / 24.0) + 12.0 * np.cos(x / 32.0)

        # Periodic vertical streaks -> spacing_native_pixels is a finite positive float.
        periodic = np.repeat(
            np.clip(np.rint(base + 24.0 * np.sin(2.0 * np.pi * x / 5.5)), 0, 255)[..., None].astype(np.uint8),
            3,
            axis=2,
        )
        p_det = detect_vertical_streaks(periodic)
        self.assertIsNotNone(p_det)
        self.assertEqual(p_det['mode'], 'periodic')
        self.assertIn('spacing_native_pixels', p_det)
        self.assertIsInstance(p_det['spacing_native_pixels'], float)
        _, p_rep = prepare_vertical_streaks(periodic)
        self.assertIsNotNone(p_rep)
        self.assertIn('spacing_native_pixels', p_rep)
        self.assertIsInstance(p_rep['spacing_native_pixels'], float)

        # Aperiodic vertical streaks -> spacing_native_pixels key present with value None.
        aperiodic = np.repeat(np.clip(np.rint(base), 0, 255)[..., None].astype(np.uint8), 3, axis=2).astype(np.int16)
        for col, delta in ((64, -34), (96, 32), (97, 32), (134, -28)):
            aperiodic[:, col, :] += delta
        aperiodic_u8 = np.clip(aperiodic, 0, 255).astype(np.uint8)
        a_det = detect_vertical_streaks(aperiodic_u8)
        self.assertIsNotNone(a_det)
        self.assertEqual(a_det['mode'], 'aperiodic')
        self.assertIn('spacing_native_pixels', a_det)
        self.assertIsNone(a_det['spacing_native_pixels'])
        _, a_rep = prepare_vertical_streaks(aperiodic_u8)
        self.assertIsNotNone(a_rep)
        self.assertEqual(a_rep['policy'], 'vertical-streak-aperiodic-v1')
        self.assertIn('spacing_native_pixels', a_rep)
        self.assertIsNone(a_rep['spacing_native_pixels'])
