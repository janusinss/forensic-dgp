"""Stage binding and preservation tests. Fixtures are not quality evidence."""
import asyncio
import base64
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from implementation import completion_api as api


class CompletionAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store_patch = patch.object(api, 'STORE', Path(self.temp.name))
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        api.ADMISSIONS.clear(); api.SESSIONS.clear()
        yy, xx = np.mgrid[:256,:256]
        self.rgb = np.stack((xx,yy,(xx+yy)//2),axis=2).astype(np.uint8)
        self.raw = api.png(self.rgb)
        _, _, _, geometry = api.restoration.prepare_crop(self.rgb)
        self.metadata = {'model': 'v3', 'selection': 'preconditioned_v34_codeformer',
                         'uploaded_bytes_sha256': api.sha(self.raw), 'result_file_sha256': api.sha(self.raw),
                         'restoration_applied': False, 'geometry': geometry}
        self.response = {'metadata': self.metadata, 'original_input': api.restoration.url(self.raw),
                         'prepared_input': api.restoration.url(self.raw), 'result': api.restoration.url(self.raw)}

    def prepare(self):
        api.admit_restoration(api.canonical(self.response))
        return api.prepare(self.raw, self.raw, api.canonical(self.metadata))['session_id']

    def test_completion_status_reports_r2_even_when_assets_are_missing(self):
        from fastapi import FastAPI
        from implementation import completion_assets
        app = FastAPI()
        api.register(app)
        endpoint = next(route.endpoint for route in app.routes
                        if getattr(route, 'path', '') == '/face/completion/status')
        with patch.object(completion_assets, 'verify_assets',
                          side_effect=completion_assets.CompletionAssetError('missing R2')):
            response = endpoint()
        self.assertEqual(response['model'], 'completion_r2')
        self.assertFalse(response['available'])
        self.assertIn('missing R2', response['error'])
        self.assertFalse(response['model_qualified'])

    def prepared_padding_fixture(self, height=620, width=503):
        from implementation.preparation import build_preview
        yy, xx = np.mgrid[:height, :width]
        native = np.stack(((xx % 2) * 255, (yy % 2) * 255,
                           ((xx + yy) % 3) * 127), axis=2).astype(np.uint8)
        uploaded = api.png(native)
        _, payloads = build_preview(uploaded, api.png(np.zeros((height, width), np.uint8)),
                                    api.png(np.full((height, width), 255, np.uint8)), 3)
        original, observed, _, geometry = api.restoration.prepare_crop(native)
        selected = api.read_png(payloads['prepared-derived-256.png'], 'RGB')
        self.assertTrue(np.any(selected[~observed] != original[~observed]),
                        'Fixture must exercise the bilinear fringe outside nearest support.')
        result = selected.copy()
        result[128, 128] = (7, 11, 13)
        metadata = {**self.metadata, 'uploaded_bytes_sha256': api.sha(uploaded),
                    'restoration_applied': True, 'preparation_applied': True, 'geometry': geometry}
        return uploaded, api.png(original), api.png(selected), result, observed, metadata

    def admit_prepared_padding_fixture(self, original, selected, result, metadata):
        result_png = api.png(result)
        metadata['result_file_sha256'] = api.sha(result_png)
        response = {'metadata': metadata, 'original_input': api.restoration.url(original),
                    'prepared_input': api.restoration.url(selected), 'result': api.restoration.url(result_png)}
        api.admit_restoration(api.canonical(response))
        return result_png

    def test_manual_preparation_fringe_is_valid_for_completion_review(self):
        for height, width in ((620, 503), (503, 620)):
            with self.subTest(height=height, width=width):
                uploaded, original, selected, result, _, metadata = self.prepared_padding_fixture(height, width)
                result_png = self.admit_prepared_padding_fixture(original, selected, result, metadata)
                with patch.object(api, 'run_worker') as worker:
                    response = api.prepare(uploaded, result_png, api.canonical(metadata))
                worker.assert_not_called()
                record = api.session(response['session_id'])
                self.assertEqual((record['path'] / 'input.png').read_bytes(), result_png)
                self.assertEqual((record['path'] / 'selected-input-256.png').read_bytes(), selected)

    def test_restoration_padding_drift_still_rejected_after_admission(self):
        uploaded, original, selected, result, observed, metadata = self.prepared_padding_fixture()
        y, x = np.argwhere(~observed)[0]
        result[y, x, 0] ^= 1
        result_png = self.admit_prepared_padding_fixture(original, selected, result, metadata)
        with self.assertRaisesRegex(ValueError, 'Restoration padding changed'):
            api.prepare(uploaded, result_png, api.canonical(metadata))

    def test_changed_retained_selected_input_is_rejected(self):
        uploaded, original, selected, result, _, metadata = self.prepared_padding_fixture()
        result_png = self.admit_prepared_padding_fixture(original, selected, result, metadata)
        record = api.ADMISSIONS[api.metadata_key(metadata)]
        (record['path'] / 'selected-input-256.png').write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'Retained restoration evidence changed'):
            api.prepare(uploaded, result_png, api.canonical(metadata))


    def test_client_asserted_restoration_is_not_admitted(self):
        with self.assertRaisesRegex(ValueError, 'not produced'):
            api.prepare(self.raw,self.raw,api.canonical(self.metadata))

    def test_changed_original_or_result_refused(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'changed'):
            api.prepare(self.raw+b'x',self.raw,api.canonical(self.metadata))
        altered = self.rgb.copy(); altered[128,128] = 0
        with self.assertRaisesRegex(ValueError, 'changed'):
            api.prepare(self.raw,api.png(altered),api.canonical(self.metadata))

    def test_browser_integer_float_encoding_preserves_exact_numeric_binding(self):
        self.metadata['numeric_example'] = {'whole':1.0,'zero':0.0,'fraction':0.125,'flag':True}
        self.prepare()
        browser = copy.deepcopy(self.metadata)
        browser['numeric_example'].update(whole=1,zero=0)
        response = api.prepare(self.raw,self.raw,api.canonical(browser))
        self.assertIn('session_id',response)
        browser['numeric_example']['fraction'] = 0.126
        with self.assertRaisesRegex(ValueError,'not produced'):
            api.prepare(self.raw,self.raw,api.canonical(browser))
        self.assertNotEqual(api.metadata_key({'flag':True}),api.metadata_key({'flag':1}))

    def test_review_rejects_nonbinary_and_insufficient_mask(self):
        ident = self.prepare()
        with self.assertRaisesRegex(ValueError, 'black and white'):
            api.review(ident,api.png(np.full((256,256),127,np.uint8)))
        with self.assertRaisesRegex(ValueError, 'Too little'):
            api.review(ident,api.png(np.full((256,256),255,np.uint8)))

    def test_input_evidence_drift_refused(self):
        ident = self.prepare()
        (api.SESSIONS[ident]['path']/'input.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            api.session(ident)

    def test_confirmation_and_changed_mask_block_worker(self):
        ident = self.prepare()
        mask = api.png(np.zeros((256,256),np.uint8))
        approved = api.review(ident,mask)
        changed = np.zeros((256,256),np.uint8); changed[190,128] = 255
        with patch.object(api,'run_worker') as worker:
            with self.assertRaisesRegex(ValueError, 'Confirm'):
                api.generate(ident,mask,approved['review_id'],False,True)
            with self.assertRaisesRegex(ValueError, 'changed'):
                api.generate(ident,api.png(changed),approved['review_id'],True,True)
            worker.assert_not_called()

    def test_bad_session_id_rejected_without_path_access(self):
        for value in ('../outside', '0'*32, '', 'x'*32):
            with self.assertRaises(ValueError): api.session(value)

    def test_passive_middleware_preserves_every_response_message(self):
        self.prepare()
        messages = [{'type':'http.response.start','status':200,'headers':[(b'content-type',b'application/json')]},
                    {'type':'http.response.body','body':api.canonical(self.response)}]
        seen=[]
        async def source(scope,receive,send):
            for message in messages: await send(message)
        async def send(message): seen.append(copy.deepcopy(message))
        async def receive(): return {'type':'http.request','body':b''}
        asyncio.run(api.RestorationReceiptMiddleware(source)({'type':'http','path':'/face/restoration/restore','method':'POST'},receive,send))
        self.assertEqual(messages,seen)

    def test_receipt_failure_does_not_modify_restoration_response(self):
        messages=[{'type':'http.response.start','status':200,'headers':[]},
                  {'type':'http.response.body','body':b'not-json'}]
        seen=[]
        async def source(scope,receive,send):
            for message in messages: await send(message)
        async def send(message): seen.append(copy.deepcopy(message))
        async def receive(): return {'type':'http.request','body':b''}
        asyncio.run(api.RestorationReceiptMiddleware(source)({'type':'http','path':'/face/restoration/restore','method':'POST'},receive,send))
        self.assertEqual(messages,seen)
        self.assertTrue(api.STATE.get('admission_error'))

    def test_large_response_delivery_preserves_headers_content_and_final_boundary(self):
        body = bytes(range(256))*8500
        start = {'type':'http.response.start','status':200,'headers':[(b'content-length',str(len(body)).encode())]}
        messages=[start,{'type':'http.response.body','body':body}]
        seen=[]
        async def source(scope,receive,send):
            for message in messages: await send(message)
        async def send(message): seen.append(copy.deepcopy(message))
        async def receive(): return {'type':'http.request','body':b''}
        asyncio.run(api.BoundedResponseMiddleware(source)({'type':'http'},receive,send))
        self.assertEqual(seen[0],start)
        self.assertEqual(b''.join(m['body'] for m in seen[1:]),body)
        self.assertTrue(all(len(m['body'])<=65536 for m in seen[1:]))
        self.assertTrue(all(m['more_body'] for m in seen[1:-1]))
        self.assertFalse(seen[-1]['more_body'])

    def test_empty_result_bundle_is_replayable_and_source_preserved(self):
        ident = self.prepare()
        mask = api.png(np.zeros((256,256),np.uint8))
        approved = api.review(ident,mask)
        out = Path(self.temp.name)/'fake-output';out.mkdir()
        raw = self.rgb.astype(np.float32)/np.float32(255)
        (out/'completion.png').write_bytes(self.raw)
        np.save(out/'raw.npy',raw,allow_pickle=False)
        np.savez_compressed(out/'stages.npz',input_rgb=self.rgb,removal_mask=np.zeros((256,256),np.uint8),completed_rgb=raw,output_rgb=self.rgb)
        result={key:str(out/name) for key,name in [('png_path','completion.png'),('raw_path','raw.npy'),('stages_path','stages.npz')]}
        from implementation.completion_runtime import model_contract
        result['metadata']={**model_contract(),'neural_calls':0,'output_pins':{},
                            'source_pins':{'input':{'sha256':api.sha(self.raw)},'mask':{'sha256':api.sha(mask)}}}
        (out/'receipt.json').write_bytes(api.canonical(result['metadata']))
        with patch.object(api,'run_worker',return_value=(out,result,{'seconds':.01,'active_owned_processes':0})):
            response=api.generate(ident,mask,approved['review_id'],True,True)
        self.assertEqual(response['neural_calls'],0)
        self.assertEqual(response['metadata']['model_id'], 'completion_r2')
        self.assertEqual(response['metadata']['weights_sha256'],
                         'ed9f92baf06a73090343ad00cdc23b8493c9dde738a90cde9bdb650e69fee07c')
        self.assertEqual(response['metadata']['outside_reviewed_support_exact_to'],'restoration-result.png')
        with zipfile.ZipFile(out/'evidence.zip') as archive:
            manifest=json.loads(archive.read('manifest.json'))['sha256']
            for name,digest in manifest.items(): self.assertEqual(api.sha(archive.read(name)),digest)
            self.assertEqual(archive.read('restoration-result.png'),archive.read('completion-result.png'))
            self.assertIn(b'R2', archive.read('README.txt'))
            self.assertNotIn(b'R1 changes', archive.read('README.txt'))
        self.assertIsNone(api.SESSIONS[ident]['review'])

    def test_full_background_prepare_propose_review_generate_and_tamper_rejection(self):
        """Step 5 admits server-pinned full_background_result, preserves outside-mask pixels bit-exact, rejects 1-byte tamper, and returns JSON 500 on unexpected errors."""
        from fastapi import HTTPException
        from implementation.completion_runtime import model_contract

        self.assertEqual(api.MAX_RECEIPT, 128 * 1024**2)

        uploaded, original, selected, iso_arr, observed, metadata = self.prepared_padding_fixture()
        full_bg_arr = iso_arr.copy()
        full_bg_arr[observed] = np.clip(full_bg_arr[observed].astype(np.int16) + 17, 0, 255).astype(np.uint8)
        iso_png = api.png(iso_arr)
        full_bg_png = api.png(full_bg_arr)
        self.assertNotEqual(api.sha(iso_png), api.sha(full_bg_png))

        metadata['result_file_sha256'] = api.sha(iso_png)
        response = {
            'metadata': metadata,
            'original_input': api.restoration.url(original),
            'prepared_input': api.restoration.url(selected),
            'result': api.restoration.url(iso_png),
            'full_background_result': api.restoration.url(full_bg_png),
        }
        api.admit_restoration(api.canonical(response))

        # 1-byte tampered PNG must be rejected.
        tampered = bytearray(full_bg_png)
        tampered[-1] ^= 0x01
        with self.assertRaisesRegex(ValueError, 'original or restoration result changed'):
            api.prepare(uploaded, bytes(tampered), api.canonical(metadata))

        # Admitted full_background_result (sha == context_pin) succeeds through prepare -> propose -> review -> generate.
        prep = api.prepare(uploaded, full_bg_png, api.canonical(metadata))
        sid = prep['session_id']
        self.assertEqual(prep['input_png'], api.restoration.url(full_bg_png))
        self.assertEqual(api.SESSIONS[sid]['input_source_name'], 'restoration-full-bg.png')

        mask_arr = np.zeros((256, 256), dtype=np.uint8)
        ys, xs = np.where(observed)
        y0, y1 = int(ys.min()) + 20, int(ys.min()) + 60
        x0, x1 = int(xs.min()) + 20, int(xs.min()) + 60
        mask_arr[y0:y1, x0:x1] = 255
        mask_png = api.png(mask_arr)

        with patch('implementation.automatic_covering._load_onnx_sessions', return_value=object()), \
             patch('implementation.covering_detector.predict_in_process_v2', return_value=np.zeros((256, 256), dtype=np.float32)), \
             patch('implementation.automatic_covering.detect_face_covering', return_value=(mask_arr, {'covered': True})):
            proposed = api.propose(sid)
        self.assertEqual(proposed['metadata']['proposed_mask_pixels'], int((mask_arr > 0).sum()))

        reviewed = api.review(sid, mask_png, proposed['proposal_id'])
        out_dir = Path(self.temp.name) / 'full-bg-gen-out'
        out_dir.mkdir()
        out_arr = full_bg_arr.copy()
        out_arr[mask_arr > 0] = (145, 118, 102)
        out_f = out_arr.astype(np.float32) / np.float32(255.0)
        out_rep = np.rint(out_f * np.float32(255.0)).clip(0, 255).astype(np.uint8)
        out_rep[mask_arr == 0] = full_bg_arr[mask_arr == 0]
        out_png = api.png(out_rep)
        (out_dir / 'completion.png').write_bytes(out_png)
        np.save(out_dir / 'raw.npy', out_f, allow_pickle=False)
        np.savez_compressed(
            out_dir / 'stages.npz',
            input_rgb=full_bg_arr,
            removal_mask=(mask_arr // 255).astype(np.uint8),
            completed_rgb=out_f,
            output_rgb=out_rep,
        )
        comp_meta = {
            **model_contract(),
            'neural_calls': 1,
            'output_pins': {},
            'source_pins': {
                'input': {'sha256': api.sha(full_bg_png)},
                'mask': {'sha256': api.sha(mask_png)},
            },
        }
        comp_res = {
            'png_path': str(out_dir / 'completion.png'),
            'raw_path': str(out_dir / 'raw.npy'),
            'stages_path': str(out_dir / 'stages.npz'),
            'metadata': comp_meta,
        }
        (out_dir / 'receipt.json').write_bytes(api.canonical(comp_meta))
        with patch.object(api, 'run_worker', return_value=(out_dir, comp_res, {'seconds': 0.03, 'active_owned_processes': 0})):
            generated = api.generate(sid, mask_png, reviewed['review_id'], True, True, proposed['proposal_id'])

        final_rgb = api.read_png(base64.b64decode(generated['result_png'].split(',', 1)[1]), 'RGB')
        outside_mask_changed_bytes = int(np.count_nonzero(final_rgb[mask_arr == 0] != full_bg_arr[mask_arr == 0]))
        self.assertEqual(outside_mask_changed_bytes, 0)
        self.assertEqual(generated['metadata']['outside_reviewed_support_exact_to'], 'restoration-full-bg.png')

        # Unhandled unexpected exception in api.invoke() raises JSON HTTP 500.
        def _unexpected():
            raise KeyError('unexpected_key')

        with self.assertRaises(HTTPException) as exc_ctx:
            api.invoke(_unexpected)
        self.assertEqual(exc_ctx.exception.status_code, 500)
        self.assertIn('unexpected processing error', exc_ctx.exception.detail.lower())

    def _test_images_dir(self):
        here = Path(__file__).resolve()
        for parent in (here.parents[1], here.parents[2], *here.parents[3:]):
            candidate = parent / 'test_images'
            if candidate.is_dir():
                return candidate
        raise unittest.SkipTest('test_images fixture directory is not present in this checkout')

    def _load_prepared_test_image(self, filename):
        path = self._test_images_dir() / filename
        with Image.open(path) as img:
            native = np.array(img.convert('RGB'))
        rgb256, observed, _, _ = api.restoration.prepare_crop(native)
        return rgb256, observed

    def test_detect_face_covering_uncovered_test_images_return_zero_pixels(self):
        from implementation.automatic_covering import detect_face_covering
        zero_prob = np.zeros((256, 256), np.float32)
        zero_base = np.zeros((256, 256), np.uint8)
        root = self._test_images_dir()
        covered_benchmarks = {'synthetic_data_6.png', 'synthetic_data_10.png'}
        files = sorted(
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in ('.png', '.jpg') and p.name not in covered_benchmarks
        )
        self.assertGreaterEqual(len(files), 15)
        for path in files:
            with self.subTest(image=path.name):
                with Image.open(path) as img:
                    native = np.array(img.convert('RGB'))
                rgb256, observed, _, _ = api.restoration.prepare_crop(native)
                mask, meta = detect_face_covering(rgb256, zero_prob, zero_base, observed)
                self.assertEqual(mask.dtype, np.uint8)
                self.assertEqual(mask.shape, (256, 256))
                self.assertEqual(int((mask > 0).sum()), 0)
                self.assertEqual(meta['auto_detected_pixels'], 0)
                self.assertEqual(meta['families_triggered'], [])
                self.assertFalse(meta['visibility_trimmed'])

        review_zips = sorted((root / 'review files').glob('*.zip'))
        self.assertGreaterEqual(len(review_zips), 1)
        full_obs = np.ones((256, 256), bool)
        for zp in review_zips:
            with zipfile.ZipFile(zp) as archive:
                for member in ('result.png', 'original-256.png', 'prepared-256.png'):
                    if member not in archive.namelist():
                        continue
                    with self.subTest(archive=zp.name, member=member):
                        with Image.open(io.BytesIO(archive.read(member))) as img:
                            rgb256 = np.array(img.convert('RGB'))
                        mask, meta = detect_face_covering(rgb256, zero_prob, zero_base, full_obs)
                        self.assertEqual(int((mask > 0).sum()), 0)
                        self.assertEqual(meta['auto_detected_pixels'], 0)
                        self.assertEqual(meta['families_triggered'], [])

    def test_detect_face_covering_real_covered_benchmark_images(self):
        from implementation.automatic_covering import detect_face_covering
        from implementation.completion_runtime import visibility_check256
        zero_prob = np.zeros((256, 256), np.float32)
        zero_base = np.zeros((256, 256), np.uint8)

        syn6_rgb, syn6_obs = self._load_prepared_test_image('synthetic_data_6.png')
        mask6, meta6 = detect_face_covering(syn6_rgb, zero_prob, zero_base, syn6_obs)
        self.assertTrue(meta6['onnx_used'])
        self.assertIn('eyewear_or_glare', meta6['families_triggered'])
        self.assertIn('hand_or_object', meta6['families_triggered'])
        self.assertGreater(int((mask6[80:125, 55:200] > 0).sum()), 700)
        # Clear prescription lenses leave visible eyes unmasked while frames are selected
        self.assertGreaterEqual(int((mask6[94:108, 74:108] == 0).sum()), 200)
        self.assertGreaterEqual(int((mask6[94:108, 146:180] == 0).sum()), 200)
        self.assertGreater(int((mask6[150:245, 80:185] > 0).sum()), 2500)
        self.assertEqual(int((mask6[200:256, 0:78] > 0).sum()), 0)
        self.assertFalse(mask6[~syn6_obs].any())
        self.assertFalse(visibility_check256(np.where(syn6_obs, mask6, 255))['rejected'])

        # Even if the raw covering_detector proposes pixels on the bottom-left orange collar,
        # BiSeNet exterior suppression zeroes them out.
        collar_base = np.zeros((256, 256), np.uint8)
        collar_base[205:240, 25:75] = 255
        mask6_collar, _ = detect_face_covering(syn6_rgb, zero_prob, collar_base, syn6_obs)
        self.assertEqual(int((mask6_collar[200:256, 0:78] > 0).sum()), 0)

        syn10_rgb, syn10_obs = self._load_prepared_test_image('synthetic_data_10.png')
        mask10, meta10 = detect_face_covering(syn10_rgb, zero_prob, zero_base, syn10_obs)
        self.assertTrue(meta10['onnx_used'])
        self.assertIn('eyewear_or_glare', meta10['families_triggered'])
        self.assertGreater(int((mask10[84:130, 56:200] > 0).sum()), 1200)
        self.assertFalse(mask10[~syn10_obs].any())
        self.assertFalse(visibility_check256(np.where(syn10_obs, mask10, 255))['rejected'])

    def test_detect_face_covering_rejects_invalid_inputs(self):
        from implementation.automatic_covering import detect_face_covering
        rgb = np.full((256, 256, 3), 128, np.uint8)
        prob = np.zeros((256, 256), np.float32)
        base = np.zeros((256, 256), np.uint8)
        obs = np.ones((256, 256), bool)

        for bad_prob in (
            np.full((256, 256), -0.01, np.float32),
            np.full((256, 256), 1.01, np.float32),
            np.full((256, 256), np.nan, np.float32),
            np.full((256, 256), np.inf, np.float32),
            np.full((256, 256), -np.inf, np.float32),
            np.zeros((255, 256), np.float32),
        ):
            with self.assertRaises(ValueError):
                detect_face_covering(rgb, bad_prob, base, obs)

        mixed_base = np.zeros((256, 256), np.uint8)
        mixed_base[10, 10] = 1
        mixed_base[10, 11] = 255
        for bad_base in (
            np.zeros((256, 256), np.float32),
            np.full((256, 256), np.nan, np.float32),
            np.full((256, 256), 2, np.uint8),
            mixed_base,
            np.zeros((255, 256), np.uint8),
        ):
            with self.assertRaises(ValueError):
                detect_face_covering(rgb, prob, bad_base, obs)

        with self.assertRaises(ValueError):
            detect_face_covering(rgb.astype(np.float32), prob, base, obs)
        with self.assertRaises(ValueError):
            detect_face_covering(rgb, prob, base, obs.astype(np.uint8))

    def test_onnx_asset_verification_and_fallback_safety(self):
        import builtins
        import hashlib
        import stat
        import types
        from implementation import automatic_covering as ac

        sample_dir = Path(self.temp.name) / 'onnx_check'
        sample_dir.mkdir()
        payload = b'onnx-fixture-bytes-for-hash-check'
        good_file = sample_dir / 'fixture.onnx'
        good_file.write_bytes(payload)
        good_sha = hashlib.sha256(payload).hexdigest()

        self.assertTrue(ac._verify_onnx_file(good_file, len(payload), good_sha))
        self.assertFalse(ac._verify_onnx_file(good_file, len(payload) + 1, good_sha))
        self.assertFalse(ac._verify_onnx_file(good_file, len(payload), '0' * 64))

        fake_symlink = types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o644, st_file_attributes=0)
        with patch.object(Path, 'lstat', return_value=fake_symlink):
            self.assertFalse(ac._verify_onnx_file(good_file, len(payload), good_sha))
        fake_reparse = types.SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_file_attributes=1024)
        with patch.object(Path, 'lstat', return_value=fake_reparse):
            self.assertFalse(ac._verify_onnx_file(good_file, len(payload), good_sha))

        saved_cache = dict(ac._ONNX_CACHE)
        base_rgb, observed = self._load_prepared_test_image('face 1 - default.jpg')
        masked = base_rgb.copy()
        masked[135:210, 80:176] = (140, 195, 225)
        zero_prob = np.zeros((256, 256), np.float32)
        zero_base = np.zeros((256, 256), np.uint8)
        try:
            ac._ONNX_CACHE.clear()
            with patch.object(ac, 'data_path', side_effect=ac.ManagedPathError('bad managed root')), \
                 patch.object(ac, '_verify_onnx_file', return_value=False):
                self.assertIsNone(ac._resolve_occlusion_model_dir())

            ac._ONNX_CACHE.clear()
            with patch.object(ac, '_resolve_occlusion_model_dir', return_value=None):
                mask, meta = ac.detect_face_covering(masked, zero_prob, zero_base, observed)
                self.assertFalse(meta['onnx_used'])
                self.assertIn('mask_or_scarf', meta['families_triggered'])
                self.assertGreater(int((mask > 0).sum()), 3000)

            real_import = builtins.__import__
            def failing_import(name, *args, **kwargs):
                if name == 'onnxruntime':
                    raise OSError('broken onnxruntime dll')
                return real_import(name, *args, **kwargs)

            ac._ONNX_CACHE.clear()
            with patch.object(ac, '_resolve_occlusion_model_dir', return_value=sample_dir), \
                 patch.object(builtins, '__import__', side_effect=failing_import):
                self.assertIsNone(ac._load_onnx_sessions())

            ac._ONNX_CACHE.clear()
            with patch.object(ac, '_resolve_occlusion_model_dir', return_value=sample_dir), \
                 patch('onnxruntime.InferenceSession', side_effect=RuntimeError('session init boom')):
                self.assertIsNone(ac._load_onnx_sessions())

            from onnxruntime.capi import onnxruntime_pybind11_state as ort_capi
            ac._ONNX_CACHE.clear()
            with patch.object(ac, '_resolve_occlusion_model_dir', return_value=sample_dir), \
                 patch('onnxruntime.InferenceSession', side_effect=ort_capi.NoSuchFile('ort pybind11 missing file')):
                self.assertIsNone(ac._load_onnx_sessions())

            class FakeIO:
                def __init__(self, name, shape):
                    self.name, self.shape = name, shape
            class BadRunSess:
                def __init__(self, mode):
                    self.mode = mode
                def get_inputs(self):
                    return [FakeIO('in', [1, 3, 256, 256])]
                def get_outputs(self):
                    return [FakeIO('out', [1, 19, 512, 512])]
                def run(self, *_args):
                    if self.mode == 'raise':
                        raise RuntimeError('inference failure')
                    if self.mode == 'ort_fail':
                        raise ort_capi.Fail('ort pybind11 inference failure')
                    return [np.full((1, 19, 512, 512), np.nan, np.float32)]

            ac._ONNX_CACHE.clear()
            ac._ONNX_CACHE['sessions'] = (BadRunSess('raise'), 'in', 'out', BadRunSess('raise'), 'in', False)
            mask_err, meta_err = ac.detect_face_covering(masked, zero_prob, zero_base, observed)
            self.assertFalse(meta_err['onnx_used'])
            self.assertIn('mask_or_scarf', meta_err['families_triggered'])

            ac._ONNX_CACHE.clear()
            ac._ONNX_CACHE['sessions'] = (BadRunSess('ort_fail'), 'in', 'out', BadRunSess('ort_fail'), 'in', False)
            mask_ort_err, meta_ort_err = ac.detect_face_covering(masked, zero_prob, zero_base, observed)
            self.assertFalse(meta_ort_err['onnx_used'])
            self.assertIn('mask_or_scarf', meta_ort_err['families_triggered'])

            nan_bise = BadRunSess('nan')
            x_ok = BadRunSess('nan')
            x_ok.run = lambda *_a: [np.ones((1, 256, 256, 1), np.float32)]
            ac._ONNX_CACHE['sessions'] = (nan_bise, 'in', 'out', x_ok, 'in', False)
            out_pair = ac._run_onnx_models(base_rgb)
            self.assertIsNotNone(out_pair)
            self.assertTrue(np.isfinite(out_pair[0]).all())
            self.assertTrue(np.isfinite(out_pair[1]).all())
        finally:
            ac._ONNX_CACHE.clear()
            ac._ONNX_CACHE.update(saved_cache)

    def test_detect_face_covering_detects_all_occlusion_families_and_neural_seeds(self):
        from implementation.automatic_covering import detect_face_covering
        base_rgb, observed = self._load_prepared_test_image('face 1 - default.jpg')
        zero_prob = np.zeros((256, 256), np.float32)
        zero_base = np.zeros((256, 256), np.uint8)

        # Surgical / cloth mask
        masked = base_rgb.copy()
        masked[135:210, 80:176] = (140, 195, 225)
        mask, meta = detect_face_covering(masked, zero_prob, zero_base, observed)
        self.assertIn('mask_or_scarf', meta['families_triggered'])
        self.assertGreater(int((mask[135:210, 80:176] > 0).sum()), 3000)
        self.assertFalse(mask[~observed].any())

        # Dark sunglasses
        sunglasses = base_rgb.copy()
        sunglasses[90:118, 70:116] = (15, 15, 15)
        sunglasses[90:118, 140:186] = (15, 15, 15)
        mask, meta = detect_face_covering(sunglasses, zero_prob, zero_base, observed)
        self.assertIn('eyewear_or_glare', meta['families_triggered'])
        self.assertGreater(int((mask[90:118, 70:116] > 0).sum()), 800)
        self.assertGreater(int((mask[90:118, 140:186] > 0).sum()), 800)

        # Specular lens glare
        glare = base_rgb.copy()
        glare[96:112, 85:105] = (250, 250, 250)
        mask, meta = detect_face_covering(glare, zero_prob, zero_base, observed)
        self.assertIn('eyewear_or_glare', meta['families_triggered'])
        self.assertGreater(int((mask[96:112, 85:105] > 0).sum()), 200)

        # Foreign non-skin object occluder
        foreign = base_rgb.copy()
        foreign[115:155, 110:150] = (40, 190, 55)
        mask, meta = detect_face_covering(foreign, zero_prob, zero_base, observed)
        self.assertIn('foreign_object', meta['families_triggered'])
        self.assertGreater(int((mask[115:155, 110:150] > 0).sum()), 1000)

        # Neural seed expansion (sub-0.5 probability seed growing into Lab-similar skin-toned patch)
        seeded_img = base_rgb.copy()
        seeded_img[125:175, 100:156] = (195, 150, 130)
        prob = np.zeros((256, 256), np.float32)
        prob[140:152, 118:138] = np.float32(0.35)
        mask, meta = detect_face_covering(seeded_img, prob, zero_base, observed)
        self.assertIn('neural_seed', meta['families_triggered'])
        self.assertGreater(meta['neural_seed_pixels'], 0)
        self.assertGreater(int((mask > 0).sum()), meta['neural_seed_pixels'])

    def test_detect_face_covering_clamps_overcoverage_to_pass_visibility_check(self):
        from implementation.automatic_covering import detect_face_covering
        from implementation.completion_runtime import visibility_check256
        base_rgb, observed = self._load_prepared_test_image('face 1 - default.jpg')
        giant_prob = np.full((256, 256), 0.9, np.float32)
        giant_base = np.where(observed, 255, 0).astype(np.uint8)
        mask, meta = detect_face_covering(base_rgb, giant_prob, giant_base, observed)
        self.assertFalse(mask[~observed].any())
        self.assertGreater(int((mask > 0).sum()), 0)
        # Over-coverage inside the face ROI must NOT be silently peeled away; it must flag as blocked.
        self.assertTrue(meta['over_coverage_blocked'])
        self.assertEqual(meta['coverage_tier'], 'blocked')
        self.assertGreaterEqual(meta['face_roi_occlusion_pct'], 65.0)
        vis = visibility_check256(np.where(observed, mask, 255), observed=observed, rgb=base_rgb)
        self.assertTrue(vis['rejected'])

    def _run_propose_review_generate(self, canvas_rgb, expected_neural_calls):
        from implementation.covering_detector import proposal_from_probability
        from implementation.completion_runtime import model_contract

        canvas_raw = api.png(canvas_rgb)
        native_png = api.png(canvas_rgb)
        prepared_rgb, observed, _, geometry = api.restoration.prepare_crop(canvas_rgb)
        self.assertTrue(np.array_equal(prepared_rgb, canvas_rgb))
        meta = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(native_png),
            'result_file_sha256': api.sha(canvas_raw),
            'restoration_applied': False,
            'geometry': geometry,
        }
        resp = {
            'metadata': meta,
            'original_input': api.restoration.url(canvas_raw),
            'prepared_input': api.restoration.url(canvas_raw),
            'result': api.restoration.url(canvas_raw),
        }
        api.admit_restoration(api.canonical(resp))
        ident = api.prepare(native_png, canvas_raw, api.canonical(meta))['session_id']

        det_out = Path(self.temp.name) / ('det-out-' + ident[:8])
        det_out.mkdir()
        prob = np.zeros((256, 256), np.float32)
        det_raw, det_prop, det_meta = proposal_from_probability(prob, observed)
        np.save(det_out / 'detector-probability.npy', prob, allow_pickle=False)
        (det_out / 'detector-raw-mask.png').write_bytes(api.png(det_raw))
        (det_out / 'detector-proposed-mask.png').write_bytes(api.png(det_prop))
        (det_out / 'receipt.json').write_bytes(api.canonical(det_meta))
        det_result = {
            'probability_path': str(det_out / 'detector-probability.npy'),
            'raw_mask_path': str(det_out / 'detector-raw-mask.png'),
            'proposed_mask_path': str(det_out / 'detector-proposed-mask.png'),
            'metadata': det_meta,
        }
        with patch.object(api, 'run_worker', return_value=(det_out, det_result, {'seconds': .01, 'active_owned_processes': 0})):
            proposal = api.propose(ident)

        prefix = 'data:image/png;base64,'
        self.assertTrue(proposal['proposal_png'].startswith(prefix))
        proposed_png_bytes = base64.b64decode(proposal['proposal_png'][len(prefix):])
        proposed_mask = api.read_png(proposed_png_bytes, 'L')
        reviewed = api.review(ident, proposed_png_bytes, proposal['proposal_id'])
        self.assertFalse(reviewed['visibility']['rejected'])

        comp_out = Path(self.temp.name) / ('comp-out-' + ident[:8])
        comp_out.mkdir()
        completed_rgb = canvas_rgb.copy()
        if proposed_mask.any():
            completed_rgb[proposed_mask > 0] = (180, 145, 130)
        comp_raw = completed_rgb.astype(np.float32) / np.float32(255)
        completed_rgb_replay = np.rint(comp_raw * np.float32(255)).clip(0, 255).astype(np.uint8)
        completed_rgb_replay[proposed_mask == 0] = canvas_rgb[proposed_mask == 0]
        comp_png_bytes = api.png(completed_rgb_replay)
        (comp_out / 'completion.png').write_bytes(comp_png_bytes)
        np.save(comp_out / 'raw.npy', comp_raw, allow_pickle=False)
        np.savez_compressed(
            comp_out / 'stages.npz',
            input_rgb=canvas_rgb,
            removal_mask=(proposed_mask // 255).astype(np.uint8),
            completed_rgb=comp_raw,
            output_rgb=completed_rgb_replay,
        )
        comp_result = {
            'png_path': str(comp_out / 'completion.png'),
            'raw_path': str(comp_out / 'raw.npy'),
            'stages_path': str(comp_out / 'stages.npz'),
            'metadata': {
                **model_contract(),
                'neural_calls': expected_neural_calls,
                'output_pins': {},
                'source_pins': {
                    'input': {'sha256': api.sha(canvas_raw)},
                    'mask': {'sha256': api.sha(proposed_png_bytes)},
                },
            },
        }
        (comp_out / 'receipt.json').write_bytes(api.canonical(comp_result['metadata']))

        with patch.object(api, 'run_worker', return_value=(comp_out, comp_result, {'seconds': .02, 'active_owned_processes': 0})):
            generated = api.generate(ident, proposed_png_bytes, reviewed['review_id'], True, True, proposal['proposal_id'])
        return proposal, generated

    def test_propose_review_generate_end_to_end_returns_output_diagnostics(self):
        base_rgb, _ = self._load_prepared_test_image('face 1 - default.jpg')
        masked_rgb = base_rgb.copy()
        masked_rgb[140:205, 86:170] = (135, 195, 225)
        proposal, generated = self._run_propose_review_generate(masked_rgb, expected_neural_calls=1)

        self.assertIn('auto_covering', proposal['metadata'])
        self.assertIn('mask_or_scarf', proposal['metadata']['auto_covering']['families_triggered'])
        self.assertFalse(proposal['metadata']['proposal_empty'])
        self.assertGreater(proposal['metadata']['proposed_mask_pixels'], 0)
        self.assertEqual(generated['neural_calls'], 1)
        self.assertEqual(generated['metadata']['source'], 'automatic_reviewed')
        diag = generated['metadata']['output_diagnostics']
        self.assertEqual(set(diag), {'before', 'after'})
        for phase in ('before', 'after'):
            self.assertEqual(set(diag[phase]), {'blur_variance', 'noise_sigma_255'})
            self.assertTrue(math.isfinite(diag[phase]['blur_variance']))
            self.assertTrue(math.isfinite(diag[phase]['noise_sigma_255']))

    def test_propose_review_generate_empty_mask_runs_zero_neural_calls(self):
        clean_rgb, _ = self._load_prepared_test_image('face 1 - default.jpg')
        proposal, generated = self._run_propose_review_generate(clean_rgb, expected_neural_calls=0)

        self.assertTrue(proposal['metadata']['proposal_empty'])
        self.assertEqual(proposal['metadata']['proposed_mask_pixels'], 0)
        self.assertEqual(proposal['metadata']['auto_covering']['auto_detected_pixels'], 0)
        self.assertEqual(generated['neural_calls'], 0)
        self.assertEqual(generated['metadata']['source'], 'automatic_reviewed')
        diag = generated['metadata']['output_diagnostics']
        self.assertEqual(set(diag), {'before', 'after'})
        self.assertEqual(diag['before'], diag['after'])

    def test_propose_precheck_and_evidence_zip_includes_auto_proposed_mask(self):
        base_rgb, _ = self._load_prepared_test_image('face 1 - default.jpg')
        masked_rgb = base_rgb.copy()
        masked_rgb[140:205, 86:170] = (135, 195, 225)
        proposal, generated = self._run_propose_review_generate(masked_rgb, expected_neural_calls=1)
        self.assertIsInstance(generated['metadata'].get('auto_covering'), dict)
        self.assertGreater(generated['metadata']['auto_covering']['auto_detected_pixels'], 0)
        bundle_prefix = 'data:application/zip;base64,'
        self.assertTrue(generated['bundle'].startswith(bundle_prefix))
        bundle_bytes = base64.b64decode(generated['bundle'][len(bundle_prefix):])
        with zipfile.ZipFile(io.BytesIO(bundle_bytes)) as archive:
            names = set(archive.namelist())
            self.assertIn('proposal/auto-proposed-mask.png', names)
            self.assertIn('proposal/detector-proposed-mask.png', names)
            manifest = json.loads(archive.read('manifest.json'))['sha256']
            self.assertEqual(api.sha(archive.read('proposal/auto-proposed-mask.png')),
                             manifest['proposal/auto-proposed-mask.png'])
            combined = json.loads(archive.read('combined-workflow.json'))
            self.assertEqual(combined['auto_covering'], proposal['metadata']['auto_covering'])

        # Tiny observed sliver must refuse inside propose() before spawning detector worker.
        sliver = np.full((256, 20, 3), 120, dtype=np.uint8)
        sliver_raw = api.png(sliver)
        orig256, _, _, geom = api.restoration.prepare_crop(sliver)
        orig256_raw = api.png(orig256)
        meta = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(sliver_raw),
            'result_file_sha256': api.sha(orig256_raw),
            'restoration_applied': False,
            'geometry': geom,
        }
        resp = {
            'metadata': meta,
            'original_input': api.restoration.url(orig256_raw),
            'prepared_input': api.restoration.url(orig256_raw),
            'result': api.restoration.url(orig256_raw),
        }
        api.admit_restoration(api.canonical(resp))
        sliver_sid = api.prepare(sliver_raw, orig256_raw, api.canonical(meta))['session_id']
        with patch.object(api, 'run_worker') as worker:
            with self.assertRaisesRegex(ValueError, 'Too little visible face'):
                api.propose(sliver_sid)
            worker.assert_not_called()

    def test_real_frozen_detector_zero_fp_on_review_zips_and_internet_controls(self):
        import torch
        from implementation.automatic_covering import detect_face_covering
        from implementation.covering_detector import load_frozen_detector, proposal_from_probability

        root = self._test_images_dir()
        review_zips = sorted((root / 'review files').glob('*.zip'))
        self.assertGreaterEqual(len(review_zips), 1)
        detector = load_frozen_detector()

        def run_real(rgb, obs):
            tensor = torch.from_numpy(rgb.astype(np.float32) / np.float32(255.0)).permute(2, 0, 1).unsqueeze(0)
            with torch.inference_mode():
                prob = detector(tensor).sigmoid()[0, 0].cpu().numpy().copy()
            _, prop, _ = proposal_from_probability(prob, obs)
            return detect_face_covering(rgb, prob, prop, obs)

        full_obs = np.ones((256, 256), dtype=bool)
        for zp in review_zips:
            with zipfile.ZipFile(zp) as archive:
                if 'result.png' not in archive.namelist():
                    continue
                with self.subTest(archive=zp.name):
                    with Image.open(io.BytesIO(archive.read('result.png'))) as img:
                        rgb256 = np.array(img.convert('RGB'))
                    mask, meta = run_real(rgb256, full_obs)
                    self.assertTrue(meta['onnx_used'])
                    self.assertEqual(int((mask > 0).sum()), 0)
                    self.assertEqual(meta['auto_detected_pixels'], 0)

        covering_dir = root / 'internet_samples' / 'covering'
        if covering_dir.is_dir():
            controls = sorted(covering_dir.glob('control_*.jpg'))
            self.assertGreaterEqual(len(controls), 4)
            control_crops = {
                'control_01_thick_white_beard.jpg': (0, 31, 960, 1388),
                'control_02_darkskin_beard.jpg': (0, 0, 441, 712),
                'control_03_heavy_stage_makeup.jpg': (0, 212, 845, 1091),
                'control_04_makeup_dark_shadow.jpg': (198, 140, 333, 388),
            }
            for path in controls:
                with self.subTest(control=path.name):
                    with Image.open(path) as img:
                        native = np.array(img.convert('RGB'))
                    crop = control_crops.get(path.name)
                    if crop is not None:
                        x, y, w, h = crop
                        native = native[y:y + h, x:x + w]
                    rgb256, obs, _, _ = api.restoration.prepare_crop(native)
                    mask, meta = run_real(rgb256, obs)
                    self.assertTrue(meta['onnx_used'])
                    self.assertEqual(int((mask > 0).sum()), 0)
                    self.assertEqual(meta['auto_detected_pixels'], 0)

            bearded_eyewear = {
                'eyewear_01_dark_opaque_beard.jpg': (220, 220, 412, 477),
                'eyewear_05_clear_prescription.jpg': (0, 0, 744, 1154),
                'eyewear_06_round_tinted.jpg': (0, 0, 960, 880),
            }
            for fn, (x, y, w, h) in bearded_eyewear.items():
                path = covering_dir / fn
                if not path.is_file():
                    continue
                with self.subTest(bearded_eyewear=fn):
                    with Image.open(path) as img:
                        native = np.array(img.convert('RGB'))[y:y + h, x:x + w]
                    rgb256, obs, _, _ = api.restoration.prepare_crop(native)
                    mask, meta = run_real(rgb256, obs)
                    self.assertIn('eyewear_or_glare', meta['families_triggered'])
                    self.assertGreater(int((mask[:145, :] > 0).sum()), 800)
                    self.assertEqual(int((mask[150:, :] > 0).sum()), 0)

    def test_propose_skips_cold_subprocess_when_onnx_ready_and_falls_back_when_unavailable(self):
        from implementation import automatic_covering as ac
        base_rgb, observed = self._load_prepared_test_image('face 1 - default.jpg')
        masked_rgb = base_rgb.copy()
        masked_rgb[140:205, 86:170] = (135, 195, 225)
        canvas_raw = api.png(masked_rgb)
        _, _, _, geometry = api.restoration.prepare_crop(masked_rgb)
        meta = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(canvas_raw),
            'result_file_sha256': api.sha(canvas_raw),
            'restoration_applied': False,
            'geometry': geometry,
        }
        resp = {
            'metadata': meta,
            'original_input': api.restoration.url(canvas_raw),
            'prepared_input': api.restoration.url(canvas_raw),
            'result': api.restoration.url(canvas_raw),
        }
        api.admit_restoration(api.canonical(resp))
        sid = api.prepare(canvas_raw, canvas_raw, api.canonical(meta))['session_id']

        # Fast in-process ONNX + ResUNetV2 path must NOT invoke run_worker('detector').
        from implementation import covering_detector as cd
        v2_prob = np.zeros((256, 256), dtype=np.float32)
        v2_prob[140:205, 86:170] = 0.90
        with patch.object(cd, 'predict_in_process_v2', return_value=v2_prob), \
             patch.object(api, 'run_worker', side_effect=AssertionError('subprocess must be skipped')) as worker:
            proposal_v2 = api.propose(sid)
            worker.assert_not_called()
        self.assertTrue(proposal_v2['metadata'].get('subprocess_skipped'))
        self.assertTrue(proposal_v2['metadata'].get('learned_v2_active'))
        self.assertEqual(proposal_v2['metadata'].get('detector_backend'), 'onnx_plus_resunet_v2_in_process')
        self.assertGreater(proposal_v2['metadata']['proposed_mask_pixels'], 1500)

        # Fast in-process ONNX-only path when ResUNetV2 is unavailable must NOT invoke run_worker('detector').
        with patch.object(cd, 'predict_in_process_v2', return_value=None), \
             patch.object(api, 'run_worker', side_effect=AssertionError('subprocess must be skipped')) as worker:
            proposal = api.propose(sid)
            worker.assert_not_called()
        self.assertTrue(proposal['metadata'].get('subprocess_skipped'))
        self.assertFalse(proposal['metadata'].get('learned_v2_active'))
        self.assertEqual(proposal['metadata'].get('detector_backend'), 'onnx_in_process_fast_path')
        self.assertGreater(proposal['metadata']['proposed_mask_pixels'], 1500)

        # When ONNX sessions are unavailable, propose() falls back cleanly to run_worker('detector').
        from implementation.covering_detector import proposal_from_probability
        det_out = Path(self.temp.name) / 'fallback-det-out'
        det_out.mkdir()
        prob = np.zeros((256, 256), np.float32)
        det_raw, det_prop, det_meta = proposal_from_probability(prob, observed)
        np.save(det_out / 'detector-probability.npy', prob, allow_pickle=False)
        (det_out / 'detector-raw-mask.png').write_bytes(api.png(det_raw))
        (det_out / 'detector-proposed-mask.png').write_bytes(api.png(det_prop))
        (det_out / 'receipt.json').write_bytes(api.canonical(det_meta))
        det_res = {
            'probability_path': str(det_out / 'detector-probability.npy'),
            'raw_mask_path': str(det_out / 'detector-raw-mask.png'),
            'proposed_mask_path': str(det_out / 'detector-proposed-mask.png'),
            'metadata': det_meta,
        }
        with patch.object(ac, '_load_onnx_sessions', return_value=None), \
             patch.object(api, 'run_worker', return_value=(det_out, det_res, {'seconds': .01, 'active_owned_processes': 0})) as worker:
            fb_prop = api.propose(sid)
            worker.assert_called_once()
        self.assertFalse(fb_prop['metadata']['auto_covering']['onnx_used'])

    def test_vnext_empirical_covering_fixes_and_quality_gate(self):
        import cv2
        from implementation import automatic_covering as ac

        root = self._test_images_dir()
        covering_dir = root / 'internet_samples' / 'covering'
        if not covering_dir.is_dir():
            self.skipTest('internet_samples/covering corpus not present')

        z_p = np.zeros((256, 256), np.float32)
        z_b = np.zeros((256, 256), np.uint8)
        crops = {
            'compound_05_cctv_mask_hood.jpg': (399, 163, 261, 292),
            'compound_04_cctv_black_mask.jpg': (163, 245, 438, 488),
            'mask_01_surgical_bw.jpg': (0, 0, 960, 960),
            'eyewear_06_round_tinted.jpg': (0, 0, 960, 880),
            'scarf_02_gray_balaclava.jpg': (0, 29, 960, 1171),
            'mask_02_white_n95_glasses.jpg': (143, 203, 704, 821),
        }

        def run_img(fn):
            with Image.open(covering_dir / fn) as im:
                nat = np.array(im.convert('RGB'))
            x, y, w, h = crops[fn]
            rgb, obs, _, _ = api.restoration.prepare_crop(nat[y:y + h, x:x + w])
            mask, meta = ac.detect_face_covering(rgb, z_p, z_b, obs)
            return rgb, obs, mask, meta

        # 1. compound_05: no longer 0% FN.
        _, _, m5, meta5 = run_img('compound_05_cctv_mask_hood.jpg')
        self.assertGreater(int((m5[116:235, :] > 0).sum()), 2000)
        self.assertIn('mask_or_scarf', meta5['families_triggered'])

        # 2. compound_04: detects lower black chin mask (clamped to chin_y+10, zero hoodie/forehead spill).
        _, _, m4, _ = run_img('compound_04_cctv_black_mask.jpg')
        m4_lower = int((m4[165:240, :] > 0).sum())
        self.assertGreaterEqual(m4_lower, 1200)
        self.assertLessEqual(m4_lower, 1700)
        self.assertEqual(int((m4[:120, :] > 0).sum()), 0)

        # 3. mask_01: visible open eye must NOT trigger eyewear_or_glare.
        _, _, m1, meta1 = run_img('mask_01_surgical_bw.jpg')
        self.assertNotIn('eyewear_or_glare', meta1['families_triggered'])
        self.assertGreater(int((m1[120:, :] > 0).sum()), 10000)

        # 4. eyewear_06: coherent 1-CC eyewear with zero forehead fin above y=55.
        _, _, m6, _ = run_img('eyewear_06_round_tinted.jpg')
        self.assertEqual(int((m6[:55, :] > 0).sum()), 0)
        n_cc6 = cv2.connectedComponentsWithStats((m6 > 0).astype(np.uint8), 8)[0] - 1
        self.assertEqual(n_cc6, 1)

        # 5. scarf_02: coherent single-component balaclava (eliminated 6-CC Swiss-cheese holes).
        _, _, ms2, _ = run_img('scarf_02_gray_balaclava.jpg')
        n_ccs2 = cv2.connectedComponentsWithStats((ms2 > 0).astype(np.uint8), 8)[0] - 1
        self.assertLessEqual(n_ccs2, 2)
        self.assertGreater(int((ms2 > 0).sum()), 8000)

        # 6. mask_02: ear-strap hair/bg wings slashed (< 5% hair/bg spill vs 18.7% in v0.3.3).
        rgb2, _, m2, _ = run_img('mask_02_white_n95_glasses.jpg')
        bprob2, _ = ac._run_onnx_models(rgb2)
        seg2 = bprob2.argmax(axis=0)
        hb_frac = float(((m2 > 0) & np.isin(seg2, (0, 17))).sum()) / float(max(1, int((m2 > 0).sum())))
        self.assertLess(hb_frac, 0.05)

        # 7. Zero-weight 5-factor post-completion quality gate & /generate integration.
        base_rgb, base_obs = self._load_prepared_test_image('face 1 - default.jpg')
        masked_rgb = base_rgb.copy()
        masked_rgb[140:205, 86:170] = (135, 195, 225)
        removal = np.zeros((256, 256), dtype=np.uint8)
        removal[140:205, 86:170] = 255
        q_good = ac.evaluate_completion_quality(masked_rgb, base_rgb, removal, base_obs)
        self.assertIsNotNone(q_good)
        self.assertGreaterEqual(q_good['score_0_100'], 70)
        self.assertEqual(set(q_good['factors']), {'occluder_clear', 'anatomy', 'symmetry', 'seam', 'texture'})
        self.assertIn(q_good['grade'], ('high', 'moderate', 'low'))
        self.assertIsNone(ac.evaluate_completion_quality(masked_rgb, base_rgb, np.zeros_like(removal), base_obs))
        with patch.object(ac, '_run_onnx_models', return_value=None):
            self.assertIsNone(ac.evaluate_completion_quality(masked_rgb, base_rgb, removal, base_obs))

        _, generated = self._run_propose_review_generate(masked_rgb, expected_neural_calls=1)
        cq = generated['metadata'].get('completion_quality')
        self.assertIsInstance(cq, dict)
        self.assertIn('score_0_100', cq)
        self.assertEqual(set(cq['factors']), {'occluder_clear', 'anatomy', 'symmetry', 'seam', 'texture'})

        # 8. Non-uint8 dtype rejected by evaluate_completion_quality, and cv2.error degrades cleanly in generate().
        self.assertIsNone(
            ac.evaluate_completion_quality(
                masked_rgb.astype(np.float32),
                base_rgb,
                removal,
                base_obs,
            )
        )
        self.assertIsNone(
            ac.evaluate_completion_quality(
                masked_rgb,
                base_rgb.astype(np.float32),
                removal,
                base_obs,
            )
        )
        with patch.object(ac, 'evaluate_completion_quality', side_effect=cv2.error('simulated opencv error')):
            _, gen_fallback = self._run_propose_review_generate(masked_rgb, expected_neural_calls=1)
        self.assertIsNone(gen_fallback['metadata'].get('completion_quality'))
        self.assertEqual(gen_fallback['neural_calls'], 1)


class Phase2CoveringOnnxTests(unittest.TestCase):
    def _test_images_dir(self):
        here = Path(__file__).resolve()
        for parent in (here.parents[1], here.parents[2], *here.parents[3:]):
            candidate = parent / 'test_images'
            if candidate.is_dir():
                return candidate
        raise unittest.SkipTest('test_images fixture directory is not present in this checkout')

    def test_phase2_qdq_ofiq_and_2d106det_active_nan_sha_and_ort_fallbacks(self):
        import builtins
        import stat
        import types
        from onnxruntime.capi import onnxruntime_pybind11_state as ort_capi
        from implementation import automatic_covering as ac

        root = self._test_images_dir()
        with Image.open(root / 'face 1 - default.jpg') as im:
            base_rgb, base_obs, _, _ = api.restoration.prepare_crop(np.array(im.convert('RGB')))

        saved_cache = dict(ac._ONNX_CACHE)
        try:
            # 1. Verify active staged Phase 2 models (BiSeNet-QDQ + OFIQ-QDQ + 2d106det) load and execute.
            ac._ONNX_CACHE.clear()
            model_dir = ac._resolve_occlusion_model_dir()
            self.assertIsNotNone(model_dir)
            self.assertEqual(ac._select_parser_file(model_dir).name, ac._BISENET_QDQ_FILENAME)
            occ_choice = ac._select_occlusion_file(model_dir)
            self.assertIsNotNone(occ_choice)
            self.assertEqual(occ_choice[0].name, ac._OFIQ_QDQ_FILENAME)
            self.assertEqual(occ_choice[1], 'ofiq')
            lms_path = ac._resolve_landmarks106_path()
            self.assertIsNotNone(lms_path)
            self.assertEqual(lms_path.name, ac._LMS106_FILENAME)

            sessions = ac._load_onnx_sessions()
            self.assertIsNotNone(sessions)
            self.assertEqual(len(sessions), 7)
            self.assertEqual(sessions[5], 'ofiq')
            self.assertEqual(sessions[6], 224)

            lms_entry = ac._load_landmarks106_session()
            self.assertIsNotNone(lms_entry)
            self.assertEqual(len(lms_entry), 3)

            bprob, px = ac._run_onnx_models(base_rgb)
            self.assertEqual(bprob.shape, (19, 256, 256))
            self.assertEqual(px.shape, (256, 256))
            self.assertTrue(np.isfinite(bprob).all())
            self.assertTrue(np.isfinite(px).all())
            self.assertGreaterEqual(float(px.min()), 0.0)
            self.assertLessEqual(float(px.max()), 1.0)

            pts106 = ac._run_landmarks_106(base_rgb)
            self.assertIsNotNone(pts106)
            self.assertEqual(pts106.shape, (106, 2))
            self.assertEqual(pts106.dtype, np.float32)
            self.assertTrue(np.isfinite(pts106).all())
            pts5 = ac.landmarks_5pt_from_106(pts106)
            self.assertIsNotNone(pts5)
            self.assertEqual(pts5.shape, (5, 2))
            self.assertEqual(pts5.dtype, np.float32)
            hull = ac.face_hull_from_106(pts106, dilate_px=6, forehead_lift=0.25)
            self.assertEqual(hull.shape, (256, 256))
            self.assertEqual(hull.dtype, np.bool_)
            self.assertGreater(int(hull.sum()), 8000)

            # Evaluate completion quality under BiSeNet-QDQ + OFIQ-QDQ.
            removal = np.zeros((256, 256), dtype=np.uint8)
            removal[140:205, 86:170] = 255
            masked_rgb = base_rgb.copy()
            masked_rgb[removal > 0] = (135, 195, 225)
            q = ac.evaluate_completion_quality(masked_rgb, base_rgb, removal, base_obs)
            self.assertIsNotNone(q)
            self.assertGreaterEqual(q['score_0_100'], 70)

            # 2. NaN output sanitization for 7-tuple OFIQ session and 2d106det session.
            class FakeSess:
                def __init__(self, fn):
                    self._fn = fn
                def run(self, *_args):
                    return self._fn()

            ac._ONNX_CACHE.clear()
            ac._ONNX_CACHE['sessions'] = (
                FakeSess(lambda: [np.full((1, 19, 512, 512), np.nan, np.float32)]),
                'input',
                'output',
                FakeSess(lambda: [np.full((1, 1, 224, 224), np.nan, np.float32)]),
                'input',
                'ofiq',
                224,
            )
            nan_out = ac._run_onnx_models(base_rgb)
            self.assertIsNotNone(nan_out)
            self.assertTrue(np.isfinite(nan_out[0]).all())
            self.assertTrue(np.isfinite(nan_out[1]).all())
            self.assertGreaterEqual(float(nan_out[1].min()), 0.0)
            self.assertLessEqual(float(nan_out[1].max()), 1.0)

            ac._ONNX_CACHE['lms106'] = (
                FakeSess(lambda: [np.full((1, 212), np.nan, np.float32)]),
                'data',
                'fc1',
            )
            self.assertIsNone(ac._run_landmarks_106(base_rgb))

            # 3. Real onnxruntime_pybind11_state (NoSuchFile & Fail) fallback for BOTH occlusion and 2d106det.
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                ac._ONNX_CACHE.clear()
                with patch.object(ac, '_resolve_occlusion_model_dir', return_value=tmp_dir), \
                     patch('onnxruntime.InferenceSession', side_effect=ort_capi.NoSuchFile('missing phase2 occ')):
                    self.assertIsNone(ac._load_onnx_sessions())

                ac._ONNX_CACHE.clear()
                with patch.object(ac, '_resolve_landmarks106_path', return_value=tmp_dir / ac._LMS106_FILENAME), \
                     patch('onnxruntime.InferenceSession', side_effect=ort_capi.NoSuchFile('missing 2d106det')):
                    self.assertIsNone(ac._load_landmarks106_session())

                def raise_ort_fail():
                    raise ort_capi.Fail('simulated pybind11 Fail')

                ac._ONNX_CACHE.clear()
                ac._ONNX_CACHE['sessions'] = (
                    FakeSess(raise_ort_fail), 'input', 'output', FakeSess(raise_ort_fail), 'input', 'ofiq', 224
                )
                self.assertIsNone(ac._run_onnx_models(base_rgb))

                ac._ONNX_CACHE['lms106'] = (FakeSess(raise_ort_fail), 'data', 'fc1')
                self.assertIsNone(ac._run_landmarks_106(base_rgb))

                import cv2 as _cv2
                self.assertIn(_cv2.error, ac._onnx_runtime_errors())
                with patch.object(_cv2, 'resize', side_effect=_cv2.error('resize fail')):
                    self.assertIsNone(ac._run_landmarks_106(base_rgb))

                # 4. SHA-256 mismatch and ordinary-file (symlink/reparse) refusal for 2d106det and QDQ models.
                tampered = tmp_dir / ac._LMS106_FILENAME
                tampered.write_bytes(b'corrupt-2d106det')
                self.assertFalse(ac._verify_onnx_file(tampered, ac._LMS106_BYTES, ac._LMS106_SHA256))
                self.assertFalse(ac._verify_onnx_file(tampered, len(b'corrupt-2d106det'), ac._LMS106_SHA256))
                fake_link = types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o644, st_file_attributes=0)
                with patch.object(Path, 'lstat', return_value=fake_link):
                    self.assertIsNone(ac._resolve_landmarks106_path())
                    self.assertIsNone(ac._resolve_occlusion_model_dir())

                real_import = builtins.__import__
                def fail_ort(name, *args, **kwargs):
                    if name == 'onnxruntime':
                        raise ImportError('ort absent')
                    return real_import(name, *args, **kwargs)
                ac._ONNX_CACHE.clear()
                with patch.object(ac, '_resolve_landmarks106_path', return_value=tampered), \
                     patch.object(builtins, '__import__', side_effect=fail_ort):
                    self.assertIsNone(ac._load_landmarks106_session())
        finally:
            ac._ONNX_CACHE.clear()
            ac._ONNX_CACHE.update(saved_cache)

    def test_phase2_49_image_covering_recall_zero_fp_and_visual_gates(self):
        import cv2
        from implementation import app as app_mod
        from implementation import automatic_covering as ac
        from implementation import capture_worker, runtime

        root = self._test_images_dir()
        cov_root = root / 'internet_samples' / 'covering'
        review_dir = root / 'review files'
        if not cov_root.is_dir() or not review_dir.is_dir():
            self.skipTest('49-image covering + review corpus not present')

        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)

        cov_files = sorted(
            p for p in cov_root.iterdir()
            if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp')
        )
        pos_files = [p for p in cov_files if not p.name.startswith('control_')]
        ctrl_files = [p for p in cov_files if p.name.startswith('control_')]
        self.assertEqual(len(pos_files), 25)
        self.assertEqual(len(ctrl_files), 4)

        def prepare_covering(path: Path):
            with Image.open(path) as im:
                rgb_full = np.asarray(im.convert('RGB'))
            recs = capture_worker.scan_face_records(cv2.cvtColor(rgb_full, cv2.COLOR_RGB2BGR))
            if recs:
                rec_idx = app_mod._recommend_face_index(rgb_full, recs, rgb_full.shape[1], rgb_full.shape[0])
                cx, cy, cw, ch = recs[rec_idx]['crop']
                crop_rgb = rgb_full[cy:cy + ch, cx:cx + cw]
            else:
                crop_rgb = rgb_full
            rgb_256, obs_256, _, _ = runtime.prepare_crop(crop_rgb)
            return rgb_256, obs_256

        # 25/25 positive recall + targeted visual quality gates
        recall = 0
        for p in pos_files:
            rgb256, obs256 = prepare_covering(p)
            mask, meta = ac.detect_face_covering(rgb256, zp, zb, obs256)
            self.assertTrue(meta['onnx_used'])
            self.assertFalse(mask[~obs256].any())
            px_cnt = int((mask > 0).sum())
            if px_cnt > 0:
                recall += 1
            if p.name == 'compound_02_hand_chin.jpg':
                self.assertGreaterEqual(px_cnt, 2500)
            elif p.name == 'compound_03_hand_over_mouth.jpg':
                bprob, _ = ac._run_onnx_models(rgb256)
                seg = bprob.argmax(axis=0)
                hb_pct = float(((mask > 0) & np.isin(seg, (0, 17))).sum()) / float(max(1, px_cnt)) * 100.0
                self.assertLess(hb_pct, 22.0)
            elif p.name == 'compound_04_cctv_black_mask.jpg':
                self.assertGreaterEqual(px_cnt, 1200)
                self.assertLessEqual(px_cnt, 1700)
                self.assertEqual(int((mask[:115, :] > 0).sum()), 0)
            elif p.name == 'compound_05_cctv_mask_hood.jpg':
                self.assertGreaterEqual(px_cnt, 3000)
            elif p.name == 'mask_09_mask_and_shield.jpg':
                self.assertGreaterEqual(px_cnt, 10000)
                unmasked_ctr = (mask == 0) & obs256 & (ac._YY >= 140) & (ac._YY <= 190) & (ac._XX >= 90) & (ac._XX <= 165)
                self.assertLess(int(unmasked_ctr.sum()), 50)
            elif p.name == 'eyewear_05_clear_prescription.jpg':
                self.assertIn('eyewear_or_glare', meta['families_triggered'])
                bprob, _ = ac._run_onnx_models(rgb256)
                seg = bprob.argmax(axis=0)
                eyes_m = np.isin(seg, (4, 5)) & obs256
                if eyes_m.any():
                    eye_cov = float(((mask > 0) & eyes_m).sum()) / float(int(eyes_m.sum()))
                    self.assertLess(eye_cov, 0.15)
        self.assertEqual(recall, 25)

        # 0/4 FP on beard/makeup controls
        ctrl_fp = 0
        for p in ctrl_files:
            rgb256, obs256 = prepare_covering(p)
            mask, meta = ac.detect_face_covering(rgb256, zp, zb, obs256)
            if int((mask > 0).sum()) > 0:
                ctrl_fp += 1
        self.assertEqual(ctrl_fp, 0)

        # 0/20 FP across ALL review files/*.zip
        zips = sorted(review_dir.glob('*.zip'))
        self.assertEqual(len(zips), 20)
        zip_fp = 0
        for zp_path in zips:
            with zipfile.ZipFile(zp_path) as zf:
                with Image.open(io.BytesIO(zf.read('result.png'))) as im:
                    rgb256 = np.asarray(im.convert('RGB'))
                with Image.open(io.BytesIO(zf.read('original-native.png'))) as im:
                    orig_native = np.asarray(im.convert('RGB'))
            _, obs256, _, _ = runtime.prepare_crop(orig_native)
            mask, _ = ac.detect_face_covering(rgb256, zp, zb, obs256)
            if int((mask > 0).sum()) > 0:
                zip_fp += 1
        self.assertEqual(zip_fp, 0)


class Phase3MaskRefinerAndAdaptiveRerankApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store_patch = patch.object(api, 'STORE', Path(self.temp.name))
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        api.ADMISSIONS.clear()
        api.SESSIONS.clear()
        self.saved_state = dict(api.STATE)
        api.STATE['uncertain'] = False
        api.STATE['active_worker'] = False
        self.addCleanup(lambda: api.STATE.update(self.saved_state))

    def _test_images_dir(self):
        here = Path(__file__).resolve()
        for parent in (here.parents[1], here.parents[2], *here.parents[3:]):
            candidate = parent / 'test_images'
            if candidate.is_dir():
                return candidate
        raise unittest.SkipTest('test_images fixture directory is not present in this checkout')

    def test_phase3_49_image_mask_refiner_metrics_and_gates(self):
        import statistics
        import cv2
        from implementation import app as app_mod
        from implementation import automatic_covering as ac
        from implementation import capture_worker, runtime

        root = self._test_images_dir()
        cov_root = root / 'internet_samples' / 'covering'
        review_dir = root / 'review files'
        if not cov_root.is_dir() or not review_dir.is_dir():
            self.skipTest('49-image covering + review corpus not present')

        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        cov_files = sorted(
            p for p in cov_root.iterdir()
            if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp')
        )
        pos_files = [p for p in cov_files if not p.name.startswith('control_')]
        ctrl_files = [p for p in cov_files if p.name.startswith('control_')]
        self.assertEqual(len(pos_files), 25)
        self.assertEqual(len(ctrl_files), 4)

        def prepare_covering(path: Path):
            with Image.open(path) as im:
                rgb_full = np.asarray(im.convert('RGB'))
            recs = capture_worker.scan_face_records(cv2.cvtColor(rgb_full, cv2.COLOR_RGB2BGR))
            if recs:
                rec_idx = app_mod._recommend_face_index(rgb_full, recs, rgb_full.shape[1], rgb_full.shape[0])
                cx, cy, cw, ch = recs[rec_idx]['crop']
                crop_rgb = rgb_full[cy:cy + ch, cx:cx + cw]
            else:
                crop_rgb = rgb_full
            rgb_256, obs_256, _, _ = runtime.prepare_crop(crop_rgb)
            return rgb_256, obs_256

        recall = 0
        hb_24: list[float] = []
        cc_all: list[int] = []
        for p in pos_files:
            rgb256, obs256 = prepare_covering(p)
            mask, meta = ac.detect_face_covering(rgb256, zp, zb, obs256)
            self.assertTrue(meta['onnx_used'])
            self.assertIn('p3_refiner_actions', meta)
            self.assertFalse(mask[~obs256].any())
            m_bool = mask > 0
            px_cnt = int(m_bool.sum())
            if px_cnt > 0:
                recall += 1
            n_cc = cv2.connectedComponentsWithStats(m_bool.astype(np.uint8), connectivity=8)[0] - 1
            cc_all.append(n_cc)
            bprob, _ = ac._run_onnx_models(rgb256)
            seg = bprob.argmax(axis=0)
            hb_pct = 100.0 * float(int((m_bool & np.isin(seg, (0, 17))).sum())) / float(max(1, px_cnt))
            if 'compound_05' not in p.name:
                hb_24.append(hb_pct)

            if p.name == 'compound_02_hand_chin.jpg':
                self.assertEqual(hb_pct, 0.0)
                self.assertEqual(n_cc, 1)
                self.assertIn('drop_bg_crescent_cc', meta['p3_refiner_actions'])
            elif p.name == 'compound_04_cctv_black_mask.jpg':
                self.assertGreaterEqual(px_cnt, 800)
                self.assertLessEqual(px_cnt, 1700)
                self.assertEqual(n_cc, 1)
                self.assertEqual(hb_pct, 0.0)
                self.assertTrue(any(a.startswith('clamp_chin_hoodie(') for a in meta['p3_refiner_actions']))
            elif p.name == 'eyewear_05_clear_prescription.jpg':
                self.assertEqual(n_cc, 2)
                self.assertIn('eyewear_or_glare', meta['families_triggered'])
            elif p.name in ('mask_09_mask_and_shield.jpg', 'scarf_01_gray_gaiter_veil.jpg'):
                self.assertEqual(n_cc, 1)

        self.assertEqual(recall, 25)
        self.assertLess(statistics.mean(hb_24), 1.0)
        self.assertLessEqual(statistics.mean(cc_all), 1.08)

        ctrl_fp = 0
        for p in ctrl_files:
            rgb256, obs256 = prepare_covering(p)
            mask, _ = ac.detect_face_covering(rgb256, zp, zb, obs256)
            if int((mask > 0).sum()) > 0:
                ctrl_fp += 1
        self.assertEqual(ctrl_fp, 0)

        zips = sorted(review_dir.glob('*.zip'))
        self.assertEqual(len(zips), 20)
        zip_fp = 0
        for zp_path in zips:
            with zipfile.ZipFile(zp_path) as zf:
                with Image.open(io.BytesIO(zf.read('result.png'))) as im:
                    rgb256 = np.asarray(im.convert('RGB'))
                with Image.open(io.BytesIO(zf.read('original-native.png'))) as im:
                    orig_native = np.asarray(im.convert('RGB'))
            _, obs256, _, _ = runtime.prepare_crop(orig_native)
            mask, _ = ac.detect_face_covering(rgb256, zp, zb, obs256)
            if int((mask > 0).sum()) > 0:
                zip_fp += 1
        self.assertEqual(zip_fp, 0)

    def test_run_worker_and_generate_multipass_receipt_propagation_and_validation(self):
        from implementation.completion_runtime import model_contract

        yy, xx = np.mgrid[:256, :256]
        rgb = np.stack((xx, yy, (xx + yy) // 2), axis=2).astype(np.uint8)
        raw_png = api.png(rgb)
        _, _, _, geometry = api.restoration.prepare_crop(rgb)
        meta = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(raw_png),
            'result_file_sha256': api.sha(raw_png),
            'restoration_applied': False,
            'geometry': geometry,
        }
        resp = {
            'metadata': meta,
            'original_input': api.restoration.url(raw_png),
            'prepared_input': api.restoration.url(raw_png),
            'result': api.restoration.url(raw_png),
        }
        api.admit_restoration(api.canonical(resp))
        sid = api.prepare(raw_png, raw_png, api.canonical(meta))['session_id']
        record = api.session(sid)

        non_empty_mask_arr = np.zeros((256, 256), dtype=np.uint8)
        non_empty_mask_arr[140:190, 100:156] = 255
        non_empty_mask = api.png(non_empty_mask_arr)
        empty_mask = api.png(np.zeros((256, 256), dtype=np.uint8))

        def run_fake_worker(mask_bytes, status_payload, *, result_neural_calls='match'):
            captured_req = {}

            class FakeOwnedWorker:
                def __init__(self, cmd, **_kwargs):
                    req_path = Path(cmd[cmd.index('--request') + 1])
                    res_path = Path(cmd[cmd.index('--result') + 1])
                    captured_req.update(json.loads(req_path.read_text(encoding='utf-8')))
                    out_dir = Path(captured_req['output_dir'])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / 'status.json').write_bytes(api.canonical(status_payload))
                    res_calls = (
                        status_payload.get('neural_returns', 0)
                        if result_neural_calls == 'match'
                        else result_neural_calls
                    )
                    res_path.write_bytes(api.canonical({'complete': True, 'metadata': {'neural_calls': res_calls}}))

                def __enter__(self): return self
                def __exit__(self, *_a): return False
                def wait_tree(self, timeout=None): return 0
                def poll(self): return 0
                def active_processes(self): return 0
                def memory_usage(self): return {'peak_job_private_bytes': 1024}
                def kill(self): pass

            import types
            fake_mem = types.SimpleNamespace(available=8 * 1024**3)
            with patch.object(api, 'OwnedWorker', FakeOwnedWorker), \
                 patch.object(api.psutil, 'virtual_memory', return_value=fake_mem):
                return captured_req, api.run_worker(record, 'completion', mask_bytes)

        # Valid 2-pass and 3-pass receipts succeed and increment STATE['completion_calls'] accurately.
        before_calls = api.STATE['completion_calls']
        req2, _ = run_fake_worker(non_empty_mask, {'phase': 'complete', 'neural_attempts': 2, 'neural_returns': 2})
        self.assertEqual(req2['max_passes'], 3)
        self.assertEqual(api.STATE['completion_calls'], before_calls + 2)

        req3, _ = run_fake_worker(non_empty_mask, {'phase': 'complete', 'neural_attempts': 3, 'neural_returns': 3})
        self.assertEqual(req3['max_passes'], 3)
        self.assertEqual(api.STATE['completion_calls'], before_calls + 5)

        # Invalid receipts must be refused (mismatched attempts!=returns, bool, negative, >3, 0 on non-empty, >0 on empty, desync).
        for mask_b, bad_status, res_calls in (
            (non_empty_mask, {'phase': 'complete', 'neural_attempts': 2, 'neural_returns': 1}, 'match'),
            (non_empty_mask, {'phase': 'complete', 'neural_attempts': 4, 'neural_returns': 4}, 'match'),
            (non_empty_mask, {'phase': 'complete', 'neural_attempts': 0, 'neural_returns': 0}, 'match'),
            (non_empty_mask, {'phase': 'complete', 'neural_attempts': -1, 'neural_returns': -1}, 'match'),
            (non_empty_mask, {'phase': 'complete', 'neural_attempts': True, 'neural_returns': True}, 'match'),
            (empty_mask, {'phase': 'complete', 'neural_attempts': False, 'neural_returns': False}, 'match'),
            (empty_mask, {'phase': 'complete', 'neural_attempts': 1, 'neural_returns': 1}, 'match'),
            (non_empty_mask, {'phase': 'complete', 'neural_attempts': 1, 'neural_returns': 1, 'neural_calls': 2}, 1),
            (non_empty_mask, {'phase': 'complete', 'neural_attempts': 1, 'neural_returns': 1}, 999),
            (non_empty_mask, {'phase': 'complete', 'neural_attempts': 1, 'neural_returns': 1}, True),
        ):
            with self.subTest(bad_status=bad_status, res_calls=res_calls):
                with self.assertRaisesRegex(ValueError, 'Worker forward receipt differs'):
                    run_fake_worker(mask_b, bad_status, result_neural_calls=res_calls)

        # generate() propagates multi-pass neural_calls (e.g. 3) into both metadata and top-level response.
        reviewed = api.review(sid, non_empty_mask)
        comp_out = Path(self.temp.name) / 'mp-comp-out'
        comp_out.mkdir()
        comp_rgb = rgb.copy()
        comp_rgb[non_empty_mask_arr > 0] = (170, 140, 125)
        comp_f = comp_rgb.astype(np.float32) / np.float32(255.0)
        comp_replay = np.rint(comp_f * np.float32(255.0)).clip(0, 255).astype(np.uint8)
        comp_replay[non_empty_mask_arr == 0] = rgb[non_empty_mask_arr == 0]
        (comp_out / 'completion.png').write_bytes(api.png(comp_replay))
        np.save(comp_out / 'raw.npy', comp_f, allow_pickle=False)
        np.savez_compressed(
            comp_out / 'stages.npz',
            input_rgb=rgb,
            removal_mask=(non_empty_mask_arr // 255).astype(np.uint8),
            completed_rgb=comp_f,
            output_rgb=comp_replay,
        )
        comp_result = {
            'png_path': str(comp_out / 'completion.png'),
            'raw_path': str(comp_out / 'raw.npy'),
            'stages_path': str(comp_out / 'stages.npz'),
            'metadata': {
                **model_contract(),
                'neural_calls': 3,
                'adaptive_rerank': {'enabled': True, 'passes': 3, 'early_stopped': False, 'chosen': 'mild_sw07_d3'},
                'output_pins': {},
                'source_pins': {
                    'input': {'sha256': api.sha(raw_png)},
                    'mask': {'sha256': api.sha(non_empty_mask)},
                },
            },
        }
        (comp_out / 'receipt.json').write_bytes(api.canonical(comp_result['metadata']))
        with patch.object(api, 'run_worker', return_value=(comp_out, comp_result, {'seconds': .05, 'active_owned_processes': 0})):
            generated = api.generate(sid, non_empty_mask, reviewed['review_id'], True, True)
        self.assertEqual(generated['neural_calls'], 3)
        self.assertEqual(generated['metadata']['neural_calls'], 3)
        self.assertEqual(generated['metadata']['adaptive_rerank']['passes'], 3)

        # generate() strictly refuses tampered/missing/bool/OOB receipt['neural_calls'] on non-empty and empty masks.
        for idx, (mask_b, mask_arr, bad_calls) in enumerate((
            (non_empty_mask, non_empty_mask_arr, True),
            (non_empty_mask, non_empty_mask_arr, -5),
            (non_empty_mask, non_empty_mask_arr, 0),
            (non_empty_mask, non_empty_mask_arr, 4),
            (non_empty_mask, non_empty_mask_arr, None),
            (non_empty_mask, non_empty_mask_arr, '__missing__'),
            (empty_mask, np.zeros((256, 256), dtype=np.uint8), 1),
            (empty_mask, np.zeros((256, 256), dtype=np.uint8), True),
        )):
            with self.subTest(bad_receipt_calls=bad_calls, empty=not bool(mask_arr.any())):
                rev_bad = api.review(sid, mask_b)
                bad_dir = Path(self.temp.name) / f'bad-rc-{idx}'
                bad_dir.mkdir()
                out_arr = rgb.copy()
                if mask_arr.any():
                    out_arr[mask_arr > 0] = (170, 140, 125)
                out_f = out_arr.astype(np.float32) / np.float32(255.0)
                out_rep = np.rint(out_f * np.float32(255.0)).clip(0, 255).astype(np.uint8)
                out_rep[mask_arr == 0] = rgb[mask_arr == 0]
                (bad_dir / 'completion.png').write_bytes(api.png(out_rep))
                np.save(bad_dir / 'raw.npy', out_f, allow_pickle=False)
                np.savez_compressed(
                    bad_dir / 'stages.npz',
                    input_rgb=rgb,
                    removal_mask=(mask_arr // 255).astype(np.uint8),
                    completed_rgb=out_f,
                    output_rgb=out_rep,
                )
                bad_meta = {
                    **model_contract(),
                    'output_pins': {},
                    'source_pins': {
                        'input': {'sha256': api.sha(raw_png)},
                        'mask': {'sha256': api.sha(mask_b)},
                    },
                }
                if bad_calls != '__missing__':
                    bad_meta['neural_calls'] = bad_calls
                bad_res = {
                    'png_path': str(bad_dir / 'completion.png'),
                    'raw_path': str(bad_dir / 'raw.npy'),
                    'stages_path': str(bad_dir / 'stages.npz'),
                    'metadata': bad_meta,
                }
                (bad_dir / 'receipt.json').write_bytes(api.canonical(bad_meta))
                with patch.object(api, 'run_worker', return_value=(bad_dir, bad_res, {'seconds': .02, 'active_owned_processes': 0})):
                    with self.assertRaisesRegex(ValueError, 'Invalid completion neural_calls receipt'):
                        api.generate(sid, mask_b, rev_bad['review_id'], True, True)

    def test_h5_admit_restoration_rejects_tampered_file_symlink_and_cleans_evicted_dirs(self):
        import os
        import stat as stat_mod

        def _make_resp(fill_val: int):
            arr = np.full((256, 256, 3), fill_val, dtype=np.uint8)
            raw = api.png(arr)
            meta = {
                'model': 'v3',
                'selection': 'preconditioned_v34_codeformer',
                'uploaded_bytes_sha256': api.sha(raw),
                'result_file_sha256': api.sha(raw),
                'restoration_applied': True,
                'geometry': {'observed_bounds_256': [0, 0, 256, 256]},
            }
            resp = {
                'metadata': meta,
                'original_input': api.restoration.url(raw),
                'prepared_input': api.restoration.url(raw),
                'result': api.restoration.url(raw),
            }
            return resp, meta, raw

        # 1) Pre-existing tampered file at admission path must fail closed (never re-pin altered bytes).
        resp1, meta1, raw1 = _make_resp(120)
        key1 = api.metadata_key(meta1)
        admit_dir1 = api.STORE / 'admissions' / key1
        admit_dir1.mkdir(parents=True, exist_ok=True)
        tampered = api.png(np.full((256, 256, 3), 200, dtype=np.uint8))
        (admit_dir1 / 'restoration-result.png').write_bytes(tampered)
        with self.assertRaisesRegex(ValueError, 'Retained admission evidence differs'):
            api.admit_restoration_result(resp1)
        self.assertNotIn(key1, api.ADMISSIONS)

        # 2) Symlink / NTFS reparse point on admission path must be rejected fail-closed.
        import shutil
        shutil.rmtree(admit_dir1)
        resp2, meta2, _ = _make_resp(125)
        key2 = api.metadata_key(meta2)
        admit_dir2 = api.STORE / 'admissions' / key2
        admit_dir2.mkdir(parents=True, exist_ok=True)
        real_lstat = os.lstat

        class _FakeReparseStat:
            st_mode = stat_mod.S_IFDIR | 0o755
            st_file_attributes = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT

        def _lstat_reparse(p):
            if Path(p) == admit_dir2:
                return _FakeReparseStat()
            return real_lstat(p)

        with patch.object(api.os, 'lstat', side_effect=_lstat_reparse):
            with self.assertRaisesRegex(ValueError, 'Symlinks and reparse points'):
                api.admit_restoration_result(resp2)
        self.assertNotIn(key2, api.ADMISSIONS)
        shutil.rmtree(admit_dir2)

        # 3) Evicted admission dirs are deleted unless referenced by an active session.
        resp_a, meta_a, _ = _make_resp(130)
        resp_b, meta_b, raw_b = _make_resp(135)
        resp_c, meta_c, _ = _make_resp(140)
        resp_d, meta_d, _ = _make_resp(145)
        with patch.object(api, 'MAX_ADMISSIONS', 2):
            key_a = api.admit_restoration_result(resp_a)
            dir_a = api.ADMISSIONS[key_a]['path']
            self.assertTrue(dir_a.is_dir())
            key_b = api.admit_restoration_result(resp_b)
            dir_b = api.ADMISSIONS[key_b]['path']
            # Pin key_b via an active session so eviction does NOT delete dir_b.
            api.SESSIONS['0' * 32] = {'admission_key': key_b, 'restoration': meta_b, 'path': dir_b, 'pins': {}}
            key_c = api.admit_restoration_result(resp_c)
            self.assertNotIn(key_a, api.ADMISSIONS)
            self.assertFalse(dir_a.exists())
            key_d = api.admit_restoration_result(resp_d)
            self.assertNotIn(key_b, api.ADMISSIONS)
            self.assertTrue(dir_b.is_dir())
            self.assertIn(key_c, api.ADMISSIONS)
            self.assertIn(key_d, api.ADMISSIONS)

    def test_b3_prepare_face_roi_refine_mask_clean_edges_and_step5_alt_view(self):
        from fastapi import FastAPI
        from implementation.completion_runtime import model_contract

        # Build isolated face canvas (#808080 background) + distinct full-background canvas.
        iso_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
        iso_rgb[50:220, 60:196] = (185, 148, 130)
        iso_rgb[140:200, 90:166] = (40, 120, 215)  # blue mask
        full_bg_rgb = np.full((256, 256, 3), (30, 55, 85), dtype=np.uint8)
        full_bg_rgb[50:220, 60:196] = iso_rgb[50:220, 60:196]

        iso_raw = api.png(iso_rgb)
        full_bg_raw = api.png(full_bg_rgb)
        _, _, _, geom = api.restoration.prepare_crop(iso_rgb)
        meta = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(iso_raw),
            'result_file_sha256': api.sha(iso_raw),
            'restoration_applied': True,
            'geometry': geom,
        }
        admit_resp = {
            'metadata': meta,
            'original_input': api.restoration.url(iso_raw),
            'prepared_input': api.restoration.url(iso_raw),
            'result': api.restoration.url(iso_raw),
            'full_background_result': api.restoration.url(full_bg_raw),
        }
        api.admit_restoration(api.canonical(admit_resp))

        # 1) /prepare returns additive face_roi_* metadata (valid L256 binary PNG + bounds + pixels + source).
        prep = api.prepare(iso_raw, iso_raw, api.canonical(meta))
        sid = prep['session_id']
        self.assertIn('face_roi_png', prep)
        self.assertTrue(prep['face_roi_png'].startswith('data:image/png;base64,'))
        roi_arr = api.read_png(base64.b64decode(prep['face_roi_png'].split(',', 1)[1]), 'L')
        self.assertEqual(int((roi_arr > 0).sum()), prep['face_roi_pixels'])
        self.assertGreater(prep['face_roi_pixels'], 0)
        self.assertEqual(len(prep['face_roi_bounds']), 4)
        self.assertIn(prep['face_roi_source'], ('2d106det_hull', 'yunet_ellipse', 'static_ellipse'))

        # 2) /refine-mask route registered, zero neural calls, fills pinhole, does not mutate record['review'].
        app = FastAPI()
        api.register(app)
        refine_routes = [r for r in app.routes if getattr(r, 'path', '') == '/face/completion/refine-mask']
        self.assertEqual(len(refine_routes), 1)

        raw_mask = np.zeros((256, 256), dtype=np.uint8)
        raw_mask[141:199, 91:165] = 255
        raw_mask[162:172, 120:136] = 0  # interior pinhole (160 px)
        raw_mask[238:246, 10:26] = 255  # exterior spill at y > 232
        raw_mask_bytes = api.png(raw_mask)

        det_before = api.STATE['detector_calls']
        comp_before = api.STATE['completion_calls']
        with patch.object(api, 'run_worker', side_effect=AssertionError('refine-mask must not spawn worker')):
            ref = api.refine_mask(sid, raw_mask_bytes)
        self.assertEqual(ref['neural_calls'], 0)
        self.assertEqual(api.STATE['detector_calls'], det_before)
        self.assertEqual(api.STATE['completion_calls'], comp_before)
        self.assertIsNone(api.SESSIONS[sid]['review'])
        self.assertGreater(ref['holes_filled_px'], 100)
        self.assertGreater(ref['spill_trimmed_px'], 50)
        refined_bytes = base64.b64decode(ref['refined_mask_png'].split(',', 1)[1])
        self.assertEqual(api.sha(refined_bytes), ref['refined_mask_sha256'])
        refined_arr = api.read_png(refined_bytes, 'L')
        self.assertTrue((refined_arr[162:172, 120:136] == 255).all())
        self.assertEqual(int(refined_arr[238:246, 10:26].sum()), 0)

        # Negative control: non-binary mask rejected by refine_mask
        bad_mask = raw_mask.copy()
        bad_mask[150, 120] = 127
        with self.assertRaisesRegex(ValueError, 'only black and white'):
            api.refine_mask(sid, api.png(bad_mask))

        # 3) /review with clean_edges=False echoes exact raw bytes; clean_edges=True refines & pins cleaned SHA-256.
        rev_plain = api.review(sid, raw_mask_bytes)
        self.assertFalse(rev_plain['clean_edges_applied'])
        self.assertEqual(rev_plain['reviewed_mask_sha256'], api.sha(raw_mask_bytes))
        self.assertEqual(rev_plain['mask_png'], api.restoration.url(raw_mask_bytes))

        rev_clean = api.review(sid, raw_mask_bytes, clean_edges=True)
        self.assertTrue(rev_clean['clean_edges_applied'])
        cleaned_bytes = base64.b64decode(rev_clean['mask_png'].split(',', 1)[1])
        self.assertEqual(rev_clean['reviewed_mask_sha256'], api.sha(cleaned_bytes))
        self.assertEqual(api.SESSIONS[sid]['review']['mask_sha256'], api.sha(cleaned_bytes))
        self.assertNotEqual(api.sha(cleaned_bytes), api.sha(raw_mask_bytes))

        # Stale uncleaned raw bytes MUST be refused by /generate after clean_edges=True review!
        with self.assertRaisesRegex(ValueError, 'changed'):
            api.generate(sid, raw_mask_bytes, rev_clean['review_id'], True, True)

        # 4) /generate with cleaned bytes succeeds bit-exact AND adds display-only full_background_result.
        cleaned_mask = api.read_png(cleaned_bytes, 'L')
        comp_out = Path(self.temp.name) / 'comp-b3-iso'
        comp_out.mkdir()
        comp_rgb = iso_rgb.copy()
        comp_rgb[cleaned_mask > 0] = (182, 146, 128)
        comp_f = comp_rgb.astype(np.float32) / np.float32(255)
        comp_rep = np.rint(comp_f * np.float32(255)).clip(0, 255).astype(np.uint8)
        comp_rep[cleaned_mask == 0] = iso_rgb[cleaned_mask == 0]
        comp_png_b = api.png(comp_rep)
        (comp_out / 'completion.png').write_bytes(comp_png_b)
        np.save(comp_out / 'raw.npy', comp_f, allow_pickle=False)
        np.savez_compressed(
            comp_out / 'stages.npz',
            input_rgb=iso_rgb,
            removal_mask=(cleaned_mask // 255).astype(np.uint8),
            completed_rgb=comp_f,
            output_rgb=comp_rep,
        )
        comp_meta = {
            **model_contract(),
            'neural_calls': 1,
            'output_pins': {},
            'source_pins': {
                'input': {'sha256': api.sha(iso_raw)},
                'mask': {'sha256': api.sha(cleaned_bytes)},
            },
        }
        (comp_out / 'receipt.json').write_bytes(api.canonical(comp_meta))
        comp_res = {
            'png_path': str(comp_out / 'completion.png'),
            'raw_path': str(comp_out / 'raw.npy'),
            'stages_path': str(comp_out / 'stages.npz'),
            'metadata': comp_meta,
        }
        with patch.object(api, 'run_worker', return_value=(comp_out, comp_res, {'seconds': .02, 'active_owned_processes': 0})):
            gen = api.generate(sid, cleaned_bytes, rev_clean['review_id'], True, True)
        self.assertIn('full_background_result', gen)
        self.assertNotIn('visible_face_result', gen)
        # output_diagnostics exact key sets preserved
        diag = gen['metadata']['output_diagnostics']
        self.assertEqual(set(diag), {'before', 'after'})
        for phase in ('before', 'after'):
            self.assertEqual(set(diag[phase]), {'blur_variance', 'noise_sigma_255'})
        alt_arr = api.read_png(base64.b64decode(gen['full_background_result'].split(',', 1)[1]), 'RGB')
        # Non-face background restored to full_bg color while completed face stays bit-exact!
        self.assertTrue(np.array_equal(alt_arr[5, 5], (30, 55, 85)))
        self.assertTrue(np.array_equal(alt_arr[cleaned_mask > 0], comp_rep[cleaned_mask > 0]))

        # 4b) Matte #808080 exterior pixels inside mask are also restored to full_bg_rgb (no grey matte halo).
        halo_mask = cleaned_mask.copy()
        halo_mask[10:22, 10:22] = 255  # overlaps iso_rgb == (128,128,128) matte exterior
        halo_mask_bytes = api.png(halo_mask)
        rev_halo = api.review(sid, halo_mask_bytes)
        comp_out_halo = Path(self.temp.name) / 'comp-b3-halo'
        comp_out_halo.mkdir()
        comp_halo_rgb = iso_rgb.copy()
        comp_halo_rgb[cleaned_mask > 0] = (182, 146, 128)
        comp_halo_rgb[10:22, 10:22] = (128, 128, 128)  # matte exterior preserved at #808080 inside mask
        comp_halo_f = comp_halo_rgb.astype(np.float32) / np.float32(255)
        comp_halo_rep = np.rint(comp_halo_f * np.float32(255)).clip(0, 255).astype(np.uint8)
        comp_halo_rep[halo_mask == 0] = iso_rgb[halo_mask == 0]
        (comp_out_halo / 'completion.png').write_bytes(api.png(comp_halo_rep))
        np.save(comp_out_halo / 'raw.npy', comp_halo_f, allow_pickle=False)
        np.savez_compressed(
            comp_out_halo / 'stages.npz',
            input_rgb=iso_rgb,
            removal_mask=(halo_mask // 255).astype(np.uint8),
            completed_rgb=comp_halo_f,
            output_rgb=comp_halo_rep,
        )
        comp_halo_meta = {
            **model_contract(),
            'neural_calls': 1,
            'source_pins': {'input': {'sha256': api.sha(iso_raw)}, 'mask': {'sha256': api.sha(halo_mask_bytes)}},
            'output_pins': {
                name: {'filename': name, 'bytes': len((comp_out_halo / name).read_bytes()), 'sha256': api.sha((comp_out_halo / name).read_bytes())}
                for name in ('raw.npy', 'stages.npz', 'completion.png')
            },
        }
        (comp_out_halo / 'receipt.json').write_bytes(api.canonical(comp_halo_meta))
        comp_halo_res = {
            'png_path': str(comp_out_halo / 'completion.png'),
            'raw_path': str(comp_out_halo / 'raw.npy'),
            'stages_path': str(comp_out_halo / 'stages.npz'),
            'metadata': comp_halo_meta,
        }
        with patch.object(api, 'run_worker', return_value=(comp_out_halo, comp_halo_res, {'seconds': .02, 'active_owned_processes': 0})):
            gen_halo = api.generate(sid, halo_mask_bytes, rev_halo['review_id'], True, True)
        alt_halo_arr = api.read_png(base64.b64decode(gen_halo['full_background_result'].split(',', 1)[1]), 'RGB')
        self.assertTrue(np.array_equal(alt_halo_arr[15, 15], (30, 55, 85)))
        self.assertTrue(np.array_equal(alt_halo_arr[cleaned_mask > 0], comp_halo_rep[cleaned_mask > 0]))

        # 5) Reverse direction: preparing from restoration-full-bg.png produces additive visible_face_result.
        prep_bg = api.prepare(iso_raw, full_bg_raw, api.canonical(meta))
        sid_bg = prep_bg['session_id']
        rev_bg = api.review(sid_bg, cleaned_bytes)
        comp_out_bg = Path(self.temp.name) / 'comp-b3-bg'
        comp_out_bg.mkdir()
        comp_bg_rgb = full_bg_rgb.copy()
        comp_bg_rgb[cleaned_mask > 0] = (182, 146, 128)
        comp_bg_f = comp_bg_rgb.astype(np.float32) / np.float32(255)
        comp_bg_rep = np.rint(comp_bg_f * np.float32(255)).clip(0, 255).astype(np.uint8)
        comp_bg_rep[cleaned_mask == 0] = full_bg_rgb[cleaned_mask == 0]
        (comp_out_bg / 'completion.png').write_bytes(api.png(comp_bg_rep))
        np.save(comp_out_bg / 'raw.npy', comp_bg_f, allow_pickle=False)
        np.savez_compressed(
            comp_out_bg / 'stages.npz',
            input_rgb=full_bg_rgb,
            removal_mask=(cleaned_mask // 255).astype(np.uint8),
            completed_rgb=comp_bg_f,
            output_rgb=comp_bg_rep,
        )
        comp_bg_meta = {
            **model_contract(),
            'neural_calls': 1,
            'output_pins': {},
            'source_pins': {
                'input': {'sha256': api.sha(full_bg_raw)},
                'mask': {'sha256': api.sha(cleaned_bytes)},
            },
        }
        (comp_out_bg / 'receipt.json').write_bytes(api.canonical(comp_bg_meta))
        comp_bg_res = {
            'png_path': str(comp_out_bg / 'completion.png'),
            'raw_path': str(comp_out_bg / 'raw.npy'),
            'stages_path': str(comp_out_bg / 'stages.npz'),
            'metadata': comp_bg_meta,
        }
        with patch.object(api, 'run_worker', return_value=(comp_out_bg, comp_bg_res, {'seconds': .02, 'active_owned_processes': 0})):
            gen_bg = api.generate(sid_bg, cleaned_bytes, rev_bg['review_id'], True, True)
        self.assertIn('visible_face_result', gen_bg)
        self.assertNotIn('full_background_result', gen_bg)
        vis_alt = api.read_png(base64.b64decode(gen_bg['visible_face_result'].split(',', 1)[1]), 'RGB')
        self.assertTrue(np.array_equal(vis_alt[5, 5], (128, 128, 128)))
        self.assertTrue(np.array_equal(vis_alt[cleaned_mask > 0], comp_bg_rep[cleaned_mask > 0]))

    def test_security_audit_guards_csrf_413_detect_rgb_redaction_and_kaggle_loader(self):
        import asyncio
        import importlib.util
        import torch
        from fastapi import FastAPI
        from starlette.requests import Request
        from implementation import completion_assets, completion_runtime, covering_detector

        app = FastAPI()
        api.register(app)
        routes = {getattr(r, 'path', ''): r.endpoint for r in app.routes}

        def _req(path, *, host='127.0.0.1:8000', origin=None, sec_fetch_site=None):
            hdrs = []
            if host is not None:
                hdrs.append((b'host', host.encode('ascii')))
            if origin is not None:
                hdrs.append((b'origin', origin.encode('ascii')))
            if sec_fetch_site is not None:
                hdrs.append((b'sec-fetch-site', sec_fetch_site.encode('ascii')))
            scope = {
                'type': 'http',
                'asgi': {'version': '3.0'},
                'http_version': '1.1',
                'method': 'POST',
                'scheme': 'http',
                'path': path,
                'raw_path': path.encode('ascii'),
                'query_string': b'',
                'headers': hdrs,
                'client': ('127.0.0.1', 51234),
                'server': ('127.0.0.1', 8000),
            }
            return Request(scope)

        class _FakeUpload:
            def __init__(self, payload: bytes):
                self._payload = payload

            async def read(self, n: int = -1) -> bytes:
                return self._payload[:n] if n >= 0 else self._payload

        # 1) MEDIUM-1: Cross-origin Origin, Sec-Fetch-Site, and non-local Host must return 403.
        with self.assertRaises(api.HTTPException) as ctx_origin:
            asyncio.run(routes['/face/completion/refine-mask'](
                _req('/face/completion/refine-mask', origin='https://evil.example'),
                session_id='a' * 32,
                mask=_FakeUpload(b'x'),
            ))
        self.assertEqual(ctx_origin.exception.status_code, 403)

        with self.assertRaises(api.HTTPException) as ctx_sec:
            asyncio.run(routes['/face/completion/review'](
                _req('/face/completion/review', sec_fetch_site='cross-site'),
                session_id='a' * 32,
                mask=_FakeUpload(b'x'),
                proposal_id='',
                clean_edges=False,
            ))
        self.assertEqual(ctx_sec.exception.status_code, 403)

        with self.assertRaises(api.HTTPException) as ctx_host:
            routes['/face/completion/status'](_req('/face/completion/status', host='attacker.example:8000'))
        self.assertEqual(ctx_host.exception.status_code, 403)

        # 2) LOW-3: Oversized mask returns 413 and invalid session_id returns 422 before reading.
        with self.assertRaises(api.HTTPException) as ctx_413:
            asyncio.run(routes['/face/completion/refine-mask'](
                _req('/face/completion/refine-mask', origin='http://127.0.0.1:8000'),
                session_id='a' * 32,
                mask=_FakeUpload(b'\x00' * (api.MAX_PNG + 1)),
            ))
        self.assertEqual(ctx_413.exception.status_code, 413)

        with self.assertRaises(api.HTTPException) as ctx_422:
            asyncio.run(routes['/face/completion/refine-mask'](
                _req('/face/completion/refine-mask', origin='http://127.0.0.1:8000'),
                session_id='../escape',
                mask=_FakeUpload(b'x'),
            ))
        self.assertEqual(ctx_422.exception.status_code, 422)

        # 3) LOW-1: OSError paths are redacted in invoke() and /status.
        def _boom_oserror():
            raise FileNotFoundError(r'C:\Users\secret_user\private.png')

        with self.assertRaises(api.HTTPException) as ctx_os:
            api.invoke(_boom_oserror)
        self.assertEqual(ctx_os.exception.status_code, 503)
        self.assertNotIn('secret_user', str(ctx_os.exception.detail))

        with patch.object(completion_assets, 'verify_assets', side_effect=OSError(r'C:\Users\secret_user\weights.pth')):
            st = routes['/face/completion/status'](_req('/face/completion/status'))
        self.assertFalse(st['available'])
        self.assertNotIn('secret_user', st['error'])

        # 4) MEDIUM-2: review() and refine_mask() both pass full-background detect_rgb to visibility_check256.
        iso_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
        iso_rgb[72:192, 72:184] = (176, 140, 122)
        full_bg_rgb = np.full((256, 256, 3), (35, 65, 95), dtype=np.uint8)
        full_bg_rgb[72:192, 72:184] = (176, 140, 122)
        iso_raw = api.png(iso_rgb)
        full_bg_raw = api.png(full_bg_rgb)
        _, _, _, geom = api.restoration.prepare_crop(iso_rgb)
        meta = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(iso_raw),
            'result_file_sha256': api.sha(iso_raw),
            'restoration_applied': True,
            'preparation_applied': False,
            'geometry': geom,
        }
        api.admit_restoration(api.canonical({
            'metadata': meta,
            'original_input': api.restoration.url(iso_raw),
            'prepared_input': api.restoration.url(iso_raw),
            'result': api.restoration.url(iso_raw),
            'full_background_result': api.restoration.url(full_bg_raw),
        }))
        sid = api.prepare(iso_raw, iso_raw, api.canonical(meta))['session_id']
        mask_arr = np.zeros((256, 256), dtype=np.uint8)
        mask_arr[135:175, 100:156] = 255
        mask_raw = api.png(mask_arr)
        seen_rgbs = []
        real_vis = completion_runtime.visibility_check256

        def _capture_vis(unavail, observed=None, rgb=None):
            seen_rgbs.append(rgb.copy() if rgb is not None else None)
            return real_vis(unavail, observed=observed, rgb=rgb)

        with patch.object(completion_runtime, 'visibility_check256', side_effect=_capture_vis):
            api.refine_mask(sid, mask_raw)
            api.review(sid, mask_raw, clean_edges=False)
        self.assertEqual(len(seen_rgbs), 2)
        for captured in seen_rgbs:
            self.assertIsNotNone(captured)
            self.assertTrue(np.array_equal(captured, full_bg_rgb))

        # 5) LOW-4: load_segmenter_v2_unpinned rejects out-of-range width and float16 tensors.
        bad_w_path = Path(self.temp.name) / 'bad_w.pth'
        torch.save({'format': 'covering-segmenter-portable-v2', 'arch': 'resunet-v2', 'size': 256, 'width': 4096,
                    'segmenter': {'w': torch.zeros(1, dtype=torch.float32)}}, bad_w_path)
        with self.assertRaises(ValueError):
            covering_detector.load_segmenter_v2_unpinned(bad_w_path)
        bad_dt_path = Path(self.temp.name) / 'bad_dt.pth'
        torch.save({'format': 'covering-segmenter-portable-v2', 'arch': 'resunet-v2', 'size': 256, 'width': 16,
                    'segmenter': {'w': torch.zeros(1, dtype=torch.float16)}}, bad_dt_path)
        with self.assertRaises(ValueError):
            covering_detector.load_segmenter_v2_unpinned(bad_dt_path)

        # 6) MEDIUM-3: Kaggle V3 loader rejects path traversal and content_sha256 val/train leakage.
        script_path = Path(__file__).resolve().parents[2] / 'scripts' / 'train_covering_detector_v3_kaggle.py'
        spec = importlib.util.spec_from_file_location('train_v3_audit_mod', script_path)
        v3_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v3_mod)
        ds_root = Path(self.temp.name) / 'v3_sec_ds'
        ds_root.mkdir()
        (ds_root / 'manifest.json').write_text(json.dumps({
            'records': [{'split': 'train', 'image': '../../etc/passwd', 'mask': 'm.png', 'kind': 'covered'}]
        }), encoding='utf-8')
        with self.assertRaises(RuntimeError):
            v3_mod.load_real_train_records(ds_root)

        ds_leak = Path(self.temp.name) / 'v3_leak_ds'
        ds_leak.mkdir()
        same_png = api.png(iso_rgb)
        same_mask = api.png(mask_arr)
        (ds_leak / 'val.png').write_bytes(same_png)
        (ds_leak / 'tr.png').write_bytes(same_png)
        (ds_leak / 'm.png').write_bytes(same_mask)
        (ds_leak / 'manifest.json').write_text(json.dumps({
            'records': [
                {'split': 'validation', 'image': 'val.png', 'mask': 'm.png', 'source_sha256': 'val_tag_1'},
                {'split': 'train', 'image': 'tr.png', 'mask': 'm.png', 'image_sha256': 'train_tag_2', 'kind': 'covered'},
            ]
        }), encoding='utf-8')
        with self.assertRaises(RuntimeError):
            v3_mod.load_real_train_records(ds_leak)

        # 7) SKEPTIC-3: TOCTOU 99->100 SESSIONS cap race removes orphan session directory on disk.
        sessions_root = api.STORE / 'sessions'
        before_dirs = set(p.name for p in sessions_root.iterdir()) if sessions_root.exists() else set()
        saved_sessions = dict(api.SESSIONS)
        try:
            api.SESSIONS.clear()
            for idx in range(99):
                api.SESSIONS[f'{idx:032x}'] = {'dummy': True}
            real_geo = completion_runtime.compute_face_roi_geometry

            def _racy_geo(detect_rgb, observed=None):
                api.SESSIONS[f'{99:032x}'] = {'dummy': True}
                return real_geo(detect_rgb, observed=observed)

            with patch.object(completion_runtime, 'compute_face_roi_geometry', side_effect=_racy_geo):
                with self.assertRaisesRegex(ValueError, 'Completion review is full'):
                    api.prepare(iso_raw, iso_raw, api.canonical(meta))
            self.assertEqual(len(api.SESSIONS), 100)
            after_dirs = set(p.name for p in sessions_root.iterdir()) if sessions_root.exists() else set()
            self.assertEqual(after_dirs, before_dirs)
        finally:
            api.SESSIONS.clear()
            api.SESSIONS.update(saved_sessions)

        # 8) SKEPTIC-STRIKE2: _merge_completion_operating_condition finite guards + truthful >=65% caution tier,
        #    and Kaggle V3 benchmark_cpu_latency / run_evaluate_gate fail-closed on NaN/bool inputs.
        for bad_pct in (None, True, float('nan'), float('inf')):
            m_bad = api._merge_completion_operating_condition(
                None,
                {'face_roi_occlusion_pct': bad_pct, 'coverage_tier': 'ok', 'rejected': False},
            )
            self.assertEqual(m_bad['measurements']['face_roi_occlusion_pct'], 0.0)
        m_override = api._merge_completion_operating_condition(
            {'operating_condition': {'tier': 'optimal', 'advisory_codes': [], 'measurements': {}}},
            {'face_roi_occlusion_pct': 72.4, 'coverage_tier': 'caution', 'rejected': False, 'tight_closeup_override': True},
        )
        self.assertEqual(m_override['tier'], 'advisory')
        self.assertEqual(m_override['measurements']['face_roi_occlusion_pct'], 72.4)

        class _NanModel(torch.nn.Module):
            def forward(self, x):
                return torch.full((x.shape[0], 1, 256, 256), float('nan'), dtype=x.dtype, device=x.device)

        nan_bench = v3_mod._measure_cpu_latency_and_sanity(_NanModel(), runs=1)
        self.assertFalse(nan_bench['prob_finite'])

        good_ckpt = Path(self.temp.name) / 'gate_v3_test.pth'
        v3_mod.export_portable_checkpoint(v3_mod.ResUNetV2(width=8), good_ckpt, width=8, meta={'test': True})
        bad_metrics = Path(self.temp.name) / 'bad_metrics.json'
        bad_metrics.write_text(json.dumps({'review_zip_fp': False, 'masked_03_coverage': float('nan')}), encoding='utf-8')
        self.assertEqual(v3_mod.run_evaluate_gate(good_ckpt, metrics_json=bad_metrics), 1)

    def test_p0b_6_uncropped_framing_parity_shim_and_exterior_matte_halo_cleanup(self):
        from implementation.completion_runtime import model_contract

        # Clear caches before & after for test isolation.
        def _clear_caches():
            try:
                from implementation import automatic_covering as ac
                if hasattr(ac, '_ONNX_CACHE') and isinstance(ac._ONNX_CACHE, dict):
                    ac._ONNX_CACHE.clear()
            except ImportError:
                pass
        _clear_caches()
        self.addCleanup(_clear_caches)

        # 1) Uncropped portrait (<8% face_roi_fraction) emits framing_parity="uncropped_warning"
        #    and routes propose() through face-box crop-and-project-back shim cleanly.
        scene = np.full((256, 256, 3), (70, 82, 96), dtype=np.uint8)
        scene[96:136, 108:144] = (188, 148, 128)  # small 36x40 face (~2.2% of 256x256 canvas)
        scene_raw = api.png(scene)
        _, _, _, geom = api.restoration.prepare_crop(scene)
        meta = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(scene_raw),
            'result_file_sha256': api.sha(scene_raw),
            'restoration_applied': True,
            'preparation_applied': False,
            'geometry': geom,
        }
        api.admit_restoration(api.canonical({
            'metadata': meta,
            'original_input': api.restoration.url(scene_raw),
            'prepared_input': api.restoration.url(scene_raw),
            'result': api.restoration.url(scene_raw),
        }))

        with patch.object(api, '_locate_small_face_box', return_value=[108, 96, 36, 40]):
            prep = api.prepare(scene_raw, scene_raw, api.canonical(meta))
        sid = prep['session_id']
        self.assertIn('framing_parity', prep)
        fp = prep['framing_parity']
        self.assertEqual(fp['status'], 'uncropped_warning')
        self.assertLess(fp['face_roi_fraction'], 0.08)
        self.assertEqual(fp['crop_shim_box'], [108, 96, 36, 40])
        self.assertTrue(bool(fp['recommended_action']))

        seen_crop_rgbs = []

        def _fake_detect(crop_rgb, prob, base, obs, **_kw):
            seen_crop_rgbs.append(crop_rgb.copy())
            m = np.zeros((256, 256), dtype=np.uint8)
            m[120:180, 96:160] = 255  # centered lower-face mask in cropped 256x256 coordinates
            return m, {'auto_detected_pixels': int((m > 0).sum()), 'families_triggered': ['mask_or_scarf']}

        with patch('implementation.automatic_covering._load_onnx_sessions', return_value=object()), \
             patch('implementation.covering_detector.predict_in_process_v2', return_value=np.zeros((256, 256), dtype=np.float32)), \
             patch('implementation.automatic_covering.detect_face_covering', side_effect=_fake_detect):
            prop = api.propose(sid)

        self.assertEqual(len(seen_crop_rgbs), 1)
        self.assertEqual(seen_crop_rgbs[0].shape, (256, 256, 3))
        # Zoomed crop sees warm skin near center (proving shim cropped into [108, 96, 36, 40]!).
        self.assertGreater(float(seen_crop_rgbs[0][120:136, 120:136, 0].mean()), 150.0)
        prop_fp = prop['metadata']['framing_parity']
        self.assertTrue(prop_fp['crop_shim_applied'])
        self.assertIsInstance(prop_fp['crop_shim_rect'], list)
        self.assertEqual(len(prop_fp['crop_shim_rect']), 4)

        # Projected mask stays strictly inside the crop shim rect and input.png bytes remain untouched!
        prop_mask = api.read_png(base64.b64decode(prop['proposal_png'].split(',', 1)[1]), 'L')
        sx0, sy0, sx1, sy1 = prop_fp['crop_shim_rect']
        self.assertGreater(int((prop_mask[sy0:sy1, sx0:sx1] > 0).sum()), 0)
        outside_rect = np.ones((256, 256), dtype=bool)
        outside_rect[sy0:sy1, sx0:sx1] = False
        self.assertEqual(int((prop_mask[outside_rect] > 0).sum()), 0)
        self.assertEqual((api.SESSIONS[sid]['path'] / 'input.png').read_bytes(), scene_raw)

        # 2) Connected exterior #808080 matte halo cleanup (|pixel - 128| <= 8) cleans drifted
        #    exterior halo rings while NEVER touching disconnected interior facial pixels even at (128,128,128)!
        full_bg_rgb = np.full((256, 256, 3), (34, 62, 92), dtype=np.uint8)
        full_bg_rgb[64:196, 64:192] = (182, 146, 126)  # face
        full_bg_rgb[120:130, 120:130] = (128, 128, 128)  # interior neutral gray shadow/beard patch!

        iso_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
        iso_rgb[64:196, 64:192] = full_bg_rgb[64:196, 64:192]
        # Drifted matte-ring halo (|pixel - 128| = 6 <= 8) on exterior jaw border!
        iso_rgb[62:64, 64:192] = (134, 128, 122)
        iso_rgb[196:198, 64:192] = (122, 128, 134)

        iso_raw = api.png(iso_rgb)
        full_bg_raw = api.png(full_bg_rgb)
        _, _, _, geom2 = api.restoration.prepare_crop(iso_rgb)
        meta2 = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(iso_raw),
            'result_file_sha256': api.sha(iso_raw),
            'restoration_applied': True,
            'preparation_applied': False,
            'geometry': geom2,
        }
        api.admit_restoration(api.canonical({
            'metadata': meta2,
            'original_input': api.restoration.url(iso_raw),
            'prepared_input': api.restoration.url(iso_raw),
            'result': api.restoration.url(iso_raw),
            'full_background_result': api.restoration.url(full_bg_raw),
        }))
        sid2 = api.prepare(iso_raw, iso_raw, api.canonical(meta2))['session_id']
        mask2 = np.zeros((256, 256), dtype=np.uint8)
        mask2[140:204, 88:168] = 255  # overlaps jaw + exterior drifted halo (y=196..204)
        mask2_raw = api.png(mask2)
        rev2 = api.review(sid2, mask2_raw)

        out2 = Path(self.temp.name) / 'p0b-halo-out'
        out2.mkdir()
        comp2 = iso_rgb.copy()
        comp2[140:196, 88:168] = (184, 148, 128)      # completed chin skin inside face
        comp2[196:204, 88:168] = (133, 126, 123)      # drifted #808080 halo (drift=5 <= 8) inside mask connected to exterior!
        comp2_f = comp2.astype(np.float32) / np.float32(255)
        comp2_rep = np.rint(comp2_f * np.float32(255)).clip(0, 255).astype(np.uint8)
        comp2_rep[mask2 == 0] = iso_rgb[mask2 == 0]
        (out2 / 'completion.png').write_bytes(api.png(comp2_rep))
        np.save(out2 / 'raw.npy', comp2_f, allow_pickle=False)
        np.savez_compressed(
            out2 / 'stages.npz',
            input_rgb=iso_rgb,
            removal_mask=(mask2 // 255).astype(np.uint8),
            completed_rgb=comp2_f,
            output_rgb=comp2_rep,
        )
        cmeta2 = {
            **model_contract(),
            'neural_calls': 1,
            'output_pins': {},
            'source_pins': {'input': {'sha256': api.sha(iso_raw)}, 'mask': {'sha256': api.sha(mask2_raw)}},
        }
        (out2 / 'receipt.json').write_bytes(api.canonical(cmeta2))
        cres2 = {
            'png_path': str(out2 / 'completion.png'),
            'raw_path': str(out2 / 'raw.npy'),
            'stages_path': str(out2 / 'stages.npz'),
            'metadata': cmeta2,
        }
        with patch.object(api, 'run_worker', return_value=(out2, cres2, {'seconds': 0.02, 'active_owned_processes': 0})):
            gen2 = api.generate(sid2, mask2_raw, rev2['review_id'], True, True)

        alt2 = api.read_png(base64.b64decode(gen2['full_background_result'].split(',', 1)[1]), 'RGB')
        # Exterior drifted halo outside mask (y=62) AND inside mask (y=200) are BOTH cleaned to full_bg (34, 62, 92)!
        self.assertTrue(np.array_equal(alt2[62, 128], (34, 62, 92)))
        self.assertTrue(np.array_equal(alt2[200, 128], (34, 62, 92)))
        # Interior facial skin & disconnected interior (128,128,128) shadow patch stay 100% untouched!
        self.assertTrue(np.array_equal(alt2[125, 125], (128, 128, 128)))
        self.assertTrue(np.array_equal(alt2[160, 128], comp2_rep[160, 128]))

    def test_v038_crop_shim_recomputes_visibility_and_reports_observed_clipping(self):
        from implementation.runtime import prepare_crop

        # Wide letterboxed 128x256 scene -> observed is False for y < 64 and y >= 192.
        wide_native = np.full((128, 256, 3), (42, 68, 96), dtype=np.uint8)
        wide_native[2:42, 108:144] = (188, 148, 126)  # small face right against top observed edge (y=66..106 in 256)
        scene, obs, _, geom = prepare_crop(wide_native)
        self.assertFalse(bool(obs[50, 128]))
        self.assertTrue(bool(obs[70, 128]))
        native_raw = api.png(wide_native)
        scene_raw = api.png(scene)
        meta = {
            'model': 'v3',
            'selection': 'preconditioned_v34_codeformer',
            'uploaded_bytes_sha256': api.sha(native_raw),
            'selected_input_sha256': api.sha(native_raw),
            'result_file_sha256': api.sha(scene_raw),
            'restoration_applied': True,
            'preparation_applied': False,
            'geometry': geom,
        }
        api.admit_restoration(api.canonical({
            'metadata': meta,
            'original_input': api.restoration.url(scene_raw),
            'prepared_input': api.restoration.url(scene_raw),
            'result': api.restoration.url(scene_raw),
        }))
        small_roi = np.zeros((256, 256), dtype=bool)
        small_roi[66:106, 108:144] = True
        small_geo = {
            'face_roi': small_roi,
            'bands': {'eyes': (108, 72, 144, 84), 'nose': (114, 84, 138, 94), 'mouth': (114, 94, 138, 106)},
            'source': '2d106det_hull',
        }
        with patch('implementation.completion_runtime.compute_face_roi_geometry', return_value=small_geo), \
             patch.object(api, '_locate_small_face_box', return_value=[108, 66, 36, 40]):
            prep = api.prepare(native_raw, scene_raw, api.canonical(meta))
        sid = prep['session_id']
        self.assertEqual(prep['framing_parity']['status'], 'uncropped_warning')

        # Shimmed detector returns a mask extending to y=0 in crop space (landing on ~observed y < 64 after projection)
        # AND a deliberately stale pre-shim visibility claiming 99% blocked!
        def _fake_detect_stale(crop_rgb, prob, base, obs_crop, **_kw):
            m = np.zeros((256, 256), dtype=np.uint8)
            m[0:150, 64:192] = 255
            return m, {
                'auto_detected_pixels': int((m > 0).sum()),
                'families_triggered': ['mask_or_scarf'],
                'visibility': {
                    'rejected': True,
                    'face_covered_fraction': 0.99,
                    'face_roi_occlusion_pct': 99.0,
                    'coverage_tier': 'blocked',
                    'rejection_reason': 'stale_pre_shim_visibility',
                    'obliterated_features': ['eyes', 'nose', 'mouth'],
                },
            }

        with patch('implementation.automatic_covering._load_onnx_sessions', return_value=object()), \
             patch('implementation.covering_detector.predict_in_process_v2', return_value=np.zeros((256, 256), dtype=np.float32)), \
             patch('implementation.automatic_covering.detect_face_covering', side_effect=_fake_detect_stale):
            prop = api.propose(sid)

        prop_fp = prop['metadata']['framing_parity']
        self.assertTrue(prop_fp['crop_shim_applied'])
        self.assertGreater(int(prop_fp['crop_shim_clipped_px']), 0)
        vis = prop['metadata']['visibility']
        self.assertGreater(int(vis['crop_shim_clipped_px']), 0)
        self.assertIn('crop_shim_clipped_warning', vis)
        # Must NOT reuse stale 99.0% / 'blocked' pre-shim visibility; must recompute against delivered mask!
        self.assertLess(float(prop['metadata']['face_roi_occlusion_pct']), 99.0)
        self.assertNotEqual(prop['metadata']['coverage_tier'], 'blocked')
        self.assertEqual(prop['metadata']['auto_covering']['pre_shim_visibility']['coverage_tier'], 'blocked')
        # Delivered mask must remain strictly zero outside observed bounds.
        prop_mask = api.read_png(base64.b64decode(prop['proposal_png'].split(',', 1)[1]), 'L')
        self.assertEqual(int((prop_mask[~obs] > 0).sum()), 0)
        self.assertGreater(int((prop_mask[obs] > 0).sum()), 0)

        # Negative test: _locate_small_face_box detector failure logs a structured warning and returns None.
        with (
            patch('implementation.capture_worker.scan_face_records', side_effect=RuntimeError('synthetic detector err')),
            self.assertLogs('implementation.completion_api', level='WARNING') as cm_loc,
        ):
            self.assertIsNone(api._locate_small_face_box(scene))
        self.assertTrue(any('_locate_small_face_box fallback' in m for m in cm_loc.output))


if __name__=='__main__': unittest.main()
