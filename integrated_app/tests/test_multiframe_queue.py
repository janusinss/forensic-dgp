"""Unit & integration tests for multi-frame face staging, single-worker FIFO queue, Best-Frame ranking, and multi-item Audit ZIP."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
import threading
import unittest
from unittest import mock
import zipfile

import cv2
from fastapi import HTTPException
import numpy as np
from PIL import Image
from starlette.requests import Request

from implementation import app as controller
from implementation import capture_api
from implementation import queue_api as qa
from implementation import runtime as r1_runtime
from implementation.preparation import png as encode_png

REPO_ROOT = Path(__file__).resolve().parents[2]
FILIPINO_KN95_SHOT = (
    REPO_ROOT / "test_outputs" / "filipino (2).png"
    if (REPO_ROOT / "test_outputs" / "filipino (2).png").is_file()
    else REPO_ROOT / "test_outputs" / "v1" / "filipino (2).png"
)


def _sharp_face(h: int = 128, w: int = 128, seed: int = 1) -> np.ndarray:
    yy, xx = np.indices((h, w), dtype=np.float32)
    r = np.clip(148 + 28 * np.sin(xx * (0.52 + 0.05 * seed)) + 20 * np.cos(yy * 0.50), 40, 220)
    g = np.clip(124 + 24 * np.cos(xx * 0.49) + 16 * np.sin(yy * 0.55), 35, 210)
    b = np.clip(104 + 20 * np.sin((xx + yy) * 0.47), 30, 200)
    img = np.stack([r, g, b], axis=-1).astype(np.uint8)
    cv2.circle(img, (w // 3, h // 2), max(2, w // 12), (24, 22, 20), -1)
    cv2.circle(img, (2 * w // 3, h // 2), max(2, w // 12), (24, 22, 20), -1)
    cv2.line(img, (w // 3, (3 * h) // 4), (2 * w // 3, (3 * h) // 4), (55, 36, 36), max(1, h // 40))
    return img


def _make_fast_forward(
    *,
    order_seen: list[int] | None = None,
    concurrency_stats: dict | None = None,
    hold_first_started: threading.Event | None = None,
    hold_first_release: threading.Event | None = None,
):
    lock = threading.Lock()
    counter = {"active": 0, "max": 0, "n": 0}

    def _fake_forward(sel_bytes: bytes, _model: str):
        with lock:
            idx = counter["n"]
            counter["n"] += 1
            counter["active"] += 1
            counter["max"] = max(counter["max"], counter["active"])
            if order_seen is not None:
                order_seen.append(idx)
            if concurrency_stats is not None:
                concurrency_stats["max_concurrent"] = counter["max"]
        if idx == 0 and hold_first_started is not None and hold_first_release is not None:
            hold_first_started.set()
            hold_first_release.wait(timeout=8.0)
        try:
            arr256, _, _, _ = r1_runtime.prepare_crop(controller.decode_original(sel_bytes))
            buf = io.BytesIO()
            np.save(buf, arr256.astype(np.float32) / np.float32(255.0), allow_pickle=False)
            return buf.getvalue(), encode_png(arr256), {"mock": True}
        finally:
            with lock:
                counter["active"] -= 1

    return _fake_forward


class MultiFrameQueueTests(unittest.TestCase):
    def setUp(self):
        qa.QUEUE_MANAGER.reset_for_tests()

    def tearDown(self):
        qa.QUEUE_MANAGER.reset_for_tests()

    def test_cross_frame_crop_token_staging_precheck_pills_and_capture_snapshot_persistence(self):
        # Stage an optimal video frame crop, a <=23px tiny video frame crop, and a picture crop.
        opt_bytes = encode_png(_sharp_face(128, 128, 1))
        tiny_bytes = encode_png(_sharp_face(20, 20, 2))
        blur_raw = cv2.GaussianBlur(_sharp_face(128, 128, 3), (15, 15), 5.0)
        blur_bytes = encode_png(blur_raw)

        s_opt = qa.QUEUE_MANAGER.stage_crop(
            opt_bytes,
            source_type="video_frame",
            frame_index=1,
            timestamp_sec=4.2,
            face_number=1,
            bbox=[10, 12, 96, 108],
            landmarks_5pt=[[35.0, 48.0], [72.0, 48.0], [54.0, 68.0], [40.0, 88.0], [68.0, 88.0]],
            subject_group="Subject A",
        )
        s_tiny = qa.QUEUE_MANAGER.stage_crop(
            tiny_bytes,
            source_type="video_frame",
            frame_index=2,
            timestamp_sec=9.8,
            face_number=1,
            subject_group="Subject A",
        )
        s_blur = qa.QUEUE_MANAGER.stage_crop(
            blur_bytes,
            source_type="picture",
            face_label="Picture • Face 2",
        )

        self.assertEqual(s_opt["neural_calls"], 0)
        self.assertEqual(s_opt["face_label"], "00:04.2 \u2022 Face 1")
        self.assertEqual(s_opt["precheck_pill"]["label"], "Optimal")
        self.assertEqual(s_opt["subject_group"], "Subject A")
        self.assertEqual(len(s_opt["landmarks_5pt"]), 5)
        self.assertTrue(s_opt["thumbnail"].startswith("data:image/png;base64,"))

        self.assertEqual(s_tiny["precheck_pill"]["label"], "<=23 px")
        self.assertEqual(s_tiny["precheck_pill"]["tone"], "danger")
        self.assertEqual(s_tiny["face_label"], "00:09.8 \u2022 Face 1")

        self.assertEqual(s_blur["precheck_pill"]["label"], "Advisory")
        self.assertEqual(s_blur["precheck_pill"]["tone"], "warning")

        # Verify matte-white KN95 mask glare exclusion stays intact inside zero-neural pre-check.
        if FILIPINO_KN95_SHOT.is_file():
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
            nat = crop[:, int(nx[0]) : int(nx[-1]) + 1] if len(nx) else crop
            s_kn95 = qa.QUEUE_MANAGER.stage_crop(encode_png(nat), source_type="picture", face_label="KN95 Check")
            self.assertNotIn("behind_glass_glare", s_kn95["operating_condition"]["advisory_codes"])

        # Snapshot capture evidence survives clearing capture_api.CROPS (simulating scrubbing away).
        fake_ev = {
            "capture/frame.png": encode_png(_sharp_face(200, 200, 5)),
            "capture/crop.png": opt_bytes,
            "capture/metadata.json": json.dumps(
                {"capture_id": "cap-snap-1", "source_time": 12.5, "rectangle": [20, 20, 128, 128]}
            ).encode("utf-8"),
        }
        with mock.patch.object(capture_api, "evidence_for_crop", return_value=fake_ev):
            s_cap = qa.QUEUE_MANAGER.stage_crop(
                opt_bytes,
                source_type="video_frame",
                capture_id="cap-snap-1",
                capture_owner="tok",
            )
        self.assertEqual(s_cap["timestamp_sec"], 12.5)
        with mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()):
            # Even if capture_api.evidence_for_crop would fail now, snapshotted evidence succeeds!
            with mock.patch.object(
                capture_api, "evidence_for_crop", side_effect=AssertionError("must use snapshotted capture evidence")
            ):
                run = qa.QUEUE_MANAGER.enqueue_items(
                    qa.EnqueueRequest(
                        items=[qa.EnqueueItemSpec(crop_token=s_cap["crop_token"])],
                        restoration="on",
                        preparation_mode="bypass",
                    )
                )
                self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))
                final_st = qa.QUEUE_MANAGER.get_run_status(run["run_id"], include_results=True)
                self.assertEqual(final_st["status"], "done")
                self.assertEqual(final_st["completed_count"], 1)

    def test_strict_fifo_sequential_execution_enqueue_while_running_and_nonblocking_inspect(self):
        s1 = qa.QUEUE_MANAGER.stage_crop(encode_png(_sharp_face(128, 128, 1)), source_type="video_frame", frame_index=1, timestamp_sec=2.0)
        s2 = qa.QUEUE_MANAGER.stage_crop(encode_png(_sharp_face(128, 128, 2)), source_type="video_frame", frame_index=2, timestamp_sec=5.5)
        s3 = qa.QUEUE_MANAGER.stage_crop(encode_png(_sharp_face(128, 128, 3)), source_type="picture", face_label="Added Live")

        order_seen: list[int] = []
        conc = {"max_concurrent": 0}
        started = threading.Event()
        release = threading.Event()
        fwd = _make_fast_forward(
            order_seen=order_seen,
            concurrency_stats=conc,
            hold_first_started=started,
            hold_first_release=release,
        )

        class _MemUp:
            def __init__(self, b: bytes, fn: str = "extra.png"):
                self._b = b
                self.filename = fn

            async def read(self, n: int = -1):
                return self._b if n < 0 else self._b[:n]

        with mock.patch.object(controller, "one_forward", side_effect=fwd):
            run = qa.QUEUE_MANAGER.enqueue_items(
                qa.EnqueueRequest(
                    items=[
                        qa.EnqueueItemSpec(crop_token=s1["crop_token"]),
                        qa.EnqueueItemSpec(crop_token=s2["crop_token"]),
                    ],
                    restoration="on",
                    preparation_mode="bypass",
                )
            )
            run_id = run["run_id"]
            self.assertTrue(started.wait(timeout=5.0), "FIFO worker should start item 1 immediately")
            self.assertTrue(controller.is_workspace_busy())

            # While item 1 is running inside V3.4 LOCK, Step 1 /inspect remains non-blocking!
            insp = asyncio.run(controller.inspect(_MemUp(encode_png(_sharp_face(96, 96, 4))), scan_faces=False))
            self.assertEqual(insp["neural_calls"], 0)
            self.assertEqual((insp["width"], insp["height"]), (96, 96))

            # Append item 3 directly into the active run while item 1 is running.
            appended = qa.QUEUE_MANAGER.enqueue_items(
                qa.EnqueueRequest(
                    run_id=run_id,
                    items=[qa.EnqueueItemSpec(crop_token=s3["crop_token"])],
                )
            )
            self.assertEqual(appended["total_count"], 3)
            self.assertEqual(len(appended["added_item_ids"]), 1)

            release.set()
            self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))

        self.assertEqual(conc["max_concurrent"], 1, "CPU RAM guardrail violated: concurrent V3.4 workers > 1")
        self.assertEqual(order_seen, [0, 1, 2])
        final_st = qa.QUEUE_MANAGER.get_run_status(run_id)
        self.assertEqual(final_st["status"], "done")
        self.assertEqual(final_st["completed_count"], 3)
        self.assertFalse(controller.is_workspace_busy())

    def test_remove_item_and_cancel_pending_preserve_active_and_completed(self):
        tokens = [
            qa.QUEUE_MANAGER.stage_crop(encode_png(_sharp_face(112, 112, i)), source_type="video_frame", frame_index=i, timestamp_sec=float(i))["crop_token"]
            for i in range(1, 5)
        ]
        started = threading.Event()
        release = threading.Event()
        order_seen: list[int] = []
        fwd = _make_fast_forward(order_seen=order_seen, hold_first_started=started, hold_first_release=release)

        with mock.patch.object(controller, "one_forward", side_effect=fwd):
            run = qa.QUEUE_MANAGER.enqueue_items(
                qa.EnqueueRequest(
                    items=[qa.EnqueueItemSpec(crop_token=t) for t in tokens],
                    restoration="on",
                    preparation_mode="bypass",
                )
            )
            run_id = run["run_id"]
            item_ids = run["added_item_ids"]
            self.assertTrue(started.wait(timeout=5.0))

            # Cannot remove the currently running item.
            with self.assertRaises(HTTPException) as run_err:
                qa.QUEUE_MANAGER.remove_item(run_id, item_ids[0])
            self.assertEqual(run_err.exception.status_code, 409)

            # Remove queued item 2 cleanly.
            after_rm = qa.QUEUE_MANAGER.remove_item(run_id, item_ids[1])
            self.assertEqual(after_rm["cancelled_count"], 1)

            # Cancel remaining queued items 3 & 4 without affecting running item 1.
            after_cancel = qa.QUEUE_MANAGER.cancel_pending(run_id)
            self.assertEqual(after_cancel["cancelled_count"], 3)

            release.set()
            self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))

        self.assertEqual(order_seen, [0])
        st = qa.QUEUE_MANAGER.get_run_status(run_id)
        self.assertEqual(st["completed_count"], 1)
        self.assertEqual(st["cancelled_count"], 3)
        self.assertIsNone(st["best_item_id"], "Best Frame badge requires >= 2 completed items")

        # Completed item cannot be removed after finishing.
        with self.assertRaises(HTTPException) as done_err:
            qa.QUEUE_MANAGER.remove_item(run_id, item_ids[0])
        self.assertEqual(done_err.exception.status_code, 409)

    def test_best_frame_ranking_and_multi_item_audit_zip_integrity(self):
        # Optimal sharp capture vs <=23px tiny capture vs blurred advisory capture.
        s_tiny = qa.QUEUE_MANAGER.stage_crop(
            encode_png(_sharp_face(20, 20, 1)),
            source_type="video_frame",
            frame_index=1,
            timestamp_sec=1.5,
            subject_group="Subject A",
        )
        s_opt = qa.QUEUE_MANAGER.stage_crop(
            encode_png(_sharp_face(144, 144, 2)),
            source_type="video_frame",
            frame_index=2,
            timestamp_sec=4.2,
            subject_group="Subject A",
        )
        s_blur = qa.QUEUE_MANAGER.stage_crop(
            encode_png(cv2.GaussianBlur(_sharp_face(128, 128, 3), (17, 17), 6.0)),
            source_type="video_frame",
            frame_index=3,
            timestamp_sec=8.9,
            subject_group="Subject A",
        )

        with mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()):
            run = qa.QUEUE_MANAGER.enqueue_items(
                qa.EnqueueRequest(
                    items=[
                        qa.EnqueueItemSpec(crop_token=s_tiny["crop_token"]),
                        qa.EnqueueItemSpec(crop_token=s_opt["crop_token"]),
                        qa.EnqueueItemSpec(crop_token=s_blur["crop_token"]),
                    ],
                    restoration="on",
                    preparation_mode="bypass",
                )
            )
            run_id = run["run_id"]
            self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))

        st = qa.QUEUE_MANAGER.get_run_status(run_id, include_results=True)
        self.assertEqual(st["completed_count"], 3)
        opt_item_id = run["added_item_ids"][1]
        self.assertEqual(st["best_item_id"], opt_item_id, "Optimal sharp frame must rank #1 Best Frame")
        self.assertTrue(st["items"][1]["is_best_frame"])
        self.assertFalse(st["items"][0]["is_best_frame"])

        # Direct unit check of ranking tie-break on alignment route: aligned_5pt > roll_only > unaligned_fallback.
        sc_aligned = qa.compute_best_frame_score({
            "operating_condition": {"tier": "optimal", "advisory_codes": []},
            "r1_ffhq_alignment": {"route": "aligned_5pt"},
            "output_diagnostics": {"before": {"blur_variance": 40.0}},
        })
        sc_roll = qa.compute_best_frame_score({
            "operating_condition": {"tier": "optimal", "advisory_codes": []},
            "r1_ffhq_alignment": {"route": "roll_only"},
            "output_diagnostics": {"before": {"blur_variance": 40.0}},
        })
        sc_fallback = qa.compute_best_frame_score({
            "operating_condition": {"tier": "optimal", "advisory_codes": []},
            "r1_ffhq_alignment": {"route": "unaligned_fallback"},
            "output_diagnostics": {"before": {"blur_variance": 40.0}},
        })
        self.assertGreater(sc_aligned, sc_roll)
        self.assertGreater(sc_roll, sc_fallback)

        # Verify compact multi-item Audit ZIP structure, single comparison table, timestamps, and SHA-256 manifest.
        zbytes, zname = qa.QUEUE_MANAGER.build_run_bundle(run_id)
        self.assertTrue(zname.endswith(".zip"))
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("manifest.json", names)
            self.assertIn("comparison_table.png", names)
            self.assertFalse(any(n.startswith("survey_ready/") for n in names))
            self.assertFalse(any(n.startswith("contact_sheets/") for n in names))
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertEqual(manifest["policy"], "forensic-dgp-multi-frame-audit-v1")
            self.assertEqual(manifest["layout"], "compact-v2")
            self.assertEqual(manifest["comparison_table"], "comparison_table.png")
            self.assertEqual(manifest["completed_count"], 3)
            self.assertEqual(manifest["best_item_id"], opt_item_id)
            self.assertEqual([it["timestamp_sec"] for it in manifest["items"]], [1.5, 4.2, 8.9])
            self.assertEqual([it["frame_index"] for it in manifest["items"]], [1, 2, 3])
            restored_pngs = sorted(n for n in names if n.startswith("restored/") and n.endswith(".png"))
            self.assertEqual(len(restored_pngs), 3)
            self.assertTrue(any(n.endswith("_BEST.png") for n in restored_pngs))
            for it in manifest["items"]:
                self.assertIn("operating_condition", it)
                for req_key in ("restored", "before", "prepared", "record"):
                    self.assertIn(req_key, it["files"])
                    self.assertIn(it["files"][req_key]["path"], names)
            for arc, pin in manifest["sha256_manifest"].items():
                self.assertIn(arc, names)
                raw = zf.read(arc)
                self.assertEqual(len(raw), pin["bytes"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), pin["sha256"])

    def test_http_endpoints_and_cross_origin_protection(self):
        routes = {
            (r.path, tuple(sorted(r.methods))): r.endpoint
            for r in controller.app.routes
            if hasattr(r, "path") and hasattr(r, "methods") and r.path.startswith("/face/restoration/queue")
        }
        stage_ep = routes[("/face/restoration/queue/stage", ("POST",))]
        enqueue_ep = routes[("/face/restoration/queue/enqueue", ("POST",))]
        status_ep = routes[("/face/restoration/queue/{run_id}/status", ("GET",))]
        item_ep = routes[("/face/restoration/queue/{run_id}/items/{item_id}", ("GET",))]
        bundle_ep = routes[("/face/restoration/queue/{run_id}/bundle", ("GET",))]

        def _req(headers: dict[str, str] | None = None) -> Request:
            hdrs = [(b"host", b"127.0.0.1:8000")]
            for k, v in (headers or {}).items():
                hdrs.append((k.lower().encode("latin-1"), v.encode("latin-1")))
            return Request({"type": "http", "method": "POST", "path": "/", "headers": hdrs, "scheme": "http", "server": ("127.0.0.1", 8000)})

        class _MemUp:
            def __init__(self, b: bytes, fn: str = "face.png"):
                self._b = b
                self.filename = fn

            async def read(self, n: int = -1):
                return self._b if n < 0 else self._b[:n]

        crop_png = encode_png(_sharp_face(128, 128, 9))

        # Cross-origin POST rejected with 403.
        with self.assertRaises(HTTPException) as bad_err:
            asyncio.run(stage_ep(request=_req({"origin": "https://evil.example"}), file=_MemUp(crop_png)))
        self.assertEqual(bad_err.exception.status_code, 403)

        # Valid stage -> enqueue -> status -> item result -> bundle roundtrip.
        staged = asyncio.run(
            stage_ep(
                request=_req({"origin": "http://127.0.0.1:8000"}),
                file=_MemUp(crop_png),
                source_type="video_frame",
                frame_index=7,
                timestamp_sec=14.25,
                subject_group="Subject B",
            )
        )
        self.assertEqual(staged["neural_calls"], 0)
        self.assertEqual(staged["precheck_pill"]["label"], "Optimal")

        with mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()):
            enq = asyncio.run(
                enqueue_ep(
                    request=_req({"origin": "http://127.0.0.1:8000"}),
                    body=qa.EnqueueRequest(
                        items=[qa.EnqueueItemSpec(crop_token=staged["crop_token"])],
                        model="v3",
                        restoration="on",
                        preparation_mode="bypass",
                        include_bundle=True,
                    ),
                )
            )
            run_id = enq["run_id"]
            item_id = enq["added_item_ids"][0]
            self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))

        st_resp = status_ep(_req(), run_id)
        self.assertEqual(st_resp.status_code, 200)
        st_data = json.loads(st_resp.body.decode("utf-8"))
        self.assertEqual(st_data["completed_count"], 1)

        item_resp = item_ep(_req(), run_id, item_id)
        self.assertEqual(item_resp.status_code, 200)
        item_data = json.loads(item_resp.body.decode("utf-8"))
        self.assertTrue(item_data["result"]["result"].startswith("data:image/png;base64,"))

        zip_resp = bundle_ep(_req(), run_id)
        self.assertEqual(zip_resp.status_code, 200)
        self.assertEqual(zip_resp.media_type, "application/zip")
        with zipfile.ZipFile(io.BytesIO(zip_resp.body), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("manifest.json", names)
            self.assertIn("comparison_table.png", names)
            self.assertIn("diagnostic_summary.md", names)
            self.assertIn("diagnostic_summary.csv", names)
            self.assertTrue(any(n.startswith("restored/01_") and n.endswith(".png") for n in names))
            self.assertTrue(any(n.startswith("audit/01_") and n.endswith("/before.png") for n in names))
            self.assertTrue(any(n.startswith("audit/01_") and n.endswith("/prepared.png") for n in names))
            self.assertTrue(any(n.startswith("audit/01_") and n.endswith("/record.json") for n in names))

    def test_high_res_full_frame_ingestion_exif_and_diagonal_moire(self):
        # 1) Isolated crop decode_original MUST still reject > 1600px side!
        wide_buf = io.BytesIO()
        Image.new("RGB", (1700, 100), (110, 120, 130)).save(wide_buf, format="PNG")
        with self.assertRaises(ValueError):
            controller.decode_original(wide_buf.getvalue())

        # 2) Full-frame 3000x4000 EXIF Orientation=6 JPEG ingests cleanly in BOTH /inspect and /queue/stage.
        yy, xx = np.indices((2200, 3000), dtype=np.float32)
        hi_arr = np.stack([
            np.clip(125 + 35 * np.sin(xx * 0.01) + 20 * np.cos(yy * 0.012), 20, 235),
            np.clip(108 + 30 * np.cos(xx * 0.011) + 18 * np.sin(yy * 0.013), 20, 235),
            np.clip(92 + 25 * np.sin((xx + yy) * 0.009), 20, 235),
        ], axis=-1).astype(np.uint8)
        im_hi = Image.fromarray(hi_arr)
        exif = im_hi.getexif()
        exif[274] = 6  # Rotate 90 CW -> 2200x3000 portrait after EXIF transpose
        hi_buf = io.BytesIO()
        im_hi.save(hi_buf, format="JPEG", quality=85, exif=exif)
        hi_bytes = hi_buf.getvalue()

        class _MemUp:
            def __init__(self, b: bytes, fn: str = "phone_hi.jpg"):
                self._b = b
                self.filename = fn

            async def read(self, n: int = -1):
                return self._b if n < 0 else self._b[:n]

        insp = asyncio.run(controller.inspect(file=_MemUp(hi_bytes), scan_faces=False))
        self.assertEqual(insp["neural_calls"], 0)
        self.assertTrue(insp["downscaled_from_full_frame"])
        self.assertEqual(insp["original_source_size"], [2200, 3000])
        self.assertLessEqual(max(insp["width"], insp["height"]), 1600)
        self.assertGreater(insp["height"], insp["width"], "EXIF-6 transpose must preserve portrait orientation")

        staged_hi = qa.QUEUE_MANAGER.stage_crop(
            hi_bytes,
            source_type="picture",
            source_filename="phone_hi.jpg",
            picture_crop=[200, 300, 240, 240],
            bbox=[220, 320, 200, 200],
        )
        self.assertEqual(staged_hi["original_source_size"], [2200, 3000])
        self.assertTrue(staged_hi["downscaled_from_full_frame"])
        self.assertEqual(staged_hi["native_size"], [240, 240])
        self.assertEqual(staged_hi["source_filename"], "phone_hi.jpg")

        # 3) High-res 2400x3200 fine/diagonal LCD monitor-grid photo triggers screen_moire advisory cleanly!
        yy2, xx2 = np.indices((2000, 2600), dtype=np.float32)
        ang = np.deg2rad(19.0)
        u = xx2 * np.cos(ang) + yy2 * np.sin(ang)
        v = -xx2 * np.sin(ang) + yy2 * np.cos(ang)
        base = 115 + 32 * np.sin(xx2 * 0.007) + 22 * np.cos(yy2 * 0.008)
        grid = 20.0 * np.sin(2.0 * np.pi * u / 5.5) + 14.0 * np.sin(2.0 * np.pi * v / 5.5)
        m_arr = np.stack([
            np.clip(base + grid, 0, 255),
            np.clip(base - 8 + 0.9 * grid, 0, 255),
            np.clip(base - 14 + 0.85 * grid, 0, 255),
        ], axis=-1).astype(np.uint8)
        m_buf = io.BytesIO()
        Image.fromarray(m_arr).save(m_buf, format="JPEG", quality=92)
        m_bytes = m_buf.getvalue()

        staged_m = qa.QUEUE_MANAGER.stage_crop(
            m_bytes,
            source_type="picture",
            source_filename="monitor_recapture.jpg",
        )
        self.assertIn("screen_moire", staged_m["operating_condition"]["advisory_codes"])
        self.assertEqual(staged_m["operating_condition"]["tier"], "out_of_scope_warning")
        self.assertEqual(staged_m["precheck_pill"]["label"], "Advisory")

    def test_batch_photo_staging_and_collective_diagnostic_zip_contents(self):
        from implementation import capture_api

        # Upload 3 diverse photos: 1 sharp full-frame (with 1 detected face), 1 tiny tight crop (<=23px),
        # and 1 blurred face (extreme_blur anomaly).
        full_img = encode_png(_sharp_face(200, 200, 5))
        tiny_img = encode_png(_sharp_face(20, 20, 6))
        blur_img = encode_png(cv2.GaussianBlur(_sharp_face(128, 128, 7), (21, 21), 8.0))

        def _fake_detect(pil_im):
            w, h = pil_im.size
            if w >= 180:
                return [{"box": [50, 40, 96, 110], "crop": [20, 10, 156, 170], "score": 0.92,
                         "landmarks": [[75.0, 80.0], [118.0, 80.0], [96.0, 105.0], [80.0, 128.0], [112.0, 128.0]]}]
            return []

        with mock.patch.object(capture_api, "detect_face_details", side_effect=_fake_detect):
            batch_res = qa.QUEUE_MANAGER.stage_batch_photos(
                [
                    ("cctv_sharp_01.png", full_img),
                    ("cctv_tiny_02.png", tiny_img),
                    ("cctv_blur_03.png", blur_img),
                ],
                subject_group="Batch Test",
            )

        self.assertEqual(batch_res["neural_calls"], 0)
        self.assertEqual(batch_res["files_processed"], 3)
        self.assertEqual(batch_res["errors"], [])
        self.assertEqual(len(batch_res["staged"]), 3)
        self.assertEqual(batch_res["staged"][0]["source_filename"], "cctv_sharp_01.png")
        self.assertEqual(batch_res["staged"][1]["precheck_pill"]["label"], "<=23 px")
        self.assertEqual(batch_res["staged"][2]["precheck_pill"]["label"], "Advisory")

        # Run them sequentially through the FIFO queue and inspect the collective diagnostic ZIP.
        with mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()):
            enq = qa.QUEUE_MANAGER.enqueue_items(
                qa.EnqueueRequest(
                    items=[qa.EnqueueItemSpec(crop_token=s["crop_token"]) for s in batch_res["staged"]],
                    restoration="on",
                    preparation_mode="bypass",
                )
            )
            run_id = enq["run_id"]
            self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))

        zbytes, _ = qa.QUEUE_MANAGER.build_run_bundle(run_id)
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            names = set(zf.namelist())
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertIn("comparison_table.png", names)
            self.assertIn("diagnostic_summary.md", names)
            self.assertIn("diagnostic_summary.csv", names)
            self.assertFalse(any(n.startswith("survey_ready/") for n in names))
            self.assertFalse(any(n.startswith("contact_sheets/") for n in names))

            # Verify single comparison table is a valid high-legibility PNG image.
            with Image.open(io.BytesIO(zf.read("comparison_table.png"))) as cs_im:
                self.assertGreaterEqual(cs_im.width, 800)
                self.assertGreaterEqual(cs_im.height, 400)

            # Verify diagnostic_summary.md includes all filenames & flags anomalies.
            md_text = zf.read("diagnostic_summary.md").decode("utf-8")
            self.assertIn("cctv_sharp_01.png", md_text)
            self.assertIn("cctv_tiny_02.png", md_text)
            self.assertIn("cctv_blur_03.png", md_text)
            self.assertIn("Needs Review / Anomalies", md_text)
            self.assertIn("native_width<=23px", md_text)
            self.assertIn("severe_blur", md_text)

            # Verify diagnostic_summary.csv has header + 3 rows.
            csv_lines = zf.read("diagnostic_summary.csv").decode("utf-8").strip().splitlines()
            self.assertEqual(len(csv_lines), 4)

            # Verify compact restored/ + audit/01..03/ artifacts and consolidated record.json.
            restored_files = sorted(n for n in names if n.startswith("restored/") and n.endswith(".png"))
            self.assertEqual(len(restored_files), 3)
            self.assertTrue(any(n.endswith("_BEST.png") for n in restored_files))
            records = []
            for it in manifest["items"]:
                for req in ("restored", "before", "prepared", "record"):
                    self.assertIn(req, it["files"])
                    self.assertIn(it["files"][req]["path"], names)
                records.append(json.loads(zf.read(it["files"]["record"]["path"]).decode("utf-8")))
            c1, c2 = records[0], records[1]
            self.assertEqual(c1["source_filename"], "cctv_sharp_01.png")
            self.assertEqual(c2["source_filename"], "cctv_tiny_02.png")
            self.assertEqual(c2["group"], "out_of_scope")
            self.assertTrue(len(c2["advisory_banner"]) > 0)

            # Verify 100% SHA-256 integrity across ALL files listed in sha256_manifest.
            for arc, pin in manifest["sha256_manifest"].items():
                self.assertIn(arc, names)
                raw = zf.read(arc)
                self.assertEqual(len(raw), pin["bytes"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), pin["sha256"])

    def test_step5_highres_and_batch_queue_item_prepare_succeeds(self):
        from implementation import completion_api

        # High-res 1536x2048 full-frame JPEG (like item_23) -> queue restore -> Step 5 prepare().
        yy, xx = np.indices((2048, 1536), dtype=np.float32)
        hi = np.stack([
            np.clip(122 + 30 * np.sin(xx * 0.015) + 20 * np.cos(yy * 0.012), 20, 235),
            np.clip(104 + 28 * np.cos(xx * 0.013) + 18 * np.sin(yy * 0.011), 20, 235),
            np.clip(90 + 24 * np.sin((xx + yy) * 0.01), 20, 235),
        ], axis=-1).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(hi).save(buf, format="JPEG", quality=88)
        hi_bytes = buf.getvalue()

        # Stage a face crop inside the 1200x1600 working canvas (matching 1536x2048 -> 1200x1600).
        staged = qa.QUEUE_MANAGER.stage_crop(
            hi_bytes,
            source_type="picture",
            source_filename="highres_masked_item23.jpg",
            picture_crop=[300, 400, 380, 400],
            bbox=[340, 440, 300, 320],
        )

        with mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()):
            enq = qa.QUEUE_MANAGER.enqueue_items(
                qa.EnqueueRequest(
                    items=[qa.EnqueueItemSpec(crop_token=staged["crop_token"])],
                    restoration="on",
                    preparation_mode="bypass",
                    include_bundle=False,
                )
            )
            run_id = enq["run_id"]
            item_id = enq["added_item_ids"][0]
            self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))

        item_payload = qa.QUEUE_MANAGER.get_item_result(run_id, item_id)
        res = item_payload["result"]
        meta_bytes = completion_api.canonical(res["metadata"])
        result_png = completion_api.from_url(res["result"], "data:image/png;base64,", completion_api.MAX_PNG)
        orig256_png = completion_api.from_url(res["original_input"], "data:image/png;base64,", completion_api.MAX_PNG)

        # 1) Calling Step 5 prepare() with raw 1536x2048 original MUST succeed (no 1600-side error!).
        prep_hi = completion_api.prepare(hi_bytes, result_png, meta_bytes)
        self.assertIn("session_id", prep_hi)
        self.assertEqual(len(prep_hi["bounds"]), 4)

        # 2) Calling Step 5 prepare() from batch review using 256-PNG placeholder MUST also succeed via server admission!
        prep_q = completion_api.prepare(orig256_png, result_png, meta_bytes)
        self.assertIn("session_id", prep_q)
        self.assertEqual(prep_q["bounds"], prep_hi["bounds"])

    def test_batch_hygiene_nms_confidence_and_best_frame_tiebreak(self):
        from implementation import capture_api

        full_img = encode_png(_sharp_face(640, 640, 11))
        no_face_scene = encode_png(_sharp_face(600, 640, 12))

        def _fake_detect(pil_im):
            if pil_im.size == (640, 640):
                return [
                    # High-confidence primary face
                    {"box": [120, 100, 140, 160], "crop": [80, 60, 220, 240], "score": 0.91},
                    # Overlapping duplicate (IoU > 0.35 / nested duplicate like Items 16 & 17)
                    {"box": [125, 110, 110, 130], "crop": [95, 80, 170, 190], "score": 0.72},
                    # Low-confidence non-face desk clutter (like Item 03)
                    {"box": [420, 380, 120, 140], "crop": [390, 350, 180, 200], "score": 0.35},
                ]
            return []

        with mock.patch.object(capture_api, "detect_face_details", side_effect=_fake_detect):
            res = qa.QUEUE_MANAGER.stage_batch_photos(
                [
                    ("crowd_dedup.png", full_img),
                    ("empty_desk_scene.png", no_face_scene),
                ]
            )

        # Only the 1 confident, deduplicated face is staged; clutter & empty >512px scene skipped!
        self.assertEqual(len(res["staged"]), 1)
        self.assertEqual(res["staged"][0]["bbox"], [120, 100, 140, 160])
        self.assertEqual(len(res["errors"]), 1)
        self.assertIn("empty_desk_scene.png", res["errors"][0]["filename"])

        # Best Frame tie-break: high-confidence frontal aligned face beats moire-inflated lower-conf face!
        item01_like = {
            "operating_condition": {"tier": "out_of_scope_warning", "advisory_codes": ["screen_moire"], "missing_features": []},
            "r1_ffhq_alignment": {"route": "aligned_5pt", "confidence": 0.66, "yaw_proxy": 0.15, "reproj_err_px": 2.4},
            "output_diagnostics": {"before": {"blur_variance": 468.9}, "prepared": {"blur_variance": 362.9}},
        }
        item24_like = {
            "operating_condition": {"tier": "out_of_scope_warning", "advisory_codes": ["screen_moire"], "missing_features": []},
            "r1_ffhq_alignment": {"route": "aligned_5pt", "confidence": 0.94, "yaw_proxy": 0.05, "reproj_err_px": 0.8},
            "output_diagnostics": {"before": {"blur_variance": 213.6}, "prepared": {"blur_variance": 65.4}},
        }
        missing_feat_item = {
            "operating_condition": {
                "tier": "out_of_scope_warning",
                "advisory_codes": ["screen_moire", "missing_facial_features"],
                "missing_features": [{"feature": "left_eye", "status": "missing"}],
            },
            "r1_ffhq_alignment": {"route": "aligned_5pt", "confidence": 0.94, "yaw_proxy": 0.05, "reproj_err_px": 0.8},
            "output_diagnostics": {"before": {"blur_variance": 213.6}, "prepared": {"blur_variance": 65.4}},
        }
        self.assertGreater(qa.compute_best_frame_score(item24_like), qa.compute_best_frame_score(item01_like))
        self.assertGreater(qa.compute_best_frame_score(item24_like), qa.compute_best_frame_score(missing_feat_item))

    def test_multi_filter_per_face_queue_and_crop_token_prep_preview(self):
        import asyncio
        import csv

        face_bytes = encode_png(_sharp_face(160, 160, 17))
        staged = qa.QUEUE_MANAGER.stage_crop(
            face_bytes,
            source_type="picture",
            source_filename="cctv_face.png",
            face_label="Face 1",
            subject_group="Suspect A",
        )
        tok = staged["crop_token"]

        # 1) /face/restoration/prep-preview accepts staged crop_token with 0 neural calls
        prev_auto = asyncio.run(
            controller.prep_preview(
                file=None,
                crop_token=tok,
                prep_preset="auto",
                prep_strength=3.0,
            )
        )
        self.assertEqual(prev_auto["neural_calls"], 0)
        self.assertTrue(prev_auto["original_preview"].startswith("data:image/png;base64,"))
        self.assertTrue(prev_auto["prepared_preview"].startswith("data:image/png;base64,"))

        prev_pix = asyncio.run(
            controller.prep_preview(
                file=None,
                crop_token=tok,
                prep_preset="pixelate_degrid",
                prep_strength=4.0,
            )
        )
        self.assertEqual(prev_pix["neural_calls"], 0)
        self.assertEqual(prev_pix["preset"], "pixelate_degrid")
        self.assertAlmostEqual(prev_pix["strength"], 4.0, places=1)

        # 2) Enqueue 2 different Preparation filters for the SAME staged crop_token
        seen_calls = []
        orig_exec = controller._execute_restore_pipeline

        def _spy_exec(**kwargs):
            seen_calls.append((kwargs.get("prep_preset"), kwargs.get("prep_strength")))
            return orig_exec(**kwargs)

        with (
            mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()),
            mock.patch.object(controller, "_execute_restore_pipeline", side_effect=_spy_exec),
        ):
            run = qa.QUEUE_MANAGER.enqueue_items(
                qa.EnqueueRequest(
                    items=[
                        qa.EnqueueItemSpec(
                            crop_token=tok,
                            face_label="Face 1 · Auto",
                            subject_group="Suspect A",
                            prep_preset="auto",
                            prep_strength=3.0,
                        ),
                        qa.EnqueueItemSpec(
                            crop_token=tok,
                            face_label="Face 1 · Pixelate + Smooth (4.0)",
                            subject_group="Suspect A",
                            prep_preset="pixelate_degrid",
                            prep_strength=4.0,
                        ),
                    ],
                    restoration="auto",
                    preparation_mode="automatic",
                    include_bundle=False,
                    prep_preset="auto",
                    prep_strength=3.0,
                )
            )
            self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))

        self.assertEqual(seen_calls, [("auto", 3.0), ("pixelate_degrid", 4.0)])
        snap = qa.QUEUE_MANAGER.get_run_status(run["run_id"], include_results=False)
        self.assertEqual(snap["status"], "done")
        self.assertEqual(snap["completed_count"], 2)
        self.assertEqual([it["prep_preset"] for it in snap["items"]], ["auto", "pixelate_degrid"])
        self.assertEqual([it["prep_strength"] for it in snap["items"]], [3.0, 4.0])
        self.assertTrue(all(it["prep_preset_label"] for it in snap["items"]))

        item2 = qa.QUEUE_MANAGER.get_item_result(run["run_id"], snap["items"][1]["item_id"])
        self.assertEqual(item2["prep_preset"], "pixelate_degrid")
        self.assertAlmostEqual(item2["prep_strength"], 4.0, places=1)
        self.assertEqual(item2["result"]["metadata"]["automatic_preparation"]["route"], "operator_prep_preset")

        # 3) Compact multi-item audit ZIP contains single horizontal comparison_table.png, restored/, & diagnostic_summary.csv
        zip_bytes, _ = qa.QUEUE_MANAGER.build_run_bundle(run["run_id"])
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("diagnostic_summary.csv", names)
            self.assertIn("comparison_table.png", names)
            self.assertFalse(any(n.startswith("contact_sheets/") for n in names))
            self.assertFalse(any(n.startswith("survey_ready/") for n in names))
            restored_pngs = [n for n in names if n.startswith("restored/") and n.endswith(".png")]
            self.assertEqual(len(restored_pngs), 2)
            with Image.open(io.BytesIO(zf.read("comparison_table.png"))) as tbl_im:
                # 1 Original column + 2 filter columns => horizontal comparison table (>= 800 px wide)
                self.assertGreaterEqual(tbl_im.width, 800)
                self.assertGreaterEqual(tbl_im.height, 600)
            rows = list(csv.DictReader(io.StringIO(zf.read("diagnostic_summary.csv").decode("utf-8"))))
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["prep_preset"] for r in rows], ["auto", "pixelate_degrid"])

    def test_security_host_origin_headers_and_m2_error_sanitization(self):
        routes = {
            (r.path, tuple(sorted(r.methods))): r.endpoint
            for r in controller.app.routes
            if hasattr(r, "path") and hasattr(r, "methods") and r.path.startswith("/face/restoration/queue")
        }
        stage_ep = routes[("/face/restoration/queue/stage", ("POST",))]
        enqueue_ep = routes[("/face/restoration/queue/enqueue", ("POST",))]
        active_ep = routes[("/face/restoration/queue/active", ("GET",))]
        status_ep = routes[("/face/restoration/queue/{run_id}/status", ("GET",))]
        item_ep = routes[("/face/restoration/queue/{run_id}/items/{item_id}", ("GET",))]
        bundle_ep = routes[("/face/restoration/queue/{run_id}/bundle", ("GET",))]

        def _req(headers: dict[str, str] | None = None, *, include_host: bool = True, method: str = "GET") -> Request:
            hdrs = []
            if include_host and not any(k.lower() == "host" for k in (headers or {})):
                hdrs.append((b"host", b"127.0.0.1:8000"))
            for k, v in (headers or {}).items():
                hdrs.append((k.lower().encode("latin-1"), v.encode("latin-1")))
            return Request({
                "type": "http", "method": method, "path": "/",
                "headers": hdrs, "scheme": "http", "server": ("127.0.0.1", 8000),
            })

        class _MemUp:
            def __init__(self, b: bytes, fn: str = "face.png"):
                self._b = b
                self.filename = fn

            async def read(self, n: int = -1):
                return self._b if n < 0 else self._b[:n]

        # H-1: Evil Host, missing Host, or cross-site Sec-Fetch-Site rejected on all 4 GET queue routes.
        for bad_req in (
            _req({"host": "evil.example:8000"}),
            _req(include_host=False),
            _req({"sec-fetch-site": "cross-site"}),
        ):
            with self.assertRaises(HTTPException) as e1:
                active_ep(bad_req)
            self.assertEqual(e1.exception.status_code, 403)
            with self.assertRaises(HTTPException) as e2:
                status_ep(bad_req, "nonexistent")
            self.assertEqual(e2.exception.status_code, 403)
            with self.assertRaises(HTTPException) as e3:
                item_ep(bad_req, "nonexistent", "item-1")
            self.assertEqual(e3.exception.status_code, 403)
            with self.assertRaises(HTTPException) as e4:
                bundle_ep(bad_req, "nonexistent")
            self.assertEqual(e4.exception.status_code, 403)

        # L-2: Non-http(s) Origin scheme rejected with generic message.
        with self.assertRaises(HTTPException) as bad_scheme:
            asyncio.run(
                enqueue_ep(
                    request=_req({"origin": "ftp://127.0.0.1:8000"}, method="POST"),
                    body=qa.EnqueueRequest(items=[qa.EnqueueItemSpec(crop_token="tok")]),
                )
            )
        self.assertEqual(bad_scheme.exception.status_code, 403)
        self.assertEqual(bad_scheme.exception.detail, "Cross-origin requests are forbidden.")

        # M-2: Deeply nested / oversized bbox & landmarks JSON return 422 (never 500).
        crop_png = encode_png(_sharp_face(96, 96, 5))
        with self.assertRaises(HTTPException) as bad_bbox:
            asyncio.run(
                stage_ep(
                    request=_req(method="POST"),
                    file=_MemUp(crop_png),
                    bbox="[" * 5000 + "]" * 5000,
                )
            )
        self.assertEqual(bad_bbox.exception.status_code, 422)
        with self.assertRaises(HTTPException) as bad_lms:
            asyncio.run(
                stage_ep(
                    request=_req(method="POST"),
                    file=_MemUp(crop_png),
                    landmarks_5pt="[" * 1000 + "]" * 1000,
                )
            )
        self.assertEqual(bad_lms.exception.status_code, 422)

        # M-2: Internal OSError with Windows path returns generic 503 without leaking local path.
        with mock.patch.object(
            qa.QUEUE_MANAGER,
            "stage_crop",
            side_effect=OSError(r"[WinError 2] C:\Users\secret\file.bin"),
        ):
            with self.assertRaises(HTTPException) as os_err:
                asyncio.run(stage_ep(request=_req(method="POST"), file=_MemUp(crop_png)))
        self.assertEqual(os_err.exception.status_code, 503)
        self.assertNotIn("C:\\Users", str(os_err.exception.detail))
        self.assertNotIn("secret", str(os_err.exception.detail))

    def test_security_csv_formula_injection_and_markdown_escaping(self):
        import csv
        import re
        # Verify numeric cells remain unprefixed while formula prefixes get neutralized.
        self.assertEqual(qa._csv_safe_cell(-12.34), -12.34)
        self.assertEqual(qa._csv_safe_cell(42), 42)
        self.assertEqual(qa._csv_safe_cell("=SUM(1,1)"), "'=SUM(1,1)")
        self.assertEqual(qa._csv_safe_cell("  @IMPORTXML(1)"), "'  @IMPORTXML(1)")

        crop_png = encode_png(_sharp_face(128, 128, 11))
        staged = qa.QUEUE_MANAGER.stage_crop(
            crop_png,
            source_type="picture",
            face_label="+cmd|' /C calc'!A0",
            subject_group="  @IMPORTXML(1)",
            source_filename="=SUM(1,1)|foo`bar[x](y).png",
        )
        with mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()):
            enq = qa.QUEUE_MANAGER.enqueue_items(
                qa.EnqueueRequest(
                    items=[qa.EnqueueItemSpec(crop_token=staged["crop_token"])],
                    restoration="on",
                    preparation_mode="bypass",
                    include_bundle=True,
                )
            )
            self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))

        routes = {
            (r.path, tuple(sorted(r.methods))): r.endpoint
            for r in controller.app.routes
            if hasattr(r, "path") and hasattr(r, "methods") and r.path.startswith("/face/restoration/queue")
        }
        bundle_ep = routes[("/face/restoration/queue/{run_id}/bundle", ("GET",))]
        req = Request({
            "type": "http", "method": "GET", "path": "/",
            "headers": [(b"host", b"127.0.0.1:8000")], "scheme": "http", "server": ("127.0.0.1", 8000),
        })
        resp = bundle_ep(req, enq["run_id"])
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertIn("attachment; filename=\"restoration-multi-frame-", resp.headers.get("content-disposition", ""))

        with zipfile.ZipFile(io.BytesIO(resp.body), "r") as zf:
            csv_rows = list(csv.DictReader(io.StringIO(zf.read("diagnostic_summary.csv").decode("utf-8"))))
            self.assertEqual(len(csv_rows), 1)
            self.assertTrue(csv_rows[0]["source_filename"].startswith("'="))
            self.assertTrue(csv_rows[0]["face_label"].startswith("'+"))
            self.assertTrue(csv_rows[0]["subject_group"].startswith("'@"))

            md_text = zf.read("diagnostic_summary.md").decode("utf-8")
            self.assertIn(r"\|", md_text)
            self.assertIn(r"\`", md_text)
            self.assertIn(r"\[", md_text)
            # Every data row in the Markdown table preserves 12 columns (13 unescaped pipes).
            data_rows = [ln for ln in md_text.splitlines() if ln.startswith("| 01 |")]
            self.assertEqual(len(data_rows), 1)
            unescaped_pipes = len(re.findall(r"(?<!\\)\|", data_rows[0]))
            self.assertEqual(unescaped_pipes, 13)

    def test_security_batch_caps_eviction_payload_pruning_and_lock_backoff(self):
        import time
        routes = {
            (r.path, tuple(sorted(r.methods))): r.endpoint
            for r in controller.app.routes
            if hasattr(r, "path") and hasattr(r, "methods") and r.path.startswith("/face/restoration/queue")
        }
        stage_batch_ep = routes[("/face/restoration/queue/stage-batch", ("POST",))]
        post_req = Request({
            "type": "http", "method": "POST", "path": "/",
            "headers": [(b"host", b"127.0.0.1:8000")], "scheme": "http", "server": ("127.0.0.1", 8000),
        })

        class _BigUp:
            def __init__(self, b: bytes, fn: str = "big.png"):
                self._b = b
                self.filename = fn

            async def read(self, n: int = -1):
                return self._b if n < 0 else self._b[:n]

        # H-3: Oversized single file -> 413.
        with self.assertRaises(HTTPException) as over_single:
            asyncio.run(stage_batch_ep(request=post_req, files=[_BigUp(b"x" * (qa.MAX_UPLOAD_BYTES + 1))]))
        self.assertEqual(over_single.exception.status_code, 413)

        # H-3: Cumulative batch exceeding MAX_BATCH_TOTAL_BYTES -> 413.
        with mock.patch.object(qa, "MAX_BATCH_TOTAL_BYTES", 512):
            with self.assertRaises(HTTPException) as over_batch:
                asyncio.run(stage_batch_ep(request=post_req, files=[_BigUp(b"a" * 300), _BigUp(b"b" * 300)]))
        self.assertEqual(over_batch.exception.status_code, 413)

        # H-3: MAX_STAGED_CROPS >= MAX_ITEMS_PER_RUN (72); staging 60 faces causes 0 premature evictions.
        self.assertGreaterEqual(qa.MAX_STAGED_CROPS, qa.MAX_ITEMS_PER_RUN)
        crop_png = encode_png(_sharp_face(96, 96, 3))
        tokens = [
            qa.QUEUE_MANAGER.stage_crop(crop_png, source_type="picture", face_label=f"F{i}")["crop_token"]
            for i in range(60)
        ]
        self.assertEqual(len(set(tokens)), 60)
        for tok in tokens:
            self.assertIn(tok, qa.QUEUE_MANAGER._staged)

        # H-3: Eviction deadlock fix (MAX_RUNS + 5 runs while oldest is re-activated) + payload pruning.
        with mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()):
            first_run_id = None
            for i in range(qa.MAX_RUNS + 5):
                tok = tokens[i]
                enq = qa.QUEUE_MANAGER.enqueue_items(
                    qa.EnqueueRequest(
                        items=[qa.EnqueueItemSpec(crop_token=tok)],
                        restoration="on",
                        preparation_mode="bypass",
                        include_bundle=True,
                    )
                )
                if first_run_id is None:
                    first_run_id = enq["run_id"]
                self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))
                if i == 2 and first_run_id in qa.QUEUE_MANAGER._runs:
                    qa.QUEUE_MANAGER._active_run_id = first_run_id
            self.assertLessEqual(len(qa.QUEUE_MANAGER._runs), qa.MAX_RUNS)
            self.assertLessEqual(len(qa.QUEUE_MANAGER._staged), qa.MAX_STAGED_CROPS)

            # Check payload pruning & dropped duplicate bundle on latest completed item.
            latest_run = next(reversed(qa.QUEUE_MANAGER._runs.values()))
            done_item = latest_run["items"][0]
            self.assertEqual(done_item["status"], "done")
            self.assertNotIn("bundle", done_item["result"])
            for heavy_key in ("uploaded-original.bin", "original-native.png", "restoration-raw-float32.npy", "comparison.png"):
                self.assertNotIn(heavy_key, done_item["payloads"])

        # H-4: Worker retries boundedly while controller.LOCK is briefly held (200ms) instead of aborting 409.
        lock_tok = qa.QUEUE_MANAGER.stage_crop(crop_png, source_type="picture", face_label="LockWait")["crop_token"]
        acquired = threading.Event()
        release = threading.Event()

        def _hold_lock():
            with controller.LOCK:
                acquired.set()
                release.wait(timeout=1.0)

        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        self.assertTrue(acquired.wait(timeout=2.0))
        try:
            with mock.patch.object(controller, "one_forward", side_effect=_make_fast_forward()):
                enq_lock = qa.QUEUE_MANAGER.enqueue_items(
                    qa.EnqueueRequest(
                        items=[qa.EnqueueItemSpec(crop_token=lock_tok)],
                        restoration="on",
                        preparation_mode="bypass",
                        include_bundle=False,
                    )
                )
                time.sleep(0.2)
                release.set()
                self.assertTrue(qa.QUEUE_MANAGER.wait_until_idle(timeout=15.0))
        finally:
            release.set()
            holder.join(timeout=2.0)

        snap_lock = qa.QUEUE_MANAGER.get_run_status(enq_lock["run_id"])
        self.assertEqual(snap_lock["completed_count"], 1)
        self.assertEqual(snap_lock["items"][0]["status"], "done")

    def test_soft_review_tier_and_weak_fallback_staging(self):
        from implementation import capture_api

        img_soft = encode_png(_sharp_face(640, 640, 21))
        img_cctv_low = encode_png(_sharp_face(620, 640, 22))
        img_weak_fb = encode_png(_sharp_face(600, 640, 23))
        img_primary = encode_png(_sharp_face(580, 640, 24))
        img_bad_low = encode_png(_sharp_face(560, 640, 25))

        valid_lms = [[130.0, 140.0], [154.0, 140.0], [142.0, 155.0], [133.0, 168.0], [151.0, 168.0]]

        def _fake_detect(pil_im):
            if pil_im.size == (640, 640):
                # Three soft-tier faces (0.35..0.59) + malformed score records -> NMS cap 2, malformed ignored.
                return [
                    {"box": [60, 60, 100, 110], "crop": [30, 30, 160, 170], "score": 0.52},
                    {"box": [240, 80, 100, 110], "crop": [210, 50, 160, 170], "score": 0.45},
                    {"box": [430, 100, 100, 110], "crop": [400, 70, 160, 170], "score": 0.39},
                    {"box": [120, 300, 90, 90], "crop": [90, 270, 150, 150], "score": None},
                    {"box": [260, 300, 90, 90], "crop": [230, 270, 150, 150], "score": True},
                    {"box": [400, 300, 90, 90], "crop": [370, 270, 150, 150], "score": float("nan")},
                    {"box": [480, 300, 90, 90], "crop": [450, 270, 150, 150], "score": "0.85"},
                ]
            if pil_im.size == (640, 620):
                # Wide-angle CCTV face (score=0.311) with valid 5-pt landmarks & >=24px box -> soft-review staged.
                return [
                    {"box": [112, 119, 60, 75], "crop": [88, 95, 108, 123], "score": 0.311, "landmarks": valid_lms},
                ]
            if pil_im.size == (640, 600):
                # Only weak <0.28 noise -> must trigger _fallback_inspect_face_box even though raw_recs is non-empty!
                return [
                    {"box": [10, 10, 40, 40], "crop": [0, 0, 60, 60], "score": 0.21},
                ]
            if pil_im.size == (640, 580):
                # Confident primary + soft-tier clutter -> soft tier MUST NOT activate!
                return [
                    {"box": [120, 100, 120, 140], "crop": [80, 60, 200, 220], "score": 0.88},
                    {"box": [420, 340, 110, 120], "crop": [390, 310, 170, 180], "score": 0.42},
                ]
            # Score 0.31 WITHOUT 5-pt landmarks -> must be rejected when fallback returns None.
            return [{"box": [100, 100, 80, 90], "crop": [70, 70, 140, 150], "score": 0.31}]

        def _fake_fallback(_rgb, w, h):
            if (w, h) == (640, 600):
                return [200, 150, 110, 130]
            return None

        with (
            mock.patch.object(capture_api, "detect_face_details", side_effect=_fake_detect),
            mock.patch.object(controller, "_fallback_inspect_face_box", side_effect=_fake_fallback),
        ):
            res = qa.QUEUE_MANAGER.stage_batch_photos(
                [
                    ("soft_three.png", img_soft),
                    ("cctv_low.png", img_cctv_low),
                    ("weak_fallback.png", img_weak_fb),
                    ("primary_wins.png", img_primary),
                    ("bad_low_nolms.png", img_bad_low),
                ]
            )

        staged = res["staged"]
        self.assertGreater(len(staged), 0)
        by_file = {}
        for item in staged:
            by_file.setdefault(item["source_filename"], []).append(item)

        # soft_three.png capped to top 2 soft candidates with needs_crop_review=True
        self.assertEqual(len(by_file["soft_three.png"]), 2)
        self.assertTrue(all(it["needs_crop_review"] is True for it in by_file["soft_three.png"]))
        self.assertEqual(
            sorted(it["detection_score"] for it in by_file["soft_three.png"]),
            [0.45, 0.52],
        )
        # Advisory reason present on Review crop pill
        self.assertTrue(
            all(
                it["precheck_pill"]["label"] == "Review crop"
                or any("Low-confidence" in r for r in (it["precheck_pill"].get("reasons") or []))
                for it in by_file["soft_three.png"]
            )
        )

        # cctv_low.png (0.311 with valid 5-pt landmarks) staged for review
        self.assertEqual(len(by_file["cctv_low.png"]), 1)
        self.assertTrue(by_file["cctv_low.png"][0]["needs_crop_review"])
        self.assertAlmostEqual(by_file["cctv_low.png"][0]["detection_score"], 0.311, places=3)

        # weak_fallback.png triggered fallback even with non-empty weak raw_recs
        self.assertEqual(len(by_file["weak_fallback.png"]), 1)
        self.assertTrue(by_file["weak_fallback.png"][0]["needs_crop_review"])
        self.assertAlmostEqual(by_file["weak_fallback.png"][0]["detection_score"], 0.5, places=2)

        # primary_wins.png staged ONLY the 0.88 primary face (needs_crop_review=False)
        self.assertEqual(len(by_file["primary_wins.png"]), 1)
        self.assertFalse(by_file["primary_wins.png"][0]["needs_crop_review"])
        self.assertAlmostEqual(by_file["primary_wins.png"][0]["detection_score"], 0.88, places=2)

        # bad_low_nolms.png skipped with error referencing both 0.35 and 0.28 thresholds
        self.assertNotIn("bad_low_nolms.png", by_file)
        self.assertEqual(len(res["errors"]), 1)
        self.assertEqual(res["errors"][0]["filename"], "bad_low_nolms.png")
        self.assertIn("0.35", res["errors"][0]["error"])
        self.assertIn("0.28", res["errors"][0]["error"])


if __name__ == "__main__":
    unittest.main()
