"""Regression and parity suite for the persistent warm CPU model_worker daemon.

Covers:
1. Lazy-import invariant (`torch` not imported by `model_worker` or `app`) and
   `DGP_COLD_WORKER` environment flag precedence.
2. Bit-exact parity between persistent warm `--serve` and cold single-shot `--request`
   (and against `outputs/warm_worker_v4/baseline_latency.json` when present) on BOTH:
   - Pixelated `P=8` crop (`auto_pixelation=True`)
   - Clean control crop (`auto_pixelation=False, clean_control=True`, `MAE == 0.00000`)
3. Apples-to-apples cold-vs-warm latency elimination (`>= 3.0 s` speedup) and worker PID reuse.
4. Clean shutdown (`shutdown_warm_workers()` AND FastAPI lifespan exit) leaving zero orphan PIDs
   (both `worker_pid` and `launcher_pid`).
5. Supervised crash / unexpected EOF handling without silent retry (`STATE['uncertain'] = True`,
   `jobs_failed` / `recycles` incremented, dead worker evicted) followed by clean respawn after reset.
6. RSS supervision thresholds (post-job recycle `> 4.5 GiB` after returning result; in-flight hard
   kill `> 6 GiB` without silent retry) and `DGP_COLD_WORKER=1` single-shot opt-out.

Optional CLI helper (never executed during `unittest` discovery):
    python -B tests/test_warm_worker_daemon.py --emit-after-latency outputs/warm_worker_v4/after_latency.json
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

# Laptop zero-lag thread caps before importing numpy / cv2 / PIL.
for _env_key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "DGP_TORCH_THREADS",
):
    os.environ[_env_key] = "2"

import numpy as np
from PIL import Image
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_APP_ROOT = REPO_ROOT / "integrated_app"
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(INTEGRATED_APP_ROOT) in sys.path:
    sys.path.remove(str(INTEGRATED_APP_ROOT))
sys.path.insert(0, str(INTEGRATED_APP_ROOT))

from implementation import app as controller
from implementation import runtime
from implementation.preparation import png as encode_png

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
FIXTURES_DIR = REPO_ROOT / "outputs" / "warm_worker_v4" / "fixtures"
CLEAN_FIXTURE_PATH = FIXTURES_DIR / "clean_crop.png"
P8_FIXTURE_PATH = FIXTURES_DIR / "pixelated_p8_crop.png"
BASELINE_LATENCY_PATH = REPO_ROOT / "outputs" / "warm_worker_v4" / "baseline_latency.json"


def _apply_laptop_zero_lag_policy() -> None:
    """Enforce 2 CPU threads and BelowNormal Windows process priority (no torch import)."""
    for env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "DGP_TORCH_THREADS",
    ):
        os.environ[env_key] = "2"
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


_apply_laptop_zero_lag_policy()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_npy_bytes(raw_bytes: bytes) -> np.ndarray:
    return np.load(io.BytesIO(raw_bytes), allow_pickle=False)


def _decode_png_rgb256(png_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(png_bytes)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.shape != (256, 256, 3):
        raise ValueError(f"Expected 256x256x3 RGB PNG, got {arr.shape}")
    return arr


def _make_synthetic_portrait_256() -> np.ndarray:
    """Deterministic 256x256 RGB synthetic portrait fallback for clean checkouts without outputs/."""
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    rng = np.random.default_rng(20260401)

    # Soft gradient studio backdrop with deterministic low-amplitude texture.
    bg_r = 46.0 + 0.14 * yy + 0.08 * xx
    bg_g = 58.0 + 0.12 * yy + 0.06 * (255.0 - xx)
    bg_b = 76.0 + 0.10 * (255.0 - yy) + 0.07 * xx
    img = np.stack([bg_r, bg_g, bg_b], axis=-1)

    # Head oval + subtle shading.
    cx, cy = 128.0, 128.0
    rx, ry = 62.0, 82.0
    ell = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    face_mask = ell <= 1.0
    shade = np.clip(1.0 - 0.22 * ell - 0.08 * ((xx - cx) / rx), 0.55, 1.1)
    skin = np.stack([204.0 * shade, 158.0 * shade, 132.0 * shade], axis=-1)
    img[face_mask] = skin[face_mask]

    # Hair crown.
    hair_mask = (((xx - cx) / 68.0) ** 2 + ((yy - 92.0) / 56.0) ** 2 <= 1.0) & (yy < 104.0)
    img[hair_mask] = np.array([38.0, 30.0, 26.0], dtype=np.float32)

    # Eyes, nose ridge, and mouth features for facial structure.
    for ex in (100.0, 156.0):
        sclera = ((xx - ex) / 11.0) ** 2 + ((yy - 118.0) / 6.0) ** 2 <= 1.0
        iris = ((xx - ex) / 4.5) ** 2 + ((yy - 118.0) / 4.5) ** 2 <= 1.0
        img[sclera] = np.array([232.0, 228.0, 224.0], dtype=np.float32)
        img[iris] = np.array([44.0, 34.0, 28.0], dtype=np.float32)
    nose = (np.abs(xx - 128.0) <= 6.0) & (yy >= 124.0) & (yy <= 158.0)
    img[nose] = np.array([178.0, 132.0, 108.0], dtype=np.float32)
    mouth = ((xx - 128.0) / 18.0) ** 2 + ((yy - 178.0) / 5.5) ** 2 <= 1.0
    img[mouth] = np.array([154.0, 82.0, 80.0], dtype=np.float32)

    img += rng.normal(0.0, 1.5, size=img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)


def _load_or_synthesize_fixtures() -> dict:
    """Load real outputs/warm_worker_v4 fixtures if present, else synthesize deterministic CI fixtures."""
    if CLEAN_FIXTURE_PATH.is_file() and P8_FIXTURE_PATH.is_file():
        clean_bytes = CLEAN_FIXTURE_PATH.read_bytes()
        p8_bytes = P8_FIXTURE_PATH.read_bytes()
        clean_rgb = _decode_png_rgb256(clean_bytes)
        p8_rgb = _decode_png_rgb256(p8_bytes)
        source = "outputs_fixtures"
    else:
        clean_rgb = _make_synthetic_portrait_256()
        clean_bytes = encode_png(clean_rgb)
        grid_params = {
            "period_x": 8.0,
            "period_y": 8.0,
            "phi_x": 0.0,
            "phi_y": 0.0,
            "high_confidence": True,
        }
        p8_f32 = runtime._cell_average_project_fast(
            clean_rgb.astype(np.float32) / np.float32(255.0),
            grid_params,
        )
        p8_rgb = np.clip(np.rint(p8_f32 * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
        p8_bytes = encode_png(p8_rgb)
        source = "synthetic_fallback"

    baseline = None
    if BASELINE_LATENCY_PATH.is_file():
        try:
            cand = json.loads(BASELINE_LATENCY_PATH.read_text(encoding="utf-8"))
            cand_fix = cand.get("fixtures") or {}
            if (
                cand_fix.get("clean_crop_sha256") == _sha256_bytes(clean_bytes)
                and cand_fix.get("pixelated_p8_crop_sha256") == _sha256_bytes(p8_bytes)
            ):
                baseline = cand
        except (OSError, ValueError):
            baseline = None

    return {
        "source": source,
        "clean_bytes": clean_bytes,
        "clean_rgb": clean_rgb,
        "clean_sha256": _sha256_bytes(clean_bytes),
        "p8_bytes": p8_bytes,
        "p8_rgb": p8_rgb,
        "p8_sha256": _sha256_bytes(p8_bytes),
        "baseline": baseline,
    }


def _reset_controller_runtime_state() -> None:
    controller.STATE.update(
        neural_forward_attempts=0,
        neural_forward_returns=0,
        active_worker=False,
        uncertain=False,
        last_worker_pid=None,
    )
    controller.STATE.pop("last_full_bg_png", None)
    controller.STATE.pop("last_face_alpha_png", None)
    with controller._WARM_WORKER_LOCK:
        for key in list(controller._WARM_WORKER_STATS.keys()):
            controller._WARM_WORKER_STATS[key] = 0


_FAKE_WORKER_SCRIPT = r'''"""Lightweight real-process fake worker implementing model_worker --serve and --request."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

from implementation.runtime import decode_crop, delivered_views, prepare_crop


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _emit(proto_out, payload: dict) -> None:
    proto_out.write(json.dumps(payload, separators=(",", ":")) + "\n")
    proto_out.flush()


def _execute_fake_job(req: dict) -> dict:
    contents = Path(req["input_path"]).read_bytes()
    rgb = decode_crop(contents)
    canvas, observed, _, geometry = prepare_crop(rgb)
    raw_in = canvas.astype(np.float32) / np.float32(255.0)
    raw, pixels = delivered_views(raw_in, canvas, observed)

    out_dir = Path(req["output_dir"]).absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.npy"
    png_path = out_dir / "restoration.png"
    with raw_path.open("wb") as stream:
        np.save(stream, raw, allow_pickle=False)
    with png_path.open("wb") as stream:
        Image.fromarray(pixels).save(stream, format="PNG")
    png_bytes = png_path.read_bytes()

    status_doc = {
        "phase": "complete",
        "forward_attempts": 1,
        "forward_returns": 1,
    }
    _write_json_atomic(out_dir / "status.json", status_doc)

    metadata = {
        "model": req["model"],
        "geometry": geometry,
        "device": "cpu",
        "precision": "float32",
        "uploaded_bytes_sha256": hashlib.sha256(contents).hexdigest(),
        "raw_rgb_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "PNG_RGB8_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "PNG_file_sha256": hashlib.sha256(png_bytes).hexdigest(),
        "forward_attempts": 1,
        "forward_returns": 1,
        "fake_worker_pid": os.getpid(),
    }
    return {
        "raw_path": str(raw_path),
        "png_path": str(png_path),
        "metadata": metadata,
    }


def _serve(model: str) -> int:
    proto_out = sys.stdout
    pid = os.getpid()
    _emit(proto_out, {"event": "ready", "pid": pid, "model": model, "load_sec": 0.01})
    hold_flag = os.environ.get("FAKE_DAEMON_HOLD_FLAG_FILE", "")
    started_file = os.environ.get("FAKE_DAEMON_STARTED_FILE", "")
    eof_flag = os.environ.get("FAKE_DAEMON_EOF_FLAG_FILE", "")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        if cmd == {"cmd": "shutdown"}:
            _emit(proto_out, {"event": "shutdown", "ok": True, "pid": pid})
            return 0

        if eof_flag and Path(eof_flag).is_file():
            os._exit(2)

        if hold_flag and Path(hold_flag).is_file():
            if started_file:
                Path(started_file).write_text(str(pid), encoding="utf-8")
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                time.sleep(0.02)
            os._exit(3)

        req_path = Path(cmd["request_path"])
        res_path = Path(cmd["result_path"])
        req = json.loads(req_path.read_text(encoding="utf-8"))
        result = _execute_fake_job(req)
        _write_json_atomic(res_path, result)
        _emit(
            proto_out,
            {
                "event": "done",
                "ok": True,
                "elapsed_sec": 0.01,
                "pid": pid,
                "result_path": str(res_path),
            },
        )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--model", type=str)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args(argv)
    if args.serve:
        return _serve(args.model)
    req = json.loads(args.request.read_text(encoding="utf-8"))
    result = _execute_fake_job(req)
    _write_json_atomic(args.result, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


class TestModelWorkerLazyImportAndColdFlag(unittest.TestCase):
    """Fast static/subprocess contract checks for lazy torch imports and DGP_COLD_WORKER."""

    def test_model_worker_and_app_lazy_import_do_not_load_torch(self) -> None:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["DGP_TORCH_THREADS"] = "2"
        code = (
            "import json, sys; "
            "import implementation.model_worker as mw; "
            "import implementation.app as app_mod; "
            "print(json.dumps({"
            "'torch_loaded': 'torch' in sys.modules, "
            "'has_serve_loop': hasattr(mw, '_serve_loop'), "
            "'has_shutdown_warm_workers': callable(getattr(app_mod, 'shutdown_warm_workers', None))"
            "}))"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(INTEGRATED_APP_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Clean import subprocess failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}",
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertIs(payload["torch_loaded"], False, "Importing model_worker/app must not import torch.")
        self.assertIs(payload["has_serve_loop"], True)
        self.assertIs(payload["has_shutdown_warm_workers"], True)

    def test_should_use_cold_worker_env_flag_precedence(self) -> None:
        for truthy in ("1", "true", "TRUE", "yes", "Yes"):
            with patch.dict(os.environ, {"DGP_COLD_WORKER": truthy}, clear=False):
                self.assertTrue(controller._should_use_cold_worker(), f"Expected True for DGP_COLD_WORKER={truthy!r}")
        for falsy in ("0", "false", "FALSE", "no", "No"):
            with patch.dict(os.environ, {"DGP_COLD_WORKER": falsy}, clear=False):
                self.assertFalse(controller._should_use_cold_worker(), f"Expected False for DGP_COLD_WORKER={falsy!r}")
        with patch.dict(os.environ, {"DGP_COLD_WORKER": ""}, clear=False):
            self.assertFalse(controller._should_use_cold_worker())
            with patch.object(controller.subprocess, "Popen", lambda *a, **kw: None):
                self.assertTrue(controller._should_use_cold_worker())


class TestWarmWorkerDaemonRealParityAndLatency(unittest.TestCase):
    """Real CPU end-to-end parity, latency elimination, PID reuse, and orphan-free shutdown."""

    @classmethod
    def setUpClass(cls) -> None:
        _apply_laptop_zero_lag_policy()
        controller.shutdown_warm_workers()
        cls._saved_state = dict(controller.STATE)
        with controller._WARM_WORKER_LOCK:
            cls._saved_stats = dict(controller._WARM_WORKER_STATS)
        _reset_controller_runtime_state()

        cls._tmpdir = tempfile.TemporaryDirectory(prefix="test_warm_daemon_real_")
        cls.work_dir = Path(cls._tmpdir.name).resolve()
        cls.fixtures = _load_or_synthesize_fixtures()

        def _redirect_data_path(_code_root, *parts):
            return cls.work_dir.joinpath(*parts)

        with patch.object(controller, "data_path", side_effect=_redirect_data_path):
            # 1) Warm persistent `--serve` daemon: 3 calls on 1 shared daemon (clean -> P=8 -> clean).
            with patch.dict(os.environ, {"DGP_COLD_WORKER": "0"}, clear=False):
                t0 = time.monotonic()
                w1_raw, w1_png, w1_meta = controller.one_forward(
                    cls.fixtures["clean_bytes"],
                    "v3",
                    auto_pixelation=False,
                    clean_control=True,
                )
                w1_sec = time.monotonic() - t0
                stats_w1 = controller.get_warm_worker_stats()
                state_pid_w1 = controller.STATE["last_worker_pid"]

                t0 = time.monotonic()
                w2_raw, w2_png, w2_meta = controller.one_forward(
                    cls.fixtures["p8_bytes"],
                    "v3",
                    auto_pixelation=True,
                )
                w2_sec = time.monotonic() - t0
                stats_w2 = controller.get_warm_worker_stats()
                state_pid_w2 = controller.STATE["last_worker_pid"]

                t0 = time.monotonic()
                w3_raw, w3_png, w3_meta = controller.one_forward(
                    cls.fixtures["clean_bytes"],
                    "v3",
                    auto_pixelation=False,
                    clean_control=True,
                )
                w3_sec = time.monotonic() - t0
                stats_w3 = controller.get_warm_worker_stats()
                state_pid_w3 = controller.STATE["last_worker_pid"]

            w_info = stats_w3["workers"]["v3"]
            worker_pid = w_info["worker_pid"]
            launcher_pid = w_info["launcher_pid"]
            worker_alive_before = psutil.pid_exists(worker_pid)
            launcher_alive_before = psutil.pid_exists(launcher_pid)
            stopped_count = controller.shutdown_warm_workers()
            stats_after_shutdown = controller.get_warm_worker_stats()
            worker_alive_after = psutil.pid_exists(worker_pid)
            launcher_alive_after = psutil.pid_exists(launcher_pid)

            # 2) Cold single-shot `--request` calls via DGP_COLD_WORKER=1 on the exact same 2 fixtures.
            with patch.dict(os.environ, {"DGP_COLD_WORKER": "1"}, clear=False):
                t0 = time.monotonic()
                c_clean_raw, c_clean_png, c_clean_meta = controller.one_forward(
                    cls.fixtures["clean_bytes"],
                    "v3",
                    auto_pixelation=False,
                    clean_control=True,
                )
                c_clean_sec = time.monotonic() - t0
                stats_after_c_clean = controller.get_warm_worker_stats()

                t0 = time.monotonic()
                c_p8_raw, c_p8_png, c_p8_meta = controller.one_forward(
                    cls.fixtures["p8_bytes"],
                    "v3",
                    auto_pixelation=True,
                )
                c_p8_sec = time.monotonic() - t0
                stats_after_c_p8 = controller.get_warm_worker_stats()

        cls.results = {
            "warm_clean_1": {
                "raw_bytes": w1_raw,
                "png_bytes": w1_png,
                "meta": w1_meta,
                "sec": w1_sec,
                "stats": stats_w1,
                "state_pid": state_pid_w1,
            },
            "warm_p8": {
                "raw_bytes": w2_raw,
                "png_bytes": w2_png,
                "meta": w2_meta,
                "sec": w2_sec,
                "stats": stats_w2,
                "state_pid": state_pid_w2,
            },
            "warm_clean_2": {
                "raw_bytes": w3_raw,
                "png_bytes": w3_png,
                "meta": w3_meta,
                "sec": w3_sec,
                "stats": stats_w3,
                "state_pid": state_pid_w3,
            },
            "shutdown": {
                "worker_pid": worker_pid,
                "launcher_pid": launcher_pid,
                "worker_alive_before": worker_alive_before,
                "launcher_alive_before": launcher_alive_before,
                "stopped_count": stopped_count,
                "stats_after": stats_after_shutdown,
                "worker_alive_after": worker_alive_after,
                "launcher_alive_after": launcher_alive_after,
            },
            "cold_clean": {
                "raw_bytes": c_clean_raw,
                "png_bytes": c_clean_png,
                "meta": c_clean_meta,
                "sec": c_clean_sec,
                "stats": stats_after_c_clean,
            },
            "cold_p8": {
                "raw_bytes": c_p8_raw,
                "png_bytes": c_p8_png,
                "meta": c_p8_meta,
                "sec": c_p8_sec,
                "stats": stats_after_c_p8,
            },
        }

    @classmethod
    def tearDownClass(cls) -> None:
        controller.shutdown_warm_workers()
        controller.STATE.clear()
        controller.STATE.update(cls._saved_state)
        with controller._WARM_WORKER_LOCK:
            controller._WARM_WORKER_STATS.clear()
            controller._WARM_WORKER_STATS.update(cls._saved_stats)
        cls._tmpdir.cleanup()

    def test_warm_serve_vs_cold_request_bit_exact_parity_pixelated_p8(self) -> None:
        warm = self.results["warm_p8"]
        cold = self.results["cold_p8"]

        warm_png_sha = _sha256_bytes(warm["png_bytes"])
        cold_png_sha = _sha256_bytes(cold["png_bytes"])
        warm_raw_sha = _sha256_bytes(warm["raw_bytes"])
        cold_raw_sha = _sha256_bytes(cold["raw_bytes"])

        self.assertEqual(warm_png_sha, cold_png_sha, "Pixelated P=8 restoration.png SHA-256 diverged between --serve and --request.")
        self.assertEqual(warm_raw_sha, cold_raw_sha, "Pixelated P=8 raw.npy SHA-256 diverged between --serve and --request.")

        warm_raw = _load_npy_bytes(warm["raw_bytes"])
        cold_raw = _load_npy_bytes(cold["raw_bytes"])
        max_abs_diff = float(np.max(np.abs(warm_raw.astype(np.float64) - cold_raw.astype(np.float64))))
        self.assertEqual(max_abs_diff, 0.0, f"Pixelated P=8 raw.npy max_abs_diff={max_abs_diff} != 0.0")
        self.assertTrue(np.array_equal(warm_raw, cold_raw))

        self.assertEqual(warm["meta"].get("pixelation_prefilter"), "bspline_c2")
        self.assertAlmostEqual(float(warm["meta"].get("pixelation_ddnm_sigma", 0.0)), 0.8, places=4)
        self.assertEqual(warm["meta"].get("pixelation_prefilter"), cold["meta"].get("pixelation_prefilter"))
        self.assertEqual(warm["meta"].get("pixelation_grid_period_px"), cold["meta"].get("pixelation_grid_period_px"))

        baseline = self.fixtures["baseline"]
        if baseline is not None:
            self.assertEqual(warm_png_sha, baseline["restoration_sha256"]["call_2"])
            self.assertEqual(warm_raw_sha, baseline["raw_npy_sha256"]["call_2"])

    def test_warm_serve_vs_cold_request_bit_exact_parity_clean_control(self) -> None:
        warm1 = self.results["warm_clean_1"]
        warm2 = self.results["warm_clean_2"]
        cold = self.results["cold_clean"]
        clean_rgb = self.fixtures["clean_rgb"]
        clean_f32 = clean_rgb.astype(np.float32) / np.float32(255.0)

        cold_png_sha = _sha256_bytes(cold["png_bytes"])
        cold_raw_sha = _sha256_bytes(cold["raw_bytes"])
        cold_raw = _load_npy_bytes(cold["raw_bytes"])

        for label, sample in (("warm_clean_1", warm1), ("warm_clean_2", warm2)):
            self.assertEqual(_sha256_bytes(sample["png_bytes"]), cold_png_sha, f"{label} restoration.png SHA-256 mismatch vs cold.")
            self.assertEqual(_sha256_bytes(sample["raw_bytes"]), cold_raw_sha, f"{label} raw.npy SHA-256 mismatch vs cold.")
            sample_raw = _load_npy_bytes(sample["raw_bytes"])
            max_abs_diff = float(np.max(np.abs(sample_raw.astype(np.float64) - cold_raw.astype(np.float64))))
            self.assertEqual(max_abs_diff, 0.0, f"{label} raw.npy max_abs_diff={max_abs_diff} != 0.0")
            self.assertEqual(sample["meta"].get("pixelation_prefilter"), "clean_noop")
            self.assertEqual(float(sample["meta"].get("pixelation_ddnm_sigma", -1.0)), 0.0)

            png_rgb = _decode_png_rgb256(sample["png_bytes"])
            mae_png = float(np.mean(np.abs(png_rgb.astype(np.float64) - clean_rgb.astype(np.float64))))
            mae_raw = float(np.mean(np.abs(sample_raw.astype(np.float64) - clean_f32.astype(np.float64))))
            self.assertEqual(mae_png, 0.0, f"{label} clean control PNG MAE={mae_png} != 0.0")
            self.assertEqual(mae_raw, 0.0, f"{label} clean control raw.npy MAE={mae_raw} != 0.0")

        baseline = self.fixtures["baseline"]
        if baseline is not None:
            self.assertEqual(_sha256_bytes(warm1["png_bytes"]), baseline["restoration_sha256"]["call_1"])
            self.assertEqual(_sha256_bytes(warm1["raw_bytes"]), baseline["raw_npy_sha256"]["call_1"])

    def test_warm_daemon_reuses_worker_pid_and_eliminates_cold_startup_latency(self) -> None:
        w1 = self.results["warm_clean_1"]
        w2 = self.results["warm_p8"]
        w3 = self.results["warm_clean_2"]
        c_clean = self.results["cold_clean"]
        c_p8 = self.results["cold_p8"]

        pid_1 = w1["stats"]["workers"]["v3"]["worker_pid"]
        pid_2 = w2["stats"]["workers"]["v3"]["worker_pid"]
        pid_3 = w3["stats"]["workers"]["v3"]["worker_pid"]
        self.assertIsInstance(pid_1, int)
        self.assertGreater(pid_1, 0)
        self.assertEqual(pid_1, pid_2, "Warm call #2 must reuse exact same worker_pid as call #1.")
        self.assertEqual(pid_1, pid_3, "Warm call #3 must reuse exact same worker_pid as call #1.")
        self.assertEqual(w1["state_pid"], pid_1)
        self.assertEqual(w2["state_pid"], pid_1)
        self.assertEqual(w3["state_pid"], pid_1)

        self.assertEqual(w3["stats"]["stats"]["spawns"], 1)
        self.assertEqual(w3["stats"]["stats"]["jobs_ok"], 3)
        self.assertEqual(w3["stats"]["stats"]["jobs_failed"], 0)
        self.assertEqual(w3["stats"]["stats"]["cold_fallbacks"], 0)

        # Apples-to-apples cold single-shot vs warm reuse on the exact same images.
        p8_saved_sec = c_p8["sec"] - w2["sec"]
        clean_saved_sec = c_clean["sec"] - w3["sec"]
        warm_spawn_vs_reuse_sec = w1["sec"] - w3["sec"]
        self.assertGreaterEqual(
            p8_saved_sec,
            3.0,
            f"Expected >= 3.0 s P=8 speedup (cold={c_p8['sec']:.2f}s vs warm={w2['sec']:.2f}s, saved={p8_saved_sec:.2f}s).",
        )
        self.assertGreaterEqual(
            clean_saved_sec,
            3.0,
            f"Expected >= 3.0 s clean speedup (cold={c_clean['sec']:.2f}s vs warm={w3['sec']:.2f}s, saved={clean_saved_sec:.2f}s).",
        )
        self.assertGreaterEqual(
            warm_spawn_vs_reuse_sec,
            3.0,
            f"Expected warm reuse >= 3.0 s faster than initial spawn (call1={w1['sec']:.2f}s vs call3={w3['sec']:.2f}s).",
        )

        # Cold single-shot calls must not spawn a warm daemon.
        self.assertEqual(c_p8["stats"]["workers"], {})
        self.assertEqual(c_p8["stats"]["stats"]["spawns"], 1)
        self.assertEqual(c_p8["stats"]["stats"]["cold_fallbacks"], 2)

    def test_clean_shutdown_leaves_zero_orphan_pids(self) -> None:
        sd = self.results["shutdown"]
        self.assertTrue(sd["worker_alive_before"], "Warm worker PID should be alive before shutdown.")
        self.assertTrue(sd["launcher_alive_before"], "Warm launcher PID should be alive before shutdown.")
        self.assertEqual(sd["stopped_count"], 1)
        self.assertEqual(sd["stats_after"]["workers"], {})
        self.assertEqual(sd["stats_after"]["stats"]["recycles"], 1)
        self.assertFalse(
            sd["worker_alive_after"],
            f"Orphan warm worker_pid={sd['worker_pid']} still alive after shutdown_warm_workers().",
        )
        self.assertFalse(
            sd["launcher_alive_after"],
            f"Orphan warm launcher_pid={sd['launcher_pid']} still alive after shutdown_warm_workers().",
        )


class TestWarmWorkerDaemonSupervisionAndLifecycle(unittest.TestCase):
    """Fast real-subprocess supervision tests: lifespan exit, crash/EOF, RSS thresholds, cold opt-out."""

    def setUp(self) -> None:
        controller.shutdown_warm_workers()
        self._saved_state = dict(controller.STATE)
        with controller._WARM_WORKER_LOCK:
            self._saved_stats = dict(controller._WARM_WORKER_STATS)
        _reset_controller_runtime_state()

        self._tmpdir = tempfile.TemporaryDirectory(prefix="test_warm_daemon_sup_")
        self.work_dir = Path(self._tmpdir.name).resolve()
        self.fake_worker_script = self.work_dir / "_fake_model_worker.py"
        self.fake_worker_script.write_text(_FAKE_WORKER_SCRIPT, encoding="utf-8")
        self.sample_png = encode_png(_make_synthetic_portrait_256())
        self.spawned_cmds: list[list[str]] = []

        self.addCleanup(self._cleanup_all)

    def _cleanup_all(self) -> None:
        controller.shutdown_warm_workers()
        controller.STATE.clear()
        controller.STATE.update(self._saved_state)
        with controller._WARM_WORKER_LOCK:
            controller._WARM_WORKER_STATS.clear()
            controller._WARM_WORKER_STATS.update(self._saved_stats)
        self._tmpdir.cleanup()

    def _redirect_data_path(self, _code_root, *parts) -> Path:
        return self.work_dir.joinpath(*parts)

    def _fake_popen_wrapper(self, cmd, *args, **kwargs):
        cmd_list = list(cmd)
        self.spawned_cmds.append(cmd_list)
        rewritten: list[str] = []
        idx = 0
        while idx < len(cmd_list):
            if cmd_list[idx] == "-m" and idx + 1 < len(cmd_list) and cmd_list[idx + 1] == "implementation.model_worker":
                rewritten.append(str(self.fake_worker_script))
                idx += 2
            else:
                rewritten.append(cmd_list[idx])
                idx += 1
        return controller._ORIGINAL_SUBPROCESS_POPEN(rewritten, *args, **kwargs)

    def test_fastapi_lifespan_exit_shuts_down_warm_workers_with_zero_orphans(self) -> None:
        captured: dict = {}

        async def _run_lifespan() -> None:
            async with controller.app.router.lifespan_context(controller.app):
                controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
                stats_live = controller.get_warm_worker_stats()
                self.assertIn("v3", stats_live["workers"])
                entry = stats_live["workers"]["v3"]
                captured["worker_pid"] = entry["worker_pid"]
                captured["launcher_pid"] = entry["launcher_pid"]
                captured["alive_during"] = entry["alive"]

        with (
            patch.dict(os.environ, {"DGP_COLD_WORKER": "0"}, clear=False),
            patch.object(controller, "data_path", side_effect=self._redirect_data_path),
            patch.object(controller, "verify_models", return_value={}),
            patch.object(controller.subprocess, "Popen", side_effect=self._fake_popen_wrapper),
        ):
            asyncio.run(_run_lifespan())

        self.assertTrue(captured["alive_during"])
        self.assertEqual(controller.get_warm_worker_stats()["workers"], {})
        self.assertFalse(psutil.pid_exists(captured["worker_pid"]))
        self.assertFalse(psutil.pid_exists(captured["launcher_pid"]))

    def test_external_crash_kill_fails_without_silent_retry_then_respawns_after_reset(self) -> None:
        hold_flag = self.work_dir / "hold.flag"
        started_file = self.work_dir / "started.pid"
        env_patch = {
            "DGP_COLD_WORKER": "0",
            "FAKE_DAEMON_HOLD_FLAG_FILE": str(hold_flag),
            "FAKE_DAEMON_STARTED_FILE": str(started_file),
        }

        with (
            patch.dict(os.environ, env_patch, clear=False),
            patch.object(controller, "data_path", side_effect=self._redirect_data_path),
            patch.object(controller, "verify_models", return_value={}),
            patch.object(controller.subprocess, "Popen", side_effect=self._fake_popen_wrapper),
        ):
            # Job 1: normal warm startup + completion.
            raw_1, png_1, _ = controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
            self.assertGreater(len(raw_1), 0)
            self.assertGreater(len(png_1), 0)
            stats_1 = controller.get_warm_worker_stats()
            old_worker_pid = stats_1["workers"]["v3"]["worker_pid"]
            old_launcher_pid = stats_1["workers"]["v3"]["launcher_pid"]
            self.assertEqual(stats_1["stats"]["spawns"], 1)
            self.assertEqual(stats_1["stats"]["jobs_ok"], 1)

            # Job 2: hold worker in-flight, then externally kill old_worker_pid (simulating crash).
            hold_flag.write_text("1", encoding="utf-8")
            kill_err: list[BaseException] = []

            def _killer_thread() -> None:
                try:
                    deadline = time.monotonic() + 8.0
                    while not started_file.is_file() and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertTrue(started_file.is_file(), "Fake worker did not enter in-flight job.")
                    hold_flag.unlink(missing_ok=True)
                    psutil.Process(old_worker_pid).kill()
                except BaseException as exc:  # pragma: no cover - surfaced below
                    kill_err.append(exc)

            killer = threading.Thread(target=_killer_thread, daemon=True)
            killer.start()
            with self.assertRaises(RuntimeError):
                controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
            killer.join(timeout=5.0)
            self.assertFalse(kill_err, f"Killer thread failed: {kill_err!r}")

            stats_2 = controller.get_warm_worker_stats()
            self.assertEqual(stats_2["stats"]["jobs_ok"], 1, "Failed job must NEVER be silently retried.")
            self.assertEqual(stats_2["stats"]["jobs_failed"], 1)
            self.assertEqual(stats_2["stats"]["recycles"], 1)
            self.assertEqual(stats_2["workers"], {}, "Dead worker must be evicted from the pool.")
            self.assertTrue(controller.STATE["uncertain"], "Crash must mark STATE['uncertain'] = True.")
            self.assertFalse(controller.STATE["active_worker"])
            self.assertFalse(psutil.pid_exists(old_worker_pid))
            self.assertFalse(psutil.pid_exists(old_launcher_pid))

            # Reset STATE['uncertain'] and verify clean respawn on subsequent valid job.
            controller.STATE["uncertain"] = False
            raw_3, png_3, meta_3 = controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
            self.assertGreater(len(raw_3), 0)
            self.assertGreater(len(png_3), 0)
            self.assertEqual(meta_3["model"], "v3")

            stats_3 = controller.get_warm_worker_stats()
            new_worker_pid = stats_3["workers"]["v3"]["worker_pid"]
            self.assertNotEqual(new_worker_pid, old_worker_pid)
            self.assertEqual(stats_3["stats"]["spawns"], 2)
            self.assertEqual(stats_3["stats"]["jobs_ok"], 2)
            self.assertEqual(stats_3["stats"]["jobs_failed"], 1)
            self.assertFalse(controller.STATE["uncertain"])

    def test_unexpected_eof_mid_job_fails_without_silent_retry_then_respawns(self) -> None:
        eof_flag = self.work_dir / "eof.flag"
        env_patch = {
            "DGP_COLD_WORKER": "0",
            "FAKE_DAEMON_EOF_FLAG_FILE": str(eof_flag),
        }

        with (
            patch.dict(os.environ, env_patch, clear=False),
            patch.object(controller, "data_path", side_effect=self._redirect_data_path),
            patch.object(controller, "verify_models", return_value={}),
            patch.object(controller.subprocess, "Popen", side_effect=self._fake_popen_wrapper),
        ):
            controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
            old_pid = controller.get_warm_worker_stats()["workers"]["v3"]["worker_pid"]

            eof_flag.write_text("1", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)

            stats_fail = controller.get_warm_worker_stats()
            self.assertEqual(stats_fail["stats"]["jobs_ok"], 1)
            self.assertEqual(stats_fail["stats"]["jobs_failed"], 1)
            self.assertEqual(stats_fail["stats"]["recycles"], 1)
            self.assertEqual(stats_fail["workers"], {})
            self.assertTrue(controller.STATE["uncertain"])
            self.assertFalse(psutil.pid_exists(old_pid))

            eof_flag.unlink(missing_ok=True)
            controller.STATE["uncertain"] = False
            raw_ok, png_ok, _ = controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
            self.assertGreater(len(raw_ok), 0)
            self.assertGreater(len(png_ok), 0)
            stats_ok = controller.get_warm_worker_stats()
            new_pid = stats_ok["workers"]["v3"]["worker_pid"]
            self.assertNotEqual(new_pid, old_pid)
            self.assertEqual(stats_ok["stats"]["spawns"], 2)
            self.assertEqual(stats_ok["stats"]["jobs_ok"], 2)

    def test_rss_post_job_recycle_threshold_and_inflight_hard_kill(self) -> None:
        mocked_rss = {"bytes": int(5.0 * 1024**3)}  # > 4.5 GiB recycle, < 6.0 GiB hard limit

        def _fake_rss(_proc, _worker_pid=None) -> int:
            return mocked_rss["bytes"]

        with (
            patch.dict(os.environ, {"DGP_COLD_WORKER": "0"}, clear=False),
            patch.object(controller, "data_path", side_effect=self._redirect_data_path),
            patch.object(controller, "verify_models", return_value={}),
            patch.object(controller.subprocess, "Popen", side_effect=self._fake_popen_wrapper),
            patch.object(controller, "_worker_tree_rss_bytes", side_effect=_fake_rss),
        ):
            # Part A: Post-job RSS > 4.5 GiB returns completed output AND cleanly recycles worker.
            raw_1, png_1, _ = controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
            self.assertGreater(len(raw_1), 0)
            self.assertGreater(len(png_1), 0)
            pid_1 = controller.STATE["last_worker_pid"]
            self.assertIsInstance(pid_1, int)

            stats_1 = controller.get_warm_worker_stats()
            self.assertEqual(stats_1["stats"]["spawns"], 1)
            self.assertEqual(stats_1["stats"]["jobs_ok"], 1)
            self.assertEqual(stats_1["stats"]["jobs_failed"], 0)
            self.assertEqual(stats_1["stats"]["recycles"], 1)
            self.assertEqual(stats_1["workers"], {}, "Post-job RSS > 4.5 GiB must cleanly recycle worker.")
            self.assertFalse(controller.STATE["uncertain"])
            self.assertFalse(psutil.pid_exists(pid_1))

            # Lower RSS below 4.5 GiB -> next job respawns a fresh warm worker and keeps it alive.
            mocked_rss["bytes"] = int(1.0 * 1024**3)
            controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
            stats_2 = controller.get_warm_worker_stats()
            pid_2 = stats_2["workers"]["v3"]["worker_pid"]
            self.assertNotEqual(pid_2, pid_1)
            self.assertEqual(stats_2["stats"]["spawns"], 2)
            self.assertEqual(stats_2["stats"]["jobs_ok"], 2)
            self.assertTrue(psutil.pid_exists(pid_2))

            # Part B: In-flight RSS > 6.0 GiB hard-kills immediately without silent retry.
            mocked_rss["bytes"] = int(6.5 * 1024**3)
            with self.assertRaises(RuntimeError) as ctx:
                controller.one_forward(self.sample_png, "v3", auto_pixelation=False, clean_control=True)
            self.assertIn("6 GiB", str(ctx.exception))

            stats_3 = controller.get_warm_worker_stats()
            self.assertEqual(stats_3["stats"]["jobs_ok"], 2, "In-flight 6 GiB kill must never silently retry.")
            self.assertEqual(stats_3["stats"]["jobs_failed"], 1)
            self.assertEqual(stats_3["stats"]["recycles"], 2)
            self.assertEqual(stats_3["workers"], {})
            self.assertTrue(controller.STATE["uncertain"])
            self.assertFalse(psutil.pid_exists(pid_2))

    def test_cold_worker_env_opt_out_uses_single_shot_without_spawning_daemon(self) -> None:
        with (
            patch.dict(os.environ, {"DGP_COLD_WORKER": "1"}, clear=False),
            patch.object(controller, "data_path", side_effect=self._redirect_data_path),
            patch.object(controller, "verify_models", return_value={}),
            patch.object(controller.subprocess, "Popen", side_effect=self._fake_popen_wrapper),
        ):
            raw_bytes, png_bytes, meta = controller.one_forward(
                self.sample_png,
                "v3",
                auto_pixelation=False,
                clean_control=True,
            )

        self.assertGreater(len(raw_bytes), 0)
        self.assertGreater(len(png_bytes), 0)
        self.assertEqual(meta["model"], "v3")
        self.assertEqual(len(self.spawned_cmds), 1)
        self.assertIn("--request", self.spawned_cmds[0])
        self.assertIn("--result", self.spawned_cmds[0])
        self.assertNotIn("--serve", self.spawned_cmds[0])

        stats = controller.get_warm_worker_stats()
        self.assertEqual(stats["stats"]["spawns"], 0)
        self.assertEqual(stats["stats"]["cold_fallbacks"], 1)
        self.assertEqual(stats["stats"]["jobs_ok"], 0)
        self.assertEqual(stats["workers"], {})


def emit_after_latency_receipt(out_json_path: str | Path) -> dict:
    """Run the clean warm-daemon latency & parity benchmark and write `after_latency.json`."""
    _apply_laptop_zero_lag_policy()
    controller.shutdown_warm_workers()
    saved_state = dict(controller.STATE)
    with controller._WARM_WORKER_LOCK:
        saved_stats = dict(controller._WARM_WORKER_STATS)
    _reset_controller_runtime_state()

    fixtures = _load_or_synthesize_fixtures()
    baseline = fixtures["baseline"]
    if baseline is None:
        raise RuntimeError(f"Matching cold baseline JSON not found at {BASELINE_LATENCY_PATH}")

    try:
        with tempfile.TemporaryDirectory(prefix="warm_after_latency_") as td:
            work_dir = Path(td).resolve()

            def _redirect(_code_root, *parts):
                return work_dir.joinpath(*parts)

            with (
                patch.dict(os.environ, {"DGP_COLD_WORKER": "0"}, clear=False),
                patch.object(controller, "data_path", side_effect=_redirect),
            ):
                t0 = time.monotonic()
                w1_raw, w1_png, w1_meta = controller.one_forward(
                    fixtures["clean_bytes"],
                    "v3",
                    auto_pixelation=False,
                    clean_control=True,
                )
                w1_ms = (time.monotonic() - t0) * 1000.0
                stats_w1 = controller.get_warm_worker_stats()
                pid_1 = stats_w1["workers"]["v3"]["worker_pid"]
                launcher_pid = stats_w1["workers"]["v3"]["launcher_pid"]
                load_sec = stats_w1["workers"]["v3"]["load_sec"]

                t0 = time.monotonic()
                w2_raw, w2_png, w2_meta = controller.one_forward(
                    fixtures["p8_bytes"],
                    "v3",
                    auto_pixelation=True,
                )
                w2_ms = (time.monotonic() - t0) * 1000.0
                stats_w2 = controller.get_warm_worker_stats()
                pid_2 = stats_w2["workers"]["v3"]["worker_pid"]

                t0 = time.monotonic()
                w3_raw, w3_png, _w3_meta = controller.one_forward(
                    fixtures["clean_bytes"],
                    "v3",
                    auto_pixelation=False,
                    clean_control=True,
                )
                w3_ms = (time.monotonic() - t0) * 1000.0
                stats_before_shutdown = controller.get_warm_worker_stats()
                pid_3 = stats_before_shutdown["workers"]["v3"]["worker_pid"]

                stopped_count = controller.shutdown_warm_workers()
                stats_after_shutdown = controller.get_warm_worker_stats()
                worker_alive_after = psutil.pid_exists(pid_1)
                launcher_alive_after = psutil.pid_exists(launcher_pid)
    finally:
        controller.shutdown_warm_workers()
        controller.STATE.clear()
        controller.STATE.update(saved_state)
        with controller._WARM_WORKER_LOCK:
            controller._WARM_WORKER_STATS.clear()
            controller._WARM_WORKER_STATS.update(saved_stats)

    cold_1_ms = float(baseline["call_1_ms"])
    cold_2_ms = float(baseline["call_2_ms"])
    cold_total_ms = float(baseline["total_ms"])
    warm_2call_total_ms = w1_ms + w2_ms

    w1_png_sha = _sha256_bytes(w1_png)
    w1_raw_sha = _sha256_bytes(w1_raw)
    w2_png_sha = _sha256_bytes(w2_png)
    w2_raw_sha = _sha256_bytes(w2_raw)
    w3_png_sha = _sha256_bytes(w3_png)
    w3_raw_sha = _sha256_bytes(w3_raw)

    w1_raw_arr = _load_npy_bytes(w1_raw)
    w3_raw_arr = _load_npy_bytes(w3_raw)
    clean_f32 = fixtures["clean_rgb"].astype(np.float32) / np.float32(255.0)
    clean_mae = float(
        np.mean(
            np.abs(
                _decode_png_rgb256(w1_png).astype(np.float64)
                - fixtures["clean_rgb"].astype(np.float64)
            )
        )
    )
    clean_raw_max_abs_diff = float(np.max(np.abs(w1_raw_arr.astype(np.float64) - clean_f32.astype(np.float64))))
    call_3_vs_call_1_raw_max_abs_diff = float(
        np.max(np.abs(w3_raw_arr.astype(np.float64) - w1_raw_arr.astype(np.float64)))
    )

    parity = {
        "call_1_clean_restoration_sha256_match": w1_png_sha == baseline["restoration_sha256"]["call_1"],
        "call_1_clean_raw_npy_sha256_match": w1_raw_sha == baseline["raw_npy_sha256"]["call_1"],
        "call_2_p8_restoration_sha256_match": w2_png_sha == baseline["restoration_sha256"]["call_2"],
        "call_2_p8_raw_npy_sha256_match": w2_raw_sha == baseline["raw_npy_sha256"]["call_2"],
        "call_3_clean_vs_call_1_bit_exact": (w3_png_sha == w1_png_sha and w3_raw_sha == w1_raw_sha),
        "clean_mae": clean_mae,
        "clean_raw_max_abs_diff": clean_raw_max_abs_diff,
        "call_3_vs_call_1_raw_max_abs_diff": call_3_vs_call_1_raw_max_abs_diff,
    }
    raw_sha_exact = (
        parity["call_1_clean_raw_npy_sha256_match"]
        and parity["call_2_p8_raw_npy_sha256_match"]
        and parity["call_3_clean_vs_call_1_bit_exact"]
    )
    raw_max_abs_diff = 0.0 if (raw_sha_exact and clean_raw_max_abs_diff == 0.0 and call_3_vs_call_1_raw_max_abs_diff == 0.0) else None
    zero_orphan_pids = bool(stopped_count == 1 and not worker_alive_after and not launcher_alive_after)
    speedup_pct = round(((cold_total_ms - warm_2call_total_ms) / max(cold_total_ms, 1.0)) * 100.0, 2)
    call_2_savings_ms = round(cold_2_ms - w2_ms, 2)

    passed = (
        all(
            parity[k]
            for k in (
                "call_1_clean_restoration_sha256_match",
                "call_1_clean_raw_npy_sha256_match",
                "call_2_p8_restoration_sha256_match",
                "call_2_p8_raw_npy_sha256_match",
                "call_3_clean_vs_call_1_bit_exact",
            )
        )
        and clean_mae == 0.0
        and raw_max_abs_diff == 0.0
        and pid_1 == pid_2 == pid_3
        and call_2_savings_ms >= 3000.0
        and (cold_1_ms - w3_ms) >= 3000.0
        and zero_orphan_pids
    )

    receipt = {
        "schema_version": "1.0",
        "phase": "phase5_after_latency",
        "pass": bool(passed),
        "baseline_reference": "outputs/warm_worker_v4/baseline_latency.json",
        "call_1_cold_ms": round(cold_1_ms, 2),
        "call_1_warm_ms": round(w1_ms, 2),
        "call_2_cold_ms": round(cold_2_ms, 2),
        "call_2_warm_ms": round(w2_ms, 2),
        "call_3_warm_clean_ms": round(w3_ms, 2),
        "total_cold_ms": round(cold_total_ms, 2),
        "total_warm_ms": round(warm_2call_total_ms, 2),
        "speedup_pct": speedup_pct,
        "call_2_savings_ms": call_2_savings_ms,
        "worker_pid": pid_1,
        "same_worker_pid": bool(pid_1 == pid_2 == pid_3),
        "raw_max_abs_diff": raw_max_abs_diff,
        "clean_mae": clean_mae,
        "zero_orphan_pids": zero_orphan_pids,
        "env": {
            "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
            "MKL_NUM_THREADS": os.environ["MKL_NUM_THREADS"],
            "OPENBLAS_NUM_THREADS": os.environ["OPENBLAS_NUM_THREADS"],
            "NUMEXPR_NUM_THREADS": os.environ["NUMEXPR_NUM_THREADS"],
            "DGP_TORCH_THREADS": os.environ["DGP_TORCH_THREADS"],
            "windows_priority": "BELOW_NORMAL_PRIORITY_CLASS (0x4000)",
        },
        "fixtures": {
            "clean_crop": "outputs/warm_worker_v4/fixtures/clean_crop.png",
            "clean_crop_sha256": fixtures["clean_sha256"],
            "pixelated_p8_crop": "outputs/warm_worker_v4/fixtures/pixelated_p8_crop.png",
            "pixelated_p8_crop_sha256": fixtures["p8_sha256"],
        },
        "pids": {
            "call_1_worker_pid": pid_1,
            "call_2_worker_pid": pid_2,
            "call_3_worker_pid": pid_3,
            "launcher_pid": launcher_pid,
            "same_worker_pid": bool(pid_1 == pid_2 == pid_3),
        },
        "worker_load_sec": load_sec,
        "deltas": {
            "p8_warm_vs_cold_saved_ms": call_2_savings_ms,
            "p8_warm_vs_cold_speedup_x": round(cold_2_ms / max(w2_ms, 1.0), 2),
            "clean_warm_vs_cold_saved_ms": round(cold_1_ms - w3_ms, 2),
            "clean_warm_vs_cold_speedup_x": round(cold_1_ms / max(w3_ms, 1.0), 2),
            "total_2call_saved_ms": round(cold_total_ms - warm_2call_total_ms, 2),
            "total_2call_speedup_x": round(cold_total_ms / max(warm_2call_total_ms, 1.0), 2),
            "speedup_pct": speedup_pct,
        },
        "restoration_sha256": {
            "call_1": w1_png_sha,
            "call_2": w2_png_sha,
            "call_3": w3_png_sha,
        },
        "raw_npy_sha256": {
            "call_1": w1_raw_sha,
            "call_2": w2_raw_sha,
            "call_3": w3_raw_sha,
        },
        "pixelation_telemetry": {
            "call_1": {
                "pixelation_grid_period_px": w1_meta.get("pixelation_grid_period_px"),
                "pixelation_grid_confidence": w1_meta.get("pixelation_grid_confidence"),
                "pixelation_prefilter": w1_meta.get("pixelation_prefilter"),
                "pixelation_ddnm_sigma": w1_meta.get("pixelation_ddnm_sigma"),
            },
            "call_2": {
                "pixelation_grid_period_px": w2_meta.get("pixelation_grid_period_px"),
                "pixelation_grid_confidence": w2_meta.get("pixelation_grid_confidence"),
                "pixelation_prefilter": w2_meta.get("pixelation_prefilter"),
                "pixelation_ddnm_sigma": w2_meta.get("pixelation_ddnm_sigma"),
            },
        },
        "parity": parity,
        "shutdown": {
            "stopped_count": stopped_count,
            "worker_pid_exists_after_shutdown": bool(worker_alive_after),
            "launcher_pid_exists_after_shutdown": bool(launcher_alive_after),
            "stats_before_shutdown": stats_before_shutdown,
            "stats_after_shutdown": stats_after_shutdown,
        },
    }

    out_path = Path(out_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Warm worker daemon test suite and latency receipt helper.")
    parser.add_argument(
        "--emit-after-latency",
        type=str,
        default=None,
        help="Run warm-daemon benchmark and write structured after_latency JSON receipt.",
    )
    known, remainder = parser.parse_known_args()
    if known.emit_after_latency:
        doc = emit_after_latency_receipt(known.emit_after_latency)
        print(json.dumps(doc, indent=2, sort_keys=True))
        raise SystemExit(0 if doc.get("pass") else 1)
    unittest.main(argv=[sys.argv[0], *remainder])
