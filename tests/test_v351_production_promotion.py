"""Production promotion parity and integrity tests for Stage 1 V3.5.1 R1.

Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City.

Covers:
1. Default contract, manifest, verify_models(), and video_burst temporal flag default.
2. Exact 515-tensor merged CodeFormer SHA-256 parity with Kaggle V3.5.1 R1 receipt.
3. Rollback fallback to stock v341_run2 via env vars and explicit argument, plus fail-closed guard.
4. Zero-pickle LoRA NPZ inspection and tampered-file rejection.
5. Clean-control exact 0.00000 MAE no-op and zero changed bytes outside the observed support mask.
6. Exact byte size, st_nlink == 1, non-symlink, and SHA-256 pins for all 6 baseline weights + LoRA.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_APP_ROOT = REPO_ROOT / "integrated_app"
if str(INTEGRATED_APP_ROOT) in sys.path:
    sys.path.remove(str(INTEGRATED_APP_ROOT))
sys.path.insert(0, str(INTEGRATED_APP_ROOT))

from implementation import runtime, setup_models, video_burst

EXPECTED_V351_LORA_BYTES = 3938266
EXPECTED_V351_LORA_SHA256 = "bb34f9d38d61e72e6a929b0d0cc255965cbc7ea529977d6ade0677bb2ec76f7e"
EXPECTED_MERGED_FLAT_SHA256 = "0d78258e8af1d5e0c31929aa4e2b78aebe67ac780c27d8fbb9e5fac21bb76c33"
EXPECTED_MERGED_CANONICAL_SHA256 = "09b39dac8c89edfe3a03903b600adfef81753322f44fcc4fc87e4a564aa75218"
EXPECTED_STOCK_CF_CANONICAL_SHA256 = "6cb93cee937f67814edcf4625a68bae4bf8f1c2351f7306864ceefa63d4803bd"

PINNED_BASELINE_WEIGHTS = {
    "checkpoints/dgp_epoch_5.pth": (
        15274647,
        "ae314c965daccd9cf003fadad9139ffc1d65f98b12e3fba6f0bc105a88ac1e4e",
    ),
    "integrated_app/models/implementation/codeformer.pth": (
        376637898,
        "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
    ),
    "integrated_app/models/implementation/v34_precond_modules.npz": (
        9065704,
        "1b8267cdeb1da7f4ee86dbf84a43f645981c643896a8db5c85303ed648586a55",
    ),
    "integrated_app/models/completion/codeformer_completion_r2.pth": (
        370773572,
        "ed9f92baf06a73090343ad00cdc23b8493c9dde738a90cde9bdb650e69fee07c",
    ),
    "integrated_app/models/detection/ediffiqa_tiny_jun2024.onnx": (
        7272678,
        "9426c899cc0f01665240cb7d9e7f98e18e24e456c178326c771a43da289bfc6a",
    ),
    "integrated_app/models/occlusion/2d106det.onnx": (
        5030888,
        "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf",
    ),
}

PROMOTED_LORA_COPIES = {
    "integrated_app/implementation/assets/v351_r1_lora.npz": (
        EXPECTED_V351_LORA_BYTES,
        EXPECTED_V351_LORA_SHA256,
    ),
    "integrated_app/models/implementation/v351_r1_lora.npz": (
        EXPECTED_V351_LORA_BYTES,
        EXPECTED_V351_LORA_SHA256,
    ),
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_backbone_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop(runtime.BACKBONE_ENV_VAR, None)
    env.pop(runtime.DISABLE_V351_ENV_VAR, None)
    return env


def _build_lora_npz_bytes(arrays: dict[str, np.ndarray], meta_obj: object) -> bytes:
    payload: dict[str, np.ndarray] = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in arrays.items()}
    if isinstance(meta_obj, bytes):
        meta_bytes = meta_obj
    else:
        meta_bytes = json.dumps(meta_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload[runtime.V351_LORA_META_KEY] = np.frombuffer(meta_bytes, dtype=np.uint8)
    buf = io.BytesIO()
    np.savez(buf, **payload)
    return buf.getvalue()


class V351ProductionPromotionTests(unittest.TestCase):
    """Deterministic production promotion tests reusing class-level loaded restorers."""

    net_v351 = None
    net_v341 = None
    lora_raw_bytes: bytes = b""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        try:
            import torch

            threads = int(os.environ.get("DGP_TORCH_THREADS", "2"))
            if threads > 0:
                torch.set_num_threads(threads)
        except Exception:
            pass

        with patch.dict(os.environ, _clean_backbone_env(), clear=True):
            cls.net_v351 = runtime.load_frozen_cpu_restorer("v3")
        with patch.dict(
            os.environ,
            {**_clean_backbone_env(), runtime.DISABLE_V351_ENV_VAR: "1"},
            clear=True,
        ):
            with patch.object(
                runtime,
                "inspect_v351_lora_npz",
                side_effect=AssertionError("LoRA loader must not run under rollback"),
            ):
                cls.net_v341 = runtime.load_frozen_cpu_restorer("v3")
        cls.lora_raw_bytes = (runtime.MODEL_DIR / "v351_r1_lora.npz").read_bytes()

    def test_default_contract_and_manifest_pin_v351_r1(self) -> None:
        models_json_path = INTEGRATED_APP_ROOT / "implementation" / "models.json"
        raw_manifest = json.loads(models_json_path.read_text(encoding="utf-8"))
        self.assertEqual(raw_manifest["schema_version"], 1)
        self.assertEqual(raw_manifest["default_model"], "v3")
        self.assertEqual(raw_manifest["active_backbone_variant"], "v351_r1")
        self.assertEqual(raw_manifest["fallback_backbone_variant"], "v341_run2")
        self.assertEqual(raw_manifest["assets"]["v351_r1_lora"]["filename"], "v351_r1_lora.npz")
        self.assertEqual(raw_manifest["assets"]["v351_r1_lora"]["size"], EXPECTED_V351_LORA_BYTES)
        self.assertEqual(raw_manifest["assets"]["v351_r1_lora"]["sha256"], EXPECTED_V351_LORA_SHA256)

        manifest = setup_models.load_manifest()
        self.assertEqual(
            set(manifest["assets"]),
            {"fbcnn_color", "codeformer_base", "v34_precond_modules", "v351_r1_lora"},
        )
        verified = setup_models.verify_models(manifest)
        self.assertEqual(set(verified), set(manifest["assets"]))
        self.assertEqual(verified["v351_r1_lora"].name, "v351_r1_lora.npz")

        with patch.dict(os.environ, _clean_backbone_env(), clear=True):
            contract = runtime.model_contract("v3")
        self.assertEqual(contract["backbone_variant"], "v351_r1")
        self.assertEqual(contract["arch_variant"], "v34")
        self.assertEqual(contract["frozen_tensors"], 859)
        self.assertEqual(
            set(contract["assets"]),
            {"codeformer.pth", "v34_precond_modules.npz", "v351_r1_lora.npz"},
        )
        self.assertEqual(
            contract["assets"]["v351_r1_lora.npz"],
            {"bytes": EXPECTED_V351_LORA_BYTES, "sha256": EXPECTED_V351_LORA_SHA256},
        )
        self.assertEqual(contract["codeformer_merged_flat_sha256"], EXPECTED_MERGED_FLAT_SHA256)
        self.assertEqual(contract["codeformer_state_sha"], EXPECTED_MERGED_CANONICAL_SHA256)

        sig = inspect.signature(video_burst.select_and_fuse_burst)
        self.assertIn("enable_v35_temporal_fusion", sig.parameters)
        self.assertIs(sig.parameters["enable_v35_temporal_fusion"].default, False)

    def test_merged_515_tensor_sha256_exact_kaggle_parity(self) -> None:
        net = self.net_v351
        self.assertIsNotNone(net)
        self.assertEqual(net.validate_invariants(), {"pass": True, "frozen_tensors": 859, "model": "v3"})
        base_sd = net.base.state_dict()
        self.assertEqual(len(base_sd), 515)
        self.assertEqual([k for k in base_sd if "lora_" in k], [])
        self.assertTrue(
            all("lora" not in type(module).__name__.lower() for module in net.base.modules())
        )
        flat_sha = runtime.merged_codeformer_flat_sha256(base_sd)
        self.assertEqual(flat_sha, EXPECTED_MERGED_FLAT_SHA256)
        canonical_sha = runtime.numpy_state_sha(
            {name: tensor.detach().cpu().contiguous().numpy() for name, tensor in base_sd.items()}
        )
        self.assertEqual(canonical_sha, EXPECTED_MERGED_CANONICAL_SHA256)
        self.assertEqual(net.provenance["backbone_variant"], "v351_r1")
        self.assertEqual(net.provenance["codeformer_merged_flat_sha256"], EXPECTED_MERGED_FLAT_SHA256)
        self.assertEqual(net.provenance["codeformer_state_sha"], EXPECTED_MERGED_CANONICAL_SHA256)

    def test_rollback_fallback_v341_run2_env_and_arg(self) -> None:
        clean_env = _clean_backbone_env()

        # 1. Env var DGP_STAGE1_BACKBONE=v341_run2 (verified both at contract level and live loaded model)
        with patch.dict(os.environ, {**clean_env, runtime.BACKBONE_ENV_VAR: "v341_run2"}, clear=True):
            self.assertEqual(runtime.resolve_backbone_variant(), "v341_run2")
            c_env = runtime.model_contract("v3")
        self.assertEqual(c_env["backbone_variant"], "v341_run2")
        self.assertEqual(c_env["codeformer_state_sha"], EXPECTED_STOCK_CF_CANONICAL_SHA256)
        self.assertIsNone(c_env["codeformer_merged_flat_sha256"])
        self.assertEqual(set(c_env["assets"]), {"codeformer.pth", "v34_precond_modules.npz"})

        # 2. Kill-switch DGP_DISABLE_V351_LORA=1 (also overrides DGP_STAGE1_BACKBONE=v351_r1)
        with patch.dict(
            os.environ,
            {**clean_env, runtime.BACKBONE_ENV_VAR: "v351_r1", runtime.DISABLE_V351_ENV_VAR: "1"},
            clear=True,
        ):
            self.assertEqual(runtime.resolve_backbone_variant(), "v341_run2")
            c_disable = runtime.model_contract("v3")
        self.assertEqual(c_disable["backbone_variant"], "v341_run2")
        self.assertEqual(c_disable["codeformer_state_sha"], EXPECTED_STOCK_CF_CANONICAL_SHA256)
        self.assertIsNone(c_disable["codeformer_merged_flat_sha256"])
        self.assertEqual(set(c_disable["assets"]), {"codeformer.pth", "v34_precond_modules.npz"})

        # 3. Explicit backbone_variant="v341_run2" argument
        with patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(runtime.resolve_backbone_variant("v341_run2"), "v341_run2")
            c_arg = runtime.model_contract("v3", backbone_variant="v341_run2")
        self.assertEqual(c_arg["backbone_variant"], "v341_run2")
        self.assertEqual(c_arg["codeformer_state_sha"], EXPECTED_STOCK_CF_CANONICAL_SHA256)
        self.assertIsNone(c_arg["codeformer_merged_flat_sha256"])
        self.assertEqual(set(c_arg["assets"]), {"codeformer.pth", "v34_precond_modules.npz"})

        # 4. Live loaded stock CodeFormer model invariants & exact canonical state SHA-256
        #    (loaded in setUpClass under DGP_DISABLE_V351_LORA=1 with inspect_v351_lora_npz forbidden)
        net_fb = self.net_v341
        self.assertIsNotNone(net_fb)
        self.assertEqual(net_fb.validate_invariants(), {"pass": True, "frozen_tensors": 859, "model": "v3"})
        self.assertEqual(net_fb.provenance["backbone_variant"], "v341_run2")
        self.assertEqual(net_fb.provenance["codeformer_state_sha"], EXPECTED_STOCK_CF_CANONICAL_SHA256)
        self.assertIsNone(net_fb.provenance["codeformer_merged_flat_sha256"])
        fb_canonical_sha = runtime.numpy_state_sha(
            {name: tensor.detach().cpu().contiguous().numpy() for name, tensor in net_fb.base.state_dict().items()}
        )
        self.assertEqual(fb_canonical_sha, EXPECTED_STOCK_CF_CANONICAL_SHA256)

        # 5. Precedence: explicit backbone_variant="v351_r1" overrides DGP_DISABLE_V351_LORA=1
        with patch.dict(
            os.environ,
            {**clean_env, runtime.DISABLE_V351_ENV_VAR: "1"},
            clear=True,
        ):
            self.assertEqual(runtime.resolve_backbone_variant("v351_r1"), "v351_r1")
            c_override = runtime.model_contract("v3", backbone_variant="v351_r1")
        self.assertEqual(c_override["backbone_variant"], "v351_r1")
        self.assertEqual(c_override["codeformer_merged_flat_sha256"], EXPECTED_MERGED_FLAT_SHA256)

        # 6. Fail-closed on unknown backbone variant (env var and explicit arg)
        with patch.dict(os.environ, {**clean_env, runtime.BACKBONE_ENV_VAR: "invalid_xyz"}, clear=True):
            with self.assertRaises(ValueError):
                runtime.resolve_backbone_variant()
            with self.assertRaises(ValueError):
                runtime.model_contract("v3")
            with self.assertRaises(ValueError):
                runtime.load_frozen_cpu_restorer("v3")
        with self.assertRaises(ValueError):
            runtime.load_frozen_cpu_restorer("v3", backbone_variant="invalid_xyz")

    def test_tamper_and_corrupt_lora_fail_closed(self) -> None:
        arrays, meta = runtime.inspect_v351_lora_npz(self.lora_raw_bytes)
        self.assertEqual(len(arrays), 166)
        self.assertEqual(runtime.numpy_state_sha(arrays), runtime.V351_LORA_STATE)

        # 1. NaN injection rejected
        nan_arrays = {k: v.copy() for k, v in arrays.items()}
        first_key = next(iter(sorted(nan_arrays)))
        nan_arrays[first_key].flat[0] = np.nan
        with self.assertRaises(ValueError):
            runtime.inspect_v351_lora_npz(_build_lora_npz_bytes(nan_arrays, meta))

        # 2. Zip path traversal rejected
        traversal_buf = io.BytesIO()
        with zipfile.ZipFile(traversal_buf, "w") as archive:
            archive.writestr("../escape.npy", b"bad")
        with self.assertRaises(ValueError):
            runtime.inspect_v351_lora_npz(traversal_buf.getvalue())

        # 3. Bad metadata rejected (bad format, bad rank, bad group_scales, invalid JSON)
        for bad_meta in (
            {**meta, "format": "unexpected_v99"},
            {**meta, "rank": 16},
            {**meta, "group_scales": {**meta["group_scales"], "cft": 0.99}},
            b"{not valid json",
        ):
            with self.assertRaises(ValueError):
                runtime.inspect_v351_lora_npz(_build_lora_npz_bytes(arrays, bad_meta))

        # 4. 1-byte tampered v351_r1_lora.npz fails load_frozen_cpu_restorer with ValueError
        scratch_dir = runtime.ROOT / "scratch"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch_dir) as tmp_dir:
            tamper_dir = Path(tmp_dir)
            shutil.copyfile(runtime.MODEL_DIR / "codeformer.pth", tamper_dir / "codeformer.pth")
            shutil.copyfile(
                runtime.MODEL_DIR / "v34_precond_modules.npz",
                tamper_dir / "v34_precond_modules.npz",
            )
            tampered_lora = bytearray(self.lora_raw_bytes)
            tampered_lora[-1] ^= 0xFF
            (tamper_dir / "v351_r1_lora.npz").write_bytes(bytes(tampered_lora))
            with patch.dict(os.environ, _clean_backbone_env(), clear=True):
                with self.assertRaises(ValueError) as ctx:
                    runtime.load_frozen_cpu_restorer("v3", model_dir=tamper_dir)
            self.assertIn("v351_r1_lora.npz", str(ctx.exception))

    def test_clean_control_exact_zero_mae_and_outside_mask_zero_bytes(self) -> None:
        import torch

        rng = np.random.default_rng(20261230)
        clean_crop = rng.integers(15, 240, size=(180, 120, 3), dtype=np.uint8)
        canvas, obs, _, _ = runtime.prepare_crop(clean_crop)
        self.assertFalse(obs.all())

        net = self.net_v351
        self.assertIsNotNone(net)
        with torch.no_grad():
            out = net.restore_canvas(
                canvas,
                observed=obs,
                verify_weights=False,
                auto_pixelation=True,
                clean_control=True,
            )

        expected_f32 = canvas.astype(np.float32) / np.float32(255.0)
        diff = np.abs(out - expected_f32)
        self.assertEqual(float(np.mean(diff)), 0.0)
        self.assertEqual(float(np.max(diff)), 0.0)
        self.assertEqual(net.last_base_calls, 0)
        self.assertEqual(net.last_telemetry["backbone_variant"], "v351_r1")
        self.assertEqual(net.last_telemetry["codeformer_merged_flat_sha256"], EXPECTED_MERGED_FLAT_SHA256)
        self.assertEqual(net.last_telemetry["pixelation_prefilter"], "clean_noop")

        raw_delivered, pixels_delivered = runtime.delivered_views(out, canvas, obs)
        outside_px_changed = sum(
            a != b for a, b in zip(pixels_delivered[~obs].tobytes(), canvas[~obs].tobytes())
        )
        outside_raw_changed = sum(
            a != b for a, b in zip(raw_delivered[~obs].tobytes(), expected_f32[~obs].tobytes())
        )
        self.assertEqual(outside_px_changed, 0)
        self.assertEqual(outside_raw_changed, 0)

    def test_six_pinned_baseline_weights_unmodified_nlink1(self) -> None:
        all_targets = {**PINNED_BASELINE_WEIGHTS, **PROMOTED_LORA_COPIES}
        self.assertEqual(len(PINNED_BASELINE_WEIGHTS), 6)
        for rel_path, (expected_bytes, expected_sha256) in all_targets.items():
            with self.subTest(path=rel_path):
                path = REPO_ROOT / rel_path
                self.assertTrue(path.is_file(), f"Missing pinned asset: {rel_path}")
                self.assertFalse(path.is_symlink(), f"Symlink refused for pinned asset: {rel_path}")
                st = path.lstat()
                self.assertEqual(st.st_nlink, 1, f"Hardlink count must be 1: {rel_path}")
                self.assertEqual(st.st_size, expected_bytes, f"Byte size mismatch: {rel_path}")
                self.assertEqual(_sha256_file(path), expected_sha256, f"SHA-256 mismatch: {rel_path}")


if __name__ == "__main__":
    unittest.main()
