"""Deterministic CPU unit tests for V3.4.1 FP16 AMP, Multi-GPU DataParallel, and Opt-In Tuning Flags.

Verifies:
1. Mutual exclusion of `--fp16-amp` and `--bf16` (CLI fail-closed `ValueError` + `_autocast_ctx`).
2. FP16 AMP + `GradScaler` step mechanics:
   - `train_step_stage2_v34(..., fp16_amp=..., scaler=...)` produces finite loss/metrics, finite grads ONLY
     on trainable `model.v3` (344) params, zero grads/mutation on frozen `model.base` (515) params, and
     executes all `V34Stage2Loss` components strictly in FP32 even when forward/teacher emit float16 tensors.
   - Simulated `GradScaler` overflow (`scale_after < scale_before`) skips `sched_g.step()` and
     `ema.update(base_model)`, increments `amp_overflow_skips`, and round-trips `scaler` state &
     `amp_overflow_skips` through atomic checkpoints.
3. `--multi-gpu` / `DataParallel` safety & `344`-tensor NPZ schema parity:
   - `_unwrap_model`, `V3EMA` (`__init__`, `update`, `copy_to`, `restore`), and `atomic_export_v3_npz`
     produce bit-exact identical 344-tensor `v34` NPZ files matching unwrapped export (keys, shapes, dtypes, SHA-256).
   - `_forward_model` dispatches to `model.module` when `batch_size < len(device_ids)` and uses `model`
     when `batch_size >= len(device_ids)`.
   - `CodeFormerV3Restorer.forward` output dict tensors all have batch dim 0 (valid for `DataParallel` gather)
     and `model.base.training` stays `False` during training steps.
4. Opt-in tuning CLI flags (`--lr-scale`, `--w-arcface`, `--w-id-lock`, `--soup-alphas`):
   - Default values leave legacy `build_optimizer_and_scheduler`, `V34Stage2Loss`, and Pareto Soup alphas
     bit-exact unchanged.
   - Explicit values take effect cleanly; invalid `--soup-alphas`, `--lr-scale`, `--w-arcface`, `--w-id-lock`
     fail closed with `ValueError`.
5. End-to-end 1-step CPU smoke `train_v3.main(...)` with V3.4.1 pixelation + AMP/multi-GPU/tuning flags
   succeeds cleanly, logs required telemetry in `journal.jsonl`, and exports a valid 344-tensor `v3_modules_ema.npz`.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

# Strictly cap CPU threads for deterministic, zero-lag execution
torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.codeformer_restoration_v3 import architecture_v3 as arch_mod
from research.codeformer_restoration_v3.architecture_v3 import (
    CodeFormerV3Restorer,
    detect_v3_npz_variant,
    load_v3_npz,
    v3_shapes,
)
from research.codeformer_restoration_v3.datasets_v3 import V3RestorationDataset
from research.codeformer_restoration_v3.losses_v3 import (
    PatchGANDiscriminator,
    Stage2Loss,
    Stage3GANHelper,
    V34Stage2Loss,
)
from research.codeformer_restoration_v3 import train_v3
from scripts.gate_v341_candidate import validate_v34_npz_file


# ---------------------------------------------------------------------------
# Deterministic Synthetic Helpers & CPU DataParallel / AMP Test Doubles
# ---------------------------------------------------------------------------


def _make_synthetic_face_u8(size: int = 512, seed_offset: int = 0) -> np.ndarray:
    """Create a deterministic, high-contrast synthetic RGB face-like image (uint8 HxWx3)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    yn = (yy / max(size - 1, 1)) * 2.0 - 1.0
    xn = (xx / max(size - 1, 1)) * 2.0 - 1.0

    r = 0.25 + 0.15 * np.sin((xn + 0.1 * seed_offset) * 3.1) + 0.08 * yn
    g = 0.22 + 0.12 * np.cos((yn - 0.1 * seed_offset) * 2.7) + 0.06 * xn
    b = 0.28 + 0.10 * np.sin((xn - yn) * 4.0)

    face_mask = ((xn / 0.58) ** 2 + (yn / 0.72) ** 2) <= 1.0
    r = np.where(face_mask, 0.78 - 0.12 * xn * xn - 0.08 * yn, r)
    g = np.where(face_mask, 0.62 - 0.10 * xn * xn - 0.06 * yn, g)
    b = np.where(face_mask, 0.52 - 0.08 * xn * xn - 0.05 * yn, b)

    for ex in (-0.24, 0.24):
        eye = ((xn - ex) / 0.09) ** 2 + ((yn + 0.08) / 0.05) ** 2 <= 1.0
        r = np.where(eye, 0.12, r)
        g = np.where(eye, 0.10, g)
        b = np.where(eye, 0.10, b)

    mouth = ((xn / 0.20) ** 2 + ((yn - 0.36) / 0.05) ** 2) <= 1.0
    r = np.where(mouth, 0.72, r)
    g = np.where(mouth, 0.24, g)
    b = np.where(mouth, 0.26, b)

    stripes = (np.sin(xn * 24.0) * np.cos(yn * 24.0)) * 0.05
    img = np.stack([r + stripes, g + stripes * 0.8, b + stripes * 0.6], axis=-1)
    return np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8)


def _make_v34_pixelation_batch(batch_size: int = 1, seed: int = 42) -> Dict[str, Any]:
    """Generate a deterministic synthetic V3.4.1 pixelation batch via V3RestorationDataset."""
    with tempfile.TemporaryDirectory() as tmp:
        img_dir = Path(tmp) / "imgs"
        img_dir.mkdir(parents=True, exist_ok=True)
        for i in range(max(1, batch_size)):
            Image.fromarray(_make_synthetic_face_u8(512, seed_offset=i + 1)).save(
                img_dir / f"ffhq_{i + 1:05d}.png"
            )
        ds = V3RestorationDataset(
            data_dir=img_dir,
            split_guard=None,
            split="train",
            prepare_crop_prob=0.0,
            seed=seed,
            calibration="v34",
            include_pixelation_regimes=True,
        )
        regimes = ("compound_jpeg_mosaic_bspline", "pixelation_mosaic_bspline")
        items = [ds[(i, regimes[i % len(regimes)])] for i in range(batch_size)]
    batch: Dict[str, Any] = {}
    for key in items[0]:
        if isinstance(items[0][key], torch.Tensor):
            batch[key] = torch.stack([it[key] for it in items], dim=0)
        else:
            batch[key] = [it[key] for it in items]
    return batch


def _cast_floating_to_half(obj: Any) -> Any:
    """Recursively cast floating-point tensors to float16 while preserving autograd."""
    if isinstance(obj, torch.Tensor):
        return obj.half() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: _cast_floating_to_half(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cast_floating_to_half(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cast_floating_to_half(v) for v in obj)
    return obj


def _gather_cpu_dim0(outputs: Sequence[Any]) -> Any:
    """CPU equivalent of torch.nn.parallel.gather along dim=0 for nested dicts/tensors/None."""
    first = outputs[0]
    if first is None:
        assert all(o is None for o in outputs)
        return None
    if isinstance(first, torch.Tensor):
        return torch.cat(list(outputs), dim=0)
    if isinstance(first, dict):
        return {k: _gather_cpu_dim0([o[k] for o in outputs]) for k in first}
    if isinstance(first, tuple):
        return tuple(_gather_cpu_dim0([o[i] for o in outputs]) for i in range(len(first)))
    if isinstance(first, list):
        return [_gather_cpu_dim0([o[i] for o in outputs]) for i in range(len(first))]
    raise TypeError(f"Unsupported type for DataParallel gather: {type(first)}")


class _CPUDataParallel(nn.DataParallel):
    """CPU-safe nn.DataParallel subclass simulating multi-GPU scatter/apply/gather on dim=0."""

    def __init__(self, module: nn.Module, device_ids: Sequence[int] = (0, 1)):
        nn.Module.__init__(self)
        self.module = module
        self.device_ids = list(device_ids)
        self.output_device = self.device_ids[0]
        self.dim = 0
        self.dp_forward_calls = 0

    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        self.dp_forward_calls += 1
        batch_size = int(inputs[0].shape[0])
        n_chunks = min(len(self.device_ids), batch_size)
        if n_chunks <= 1:
            return self.module(*inputs, **kwargs)
        chunked_inputs = [
            torch.chunk(x, n_chunks, dim=0) if isinstance(x, torch.Tensor) else [x] * n_chunks
            for x in inputs
        ]
        replica_outputs = [
            self.module(*(c[i] for c in chunked_inputs), **kwargs)
            for i in range(n_chunks)
        ]
        return _gather_cpu_dim0(replica_outputs)


class _HalfOutputModelAdapter(nn.Module):
    """Simulates CUDA FP16 autocast returning float16 forward & teacher tensors on CPU."""

    def __init__(self, inner: CodeFormerV3Restorer):
        super().__init__()
        self.inner = inner
        self.last_return_enc_gt: Optional[bool] = None

    def encode_gt_teacher(
        self,
        gt_512: torch.Tensor,
        observed_mask: Optional[torch.Tensor] = None,
        *,
        return_enc_gt: bool = True,
    ) -> Dict[str, Any]:
        self.last_return_enc_gt = bool(return_enc_gt)
        return _cast_floating_to_half(
            self.inner.encode_gt_teacher(gt_512, observed_mask=observed_mask, return_enc_gt=return_enc_gt)
        )

    def forward(self, x_256: torch.Tensor, observed_mask: Optional[torch.Tensor] = None, **kwargs: Any) -> Dict[str, Any]:
        return _cast_floating_to_half(self.inner(x_256, observed_mask, **kwargs))


class _FP32AssertingV34Stage2Loss(V34Stage2Loss):
    """Spy V34Stage2Loss asserting every floating-point tensor entering loss calculation is FP32."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.checked_float_tensors = 0
        self.non_fp32_violations: List[str] = []

    def _audit_fp32(self, obj: Any, path: str) -> None:
        if isinstance(obj, torch.Tensor):
            if obj.is_floating_point():
                self.checked_float_tensors += 1
                if obj.dtype != torch.float32:
                    self.non_fp32_violations.append(f"{path}:{obj.dtype}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._audit_fp32(v, f"{path}.{k}")
        elif isinstance(obj, (list, tuple)):
            for idx, v in enumerate(obj):
                self._audit_fp32(v, f"{path}[{idx}]")

    def forward(self, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, Dict[str, float]]:
        for idx, arg in enumerate(args):
            self._audit_fp32(arg, f"arg[{idx}]")
        for k, v in kwargs.items():
            self._audit_fp32(v, k)
        loss, metrics = super().forward(*args, **kwargs)
        if loss.dtype != torch.float32:
            self.non_fp32_violations.append(f"loss:{loss.dtype}")
        return loss, metrics


def _collect_tensor_shapes_and_check_batch_dim(
    obj: Any, expected_batch: int, prefix: str = "out"
) -> List[Tuple[str, Tuple[int, ...]]]:
    """Recursively verify every non-None tensor has batch dimension 0 == expected_batch."""
    found: List[Tuple[str, Tuple[int, ...]]] = []
    if obj is None:
        return found
    if isinstance(obj, torch.Tensor):
        if obj.ndim < 1 or int(obj.shape[0]) != expected_batch:
            raise AssertionError(
                f"Tensor {prefix} has shape {tuple(obj.shape)}; expected batch dim 0 == {expected_batch}"
            )
        found.append((prefix, tuple(obj.shape)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_collect_tensor_shapes_and_check_batch_dim(v, expected_batch, f"{prefix}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found.extend(_collect_tensor_shapes_and_check_batch_dim(v, expected_batch, f"{prefix}[{i}]"))
    return found


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Mutual Exclusion of --fp16-amp and --bf16
# ---------------------------------------------------------------------------


class TestAmpFlagMutualExclusion(unittest.TestCase):
    def test_cli_fp16_amp_and_bf16_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "bf16.*fp16-amp|fp16-amp.*bf16"):
                train_v3.main(
                    [
                        "--stage",
                        "2v4",
                        "--out-dir",
                        str(Path(tmp) / "out"),
                        "--bf16",
                        "--fp16-amp",
                        "--device",
                        "cpu",
                        "--allow-random-base",
                        "--no-lpips",
                        "--no-arcface",
                        "--no-split-guard",
                    ]
                )

    def test_autocast_ctx_rejects_both_simultaneously(self) -> None:
        for dev_str in ("cpu", "cuda"):
            with self.assertRaisesRegex(ValueError, "bf16.*fp16_amp|fp16_amp.*bf16"):
                train_v3._autocast_ctx(torch.device(dev_str), bf16=True, fp16_amp=True)

        # Single-flag & off modes succeed cleanly on CPU (nullcontext fallback)
        for bf16, fp16 in ((False, False), (True, False), (False, True)):
            with train_v3._autocast_ctx(torch.device("cpu"), bf16=bf16, fp16_amp=fp16):
                x = torch.ones((2, 2), dtype=torch.float32)
                self.assertEqual(x.dtype, torch.float32)

        with train_v3._fp32_ctx(torch.device("cpu")):
            y = torch.ones((2, 2), dtype=torch.float32)
            self.assertEqual(y.dtype, torch.float32)


# ---------------------------------------------------------------------------
# 2. FP16 AMP + GradScaler Step & Overflow Mechanics
# ---------------------------------------------------------------------------


class TestFp16AmpAndGradScalerMechanics(unittest.TestCase):
    def test_cast_tensors_to_fp32_preserves_autograd_and_non_float_types(self) -> None:
        w = torch.randn((2, 3), dtype=torch.float32, requires_grad=True)
        half_t = (w * 2.0).half()
        bf16_t = (w + 1.0).bfloat16()
        idx_t = torch.tensor([1, 2], dtype=torch.int64)
        mask_t = torch.tensor([True, False], dtype=torch.bool)
        nested = {
            "a": half_t,
            "b": [bf16_t, idx_t, None],
            "c": (mask_t, "meta"),
        }
        casted = train_v3._cast_tensors_to_fp32(nested)
        self.assertEqual(casted["a"].dtype, torch.float32)
        self.assertEqual(casted["b"][0].dtype, torch.float32)
        self.assertEqual(casted["b"][1].dtype, torch.int64)
        self.assertIsNone(casted["b"][2])
        self.assertEqual(casted["c"][0].dtype, torch.bool)
        self.assertEqual(casted["c"][1], "meta")

        (casted["a"].sum() + casted["b"][0].sum()).backward()
        self.assertIsNotNone(w.grad)
        self.assertEqual(w.grad.dtype, torch.float32)
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertTrue(torch.allclose(w.grad, torch.full_like(w, 3.0)))

    def test_train_step_stage2_v34_fp16_amp_scaler_fp32_loss_and_grads(self) -> None:
        torch.manual_seed(77)
        np.random.seed(77)
        device = torch.device("cpu")

        model = CodeFormerV3Restorer(
            codeformer_weights_path=None,
            grad_checkpoint=True,
            arch_variant="v34",
        ).to(device)
        train_v3.configure_stage_trainability(model, "2v4")
        model.train()
        self.assertFalse(model.base.training)

        v3_params = list(model.v3.named_parameters())
        base_params = list(model.base.named_parameters())
        self.assertEqual(len(v3_params), 344)
        self.assertEqual(len(base_params), 515)

        base_before = {name: p.detach().clone() for name, p in base_params}
        v3_before = {name: p.detach().clone() for name, p in v3_params}

        adapter = _HalfOutputModelAdapter(model)
        loss_fn = _FP32AssertingV34Stage2Loss(
            lpips_model=None,
            arcface_model=None,
            device=device,
            w_code=0.20,
            w_block_cons=0.25,
            w_anti_ring=0.15,
        )
        opt_g, sched_g = train_v3.build_optimizer_and_scheduler(
            model, "2v4", max_steps=10, lr_override=1e-3, warmup_steps=0
        )
        scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=1024.0)
        batch = _make_v34_pixelation_batch(batch_size=1, seed=77)

        opt_g.zero_grad(set_to_none=True)
        metrics = train_v3.train_step_stage2_v34(
            adapter,
            loss_fn,
            batch,
            device=device,
            bf16=False,
            grad_accum=1,
            fp16_amp=True,
            scaler=scaler,
        )

        # Every floating-point tensor entering V34Stage2Loss was strictly FP32 despite float16 forward/teacher
        self.assertIs(adapter.last_return_enc_gt, False)
        self.assertGreater(loss_fn.checked_float_tensors, 10)
        self.assertEqual(loss_fn.non_fp32_violations, [], f"Non-FP32 tensors in loss: {loss_fn.non_fp32_violations}")
        self.assertFalse(model.base.training)

        # All returned metrics finite and pixelation terms active
        for k, v in metrics.items():
            self.assertTrue(math.isfinite(float(v)), f"Non-finite metric {k}={v}")
        self.assertGreater(metrics["loss_total"], 0.0)
        self.assertGreater(metrics["l_block_cons"], 0.0)

        # Finite grads ONLY on all 344 trainable v3 params; strictly None on all 515 frozen base params
        per_mod_gnorm = {"deg_encoder": 0.0, "photo_net": 0.0, "pre_net": 0.0}
        for name, p in v3_params:
            self.assertIsNotNone(p.grad, f"Missing grad on {name}")
            self.assertEqual(p.grad.dtype, torch.float32)
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {name}")
            per_mod_gnorm[name.split(".", 1)[0]] += float(p.grad.detach().norm().item())
        for mod_name, gn in per_mod_gnorm.items():
            self.assertGreater(gn, 0.0, f"Zero grad norm on v3 module {mod_name}")

        for name, p in base_params:
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad, f"Frozen base param received grad: {name}")

        # Complete GradScaler step cleanly without overflow
        scale_before = float(scaler.get_scale())
        scaler.unscale_(opt_g)
        nn.utils.clip_grad_norm_([p for _, p in v3_params], 1.0)
        scaler.step(opt_g)
        scaler.update()
        scale_after = float(scaler.get_scale())
        opt_g.zero_grad(set_to_none=True)
        sched_g.step()

        self.assertEqual(scale_before, 1024.0)
        self.assertEqual(scale_after, 1024.0)

        # Frozen base weights strictly bit-exact unchanged; all 3 v3 submodules updated
        for name, p in base_params:
            self.assertTrue(torch.equal(base_before[name], p.detach()), f"Frozen base mutated: {name}")

        per_mod_delta = {"deg_encoder": 0.0, "photo_net": 0.0, "pre_net": 0.0}
        for name, p in v3_params:
            mod = name.split(".", 1)[0]
            per_mod_delta[mod] = max(per_mod_delta[mod], float((p.detach() - v3_before[name]).abs().max().item()))
        for mod_name, delta in per_mod_delta.items():
            self.assertGreater(delta, 0.0, f"v3 module {mod_name} did not update after GradScaler step")

    def test_grad_scaler_overflow_skips_sched_and_ema_and_ckpt_roundtrip(self) -> None:
        torch.manual_seed(11)
        model = CodeFormerV3Restorer(codeformer_weights_path=None, arch_variant="v34")
        train_v3.configure_stage_trainability(model, "2v4")

        opt_g, sched_g = train_v3.build_optimizer_and_scheduler(
            model, "2v4", max_steps=20, lr_override=1e-3, warmup_steps=5
        )
        ema = train_v3.V3EMA(model, decay=0.99)
        scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=2048.0, backoff_factor=0.5, growth_interval=100)
        amp_overflow_skips = 0

        # Snapshot state before simulated overflow step
        v3_params = [p for p in model.v3.parameters() if p.requires_grad]
        weights_before = [p.detach().clone() for p in v3_params]
        ema_shadow_before = {k: v.detach().clone() for k, v in ema.shadow.items()}
        lr_before = float(opt_g.param_groups[0]["lr"])
        sched_epoch_before = int(sched_g.last_epoch)

        # 1) Simulated FP16 overflow (inf gradient) via _backward_loss + real GradScaler
        loss_overflow = v3_params[0].sum() * float("inf")
        train_v3._backward_loss(loss_overflow, grad_accum=1, scaler=scaler)

        scale_before = float(scaler.get_scale())
        scaler.unscale_(opt_g)
        nn.utils.clip_grad_norm_(v3_params, 1.0)
        scaler.step(opt_g)
        scaler.update()
        scale_after = float(scaler.get_scale())
        overflow_skipped = scale_after < scale_before
        opt_g.zero_grad(set_to_none=True)
        if overflow_skipped:
            amp_overflow_skips += 1
        else:
            sched_g.step()
            ema.update(model)

        self.assertTrue(overflow_skipped, "Expected GradScaler overflow to reduce scale")
        self.assertEqual(scale_before, 2048.0)
        self.assertEqual(scale_after, 1024.0)
        self.assertEqual(amp_overflow_skips, 1)
        self.assertEqual(ema.num_updates, 0)
        self.assertEqual(int(sched_g.last_epoch), sched_epoch_before)
        self.assertEqual(float(opt_g.param_groups[0]["lr"]), lr_before)
        for before_t, p in zip(weights_before, v3_params):
            self.assertTrue(torch.equal(before_t, p.detach()), "Weights mutated despite GradScaler overflow skip")
        for k, before_s in ema_shadow_before.items():
            self.assertTrue(torch.equal(before_s, ema.shadow[k]), f"EMA shadow mutated on overflow: {k}")

        # 2) Checkpoint save/load roundtrip of scaler state_dict & amp_overflow_skips
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "latest.pt"
            payload = {
                "step": 1,
                "amp_overflow_skips": amp_overflow_skips,
                "scaler": scaler.state_dict(),
                "opt_g": opt_g.state_dict(),
                "sched_g": sched_g.state_dict(),
                "ema": ema.state_dict(),
            }
            train_v3.atomic_torch_save(payload, ckpt_path)
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        self.assertIn("scaler", loaded)
        self.assertEqual(int(loaded["amp_overflow_skips"]), 1)
        restored_scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=65536.0)
        restored_scaler.load_state_dict(loaded["scaler"])
        self.assertEqual(float(restored_scaler.get_scale()), 1024.0)
        self.assertEqual(restored_scaler.state_dict(), scaler.state_dict())

        # 3) Clean finite step with restored_scaler advances weights, sched_g, and ema without skipping
        loss_clean = sum((p.square().mean() for p in v3_params[:4]))
        train_v3._backward_loss(loss_clean, grad_accum=1, scaler=restored_scaler)

        scale_before_2 = float(restored_scaler.get_scale())
        restored_scaler.unscale_(opt_g)
        nn.utils.clip_grad_norm_(v3_params, 1.0)
        restored_scaler.step(opt_g)
        restored_scaler.update()
        scale_after_2 = float(restored_scaler.get_scale())
        overflow_skipped_2 = scale_after_2 < scale_before_2
        opt_g.zero_grad(set_to_none=True)
        if overflow_skipped_2:
            amp_overflow_skips += 1
        else:
            sched_g.step()
            ema.update(model)

        self.assertFalse(overflow_skipped_2)
        self.assertEqual(scale_after_2, 1024.0)
        self.assertEqual(amp_overflow_skips, 1)
        self.assertEqual(ema.num_updates, 1)
        self.assertEqual(int(sched_g.last_epoch), sched_epoch_before + 1)
        self.assertGreater(float(opt_g.param_groups[0]["lr"]), lr_before)  # warmup step 0 -> 1 rises
        self.assertTrue(
            any(not torch.equal(b, p.detach()) for b, p in zip(weights_before[:4], v3_params[:4])),
            "Expected weights to update on clean finite GradScaler step",
        )

        # 4) Verify train_v3.main source implements the exact overflow-skip & scaler ckpt contract
        main_src = inspect.getsource(train_v3.main)
        for token in (
            "scale_before = float(scaler.get_scale())",
            "scaler.unscale_(opt_g)",
            "scaler.step(opt_g)",
            "scaler.update()",
            "scale_after = float(scaler.get_scale())",
            "overflow_skipped = scale_after < scale_before",
            "amp_overflow_skips += 1",
            'ckpt_payload["scaler"] = scaler.state_dict()',
            'scaler.load_state_dict(ckpt["scaler"])',
        ):
            self.assertIn(token, main_src, f"train_v3.main missing expected GradScaler contract token: {token}")

    def test_overflow_nan_inf_metrics_sanitization_and_fail_closed_journal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "journal.jsonl"
            last_metrics = {
                "loss_total": float("nan"),
                "l_charb": float("inf"),
                "l_chroma": float("-inf"),
                "l_block_cons": 0.125,
            }

            # 1) When not overflow_skipped, append_journal stays strictly fail-closed on NaN/Inf
            with self.assertRaises(ValueError):
                train_v3.append_journal(jpath, {"event": "step", "step": 1, **last_metrics})

            # 2) When overflow_skipped=True, non-finite floats sanitize to None & log cleanly
            overflow_skipped = True
            metrics_for_log: Dict[str, Any] = (
                {
                    k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                    for k, v in last_metrics.items()
                }
                if overflow_skipped
                else dict(last_metrics)
            )
            train_v3.append_journal(
                jpath,
                {
                    "event": "step",
                    "step": 1,
                    "amp_overflow_skips": 1,
                    **({"overflow_skipped": True} if overflow_skipped else {}),
                    **metrics_for_log,
                },
            )
            recs = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 1)
            rec = recs[0]
            self.assertIs(rec["overflow_skipped"], True)
            self.assertIsNone(rec["loss_total"])
            self.assertIsNone(rec["l_charb"])
            self.assertIsNone(rec["l_chroma"])
            self.assertAlmostEqual(rec["l_block_cons"], 0.125, places=9)

        # 3) Verify train_v3.main source implements this exact overflow sanitization branch
        main_src = inspect.getsource(train_v3.main)
        for token in (
            "overflow_skipped = False",
            "if isinstance(v, float) and not math.isfinite(v)",
            '"overflow_skipped": True',
        ):
            self.assertIn(token, main_src, f"train_v3.main missing overflow journal sanitization token: {token}")

    def test_grad_accum_gt_1_microbatch_loop_with_grad_scaler(self) -> None:
        torch.manual_seed(202)
        np.random.seed(202)
        device = torch.device("cpu")

        model = CodeFormerV3Restorer(
            codeformer_weights_path=None,
            grad_checkpoint=True,
            arch_variant="v34",
        ).to(device)
        train_v3.configure_stage_trainability(model, "2v4")
        model.train()

        v3_params = list(model.v3.named_parameters())
        base_params = list(model.base.named_parameters())
        base_before = {name: p.detach().clone() for name, p in base_params}
        v3_before = {name: p.detach().clone() for name, p in v3_params}

        opt_g, sched_g = train_v3.build_optimizer_and_scheduler(
            model, "2v4", max_steps=10, lr_override=1e-3, warmup_steps=0
        )
        ema = train_v3.V3EMA(model, decay=0.99)
        scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=1024.0)
        loss_fn = V34Stage2Loss(w_code=0.0, w_block_cons=0.25, w_anti_ring=0.15)

        grad_accum = 2
        opt_g.zero_grad(set_to_none=True)
        mb1 = _make_v34_pixelation_batch(batch_size=1, seed=202)
        mb2 = _make_v34_pixelation_batch(batch_size=1, seed=203)

        # Microbatch 1 (non-boundary): accumulate scaled grads, do NOT step optimizer/EMA/scheduler
        m1 = train_v3.train_step_stage2_v34(
            model, loss_fn, mb1, device=device, grad_accum=grad_accum, fp16_amp=True, scaler=scaler
        )
        self.assertTrue(math.isfinite(m1["loss_total"]))
        grad_mb1 = {name: p.grad.detach().clone() for name, p in v3_params if p.grad is not None}
        self.assertEqual(len(grad_mb1), 344)
        self.assertEqual(ema.num_updates, 0)
        for name, p in v3_params:
            self.assertTrue(torch.equal(v3_before[name], p.detach()), f"Weights updated before grad_accum boundary: {name}")

        # Microbatch 2 (update boundary): grads accumulate further, then unscale + clip + step + update
        m2 = train_v3.train_step_stage2_v34(
            model, loss_fn, mb2, device=device, grad_accum=grad_accum, fp16_amp=True, scaler=scaler
        )
        self.assertTrue(math.isfinite(m2["loss_total"]))
        self.assertTrue(
            any(not torch.equal(grad_mb1[name], p.grad.detach()) for name, p in v3_params),
            "Expected gradients to accumulate across microbatch 1 and microbatch 2",
        )

        scale_before = float(scaler.get_scale())
        scaler.unscale_(opt_g)
        nn.utils.clip_grad_norm_([p for _, p in v3_params], 1.0)
        scaler.step(opt_g)
        scaler.update()
        scale_after = float(scaler.get_scale())
        opt_g.zero_grad(set_to_none=True)
        self.assertEqual(scale_before, 1024.0)
        self.assertEqual(scale_after, 1024.0)
        sched_g.step()
        ema.update(model)

        self.assertEqual(ema.num_updates, 1)
        for name, p in base_params:
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(base_before[name], p.detach()), f"Frozen base mutated: {name}")
        self.assertTrue(
            any(not torch.equal(v3_before[name], p.detach()) for name, p in v3_params),
            "Expected v3 weights to update after grad_accum=2 boundary",
        )

    def test_stage3_do_d_step_fp32_bypass_on_all_clear_boundary(self) -> None:
        torch.manual_seed(303)
        device = torch.device("cpu")

        class _TinyGenModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)

            def forward(
                self, x_in_256: torch.Tensor, obs_mask: torch.Tensor, *, stage1_only: bool = False
            ) -> Dict[str, Any]:
                y_256 = torch.sigmoid(self.conv(x_in_256))
                y_512 = F.interpolate(y_256, size=(512, 512), mode="bilinear", align_corners=False)
                return {
                    "y_256": y_256,
                    "y_512": y_512,
                    "x_photo_256": y_256,
                }

        class _SpyGradScaler(torch.amp.GradScaler):
            def __init__(self) -> None:
                super().__init__("cpu", enabled=True, init_scale=2048.0)
                self.scale_calls = 0
                self.unscale_opts: List[Any] = []
                self.step_opts: List[Any] = []

            def scale(self, outputs: Any) -> Any:
                self.scale_calls += 1
                return super().scale(outputs)

            def unscale_(self, optimizer: Any) -> None:
                self.unscale_opts.append(optimizer)
                super().unscale_(optimizer)

            def step(self, optimizer: Any, *args: Any, **kwargs: Any) -> Any:
                self.step_opts.append(optimizer)
                return super().step(optimizer, *args, **kwargs)

        gen = _TinyGenModel().to(device)
        disc = PatchGANDiscriminator().to(device)
        gan_helper = Stage3GANHelper(disc, lambda_gan=0.01, r1_gamma=10.0, r1_every=16, gan_mode="hinge")
        opt_d = torch.optim.AdamW(disc.parameters(), lr=1e-3, betas=(0.0, 0.99), weight_decay=0.0)
        loss_fn = Stage2Loss(
            lpips_model=None,
            arcface_model=None,
            device=device,
            w_lpips=0.0,
            w_vgg_gram=0.0,
            w_arcface=0.0,
            w_ret_code=0.0,
            w_ret_sft=0.0,
            w_ret_photo=0.0,
            w_ret_deg=0.0,
        )
        spy_scaler = _SpyGradScaler()

        def _make_s3_batch(is_clear_flag: bool) -> Dict[str, Any]:
            x = torch.rand((1, 3, 256, 256), dtype=torch.float32)
            gt = torch.rand((1, 3, 256, 256), dtype=torch.float32)
            return {
                "x_in_256": x,
                "gt_256": gt,
                "gt_512": F.interpolate(gt, size=(512, 512), mode="bilinear", align_corners=False),
                "observed_mask": torch.ones((1, 1, 256, 256), dtype=torch.float32),
                "is_clear": torch.tensor([is_clear_flag], dtype=torch.bool),
            }

        disc_before = {k: p.detach().clone() for k, p in disc.named_parameters()}
        opt_d.zero_grad(set_to_none=True)

        # Microbatch 1: degraded sample, do_d_step=False -> accumulates unscaled FP32 grads on disc
        _ = train_v3.train_step_stage3(
            gen,
            loss_fn,
            gan_helper,
            opt_d,
            _make_s3_batch(False),
            device=device,
            step=1,
            grad_accum=2,
            do_d_step=False,
            fp16_amp=True,
            scaler=spy_scaler,
        )
        self.assertEqual(spy_scaler.scale_calls, 1)  # only g_total was scaled, NOT d_loss
        self.assertEqual(spy_scaler.unscale_opts, [])
        self.assertEqual(spy_scaler.step_opts, [])
        self.assertTrue(any(p.grad is not None for p in disc.parameters()))
        for k, p in disc.named_parameters():
            self.assertTrue(torch.equal(disc_before[k], p.detach()), "disc stepped before do_d_step=True")

        # Microbatch 2: all-clear sample (d_loss is None) on boundary (do_d_step=True) ->
        # MUST still step opt_d on accumulated degraded grads and zero_grad without touching GradScaler!
        _ = train_v3.train_step_stage3(
            gen,
            loss_fn,
            gan_helper,
            opt_d,
            _make_s3_batch(True),
            device=device,
            step=1,
            grad_accum=2,
            do_d_step=True,
            fp16_amp=True,
            scaler=spy_scaler,
        )
        self.assertEqual(spy_scaler.scale_calls, 2)  # only g_total scaled on each microbatch
        self.assertNotIn(opt_d, spy_scaler.unscale_opts)
        self.assertNotIn(opt_d, spy_scaler.step_opts)
        self.assertTrue(
            any(not torch.equal(disc_before[k], p.detach()) for k, p in disc.named_parameters()),
            "Expected opt_d to step accumulated degraded grads on all-clear boundary",
        )
        self.assertTrue(
            all(p.grad is None for p in disc.parameters()),
            "Expected opt_d.zero_grad(set_to_none=True) to clear all disc grads after boundary step",
        )

        # All-clear step with no prior accumulated grads -> opt_d is NOT stepped (no crash, weights unchanged)
        disc_after = {k: p.detach().clone() for k, p in disc.named_parameters()}
        _ = train_v3.train_step_stage3(
            gen,
            loss_fn,
            gan_helper,
            opt_d,
            _make_s3_batch(True),
            device=device,
            step=2,
            grad_accum=1,
            do_d_step=True,
            fp16_amp=True,
            scaler=spy_scaler,
        )
        for k, p in disc.named_parameters():
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(disc_after[k], p.detach()))


# ---------------------------------------------------------------------------
# 2b. CUDA Safety Guards in architecture_v3.py (_ensure_cuda_safe_swish, _run_cf_block)
# ---------------------------------------------------------------------------


class TestArchitectureCudaSafetyGuards(unittest.TestCase):
    def test_ensure_cuda_safe_swish_cpu_noop_and_cuda_idempotent_patch(self) -> None:
        from third_party.codeformer import vqgan_arch

        orig_swish = vqgan_arch.swish
        orig_flag = arch_mod._CUDA_SWISH_PATCHED

        def _restore() -> None:
            vqgan_arch.swish = orig_swish
            arch_mod._CUDA_SWISH_PATCHED = orig_flag

        self.addCleanup(_restore)
        arch_mod._CUDA_SWISH_PATCHED = False

        # CPU device leaves vqgan_arch.swish untouched
        arch_mod._ensure_cuda_safe_swish(torch.device("cpu"))
        self.assertIs(vqgan_arch.swish, orig_swish)
        self.assertFalse(arch_mod._CUDA_SWISH_PATCHED)

        # Simulated CUDA device patches vqgan_arch.swish to F.silu idempotently
        arch_mod._ensure_cuda_safe_swish(torch.device("cuda"))
        self.assertIs(vqgan_arch.swish, F.silu)
        self.assertTrue(arch_mod._CUDA_SWISH_PATCHED)

        # Second call is a clean idempotent no-op
        arch_mod._ensure_cuda_safe_swish(torch.device("cuda"))
        self.assertIs(vqgan_arch.swish, F.silu)
        self.assertTrue(arch_mod._CUDA_SWISH_PATCHED)

    def test_run_cf_block_guards_attnblock_fp32_under_cuda_autocast_only(self) -> None:
        class AttnBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.seen_dtypes: List[torch.dtype] = []

            def forward(self, x: Any) -> Any:
                self.seen_dtypes.append(x.dtype)
                if isinstance(x, torch.Tensor):
                    # Non-linear op ensures checkpoint(use_reentrant=False) actually recomputes on backward
                    return x * x + 1.0
                return x.real_tensor + 1.0

        class ResBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.seen_dtypes: List[torch.dtype] = []

            def forward(self, x: Any) -> Any:
                self.seen_dtypes.append(x.dtype)
                return x + 2.0 if isinstance(x, torch.Tensor) else x.real_tensor + 2.0

        class _FakeCudaHalfInput:
            """Lightweight stand-in with device.type=='cuda' and dtype==float16 for CPU testing."""

            def __init__(self, t_half: torch.Tensor) -> None:
                self.real_tensor = t_half
                self.device = torch.device("cuda")
                self.dtype = torch.float16

            def float(self) -> torch.Tensor:
                return self.real_tensor.float()

        attn = AttnBlock()
        res = ResBlock()
        fake_cuda_fp16 = _FakeCudaHalfInput(torch.ones((1, 4, 4, 4), dtype=torch.float16))
        autocast_calls: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

        class _RecordingCtx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
                return False

        def _fake_autocast(*args: Any, **kwargs: Any) -> _RecordingCtx:
            autocast_calls.append((args, kwargs))
            return _RecordingCtx()

        # 1) CUDA + autocast enabled -> AttnBlock enters autocast("cuda", enabled=False) and gets FP32; ResBlock untouched
        with (
            mock.patch.object(torch, "is_autocast_enabled", return_value=True),
            mock.patch.object(torch.amp, "autocast", side_effect=_fake_autocast),
        ):
            out_attn = arch_mod._run_cf_block(attn, fake_cuda_fp16, use_ckpt=False)
            out_res = arch_mod._run_cf_block(res, fake_cuda_fp16, use_ckpt=False)

        self.assertEqual(attn.seen_dtypes, [torch.float32])
        self.assertEqual(out_attn.dtype, torch.float32)
        self.assertEqual(autocast_calls, [(("cuda",), {"enabled": False})])
        self.assertEqual(res.seen_dtypes, [torch.float16])
        self.assertEqual(out_res.dtype, torch.float16)

        # 2) CUDA + autocast disabled -> AttnBlock left untouched (no FP32 cast, no autocast disable)
        attn.seen_dtypes.clear()
        autocast_calls.clear()
        with (
            mock.patch.object(torch, "is_autocast_enabled", return_value=False),
            mock.patch.object(torch.amp, "autocast", side_effect=_fake_autocast),
        ):
            out_no_amp = arch_mod._run_cf_block(attn, fake_cuda_fp16, use_ckpt=False)

        self.assertEqual(attn.seen_dtypes, [torch.float16])
        self.assertEqual(out_no_amp.dtype, torch.float16)
        self.assertEqual(autocast_calls, [])

        # 3) Real CPU tensor with use_ckpt=True runs cleanly with valid autograd
        attn.seen_dtypes.clear()
        x_cpu = torch.ones((1, 4, 4, 4), dtype=torch.float32, requires_grad=True)
        out_ckpt = arch_mod._run_cf_block(attn, x_cpu, use_ckpt=True)
        out_ckpt.sum().backward()
        self.assertEqual(attn.seen_dtypes, [torch.float32, torch.float32])  # forward + checkpoint recompute
        self.assertIsNotNone(x_cpu.grad)
        self.assertTrue(torch.isfinite(x_cpu.grad).all())


# ---------------------------------------------------------------------------
# 3. --multi-gpu / DataParallel Safety & 344-Tensor NPZ Schema Parity
# ---------------------------------------------------------------------------


class TestMultiGpuDataParallelSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(303)
        cls.ref_model = CodeFormerV3Restorer(codeformer_weights_path=None, arch_variant="v34")

    def test_unwrap_ema_and_atomic_export_npz_bit_exact_parity(self) -> None:
        base_plain = copy.deepcopy(self.ref_model)
        base_for_dp = copy.deepcopy(self.ref_model)
        dp_model = _CPUDataParallel(base_for_dp, device_ids=[0, 1])

        self.assertIsInstance(dp_model, nn.DataParallel)
        self.assertIs(train_v3._unwrap_model(base_plain), base_plain)
        self.assertIs(train_v3._unwrap_model(dp_model), base_for_dp)
        # Nested unwrap safety
        nested_dp = _CPUDataParallel(dp_model, device_ids=[0, 1])
        self.assertIs(train_v3._unwrap_model(nested_dp), base_for_dp)

        ema_plain = train_v3.V3EMA(base_plain, decay=0.95)
        ema_dp = train_v3.V3EMA(dp_model, decay=0.95)
        self.assertEqual(set(ema_plain.shadow.keys()), set(ema_dp.shadow.keys()))
        self.assertEqual(len(ema_dp.shadow), 344)
        self.assertFalse(any(k.startswith("module.") for k in ema_dp.shadow))

        # Apply identical deterministic perturbation to both models and update EMAs
        with torch.no_grad():
            for (k1, p1), (k2, p2) in zip(base_plain.v3.named_parameters(), base_for_dp.v3.named_parameters()):
                self.assertEqual(k1, k2)
                delta = torch.full_like(p1, 0.0125)
                p1.add_(delta)
                p2.add_(delta)

        pre_ema_dp_sd = {k: v.detach().clone() for k, v in base_for_dp.v3.state_dict().items()}

        ema_plain.update(base_plain)
        ema_dp.update(dp_model)
        self.assertEqual(ema_plain.num_updates, 1)
        self.assertEqual(ema_dp.num_updates, 1)
        for k in ema_plain.shadow:
            self.assertTrue(torch.equal(ema_plain.shadow[k], ema_dp.shadow[k]), f"EMA shadow mismatch at {k}")

        backup_plain = ema_plain.copy_to(base_plain)
        backup_dp = ema_dp.copy_to(dp_model)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            npz_plain = td / "plain_v3_ema.npz"
            npz_dp = td / "dp_v3_ema.npz"

            sha_plain = train_v3.atomic_export_v3_npz(base_plain, npz_plain)
            sha_dp = train_v3.atomic_export_v3_npz(dp_model, npz_dp)

            self.assertEqual(sha_plain, sha_dp)
            self.assertEqual(len(sha_dp), 64)
            self.assertEqual(_file_sha256(npz_plain), _file_sha256(npz_dp))

            self.assertEqual(detect_v3_npz_variant(npz_plain), "v34")
            self.assertEqual(detect_v3_npz_variant(npz_dp), "v34")

            val_plain = validate_v34_npz_file(npz_plain)
            val_dp = validate_v34_npz_file(npz_dp)
            self.assertTrue(val_plain["valid"])
            self.assertTrue(val_dp["valid"])
            self.assertEqual(val_dp["variant"], "v34")
            self.assertEqual(val_dp["tensor_count"], 344)
            self.assertEqual(val_plain["sha256"], val_dp["sha256"])

            arr_plain = load_v3_npz(npz_plain, model=None)
            arr_dp = load_v3_npz(npz_dp, model=None)
            expected_shapes = v3_shapes(arch_variant="v34")
            self.assertEqual(set(arr_dp.keys()), set(expected_shapes.keys()))
            self.assertEqual(set(arr_plain.keys()), set(arr_dp.keys()))
            self.assertEqual(len(arr_dp), 344)
            for k in expected_shapes:
                self.assertEqual(arr_dp[k].shape, expected_shapes[k])
                self.assertEqual(arr_dp[k].dtype, np.float32)
                self.assertTrue(np.array_equal(arr_plain[k], arr_dp[k]), f"NPZ array mismatch for {k}")

        # Verify V3EMA.restore restores pre-EMA weights bit-exact through DataParallel wrapper
        train_v3.V3EMA.restore(base_plain, backup_plain)
        train_v3.V3EMA.restore(dp_model, backup_dp)
        for k, orig_t in pre_ema_dp_sd.items():
            self.assertTrue(
                torch.equal(orig_t, base_for_dp.v3.state_dict()[k]),
                f"V3EMA.restore mismatch on {k}",
            )

    def test_forward_model_dispatches_by_batch_size_vs_device_count(self) -> None:
        class _SpyInner(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.calls: List[Tuple[int, Dict[str, Any]]] = []

            def forward(self, x: torch.Tensor, obs: torch.Tensor, **kwargs: Any) -> Dict[str, torch.Tensor]:
                self.calls.append((int(x.shape[0]), dict(kwargs)))
                return {"y": x * 2.0, "m": obs}

        spy2 = _SpyInner()
        dp2 = _CPUDataParallel(spy2, device_ids=[0, 1])

        # batch_size=1 < len(device_ids)=2 -> bypasses DataParallel and calls dp2.module directly
        x1 = torch.randn((1, 3, 8, 8))
        m1 = torch.ones((1, 1, 8, 8))
        out1 = train_v3._forward_model(dp2, x1, m1, skip_decoder=True)
        self.assertEqual(dp2.dp_forward_calls, 0)
        self.assertEqual(spy2.calls, [(1, {"skip_decoder": True})])
        self.assertTrue(torch.equal(out1["y"], x1 * 2.0))

        # batch_size=2 >= len(device_ids)=2 -> goes through DataParallel.forward (split & gathered)
        x2 = torch.randn((2, 3, 8, 8))
        m2 = torch.ones((2, 1, 8, 8))
        out2 = train_v3._forward_model(dp2, x2, m2, skip_decoder=False)
        self.assertEqual(dp2.dp_forward_calls, 1)
        self.assertEqual(len(spy2.calls), 3)  # 1 prior + 2 chunks of size 1
        self.assertEqual(spy2.calls[1:], [(1, {"skip_decoder": False}), (1, {"skip_decoder": False})])
        self.assertTrue(torch.equal(out2["y"], x2 * 2.0))

        # 4-GPU edge check: batch_size=3 < 4 bypasses DP; batch_size=4 >= 4 uses DP
        spy4 = _SpyInner()
        dp4 = _CPUDataParallel(spy4, device_ids=[0, 1, 2, 3])
        _ = train_v3._forward_model(dp4, torch.randn((3, 3, 4, 4)), torch.ones((3, 1, 4, 4)))
        self.assertEqual(dp4.dp_forward_calls, 0)
        self.assertEqual([c[0] for c in spy4.calls], [3])

        _ = train_v3._forward_model(dp4, torch.randn((4, 3, 4, 4)), torch.ones((4, 1, 4, 4)))
        self.assertEqual(dp4.dp_forward_calls, 1)
        self.assertEqual([c[0] for c in spy4.calls], [3, 1, 1, 1, 1])

    def test_v34_forward_outputs_batch_dim0_gather_and_base_stays_eval(self) -> None:
        torch.manual_seed(55)
        model = copy.deepcopy(self.ref_model)
        train_v3.configure_stage_trainability(model, "2v4")
        model.train()
        self.assertTrue(model.training)
        self.assertFalse(model.base.training)

        dp_model = _CPUDataParallel(model, device_ids=[0, 1])
        x = torch.rand((2, 3, 256, 256), dtype=torch.float32)
        obs = torch.ones((2, 1, 256, 256), dtype=torch.float32)

        # 1) Full forward (skip_decoder=False) under no_grad for speed; verify all outputs have batch dim 0 == 2
        with torch.no_grad():
            out_plain = model(x, obs, skip_decoder=False)
            out_dp = train_v3._forward_model(dp_model, x, obs, skip_decoder=False)
            out_s1 = train_v3._forward_model(dp_model, x, obs, skip_decoder=True)

        self.assertEqual(dp_model.dp_forward_calls, 2)
        self.assertFalse(model.base.training)

        found_full = _collect_tensor_shapes_and_check_batch_dim(out_plain, expected_batch=2)
        self.assertGreaterEqual(len(found_full), 15)
        _collect_tensor_shapes_and_check_batch_dim(out_dp, expected_batch=2)
        _collect_tensor_shapes_and_check_batch_dim(out_s1, expected_batch=2)
        self.assertIsNone(out_s1["y_256"])

        # Gathered DataParallel output matches unwrapped output
        self.assertTrue(torch.allclose(out_plain["y_256"], out_dp["y_256"], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(out_plain["x_pre_256"], out_dp["x_pre_256"], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(out_plain["w_pred"], out_dp["w_pred"], atol=1e-5, rtol=1e-5))

        # 2) Training step through DataParallel wrapper keeps model.base.training == False
        batch = _make_v34_pixelation_batch(batch_size=1, seed=55)
        loss_fn = V34Stage2Loss(w_code=0.0, w_block_cons=0.25, w_anti_ring=0.15)
        metrics = train_v3.train_step_stage2_v34(dp_model, loss_fn, batch, device=torch.device("cpu"))
        self.assertTrue(math.isfinite(metrics["loss_total"]))
        self.assertFalse(model.base.training)
        self.assertTrue(all(not m.training for m in model.base.modules()))

    def test_autocast_forward_wrapper_dataparallel_unwrap_npz_and_return_enc_gt(self) -> None:
        base_plain = copy.deepcopy(self.ref_model)
        base_for_dp = copy.deepcopy(self.ref_model)

        # Match train_v3.main wrapping: nn.DataParallel(_AutocastForwardWrapper(base_model, amp_dtype=...))
        ac_wrapped = train_v3._AutocastForwardWrapper(base_for_dp, amp_dtype=torch.float16)
        dp_wrapped = _CPUDataParallel(ac_wrapped, device_ids=[0, 1])

        self.assertIs(train_v3._unwrap_model(ac_wrapped), base_for_dp)
        self.assertIs(train_v3._unwrap_model(dp_wrapped), base_for_dp)

        # Verify _AutocastForwardWrapper enters explicit torch.amp.autocast("cuda", dtype=...) when CUDA available
        class _SpyInner(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * 3.0

        seen_autocast: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

        class _NoopCtx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
                return False

        def _record_autocast(*args: Any, **kwargs: Any) -> _NoopCtx:
            seen_autocast.append((args, kwargs))
            return _NoopCtx()

        for dtype in (torch.bfloat16, torch.float16):
            seen_autocast.clear()
            w = train_v3._AutocastForwardWrapper(_SpyInner(), amp_dtype=dtype)
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.amp, "autocast", side_effect=_record_autocast),
            ):
                res = w(torch.ones((2, 2)))
            self.assertTrue(torch.equal(res, torch.full((2, 2), 3.0)))
            self.assertEqual(seen_autocast, [(("cuda",), {"dtype": dtype})])

        # Verify V3EMA + atomic_export_v3_npz parity through DataParallel(_AutocastForwardWrapper(base))
        ema_plain = train_v3.V3EMA(base_plain, decay=0.95)
        ema_dp = train_v3.V3EMA(dp_wrapped, decay=0.95)
        with torch.no_grad():
            for p1, p2 in zip(base_plain.v3.parameters(), base_for_dp.v3.parameters()):
                p1.add_(0.005)
                p2.add_(0.005)
        ema_plain.update(base_plain)
        ema_dp.update(dp_wrapped)
        b_plain = ema_plain.copy_to(base_plain)
        b_dp = ema_dp.copy_to(dp_wrapped)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            p_plain = td / "plain.npz"
            p_dp = td / "dp_ac.npz"
            sha_plain = train_v3.atomic_export_v3_npz(base_plain, p_plain)
            sha_dp = train_v3.atomic_export_v3_npz(dp_wrapped, p_dp)
            self.assertEqual(sha_plain, sha_dp)
            self.assertEqual(_file_sha256(p_plain), _file_sha256(p_dp))
            val_dp = validate_v34_npz_file(p_dp)
            self.assertTrue(val_dp["valid"])
            self.assertEqual(val_dp["variant"], "v34")
            self.assertEqual(val_dp["tensor_count"], 344)

        train_v3.V3EMA.restore(base_plain, b_plain)
        train_v3.V3EMA.restore(dp_wrapped, b_dp)

        # Verify encode_gt_teacher(..., return_enc_gt=False) omits enc_gt while preserving teacher targets bit-exact
        gt_512 = torch.rand((1, 3, 512, 512), dtype=torch.float32)
        obs_256 = torch.ones((1, 1, 256, 256), dtype=torch.float32)
        t_full = base_plain.encode_gt_teacher(gt_512, observed_mask=obs_256, return_enc_gt=True)
        t_lean = base_plain.encode_gt_teacher(gt_512, observed_mask=obs_256, return_enc_gt=False)

        self.assertEqual(set(t_full["enc_gt"].keys()), {"32", "64", "128", "256"})
        self.assertEqual(t_lean["enc_gt"], {})
        self.assertTrue(torch.equal(t_full["code_indices_gt"], t_lean["code_indices_gt"]))
        self.assertTrue(torch.equal(t_full["lq_feat_16_gt"], t_lean["lq_feat_16_gt"]))
        self.assertTrue(torch.equal(t_full["code_logits_gt"], t_lean["code_logits_gt"]))

        # Verify train_v3.main builds primary-first device_ids for --device cuda:1 --multi-gpu
        main_src = inspect.getsource(train_v3.main)
        self.assertIn("primary_idx = int(device.index) if device.index is not None else 0", main_src)
        self.assertIn("dp_device_ids = [primary_idx] + [i for i in range(gpu_count) if i != primary_idx]", main_src)


# ---------------------------------------------------------------------------
# 4. Opt-In Tuning CLI Flags (--lr-scale, --w-arcface, --w-id-lock, --soup-alphas)
# ---------------------------------------------------------------------------


class TestOptInTuningCliFlags(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(99)
        cls.v34_model = CodeFormerV3Restorer(codeformer_weights_path=None, arch_variant="v34")
        train_v3.configure_stage_trainability(cls.v34_model, "2v4")

    def test_defaults_preserve_legacy_optimizer_loss_and_soup_alphas_bit_exact(self) -> None:
        args_def = train_v3.parse_args(["--stage", "2v4", "--out-dir", "tmp_default"])
        self.assertEqual(args_def.lr_scale, 1.0)
        self.assertIsNone(args_def.w_arcface)
        self.assertIsNone(args_def.w_id_lock)
        self.assertIsNone(args_def.soup_alphas)
        self.assertFalse(args_def.fp16_amp)
        self.assertFalse(args_def.bf16)
        self.assertFalse(args_def.multi_gpu)

        # build_optimizer_and_scheduler default vs explicit lr_scale=1.0 bit-exact across steps
        for stage in ("1v4", "2v4"):
            m = copy.deepcopy(self.v34_model)
            train_v3.configure_stage_trainability(m, stage)
            opt_a, sched_a = train_v3.build_optimizer_and_scheduler(m, stage, max_steps=100, warmup_steps=10)
            opt_b, sched_b = train_v3.build_optimizer_and_scheduler(
                m, stage, max_steps=100, warmup_steps=10, lr_scale=1.0
            )
            for _ in range(5):
                lrs_a = [g["lr"] for g in opt_a.param_groups]
                lrs_b = [g["lr"] for g in opt_b.param_groups]
                self.assertEqual(lrs_a, lrs_b)
                opt_a.step()
                opt_b.step()
                sched_a.step()
                sched_b.step()

        # V34Stage2Loss legacy defaults unchanged
        loss_def = V34Stage2Loss()
        self.assertEqual(loss_def.w_arcface, 0.50)
        self.assertEqual(loss_def.w_id_lock, 1.50)

        # Pareto Soup default alphas bit-exact unchanged
        self.assertEqual(train_v3.SOUP_ALPHAS, (0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
        self.assertEqual(train_v3._parse_soup_alphas(None), train_v3.SOUP_ALPHAS)
        self.assertEqual(train_v3._parse_soup_alphas(""), train_v3.SOUP_ALPHAS)
        self.assertEqual(train_v3._parse_soup_alphas("   "), train_v3.SOUP_ALPHAS)

    def test_explicit_tuning_values_and_fail_closed_validation(self) -> None:
        args = train_v3.parse_args(
            [
                "--stage",
                "2v4",
                "--out-dir",
                "tmp_tuned",
                "--lr-scale",
                "0.5",
                "--w-arcface",
                "0.6",
                "--w-id-lock",
                "2.0",
                "--soup-alphas",
                "0.0,0.5,1.0",
            ]
        )
        self.assertEqual(args.lr_scale, 0.5)
        self.assertEqual(args.w_arcface, 0.6)
        self.assertEqual(args.w_id_lock, 2.0)
        self.assertEqual(args.soup_alphas, "0.0,0.5,1.0")

        # --lr-scale 0.5 halves all param group LRs cleanly
        opt_base, _ = train_v3.build_optimizer_and_scheduler(self.v34_model, "2v4", max_steps=100, lr_scale=1.0)
        opt_half, _ = train_v3.build_optimizer_and_scheduler(self.v34_model, "2v4", max_steps=100, lr_scale=0.5)
        self.assertEqual(len(opt_half.param_groups), 2)
        self.assertAlmostEqual(opt_half.param_groups[0]["lr"], opt_base.param_groups[0]["lr"] * 0.5, places=12)
        self.assertAlmostEqual(opt_half.param_groups[1]["lr"], opt_base.param_groups[1]["lr"] * 0.5, places=12)
        self.assertAlmostEqual(opt_half.param_groups[0]["lr"], 0.6e-4, places=12)
        self.assertAlmostEqual(opt_half.param_groups[1]["lr"], 1.0e-4, places=12)

        # Explicit V34Stage2Loss weights take effect cleanly
        loss_tuned = V34Stage2Loss(w_arcface=args.w_arcface, w_id_lock=args.w_id_lock)
        self.assertEqual(loss_tuned.w_arcface, 0.6)
        self.assertEqual(loss_tuned.w_id_lock, 2.0)

        # Valid --soup-alphas parsing
        self.assertEqual(train_v3._parse_soup_alphas("0.0,0.5,1.0"), (0.0, 0.5, 1.0))
        self.assertEqual(train_v3._parse_soup_alphas(" 0.0 , 0.25 , 0.75 , 1.0 "), (0.0, 0.25, 0.75, 1.0))

        # Invalid --soup-alphas fail closed with ValueError
        for bad_raw in ("-0.01,0.5", "0.0,1.01", "abc", "0.0,foo,1.0", "nan", "inf", "-inf", ",,,"):
            with self.assertRaises(ValueError, msg=f"Failed to reject invalid --soup-alphas={bad_raw!r}"):
                train_v3._parse_soup_alphas(bad_raw)

        # Invalid lr_scale / w_arcface / w_id_lock fail closed with ValueError
        for bad_scale in (0.0, -0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                train_v3.build_optimizer_and_scheduler(self.v34_model, "2v4", max_steps=10, lr_scale=bad_scale)

        with tempfile.TemporaryDirectory() as tmp:
            base_cli = ["--stage", "2v4", "--out-dir", str(Path(tmp) / "o"), "--device", "cpu"]
            with self.assertRaises(ValueError):
                train_v3.main(base_cli + ["--lr-scale", "0.0"])
            with self.assertRaises(ValueError):
                train_v3.main(base_cli + ["--w-arcface", "-0.1"])
            with self.assertRaises(ValueError):
                train_v3.main(base_cli + ["--w-id-lock", "-0.1"])


# ---------------------------------------------------------------------------
# 5. End-to-End 1-Step CPU Smoke of train_v3.main(...)
# ---------------------------------------------------------------------------


class TestEndToEndCpuSmokeMain(unittest.TestCase):
    def test_train_v3_main_1step_cpu_smoke_amp_multigpu_tuning_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            data_dir = td / "train_imgs"
            data_dir.mkdir(parents=True, exist_ok=True)
            for idx in (1, 2):
                Image.fromarray(_make_synthetic_face_u8(512, seed_offset=idx)).save(
                    data_dir / f"ffhq_{idx:05d}.png"
                )
            out_dir = td / "run_out"
            missing_cf_path = td / "nonexistent_codeformer.pth"

            train_v3.main(
                [
                    "--stage",
                    "2v4",
                    "--include-pixelation-regimes",
                    "--fp16-amp",
                    "--multi-gpu",
                    "--lr-scale",
                    "0.8",
                    "--w-arcface",
                    "0.55",
                    "--w-id-lock",
                    "1.8",
                    "--w-block-cons",
                    "0.25",
                    "--w-anti-ring",
                    "0.15",
                    "--allow-random-base",
                    "--allow-missing-manifests",
                    "--no-split-guard",
                    "--no-lpips",
                    "--no-arcface",
                    "--codeformer-path",
                    str(missing_cf_path),
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                    "--batch-size",
                    "1",
                    "--grad-accum",
                    "1",
                    "--max-steps",
                    "1",
                    "--warmup-steps",
                    "0",
                    "--num-workers",
                    "0",
                    "--save-every",
                    "1",
                    "--eval-every",
                    "0",
                    "--log-every",
                    "1",
                    "--mid-npz-every",
                    "0",
                    "--grad-checkpoint",
                    "--seed",
                    "42",
                ]
            )

            # 1) Verify structured journal.jsonl telemetry
            journal_path = out_dir / "journal.jsonl"
            self.assertTrue(journal_path.is_file(), "Missing journal.jsonl")
            records = [
                json.loads(line)
                for line in journal_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            by_event = {r["event"]: r for r in records}
            self.assertIn("train_start", by_event)
            self.assertIn("step", by_event)
            self.assertIn("train_end", by_event)

            start_rec = by_event["train_start"]
            self.assertIn("fp16_amp", start_rec)
            self.assertIn("multi_gpu", start_rec)
            self.assertIn("lr_scale", start_rec)
            self.assertIn("w_arcface", start_rec)
            self.assertIn("w_id_lock", start_rec)
            self.assertIs(start_rec["fp16_amp"], False)  # clean FP32 fallback on CPU
            self.assertIs(start_rec["multi_gpu"], False)  # clean single-device fallback on CPU
            self.assertEqual(start_rec["gpu_count"], 0)
            self.assertAlmostEqual(start_rec["lr_scale"], 0.8, places=9)
            self.assertAlmostEqual(start_rec["w_arcface"], 0.55, places=9)
            self.assertAlmostEqual(start_rec["w_id_lock"], 1.8, places=9)
            self.assertAlmostEqual(start_rec["w_block_cons"], 0.25, places=9)
            self.assertAlmostEqual(start_rec["w_anti_ring"], 0.15, places=9)
            self.assertTrue(start_rec["include_pixelation_regimes"])

            step_rec = by_event["step"]
            self.assertEqual(step_rec["step"], 1)
            self.assertEqual(step_rec["amp_overflow_skips"], 0)
            self.assertTrue(math.isfinite(float(step_rec["loss_total"])))

            end_rec = by_event["train_end"]
            self.assertEqual(end_rec["step"], 1)
            self.assertIs(end_rec["fp16_amp"], False)
            self.assertIs(end_rec["multi_gpu"], False)
            self.assertAlmostEqual(end_rec["lr_scale"], 0.8, places=9)
            self.assertEqual(end_rec["amp_overflow_skips"], 0)

            # 2) Verify exported 344-tensor v3_modules_ema.npz
            npz_path = out_dir / "v3_modules_ema.npz"
            self.assertTrue(npz_path.is_file(), "Missing v3_modules_ema.npz")
            val = validate_v34_npz_file(npz_path)
            self.assertTrue(val["valid"], f"Invalid exported v3_modules_ema.npz: {val}")
            self.assertEqual(val["variant"], "v34")
            self.assertEqual(val["tensor_count"], 344)
            self.assertTrue(val["finite"])
            self.assertEqual(len(val["sha256"]), 64)

            loaded_arrs = load_v3_npz(npz_path, model=None)
            self.assertEqual(len(loaded_arrs), 344)

            # 3) Verify latest.pt checkpoint structure and amp_overflow_skips resume restoration
            latest_pt = out_dir / "latest.pt"
            self.assertTrue(latest_pt.is_file(), "Missing latest.pt")
            ckpt = torch.load(latest_pt, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["step"], 1)
            self.assertEqual(ckpt["amp_overflow_skips"], 0)
            self.assertEqual(len(ckpt["v3_state_dict"]), 344)

            # Inject amp_overflow_skips=3 and verify train_v3.main --resume restores it cleanly
            ckpt["amp_overflow_skips"] = 3
            train_v3.atomic_torch_save(ckpt, latest_pt)
            resume_out = td / "run_resume"
            train_v3.main(
                [
                    "--stage",
                    "2v4",
                    "--include-pixelation-regimes",
                    "--fp16-amp",
                    "--multi-gpu",
                    "--lr-scale",
                    "0.8",
                    "--w-arcface",
                    "0.55",
                    "--w-id-lock",
                    "1.8",
                    "--allow-random-base",
                    "--allow-missing-manifests",
                    "--no-split-guard",
                    "--no-lpips",
                    "--no-arcface",
                    "--codeformer-path",
                    str(missing_cf_path),
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(resume_out),
                    "--resume",
                    str(latest_pt),
                    "--device",
                    "cpu",
                    "--batch-size",
                    "1",
                    "--grad-accum",
                    "1",
                    "--max-steps",
                    "1",
                    "--warmup-steps",
                    "0",
                    "--num-workers",
                    "0",
                    "--save-every",
                    "1",
                    "--eval-every",
                    "0",
                    "--mid-npz-every",
                    "0",
                    "--seed",
                    "42",
                ]
            )
            resumed_records = [
                json.loads(line)
                for line in (resume_out / "journal.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            resumed_by_event = {r["event"]: r for r in resumed_records}
            self.assertEqual(resumed_by_event["train_start"]["start_step"], 1)
            self.assertEqual(resumed_by_event["train_start"]["amp_overflow_skips"], 3)
            self.assertEqual(resumed_by_event["train_end"]["amp_overflow_skips"], 3)


if __name__ == "__main__":
    unittest.main()
