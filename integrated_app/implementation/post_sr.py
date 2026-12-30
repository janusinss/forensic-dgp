"""Opt-in display-only post-super-resolution upscaler (zero top-level torch import).

Applies the pinned single-checkpoint SRVGGNetCompact (realesr-general-x4v3, dni=1.0)
model with OpenCV Lab L-channel 0.50 fusion exclusively for visual display after
native 256x256 restoration or completion artifacts are locked.
Biometric metrics and review records always apply to the native 256x256 image.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import threading
import time
import zipfile

import numpy as np

from .managed_paths import data_path
from .setup_models import ROOT

DEFAULT_ENABLE_POST_SR = False
SUPPORTED_SCALES = (2, 4)
POST_SR_MODEL_ID = "realesr_general_x4v3_lab_l_b50"
POST_SR_FILENAME = "realesr_general_x4v3_lab_l_b50.npz"
POST_SR_COLOR_MODE = "lab_l"
POST_SR_BLEND_ALPHA = 0.5
POST_SR_DARK_L_TONE_ENABLED = False
POST_SR_DARK_L_THRESHOLD = 55.0
POST_SR_DISPLAY_NOTE = (
    "Visual display only. Biometric metrics and review records apply to the native 256x256 restoration."
)
POST_SR_FILE = {
    "bytes": 4_877_280,
    "sha256": "81f81d6e48b9bb498298bbe3ab982db52f163a2c3ff6fde54ec0d741b9b9185a",
}
POST_SR_STATE_SHA = "cb7f50c6283363b83fdd8809ffbf040a428a7a5cece3271aeb611a0d5c4b65fc"
POST_SR_MAX_BYTES = 5 * 1024 * 1024

_CACHE_LOCK = threading.Lock()
_CACHED_MODEL = None
_CACHED_PATH: str | None = None


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def post_sr_shapes() -> dict[str, tuple[int, ...]]:
    """Exact tensor names and shapes for SRVGGNetCompact(3, 3, 64, 32, 4, 'prelu')."""
    shapes: dict[str, tuple[int, ...]] = {
        "body.0.weight": (64, 3, 3, 3),
        "body.0.bias": (64,),
        "body.1.weight": (64,),
    }
    for idx in range(32):
        conv_i = 2 + idx * 2
        act_i = 3 + idx * 2
        shapes[f"body.{conv_i}.weight"] = (64, 64, 3, 3)
        shapes[f"body.{conv_i}.bias"] = (64,)
        shapes[f"body.{act_i}.weight"] = (64,)
    shapes["body.66.weight"] = (48, 64, 3, 3)
    shapes["body.66.bias"] = (48,)
    return shapes


def numpy_state_sha(state: dict[str, np.ndarray]) -> str:
    """Canonical tensor-name, dtype, shape, and C-order byte digest."""
    digest = hashlib.sha256()
    for name, array in sorted(state.items()):
        arr = np.ascontiguousarray(array, dtype=np.float32)
        header = json.dumps([name, "torch.float32", list(arr.shape)], separators=(",", ":")).encode("utf-8")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_ordinary_file_and_pin(path: Path) -> None:
    """Fail closed on symlinks, reparse points, hardlinks, size, or SHA-256 mismatch."""
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"Post-SR model file is inaccessible: {path.name}") from exc
    if stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0) & 0x400):
        raise ValueError(f"Post-SR model must not be a symlink or reparse point: {path.name}")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Post-SR model must be a regular file: {path.name}")
    if info.st_nlink != 1:
        raise ValueError(f"Post-SR model must not be hard-linked (st_nlink={info.st_nlink}): {path.name}")
    if info.st_size != POST_SR_FILE["bytes"]:
        raise ValueError(
            f"Post-SR model size mismatch for {path.name}: got {info.st_size}, expected {POST_SR_FILE['bytes']}"
        )
    actual_sha = _sha256_file(path)
    if actual_sha != POST_SR_FILE["sha256"]:
        raise ValueError(
            f"Post-SR model SHA-256 mismatch for {path.name}: got {actual_sha}, expected {POST_SR_FILE['sha256']}"
        )


def inspect_post_sr_npz(raw: bytes) -> dict[str, np.ndarray]:
    """Validate bounded zero-pickle flat float32 SRVGGNetCompact NPZ bytes."""
    shapes = post_sr_shapes()
    _need(type(raw) is bytes and 0 < len(raw) <= POST_SR_MAX_BYTES, "Bounded post-SR NPZ bytes required.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid post-SR NPZ archive.") from exc
    with archive:
        items = archive.infolist()
        names = archive.namelist()
        _need(
            len(items) == len(set(names)) == len(shapes)
            and all(
                "/" not in name
                and "\\" not in name
                and ":" not in name
                and ".." not in name
                and name.endswith(".npy")
                for name in names
            )
            and {name[:-4] for name in names} == set(shapes),
            f"Expected exactly {len(shapes)} unique flat post-SR arrays.",
        )
        _need(
            all(not (item.flag_bits & 1) and not stat.S_ISLNK(item.external_attr >> 16) for item in items)
            and sum(item.file_size for item in items) <= POST_SR_MAX_BYTES,
            "Bounded ordinary expanded post-SR NPZ required.",
        )
        for member in items:
            key = member.filename[:-4]
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                _need(version in ((1, 0), (2, 0)), "Unsupported post-SR NPY version.")
                reader = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape, fortran, dtype = reader(stream, max_header_size=4096)
                _need(
                    shape == shapes[key]
                    and dtype == np.dtype("float32")
                    and not dtype.hasobject
                    and not fortran,
                    f"Exact float32 C-order post-SR schema required for {key}.",
                )
                _need(
                    member.file_size == stream.tell() + math.prod(shape) * 4,
                    f"Incorrect post-SR array byte size for {key}.",
                )
    with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
        arrays: dict[str, np.ndarray] = {}
        for name in sorted(shapes):
            arr = saved[name]
            _need(
                arr.shape == shapes[name] and arr.dtype == np.float32 and bool(np.isfinite(arr).all()),
                f"Finite exact float32 post-SR values required for {name}.",
            )
            arrays[name] = np.ascontiguousarray(arr, dtype=np.float32).copy()
    actual_state_sha = numpy_state_sha(arrays)
    _need(
        actual_state_sha == POST_SR_STATE_SHA,
        f"Post-SR state SHA mismatch: got {actual_state_sha}, expected {POST_SR_STATE_SHA}",
    )
    return arrays


def resolve_post_sr_model_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve and strictly verify the pinned post-SR NPZ model path.

    Falls through only when a candidate path does not exist. If a candidate exists
    and fails ordinary-file or SHA-256 verification, raises ValueError immediately.
    """
    if explicit_path is not None:
        candidate = Path(explicit_path)
        if not os.path.lexists(candidate):
            raise FileNotFoundError(f"Post-SR model not found at explicit path: {candidate}")
        _verify_ordinary_file_and_pin(candidate)
        return candidate

    candidates = (
        data_path(ROOT, "models", "post_sr") / POST_SR_FILENAME,
        ROOT / "models" / "post_sr" / POST_SR_FILENAME,
        ROOT.parent / "outputs" / "exp_post_sr" / "models" / POST_SR_FILENAME,
    )
    seen: set[str] = set()
    for candidate in candidates:
        norm = os.path.normcase(os.path.abspath(str(candidate)))
        if norm in seen:
            continue
        seen.add(norm)
        if not os.path.lexists(candidate):
            continue
        _verify_ordinary_file_and_pin(candidate)
        return candidate
    raise FileNotFoundError(f"Post-SR model '{POST_SR_FILENAME}' was not found in any configured location.")


def validate_post_sr_scale(scale: int) -> int:
    """Validate that the requested display upscale factor is strictly 2 or 4."""
    if isinstance(scale, bool) or not isinstance(scale, int) or scale not in SUPPORTED_SCALES:
        raise ValueError(f"Unsupported post-SR scale {scale!r}; expected one of {SUPPORTED_SCALES}.")
    return scale


def is_post_sr_loaded() -> bool:
    """Return True if the lazy singleton post-SR model is currently loaded."""
    with _CACHE_LOCK:
        return _CACHED_MODEL is not None


def reset_post_sr_cache() -> None:
    """Drop the cached post-SR model singleton (used by tests and cleanup)."""
    global _CACHED_MODEL, _CACHED_PATH
    with _CACHE_LOCK:
        _CACHED_MODEL = None
        _CACHED_PATH = None


def _build_srvgg_compact(torch, nn, F):
    """Instantiate SRVGGNetCompact(3, 3, 64, 32, 4, 'prelu') without external deps."""

    class _SRVGGNetCompact(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.upscale = 4
            self.body = nn.ModuleList()
            self.body.append(nn.Conv2d(3, 64, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=64))
            for _ in range(32):
                self.body.append(nn.Conv2d(64, 64, 3, 1, 1))
                self.body.append(nn.PReLU(num_parameters=64))
            self.body.append(nn.Conv2d(64, 3 * 4 * 4, 3, 1, 1))
            self.upsampler = nn.PixelShuffle(4)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            out = self.upsampler(out)
            base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
            return out + base

    return _SRVGGNetCompact()


def _configured_torch_threads() -> int:
    raw = os.environ.get("DGP_TORCH_THREADS", "2").strip()
    try:
        value = int(raw)
    except ValueError:
        return 2
    return max(1, min(16, value))


def _load_post_sr_model(model_path: str | Path | None = None):
    """Lazily verify, build, and cache the CPU FP32 post-SR model."""
    global _CACHED_MODEL, _CACHED_PATH
    resolved = resolve_post_sr_model_path(model_path)
    resolved_key = os.path.normcase(os.path.abspath(str(resolved)))
    with _CACHE_LOCK:
        if _CACHED_MODEL is not None and _CACHED_PATH == resolved_key:
            return _CACHED_MODEL
        raw = resolved.read_bytes()
        _need(_sha256_bytes(raw) == POST_SR_FILE["sha256"], "Post-SR model bytes changed during load.")
        arrays = inspect_post_sr_npz(raw)

        import torch
        from torch import nn
        from torch.nn import functional as F

        torch.set_num_threads(_configured_torch_threads())
        model = _build_srvgg_compact(torch, nn, F)
        state = {name: torch.from_numpy(arr.copy()) for name, arr in arrays.items()}
        model.load_state_dict(state, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        _CACHED_MODEL = model
        _CACHED_PATH = resolved_key
        return model


def is_clean_noop_restoration(restoration_mode: str | None, metadata: dict | None) -> bool:
    """Detect clean-frame / no-op restoration results that must bypass post-SR."""
    if restoration_mode == "off":
        return True
    if not isinstance(metadata, dict):
        return False
    if metadata.get("pixelation_prefilter") == "clean_noop":
        return True
    if metadata.get("neural_forward_returns") == 0:
        return True
    worker_delivery = metadata.get("worker_delivery")
    if isinstance(worker_delivery, dict):
        if worker_delivery.get("pixelation_prefilter") == "clean_noop":
            return True
        wd_returns = worker_delivery.get("neural_forward_returns")
        if isinstance(wd_returns, int) and not isinstance(wd_returns, bool) and wd_returns == 0:
            return True
    for key in ("auto_decision", "automatic_preparation"):
        decision = metadata.get(key)
        if isinstance(decision, dict) and decision.get("reason") == "clean_control_v34_fast_path":
            return True
        if isinstance(decision, dict) and decision.get("route") == "clean_control_v34_fast_path":
            return True
    return False


def should_apply_dark_l_gate(
    rgb_uint8: np.ndarray,
    *,
    is_clean_noop: bool = False,
    l_thresh: float = POST_SR_DARK_L_THRESHOLD,
) -> tuple[bool, float]:
    """Fail-closed dark-frame gate evaluated on OpenCV Lab mean L."""
    _need(
        isinstance(rgb_uint8, np.ndarray)
        and rgb_uint8.dtype == np.uint8
        and rgb_uint8.ndim == 3
        and rgb_uint8.shape[2] == 3
        and min(int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])) >= 1,
        "Expected non-empty (H, W, 3) uint8 RGB image for dark-frame gate.",
    )
    import cv2

    mean_l = float(cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB)[..., 0].mean())
    if is_clean_noop or not math.isfinite(mean_l) or mean_l >= float(l_thresh):
        return False, mean_l
    return True, mean_l


def fuse_sr_lab_l(
    sr_rgb_u8: np.ndarray,
    bic4_rgb_u8: np.ndarray,
    *,
    blend_alpha: float = POST_SR_BLEND_ALPHA,
) -> np.ndarray:
    """Blend SR luminance with Bicubic 4x in OpenCV Lab, keeping Lab a/b from Bicubic 4x."""
    _need(
        isinstance(sr_rgb_u8, np.ndarray)
        and isinstance(bic4_rgb_u8, np.ndarray)
        and sr_rgb_u8.dtype == np.uint8
        and bic4_rgb_u8.dtype == np.uint8
        and sr_rgb_u8.ndim == 3
        and sr_rgb_u8.shape == bic4_rgb_u8.shape
        and sr_rgb_u8.shape[2] == 3,
        "Expected matching (H, W, 3) uint8 RGB arrays for Lab L fusion.",
    )
    _need(
        not isinstance(blend_alpha, bool)
        and isinstance(blend_alpha, (int, float))
        and math.isfinite(float(blend_alpha))
        and 0.0 <= float(blend_alpha) <= 1.0,
        f"blend_alpha must be finite in [0, 1], got {blend_alpha!r}.",
    )
    alpha = float(blend_alpha)
    import cv2

    sr_l = cv2.cvtColor(sr_rgb_u8, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    bic_lab = cv2.cvtColor(bic4_rgb_u8, cv2.COLOR_RGB2LAB)
    out_lab = bic_lab.copy()
    out_lab[..., 0] = np.clip(
        np.rint(alpha * sr_l + (1.0 - alpha) * bic_lab[..., 0].astype(np.float32)),
        0.0,
        255.0,
    ).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


def _base_metadata(*, enabled: bool, applied: bool, reason: str, scale: int) -> dict:
    return {
        "enabled": bool(enabled),
        "applied": bool(applied),
        "reason": reason,
        "scale": int(scale),
        "model_id": POST_SR_MODEL_ID,
        "color_mode": POST_SR_COLOR_MODE,
        "blend_alpha": POST_SR_BLEND_ALPHA,
        "dark_l_tone_enabled": POST_SR_DARK_L_TONE_ENABLED,
        "display_only": True,
        "biometrics_native_256": True,
        "note": POST_SR_DISPLAY_NOTE,
    }


def apply_post_sr(
    rgb_uint8: np.ndarray,
    *,
    enable_post_sr: bool = DEFAULT_ENABLE_POST_SR,
    scale: int = 4,
    is_clean_noop: bool = False,
    model_path: str | Path | None = None,
) -> tuple[np.ndarray, dict]:
    """Run opt-in display-only SR on an RGB uint8 image without mutating the input."""
    _need(
        isinstance(rgb_uint8, np.ndarray)
        and rgb_uint8.dtype == np.uint8
        and rgb_uint8.ndim == 3
        and rgb_uint8.shape[2] == 3
        and min(int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])) >= 1,
        "Expected non-empty (H, W, 3) uint8 RGB image for post-SR.",
    )
    target_scale = validate_post_sr_scale(scale)
    if not enable_post_sr:
        return rgb_uint8.copy(), _base_metadata(
            enabled=False, applied=False, reason="disabled", scale=1
        )
    if is_clean_noop:
        return rgb_uint8.copy(), _base_metadata(
            enabled=True, applied=False, reason="clean_noop_bypass", scale=1
        )

    started = time.perf_counter()
    model = _load_post_sr_model(model_path=model_path)
    import torch

    h, w = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])
    inp = np.ascontiguousarray(rgb_uint8.astype(np.float32) / np.float32(255.0), dtype=np.float32)
    tensor = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    with torch.no_grad():
        if hasattr(torch, "autocast"):
            with torch.autocast("cpu", enabled=False):
                out_tensor = model(tensor)
        else:
            out_tensor = model(tensor)
    if not bool(torch.isfinite(out_tensor).all().item()):
        raise RuntimeError("Post-SR produced non-finite output values.")
    out_np = out_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    out_clamped = np.clip(out_np, 0.0, 1.0)
    sr_u8 = np.rint(out_clamped * np.float32(255.0)).clip(0, 255).astype(np.uint8)
    import cv2

    bic4_u8 = cv2.resize(rgb_uint8, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
    out_u8 = fuse_sr_lab_l(sr_u8, bic4_u8, blend_alpha=POST_SR_BLEND_ALPHA)
    if target_scale == 2:
        out_u8 = cv2.resize(out_u8, (w * 2, h * 2), interpolation=cv2.INTER_AREA)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    oh, ow = int(out_u8.shape[0]), int(out_u8.shape[1])
    meta = _base_metadata(enabled=True, applied=True, reason="applied", scale=target_scale)
    meta.update(
        {
            "input_shape": [h, w],
            "output_shape": [oh, ow],
            "model_sha256": POST_SR_FILE["sha256"],
            "state_sha256": POST_SR_STATE_SHA,
            "elapsed_ms": round(float(elapsed_ms), 2),
        }
    )
    return out_u8, meta
