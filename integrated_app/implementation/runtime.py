"""Frozen CPU inference for Pre-Conditioned Frozen CodeFormer V3.4.

CodeFormer remains attributed to S-Lab in third_party/codeformer, including its license.
This module imports no research service, training helper, or historical output.
Importing it constructs no model and performs no network or device discovery.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
import threading
import weakref
import zipfile

from .managed_paths import data_path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = data_path(ROOT, 'models', 'implementation')
SITES = ("32", "64", "128", "256")
MAX_IMAGE_BYTES = 10 * 1024**2
MAX_IMAGE_SIDE = 1600
CODEFORMER_BASE_FILE = {
    "bytes": 376637898,
    "sha256": "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
}
V34_FILE = {
    "bytes": 9065704,
    "sha256": "1b8267cdeb1da7f4ee86dbf84a43f645981c643896a8db5c85303ed648586a55",
}
CODEFORMER_BASE_STATE = "6cb93cee937f67814edcf4625a68bae4bf8f1c2351f7306864ceefa63d4803bd"
V34_STATE = "6b57dbf95794cdde8357d8249e09df2adebc256cbe1674d3ec7b57e4002a7757"
DEFAULT_BACKBONE_VARIANT = "v351_r1"
FALLBACK_BACKBONE_VARIANT = "v341_run2"
BACKBONE_ENV_VAR = "DGP_STAGE1_BACKBONE"
DISABLE_V351_ENV_VAR = "DGP_DISABLE_V351_LORA"
V351_LORA_FILE = {
    "bytes": 3938266,
    "sha256": "bb34f9d38d61e72e6a929b0d0cc255965cbc7ea529977d6ade0677bb2ec76f7e",
}
V351_LORA_STATE = "4e544f194192abaf67441bdd917aba27644a286825fa0fcc64058666b6279190"
V351_LORA_META_KEY = "__v35_metadata_json__"
V351_LORA_GROUP_SCALES = {
    "transformer": 1.0,
    "cft": 0.55,
    "upper_decoder": 0.0,
}
CODEFORMER_V351_R1_STATE = "09b39dac8c89edfe3a03903b600adfef81753322f44fcc4fc87e4a564aa75218"
CODEFORMER_V351_R1_FLAT_STATE = "0d78258e8af1d5e0c31929aa4e2b78aebe67ac780c27d8fbb9e5fac21bb76c33"
_V351_LORA_TENSOR_COUNT = 166
_TRUE_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_SUPPORTED_BACKBONE_VARIANTS = frozenset({DEFAULT_BACKBONE_VARIANT, FALLBACK_BACKBONE_VARIANT})
ARCHITECTURE_SOURCES = {
    "third_party.codeformer.codeformer_arch": {
        "path": "third_party/codeformer/codeformer_arch.py",
        "sha256": "29c40cee39414c1117d1ae55fc15d6cdd42aed09e03019522c7f55771b1b84af",
    },
    "third_party.codeformer.vqgan_arch": {
        "path": "third_party/codeformer/vqgan_arch.py",
        "sha256": "01d7d9a796489716439cbd59fbd9e305278d762d97e6582aafd54b9279e73265",
    },
    "third_party.codeformer.registry": {
        "path": "third_party/codeformer/registry.py",
        "sha256": "21c23bd3bf727eb2decd99035120fc47316db92486d73116cca18e9fa8b6c854",
    },
    "implementation.architecture_v34": {
        "path": "implementation/architecture_v34.py",
        "sha256": "d243bb8abb8d9379c5f9d95bdb786909235b0269194688a8d62182d9c1a28cf2",
    },
}
_OWNER_ATTRIBUTE = "_portable_codeformer_exclusive_owner"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def ordinary_file(path, maximum=512 * 1024**2):
    """Require bounded ordinary project assets, with no links/reparse points."""
    path = Path(os.path.abspath(path))
    allowed_models = data_path(ROOT, 'models', 'implementation')
    need(path.is_relative_to(ROOT) or path.is_relative_to(allowed_models), "Model/source must stay inside this installation.")
    for parent in path.parents:
        info = parent.lstat()
        need(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
             and not getattr(info, "st_file_attributes", 0) & 1024,
             "Ordinary model/source directory required.")
    info = path.lstat()
    need(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode) and info.st_nlink == 1
         and not getattr(info, "st_file_attributes", 0) & 1024 and 0 < info.st_size <= maximum,
         "Bounded ordinary model/source file required.")
    return path


def file_pin(path, maximum=512 * 1024**2):
    path = ordinary_file(path, maximum)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    after = path.stat()
    need((before.st_size, before.st_mtime_ns, before.st_ino)
         == (after.st_size, after.st_mtime_ns, after.st_ino),
         "Model/source changed during verification.")
    return {"bytes": before.st_size, "sha256": digest.hexdigest()}


def architecture_source_sha256(raw):
    """Hash source with CRLF converted to LF; preserve every other source byte."""
    need(type(raw) is bytes, "Architecture source bytes required.")
    canonical = raw.replace(b"\r\n", b"\n")
    need(b"\r" not in canonical, "Bare CR in architecture source refused.")
    return hashlib.sha256(canonical).hexdigest()


def architecture_file_sha256(path):
    path = ordinary_file(path, maximum=1024**2)
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    need((before.st_size, before.st_mtime_ns, before.st_ino)
         == (after.st_size, after.st_mtime_ns, after.st_ino),
         "Architecture source changed during verification.")
    return architecture_source_sha256(raw)


def _add_mbconv_shapes(shapes, prefix, in_ch, out_ch):
    mid = in_ch * 2
    shapes[prefix + "pw1.weight"] = (mid, in_ch, 1, 1)
    shapes[prefix + "gn1.weight"] = (mid,)
    shapes[prefix + "gn1.bias"] = (mid,)
    shapes[prefix + "dw.weight"] = (mid, 1, 3, 3)
    shapes[prefix + "gn2.weight"] = (mid,)
    shapes[prefix + "gn2.bias"] = (mid,)
    shapes[prefix + "pw2.weight"] = (out_ch, mid, 1, 1)
    shapes[prefix + "gn3.weight"] = (out_ch,)
    shapes[prefix + "gn3.bias"] = (out_ch,)


def _add_naf_shapes(shapes, prefix, c):
    dw_ch = c * 2
    ffn_ch = c * 2
    shapes[prefix + "norm1.weight"] = (1, c, 1, 1)
    shapes[prefix + "norm1.bias"] = (1, c, 1, 1)
    shapes[prefix + "conv1.weight"] = (dw_ch, c, 1, 1)
    shapes[prefix + "conv1.bias"] = (dw_ch,)
    shapes[prefix + "conv2.weight"] = (dw_ch, 1, 3, 3)
    shapes[prefix + "conv2.bias"] = (dw_ch,)
    shapes[prefix + "sca.weight"] = (c, c, 1, 1)
    shapes[prefix + "sca.bias"] = (c,)
    shapes[prefix + "conv3.weight"] = (c, c, 1, 1)
    shapes[prefix + "conv3.bias"] = (c,)
    shapes[prefix + "norm2.weight"] = (1, c, 1, 1)
    shapes[prefix + "norm2.bias"] = (1, c, 1, 1)
    shapes[prefix + "conv4.weight"] = (ffn_ch, c, 1, 1)
    shapes[prefix + "conv4.bias"] = (ffn_ch,)
    shapes[prefix + "conv5.weight"] = (c, c, 1, 1)
    shapes[prefix + "conv5.bias"] = (c,)
    shapes[prefix + "beta"] = (1, c, 1, 1)
    shapes[prefix + "gamma"] = (1, c, 1, 1)


def v34_shapes():
    """Pure-Python exact tensor shape census for V3.4 front-end modules (344 tensors)."""
    shapes = {}
    # 1. deg_encoder
    p = "deg_encoder."
    shapes[p + "stem.0.weight"] = (24, 7, 3, 3)
    shapes[p + "stem.1.weight"] = (24,)
    shapes[p + "stem.1.bias"] = (24,)
    for idx, (in_c, out_c) in enumerate(((24, 40), (40, 56), (56, 80), (80, 112)), start=1):
        _add_mbconv_shapes(shapes, f"{p}stage{idx}.0.", in_c, out_c)
        _add_mbconv_shapes(shapes, f"{p}stage{idx}.1.", out_c, out_c)
    shapes[p + "z_proj.0.weight"] = (128, 224)
    shapes[p + "z_proj.0.bias"] = (128,)
    shapes[p + "z_proj.1.weight"] = (128,)
    shapes[p + "z_proj.1.bias"] = (128,)
    shapes[p + "z_proj.3.weight"] = (128, 128)
    shapes[p + "z_proj.3.bias"] = (128,)
    shapes[p + "deg_head.0.weight"] = (64, 128)
    shapes[p + "deg_head.0.bias"] = (64,)
    shapes[p + "deg_head.2.weight"] = (4, 64)
    shapes[p + "deg_head.2.bias"] = (4,)
    for head in ("g_photo_head", "g_pre_head", "w_head", "clean_head"):
        shapes[f"{p}{head}.0.weight"] = (32, 128)
        shapes[f"{p}{head}.0.bias"] = (32,)
        shapes[f"{p}{head}.2.weight"] = (1, 32)
        shapes[f"{p}{head}.2.bias"] = (1,)

    # 2. photo_net
    p = "photo_net."
    shapes[p + "z_proj.weight"] = (32, 128)
    shapes[p + "z_proj.bias"] = (32,)
    shapes[p + "conv.0.weight"] = (24, 144, 3, 3)
    shapes[p + "conv.1.weight"] = (24,)
    shapes[p + "conv.1.bias"] = (24,)
    shapes[p + "conv.3.weight"] = (24, 24, 3, 3)
    shapes[p + "conv.4.weight"] = (24,)
    shapes[p + "conv.4.bias"] = (24,)
    shapes[p + "param_head.weight"] = (5, 24, 1, 1)
    shapes[p + "param_head.bias"] = (5,)
    shapes[p + "wb_head.weight"] = (3, 128)
    shapes[p + "wb_head.bias"] = (3,)

    # 3. pre_net
    p = "pre_net."
    shapes[p + "intro.weight"] = (32, 6, 3, 3)
    shapes[p + "intro.bias"] = (32,)
    ch = 32
    for level, n_blk in enumerate((1, 2, 2)):
        for b in range(n_blk):
            _add_naf_shapes(shapes, f"{p}encoders.{level}.{b}.", ch)
        shapes[f"{p}downs.{level}.weight"] = (ch * 2, ch, 2, 2)
        shapes[f"{p}downs.{level}.bias"] = (ch * 2,)
        ch *= 2
    for b in range(2):
        _add_naf_shapes(shapes, f"{p}middle.{b}.", ch)
    shapes[p + "mid_film.weight"] = (ch * 2, 128)
    shapes[p + "mid_film.bias"] = (ch * 2,)
    for level, n_blk in enumerate((2, 2, 1)):
        shapes[f"{p}ups.{level}.0.weight"] = (ch * 2, ch, 1, 1)
        ch //= 2
        for b in range(n_blk):
            _add_naf_shapes(shapes, f"{p}decoders.{level}.{b}.", ch)
    shapes[p + "out_conv.weight"] = (3, 32, 3, 3)
    shapes[p + "out_conv.bias"] = (3,)
    return shapes


def _inspect_npz_schema(raw, shapes, *, max_bytes, label):
    need(type(raw) is bytes and 0 < len(raw) < max_bytes, f"Bounded {label} NPZ bytes required.")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        items, names = archive.infolist(), archive.namelist()
        need(len(items) == len(set(names)) == len(shapes) and {n[:-4] for n in names} == set(shapes)
             and all("/" not in n and "\\" not in n and ":" not in n and n.endswith(".npy") for n in names),
             f"Expected exactly {len(shapes)} unique flat {label} arrays.")
        need(all(not item.flag_bits & 1 and not stat.S_ISLNK(item.external_attr >> 16) for item in items)
             and sum(item.file_size for item in items) < max_bytes,
             f"Bounded ordinary expanded {label} NPZ required.")
        import numpy as np
        for member in items:
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                need(version in ((1, 0), (2, 0)), f"Unsupported {label} NPY version.")
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, fortran, dtype = reader(stream, max_header_size=4096)
                need(shape == shapes[member.filename[:-4]] and dtype == np.dtype("float32")
                     and not dtype.hasobject and not fortran, f"Exact float32 {label} schema required.")
                need(member.file_size == stream.tell() + math.prod(shape) * 4, f"Incorrect {label} array size.")
        with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
            result = {}
            for name, shape in shapes.items():
                array = saved[name]
                need(array.shape == shape and array.dtype == np.float32 and np.isfinite(array).all(),
                     f"Finite exact {label} values required.")
                result[name] = np.ascontiguousarray(array).copy()
            return result


def inspect_v34_npz(raw):
    """Validate exact bounded float32 V3.4 pre-conditioning array headers before NumPy allocation."""
    return _inspect_npz_schema(raw, v34_shapes(), max_bytes=16 * 1024**2, label="V3.4")


def numpy_state_sha(state):
    """Canonical tensor-name/dtype/shape/value digest used by retained exports."""
    digest = hashlib.sha256()
    for name, array in sorted(state.items()):
        header = json.dumps([name, "torch.float32", list(array.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def is_implicit_clean_noop_metrics(
    p_clean_val: float,
    max_deg_val: float,
    g_pre_val: float = 1.0,
    w_pred_val: float = 0.0,
) -> bool:
    """Return True when V3.4 telemetry indicates a clean, no-op input canvas."""
    vals = (p_clean_val, max_deg_val, g_pre_val, w_pred_val)
    if not all(math.isfinite(float(v)) for v in vals):
        return False
    return bool(
        (float(p_clean_val) >= 0.82 and float(max_deg_val) <= 0.20)
        or (
            float(p_clean_val) >= 0.20
            and float(max_deg_val) <= 0.12
            and float(g_pre_val) <= 0.02
            and float(w_pred_val) >= 0.975
        )
    )


def resolve_backbone_variant(backbone_variant=None) -> str:
    """Resolve Stage 1 backbone variant fail-closed: explicit arg > disable flag > env > default."""
    if backbone_variant is not None:
        need(isinstance(backbone_variant, str), "backbone_variant must be a string.")
        chosen = backbone_variant.strip().lower()
        need(
            chosen in _SUPPORTED_BACKBONE_VARIANTS,
            f"Unsupported backbone_variant {backbone_variant!r}; expected one of {sorted(_SUPPORTED_BACKBONE_VARIANTS)}.",
        )
        return chosen
    disable_flag = os.environ.get(DISABLE_V351_ENV_VAR, "").strip().lower()
    if disable_flag in _TRUE_ENV_VALUES:
        return FALLBACK_BACKBONE_VARIANT
    env_variant = os.environ.get(BACKBONE_ENV_VAR)
    if env_variant is not None:
        chosen = env_variant.strip().lower()
        if chosen:
            need(
                chosen in _SUPPORTED_BACKBONE_VARIANTS,
                f"Unsupported {BACKBONE_ENV_VAR}={env_variant!r}; expected one of {sorted(_SUPPORTED_BACKBONE_VARIANTS)}.",
            )
            return chosen
    return DEFAULT_BACKBONE_VARIANT


def inspect_v351_lora_npz(raw: bytes):
    """Validate bounded zero-pickle V3.5.1 R1 LoRA NPZ archive and exact metadata/hash pins."""
    max_bytes = 16 * 1024**2
    need(type(raw) is bytes and 0 < len(raw) < max_bytes, "Bounded V3.5.1 LoRA NPZ bytes required.")
    meta_member = V351_LORA_META_KEY + ".npy"
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        items, names = archive.infolist(), archive.namelist()
        need(
            len(items) == len(set(names)) == _V351_LORA_TENSOR_COUNT + 1
            and meta_member in names
            and all("/" not in n and "\\" not in n and ":" not in n and n.endswith(".npy") for n in names),
            f"Expected {_V351_LORA_TENSOR_COUNT} unique flat V3.5.1 LoRA arrays plus metadata.",
        )
        need(
            all(not item.flag_bits & 1 and not stat.S_ISLNK(item.external_attr >> 16) for item in items)
            and sum(item.file_size for item in items) < max_bytes,
            "Bounded ordinary expanded V3.5.1 LoRA NPZ required.",
        )
        import numpy as np

        for member in items:
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                need(version in ((1, 0), (2, 0)), "Unsupported V3.5.1 LoRA NPY version.")
                reader = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape, fortran, dtype = reader(stream, max_header_size=4096)
                need(not dtype.hasobject and not fortran, "Non-object C-order V3.5.1 LoRA array required.")
                if member.filename == meta_member:
                    need(dtype == np.dtype("uint8") and len(shape) == 1, "Exact 1D uint8 V3.5.1 metadata required.")
                    expected_bytes = math.prod(shape)
                else:
                    need(dtype == np.dtype("float32") and len(shape) in (2, 4), "Exact float32 V3.5.1 LoRA schema required.")
                    expected_bytes = math.prod(shape) * 4
                need(member.file_size == stream.tell() + expected_bytes, "Incorrect V3.5.1 LoRA array size.")

        with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
            meta_raw = saved[V351_LORA_META_KEY]
            need(meta_raw.dtype == np.uint8 and meta_raw.ndim == 1, "Exact 1D uint8 V3.5.1 metadata required.")
            try:
                meta = json.loads(meta_raw.tobytes().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid V3.5.1 LoRA metadata JSON.") from exc
            need(isinstance(meta, dict), "V3.5.1 LoRA metadata must be a JSON object.")
            arrays = {}
            for key in sorted(saved.files):
                if key == V351_LORA_META_KEY:
                    continue
                arr = saved[key]
                need(arr.dtype == np.float32 and np.isfinite(arr).all(), f"Finite float32 V3.5.1 LoRA values required: {key}")
                arrays[key] = np.ascontiguousarray(arr).copy()

    need(len(arrays) == _V351_LORA_TENSOR_COUNT, f"Expected {_V351_LORA_TENSOR_COUNT} V3.5.1 LoRA tensors.")
    need(meta.get("format") == "v35_lora_npz_v1", "Unexpected V3.5.1 LoRA format tag.")
    need(type(meta.get("rank")) is int and meta["rank"] == 8, "Expected V3.5.1 LoRA rank 8.")
    alpha_val = meta.get("alpha")
    need(
        type(alpha_val) in (int, float) and math.isfinite(float(alpha_val)) and float(alpha_val) == 16.0,
        "Expected V3.5.1 LoRA alpha 16.0.",
    )
    need(meta.get("base_sha256") == CODEFORMER_BASE_FILE["sha256"], "V3.5.1 LoRA base_sha256 mismatch.")
    need(meta.get("v34_sha256") == V34_FILE["sha256"], "V3.5.1 LoRA v34_sha256 mismatch.")
    need(meta.get("lora_state_sha256") == V351_LORA_STATE, "V3.5.1 LoRA metadata state SHA-256 mismatch.")
    need(numpy_state_sha(arrays) == V351_LORA_STATE, "V3.5.1 LoRA tensor state SHA-256 mismatch.")
    gs = meta.get("group_scales")
    need(
        isinstance(gs, dict)
        and set(gs) == set(V351_LORA_GROUP_SCALES)
        and all(
            type(gs[k]) in (int, float) and math.isfinite(float(gs[k])) and float(gs[k]) == v
            for k, v in V351_LORA_GROUP_SCALES.items()
        ),
        "Unexpected V3.5.1 LoRA group_scales.",
    )
    return arrays, meta


def merged_codeformer_flat_sha256(state_dict) -> str:
    """Compute exact 515-tensor sorted-key UTF-8 + contiguous float32 bytes SHA-256."""
    import numpy as np

    need(isinstance(state_dict, dict) and len(state_dict) == 515, "Expected exact 515-tensor CodeFormer state_dict.")
    digest = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        need(isinstance(name, str) and "lora_" not in name, f"Residual LoRA key refused: {name}")
        val = state_dict[name]
        if isinstance(val, np.ndarray):
            need(val.dtype == np.float32 and np.isfinite(val).all(), f"Finite float32 tensor required: {name}")
            arr = np.ascontiguousarray(val, dtype=np.float32)
        else:
            import torch

            need(
                isinstance(val, torch.Tensor)
                and val.dtype == torch.float32
                and val.device.type == "cpu"
                and not val.requires_grad
                and torch.isfinite(val).all().item(),
                f"Detached finite CPU FP32 tensor required: {name}",
            )
            arr = val.detach().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _apply_v351_lora_merge_to_codeformer_sd(cf_sd, lora_arrays, meta):
    """Merge V3.5.1 R1 LoRA arrays directly into a fresh 515-tensor FP32 CodeFormer state_dict.

    Replicates the exact FP32 operation order of LoRALinear, LoRAMultiheadAttention,
    and LoRAConv2d with zero LoRA wrapper modules and zero mutation of `cf_sd`.
    """
    import torch

    need(isinstance(cf_sd, dict) and len(cf_sd) == 515, "Exact 515-tensor base CodeFormer state_dict required.")
    rank = int(meta["rank"])
    alpha = float(meta["alpha"])
    need(rank > 0 and math.isfinite(alpha), "Valid LoRA rank and finite alpha required.")
    scale = alpha / float(rank)
    group_scales = meta["group_scales"]
    need(isinstance(group_scales, dict), "LoRA group_scales dict required.")

    merged_sd = {
        name: value.detach().cpu().to(dtype=torch.float32).clone().contiguous()
        for name, value in cf_sd.items()
    }
    consumed = set()

    def _pair_delta_linear(a_key, b_key):
        need(a_key in lora_arrays and b_key in lora_arrays, f"Missing LoRA linear pair: {a_key}, {b_key}")
        consumed.add(a_key)
        consumed.add(b_key)
        a_t = torch.from_numpy(lora_arrays[a_key]).to(dtype=torch.float32)
        b_t = torch.from_numpy(lora_arrays[b_key]).to(dtype=torch.float32)
        return torch.matmul(b_t, a_t) * scale

    def _apply_linear(lora_prefix, target_key, grp_scale):
        need(target_key in merged_sd, f"Missing CodeFormer linear target: {target_key}")
        if grp_scale == 0.0:
            consumed.add(f"{lora_prefix}.lora_A.weight")
            consumed.add(f"{lora_prefix}.lora_B.weight")
            return
        delta = _pair_delta_linear(f"{lora_prefix}.lora_A.weight", f"{lora_prefix}.lora_B.weight")
        if grp_scale != 1.0:
            delta = delta * grp_scale
        base_w = merged_sd[target_key]
        need(tuple(delta.shape) == tuple(base_w.shape), f"Linear LoRA shape mismatch for {target_key}")
        w_new = base_w.float() + delta
        need(torch.isfinite(w_new).all().item(), f"Non-finite merged linear weight: {target_key}")
        merged_sd[target_key] = w_new.contiguous()

    def _apply_conv2d(lora_prefix, target_key, grp_scale):
        need(target_key in merged_sd, f"Missing CodeFormer conv target: {target_key}")
        a_key = f"{lora_prefix}.lora_A.weight"
        b_key = f"{lora_prefix}.lora_B.weight"
        need(a_key in lora_arrays and b_key in lora_arrays, f"Missing LoRA conv pair: {a_key}, {b_key}")
        consumed.add(a_key)
        consumed.add(b_key)
        if grp_scale == 0.0:
            return
        a_t = torch.from_numpy(lora_arrays[a_key]).to(dtype=torch.float32)
        b_t = torch.from_numpy(lora_arrays[b_key]).to(dtype=torch.float32)
        delta = torch.einsum("or,rihw->oihw", b_t[:, :, 0, 0], a_t) * scale
        if grp_scale != 1.0:
            delta = delta * grp_scale
        base_w = merged_sd[target_key]
        need(tuple(delta.shape) == tuple(base_w.shape), f"Conv LoRA shape mismatch for {target_key}")
        w_new = base_w.float() + delta
        need(torch.isfinite(w_new).all().item(), f"Non-finite merged conv weight: {target_key}")
        merged_sd[target_key] = w_new.contiguous()

    trans_scale = float(group_scales["transformer"])
    cft_scale = float(group_scales["cft"])

    # Transformer layers 0..8 (self_attn MHA + linear1/linear2)
    for layer_idx in range(9):
        attn_prefix = f"v34.base.ft_layers.{layer_idx}.self_attn"
        in_proj_key = f"ft_layers.{layer_idx}.self_attn.in_proj_weight"
        out_proj_key = f"ft_layers.{layer_idx}.self_attn.out_proj.weight"
        need(in_proj_key in merged_sd and out_proj_key in merged_sd, f"Missing MHA target for layer {layer_idx}")
        if trans_scale == 0.0:
            for nm in ("q", "k", "v", "out"):
                consumed.add(f"{attn_prefix}.lora_{nm}_A.weight")
                consumed.add(f"{attn_prefix}.lora_{nm}_B.weight")
        else:
            d_q = _pair_delta_linear(f"{attn_prefix}.lora_q_A.weight", f"{attn_prefix}.lora_q_B.weight")
            d_k = _pair_delta_linear(f"{attn_prefix}.lora_k_A.weight", f"{attn_prefix}.lora_k_B.weight")
            d_v = _pair_delta_linear(f"{attn_prefix}.lora_v_A.weight", f"{attn_prefix}.lora_v_B.weight")
            d_in = torch.cat([d_q, d_k, d_v], dim=0)
            d_out = _pair_delta_linear(f"{attn_prefix}.lora_out_A.weight", f"{attn_prefix}.lora_out_B.weight")
            if trans_scale != 1.0:
                d_in = d_in * trans_scale
                d_out = d_out * trans_scale
            need(tuple(d_in.shape) == tuple(merged_sd[in_proj_key].shape), f"MHA in_proj shape mismatch: layer {layer_idx}")
            need(tuple(d_out.shape) == tuple(merged_sd[out_proj_key].shape), f"MHA out_proj shape mismatch: layer {layer_idx}")
            in_new = merged_sd[in_proj_key].float() + d_in
            out_new = merged_sd[out_proj_key].float() + d_out
            need(torch.isfinite(in_new).all().item() and torch.isfinite(out_new).all().item(), f"Non-finite merged MHA weight: layer {layer_idx}")
            merged_sd[in_proj_key] = in_new.contiguous()
            merged_sd[out_proj_key] = out_new.contiguous()

        _apply_linear(f"v34.base.ft_layers.{layer_idx}.linear1", f"ft_layers.{layer_idx}.linear1.weight", trans_scale)
        _apply_linear(f"v34.base.ft_layers.{layer_idx}.linear2", f"ft_layers.{layer_idx}.linear2.weight", trans_scale)

    # idx_pred_layer.1 (Linear, transformer group)
    _apply_linear("v34.base.idx_pred_layer.1", "idx_pred_layer.1.weight", trans_scale)

    # CFT fusion blocks across all 4 sites (Conv2d, cft group)
    cft_sublayers = (
        "encode_enc.conv1",
        "encode_enc.conv2",
        "encode_enc.conv_out",
        "scale.0",
        "scale.2",
        "shift.0",
        "shift.2",
    )
    for site in SITES:
        for sub in cft_sublayers:
            _apply_conv2d(
                f"v34.base.fuse_convs_dict.{site}.{sub}",
                f"fuse_convs_dict.{site}.{sub}.weight",
                cft_scale,
            )

    need(consumed == set(lora_arrays), "Unconsumed or missing V3.5.1 LoRA tensors during merge.")
    need(merged_codeformer_flat_sha256(merged_sd) == CODEFORMER_V351_R1_FLAT_STATE, "Merged V3.5.1 R1 CodeFormer flat SHA-256 mismatch.")
    return merged_sd


def model_contract(model="v3", *, backbone_variant=None):
    need(model == "v3", "Only the V3.4 (preconditioned_v34_codeformer) model is supported.")
    variant = resolve_backbone_variant(backbone_variant)
    assets = {
        "codeformer.pth": dict(CODEFORMER_BASE_FILE),
        "v34_precond_modules.npz": dict(V34_FILE),
    }
    states = {
        "codeformer_base_515": CODEFORMER_BASE_STATE,
        "v34_precond_modules_344": V34_STATE,
    }
    if variant == DEFAULT_BACKBONE_VARIANT:
        assets["v351_r1_lora.npz"] = dict(V351_LORA_FILE)
        states["codeformer_v351_r1_515"] = CODEFORMER_V351_R1_STATE
        states["codeformer_v351_r1_flat_515"] = CODEFORMER_V351_R1_FLAT_STATE
        states["v351_lora_166"] = V351_LORA_STATE
        cf_state_sha = CODEFORMER_V351_R1_STATE
        cf_flat_sha = CODEFORMER_V351_R1_FLAT_STATE
        arch_desc = (
            "Official frozen CodeFormer by S-Lab (515 tensors) with merged V3.5.1 R1 component-aware LoRA "
            "(166 tensors; transformer=1.0, cft=0.55) and V3.4 pre-conditioning front-end "
            "(V34DegradationEncoder, V34PhotoCorrectNet, V34NAFPreConditionNet; 344 tensors, 2,241,395 params)"
        )
        policy_desc = (
            "CPU FP32 singleton512, adaptive w_pred, MaskedAdaIN, Pre-Conditioned Frozen CodeFormer V3.4 + "
            "merged V3.5.1 R1 LoRA, torch.no_grad"
        )
    else:
        cf_state_sha = CODEFORMER_BASE_STATE
        cf_flat_sha = None
        arch_desc = (
            "Official frozen CodeFormer by S-Lab (515 tensors) with V3.4 pre-conditioning front-end "
            "(V34DegradationEncoder, V34PhotoCorrectNet, V34NAFPreConditionNet; 344 tensors, 2,241,395 params)"
        )
        policy_desc = (
            "CPU FP32 singleton512, adaptive w_pred, MaskedAdaIN, Pre-Conditioned Frozen CodeFormer V3.4, torch.no_grad"
        )
    contract = {
        "model": "v3",
        "arch_variant": "v34",
        "backbone_variant": variant,
        "v34_state_sha": V34_STATE,
        "codeformer_state_sha": cf_state_sha,
        "codeformer_merged_flat_sha256": cf_flat_sha,
        "assets": assets,
        "canonical_states": states,
        "frozen_tensors": 859,
        "policy": policy_desc,
        "architecture": arch_desc,
        "license": "S-Lab License 1.0; third_party/codeformer/LICENSE",
        "internal_resolution": 512,
        "output_resolution": 256,
        "adain": True,
        "inference_only": True,
        "model_qualified": False,
    }
    if variant == DEFAULT_BACKBONE_VARIANT:
        contract["lora_state_sha"] = V351_LORA_STATE
        contract["lora_group_scales"] = dict(V351_LORA_GROUP_SCALES)
    return contract


def load_frozen_cpu_restorer(model="v3", model_dir=None, *, backbone_variant=None):
    """Construct an exclusive V3.4 / V3.5.1 R1 restorer after verifying every fixed artifact."""
    contract = model_contract(model, backbone_variant=backbone_variant)
    variant = contract["backbone_variant"]
    expected_cf_state = contract["codeformer_state_sha"]
    expected_cf_flat_sha = contract["codeformer_merged_flat_sha256"]
    directory = MODEL_DIR if model_dir is None else Path(model_dir)
    if directory == MODEL_DIR:
        from .setup_models import _stage_bundled_asset_if_needed, load_manifest
        manifest = load_manifest()
        for asset in manifest["assets"].values():
            _stage_bundled_asset_if_needed(asset, directory)
    paths = {name: ordinary_file(directory / name) for name in contract["assets"]}
    for name, expected in contract["assets"].items():
        need(file_pin(paths[name]) == expected, "Exact retained model bytes required: " + name)
    for binding in ARCHITECTURE_SOURCES.values():
        need(architecture_file_sha256(ROOT / binding["path"]) == binding["sha256"],
             "Retained CodeFormer/V3.4 architecture differs.")
    arrays_v34 = inspect_v34_npz(paths["v34_precond_modules.npz"].read_bytes())
    need(numpy_state_sha(arrays_v34) == V34_STATE, "Exact V3.4 pre-conditioning module values required.")
    lora_arrays, lora_meta = (
        inspect_v351_lora_npz(paths["v351_r1_lora.npz"].read_bytes())
        if variant == DEFAULT_BACKBONE_VARIANT
        else (None, None)
    )

    import numpy as np
    import torch
    from torch.nn import functional as F
    from . import architecture_v34 as arch_v34
    from third_party.codeformer.codeformer_arch import CodeFormer
    need(torch.get_default_dtype() == torch.float32, "FP32 default dtype required.")
    for name, binding in ARCHITECTURE_SOURCES.items():
        loaded = sys.modules.get(name)
        need(loaded is not None and getattr(loaded, "__file__", None)
             and Path(loaded.__file__).resolve() == (ROOT / binding["path"]).resolve()
             and architecture_file_sha256(loaded.__file__) == binding["sha256"],
             "Exact loaded CodeFormer/V3.4 architecture origin required.")
    saved_cf = torch.load(paths["codeformer.pth"], map_location="cpu", weights_only=True, mmap=True)
    need(type(saved_cf) is dict and set(saved_cf) == {"params_ema"}, "Exact official CodeFormer inference format required.")
    cf_sd = saved_cf["params_ema"]
    need(isinstance(cf_sd, dict) and len(cf_sd) == 515, "Exact 515-tensor CodeFormer backbone census required.")

    def state_sha(state):
        need(isinstance(state, dict) and all(
            isinstance(value, torch.Tensor) and value.dtype == torch.float32
            and value.device.type == "cpu" and not value.requires_grad and value.grad is None
            and torch.isfinite(value).all().item() for value in state.values()),
            "Detached finite CPU FP32 state required.")
        return numpy_state_sha({name: value.detach().contiguous().numpy() for name, value in state.items()})

    need(state_sha(cf_sd) == CODEFORMER_BASE_STATE, "Exact official CodeFormer canonical state required.")
    if variant == DEFAULT_BACKBONE_VARIANT:
        target_cf_sd = _apply_v351_lora_merge_to_codeformer_sd(cf_sd, lora_arrays, lora_meta)
        need(
            merged_codeformer_flat_sha256(target_cf_sd) == CODEFORMER_V351_R1_FLAT_STATE,
            "Exact merged V3.5.1 R1 flat state SHA-256 required.",
        )
        need(
            state_sha(target_cf_sd) == CODEFORMER_V351_R1_STATE,
            "Exact merged V3.5.1 R1 canonical state SHA-256 required.",
        )
    else:
        target_cf_sd = cf_sd

    class FrozenCPURestorer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            base = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, connect_list=list(SITES), fix_modules=None)
            base.load_state_dict(target_cf_sd, strict=True)
            self.v34 = arch_v34.PreConditionedCodeFormerV34(base=base)
            self.v34.v3.load_state_dict(
                {name: torch.from_numpy(value.copy()) for name, value in arrays_v34.items()},
                strict=True,
            )
            self._forward_lock = threading.Lock()
            self.last_forward_sites = ()
            self.last_base_calls = 0
            self.last_telemetry = {}
            self.last_y_512 = None
            self.eval()
            self.requires_grad_(False)
            self._all_frozen_tensors = tuple(self.parameters())
            setattr(self.base, _OWNER_ATTRIBUTE, weakref.ref(self))

        @property
        def base(self):
            return self.v34.base

        def train(self, mode=True):
            need(mode is False, "Training mode is unavailable in this frozen runtime.")
            return super().train(False)

        def validate_invariants(self):
            named, state = dict(self.named_parameters()), self.state_dict()
            need(len(named) == len(state) == contract["frozen_tensors"] and len(self.base.state_dict()) == 515
                 and self.base.connect_list == list(SITES) and set(self.base.fuse_convs_dict) == set(SITES)
                 and self.base.fuse_generator_block == {"16": 6, "32": 9, "64": 12, "128": 15, "256": 18, "512": 21},
                 "Exact 859-tensor V3.4 census and four-site CodeFormer architecture required.")
            need(all(not module.training for module in self.modules())
                 and all(value.device.type == "cpu" and value.dtype == torch.float32 and not value.requires_grad
                         and value.grad is None and torch.isfinite(value).all().item() for value in named.values()),
                 "All tensors must remain finite frozen/eval CPU FP32 with no gradients.")
            v34_sd = dict(self.v34.v3.state_dict().items())
            need(state_sha(self.base.state_dict()) == expected_cf_state,
                 "Frozen CodeFormer canonical state changed.")
            need(set(v34_sd) == set(v34_shapes())
                 and all(tuple(value.shape) == v34_shapes()[name] for name, value in v34_sd.items())
                 and state_sha(v34_sd) == V34_STATE,
                 "Frozen V3.4 pre-conditioning canonical state changed.")
            owner = getattr(self.base, _OWNER_ATTRIBUTE, None)
            need(isinstance(owner, weakref.ReferenceType) and owner() is self, "Exclusive owned base required.")
            return {"pass": True, "frozen_tensors": contract["frozen_tensors"], "model": "v3"}

        def _validate_fast_invariants(self):
            need(not torch.is_grad_enabled() and not torch.is_inference_mode_enabled(),
                 "Use torch.no_grad; gradient/inference_mode runtime refused.")
            need(not self.training and all(not module.training for module in self.modules()),
                 "Frozen runtime must remain in eval mode.")
            owner = getattr(self.base, _OWNER_ATTRIBUTE, None)
            need(isinstance(owner, weakref.ReferenceType) and owner() is self, "Exclusive owned base required.")
            params = tuple(self.parameters())
            need(len(self._all_frozen_tensors) == len(params) == contract["frozen_tensors"]
                 and all(not p.requires_grad and p.grad is None and p.device.type == "cpu" and p.dtype == torch.float32
                         for p in params),
                 "Exact 859 frozen CPU FP32 parameters with requires_grad=False required.")

        def restore_canvas(
            self,
            canvas,
            observed=None,
            *,
            verify_weights: bool = True,
            auto_pixelation: bool = False,
            clean_control: bool | None = None,
        ):
            """Run one frozen Pre-Conditioned CodeFormer V3.4 restoration on a 256x256 RGB8 canvas.

            Defaults to ``verify_weights=True`` (full canonical SHA-256 pre/post-forward) and
            ``auto_pixelation=False`` (100% bit-exact stock V3.4). Verified single-shot callers
            that just executed ``load_frozen_cpu_restorer()`` may explicitly opt out via
            ``verify_weights=False`` to run fast structural invariants only.
            """
            need(not torch.is_grad_enabled() and not torch.is_inference_mode_enabled(),
                 "Use torch.no_grad; gradient/inference_mode runtime refused.")
            need(isinstance(canvas, np.ndarray) and canvas.shape == (256, 256, 3) and canvas.dtype == np.uint8,
                 "256x256 uint8 RGB canvas required.")
            if observed is None:
                obs_np = np.ones((256, 256), dtype=bool)
            else:
                need(isinstance(observed, np.ndarray) and observed.shape == (256, 256) and observed.dtype == bool,
                     "256x256 bool observed mask required.")
                obs_np = observed
            need(self._forward_lock.acquire(blocking=False), "Nested/concurrent forward refused.")
            self.last_forward_sites, self.last_base_calls, self.last_telemetry, self.last_y_512 = (), 0, {}, None
            try:
                if verify_weights:
                    self.validate_invariants()
                else:
                    self._validate_fast_invariants()

                if auto_pixelation and clean_control is True:
                    result_f32 = canvas.astype(np.float32) / np.float32(255.0)
                    need(result_f32.shape == (256, 256, 3) and result_f32.dtype == np.float32
                         and np.isfinite(result_f32).all()
                         and 0.0 <= float(result_f32.min()) <= float(result_f32.max()) <= 1.0,
                         "Invalid V3.4 output schema.")
                    self.last_forward_sites = SITES
                    self.last_base_calls = 0
                    self.last_telemetry = {
                        "arch_variant": "v34",
                        "backbone_variant": variant,
                        "codeformer_state_sha": expected_cf_state,
                        "codeformer_merged_flat_sha256": expected_cf_flat_sha,
                        "v34_state_sha": V34_STATE,
                        "pixelation_grid_period_px": None,
                        "pixelation_grid_confidence": 0.0,
                        "pixelation_prefilter": "clean_noop",
                        "pixelation_ddnm_sigma": 0.0,
                    }
                    if verify_weights:
                        self.validate_invariants()
                    else:
                        self._validate_fast_invariants()
                    return result_f32

                pix_period_px = None
                pix_confidence = 0.0
                pix_prefilter = "none"
                pix_ddnm_sigma = 0.0
                grid_info = None
                jpeg_detected = False
                prep_canvas = canvas

                if auto_pixelation:
                    grid_info = estimate_pixelation_grid(canvas, observed=obs_np)
                    pix_confidence = float(grid_info["confidence"])
                    if grid_info["suspected"]:
                        pix_period_px = float(grid_info["period_eff"]) if grid_info["period_eff"] > 0.0 else None
                        if grid_info["high_confidence"]:
                            jpeg_info = detect_pixelation_jpeg_blockiness(canvas, grid_info)
                            jpeg_detected = bool(jpeg_info["jpeg_detected"])
                        prep_canvas, prep_meta = prepare_pixelation_bspline(
                            canvas,
                            pixelation_detected=True,
                            clean_control=False,
                            grid_params=grid_info,
                            jpeg_detected=jpeg_detected,
                        )
                        pix_prefilter = str(prep_meta["prefilter"])

                with torch.autocast(device_type="cpu", enabled=False):
                    inp_t = torch.from_numpy(prep_canvas.transpose(2, 0, 1).copy()).to(dtype=torch.float32)[None] / 255.0
                    obs_t = torch.from_numpy(obs_np.astype(np.float32))[None, None]
                    out = self.v34(inp_t, obs_t)
                    v34_raw = out["y_256"][0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32, copy=True)
                    y_512_t = out.get("y_512")
                    if y_512_t is not None:
                        self.last_y_512 = (
                            y_512_t[0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32, copy=True)
                        )
                    telemetry = {
                        "arch_variant": "v34",
                        "backbone_variant": variant,
                        "codeformer_state_sha": expected_cf_state,
                        "codeformer_merged_flat_sha256": expected_cf_flat_sha,
                        "w_pred": float(out["w_pred"].detach().cpu().item()),
                        "g_photo": float(out["g_photo"].detach().cpu().item()),
                        "g_pre": float(out["g_pre"].detach().cpu().item()),
                        "alpha_clean": float(out["alpha_clean"].detach().cpu().item()),
                        "v34_state_sha": V34_STATE,
                    }

                need(v34_raw.shape == (256, 256, 3) and v34_raw.dtype == np.float32
                     and np.isfinite(v34_raw).all() and 0.0 <= float(v34_raw.min()) <= float(v34_raw.max()) <= 1.0,
                     "Invalid V3.4 output schema.")

                result_f32 = v34_raw
                if auto_pixelation and grid_info is not None:
                    if grid_info["suspected"] and grid_info["high_confidence"]:
                        result_f32, pix_ddnm_sigma = apply_adaptive_ddnm_projection(
                            v34_raw,
                            canvas,
                            grid_info,
                            sigma=None,
                            jpeg_detected=jpeg_detected,
                            bilateral_guard=True,
                        )
                        if not obs_np.all():
                            result_f32 = result_f32.copy()
                            result_f32[~obs_np] = canvas[~obs_np].astype(np.float32) / np.float32(255.0)
                    elif grid_info["suspected"]:
                        pix_ddnm_sigma = 0.0
                        if not obs_np.all():
                            result_f32 = result_f32.copy()
                            result_f32[~obs_np] = canvas[~obs_np].astype(np.float32) / np.float32(255.0)
                    elif clean_control is None:
                        deg_preds = out.get("deg_preds") or {}
                        p_clean_val = float(out["p_clean"].detach().cpu().item()) if "p_clean" in out else 0.0
                        g_pre_val = float(telemetry["g_pre"])
                        w_pred_val = float(telemetry["w_pred"])
                        max_deg_val = max(
                            float(deg_preds[k].detach().cpu().item())
                            for k in ("exposure", "blur", "noise", "codec_lr")
                            if k in deg_preds
                        ) if deg_preds else 1.0
                        if is_implicit_clean_noop_metrics(p_clean_val, max_deg_val, g_pre_val, w_pred_val):
                            result_f32 = canvas.astype(np.float32) / np.float32(255.0)
                            pix_prefilter = "clean_noop"
                            pix_ddnm_sigma = 0.0

                need(result_f32.shape == (256, 256, 3) and result_f32.dtype == np.float32
                     and np.isfinite(result_f32).all()
                     and 0.0 <= float(result_f32.min()) <= float(result_f32.max()) <= 1.0,
                     "Invalid V3.4 output schema.")

                telemetry["pixelation_grid_period_px"] = pix_period_px
                telemetry["pixelation_grid_confidence"] = pix_confidence
                telemetry["pixelation_prefilter"] = pix_prefilter
                telemetry["pixelation_ddnm_sigma"] = float(pix_ddnm_sigma)

                self.last_forward_sites, self.last_base_calls, self.last_telemetry = SITES, 1, telemetry
                if verify_weights:
                    self.validate_invariants()
                else:
                    self._validate_fast_invariants()
                return result_f32
            finally:
                self._forward_lock.release()

        def forward(self, sample, *, adain=True):
            need(not torch.is_grad_enabled() and not torch.is_inference_mode_enabled(),
                 "Use torch.no_grad; gradient/inference_mode runtime refused.")
            need(adain is True, "Fixed MaskedAdaIN policy required.")
            need(isinstance(sample, torch.Tensor) and tuple(sample.shape) == (1, 3, 512, 512)
                 and sample.dtype == torch.float32 and sample.device.type == "cpu" and not sample.requires_grad
                 and torch.isfinite(sample).all().item() and sample.min().item() >= -1.0 and sample.max().item() <= 1.0,
                 "Finite singleton CPU FP32 prepared512 input in [-1,1] required.")
            inp_256 = F.interpolate(((sample + 1.0) / 2.0).clamp(0.0, 1.0), (256, 256), mode="bilinear", align_corners=False)
            canvas_u8 = np.floor(inp_256[0].permute(1, 2, 0).contiguous().numpy() * np.float32(255.0)).astype(np.uint8)
            v34_raw = self.restore_canvas(canvas_u8)
            out_256 = torch.from_numpy(v34_raw.transpose(2, 0, 1).copy()).to(dtype=torch.float32)[None]
            out_512 = F.interpolate(out_256, (512, 512), mode="bilinear", align_corners=False) * 2.0 - 1.0
            return (
                out_512,
                torch.zeros((1, 256, 1024), dtype=torch.float32),
                torch.zeros((1, 256, 16, 16), dtype=torch.float32),
            )

    with torch.no_grad(), torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261021)
        net = FrozenCPURestorer()
    net.validate_invariants()
    need(all(value.untyped_storage().data_ptr() != cf_sd[name].untyped_storage().data_ptr()
             for name, value in net.base.state_dict().items()), "Base must own independent tensor storage.")
    if target_cf_sd is not cf_sd:
        need(all(value.untyped_storage().data_ptr() != target_cf_sd[name].untyped_storage().data_ptr()
                 for name, value in net.base.state_dict().items()), "Base must own independent tensor storage.")
    for name, expected in contract["assets"].items():
        need(file_pin(paths[name]) == expected, "Model changed during loading: " + name)
    net.provenance = contract
    return net


def decode_crop(contents):
    """Decode a bounded PNG/JPEG face crop without loading any neural modules."""
    import numpy as np
    from PIL import Image, ImageOps
    need(type(contents) is bytes and 0 < len(contents) <= MAX_IMAGE_BYTES,
         "Upload a PNG or JPEG no larger than 10 MB.")
    try:
        with Image.open(io.BytesIO(contents)) as source:
            need(source.format in ("PNG", "JPEG"), "Use a PNG or JPEG image.")
            need(max(source.size) <= MAX_IMAGE_SIDE, "Use a face crop no larger than 1600 pixels per side.")
            return np.array(ImageOps.exif_transpose(source).convert("RGB"))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot read this image. Use a PNG or JPEG face crop.") from exc


def prepare_crop(rgb):
    """Exact neutral128 center padding, bilinear256 and nearest support geometry."""
    import numpy as np
    from PIL import Image
    need(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3
         and rgb.shape[2] == 3 and min(rgb.shape[:2]) > 0, "Expected nonempty uint8 RGB pixels.")
    height, width = rgb.shape[:2]
    need(max(height, width) <= MAX_IMAGE_SIDE, "Face crop exceeds 1600 pixels per side.")
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(Image.fromarray(rgb), (left, top))
    support = Image.new("L", (side, side), 0)
    support.paste(255, (left, top, left + width, top + height))
    if side > 256:
        import cv2
        target = cv2.resize(np.asarray(canvas), (256, 256), interpolation=cv2.INTER_AREA).copy()
    else:
        target = np.asarray(canvas.resize((256, 256), Image.Resampling.BILINEAR)).copy()
    observed = np.asarray(support.resize((256, 256), Image.Resampling.NEAREST)).copy() > 0
    mask = np.zeros((256, 256), dtype=bool)
    yy, xx = np.nonzero(observed)
    need(len(xx) > 0, "Use a crop with readable facial width and height.")
    geometry = {
        "native_size": [width, height], "native_center_offset": [left, top],
        "observed_bounds_256": [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)],
        "output_size": [256, 256], "policy": "dgp256-observed-canvas-v1",
        "input_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "canvas_rgb_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
        "observed_sha256": hashlib.sha256(observed.tobytes()).hexdigest(),
        "removal_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
    }
    return target, observed, mask, geometry


def unpad_mask_to_native(mask_256, native_shape, geometry=None):
    """Project a prepare_crop() letterbox-padded (256,256) mask back to exact (H,W) native space."""
    import cv2
    import numpy as np

    nh, nw = int(native_shape[0]), int(native_shape[1])
    if nh <= 0 or nw <= 0:
        return np.zeros((max(0, nh), max(0, nw)), dtype=bool)
    arr = np.asarray(mask_256)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.shape[:2] == (nh, nw) and nh != nw:
        return arr > 0
    side = max(nh, nw)
    if isinstance(geometry, dict) and geometry.get("native_size") == [nw, nh]:
        offset = geometry.get("native_center_offset")
        if isinstance(offset, (list, tuple)) and len(offset) == 2:
            left, top = int(offset[0]), int(offset[1])
        else:
            left, top = (side - nw) // 2, (side - nh) // 2
    else:
        left, top = (side - nw) // 2, (side - nh) // 2
    sq = cv2.resize(
        (arr > 0).astype(np.uint8),
        (side, side),
        interpolation=cv2.INTER_NEAREST,
    )
    return sq[top : top + nh, left : left + nw] > 0


def delivered_views(raw, canvas, observed, *, rounding="floor"):
    """Compose exact prepared pixels outside support for both RAW and PNG."""
    import numpy as np
    need(rounding in ("floor", "rint"), "rounding must be 'floor' or 'rint'.")
    need(isinstance(raw, np.ndarray) and raw.shape == (256, 256, 3) and raw.dtype == np.float32
         and np.isfinite(raw).all() and raw.min() >= 0 and raw.max() <= 1
         and isinstance(canvas, np.ndarray) and canvas.shape == raw.shape and canvas.dtype == np.uint8
         and isinstance(observed, np.ndarray) and observed.shape == (256, 256) and observed.dtype == bool,
         "Invalid restoration pixels or support.")
    raw = raw.copy()
    raw[~observed] = canvas[~observed].astype(np.float32) / np.float32(255)
    if rounding == "rint":
        pixels = np.clip(np.rint(raw * np.float32(255)), 0, 255).astype(np.uint8)
    else:
        pixels = np.floor(raw * np.float32(255)).astype(np.uint8)
    pixels[~observed] = canvas[~observed]
    return raw, pixels


# ---------------------------------------------------------------------------
# Promoted Pixelation B-Spline + Adaptive DDNM v2 Config (Phase 2 Winner)
# ---------------------------------------------------------------------------

PIXELATION_PROMOTED_CONFIG = {
    "winner_arm": "v2g_f090_m080_c080_bilat_uf",
    "sigma_fine_le_5": 0.90,
    "sigma_medium_5_to_9": 0.80,
    "sigma_coarse_gt_9": 0.80,
    "sigma_jpeg_mult": 0.75,
    "jpeg_prefilter_mode": "blend_50",
    "jpeg_prefilter_gauss_ratio": 0.35,
    "bilateral_min_period": 10.0,
    "bilateral_diameter": 7,
    "bilateral_sigma_color": 14.0 / 255.0,
    "bilateral_sigma_space_ratio": 0.28,
}

_JPEG_CORE_STD_THRESH = 0.45
_JPEG_CORE_NONFLAT_FRAC_THRESH = 0.15
_JPEG_CORE_STD_DCT_CORROBORATE_THRESH = 0.25
_JPEG_DCT8_RATIO_THRESH = 1.18


def _grid_cell_edges(length: int, period: float, phi: float) -> tuple[float, int]:
    """Return (origin_offset_<=0, num_cells) so cell j spans [origin + j*P, origin + (j+1)*P)."""
    need(period > 0.0, f"Period must be positive, got {period}.")
    phi_mod = float(phi % period)
    origin = phi_mod - math.ceil(phi_mod / period) * period
    if origin <= -period + 1e-9:
        origin = 0.0
    n_cells = int(math.ceil((length - origin) / period))
    return float(origin), max(1, n_cells)


def _cell_partition_arrays(length: int, period: float, phi: float):
    """Return (starts, lengths) intp arrays covering [0, length) aligned to (period, phi)."""
    import numpy as np

    origin, n_cells = _grid_cell_edges(length, period, phi)
    slices: list[tuple[int, int]] = []
    prev_end = 0
    for j in range(n_cells):
        raw_end = int(round(origin + (j + 1) * period))
        end = min(length, max(prev_end, raw_end))
        if j == n_cells - 1:
            end = length
        if end > prev_end:
            slices.append((prev_end, end))
            prev_end = end
    if prev_end < length:
        if slices:
            lo, _ = slices[-1]
            slices[-1] = (lo, length)
        else:
            slices.append((0, length))
    starts = np.fromiter((s[0] for s in slices), dtype=np.intp, count=len(slices))
    lens = np.fromiter((s[1] - s[0] for s in slices), dtype=np.intp, count=len(slices))
    return starts, lens


def _extract_grid_params(grid_params) -> tuple[float, float, float, float, bool]:
    """Extract (period_x, period_y, phi_x, phi_y, high_confidence) accepting promoted or v1/v2 keys."""
    if not isinstance(grid_params, dict):
        return 0.0, 0.0, 0.0, 0.0, False
    px_raw = grid_params.get("period_x")
    if px_raw is None:
        px_raw = grid_params.get("P_x", 0.0)
    py_raw = grid_params.get("period_y")
    if py_raw is None:
        py_raw = grid_params.get("P_y", 0.0)
    px = float(px_raw or 0.0)
    py = float(py_raw or 0.0)
    phi_x = float(grid_params.get("phi_x", 0.0) or 0.0)
    phi_y = float(grid_params.get("phi_y", 0.0) or 0.0)
    high_conf = bool(grid_params.get("high_confidence", False))
    return px, py, phi_x, phi_y, high_conf


def _score_axis_period_phase(
    profile,
    period: float,
    baseline: float,
    phase_step: float = 0.25,
    phase_center: float | None = None,
    phase_half_width: float | None = None,
) -> tuple[float, float, float]:
    """Return (score, best_boundary_idx, contrast_ratio) for a 1D gradient profile."""
    import numpy as np

    n = profile.size
    if period < 2.2 or n < max(12, int(math.ceil(period * 3))):
        return 0.0, 0.0, 1.0
    n_steps = int(n / period)
    if n_steps < 3:
        return 0.0, 0.0, 1.0
    max_idx = n - 1
    if phase_center is not None and phase_half_width is not None:
        phases = np.arange(
            phase_center - phase_half_width,
            phase_center + phase_half_width + 1e-9,
            phase_step,
            dtype=np.float64,
        ) % period
    else:
        phases = np.arange(0.0, period, phase_step, dtype=np.float64)
    if phases.size == 0:
        return 0.0, 0.0, 1.0

    k = np.arange(n_steps, dtype=np.float64)[None, :]
    b_pos = phases[:, None] + period * k
    valid = b_pos[:, -1] <= max_idx
    if not np.any(valid):
        n_steps -= 1
        if n_steps < 3:
            return 0.0, 0.0, 1.0
        k = np.arange(n_steps, dtype=np.float64)[None, :]
        b_pos = phases[:, None] + period * k
        valid = b_pos[:, -1] <= max_idx
    if not np.any(valid):
        return 0.0, 0.0, 1.0
    phases = phases[valid]
    b_pos = b_pos[valid]

    def _interp(pos):
        pos_c = np.clip(pos, 0.0, float(max_idx))
        i0 = pos_c.astype(np.intp)
        frac = pos_c - i0
        i1 = np.minimum(i0 + 1, max_idx)
        return profile[i0] + frac * (profile[i1] - profile[i0])

    def _robust_row_mean(vals):
        if vals.shape[1] >= 10:
            s = np.sort(vals, axis=1)
            trim = max(1, vals.shape[1] // 10)
            return s[:, trim:-trim].mean(axis=1)
        return np.median(vals, axis=1)

    e_val = _robust_row_mean(_interp(b_pos))
    m_pos = (b_pos[:, 1:] + b_pos[:, :-1]) * 0.5
    m_val = _robust_row_mean(_interp(m_pos))
    if period >= 4.0 and b_pos.shape[1] >= 2:
        q1 = _robust_row_mean(_interp(b_pos[:, :-1] + 0.25 * period))
        q3 = _robust_row_mean(_interp(b_pos[:, :-1] + 0.75 * period))
        int_val = np.maximum(m_val, 0.5 * (q1 + q3))
    else:
        int_val = m_val

    strength = e_val / baseline
    contrast = 1.0 + (e_val - int_val) / baseline
    scores = np.minimum(strength, contrast)
    best_i = int(np.argmax(scores))
    best_score = float(scores[best_i])
    best_b = float(phases[best_i] % period)
    contrast_ratio = float(e_val[best_i] / max(float(int_val[best_i]), 1e-4))
    return best_score, best_b, contrast_ratio


def _estimate_axis_grid(profile) -> dict:
    """Estimate fundamental period, boundary phase, score, and contrast ratio along one axis."""
    import numpy as np

    count = profile.size
    mean_val = float(profile.mean())
    if count < 16 or mean_val < 0.25:
        return {"period": 0.0, "phi": 0.0, "score": 0.0, "contrast_ratio": 1.0}
    baseline = max(0.35, mean_val)
    prof64 = profile.astype(np.float64, copy=False)

    fft_size = min(4096, max(512, 16 * count))
    win = np.hanning(count)
    spec = np.abs(np.fft.rfft((prof64 - mean_val) * win, n=fft_size))
    peaks = np.flatnonzero((spec[1:-1] > spec[:-2]) & (spec[1:-1] >= spec[2:])) + 1
    max_period = min(32.0, count / 4.0)
    peaks = peaks[(peaks >= fft_size / max_period) & (peaks <= fft_size / 2.5)]
    cand_periods: list[float] = []
    if peaks.size:
        top_peaks = peaks[np.argsort(spec[peaks])[::-1][:16]]
        for pk in top_peaks:
            for df in (-0.5, 0.0, 0.5):
                freq = float(pk) + df
                if freq > 0:
                    p = fft_size / freq
                    if 2.5 <= p <= max_period:
                        cand_periods.append(p)
    for p_int in range(3, min(25, count // 5) + 1):
        cand_periods.append(float(p_int))
    for p_half in (3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5):
        if p_half <= max_period:
            cand_periods.append(p_half)

    cand_periods.sort()
    dedup: list[float] = []
    for p in cand_periods:
        if not dedup or p - dedup[-1] >= 0.08:
            dedup.append(p)

    scored: list[tuple[float, float, float, float]] = []
    for p in dedup:
        step = 0.25 if p >= 5.0 else 0.15
        sc, b, cr = _score_axis_period_phase(prof64, p, baseline, phase_step=step)
        scored.append((sc, p, b, cr))
    if not scored:
        return {"period": 0.0, "phi": 0.0, "score": 0.0, "contrast_ratio": 1.0}

    best_sc, best_p, best_b, best_cr = max(scored, key=lambda t: t[0])
    fundamental = [t for t in scored if t[0] >= max(1.75, best_sc * 0.72)]
    for mult in (2, 3, 4, 5, 6):
        sub_p = best_p / mult
        if sub_p >= 2.5:
            sc_s, b_s, cr_s = _score_axis_period_phase(prof64, sub_p, baseline, phase_step=0.1)
            if sc_s >= max(1.75, best_sc * 0.72):
                fundamental.append((sc_s, sub_p, b_s, cr_s))
    if fundamental:
        fundamental.sort(key=lambda t: (round(t[1] * 2.0) / 2.0, -t[0]))
        chosen_p = fundamental[0][1]
        near = [t for t in fundamental if abs(t[1] - chosen_p) <= 0.35]
        best_sc, best_p, best_b, best_cr = max(near, key=lambda t: t[0])

    fine_ps = np.arange(max(2.5, best_p - 0.30), min(max_period, best_p + 0.30) + 1e-9, 0.025)
    refined = (best_sc, best_p, best_b, best_cr)
    for fp in fine_ps:
        sc_f, b_f, cr_f = _score_axis_period_phase(
            prof64, float(fp), baseline, phase_step=0.05, phase_center=best_b, phase_half_width=0.60,
        )
        if sc_f > refined[0]:
            refined = (sc_f, float(fp), b_f, cr_f)

    nearest_int = round(refined[1])
    if abs(refined[1] - nearest_int) <= 0.12 and nearest_int >= 3:
        sc_i, b_i, cr_i = _score_axis_period_phase(
            prof64, float(nearest_int), baseline, phase_step=0.05, phase_center=refined[2], phase_half_width=0.60,
        )
        if sc_i >= refined[0] * 0.985:
            nearest_b = round(b_i) % nearest_int
            sc_ib, _, cr_ib = _score_axis_period_phase(
                prof64, float(nearest_int), baseline, phase_step=0.05, phase_center=float(nearest_b), phase_half_width=0.0,
            )
            if abs(b_i - round(b_i)) <= 0.25 and sc_ib >= sc_i * 0.98:
                refined = (sc_ib, float(nearest_int), float(nearest_b), cr_ib)
            else:
                refined = (sc_i, float(nearest_int), b_i, cr_i)

    r_sc, r_p, r_b, r_cr = refined
    return {
        "period": round(float(r_p), 4),
        "phi": round(float((r_b + 1.0) % r_p), 4),
        "score": round(float(r_sc), 4),
        "contrast_ratio": round(float(r_cr), 4),
    }


def _cell_average_project_fast(img, grid_params):
    """Vectorized separable np.add.reduceat cell-average projection A(img) in float32 [0, 1]."""
    import numpy as np

    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        arr_f = arr.astype(np.float32) / np.float32(255.0)
    else:
        arr_f = arr.astype(np.float32, copy=False)
        need(bool(np.isfinite(arr_f).all()), "Non-finite values in image array.")
    need(arr_f.ndim == 3 and arr_f.shape[2] == 3, f"Expected (H, W, 3) array, got {arr_f.shape}.")
    h, w = arr_f.shape[:2]
    px, py, phi_x, phi_y, _ = _extract_grid_params(grid_params)
    if px < 1.5 or py < 1.5:
        return arr_f.copy()
    y_starts, y_lens = _cell_partition_arrays(h, py, phi_y)
    x_starts, x_lens = _cell_partition_arrays(w, px, phi_x)
    arr64 = arr_f.astype(np.float64, copy=False)
    sum_yx = np.add.reduceat(np.add.reduceat(arr64, y_starts, axis=0), x_starts, axis=1)
    area = (y_lens[:, None] * x_lens[None, :]).astype(np.float64)[..., None]
    cell_means = (sum_yx / area).astype(np.float32)
    return np.repeat(np.repeat(cell_means, y_lens, axis=0), x_lens, axis=1)


def _intra_cell_grad_ratio(gray, px: float, py: float, phi_x: float, phi_y: float) -> float:
    """Ratio of mean 1px gradient strictly inside eroded cell cores vs cell boundaries."""
    import numpy as np

    sh, sw = gray.shape[:2]
    if sh < 8 or sw < 8 or px < 2.5 or py < 2.5:
        return 0.0
    y_starts, y_lens = _cell_partition_arrays(sh, py, phi_y)
    x_starts, x_lens = _cell_partition_arrays(sw, px, phi_x)
    if y_starts.size < 2 or x_starts.size < 2:
        return 0.0

    y_bnd = np.zeros(sh - 1, dtype=bool)
    y_bnd[y_starts[1:] - 1] = True
    x_bnd = np.zeros(sw - 1, dtype=bool)
    x_bnd[x_starts[1:] - 1] = True

    y_px_core = np.zeros(sh, dtype=bool)
    y_diff_core = np.zeros(sh - 1, dtype=bool)
    for s0, ln in zip(y_starts.tolist(), y_lens.tolist()):
        if ln >= 3:
            y_px_core[s0 + 1 : s0 + ln - 1] = True
        if ln >= 4:
            y_diff_core[s0 + 1 : s0 + ln - 2] = True

    x_px_core = np.zeros(sw, dtype=bool)
    x_diff_core = np.zeros(sw - 1, dtype=bool)
    for s0, ln in zip(x_starts.tolist(), x_lens.tolist()):
        if ln >= 3:
            x_px_core[s0 + 1 : s0 + ln - 1] = True
        if ln >= 4:
            x_diff_core[s0 + 1 : s0 + ln - 2] = True

    if not (y_px_core.any() and x_px_core.any() and (y_diff_core.any() or x_diff_core.any())):
        return 0.0

    dy = np.abs(np.diff(gray, axis=0))
    dx = np.abs(np.diff(gray, axis=1))
    bnd_vals = []
    if y_bnd.any():
        bnd_vals.append(float(dy[y_bnd][:, x_px_core].mean()))
    if x_bnd.any():
        bnd_vals.append(float(dx[y_px_core][:, x_bnd].mean()))
    int_vals = []
    if y_diff_core.any():
        int_vals.append(float(dy[y_diff_core][:, x_px_core].mean()))
    if x_diff_core.any():
        int_vals.append(float(dx[y_px_core][:, x_diff_core].mean()))
    if not bnd_vals or not int_vals:
        return 0.0
    boundary_grad = sum(bnd_vals) / len(bnd_vals)
    intra_grad = sum(int_vals) / len(int_vals)
    return float(intra_grad / max(boundary_grad, 1e-4))


def estimate_pixelation_grid(rgb, *, observed=None):
    """Blind two-axis mosaic grid estimator gated by automatic_preparation.pixelation_signal."""
    import numpy as np
    from .automatic_preparation import pixelation_signal

    arr = np.asarray(rgb)
    need(arr.ndim == 3 and arr.shape[2] == 3, f"Expected (H, W, 3) RGB image, got {arr.shape}.")
    arr_u8 = arr if arr.dtype == np.uint8 else np.clip(np.rint(arr.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    h, w = arr_u8.shape[:2]

    off_y, off_x = 0, 0
    sub_u8 = arr_u8
    if observed is not None:
        obs_b = np.asarray(observed, dtype=bool)
        if obs_b.shape == (h, w) and not bool(obs_b.all()):
            yy, xx = np.nonzero(obs_b)
            if yy.size == 0:
                return {
                    "period_x": 0.0,
                    "period_y": 0.0,
                    "period_eff": 0.0,
                    "phi_x": 0.0,
                    "phi_y": 0.0,
                    "confidence": 0.0,
                    "high_confidence": False,
                    "suspected": False,
                }
            off_y, y1 = int(yy.min()), int(yy.max()) + 1
            off_x, x1 = int(xx.min()), int(xx.max()) + 1
            sub_u8 = arr_u8[off_y:y1, off_x:x1]

    sh, sw = sub_u8.shape[:2]
    empty = {
        "period_x": 0.0,
        "period_y": 0.0,
        "period_eff": 0.0,
        "phi_x": 0.0,
        "phi_y": 0.0,
        "confidence": 0.0,
        "high_confidence": False,
        "suspected": False,
    }
    if min(sh, sw) < 24:
        return empty

    sig = pixelation_signal(sub_u8, (0, 0, sw, sh))
    sig_susp = bool(sig.get("suspected", False))

    sub_f = sub_u8.astype(np.float32)
    gray = (
        sub_f[..., 0] * np.float32(0.299)
        + sub_f[..., 1] * np.float32(0.587)
        + sub_f[..., 2] * np.float32(0.114)
    )
    if float(gray.std()) < 5.0:
        return empty

    prof_y = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    prof_x = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    ay = _estimate_axis_grid(prof_y)
    ax = _estimate_axis_grid(prof_x)
    px, py = ax["period"], ay["period"]
    sx, sy = ax["score"], ay["score"]

    prof_x64 = prof_x.astype(np.float64, copy=False)
    prof_y64 = prof_y.astype(np.float64, copy=False)
    px_base = max(0.35, float(prof_x.mean()))
    py_base = max(0.35, float(prof_y.mean()))

    if px >= 2.5 and py >= 2.5 and max(px, py) > 1.7 * min(px, py):
        ratio = max(px, py) / min(px, py)
        m_int = round(ratio)
        if m_int in (2, 3, 4, 5, 6) and abs(ratio - m_int) <= 0.08:
            if px > py:
                sub_p = py
                sc_s, b_s, cr_s = _score_axis_period_phase(prof_x64, sub_p, px_base, phase_step=0.05)
                if sc_s >= max(1.75, sx * 0.65):
                    px, sx = float(sub_p), float(sc_s)
                    ax = {"period": px, "phi": float((b_s + 1.0) % sub_p), "score": sx, "contrast_ratio": float(cr_s)}
            else:
                sub_p = px
                sc_s, b_s, cr_s = _score_axis_period_phase(prof_y64, sub_p, py_base, phase_step=0.05)
                if sc_s >= max(1.75, sy * 0.65):
                    py, sy = float(sub_p), float(sc_s)
                    ay = {"period": py, "phi": float((b_s + 1.0) % sub_p), "score": sy, "contrast_ratio": float(cr_s)}

    sig_p_raw = sig.get("period_native")
    sig_p = (
        float(sig_p_raw)
        if isinstance(sig_p_raw, (int, float))
        and not isinstance(sig_p_raw, bool)
        and math.isfinite(float(sig_p_raw))
        else 0.0
    )
    if sig_p >= 2.5 and px > 0.0 and py > 0.0 and 0.5 * (px + py) > 1.5 * sig_p:
        sc_nx, b_nx, cr_nx = _score_axis_period_phase(prof_x64, sig_p, px_base, phase_step=0.05)
        sc_ny, b_ny, cr_ny = _score_axis_period_phase(prof_y64, sig_p, py_base, phase_step=0.05)
        if (
            sc_nx >= max(1.75, sx * 0.65)
            and sc_ny >= max(1.75, sy * 0.65)
            and min(cr_nx, cr_ny) >= 1.25
        ):
            px, sx = sig_p, float(sc_nx)
            py, sy = sig_p, float(sc_ny)
            ax = {"period": px, "phi": float((b_nx + 1.0) % sig_p), "score": sx, "contrast_ratio": float(cr_nx)}
            ay = {"period": py, "phi": float((b_ny + 1.0) % sig_p), "score": sy, "contrast_ratio": float(cr_ny)}

    conf = min(sx, sy)
    raw_high_conf = (
        conf >= 1.65
        and 2.5 <= px <= 32.0
        and 2.5 <= py <= 32.0
        and max(px, py) <= 1.8 * min(px, py)
    )
    if raw_high_conf and conf < 2.2 and min(ax["contrast_ratio"], ay["contrast_ratio"]) < 1.30:
        raw_high_conf = False

    if raw_high_conf and 0.5 * (px + py) > 10.0:
        intra_grad_ratio = _intra_cell_grad_ratio(gray, px, py, ax["phi"], ay["phi"])
        eff_p = 0.5 * (px + py)
        max_allowed_igr = 0.26 if eff_p >= 15.0 else 0.40
        if intra_grad_ratio >= max_allowed_igr:
            sub_pairs: list[tuple[float, float]] = []
            for mult in (2, 3, 4, 5, 6):
                spx, spy = px / mult, py / mult
                if 2.5 <= min(spx, spy) and 0.5 * (spx + spy) <= 10.0:
                    sub_pairs.append((float(spx), float(spy)))
            if 2.5 <= sig_p <= 10.0:
                sub_pairs.append((sig_p, sig_p))
            best_sub = None
            for spx, spy in sub_pairs:
                if max(spx, spy) > 1.8 * min(spx, spy):
                    continue
                sc_sx, b_sx, cr_sx = _score_axis_period_phase(prof_x64, spx, px_base, phase_step=0.05)
                sc_sy, b_sy, cr_sy = _score_axis_period_phase(prof_y64, spy, py_base, phase_step=0.05)
                strong_sub = (min(sc_sx, sc_sy) >= 1.65 and min(cr_sx, cr_sy) >= 1.30) or (
                    min(sc_sx, sc_sy) >= 1.45 and min(cr_sx, cr_sy) >= 1.50
                )
                if not strong_sub:
                    continue
                sphi_x = float((b_sx + 1.0) % spx)
                sphi_y = float((b_sy + 1.0) % spy)
                sub_ratio = _intra_cell_grad_ratio(gray, spx, spy, sphi_x, sphi_y)
                if sub_ratio < 0.58:
                    rank = min(sc_sx, sc_sy) * (1.0 - min(sub_ratio, 0.99))
                    if best_sub is None or rank > best_sub[0]:
                        best_sub = (rank, spx, spy, sc_sx, sc_sy, sphi_x, sphi_y, cr_sx, cr_sy)
            if best_sub is not None:
                _, px, py, sx, sy, sphi_x, sphi_y, cr_sx, cr_sy = best_sub
                ax = {"period": px, "phi": sphi_x, "score": float(sx), "contrast_ratio": float(cr_sx)}
                ay = {"period": py, "phi": sphi_y, "score": float(sy), "contrast_ratio": float(cr_sy)}
                conf = min(sx, sy)
            else:
                raw_high_conf = False

    phi_x = float((ax["phi"] + off_x) % px) if px > 0.0 else 0.0
    phi_y = float((ay["phi"] + off_y) % py) if py > 0.0 else 0.0
    period_eff = round(0.5 * (px + py), 4) if (px > 0.0 and py > 0.0) else round(float(sig.get("period_native") or 0.0), 4)

    return {
        "period_x": round(float(px), 4),
        "period_y": round(float(py), 4),
        "period_eff": float(period_eff),
        "phi_x": round(phi_x, 4),
        "phi_y": round(phi_y, 4),
        "confidence": round(float(conf), 4),
        "high_confidence": bool(sig_susp and raw_high_conf),
        "suspected": bool(sig_susp),
    }


def detect_pixelation_jpeg_blockiness(rgb, grid_params):
    """Blind detector for JPEG quantization ripples inside mosaicked cell cores."""
    import numpy as np

    px, py, phi_x, phi_y, high_conf = _extract_grid_params(grid_params)
    if not high_conf or px < 2.5 or py < 2.5:
        return {
            "jpeg_detected": False,
            "core_std": 0.0,
            "core_nonflat_frac": 0.0,
            "dct8_ratio": 1.0,
        }

    arr = np.asarray(rgb)
    need(arr.ndim == 3 and arr.shape[2] == 3, f"Expected (H, W, 3) RGB image, got {arr.shape}.")
    arr_u8 = arr if arr.dtype == np.uint8 else np.clip(np.rint(arr.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    arr_f = arr_u8.astype(np.float64)
    h, w = arr_f.shape[:2]
    p_mean = 0.5 * (px + py)

    y_ch = 0.299 * arr_f[..., 0] + 0.587 * arr_f[..., 1] + 0.114 * arr_f[..., 2]
    dct8_used = abs(p_mean - 8.0) > 1.0
    dct8_ratio = 1.0
    if dct8_used and h >= 24 and w >= 24:
        dy = np.abs(np.diff(y_ch, axis=0)).mean(axis=1)
        dx = np.abs(np.diff(y_ch, axis=1)).mean(axis=0)
        idx_y8 = np.arange(7, h - 1, 8)
        idx_x8 = np.arange(7, w - 1, 8)
        mask_y = np.ones(h - 1, dtype=bool)
        mask_y[idx_y8] = False
        mask_x = np.ones(w - 1, dtype=bool)
        mask_x[idx_x8] = False
        ry = float(dy[idx_y8].mean() / max(float(dy[mask_y].mean()), 0.5))
        rx = float(dx[idx_x8].mean() / max(float(dx[mask_x].mean()), 0.5))
        dct8_ratio = 0.5 * (ry + rx)

    y_starts, y_lens = _cell_partition_arrays(h, py, phi_y)
    x_starts, x_lens = _cell_partition_arrays(w, px, phi_x)

    def _eroded_keep(length: int, starts, lens):
        keep = np.ones(length, dtype=bool)
        for j in range(starts.size):
            ln = int(lens[j])
            if ln >= 4:
                s0 = int(starts[j])
                keep[s0] = False
                keep[s0 + ln - 1] = False
        return keep

    y_keep = _eroded_keep(h, y_starts, y_lens)
    x_keep = _eroded_keep(w, x_starts, x_lens)
    y_cell = np.repeat(np.arange(y_starts.size, dtype=np.intp), y_lens)[y_keep]
    x_cell = np.repeat(np.arange(x_starts.size, dtype=np.intp), x_lens)[x_keep]
    if y_cell.size == 0 or x_cell.size == 0:
        return {
            "jpeg_detected": False,
            "core_std": 0.0,
            "core_nonflat_frac": 0.0,
            "dct8_ratio": round(float(dct8_ratio), 4),
        }

    _, y_grp_starts, y_grp_counts = np.unique(y_cell, return_index=True, return_counts=True)
    _, x_grp_starts, x_grp_counts = np.unique(x_cell, return_index=True, return_counts=True)
    counts_2d = (y_grp_counts[:, None] * x_grp_counts[None, :]).astype(np.float64)
    valid_cells = counts_2d >= 2.0
    if not np.any(valid_cells):
        return {
            "jpeg_detected": False,
            "core_std": 0.0,
            "core_nonflat_frac": 0.0,
            "dct8_ratio": round(float(dct8_ratio), 4),
        }

    sub_idx = np.ix_(y_keep, x_keep)

    def _cell_std(chan):
        sub = chan[sub_idx]
        s1 = np.add.reduceat(np.add.reduceat(sub, y_grp_starts, axis=0), x_grp_starts, axis=1)
        s2 = np.add.reduceat(np.add.reduceat(sub * sub, y_grp_starts, axis=0), x_grp_starts, axis=1)
        mu = s1 / np.maximum(counts_2d, 1.0)
        var = np.maximum(0.0, (s2 / np.maximum(counts_2d, 1.0)) - mu * mu)
        return np.sqrt(var)

    cell_std = (_cell_std(arr_f[..., 0]) + _cell_std(arr_f[..., 1]) + _cell_std(arr_f[..., 2])) / 3.0
    vals_std = cell_std[valid_cells]
    core_std = float(vals_std.mean())
    core_nonflat_frac = float(np.mean(vals_std > 0.25))

    primary_hit = core_std >= _JPEG_CORE_STD_THRESH and core_nonflat_frac >= _JPEG_CORE_NONFLAT_FRAC_THRESH
    corroborated_hit = (
        dct8_used
        and dct8_ratio >= _JPEG_DCT8_RATIO_THRESH
        and core_std >= _JPEG_CORE_STD_DCT_CORROBORATE_THRESH
    )
    return {
        "jpeg_detected": bool(primary_hit or corroborated_hit),
        "core_std": round(core_std, 4),
        "core_nonflat_frac": round(core_nonflat_frac, 4),
        "dct8_ratio": round(float(dct8_ratio), 4),
    }


def compute_adaptive_pixelation_sigma(period_px: float, *, jpeg_detected: bool = False) -> float:
    """Return promoted period-adaptive DDNM sigma (v2g_f090_m080_c080_bilat_uf)."""
    p = float(period_px)
    need(math.isfinite(p) and p >= 0.0, f"period_px must be finite and >= 0, got {period_px}.")
    if p <= 5.0:
        sig = float(PIXELATION_PROMOTED_CONFIG["sigma_fine_le_5"])
    elif p <= 9.0:
        sig = float(PIXELATION_PROMOTED_CONFIG["sigma_medium_5_to_9"])
    else:
        sig = float(PIXELATION_PROMOTED_CONFIG["sigma_coarse_gt_9"])
    if jpeg_detected:
        sig *= float(PIXELATION_PROMOTED_CONFIG["sigma_jpeg_mult"])
    return round(float(sig), 6)


def _bspline_cell_centroid_u8(arr_u8, px: float, py: float, phi_x: float, phi_y: float):
    """Exact phase-aligned inner-core cell-centroid C^2 Cubic B-spline resampling."""
    import numpy as np
    from scipy.ndimage import map_coordinates, spline_filter

    h, w = arr_u8.shape[:2]
    y0, ny = _grid_cell_edges(h, py, phi_y)
    x0, nx = _grid_cell_edges(w, px, phi_x)
    arr_f = arr_u8.astype(np.float64)
    coarse = np.empty((ny, nx, 3), dtype=np.float64)
    for j in range(ny):
        ylo_f = y0 + j * py
        yhi_f = y0 + (j + 1) * py
        ylo = max(0, int(round(ylo_f)))
        yhi = min(h, int(round(yhi_f)))
        if yhi <= ylo:
            ylo = max(0, min(h - 1, int(math.floor(0.5 * (ylo_f + yhi_f)))))
            yhi = ylo + 1
        yspan = yhi - ylo
        ymarg = min(1, max(0, (yspan - 1) // 4)) if yspan >= 4 else 0
        ys_lo, ys_hi = (ylo + ymarg, yhi - ymarg) if (yhi - ylo) > 2 * ymarg else (ylo, yhi)
        if ys_hi <= ys_lo:
            ys_lo, ys_hi = ylo, yhi

        for i in range(nx):
            xlo_f = x0 + i * px
            xhi_f = x0 + (i + 1) * px
            xlo = max(0, int(round(xlo_f)))
            xhi = min(w, int(round(xhi_f)))
            if xhi <= xlo:
                xlo = max(0, min(w - 1, int(math.floor(0.5 * (xlo_f + xhi_f)))))
                xhi = xlo + 1
            xspan = xhi - xlo
            xmarg = min(1, max(0, (xspan - 1) // 4)) if xspan >= 4 else 0
            xs_lo, xs_hi = (xlo + xmarg, xhi - xmarg) if (xhi - xlo) > 2 * xmarg else (xlo, xhi)
            if xs_hi <= xs_lo:
                xs_lo, xs_hi = xlo, xhi

            patch = arr_f[ys_lo:ys_hi, xs_lo:xs_hi].reshape(-1, 3)
            if patch.shape[0] >= 10:
                s = np.sort(patch, axis=0)
                trim = max(1, patch.shape[0] // 10)
                coarse[j, i] = s[trim:-trim].mean(axis=0)
            else:
                coarse[j, i] = patch.mean(axis=0)

    row_coords = (np.arange(h, dtype=np.float64) + 0.5 - y0) / py - 0.5
    col_coords = (np.arange(w, dtype=np.float64) + 0.5 - x0) / px - 0.5
    grid_y, grid_x = np.meshgrid(row_coords, col_coords, indexing="ij")
    out = np.empty((h, w, 3), dtype=np.float64)
    for c in range(3):
        coeffs = spline_filter(coarse[:, :, c], order=3, mode="nearest")
        out[:, :, c] = map_coordinates(coeffs, [grid_y, grid_x], order=3, prefilter=False, mode="nearest")
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def prepare_pixelation_bspline(
    canvas_u8,
    *,
    pixelation_detected: bool,
    clean_control: bool = False,
    grid_params=None,
    jpeg_detected: bool | None = None,
):
    """Apply promoted C^2 Cubic B-spline pre-conditioner (with blind JPEG blend_50 or fallback)."""
    import numpy as np

    arr = np.asarray(canvas_u8)
    need(isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8,
         "Expected (H, W, 3) uint8 RGB image.")
    if clean_control:
        return arr.copy(), {"prefilter": "clean_noop", "jpeg_detected": False, "high_confidence": False}
    if not pixelation_detected:
        return arr.copy(), {"prefilter": "none", "jpeg_detected": False, "high_confidence": False}

    gp = estimate_pixelation_grid(arr) if grid_params is None else grid_params
    px, py, phi_x, phi_y, high_conf = _extract_grid_params(gp)

    if high_conf and px >= 2.5 and py >= 2.5:
        if jpeg_detected is None:
            is_jpeg = bool(detect_pixelation_jpeg_blockiness(arr, gp)["jpeg_detected"])
        else:
            is_jpeg = bool(jpeg_detected)
        bs_u8 = _bspline_cell_centroid_u8(arr, px, py, phi_x, phi_y)
        if not is_jpeg:
            return bs_u8, {
                "prefilter": "bspline_c2",
                "jpeg_detected": False,
                "high_confidence": True,
                "period_eff": round(0.5 * (px + py), 4),
            }
        from scipy.ndimage import gaussian_filter

        p_est = 0.5 * (px + py)
        sigma_g = float(np.clip(PIXELATION_PROMOTED_CONFIG["jpeg_prefilter_gauss_ratio"] * p_est, 1.0, 6.0))
        gauss_f = gaussian_filter(arr.astype(np.float32), sigma=(sigma_g, sigma_g, 0.0), mode="nearest")
        blended = 0.5 * bs_u8.astype(np.float32) + 0.5 * gauss_f
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8), {
            "prefilter": "bspline_jpeg_blend50",
            "jpeg_detected": True,
            "high_confidence": True,
            "period_eff": round(p_est, 4),
            "sigma_g": round(sigma_g, 4),
        }

    from scipy.ndimage import gaussian_filter

    p_est = 0.5 * (px + py) if (px > 0.0 and py > 0.0) else float((gp or {}).get("period_eff") or (gp or {}).get("period_mean") or 4.0)
    if p_est < 2.5:
        p_est = 4.0
    sigma = float(np.clip(0.45 * p_est, 1.1, 7.2))
    blurred = gaussian_filter(arr.astype(np.float32), sigma=(sigma, sigma, 0.0))
    return np.clip(np.rint(blurred), 0, 255).astype(np.uint8), {
        "prefilter": "gaussian_fallback",
        "jpeg_detected": False,
        "high_confidence": False,
        "sigma": round(sigma, 4),
    }


def apply_adaptive_ddnm_projection(
    x_cf_f32,
    obs_u8,
    grid_params,
    *,
    sigma: float | None = None,
    jpeg_detected: bool = False,
    bilateral_guard: bool = True,
):
    """Apply promoted adaptive DDNM projection (v2g_f090_m080_c080_bilat_uf) in float32 [0, 1]."""
    import numpy as np

    x_f = np.asarray(x_cf_f32, dtype=np.float32)
    need(x_f.ndim == 3 and x_f.shape[2] == 3 and bool(np.isfinite(x_f).all()),
         "Expected finite (H, W, 3) float32 restoration array.")
    need(0.0 <= float(x_f.min()) <= float(x_f.max()) <= 1.0, "Restoration values must be in [0.0, 1.0].")

    if sigma is not None:
        sigma_val = float(sigma)
        need(math.isfinite(sigma_val) and 0.0 <= sigma_val <= 1.5, f"Invalid sigma={sigma}.")
    else:
        sigma_val = None

    px, py, _, _, high_conf = _extract_grid_params(grid_params)
    if grid_params is None or not high_conf or px < 1.5 or py < 1.5:
        return x_f.copy(), 0.0

    p_mean = 0.5 * (px + py)
    sigma_used = (
        compute_adaptive_pixelation_sigma(p_mean, jpeg_detected=jpeg_detected)
        if sigma_val is None
        else sigma_val
    )
    need(math.isfinite(sigma_used) and 0.0 <= sigma_used <= 1.5, f"Invalid sigma={sigma_used}.")
    if sigma_used == 0.0:
        return x_f.copy(), 0.0

    y_arr = np.asarray(obs_u8)
    y_f = y_arr.astype(np.float32) / np.float32(255.0) if y_arr.dtype == np.uint8 else y_arr.astype(np.float32, copy=False)
    need(y_f.shape == x_f.shape and bool(np.isfinite(y_f).all()), "Shape mismatch or non-finite obs_u8.")

    from scipy.ndimage import gaussian_filter

    ax = _cell_average_project_fast(x_f, grid_params)
    ay = _cell_average_project_fast(y_f, grid_params)
    r = (ax - ay).astype(np.float32, copy=False)

    sigma_bp = float(np.clip(0.32 * p_mean, 0.75, 5.5))
    u_proj = gaussian_filter(r, sigma=(sigma_bp, sigma_bp, 0.0), mode="nearest").astype(np.float32)
    au = _cell_average_project_fast(u_proj, grid_params)
    num = float(np.sum(r.astype(np.float64) * au.astype(np.float64)))
    den = float(np.sum(au.astype(np.float64) ** 2))
    c_gain = float(np.clip(num / max(den, 1e-12), 0.0, 1.5))

    x_hat = np.clip(x_f - np.float32(sigma_used * c_gain) * u_proj, 0.0, 1.0).astype(np.float32)
    if bilateral_guard and p_mean >= float(PIXELATION_PROMOTED_CONFIG["bilateral_min_period"]):
        import cv2

        sigma_space = float(max(3.0, PIXELATION_PROMOTED_CONFIG["bilateral_sigma_space_ratio"] * p_mean))
        x_hat = np.clip(
            cv2.bilateralFilter(
                x_hat,
                d=int(PIXELATION_PROMOTED_CONFIG["bilateral_diameter"]),
                sigmaColor=float(PIXELATION_PROMOTED_CONFIG["bilateral_sigma_color"]),
                sigmaSpace=sigma_space,
            ),
            0.0,
            1.0,
        ).astype(np.float32)

    need(bool(np.isfinite(x_hat).all()) and 0.0 <= float(x_hat.min()) <= float(x_hat.max()) <= 1.0,
         "Non-finite or out-of-range output produced by apply_adaptive_ddnm_projection.")
    return x_hat, float(sigma_used)
