"""Frozen local covering proposals; a proposal is never a reviewed removal mask.

The segmenter is extracted, without learning, from the project's retained epoch2
checkpoint. Its generator is not included. No Torch or model is loaded on import.
"""
from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

import numpy as np

from .managed_paths import data_path

ROOT = Path(__file__).resolve().parents[1]
DETECTOR_PATH = data_path(ROOT, 'models', 'completion') / 'covering_detector_segmenter_v1.pth'
DETECTOR_BYTES = 6369779
DETECTOR_SHA256 = '8c522e6abfac29502dac091c534b1dd51115367174da72c381accd4cfadb8f28'
DETECTOR_STATE = '5e9452c03df42f24e9ec5994c7c43ed0d2826c7d7095a273ca931764890648c3'
PARENT_SHA256 = '5e9452c03df42f24e9ec5994c7c43ed0d2826c7d7095a273ca931764890648c3'
THRESHOLD = 0.5
PROPOSAL_MARGIN = 3
_IN_PROCESS_LOCK = None
_IN_PROCESS_CACHE: dict[str, object] = {}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def provenance():
    return {
        'backend': 'project-v2-resunet-covering-segmenter',
        'weights_sha256': DETECTOR_SHA256, 'weights_bytes': DETECTOR_BYTES,
        'source_checkpoint_sha256': PARENT_SHA256,
        'logical_state_sha256': DETECTOR_STATE,
        'source_epoch': 40, 'source_width': 24, 'input_size': [256, 256],
        'tensor_count': 158, 'device': 'cpu', 'precision': 'float32',
        'threshold': THRESHOLD, 'proposal_margin_pixels_at_256': PROPOSAL_MARGIN,
        'proposal_margin_policy': 'Fixed 3-pixel square dilation, clipped to observed support; editable before confirmation.',
        'automatic_covering_quality_qualified': False,
        'assisted_quality_qualified': False,
        'mask_review_required': True, 'automatic_confirmation': False,
        'covering_type_classification': False,
        'training_optimizer_VM_calls': 0,
        'warning': 'Development proposal only. It can miss coverings or mark clear glasses, hair or visible features. Review, paint and erase before completion.',
    }


def build_segmenter(torch):
    """Exact GatedBlock/GatedUNet segmenter operations from completion.py.

    Only namespace/ownership changed. No completion generator is constructed.
    """
    nn = torch.nn
    F = torch.nn.functional

    class GatedBlock(nn.Module):
        def __init__(self, inputs, outputs, stride=1):
            super().__init__()
            self.features = nn.Conv2d(inputs,outputs,3,stride,1)
            self.gate = nn.Conv2d(inputs,outputs,3,stride,1)
            self.norm = nn.GroupNorm(4,outputs)

        def forward(self,x):
            return F.silu(self.norm(self.features(x)))*torch.sigmoid(self.gate(x))

    class GatedUNet(nn.Module):
        def __init__(self, inputs, outputs, width):
            super().__init__()
            self.enc1 = GatedBlock(inputs,width)
            self.enc2 = GatedBlock(width,width*2,2)
            self.enc3 = GatedBlock(width*2,width*4,2)
            self.middle = nn.Sequential(GatedBlock(width*4,width*4,2),GatedBlock(width*4,width*4))
            self.dec3 = GatedBlock(width*8,width*2)
            self.dec2 = GatedBlock(width*4,width)
            self.dec1 = GatedBlock(width*2,width)
            self.head = nn.Conv2d(width,outputs,1)

        def forward(self,x):
            a = self.enc1(x)
            b = self.enc2(a)
            c = self.enc3(b)
            def up(t,skip):
                return torch.cat((F.interpolate(t,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip),1)
            z = self.dec3(up(self.middle(c),c))
            z = self.dec2(up(z,b))
            return self.head(self.dec1(up(z,a)))

    return GatedUNet(3, 1, 24)


def build_segmenter_v2(torch, width: int = 24):
    """Multi-scale ResUNetV2 with ASPP context (pure torch.nn, no external deps)."""
    nn = torch.nn
    F = torch.nn.functional

    class ResBlockV2(nn.Module):
        def __init__(self, c_in, c_out, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(c_out)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(c_out)
            if stride != 1 or c_in != c_out:
                self.skip = nn.Sequential(
                    nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                    nn.BatchNorm2d(c_out),
                )
            else:
                self.skip = nn.Identity()

        def forward(self, x):
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            h = self.bn2(self.conv2(h))
            return F.silu(h + self.skip(x), inplace=True)

    class ResUNetV2(nn.Module):
        def __init__(self, in_ch=3, out_ch=1, w=24):
            super().__init__()
            self.width = int(w)
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, w, 3, 2, 1, bias=False),
                nn.BatchNorm2d(w),
                nn.SiLU(inplace=True),
            )
            self.enc1 = ResBlockV2(w, w, 1)
            self.enc2 = ResBlockV2(w, w * 2, 2)
            self.enc3 = ResBlockV2(w * 2, w * 4, 2)
            self.enc4 = ResBlockV2(w * 4, w * 8, 2)
            self.aspp1 = nn.Sequential(nn.Conv2d(w * 8, w * 4, 1, bias=False), nn.BatchNorm2d(w * 4), nn.SiLU(inplace=True))
            self.aspp2 = nn.Sequential(nn.Conv2d(w * 8, w * 4, 3, 1, 2, dilation=2, bias=False), nn.BatchNorm2d(w * 4), nn.SiLU(inplace=True))
            self.aspp3 = nn.Sequential(nn.Conv2d(w * 8, w * 4, 3, 1, 4, dilation=4, bias=False), nn.BatchNorm2d(w * 4), nn.SiLU(inplace=True))
            self.mid_proj = nn.Sequential(nn.Conv2d(w * 12, w * 8, 1, bias=False), nn.BatchNorm2d(w * 8), nn.SiLU(inplace=True))
            self.dec3 = ResBlockV2(w * 12, w * 4)
            self.dec2 = ResBlockV2(w * 6, w * 2)
            self.dec1 = ResBlockV2(w * 3, w)
            self.head = nn.Sequential(
                nn.Conv2d(w + in_ch, w, 3, 1, 1, bias=False),
                nn.BatchNorm2d(w),
                nn.SiLU(inplace=True),
                nn.Conv2d(w, out_ch, 1),
            )

        def forward(self, x):
            s1 = self.enc1(self.stem(x))
            s2 = self.enc2(s1)
            s3 = self.enc3(s2)
            s4 = self.enc4(s3)
            m = self.mid_proj(torch.cat([self.aspp1(s4), self.aspp2(s4), self.aspp3(s4)], dim=1))
            d3 = self.dec3(torch.cat([F.interpolate(m, size=s3.shape[-2:], mode='bilinear', align_corners=False), s3], dim=1))
            d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode='bilinear', align_corners=False), s2], dim=1))
            d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1], dim=1))
            up = F.interpolate(d1, size=x.shape[-2:], mode='bilinear', align_corners=False)
            return self.head(torch.cat([up, x], dim=1))

    return ResUNetV2(3, 1, int(width))


def load_segmenter_v2_unpinned(path):
    """Load a portable covering-segmenter-portable-v2 checkpoint for offline evaluation/gating."""
    import torch
    state = torch.load(Path(path), map_location='cpu', weights_only=True)
    need(isinstance(state, dict) and state.get('format') == 'covering-segmenter-portable-v2'
         and state.get('arch') == 'resunet-v2' and state.get('size') == 256,
         'Unexpected v2 detector checkpoint format.')
    params = state['segmenter']
    width = state.get('width')
    need(type(width) is int and 4 <= width <= 128, 'Unexpected v2 detector width.')
    need(isinstance(params, dict) and len(params) > 0
         and all(isinstance(k, str) and isinstance(v, torch.Tensor) and v.device.type == 'cpu'
                 and ((v.dtype == torch.float32) if v.is_floating_point() else (v.dtype == torch.int64))
                 and torch.isfinite(v).all().item() for k, v in params.items()),
         'Expected finite CPU tensors in v2 detector checkpoint.')
    model = build_segmenter_v2(torch, width=width)
    model.load_state_dict(params, strict=True)
    return model.cpu().float().eval().requires_grad_(False)


def predict_probability_from_model(model, rgb256: np.ndarray) -> np.ndarray:
    """Run frozen segmenter on RGB256 uint8 and return finite float32 (256, 256) probabilities in [0, 1]."""
    need(isinstance(rgb256, np.ndarray) and rgb256.dtype == np.uint8 and rgb256.shape == (256, 256, 3),
         'Expected RGB256 uint8 image.')
    import torch
    x = torch.from_numpy(rgb256.astype(np.float32) / np.float32(255.0)).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        logits = model(x)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)
    prob = np.nan_to_num(prob, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(prob, np.float32(0.0), np.float32(1.0))


def logical_state(params):
    h = hashlib.sha256()
    for name, tensor in sorted(params.items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(str(value.dtype).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def load_frozen_detector(path=DETECTOR_PATH):
    """Load only the exact admitted CPU segmenter; no inference occurs here."""
    path = Path(os.path.abspath(path))
    model_root = data_path(ROOT, 'models', 'completion')
    need((path.is_relative_to(ROOT) or path.is_relative_to(model_root)) and path.is_file() and not path.is_symlink(),
         'A local ordinary detector asset is required. Run install.bat.')
    info = path.lstat()
    need(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)
         and not getattr(info, 'st_file_attributes', 0) & 1024,
         'An ordinary detector file is required.')
    for ancestor in path.parents:
        info = ancestor.lstat()
        need(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 1024, 'Linked detector directories are refused.')
        if ancestor == ROOT:
            break
    need(path.stat().st_size == DETECTOR_BYTES and file_sha(path) == DETECTOR_SHA256,
         'Covering detector size/SHA-256 differs. Existing files were preserved.')
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    need(type(state) is dict and state.get('format') in ('covering-segmenter-portable-v1', 'covering-segmenter-portable-v2'),
         'Unexpected detector checkpoint schema.')
    fmt = state['format']
    need(state.get('width') == 24 and state.get('size') == 256 and state.get('source_checkpoint_sha256') == PARENT_SHA256,
         'Detector source/configuration differs.')
    params = state.get('segmenter')
    expected_tensors = 158 if fmt == 'covering-segmenter-portable-v2' else 50
    need(type(params) is dict and len(params) == expected_tensors
         and all(type(k) is str and isinstance(v, torch.Tensor) and v.device.type == 'cpu'
                 and v.dtype == torch.float32 and torch.isfinite(v).all().item() for k, v in params.items()),
         f'Expected {expected_tensors} finite FP32 detector tensors.')
    need(logical_state(params) == DETECTOR_STATE, 'Detector logical state differs.')
    model = build_segmenter_v2(torch, width=24) if fmt == 'covering-segmenter-portable-v2' else build_segmenter(torch)
    model.load_state_dict(params, strict=True)
    model = model.cpu().float().eval().requires_grad_(False)
    need(not model.training and not any(p.requires_grad for p in model.parameters()),
         'The detector must remain frozen for local inference.')
    need(path.stat().st_size == DETECTOR_BYTES and file_sha(path) == DETECTOR_SHA256,
         'Detector asset changed while loading.')
    return model


def predict_in_process_v2(rgb256: np.ndarray, path=DETECTOR_PATH) -> np.ndarray | None:
    """Thread-safe cached in-process v2 covering probability prediction; returns None on any load/runtime failure."""
    global _IN_PROCESS_LOCK
    if _IN_PROCESS_LOCK is None:
        import threading
        _IN_PROCESS_LOCK = threading.Lock()
    key = str(Path(path).resolve())
    with _IN_PROCESS_LOCK:
        model = _IN_PROCESS_CACHE.get(key)
        if model is None and key not in _IN_PROCESS_CACHE:
            try:
                model = load_frozen_detector(path)
            except (OSError, ValueError, RuntimeError):
                model = False
            _IN_PROCESS_CACHE[key] = model
    if not model:
        return None
    try:
        return predict_probability_from_model(model, rgb256)
    except (ValueError, RuntimeError):
        return None


def proposal_from_probability(probability, observed):
    """Pure saved-probability processing; always leaves padding unselected.

    Return raw/proposed masks as uint8 0/255, plus a non-approval receipt. A 3px
    margin is offered for review; completion never adds this margin a second time.
    """
    need(isinstance(probability, np.ndarray) and probability.shape == (256, 256)
         and probability.dtype == np.float32 and np.isfinite(probability).all()
         and probability.min() >= 0 and probability.max() <= 1,
         'Expected finite FP32 256x256 detector probabilities in [0,1].')
    need(isinstance(observed, np.ndarray) and observed.shape == (256, 256)
         and observed.dtype == np.bool_ and observed.any(),
         'Expected nonempty boolean 256x256 observed support.')
    thresholded = probability >= np.float32(THRESHOLD)
    raw = thresholded & observed
    padded = np.pad(raw, PROPOSAL_MARGIN, mode='constant', constant_values=False)
    dilated = np.zeros_like(raw)
    for dy in range(2 * PROPOSAL_MARGIN + 1):
        for dx in range(2 * PROPOSAL_MARGIN + 1):
            dilated |= padded[dy:dy + 256, dx:dx + 256]
    proposed = dilated & observed
    metadata = {
        **provenance(), 'raw_mask_pixels': int(raw.sum()),
        'proposed_mask_pixels': int(proposed.sum()),
        'proposed_margin_pixels_added': int((proposed & ~raw).sum()),
        'threshold_positive_padding_pixels_discarded': int((thresholded & ~observed).sum()),
        'observed_pixels': int(observed.sum()), 'proposal_empty': not bool(proposed.any()),
        'empty_proposal_does_not_prove_uncovered': True,
        'padding_selected': False, 'mask_reviewed': False,
    }
    return (raw.astype(np.uint8) * 255, proposed.astype(np.uint8) * 255, metadata)
