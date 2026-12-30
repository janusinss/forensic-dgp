"""Additive reviewed completion. The existing restoration endpoint is unchanged.

The passive receipt middleware observes successful restoration responses without
changing their bytes. Completion accepts only one of those exact canvases. It
never calls restoration, changes its model, or restores an R2-generated result.
"""
from __future__ import annotations

from collections import OrderedDict
import base64
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid

import numpy as np
from PIL import Image
import psutil
from fastapi import File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from .completion_process_guard import OwnedWorker
from .setup_models import ROOT
from .managed_paths import data_path

STORE = data_path(ROOT, 'scratch', 'completion_requests')
MAX_PNG = 1024**2
MAX_RECEIPT = 128 * 1024**2
MAX_ADMISSIONS = 200
MAX_ADMISSIONS_DISK_BYTES = 512 * 1024**2
REGISTRY_LOCK = threading.RLock()
ADMISSIONS = OrderedDict()
SESSIONS = {}
STATE = {'uncertain': False, 'active_worker': False, 'detector_calls': 0, 'completion_calls': 0}
HEX = re.compile(r'^[0-9a-f]{32}$')


def _locate_small_face_box(rgb: np.ndarray) -> list[int] | None:
    """Locate primary face box [x, y, w, h] via SCRFD/YuNet with bounded exception fallback."""
    if not (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (256, 256, 3)):
        return None
    from .completion_runtime import _onnx_catch_errors

    try:
        import cv2
        from .capture_worker import scan_face_records

        records = scan_face_records(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    except _onnx_catch_errors() as exc:
        logging.getLogger(__name__).warning('_locate_small_face_box fallback (%s): %s', type(exc).__name__, exc)
        return None
    if not records:
        return None
    best_box = None
    best_rank = -1.0
    for rec in records:
        if not isinstance(rec, dict):
            continue
        box = rec.get('box')
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            continue
        try:
            bx, by, bw, bh = (int(round(float(v))) for v in box)
            score = float(rec.get('score', 0.5))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score) or bw < 12 or bh < 12 or score < 0.45:
            continue
        bx = max(0, min(255, bx))
        by = max(0, min(255, by))
        bw = max(1, min(256 - bx, bw))
        bh = max(1, min(256 - by, bh))
        rank = score * math.sqrt(float(bw * bh))
        if rank > best_rank:
            best_rank = rank
            best_box = [bx, by, bw, bh]
    return best_box


def _compute_framing_parity(
    detect_rgb: np.ndarray,
    observed: np.ndarray,
    face_roi_bool: np.ndarray,
    face_roi_source: str,
    bounds: list[int],
) -> dict:
    """Compute Step 1 framing parity metrics and optional crop-shim face box for uncropped scenes."""
    obs_pixels = max(1, int(observed.sum()))
    obs_h = max(1, int(bounds[3]) - int(bounds[1]))
    roi_pixels = int(face_roi_bool.sum())
    face_roi_fraction = float(roi_pixels) / float(obs_pixels)
    roi_box = None
    if roi_pixels > 0:
        ys_r, xs_r = np.nonzero(face_roi_bool)
        rx0, ry0 = int(xs_r.min()), int(ys_r.min())
        rx1, ry1 = int(xs_r.max()) + 1, int(ys_r.max()) + 1
        roi_box = [rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0)]
        face_box_height_ratio = float(ry1 - ry0) / float(obs_h)
    else:
        face_box_height_ratio = 0.0

    shim_box = None
    if face_roi_source == 'static_ellipse' or face_roi_fraction < 0.08:
        det_box = _locate_small_face_box(detect_rgb)
        if det_box is not None:
            det_area_frac = float(det_box[2] * det_box[3]) / float(obs_pixels)
            det_h_ratio = float(det_box[3]) / float(obs_h)
            if face_roi_source == 'static_ellipse' and det_area_frac < 0.08:
                face_roi_fraction = det_area_frac
                face_box_height_ratio = det_h_ratio
                shim_box = det_box
            elif face_roi_fraction < 0.08:
                face_box_height_ratio = det_h_ratio
                shim_box = det_box
        elif face_roi_fraction < 0.08 and face_roi_source != 'static_ellipse' and roi_box is not None:
            if roi_box[2] >= 12 and roi_box[3] >= 12:
                shim_box = roi_box

    uncropped = face_roi_fraction < 0.08
    return {
        'status': 'uncropped_warning' if uncropped else 'ok',
        'face_roi_fraction': round(float(face_roi_fraction), 4),
        'face_box_height_ratio': round(float(face_box_height_ratio), 4),
        'recommended_action': (
            'Crop tighter around the face in Step 1 for higher segmentation and completion clarity.'
            if uncropped
            else None
        ),
        'crop_shim_box': shim_box if uncropped else None,
    }


def _crop_shim_rect_from_box(face_box: list[int] | None) -> tuple[int, int, int, int] | None:
    """Build a padded square crop rect [x0, y0, x1, y1] around a small face box for propose() shim."""
    if not (isinstance(face_box, (list, tuple)) and len(face_box) == 4):
        return None
    bx, by, bw, bh = (int(v) for v in face_box)
    if bw < 12 or bh < 12:
        return None
    cx = float(bx) + 0.5 * float(bw)
    cy = float(by) + 0.45 * float(bh)
    side = max(int(round(max(bw, bh) * 2.2)), 48)
    side = min(side, 256)
    if side >= 224:
        return None
    x0 = max(0, min(256 - side, int(round(cx - 0.5 * float(side)))))
    y0 = max(0, min(256 - side, int(round(cy - 0.5 * float(side)))))
    return (x0, y0, x0 + side, y0 + side)


def _connected_exterior_matte_mask(
    iso_rgb: np.ndarray,
    final_rgb: np.ndarray,
    mask_u8: np.ndarray,
    observed_bool: np.ndarray,
    *,
    drift_tol: int = 8,
) -> np.ndarray:
    """Detect #808080 matte halo drift (|pixel - 128| <= drift_tol) strictly on connected exterior border."""
    import cv2

    iso_is_128 = (
        (iso_rgb[..., 0] == 128)
        & (iso_rgb[..., 1] == 128)
        & (iso_rgb[..., 2] == 128)
    )
    iso_near_128 = np.abs(iso_rgb.astype(np.int16) - np.int16(128)).max(axis=2) <= int(drift_tol)
    final_near_128 = np.abs(final_rgb.astype(np.int16) - np.int16(128)).max(axis=2) <= int(drift_tol)

    obs_u8 = observed_bool.astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    obs_eroded = cv2.erode(obs_u8, k3, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    ext_seed = observed_bool & (~obs_eroded)
    if not ext_seed.any():
        ext_seed = np.zeros((256, 256), dtype=bool)
        ext_seed[0, :] = True
        ext_seed[-1, :] = True
        ext_seed[:, 0] = True
        ext_seed[:, -1] = True

    # Connected exterior #808080 (+/- drift_tol) matte component of the isolated input.
    _, lbl_iso = cv2.connectedComponents(iso_near_128.astype(np.uint8), connectivity=4)
    seed_iso_labels = set(np.unique(lbl_iso[ext_seed & iso_near_128]).tolist()) - {0}
    ext_iso_matte = (
        np.isin(lbl_iso, list(seed_iso_labels))
        if seed_iso_labels
        else np.zeros((256, 256), dtype=bool)
    )

    # Allow 1-px exterior collar inside mask where final drifted within |pixel - 128| <= drift_tol,
    # still strictly requiring 4-connected path back to the exterior observed border (never interior skin!).
    ext_iso_dil = cv2.dilate(ext_iso_matte.astype(np.uint8), k3) > 0
    ext_cand = (
        (ext_iso_matte & (mask_u8 == 0))
        | (ext_iso_matte & (mask_u8 != 0) & final_near_128)
        | (ext_iso_dil & (mask_u8 != 0) & final_near_128)
    )
    _, lbl_cand = cv2.connectedComponents(ext_cand.astype(np.uint8), connectivity=4)
    seed_cand_labels = set(np.unique(lbl_cand[ext_seed & ext_cand]).tolist()) - {0}
    ext_clean = (
        np.isin(lbl_cand, list(seed_cand_labels))
        if seed_cand_labels
        else np.zeros((256, 256), dtype=bool)
    )
    # Preserve exact neutral_bg on any exact (128,128,128) exterior pixels outside mask.
    return ext_clean | (iso_is_128 & ext_iso_matte & (mask_u8 == 0))


def _finite_pct(value, default: float = 0.0) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return default


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def metadata_key(value):
    """Exact JSON numeric meaning across browser1 and Python1.0 serialization.

    No tolerance or rounding: only an exactly integral finite float becomes an
    integer. Saved restoration JSON and scientific/model values are untouched.
    """
    def normalized(item):
        if type(item) is float and item.is_integer():
            return int(item)
        if type(item) is dict:
            return {key: normalized(value) for key,value in item.items()}
        if type(item) is list:
            return [normalized(value) for value in item]
        return item
    return sha(canonical(normalized(value)))


def save(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(raw)


def png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format='PNG')
    return stream.getvalue()


def read_png(raw, mode):
    need(0 < len(raw) <= MAX_PNG, 'Use a PNG smaller than 1 MiB.')
    try:
        with Image.open(io.BytesIO(raw)) as image:
            need(image.format == 'PNG' and image.size == (256, 256) and image.mode == mode,
                 'Use an exact RGB256 image or opaque black-and-white L256 mask.')
            array = np.array(image)
    except (OSError, SyntaxError) as exc:
        raise ValueError('Cannot read this PNG.') from exc
    if mode == 'L':
        need(np.isin(array, (0, 255)).all(), 'Removal masks must contain only black and white.')
    return array


def from_url(value, prefix, maximum):
    need(isinstance(value, str) and value.startswith(prefix) and len(value) <= maximum * 4 // 3 + 128,
         'The restoration response contains an invalid artifact.')
    try:
        raw = base64.b64decode(value[len(prefix):], validate=True)
    except ValueError as exc:
        raise ValueError('Invalid restoration artifact encoding.') from exc
    need(0 < len(raw) <= maximum, 'Restoration artifact exceeds bounds.')
    return raw


def _require_ordinary_path(entry: Path, *, directory: bool) -> None:
    """Reject symlinks, NTFS junctions/reparse points, and unexpected file types."""
    try:
        info = os.lstat(entry)
    except OSError as exc:
        raise ValueError('Retained admission evidence is inaccessible.') from exc
    if stat.S_ISLNK(info.st_mode) or (getattr(info, 'st_file_attributes', 0) & 0x400):
        raise ValueError('Symlinks and reparse points are not permitted in completion storage.')
    is_expected = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not is_expected:
        raise ValueError('Retained admission evidence has an unexpected file type.')


def _admission_referenced_by_session(admission_key: str) -> bool:
    for rec in SESSIONS.values():
        if rec.get('admission_key') == admission_key:
            return True
        rest = rec.get('restoration')
        if isinstance(rest, dict):
            try:
                if metadata_key(rest) == admission_key:
                    return True
            except (TypeError, ValueError):
                pass
    return False


def _cleanup_admission_dir(evicted_key: str, evicted_entry: dict) -> None:
    if _admission_referenced_by_session(evicted_key):
        return
    evicted_path = evicted_entry.get('path')
    if not isinstance(evicted_path, Path) or not os.path.lexists(evicted_path):
        return
    try:
        admissions_root = Path(os.path.abspath(STORE / 'admissions'))
        target = Path(os.path.abspath(evicted_path))
        if target.parent != admissions_root:
            return
        _require_ordinary_path(target, directory=True)
        shutil.rmtree(target, ignore_errors=True)
    except (OSError, ValueError):
        pass


def _verify_or_write_admission_files(path: Path, files: dict[str, bytes], full_bg_raw: bytes | None) -> str | None:
    """Persist verified admission files; on existing directory, fail closed on symlinks or byte mismatch."""
    admissions_root = STORE / 'admissions'
    if os.path.lexists(admissions_root):
        _require_ordinary_path(admissions_root, directory=True)
    if os.path.lexists(path):
        _require_ordinary_path(path, directory=True)
        for existing_entry in path.iterdir():
            _require_ordinary_path(existing_entry, directory=False)
        for name, value in files.items():
            target = path / name
            if os.path.lexists(target):
                _require_ordinary_path(target, directory=False)
                need(sha(target.read_bytes()) == sha(value),
                     'Retained admission evidence differs from current output.')
            else:
                save(target, value)
        context_pin = None
        if full_bg_raw is not None:
            ctx_target = path / 'restoration-full-bg.png'
            if os.path.lexists(ctx_target):
                _require_ordinary_path(ctx_target, directory=False)
                need(sha(ctx_target.read_bytes()) == sha(full_bg_raw),
                     'Retained admission evidence differs from current output.')
            else:
                save(ctx_target, full_bg_raw)
            context_pin = sha(full_bg_raw)
        return context_pin
    path.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        save(path / name, value)
    context_pin = None
    if full_bg_raw is not None:
        save(path / 'restoration-full-bg.png', full_bg_raw)
        context_pin = sha(full_bg_raw)
    return context_pin


def admit_restoration_result(result, *, uploaded_original_bytes=None):
    """Record actual successful server output (from /restore or FIFO queue), not a client label."""
    metadata = result['metadata']
    need(metadata['model'] == 'v3' and metadata['selection'] == 'preconditioned_v34_codeformer',
         'Unexpected restoration model.')
    key = metadata_key(metadata)
    images = {name: from_url(result[field], 'data:image/png;base64,', MAX_PNG)
              for name, field in [('original-256.png', 'original_input'),
                                  ('selected-input-256.png', 'prepared_input'),
                                  ('restoration-result.png', 'result')]}
    for value in images.values():
        read_png(value, 'RGB')
    need(sha(images['restoration-result.png']) == metadata['result_file_sha256'],
         'Restoration result fingerprint differs.')
    files = {**images, 'restoration.json': canonical(metadata)}
    if 'bundle' in result and isinstance(result['bundle'], str) and result['bundle']:
        files['restoration-evidence.zip'] = from_url(result['bundle'], 'data:application/zip;base64,', 64 * 1024**2)
    full_bg_raw = None
    if isinstance(result.get('full_background_result'), str) and result['full_background_result']:
        full_bg_raw = from_url(result['full_background_result'], 'data:image/png;base64,', MAX_PNG)
        read_png(full_bg_raw, 'RGB')
    if isinstance(uploaded_original_bytes, (bytes, bytearray)) and len(uploaded_original_bytes) > 0:
        orig_b = bytes(uploaded_original_bytes)
        need(sha(orig_b) == metadata['uploaded_bytes_sha256'], 'Queued original fingerprint differs.')
        files['uploaded-original.bin'] = orig_b
    incoming_bytes = sum(len(v) for v in files.values()) + (len(full_bg_raw) if full_bg_raw is not None else 0)
    with REGISTRY_LOCK:
        if key in ADMISSIONS:
            existing = ADMISSIONS[key]
            ctx_pin = _verify_or_write_admission_files(existing['path'], files, full_bg_raw)
            existing['pins'].update({name: sha(raw) for name, raw in files.items()})
            if ctx_pin is not None:
                existing['context_pin'] = ctx_pin
            existing['disk_bytes'] = max(int(existing.get('disk_bytes', 0)), incoming_bytes)
            ADMISSIONS.move_to_end(key)
            return key
        total_disk = sum(int(entry.get('disk_bytes', 0)) for entry in ADMISSIONS.values())
        while ADMISSIONS and (len(ADMISSIONS) >= MAX_ADMISSIONS or total_disk + incoming_bytes > MAX_ADMISSIONS_DISK_BYTES):
            old_key, old_entry = ADMISSIONS.popitem(last=False)
            total_disk -= int(old_entry.get('disk_bytes', 0))
            _cleanup_admission_dir(old_key, old_entry)
        path = STORE / 'admissions' / key
        context_pin = _verify_or_write_admission_files(path, files, full_bg_raw)
        ADMISSIONS[key] = {'path': path, 'metadata': metadata,
                           'pins': {name: sha(raw) for name, raw in files.items()},
                           'context_pin': context_pin,
                           'disk_bytes': incoming_bytes}
        return key


def admit_restoration(body):
    """Record actual successful HTTP /restore output, not a client-asserted model label."""
    result = json.loads(body)
    admit_restoration_result(result)


class RestorationReceiptMiddleware:
    """Pass every ASGI message through unchanged; retain successful output only."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('path') != '/face/restoration/restore' or scope.get('method') != 'POST':
            return await self.app(scope, receive, send)
        parts, count, status = [], 0, None

        async def observe(message):
            nonlocal count, status
            if message['type'] == 'http.response.start':
                status = message['status']
            elif message['type'] == 'http.response.body' and status == 200:
                raw = message.get('body', b'')
                count += len(raw)
                if count <= MAX_RECEIPT:
                    parts.append(raw)
                else:
                    parts.clear()
                if not message.get('more_body', False) and count <= MAX_RECEIPT:
                    try:
                        admit_restoration(b''.join(parts))
                    except Exception as exc:
                        # Restoration still succeeds exactly. Completion reports its
                        # independent receipt error rather than mutating that result.
                        STATE['admission_error'] = str(exc)[:1000]
                        try:
                            STORE.mkdir(parents=True, exist_ok=True)
                            (STORE / 'admission-error.json').write_bytes(canonical({'error': str(exc)[:1000]}))
                        except OSError:
                            pass  # Reported by completion status; restoration is unchanged.
            await send(message)
        await self.app(scope, receive, observe)


class BoundedResponseMiddleware:
    """Deliver identical bytes in bounded writes on Windows loopback transports.

    Model results, JSON, Content-Length and all other headers stay unchanged.
    This also avoids repeating a finished inference after a large body reset.
    """
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)

        async def bounded_send(message):
            body = message.get('body', b'')
            if message['type'] != 'http.response.body' or len(body) <= 65536:
                return await send(message)
            for offset in range(0, len(body), 65536):
                piece = body[offset:offset+65536]
                await send({**message, 'body': piece,
                            'more_body': offset+len(piece) < len(body) or message.get('more_body', False)})
        await self.app(scope, receive, bounded_send)


def invoke(function, *args):
    if not restoration.LOCK.acquire(blocking=False):
        raise HTTPException(409, 'A request is already running. Wait for it to finish.')
    try:
        need(not STATE['uncertain'], 'The completion worker needs review. Restart the app after inspecting retained evidence.')
        need(not restoration.STATE['uncertain'], 'Inspect the previous restoration worker error before continuing.')
        return function(*args)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except OSError as exc:
        logging.getLogger(__name__).error(
            'Completion I/O error in %s: %s',
            getattr(function, '__name__', 'unknown'),
            exc,
        )
        raise HTTPException(503, 'Service temporarily unavailable.') from exc
    except Exception as exc:
        logging.getLogger(__name__).error(
            'Unhandled completion error in %s: %s: %s',
            getattr(function, '__name__', 'unknown'),
            type(exc).__name__,
            str(exc)[:300],
        )
        raise HTTPException(500, 'An unexpected processing error occurred. Inspect retained logs and retry.') from exc
    finally:
        restoration.LOCK.release()


def session(ident):
    with REGISTRY_LOCK:
        need(isinstance(ident, str) and HEX.fullmatch(ident) and ident in SESSIONS,
             'Review a current restoration result before completing a covering.')
        record = SESSIONS[ident]
    _require_ordinary_path(record['path'], directory=True)
    for name, expected in record['pins'].items():
        pin_path = record['path'] / name
        _require_ordinary_path(pin_path, directory=False)
        need(sha(pin_path.read_bytes()) == expected, 'The reviewed source changed; start a new review.')
    if record.get('context_pin'):
        ctx_path = record['path'] / 'restoration-full-bg.png'
        _require_ordinary_path(ctx_path, directory=False)
        need(ctx_path.is_file() and sha(ctx_path.read_bytes()) == record['context_pin'],
             'The reviewed source changed; start a new review.')
    return record


def prepare(original, image, metadata_raw):
    need(0 < len(original) <= restoration.MAX_UPLOAD_BYTES and 0 < len(metadata_raw) <= 128 * 1024,
         'Input or restoration record exceeds bounds.')
    metadata = json.loads(metadata_raw)
    key = metadata_key(metadata)
    with REGISTRY_LOCK:
        need(key in ADMISSIONS, 'This restoration result was not produced in the current app session. Restore or choose Off again.')
        admitted = ADMISSIONS[key]
        admitted_files = {}
        for name, expected in admitted['pins'].items():
            pin_path = admitted['path'] / name
            _require_ordinary_path(pin_path, directory=False)
            raw_item = pin_path.read_bytes()
            need(sha(raw_item) == expected, 'Retained restoration evidence changed.')
            admitted_files[name] = raw_item
        retained_orig = None
        retained_path = admitted['path'] / 'uploaded-original.bin'
        if sha(original) != metadata['uploaded_bytes_sha256'] and isinstance(metadata.get('queue_item'), dict) and os.path.lexists(retained_path):
            _require_ordinary_path(retained_path, directory=False)
            retained_orig = retained_path.read_bytes()
        context_pin = admitted.get('context_pin')
        context_raw = None
        if context_pin:
            ctx_src = admitted['path'] / 'restoration-full-bg.png'
            need(os.path.lexists(ctx_src), 'Retained restoration evidence changed.')
            _require_ordinary_path(ctx_src, directory=False)
            context_raw = ctx_src.read_bytes()
            need(sha(context_raw) == context_pin, 'Retained restoration evidence changed.')
        session_count = len(SESSIONS)
    effective_original = original
    if sha(original) != metadata['uploaded_bytes_sha256']:
        if retained_orig is not None:
            need(sha(retained_orig) == metadata['uploaded_bytes_sha256'],
                 'The original or restoration result changed. Start a new review.')
            effective_original = retained_orig
        else:
            need(False, 'The original or restoration result changed. Start a new review.')
    image_sha = sha(image)
    is_full_bg = bool(context_pin) and image_sha == context_pin
    need(image_sha == metadata['result_file_sha256'] or is_full_bg,
         'The original or restoration result changed. Start a new review.')
    rgb = read_png(image, 'RGB')
    bounds = metadata['geometry']['observed_bounds_256']
    need(isinstance(bounds, list) and len(bounds) == 4 and all(type(v) is int for v in bounds), 'Invalid observed support.')
    left, top, right, bottom = bounds
    need(0 <= left < right <= 256 and 0 <= top < bottom <= 256, 'Invalid observed support.')
    allow_full_frame = (
        not metadata.get('capture_id')
        and (
            metadata.get('input_review') == 'picture_upload'
            or bool(metadata.get('full_frame_ingestion'))
            or bool(metadata.get('picture_crop'))
        )
    )
    native = restoration.picture_native(
        effective_original,
        metadata.get('picture_crop'),
        allow_full_frame=allow_full_frame,
    )
    original256, observed, _, geometry = restoration.prepare_crop(native)
    need(bounds == geometry['observed_bounds_256'] and
         np.array_equal(read_png(admitted_files['original-256.png'], 'RGB'), original256),
         'The original geometry differs from the restoration record.')
    # Bilinear resizing can blend prepared edge pixels into the padding fringe.
    # Restoration preserves the selected input there, which may differ from the original.
    selected256 = read_png(admitted_files['selected-input-256.png'], 'RGB')
    need(np.array_equal(rgb[~observed], selected256[~observed]), 'Restoration padding changed.')
    need(session_count < 100, 'Completion review is full; restart the app to review more outputs.')
    ident = uuid.uuid4().hex
    path = STORE / 'sessions' / ident
    path.mkdir(parents=True, exist_ok=False)
    registered = False
    try:
        files = dict(admitted_files)
        files.update({'uploaded-original.bin': effective_original, 'input.png': image, 'observed.png': png(observed.astype(np.uint8)*255)})
        for name, value in files.items():
            save(path/name, value)
        if context_raw is not None:
            save(path/'restoration-full-bg.png', context_raw)
        from .completion_runtime import compute_face_roi_geometry
        detect_rgb = read_png(context_raw, 'RGB') if context_raw is not None else rgb
        roi_geo = compute_face_roi_geometry(detect_rgb, observed)
        face_roi_bool = roi_geo['face_roi'].astype(bool) & observed
        face_roi_raw = png(face_roi_bool.astype(np.uint8) * np.uint8(255))
        face_roi_pixels = int(face_roi_bool.sum())
        if face_roi_pixels > 0:
            ys_roi, xs_roi = np.nonzero(face_roi_bool)
            face_roi_bounds = [int(xs_roi.min()), int(ys_roi.min()), int(xs_roi.max()) + 1, int(ys_roi.max()) + 1]
        else:
            face_roi_bounds = list(bounds)
        face_roi_source = str(roi_geo['source'])
        framing_parity = _compute_framing_parity(detect_rgb, observed, face_roi_bool, face_roi_source, bounds)
        save(path / 'face-roi.png', face_roi_raw)
        input_source_name = 'restoration-full-bg.png' if is_full_bg else 'restoration-result.png'
        save(path/'session.json', canonical({'session_id': ident, 'input_sha256': sha(image), 'bounds': bounds,
                                           'restoration_metadata_sha256': key}))
        with REGISTRY_LOCK:
            need(len(SESSIONS) < 100, 'Completion review is full; restart the app to review more outputs.')
            SESSIONS[ident] = {'path': path, 'pins': {name: sha(value) for name, value in files.items()},
                              'admission_key': key,
                              'context_pin': context_pin,
                              'input_source_name': input_source_name,
                              'face_roi_mask': face_roi_bool.copy(),
                              'framing_parity': framing_parity,
                              'bounds': bounds, 'restoration': metadata, 'proposals': {}, 'review': None}
            registered = True
    finally:
        if not registered:
            shutil.rmtree(path, ignore_errors=True)
    return {'session_id': ident, 'input_png': restoration.url(image), 'bounds': bounds,
            'completion_source': 'Exact reviewed restoration result; completion does not rerun restoration.',
            'face_roi_png': restoration.url(face_roi_raw),
            'face_roi_bounds': face_roi_bounds,
            'face_roi_pixels': face_roi_pixels,
            'face_roi_source': face_roi_source,
            'framing_parity': framing_parity}


def run_worker(record, kind, mask=None):
    need(kind in ('detector', 'completion'), 'Unknown stage.')
    if psutil.virtual_memory().available < 2684354560:
        raise RuntimeError('This stage needs at least 2.5 GiB available RAM. Close unused applications and retry.')
    request_root = record['path'] / (kind + '-' + uuid.uuid4().hex)
    request_root.mkdir()
    save(request_root/'input.png', (record['path']/'input.png').read_bytes())
    request = {'input_path': str(request_root/'input.png'), 'output_dir': str(request_root/'output')}
    if kind == 'detector':
        request['observed_path'] = str(record['path']/'observed.png')
        module = 'implementation.covering_detector_worker'
    else:
        mask_path = request_root/'mask.png'
        save(mask_path, mask)
        request.update(mask_path=str(mask_path), prepared_bounds=record['bounds'], max_passes=3)
        if record.get('context_pin'):
            ctx_src = record['path'] / 'restoration-full-bg.png'
            need(ctx_src.is_file(), 'The reviewed source changed; start a new review.')
            ctx_raw = ctx_src.read_bytes()
            need(sha(ctx_raw) == record['context_pin'], 'The reviewed source changed; start a new review.')
            context_path = request_root / 'context.png'
            save(context_path, ctx_raw)
            request['context_path'] = str(context_path)
        module = 'implementation.completion_worker'
    request_path, response_path = request_root/'request.json', request_root/'result.json'
    save(request_path, canonical(request))
    started = time.monotonic()
    STATE['active_worker'] = True
    process, supervisor = None, None
    try:
        with (request_root/'worker.log').open('xb') as log:
            with OwnedWorker([sys.executable, '-B', '-m', module, '--request', str(request_path),
                              '--result', str(response_path)], cwd=ROOT, stdout=log, stderr=log) as process:
                deadline = time.monotonic() + 120
                try:
                    while True:
                        try:
                            process.wait_tree(timeout=min(.25, max(.001, deadline-time.monotonic())))
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                raise RuntimeError('The stage exceeded 120 seconds. Evidence retained; no automatic retry.')
                            if process.memory_usage().get('peak_job_private_bytes', 0) > 6 * 1024**3:
                                raise RuntimeError('The stage exceeded the 6 GiB owned-worker memory limit.')
                finally:
                    if process.poll() is None or process.active_processes():
                        process.kill()
                        process.wait_tree(timeout=15)
                    supervisor = {'seconds': time.monotonic()-started, 'returncode': process.poll(),
                                  'active_owned_processes': process.active_processes(), 'memory': process.memory_usage()}
                    save(request_root/'supervisor.json', canonical(supervisor))
        need(supervisor['active_owned_processes'] == 0, 'Owned worker is still active.')
        if supervisor['returncode'] != 0 or not response_path.is_file():
            status_path = request_root/'output/status.json'
            state = json.loads(status_path.read_bytes()) if status_path.is_file() else {}
            if state.get('status') == 'refused' or state.get('error_type') in ('ValueError', 'CompletionRefused'):
                raise ValueError(state.get('error', 'The reviewed input was refused.'))
            raise RuntimeError('The '+kind+' worker failed. Evidence is retained; no automatic retry.')
        need(response_path.stat().st_size <= 65536, 'Worker response is too large.')
        result = json.loads(response_path.read_bytes())
        status = json.loads((request_root/'output/status.json').read_bytes())
        if kind == 'detector':
            expected = 1
            need(status.get('phase') == 'complete' and status.get('forward_attempts') == expected
                 and status.get('forward_returns') == expected, 'Worker forward receipt differs.')
            STATE['detector_calls'] += expected
        else:
            has_mask = bool(read_png(mask, 'L').any())
            attempts = status.get('neural_attempts')
            returns = status.get('neural_returns')
            status_calls_ok = (
                'neural_calls' not in status
                or (type(status['neural_calls']) is int and status['neural_calls'] == returns)
            )
            result_calls = result.get('metadata', {}).get('neural_calls') if (isinstance(result, dict) and isinstance(result.get('metadata'), dict)) else None
            valid_counts = (
                type(attempts) is int
                and type(returns) is int
                and attempts == returns
                and (returns == 0 if not has_mask else 1 <= returns <= 3)
                and status_calls_ok
                and type(result_calls) is int
                and result_calls == returns
            )
            need(status.get('phase') == 'complete' and valid_counts, 'Worker forward receipt differs.')
            STATE['completion_calls'] += returns
        return request_root/'output', result, supervisor
    except BaseException as exc:
        if supervisor is None or supervisor.get('active_owned_processes') != 0:
            STATE['uncertain'] = True
        save(request_root/'failure.json', canonical({'error': str(exc)[:1000], 'supervisor': supervisor}))
        raise
    finally:
        STATE['active_worker'] = False


def _merge_completion_operating_condition(restoration_meta, visibility):
    """Merge R1 operating-envelope telemetry with Step 5 face-ROI occlusion coverage tier."""
    base = restoration_meta.get('operating_condition') if isinstance(restoration_meta, dict) else None
    if isinstance(base, dict):
        merged = json.loads(json.dumps(base))
    else:
        merged = {
            'tier': 'optimal',
            'policy': 'operating-envelope-v1',
            'advisory_codes': [],
            'measurements': {},
            'thresholds': {
                'min_native_face_width_px': 24,
                'max_dark_crush_ratio': 0.25,
                'max_clipped_highlight_ratio': 0.06,
                'max_pose_deg': 30.0,
                'min_blur_variance': 6.5,
                'occlusion_caution_pct': 50.0,
                'occlusion_hard_block_pct': 65.0,
            },
        }
    vis = visibility if isinstance(visibility, dict) else {}
    occ_pct = round(_finite_pct(vis.get('face_roi_occlusion_pct'), 0.0), 1)
    cov_tier = str(vis.get('coverage_tier', 'ok'))
    rejected = bool(vis.get('rejected', False))
    measurements = merged.setdefault('measurements', {})
    measurements['face_roi_occlusion_pct'] = occ_pct
    measurements['coverage_tier'] = cov_tier
    codes = list(merged.get('advisory_codes') or [])
    if rejected or cov_tier == 'blocked':
        if 'heavy_occlusion_blocked' not in codes:
            codes.append('heavy_occlusion_blocked')
        merged['tier'] = 'hard_blocked'
    elif cov_tier == 'caution':
        if 'moderate_high_occlusion_caution' not in codes:
            codes.append('moderate_high_occlusion_caution')
        if merged.get('tier') == 'optimal':
            merged['tier'] = 'advisory'
    merged['advisory_codes'] = codes
    return merged


def propose(ident):
    record = session(ident)
    from .completion_runtime import visibility_check256
    observed = read_png((record['path']/'observed.png').read_bytes(), 'L') > 0
    empty_visibility = visibility_check256(np.where(observed, 0, 255).astype(np.uint8), observed=observed)
    need(not empty_visibility['rejected'], 'Too little visible face remains. Upload a clearer or less-covered crop.')
    from .covering_detector import predict_in_process_v2, proposal_from_probability
    from .automatic_covering import _load_onnx_sessions, detect_face_covering
    rgb = read_png((record['path'] / 'input.png').read_bytes(), 'RGB')
    context_rgb = None
    if record.get('context_pin'):
        ctx_raw = (record['path'] / 'restoration-full-bg.png').read_bytes()
        need(sha(ctx_raw) == record['context_pin'], 'The reviewed source changed; start a new review.')
        context_rgb = read_png(ctx_raw, 'RGB')
    detect_rgb = context_rgb if context_rgb is not None else rgb

    framing_parity = dict(record.get('framing_parity') or {})
    shim_rect = None
    if framing_parity.get('status') == 'uncropped_warning':
        shim_box = framing_parity.get('crop_shim_box') or _locate_small_face_box(detect_rgb)
        shim_rect = _crop_shim_rect_from_box(shim_box)
    crop_shim_applied = False
    crop_shim_clipped_px = 0

    if _load_onnx_sessions() is not None:
        # Fast in-process path: run lightweight ResUNetV2 segmenter (~80ms CPU) + ONNX surgical fusion.
        started = time.monotonic()
        output = record['path'] / ('detector-' + uuid.uuid4().hex) / 'output'
        output.mkdir(parents=True)
        if shim_rect is not None:
            import cv2

            sx0, sy0, sx1, sy1 = shim_rect
            crop_rgb_256 = cv2.resize(detect_rgb[sy0:sy1, sx0:sx1], (256, 256), interpolation=cv2.INTER_CUBIC)
            crop_obs_256 = cv2.resize(
                observed[sy0:sy1, sx0:sx1].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST
            ) > 0
            v2_prob_crop = predict_in_process_v2(crop_rgb_256)
            learned_v2_active = v2_prob_crop is not None
            crop_prob = v2_prob_crop if learned_v2_active else np.zeros((256, 256), dtype=np.float32)
            _, crop_base, _ = proposal_from_probability(crop_prob, crop_obs_256)
            crop_proposed, auto_meta = detect_face_covering(
                crop_rgb_256, crop_prob, crop_base, crop_obs_256, learned_v2=learned_v2_active
            )
            probability = np.zeros((256, 256), dtype=np.float32)
            prob_back = cv2.resize(crop_prob.astype(np.float32), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_LINEAR)
            probability[sy0:sy1, sx0:sx1] = np.clip(prob_back, 0.0, 1.0).astype(np.float32)
            probability[~observed] = 0.0
            raw, base_proposed, det_meta = proposal_from_probability(probability, observed)
            proposed = np.zeros((256, 256), dtype=np.uint8)
            mask_back = cv2.resize(crop_proposed, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST)
            proposed[sy0:sy1, sx0:sx1] = np.where(mask_back >= 128, 255, 0).astype(np.uint8)
            pre_clip_px = int((proposed > 0).sum())
            proposed[~observed] = 0
            crop_shim_clipped_px = pre_clip_px - int((proposed > 0).sum())
            crop_shim_applied = True
            det_meta = {
                **det_meta,
                'detector_backend': 'onnx_plus_resunet_v2_in_process' if learned_v2_active else 'onnx_in_process_fast_path',
                'subprocess_skipped': True,
                'learned_v2_active': learned_v2_active,
                'crop_shim_applied': True,
                'crop_shim_rect': [sx0, sy0, sx1, sy1],
                'crop_shim_clipped_px': int(crop_shim_clipped_px),
            }
            with (output / 'detector-probability.npy').open('xb') as stream:
                np.save(stream, probability, allow_pickle=False)
            save(output / 'detector-raw-mask.png', png(raw))
            save(output / 'detector-proposed-mask.png', png(base_proposed))
            save(output / 'receipt.json', canonical(det_meta))
            proposed_raw = png(proposed)
            save(output / 'auto-proposed-mask.png', proposed_raw)
        else:
            v2_prob = predict_in_process_v2(detect_rgb)
            learned_v2_active = v2_prob is not None
            probability = v2_prob if learned_v2_active else np.zeros((256, 256), dtype=np.float32)
            raw, base_proposed, det_meta = proposal_from_probability(probability, observed)
            det_meta = {
                **det_meta,
                'detector_backend': 'onnx_plus_resunet_v2_in_process' if learned_v2_active else 'onnx_in_process_fast_path',
                'subprocess_skipped': True,
                'learned_v2_active': learned_v2_active,
            }
            with (output / 'detector-probability.npy').open('xb') as stream:
                np.save(stream, probability, allow_pickle=False)
            save(output / 'detector-raw-mask.png', png(raw))
            save(output / 'detector-proposed-mask.png', png(base_proposed))
            save(output / 'receipt.json', canonical(det_meta))
            proposed, auto_meta = detect_face_covering(detect_rgb, probability, base_proposed, observed, learned_v2=learned_v2_active)
            proposed_raw = png(proposed)
            save(output / 'auto-proposed-mask.png', proposed_raw)
        result_meta = det_meta
        supervisor = {
            'seconds': time.monotonic() - started,
            'returncode': 0,
            'active_owned_processes': 0,
            'subprocess_skipped': True,
            'backend': 'onnx_in_process',
        }
    else:
        output, result, supervisor = run_worker(record, 'detector')
        names = {'probability_path': 'detector-probability.npy', 'raw_mask_path': 'detector-raw-mask.png',
                 'proposed_mask_path': 'detector-proposed-mask.png'}
        for key, name in names.items():
            need(Path(result[key]).resolve() == (output/name).resolve(), 'Detector output path differs.')
        probability = np.load(io.BytesIO((output/names['probability_path']).read_bytes()), allow_pickle=False)
        raw = read_png((output/names['raw_mask_path']).read_bytes(), 'L')
        proposed_raw = (output/names['proposed_mask_path']).read_bytes()
        base_proposed = read_png(proposed_raw, 'L')
        expected = proposal_from_probability(probability, observed)
        need(np.array_equal(raw, expected[0]) and np.array_equal(base_proposed, expected[1]), 'Detector proposal replay differs.')
        if shim_rect is not None:
            import cv2

            sx0, sy0, sx1, sy1 = shim_rect
            crop_rgb_256 = cv2.resize(detect_rgb[sy0:sy1, sx0:sx1], (256, 256), interpolation=cv2.INTER_CUBIC)
            crop_prob_256 = np.clip(
                cv2.resize(probability[sy0:sy1, sx0:sx1].astype(np.float32), (256, 256), interpolation=cv2.INTER_LINEAR),
                0.0,
                1.0,
            ).astype(np.float32)
            crop_base_256 = np.where(
                cv2.resize(base_proposed[sy0:sy1, sx0:sx1], (256, 256), interpolation=cv2.INTER_NEAREST) >= 128,
                255,
                0,
            ).astype(np.uint8)
            crop_obs_256 = cv2.resize(
                observed[sy0:sy1, sx0:sx1].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST
            ) > 0
            crop_proposed, auto_meta = detect_face_covering(crop_rgb_256, crop_prob_256, crop_base_256, crop_obs_256)
            proposed = np.zeros((256, 256), dtype=np.uint8)
            mask_back = cv2.resize(crop_proposed, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST)
            proposed[sy0:sy1, sx0:sx1] = np.where(mask_back >= 128, 255, 0).astype(np.uint8)
            pre_clip_px = int((proposed > 0).sum())
            proposed[~observed] = 0
            crop_shim_clipped_px = pre_clip_px - int((proposed > 0).sum())
            crop_shim_applied = True
        else:
            proposed, auto_meta = detect_face_covering(detect_rgb, probability, base_proposed, observed)
        proposed_raw = png(proposed)
        auto_mask_path = output / 'auto-proposed-mask.png'
        if not auto_mask_path.exists():
            save(auto_mask_path, proposed_raw)
        result_meta = result['metadata']

    framing_meta = {
        **framing_parity,
        'crop_shim_applied': bool(crop_shim_applied),
        'crop_shim_rect': list(shim_rect) if (crop_shim_applied and shim_rect is not None) else None,
        'crop_shim_clipped_px': int(crop_shim_clipped_px),
    }

    if proposed.any():
        if crop_shim_applied:
            pre_shim_vis = auto_meta.get('visibility') if isinstance(auto_meta.get('visibility'), dict) else None
            proposal_visibility = visibility_check256(
                np.where(observed, proposed, 255).astype(np.uint8), observed=observed, rgb=detect_rgb
            )
            if crop_shim_clipped_px > 0:
                proposal_visibility = {
                    **proposal_visibility,
                    'crop_shim_clipped_px': int(crop_shim_clipped_px),
                    'crop_shim_clipped_warning': (
                        f'{crop_shim_clipped_px} shimmed proposal pixel(s) fell outside observed bounds and were clipped.'
                    ),
                }
            if isinstance(auto_meta, dict):
                auto_meta = {
                    **auto_meta,
                    'pre_shim_visibility': pre_shim_vis,
                    'visibility': proposal_visibility,
                    'delivered_pixels': int((proposed > 0).sum()),
                    'crop_shim_clipped_px': int(crop_shim_clipped_px),
                }
        else:
            proposal_visibility = auto_meta.get('visibility') if isinstance(auto_meta.get('visibility'), dict) else visibility_check256(
                np.where(observed, proposed, 255).astype(np.uint8), observed=observed, rgb=detect_rgb
            )
    else:
        proposal_visibility = {
            'rejected': False,
            'face_covered_fraction': 0.0,
            'face_roi_occlusion_pct': 0.0,
            'coverage_tier': 'ok',
            'rejection_reason': None,
            'obliterated_features': [],
        }
        if crop_shim_applied and crop_shim_clipped_px > 0:
            proposal_visibility['crop_shim_clipped_px'] = int(crop_shim_clipped_px)
            proposal_visibility['crop_shim_clipped_warning'] = (
                f'All {crop_shim_clipped_px} shimmed proposal pixel(s) fell outside observed bounds and were clipped.'
            )
            if isinstance(auto_meta, dict):
                auto_meta = {
                    **auto_meta,
                    'pre_shim_visibility': auto_meta.get('visibility') if isinstance(auto_meta.get('visibility'), dict) else None,
                    'visibility': proposal_visibility,
                    'delivered_pixels': 0,
                    'crop_shim_clipped_px': int(crop_shim_clipped_px),
                }

    operating_condition = _merge_completion_operating_condition(record.get('restoration'), proposal_visibility)
    prop_occ_pct = _finite_pct(proposal_visibility.get('face_roi_occlusion_pct'), 0.0)
    metadata = {
        **result_meta,
        'auto_covering': auto_meta,
        'visibility': proposal_visibility,
        'face_roi_occlusion_pct': prop_occ_pct,
        'coverage_tier': str(proposal_visibility.get('coverage_tier', 'ok')),
        'operating_condition': operating_condition,
        'framing_parity': framing_meta,
        'proposed_mask_pixels': int((proposed > 0).sum()),
        'proposal_empty': not bool(proposed.any()),
    }
    proposal_id = uuid.uuid4().hex
    record['proposals'][proposal_id] = {'mask': proposed.copy(), 'auto_mask_raw': proposed_raw,
                                        'path': output, 'metadata': metadata,
                                        'sha256': sha(proposed_raw), 'supervisor': supervisor}
    record['review'] = None
    if not proposed.any():
        msg = 'No covering was proposed. This does not establish an uncovered face; paint any covered area.'
    elif proposal_visibility.get('rejected'):
        msg = proposal_visibility.get('rejection_reason') or 'Occlusion too high — reliable reconstruction is not possible; face is indistinguishable.'
    elif proposal_visibility.get('coverage_tier') == 'caution':
        msg = (
            f"Moderate-high occlusion ({prop_occ_pct:.1f}% of face covered) "
            "— verify or refine the detected mask before generating."
        )
    else:
        msg = 'Correct the proposed area before confirming. Clear glasses and visible features must stay protected.'
    return {'proposal_id': proposal_id, 'proposal_png': restoration.url(proposed_raw),
            'visibility': proposal_visibility,
            'message': msg,
            'metadata': metadata}


def _session_detect_rgb(record, fallback_rgb):
    """Return pinned full-background RGB when present, else the session input RGB."""
    if record.get('context_pin'):
        ctx_path = record['path'] / 'restoration-full-bg.png'
        _require_ordinary_path(ctx_path, directory=False)
        need(ctx_path.is_file(), 'The reviewed source changed; start a new review.')
        ctx_raw = ctx_path.read_bytes()
        need(sha(ctx_raw) == record['context_pin'], 'The reviewed source changed; start a new review.')
        return read_png(ctx_raw, 'RGB')
    return fallback_rgb


def refine_mask(ident, mask_raw):
    """Zero-neural deterministic cleanup for manual masks (hole fill, spill trim, 2px edge-snap)."""
    record = session(ident)
    mask = read_png(mask_raw, 'L')
    from .automatic_covering import refine_manual_mask
    from .completion_runtime import visibility_check256
    obs_path = record['path'] / 'observed.png'
    inp_path = record['path'] / 'input.png'
    _require_ordinary_path(obs_path, directory=False)
    _require_ordinary_path(inp_path, directory=False)
    observed = read_png(obs_path.read_bytes(), 'L') > 0
    rgb = read_png(inp_path.read_bytes(), 'RGB')
    need(not mask[~observed].any(), 'Removal must not include neutral padding.')
    detect_rgb = _session_detect_rgb(record, rgb)
    refined, stats = refine_manual_mask(mask, detect_rgb, observed, face_roi=record.get('face_roi_mask'))
    refined_raw = png(refined)
    visibility = visibility_check256(
        np.where(observed, refined, 255),
        observed=observed,
        rgb=(detect_rgb if refined.any() else None),
    )
    return {
        'refined_mask_png': restoration.url(refined_raw),
        'refined_mask_sha256': sha(refined_raw),
        'visibility': visibility,
        'pixels_before': int(stats['pixels_before']),
        'pixels_after': int(stats['pixels_after']),
        'holes_filled_px': int(stats['holes_filled_px']),
        'spill_trimmed_px': int(stats['spill_trimmed_px']),
        'edge_snapped_px': int(stats['edge_snapped_px']),
        'neural_calls': 0,
    }


def review(ident, mask_raw, proposal_id='', clean_edges=False):
    record = session(ident)
    mask = read_png(mask_raw, 'L')
    from .completion_runtime import visibility_check256
    obs_path = record['path'] / 'observed.png'
    inp_path = record['path'] / 'input.png'
    _require_ordinary_path(obs_path, directory=False)
    _require_ordinary_path(inp_path, directory=False)
    observed = read_png(obs_path.read_bytes(), 'L') > 0
    rgb = read_png(inp_path.read_bytes(), 'RGB')
    need(not mask[~observed].any(), 'Removal must not include neutral padding.')
    clean_edges_applied = bool(clean_edges)
    effective_mask = mask
    effective_mask_raw = mask_raw
    detect_rgb = _session_detect_rgb(record, rgb) if mask.any() else None
    if clean_edges_applied and mask.any():
        from .automatic_covering import refine_manual_mask
        effective_mask, _ = refine_manual_mask(mask, detect_rgb, observed, face_roi=record.get('face_roi_mask'))
        effective_mask_raw = png(effective_mask)
    visibility = visibility_check256(
        np.where(observed, effective_mask, 255),
        observed=observed,
        rgb=(detect_rgb if effective_mask.any() else None),
    )
    need(
        not visibility['rejected'],
        visibility.get('rejection_reason') or 'Too little visible face remains. Upload a clearer or less-covered crop.',
    )
    need(not proposal_id or proposal_id in record['proposals'], 'The proposal is stale. Review this mask again.')
    review_id = uuid.uuid4().hex
    effective_sha = sha(effective_mask_raw)
    operating_condition = _merge_completion_operating_condition(record.get('restoration'), visibility)
    record['review'] = {'id': review_id, 'mask_sha256': effective_sha, 'proposal_id': proposal_id}
    record['review_visibility'] = visibility
    save(record['path']/('review-'+review_id+'.json'), canonical({**record['review'], 'clean_edges_applied': clean_edges_applied, 'visibility': visibility, 'operating_condition': operating_condition}))
    return {'review_id': review_id, 'mask_png': restoration.url(effective_mask_raw),
            'reviewed_mask_sha256': effective_sha, 'clean_edges_applied': clean_edges_applied,
            'visibility': visibility, 'operating_condition': operating_condition}


def generate(ident, mask_raw, review_id, mask_confirmed, visible_confirmed, proposal_id='',
             enable_post_sr: bool = False, post_sr_scale: int = 4):
    record = session(ident)
    need(mask_confirmed is True and visible_confirmed is True, 'Confirm the removal area and sufficient visible facial structure.')
    approved = record['review']
    need(approved and approved['id'] == review_id and approved['mask_sha256'] == sha(mask_raw)
         and approved['proposal_id'] == proposal_id, 'The removal mask or input changed. Review and confirm again.')
    mask = read_png(mask_raw, 'L')
    proposal = record['proposals'].get(proposal_id)
    source = ('automatic_reviewed' if np.array_equal(mask, proposal['mask']) else 'assisted_corrected') if proposal else 'assisted_manual'
    output, result, supervisor = run_worker(record, 'completion', mask_raw)
    for field, filename in [('png_path', 'completion.png'), ('raw_path', 'raw.npy'), ('stages_path', 'stages.npz')]:
        need(Path(result[field]).resolve() == (output/filename).resolve(), 'Completion output path differs.')
    output_raw = (output/'completion.png').read_bytes()
    final = read_png(output_raw, 'RGB')
    original = read_png((record['path']/'input.png').read_bytes(), 'RGB')
    raw = np.load(io.BytesIO((output/'raw.npy').read_bytes()), allow_pickle=False)
    need(raw.dtype == np.float32 and raw.shape == (256,256,3) and np.isfinite(raw).all()
         and 0 <= raw.min() <= raw.max() <= 1, 'Invalid RAW completion.')
    replay = np.rint(raw*np.float32(255)).clip(0,255).astype(np.uint8)
    replay[mask == 0] = original[mask == 0]
    need(np.array_equal(final, replay) and np.array_equal(final[mask == 0], original[mask == 0]),
         'Completion changed pixels outside the reviewed removal area or PNG replay differs.')
    need(np.array_equal(raw[mask == 0], original.astype(np.float32)[mask == 0]/np.float32(255)), 'RAW visible pixels changed.')
    with np.load(output/'stages.npz', allow_pickle=False) as stages:
        need(set(stages.files) == {'input_rgb','removal_mask','completed_rgb','output_rgb'} and
             np.array_equal(stages['input_rgb'], original) and np.array_equal(stages['removal_mask'], mask//255)
             and np.array_equal(stages['completed_rgb'], raw) and np.array_equal(stages['output_rgb'], final), 'Saved completion stages differ.')
    receipt = json.loads((output/'receipt.json').read_bytes())
    need(receipt == result['metadata'], 'Completion receipt differs from the worker response.')
    from .completion_runtime import model_contract
    contract = model_contract()
    need(all(receipt.get(key) == value for key,value in contract.items()), 'Completion model or processing provenance differs.')
    for name,item in receipt['output_pins'].items():
        need(name in ('raw.npy','raw512.npy','input512.npy','stages.npz','completion.png') and
             item['filename'] == name, 'Unexpected completion evidence member.')
        value = (output/name).read_bytes()
        need(len(value) == item['bytes'] and sha(value) == item['sha256'], 'Completion evidence fingerprint differs.')
    need(receipt['source_pins']['input']['sha256'] == record['pins']['input.png'] and
         receipt['source_pins']['mask']['sha256'] == sha(mask_raw), 'Worker input bindings differ.')
    observed_bool = read_png((record['path'] / 'observed.png').read_bytes(), 'L').astype(bool)
    mask_u8 = (~observed_bool).astype(np.uint8)
    before_signals = restoration.quality_signals(original, mask_u8)
    after_signals = restoration.quality_signals(final, mask_u8)
    diagnostics = {
        'before': {name: before_signals[name] for name in ('blur_variance', 'noise_sigma_255')},
        'after': {name: after_signals[name] for name in ('blur_variance', 'noise_sigma_255')},
    }
    completion_quality = None
    if mask.any():
        try:
            import cv2 as _cv2
            _quality_errors = (ImportError, OSError, RuntimeError, ValueError, _cv2.error)
        except ImportError:
            _quality_errors = (ImportError, OSError, RuntimeError, ValueError)
        try:
            from .automatic_covering import evaluate_completion_quality
            completion_quality = evaluate_completion_quality(original, final, mask, observed_bool)
        except _quality_errors as exc:
            logging.getLogger(__name__).warning('Completion quality evaluation failed: %s', exc)
            completion_quality = None
    raw_neural_calls = receipt.get('neural_calls')
    has_mask = bool(mask.any())
    need(
        type(raw_neural_calls) is int
        and (raw_neural_calls == 0 if not has_mask else 1 <= raw_neural_calls <= 3),
        'Invalid completion neural_calls receipt.',
    )
    neural_calls = raw_neural_calls
    input_source_name = record.get('input_source_name', 'restoration-result.png')
    review_vis = record.get('review_visibility')
    if not isinstance(review_vis, dict):
        from .completion_runtime import visibility_check256
        detect_rgb = _session_detect_rgb(record, original) if mask.any() else None
        review_vis = visibility_check256(np.where(observed_bool, mask, 255), observed=observed_bool, rgb=detect_rgb)
    operating_condition = _merge_completion_operating_condition(record.get('restoration'), review_vis)
    metadata = {**result['metadata'], 'source': source, 'proposal_id': proposal_id or None,
                'auto_covering': proposal['metadata'].get('auto_covering') if proposal else None,
                'review_id': review_id, 'restoration': record['restoration'], 'supervisor': supervisor,
                'seconds': supervisor['seconds'], 'neural_calls': neural_calls,
                'outside_reviewed_support_exact_to': input_source_name,
                'output_diagnostics': diagnostics,
                'completion_quality': completion_quality,
                'operating_condition': operating_condition,
                'exact_hidden_identity_claimed': False, 'model_qualified': False}
    save(output/'combined-workflow.json', canonical(metadata))
    payloads = {name: (record['path']/name).read_bytes() for name in record['pins']}
    payloads.update({'reviewed-removal-mask.png': mask_raw, 'completion-result.png': output_raw,
                     'completion-stages.npz': (output/'stages.npz').read_bytes(), 'combined-workflow.json': canonical(metadata),
                     'completion-receipt.json': (output/'receipt.json').read_bytes(), 'completion-supervisor.json': canonical(supervisor)})
    if proposal:
        for name in ('detector-probability.npy','detector-raw-mask.png','detector-proposed-mask.png','receipt.json'):
            payloads['proposal/'+name] = (proposal['path']/name).read_bytes()
        if proposal.get('auto_mask_raw') is not None:
            payloads['proposal/auto-proposed-mask.png'] = proposal['auto_mask_raw']
        elif (proposal['path'] / 'auto-proposed-mask.png').is_file():
            payloads['proposal/auto-proposed-mask.png'] = (proposal['path'] / 'auto-proposed-mask.png').read_bytes()
    payloads['README.txt'] = ("Original upload, restoration and completion are separate stages. R2 changes only the reviewed removal area of restoration-result.png. "
                               "Restoration may change observed appearance. Hidden pixels are one plausible estimate, not recovered identity. "
                               "Automatic proposals can miss coverings and require review. source records automatic_reviewed versus assisted correction. "
                               "No training or external inference API is used.\n").encode()
    payloads['manifest.json'] = canonical({'sha256': {name: sha(value) for name,value in payloads.items()}})
    bundle = restoration.bundle(payloads)
    save(output/'evidence.zip', bundle)
    record['review'] = None
    response = {'result_png': restoration.url(output_raw), 'mask_png': restoration.url(mask_raw),
                'bundle': restoration.url(bundle, 'application/zip'), 'metadata': metadata, 'neural_calls': neural_calls}
    if record.get('context_pin'):
        ctx_path = record['path'] / 'restoration-full-bg.png'
        _require_ordinary_path(ctx_path, directory=False)
        ctx_raw = ctx_path.read_bytes()
        need(sha(ctx_raw) == record['context_pin'], 'The reviewed source changed; start a new review.')
        full_bg_rgb = read_png(ctx_raw, 'RGB')
        iso_path = record['path'] / 'restoration-result.png'
        _require_ordinary_path(iso_path, directory=False)
        iso_raw = iso_path.read_bytes()
        need(sha(iso_raw) == record['pins']['restoration-result.png'], 'The reviewed source changed; start a new review.')
        iso_rgb = read_png(iso_raw, 'RGB')
        alt_rgb = final.copy()
        iso_is_128 = (
            (iso_rgb[..., 0] == 128)
            & (iso_rgb[..., 1] == 128)
            & (iso_rgb[..., 2] == 128)
        )
        neutral_bg = iso_is_128 & (mask == 0)
        if input_source_name == 'restoration-result.png':
            exterior_matte = _connected_exterior_matte_mask(
                iso_rgb, final, mask, observed_bool, drift_tol=8
            )
            alt_rgb[exterior_matte] = full_bg_rgb[exterior_matte]
            response['full_background_result'] = restoration.url(png(alt_rgb))
        elif input_source_name == 'restoration-full-bg.png':
            alt_rgb[neutral_bg] = np.uint8(128)
            response['visible_face_result'] = restoration.url(png(alt_rgb))
    if enable_post_sr:
        from .post_sr import apply_post_sr

        sr_rgb, sr_meta = apply_post_sr(
            final,
            enable_post_sr=True,
            scale=post_sr_scale,
            is_clean_noop=False,
        )
        response['post_sr_metadata'] = sr_meta
        if sr_meta.get('applied'):
            response['post_sr_result'] = restoration.url(png(sr_rgb))
    return response


def register(app):
    if getattr(app, '_completion_api_registered', False):
        return
    app._completion_api_registered = True

    app.add_middleware(RestorationReceiptMiddleware)
    app.add_middleware(BoundedResponseMiddleware)

    @app.get('/face/completion/status')
    def status(request: Request = None):
        if request is not None:
            restoration._enforce_local_host(request)
        from .completion_assets import CompletionAssetError, verify_assets
        try:
            verify_assets()
            available, error = True, None
        except CompletionAssetError as exc:
            available, error = False, str(exc)
        except (OSError, ValueError, RuntimeError) as exc:
            logging.getLogger(__name__).warning('Completion status check failed: %s', exc)
            available, error = False, 'Required local model assets are unavailable.'
        return {'available': available, 'error': error, 'model': 'completion_r2', 'state': dict(STATE),
                'automatic_proposal_requires_review': True, 'model_qualified': False, 'local_cpu': True}

    @app.post('/face/completion/prepare')
    async def prepare_route(request: Request, file: UploadFile = File(...), original: UploadFile = File(...), restoration_metadata: str = Form(...)):
        restoration._enforce_same_origin_post(request)
        image = await file.read(MAX_PNG+1)
        if len(image) > MAX_PNG:
            raise HTTPException(413, 'Use a PNG smaller than 1 MiB.')
        contents = await original.read(restoration.MAX_UPLOAD_BYTES+1)
        if len(contents) > restoration.MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'Upload exceeds the maximum allowed size.')
        return await run_in_threadpool(invoke, prepare, contents, image, restoration_metadata.encode())

    @app.post('/face/completion/propose')
    async def propose_route(request: Request, session_id: str = Form(...)):
        restoration._enforce_same_origin_post(request)
        if not HEX.fullmatch(session_id or ''):
            raise HTTPException(422, 'Review a current restoration result before completing a covering.')
        return await run_in_threadpool(invoke, propose, session_id)

    @app.post('/face/completion/refine-mask')
    async def refine_mask_route(request: Request, session_id: str = Form(...), mask: UploadFile = File(...)):
        restoration._enforce_same_origin_post(request)
        if not HEX.fullmatch(session_id or ''):
            raise HTTPException(422, 'Review a current restoration result before completing a covering.')
        raw = await mask.read(MAX_PNG+1)
        if len(raw) > MAX_PNG:
            raise HTTPException(413, 'Use a PNG smaller than 1 MiB.')
        return await run_in_threadpool(invoke, refine_mask, session_id, raw)

    @app.post('/face/completion/review')
    async def review_route(request: Request, session_id: str = Form(...), mask: UploadFile = File(...), proposal_id: str = Form(''),
                           clean_edges: bool = Form(False)):
        restoration._enforce_same_origin_post(request)
        if not HEX.fullmatch(session_id or ''):
            raise HTTPException(422, 'Review a current restoration result before completing a covering.')
        raw = await mask.read(MAX_PNG+1)
        if len(raw) > MAX_PNG:
            raise HTTPException(413, 'Use a PNG smaller than 1 MiB.')
        return await run_in_threadpool(invoke, review, session_id, raw, proposal_id, clean_edges)

    @app.post('/face/completion/generate')
    async def generate_route(request: Request, session_id: str = Form(...), mask: UploadFile = File(...), review_id: str = Form(''),
                             mask_confirmed: bool = Form(False), visible_confirmed: bool = Form(False), proposal_id: str = Form(''),
                             enable_post_sr: bool = Form(False), post_sr_scale: int = Form(4)):
        restoration._enforce_same_origin_post(request)
        if not HEX.fullmatch(session_id or ''):
            raise HTTPException(422, 'Review a current restoration result before completing a covering.')
        raw = await mask.read(MAX_PNG+1)
        if len(raw) > MAX_PNG:
            raise HTTPException(413, 'Use a PNG smaller than 1 MiB.')
        return await run_in_threadpool(
            invoke,
            generate,
            session_id,
            raw,
            review_id,
            mask_confirmed,
            visible_confirmed,
            proposal_id,
            enable_post_sr,
            post_sr_scale,
        )


from . import app as restoration
