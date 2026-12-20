"""Multi-frame crop staging, non-blocking single-worker FIFO restoration queue, Best-Frame ranking, and multi-item Audit ZIP."""
from __future__ import annotations

from collections import OrderedDict, deque
import copy
import csv
import gc
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Annotated
import uuid
import zipfile

from fastapi import File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from .preparation import MAX_UPLOAD_BYTES, decode_original, png
from .quality import quality_signals
from .runtime import prepare_crop

MAX_RUNS = 16
MAX_ITEMS_PER_RUN = 72
MAX_STAGED_CROPS = max(48, MAX_ITEMS_PER_RUN)
MAX_BATCH_TOTAL_BYTES = 128 * 1024 * 1024
MAX_MULTI_BUNDLE_BYTES = 96 * 1024 * 1024
ALLOWED_SOURCE_TYPES = ('video_frame', 'picture')
_RETAINED_ITEM_PAYLOAD_KEYS = (
    'result.png',
    'original-256.png',
    'prepared-256.png',
    'restoration.json',
    'automatic-decision.json',
    'processing.json',
    'capture/metadata.json',
)
_CSV_FORMULA_PREFIXES = ('=', '+', '-', '@', '\t', '\r')


def _csv_safe_cell(value):
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = str(value)
    stripped = text.lstrip(' \t\r\n')
    if stripped and stripped[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


def _md_cell(value) -> str:
    text = str(value if value is not None else '')
    text = text.replace('\r', ' ').replace('\n', ' ')
    text = text.replace('|', '\\|').replace('`', '\\`').replace('[', '\\[').replace(']', '\\]')
    return text

_TIER_BASE_SCORE = {
    'optimal': 1000.0,
    'advisory': 600.0,
    'out_of_scope_warning': 200.0,
    'hard_blocked': 0.0,
}

_ALIGNMENT_ROUTE_SCORE = {
    'aligned_5pt': 120.0,
    'roll_only': 75.0,
    'unaligned_fallback': 20.0,
}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_json(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def _slug(text: str) -> str:
    cleaned = re.sub(r'[^a-zA-Z0-9]+', '_', (text or '').strip()).strip('_').lower()
    return cleaned[:32] or 'face'


def format_timestamp_label(timestamp_sec: float | None) -> str:
    if timestamp_sec is None or not isinstance(timestamp_sec, (int, float)) or isinstance(timestamp_sec, bool):
        return ''
    if not math.isfinite(timestamp_sec) or timestamp_sec < 0:
        return ''
    total_tenths = int(round(float(timestamp_sec) * 10.0))
    mins, rem_tenths = divmod(total_tenths, 600)
    secs = rem_tenths / 10.0
    return f'{mins:02d}:{secs:04.1f}'


def default_face_label(
    source_type: str,
    timestamp_sec: float | None,
    face_number: int = 1,
    frame_index: int | None = None,
) -> str:
    fn = max(1, int(face_number or 1))
    if source_type == 'video_frame':
        ts = format_timestamp_label(timestamp_sec)
        if ts:
            return f'{ts} \u2022 Face {fn}'
        if frame_index is not None:
            return f'Frame {int(frame_index)} \u2022 Face {fn}'
        return f'Video \u2022 Face {fn}'
    return f'Picture \u2022 Face {fn}'


def _thumbnail_data_url(native_rgb: np.ndarray, size: int = 96) -> str:
    import base64

    im = Image.fromarray(native_rgb)
    im.thumbnail((size, size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def precheck_pill_from_operating_condition(operating_condition: dict, advisories: list[dict]) -> dict:
    codes = list(operating_condition.get('advisory_codes') or ())
    tier = str(operating_condition.get('tier') or 'optimal')
    reasons = [str(a.get('title') or a.get('code') or '') for a in (advisories or ()) if isinstance(a, dict)]
    if 'low_native_resolution' in codes:
        return {'label': '<=23 px', 'tone': 'danger', 'tier': tier, 'reasons': reasons}
    if tier == 'optimal':
        return {'label': 'Optimal', 'tone': 'optimal', 'tier': tier, 'reasons': reasons}
    return {'label': 'Advisory', 'tone': 'warning', 'tier': tier, 'reasons': reasons}


def compute_best_frame_score(metadata: dict | None) -> float:
    """Deterministic capture quality score ranking completed items in a multi-frame run.

    Prioritizes:
      1. operating_condition.tier & fewer advisories / missing facial features
      2. r1_ffhq_alignment.route (aligned_5pt / clean fast-path > roll_only > unaligned_fallback)
      3. landmark alignment confidence & post-restoration face confidence
      4. geometric accuracy (lower reproj_err_px) & frontality (smaller |yaw_proxy|)
      5. prepared/cleaned sharpness (avoiding moire-inflated raw before_blur_variance ties)
    """
    if not isinstance(metadata, dict):
        return 0.0
    oc = metadata.get('operating_condition') or {}
    oc_meas = oc.get('measurements') or {}
    tier = str(oc.get('tier') or 'advisory')
    adv_codes = list(oc.get('advisory_codes') or ())
    missing_feats = list(oc.get('missing_features') or ())
    score = _TIER_BASE_SCORE.get(tier, 200.0)
    score -= min(150.0, 25.0 * float(len(adv_codes)))
    score -= min(180.0, 45.0 * float(len(missing_feats)))

    r1_align = metadata.get('r1_ffhq_alignment')
    auto_dec = metadata.get('automatic_preparation') or {}
    if isinstance(r1_align, dict) and r1_align.get('route'):
        score += _ALIGNMENT_ROUTE_SCORE.get(str(r1_align.get('route')), 40.0)
    elif auto_dec.get('reason') == 'clean_control_v34_fast_path':
        # Clean clear faces bypass 5-pt alignment intentionally for 0.00000 MAE preservation.
        score += 120.0
    else:
        score += 60.0

    # Break ties decisively using alignment landmark confidence, post-restoration consistency,
    # lower reprojection error, and closer-to-frontal yaw.
    if isinstance(r1_align, dict):
        conf = r1_align.get('confidence')
        if isinstance(conf, (int, float)) and not isinstance(conf, bool) and math.isfinite(float(conf)):
            score += 45.0 * max(0.0, min(1.0, float(conf)))
        cons = r1_align.get('consistency')
        if isinstance(cons, dict):
            post_c = cons.get('post_face_confidence')
            if isinstance(post_c, (int, float)) and not isinstance(post_c, bool) and math.isfinite(float(post_c)):
                score += 25.0 * max(0.0, min(1.0, float(post_c)))
        reproj = r1_align.get('reproj_err_px')
        if isinstance(reproj, (int, float)) and not isinstance(reproj, bool) and math.isfinite(float(reproj)):
            score -= min(25.0, 3.0 * max(0.0, float(reproj)))
        yaw = r1_align.get('yaw_proxy')
        if isinstance(yaw, (int, float)) and not isinstance(yaw, bool) and math.isfinite(float(yaw)):
            score -= min(30.0, 45.0 * abs(float(yaw)))
    elif isinstance(oc_meas.get('yaw_proxy'), (int, float)) and math.isfinite(float(oc_meas['yaw_proxy'])):
        score -= min(30.0, 45.0 * abs(float(oc_meas['yaw_proxy'])))

    # Prefer prepared/cleaned sharpness when screen_moire artificially inflates raw before_blur_variance.
    diag = metadata.get('output_diagnostics') if isinstance(metadata.get('output_diagnostics'), dict) else {}
    before_bv = (diag.get('before') or {}).get('blur_variance') if isinstance(diag.get('before'), dict) else None
    prep_bv = (diag.get('prepared') or {}).get('blur_variance') if isinstance(diag.get('prepared'), dict) else None
    if before_bv is None and isinstance(metadata.get('quality_signals'), dict):
        before_bv = metadata['quality_signals'].get('blur_variance')
    has_moire = ('screen_moire' in adv_codes) or bool(oc_meas.get('screen_moire_detected'))
    if (
        has_moire
        and isinstance(prep_bv, (int, float))
        and not isinstance(prep_bv, bool)
        and math.isfinite(float(prep_bv))
    ):
        blur_var = min(float(prep_bv), float(before_bv)) if isinstance(before_bv, (int, float)) and math.isfinite(float(before_bv)) else float(prep_bv)
    else:
        blur_var = before_bv
    if isinstance(blur_var, (int, float)) and not isinstance(blur_var, bool) and math.isfinite(float(blur_var)):
        score += min(60.0, 14.0 * math.log1p(max(0.0, float(blur_var))))

    return round(float(score), 3)


def rank_completed_items(items: list[dict]) -> tuple[str | None, list[dict]]:
    """Return (best_item_id, ranking) across completed items. Highlights Best Frame only when >= 2 done."""
    completed = [it for it in items if it.get('status') == 'done' and isinstance(it.get('result'), dict)]
    scored = []
    for it in completed:
        md = it['result'].get('metadata') if isinstance(it['result'], dict) else None
        sc = compute_best_frame_score(md)
        oc = (md or {}).get('operating_condition') or {}
        r1 = (md or {}).get('r1_ffhq_alignment') or {}
        diag_b = ((md or {}).get('output_diagnostics') or {}).get('before') or {}
        scored.append({
            'item_id': it['item_id'],
            'order_index': int(it.get('order_index', 0)),
            'face_label': it.get('face_label', ''),
            'subject_group': it.get('subject_group', ''),
            'score': sc,
            'operating_tier': oc.get('tier'),
            'alignment_route': r1.get('route'),
            'before_blur_variance': diag_b.get('blur_variance'),
        })
    scored.sort(key=lambda row: (-row['score'], row['order_index']))
    best_id = scored[0]['item_id'] if len(scored) >= 2 else None
    return best_id, scored


def _parse_optional_bbox(raw: str | None) -> list[int] | None:
    if not raw or not str(raw).strip():
        return None
    text = str(raw)
    if len(text) > 128:
        raise ValueError('Invalid bbox coordinates.')
    try:
        val = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError('Invalid bbox coordinates.') from exc
    if not (isinstance(val, list) and len(val) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in val)):
        raise ValueError('Invalid bbox coordinates.')
    ints = [int(round(float(v))) for v in val]
    if ints[2] <= 0 or ints[3] <= 0:
        raise ValueError('Invalid bbox size.')
    return ints


def _parse_optional_landmarks(raw: str | None) -> list[list[float]] | None:
    if not raw or not str(raw).strip():
        return None
    text = str(raw)
    if len(text) > 512:
        raise ValueError('Invalid landmark coordinates.')
    try:
        val = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError('Invalid landmark coordinates.') from exc
    if not (isinstance(val, list) and len(val) == 5):
        raise ValueError('landmarks_5pt must contain 5 [x, y] points.')
    pts = []
    for pt in val:
        if not (isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(float(c)) for c in pt)):
            raise ValueError('Invalid landmark coordinates.')
        pts.append([round(float(pt[0]), 2), round(float(pt[1]), 2)])
    return pts


def _sanitize_label(raw: str | None, max_len: int = 80) -> str:
    text = re.sub(r'[\x00-\x1f\x7f]+', ' ', str(raw or '')).strip()
    return text[:max_len]


def _sanitize_filename(raw: str | None, max_len: int = 96) -> str:
    name = Path(str(raw or '').replace('\\', '/')).name
    cleaned = re.sub(r'[\x00-\x1f\x7f]+', '', name).strip()
    return cleaned[:max_len]


class EnqueueItemSpec(BaseModel):
    model_config = ConfigDict(extra='forbid')
    crop_token: str
    face_label: str | None = None
    subject_group: str | None = None
    prep_preset: str | None = None
    prep_strength: float | None = None


class EnqueueRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    run_id: str | None = None
    items: list[EnqueueItemSpec] = Field(min_length=1, max_length=MAX_ITEMS_PER_RUN)
    model: str = 'v3'
    restoration: str = 'auto'
    preparation_mode: str = 'automatic'
    include_bundle: bool = True
    apply_periodic_filter: bool = True
    prep_preset: str = 'auto'
    prep_strength: float = 3.0


class RestorationQueueManager:
    """Thread-safe, single-worker FIFO restoration queue with cached cross-frame crop tokens."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._staged: OrderedDict[str, dict] = OrderedDict()
        self._runs: OrderedDict[str, dict] = OrderedDict()
        self._pending: deque[tuple[str, str]] = deque()
        self._active_run_id: str | None = None
        self._active_item_id: str | None = None
        self._worker_running = False
        self._worker_thread: threading.Thread | None = None
        self._shutdown = False
        self._item_seq = 0

    def _ensure_worker_started_locked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._shutdown = False
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name='forensic-dgp-fifo-queue-worker',
            daemon=True,
        )
        self._worker_thread.start()

    def _referenced_tokens_locked(self) -> set[str]:
        tokens: set[str] = set()
        for run in self._runs.values():
            for item in run['items']:
                if item['status'] in ('queued', 'running'):
                    tokens.add(item['crop_token'])
        return tokens

    def stage_crop(
        self,
        contents: bytes,
        *,
        source_type: str = 'picture',
        frame_index: int | None = None,
        timestamp_sec: float | None = None,
        face_label: str = '',
        face_number: int = 1,
        bbox: list[int] | None = None,
        picture_crop: list[int] | None = None,
        landmarks_5pt: list[list[float]] | None = None,
        subject_group: str = '',
        capture_id: str = '',
        capture_owner: str | None = None,
        source_filename: str = '',
        needs_crop_review: bool = False,
        detection_score: float | None = None,
    ) -> dict:
        from . import app as appmod

        if source_type not in ALLOWED_SOURCE_TYPES:
            raise ValueError('source_type must be video_frame or picture.')
        if timestamp_sec is not None:
            if not isinstance(timestamp_sec, (int, float)) or isinstance(timestamp_sec, bool) or not math.isfinite(float(timestamp_sec)) or float(timestamp_sec) < 0 or float(timestamp_sec) > 86400:
                raise ValueError('Invalid timestamp_sec.')
            timestamp_sec = round(float(timestamp_sec), 3)
        if frame_index is not None:
            if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
                raise ValueError('Invalid frame_index.')

        capture_evidence = None
        effective_crop_rect = picture_crop
        if capture_id:
            from .capture_api import evidence_for_crop
            capture_evidence = evidence_for_crop(contents, capture_id, owner=capture_owner)
            cap_meta = json.loads(capture_evidence['capture/metadata.json'])
            if timestamp_sec is None and isinstance(cap_meta.get('source_time'), (int, float)):
                timestamp_sec = round(float(cap_meta['source_time']), 3)
            if bbox is None and isinstance(cap_meta.get('rectangle'), list) and len(cap_meta['rectangle']) == 4:
                bbox = [int(v) for v in cap_meta['rectangle']]
            effective_crop_rect = None  # contents is already the native video crop PNG

        allow_full_frame = (source_type == 'picture' and not capture_id)
        native, source_size, ingest_info, working_full_rgb = appmod.picture_native_with_ingest_info(
            contents, effective_crop_rect, allow_full_frame=allow_full_frame
        )
        if np.ptp(native.reshape(-1, 3).astype(np.int16), axis=0).max() <= 0:
            raise ValueError('No usable structure is visible in this crop.')

        original, observed, _, _ = prepare_crop(native)
        signals = quality_signals(original, (~observed).astype(np.uint8), native_rgb=native)

        # Estimate face box width in crop coordinates for accurate <=23px floor pre-check.
        face_box_for_check = None
        if bbox is not None:
            if effective_crop_rect is not None:
                face_box_for_check = [
                    max(0, bbox[0] - effective_crop_rect[0]),
                    max(0, bbox[1] - effective_crop_rect[1]),
                    bbox[2],
                    bbox[3],
                ]
            else:
                face_box_for_check = list(bbox)

        moire_report = ingest_info.get('pre_downscale_moire_report')
        if moire_report is None and allow_full_frame:
            moire_report = appmod.detect_lcd_grid_moire(working_full_rgb) or appmod.detect_lcd_grid_moire(native)
        elif moire_report is None:
            moire_report = appmod.detect_lcd_grid_moire(native)

        advisories, operating_condition = appmod.assess_operating_condition(
            native,
            original,
            observed,
            signals=signals,
            moire_report=moire_report,
            face_box=face_box_for_check,
        )
        pill = precheck_pill_from_operating_condition(operating_condition, advisories)
        review_needed = bool(needs_crop_review)
        clean_det_score = (
            round(float(detection_score), 3)
            if (isinstance(detection_score, (int, float)) and not isinstance(detection_score, bool) and math.isfinite(float(detection_score)))
            else None
        )
        if review_needed:
            review_reason = 'Low-confidence face detection \u2014 verify framing before restoring.'
            if pill.get('tone') == 'optimal':
                pill = {
                    'label': 'Review crop',
                    'tone': 'advisory',
                    'tier': 'advisory',
                    'reasons': [review_reason],
                }
            else:
                pill = {
                    **pill,
                    'reasons': [review_reason] + list(pill.get('reasons') or ()),
                }
        thumb = _thumbnail_data_url(native)
        crop_png = png(native)
        crop_token = uuid.uuid4().hex
        clean_filename = _sanitize_filename(source_filename)
        label = _sanitize_label(face_label) or default_face_label(
            source_type, timestamp_sec, face_number=face_number, frame_index=frame_index
        )
        group = _sanitize_label(subject_group, max_len=48)

        entry = {
            'crop_token': crop_token,
            'created_at': time.time(),
            'source_type': source_type,
            'source_filename': clean_filename,
            'frame_index': frame_index,
            'timestamp_sec': timestamp_sec,
            'face_label': label,
            'bbox': list(bbox) if bbox is not None else None,
            'picture_crop': list(effective_crop_rect) if effective_crop_rect is not None else None,
            'landmarks_5pt': copy.deepcopy(landmarks_5pt) if landmarks_5pt is not None else None,
            'subject_group': group,
            'capture_id': capture_id or '',
            'capture_evidence': capture_evidence,
            'uploaded_bytes': contents,
            'crop_png': crop_png,
            'crop_sha256': _sha256(crop_png),
            'native_size': [int(native.shape[1]), int(native.shape[0])],
            'source_size': list(source_size),
            'original_source_size': list(ingest_info['original_size']),
            'downscaled_from_full_frame': bool(ingest_info['was_downscaled']),
            'thumbnail': thumb,
            'operating_condition': operating_condition,
            'input_advisories': advisories,
            'precheck_pill': pill,
            'precheck_blur_variance': signals.get('blur_variance'),
            'needs_crop_review': review_needed,
            'detection_score': clean_det_score,
        }

        with self._lock:
            self._staged[crop_token] = entry
            self._staged.move_to_end(crop_token)
            if len(self._staged) > MAX_STAGED_CROPS:
                referenced = self._referenced_tokens_locked()
                for old_key in list(self._staged.keys()):
                    if len(self._staged) <= MAX_STAGED_CROPS:
                        break
                    if old_key != crop_token and old_key not in referenced:
                        self._staged.pop(old_key, None)

        return {
            'crop_token': crop_token,
            'source_type': source_type,
            'source_filename': clean_filename,
            'frame_index': frame_index,
            'timestamp_sec': timestamp_sec,
            'face_label': label,
            'bbox': entry['bbox'],
            'landmarks_5pt': entry['landmarks_5pt'],
            'subject_group': group,
            'native_size': entry['native_size'],
            'original_source_size': entry['original_source_size'],
            'downscaled_from_full_frame': entry['downscaled_from_full_frame'],
            'thumbnail': thumb,
            'operating_condition': operating_condition,
            'input_advisories': advisories,
            'precheck_pill': pill,
            'needs_crop_review': review_needed,
            'detection_score': clean_det_score,
            'neural_calls': 0,
        }

    def stage_batch_photos(
        self,
        photo_uploads: list[tuple[str, bytes]],
        *,
        subject_group: str = '',
    ) -> dict:
        """Zero-neural batch photo ingestion: detect faces in each full-frame photo and stage them."""
        from . import app as appmod
        from . import capture_api
        from .capture_worker import AUTO_CROP_MARGIN_RATIO, _padded_face_crop

        if not photo_uploads:
            raise ValueError('Select at least one PNG or JPEG photo.')
        if len(photo_uploads) > MAX_ITEMS_PER_RUN:
            raise ValueError(f'Batch photo upload accepts at most {MAX_ITEMS_PER_RUN} photos at once.')

        staged_items: list[dict] = []
        errors: list[dict] = []
        clean_group = _sanitize_label(subject_group, max_len=48)
        use_details = capture_api.detect_faces is capture_api._DEFAULT_DETECT_FACES

        for idx, (raw_name, contents) in enumerate(photo_uploads, start=1):
            fname = _sanitize_filename(raw_name) or f'photo_{idx:02d}.png'
            stem = Path(fname).stem or fname
            if len(staged_items) >= MAX_ITEMS_PER_RUN:
                errors.append({
                    'filename': fname,
                    'error': f'Reached the {MAX_ITEMS_PER_RUN}-face batch limit; remaining photos were skipped.',
                })
                continue
            try:
                work_rgb, _ingest = appmod.decode_full_frame_image(contents)
                height, width = int(work_rgb.shape[0]), int(work_rgb.shape[1])
                records: list[dict] = []
                faces: list[list[int]] = []
                unavailable = False
                pil_image = Image.fromarray(work_rgb)
                with capture_api.DETECTION_LOCK:
                    try:
                        if use_details:
                            records = capture_api.detect_face_details(pil_image)
                        else:
                            faces = capture_api.detect_faces(pil_image)
                    except RuntimeError:
                        unavailable = True

                candidates: list[dict] = []
                min_batch_score = 0.60
                soft_review_score = 0.35
                soft_review_landmark_score = 0.28

                def _finite_score(val):
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        fval = float(val)
                        if math.isfinite(fval):
                            return fval
                    return None

                def _valid_box4(box):
                    if isinstance(box, (list, tuple)) and len(box) == 4:
                        vals = [_finite_score(v) for v in box]
                        if all(v is not None for v in vals):
                            return [int(v) for v in vals]
                    return None

                def _valid_lms5(lms):
                    if isinstance(lms, (list, tuple)) and len(lms) == 5:
                        pts = []
                        for pt in lms:
                            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                                return None
                            px, py = _finite_score(pt[0]), _finite_score(pt[1])
                            if px is None or py is None:
                                return None
                            pts.append((px, py))
                        return pts
                    return None

                if use_details:
                    from .capture_worker import _box_iou, _valid_face_landmarks

                    def _dedup_recs(rec_list):
                        def _sort_key(r):
                            sc_k = _finite_score(r.get('score')) if isinstance(r, dict) else None
                            b4 = _valid_box4(r.get('box')) if isinstance(r, dict) else None
                            area = max(0, b4[2]) * max(0, b4[3]) if b4 is not None else 0
                            return (-(sc_k if sc_k is not None else float('-inf')), -area)

                        ordered = sorted(rec_list, key=_sort_key)
                        kept = []
                        for rec in ordered:
                            b1 = _valid_box4(rec.get('box')) if isinstance(rec, dict) else None
                            if b1 is None:
                                continue
                            area1 = max(1, b1[2] * b1[3])
                            dup = False
                            for prev in kept:
                                b2 = [int(v) for v in prev['box']]
                                if _box_iou(b1, b2) > 0.35:
                                    dup = True
                                    break
                                ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
                                ix1, iy1 = min(b1[0] + b1[2], b2[0] + b2[2]), min(b1[1] + b1[3], b2[1] + b2[3])
                                inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                                min_area = max(1, min(area1, b2[2] * b2[3]))
                                if float(inter) / float(min_area) > 0.60:
                                    dup = True
                                    break
                            if not dup:
                                kept.append(rec)
                        return kept

                    raw_recs = [r for r in (records or []) if isinstance(r, dict)]
                    # 1) Primary confident faces (>= 0.60 confidence; valid landmarks below 0.72).
                    filtered_recs = []
                    for rec in raw_recs:
                        sc = _finite_score(rec.get('score'))
                        if sc is None or sc < min_batch_score:
                            continue
                        b4 = _valid_box4(rec.get('box'))
                        if b4 is None:
                            continue
                        bx, by, bw, bh = b4
                        if min(bw, bh) < 16:
                            continue
                        pts5 = _valid_lms5(rec.get('landmarks'))
                        if sc < 0.72 and pts5 is not None:
                            row_chk = [float(bx), float(by), float(bw), float(bh)]
                            for px, py in pts5:
                                row_chk.extend((px, py))
                            if not _valid_face_landmarks(row_chk, float(bw), float(bh)):
                                continue
                        filtered_recs.append(rec)

                    # 2) Soft-review tier (0.35 <= score < 0.60, or 0.28 <= score < 0.35 with valid
                    #    5-pt landmarks & >= 24px face box; NMS cap 2) ONLY when primary tier is empty.
                    soft_recs = []
                    if not filtered_recs:
                        for rec in raw_recs:
                            sc = _finite_score(rec.get('score'))
                            if sc is None or sc < soft_review_landmark_score or sc >= min_batch_score:
                                continue
                            b4 = _valid_box4(rec.get('box'))
                            if b4 is None:
                                continue
                            bx, by, bw, bh = b4
                            if min(bw, bh) < 16:
                                continue
                            pts5 = _valid_lms5(rec.get('landmarks'))
                            if sc < soft_review_score and (pts5 is None or min(bw, bh) < 24):
                                continue
                            if pts5 is not None:
                                row_chk = [float(bx), float(by), float(bw), float(bh)]
                                for px, py in pts5:
                                    row_chk.extend((px, py))
                                if not _valid_face_landmarks(row_chk, float(bw), float(bh)):
                                    continue
                            soft_recs.append(rec)

                    # 3) Fallback blur-island/mosaic inspection whenever BOTH primary & soft tiers are empty.
                    fallback_recs = []
                    if not filtered_recs and not soft_recs and not unavailable:
                        fb_box = appmod._fallback_inspect_face_box(work_rgb, width, height)
                        if fb_box is not None:
                            fallback_recs = [{
                                'box': fb_box,
                                'crop': _padded_face_crop(fb_box, width, height),
                                'score': 0.50,
                                'is_blur_island_fallback': True,
                                'needs_crop_review': True,
                            }]

                    if filtered_recs:
                        kept_recs = _dedup_recs(filtered_recs)
                        tier_needs_review = False
                    elif soft_recs:
                        kept_recs = _dedup_recs(soft_recs)[:2]
                        tier_needs_review = True
                    else:
                        kept_recs = fallback_recs
                        tier_needs_review = True

                    for rec in sorted(kept_recs, key=lambda r: (r['box'][0], r['box'][1])):
                        sc_clean = _finite_score(rec.get('score'))
                        candidates.append({
                            'box': [int(v) for v in rec['box']],
                            'crop': [int(v) for v in rec['crop']],
                            'landmarks': rec.get('landmarks'),
                            'needs_crop_review': bool(rec.get('needs_crop_review', tier_needs_review)),
                            'detection_score': sc_clean,
                        })
                else:
                    from .capture_worker import _box_iou

                    kept_boxes = []
                    for box in sorted(faces, key=lambda b: -(int(b[2]) * int(b[3]))):
                        b1 = [int(v) for v in box]
                        if any(_box_iou(b1, b2) > 0.35 for b2 in kept_boxes):
                            continue
                        kept_boxes.append(b1)
                    for x, y, w, h in sorted(kept_boxes, key=lambda box: (box[0], box[1])):
                        margin = int(max(w, h) * AUTO_CROP_MARGIN_RATIO + 0.5)
                        left, top = max(0, x - margin), max(0, y - margin)
                        right, bottom = min(width, x + w + margin), min(height, y + h + margin)
                        candidates.append({
                            'box': [int(x), int(y), int(w), int(h)],
                            'crop': [left, top, right - left, bottom - top],
                            'landmarks': None,
                        })

                if not candidates:
                    # Only fall back to full-image staging when the upload is already a compact face-sized crop.
                    aspect = float(width) / float(max(1, height))
                    is_tight_crop = (max(width, height) <= 512) and (0.55 <= aspect <= 1.85)
                    if not is_tight_crop:
                        err_msg = (
                            f'No confident face detected (>= {soft_review_score:.2f}, or >= {soft_review_landmark_score:.2f} with valid 5-pt landmarks); skipped non-face clutter.'
                            if use_details
                            else 'No confident face detected; skipped non-face clutter.'
                        )
                        errors.append({
                            'filename': fname,
                            'error': err_msg,
                        })
                        continue
                    staged = self.stage_crop(
                        contents,
                        source_type='picture',
                        face_label=f'{stem} \u2022 Full',
                        face_number=1,
                        bbox=[0, 0, width, height],
                        picture_crop=None,
                        landmarks_5pt=None,
                        subject_group=clean_group,
                        source_filename=fname,
                    )
                    staged_items.append(staged)
                else:
                    for face_num, cand in enumerate(candidates, start=1):
                        if len(staged_items) >= MAX_ITEMS_PER_RUN:
                            errors.append({
                                'filename': fname,
                                'error': f'Reached the {MAX_ITEMS_PER_RUN}-face batch limit; additional faces in {fname} were skipped.',
                            })
                            break
                        face_lbl = f'{stem} \u2022 Face {face_num}' if len(candidates) > 1 else f'{stem} \u2022 Face 1'
                        staged = self.stage_crop(
                            contents,
                            source_type='picture',
                            face_label=face_lbl,
                            face_number=face_num,
                            bbox=cand['box'],
                            picture_crop=cand['crop'],
                            landmarks_5pt=cand['landmarks'],
                            subject_group=clean_group,
                            source_filename=fname,
                            needs_crop_review=bool(cand.get('needs_crop_review', False)),
                            detection_score=cand.get('detection_score'),
                        )
                        staged_items.append(staged)
            except ValueError as exc:
                errors.append({'filename': fname, 'error': str(exc) or 'Could not stage photo.'})
            except Exception as exc:
                logging.getLogger(__name__).error('Batch photo stage failed for %s: %s', fname, exc)
                errors.append({'filename': fname, 'error': 'Could not process photo due to an internal error.'})

        return {
            'staged': staged_items,
            'errors': errors,
            'files_processed': len(photo_uploads),
            'neural_calls': 0,
        }

    def get_staged_preview_input(self, crop_token: str) -> dict:
        with self._lock:
            rec = self._staged.get(crop_token)
            if rec is None:
                raise HTTPException(404, 'Staged crop is no longer available for preview.')
            raw_bytes = rec.get('uploaded_bytes')
            use_crop_png = raw_bytes is None
            if use_crop_png:
                raw_bytes = rec.get('crop_png')
            if not raw_bytes:
                raise HTTPException(404, 'Staged crop is no longer available for preview.')
            is_video = rec['source_type'] == 'video_frame' and bool(rec.get('capture_evidence')) and not use_crop_png
            return {
                'contents': raw_bytes,
                'is_video': is_video,
                'capture_id': rec.get('capture_id', '') if is_video else '',
                'picture_crop': None if (is_video or use_crop_png) else copy.deepcopy(rec.get('picture_crop')),
                'capture_evidence': copy.deepcopy(rec.get('capture_evidence')) if is_video else None,
            }

    def enqueue_items(self, req: EnqueueRequest) -> dict:
        from . import app as appmod

        if req.model not in appmod.ARMS:
            raise ValueError('Only the V3.4 (preconditioned_v34_codeformer) model is supported.')
        if req.restoration not in ('auto', 'on', 'off'):
            raise ValueError('Choose Auto, On, or Off.')
        prep_mode = 'automatic' if req.restoration == 'auto' else 'bypass'

        with self._lock:
            if req.run_id:
                run = self._runs.get(req.run_id)
                if run is None:
                    raise HTTPException(404, 'Queue run was not found.')
                self._runs.move_to_end(run['run_id'])
            else:
                run_id = uuid.uuid4().hex
                run = {
                    'run_id': run_id,
                    'created_at': time.time(),
                    'settings': {
                        'model': req.model,
                        'restoration': req.restoration,
                        'preparation_mode': prep_mode,
                        'include_bundle': bool(req.include_bundle),
                        'apply_periodic_filter': bool(req.apply_periodic_filter),
                        'prep_preset': (
                            str(req.prep_preset).strip().lower()
                            if str(req.prep_preset or 'auto').strip().lower() in appmod.OPERATOR_PREP_PRESETS
                            else 'auto'
                        ),
                        'prep_strength': max(0.5, min(8.0, float(req.prep_strength)))
                        if math.isfinite(float(req.prep_strength))
                        else 3.0,
                    },
                    'items': [],
                }
                self._runs[run_id] = run
                self._runs.move_to_end(run_id)
                for old_run_id in list(self._runs.keys()):
                    if len(self._runs) <= MAX_RUNS:
                        break
                    if old_run_id != self._active_run_id and not self._is_run_active_locked(self._runs[old_run_id]):
                        self._runs.pop(old_run_id, None)

            active_or_kept = [it for it in run['items'] if it['status'] != 'cancelled']
            if len(active_or_kept) + len(req.items) > MAX_ITEMS_PER_RUN:
                raise ValueError(f'A queue run holds at most {MAX_ITEMS_PER_RUN} faces.')

            staged_records = []
            for spec in req.items:
                rec = self._staged.get(spec.crop_token)
                if rec is None:
                    raise ValueError('One or more staged crops are no longer available. Stage them again.')
                staged_records.append((spec, rec))

            added_ids = []
            for spec, rec in staged_records:
                self._item_seq += 1
                item_id = f'item-{self._item_seq}'
                order_index = len(run['items'])
                spec_preset_raw = str(spec.prep_preset).strip().lower() if spec.prep_preset is not None else ''
                item_preset = (
                    spec_preset_raw
                    if spec_preset_raw in appmod.OPERATOR_PREP_PRESETS
                    else run['settings']['prep_preset']
                )
                if (
                    spec.prep_strength is not None
                    and not isinstance(spec.prep_strength, bool)
                    and math.isfinite(float(spec.prep_strength))
                ):
                    item_strength = max(0.5, min(8.0, float(spec.prep_strength)))
                else:
                    item_strength = run['settings']['prep_strength']
                item = {
                    'item_id': item_id,
                    'order_index': order_index,
                    'crop_token': rec['crop_token'],
                    'source_type': rec['source_type'],
                    'source_filename': rec.get('source_filename', ''),
                    'frame_index': rec['frame_index'],
                    'timestamp_sec': rec['timestamp_sec'],
                    'face_label': _sanitize_label(spec.face_label) or rec['face_label'],
                    'bbox': copy.deepcopy(rec['bbox']),
                    'picture_crop': copy.deepcopy(rec.get('picture_crop')),
                    'landmarks_5pt': copy.deepcopy(rec['landmarks_5pt']),
                    'subject_group': _sanitize_label(spec.subject_group, max_len=48) if spec.subject_group is not None else rec['subject_group'],
                    'prep_preset': item_preset,
                    'prep_strength': item_strength,
                    'prep_preset_label': appmod.OPERATOR_PREP_PRESETS.get(item_preset, item_preset),
                    'native_size': list(rec['native_size']),
                    'original_source_size': list(rec.get('original_source_size') or rec.get('source_size') or rec['native_size']),
                    'thumbnail': rec['thumbnail'],
                    'precheck_pill': copy.deepcopy(rec['precheck_pill']),
                    'status': 'queued',
                    'error': None,
                    'enqueued_at': time.time(),
                    'started_at': None,
                    'completed_at': None,
                    'result': None,
                    'payloads': None,
                }
                run['items'].append(item)
                self._pending.append((run['run_id'], item_id))
                added_ids.append(item_id)

            self._active_run_id = run['run_id']
            self._ensure_worker_started_locked()
            self._cond.notify_all()
            snapshot = self._build_run_status_locked(run, include_results=False)
            snapshot['added_item_ids'] = added_ids
            return snapshot

    def remove_item(self, run_id: str, item_id: str) -> dict:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise HTTPException(404, 'Queue run was not found.')
            target = next((it for it in run['items'] if it['item_id'] == item_id), None)
            if target is None:
                raise HTTPException(404, 'Queue item was not found.')
            if target['status'] == 'running':
                raise HTTPException(409, 'Cannot remove an item while it is actively restoring.')
            if target['status'] == 'done':
                raise HTTPException(409, 'Completed items cannot be removed from an audit run.')
            target['status'] = 'cancelled'
            target['error'] = None
            return self._build_run_status_locked(run, include_results=False)

    def cancel_pending(self, run_id: str) -> dict:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise HTTPException(404, 'Queue run was not found.')
            cancelled_count = 0
            for it in run['items']:
                if it['status'] == 'queued':
                    it['status'] = 'cancelled'
                    cancelled_count += 1
            snap = self._build_run_status_locked(run, include_results=False)
            snap['newly_cancelled_count'] = cancelled_count
            return snap

    def get_run_status(self, run_id: str, *, include_results: bool = False) -> dict:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise HTTPException(404, 'Queue run was not found.')
            return self._build_run_status_locked(run, include_results=include_results)

    def get_active_run_status(self, *, include_results: bool = False) -> dict:
        with self._lock:
            if not self._active_run_id or self._active_run_id not in self._runs:
                return {'active': False, 'run': None}
            run = self._runs[self._active_run_id]
            return {
                'active': self._is_run_active_locked(run),
                'run': self._build_run_status_locked(run, include_results=include_results),
            }

    def get_item_result(self, run_id: str, item_id: str) -> dict:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise HTTPException(404, 'Queue run was not found.')
            item = next((it for it in run['items'] if it['item_id'] == item_id), None)
            if item is None:
                raise HTTPException(404, 'Queue item was not found.')
            if item['status'] != 'done' or item['result'] is None:
                raise HTTPException(409, f"Item is currently '{item['status']}'.")
            best_id, _ = rank_completed_items(run['items'])
            return {
                'run_id': run_id,
                'item_id': item_id,
                'face_label': item['face_label'],
                'source_type': item['source_type'],
                'frame_index': item['frame_index'],
                'timestamp_sec': item['timestamp_sec'],
                'subject_group': item['subject_group'],
                'prep_preset': item.get('prep_preset', 'auto'),
                'prep_strength': item.get('prep_strength', 3.0),
                'prep_preset_label': item.get('prep_preset_label', ''),
                'is_best_frame': best_id == item_id,
                'best_item_id': best_id,
                'result': item['result'],
            }

    @staticmethod
    def _snapshot_item_for_bundle(it: dict) -> dict:
        snap = {k: v for k, v in it.items() if k not in ('payloads', 'result')}
        payloads = it.get('payloads')
        snap['payloads'] = dict(payloads) if isinstance(payloads, dict) else None
        res = it.get('result')
        if isinstance(res, dict):
            res_copy = dict(res)
            if isinstance(res.get('metadata'), dict):
                res_copy['metadata'] = copy.deepcopy(res['metadata'])
            snap['result'] = res_copy
        else:
            snap['result'] = res
        return snap

    def build_run_bundle(self, run_id: str) -> tuple[bytes, str]:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise HTTPException(404, 'Queue run was not found.')
            completed = [
                self._snapshot_item_for_bundle(it)
                for it in run['items']
                if it['status'] == 'done' and it['result'] is not None
            ]
            all_items = [
                self._snapshot_item_for_bundle(it)
                for it in run['items']
                if it['status'] != 'cancelled'
            ]
            settings = copy.deepcopy(run['settings'])
            created_at = run['created_at']
        if not completed:
            raise HTTPException(409, 'No completed restorations are available to bundle yet.')
        zip_bytes = build_multi_item_audit_zip(
            run_id=run_id,
            created_at=created_at,
            settings=settings,
            completed_items=completed,
            all_items=all_items,
        )
        filename = f'restoration-multi-frame-{run_id[:8]}.zip'
        return zip_bytes, filename

    def is_busy(self) -> bool:
        with self._lock:
            if self._worker_running or self._active_item_id is not None:
                return True
            for run in self._runs.values():
                if self._is_run_active_locked(run):
                    return True
            return False

    def wait_until_idle(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._lock:
            while self.is_busy():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(0.1, remaining))
            return True

    def reset_for_tests(self) -> None:
        self.wait_until_idle(timeout=5.0)
        with self._lock:
            self._pending.clear()
            self._runs.clear()
            self._staged.clear()
            self._active_run_id = None
            self._active_item_id = None
            self._item_seq = 0

    def _is_run_active_locked(self, run: dict) -> bool:
        return any(it['status'] in ('queued', 'running') for it in run['items'])

    def _build_run_status_locked(self, run: dict, *, include_results: bool) -> dict:
        from . import app as appmod

        best_id, ranking = rank_completed_items(run['items'])
        score_by_id = {row['item_id']: row['score'] for row in ranking}

        non_cancelled = [it for it in run['items'] if it['status'] != 'cancelled']
        done_count = sum(1 for it in run['items'] if it['status'] == 'done')
        queued_count = sum(1 for it in run['items'] if it['status'] == 'queued')
        running_item = next((it for it in run['items'] if it['status'] == 'running'), None)
        error_count = sum(1 for it in run['items'] if it['status'] == 'error')
        cancelled_count = sum(1 for it in run['items'] if it['status'] == 'cancelled')

        if running_item is not None or queued_count > 0:
            run_status = 'running'
        elif done_count > 0 and error_count == 0:
            run_status = 'done'
        elif done_count > 0 and error_count > 0:
            run_status = 'completed_with_errors'
        elif error_count > 0:
            run_status = 'error'
        else:
            run_status = 'cancelled'

        items_out = []
        for it in run['items']:
            md = it['result'].get('metadata') if isinstance(it.get('result'), dict) else None
            oc = (md or {}).get('operating_condition') or {}
            r1 = (md or {}).get('r1_ffhq_alignment') or {}
            diag_b = ((md or {}).get('output_diagnostics') or {}).get('before') or {}
            diag_a = ((md or {}).get('output_diagnostics') or {}).get('after') or {}
            summary = {
                'item_id': it['item_id'],
                'order_index': it['order_index'],
                'crop_token': it['crop_token'],
                'source_type': it['source_type'],
                'source_filename': it.get('source_filename', ''),
                'frame_index': it['frame_index'],
                'timestamp_sec': it['timestamp_sec'],
                'face_label': it['face_label'],
                'bbox': it['bbox'],
                'landmarks_5pt': it['landmarks_5pt'],
                'subject_group': it['subject_group'],
                'prep_preset': it.get('prep_preset', 'auto'),
                'prep_strength': it.get('prep_strength', 3.0),
                'prep_preset_label': it.get('prep_preset_label', ''),
                'native_size': it['native_size'],
                'thumbnail': it['thumbnail'],
                'precheck_pill': it['precheck_pill'],
                'status': it['status'],
                'error': it['error'],
                'has_result': it['status'] == 'done' and it['result'] is not None,
                'is_best_frame': best_id is not None and best_id == it['item_id'],
                'best_frame_score': score_by_id.get(it['item_id']),
                'operating_tier': oc.get('tier'),
                'alignment_route': r1.get('route'),
                'before_blur_variance': diag_b.get('blur_variance'),
                'after_blur_variance': diag_a.get('blur_variance'),
            }
            if include_results and it['status'] == 'done' and it['result'] is not None:
                summary['result'] = it['result']
            items_out.append(summary)

        active_progress = dict(appmod.RESTORE_PROGRESS) if running_item is not None else {
            'active': False,
            'percent': 100 if done_count > 0 and queued_count == 0 else 0,
            'stage': 'done' if done_count > 0 and queued_count == 0 else 'idle',
            'label': '',
        }

        return {
            'run_id': run['run_id'],
            'status': run_status,
            'settings': copy.deepcopy(run['settings']),
            'active_item_id': running_item['item_id'] if running_item is not None else None,
            'active_progress': active_progress,
            'completed_count': done_count,
            'queued_count': queued_count,
            'running_count': 1 if running_item is not None else 0,
            'error_count': error_count,
            'cancelled_count': cancelled_count,
            'total_count': len(non_cancelled),
            'best_item_id': best_id,
            'best_frame_ranking': ranking,
            'bundle_url': f"/face/restoration/queue/{run['run_id']}/bundle" if done_count >= 1 else None,
            'items': items_out,
        }

    def _worker_loop(self) -> None:
        from . import app as appmod

        while True:
            with self._lock:
                while not self._pending and not self._shutdown:
                    self._worker_running = False
                    self._active_item_id = None
                    self._cond.notify_all()
                    self._cond.wait(timeout=1.0)
                if self._shutdown:
                    self._worker_running = False
                    self._active_item_id = None
                    self._cond.notify_all()
                    return
                run_id, item_id = self._pending.popleft()
                run = self._runs.get(run_id)
                if run is None:
                    continue
                item = next((it for it in run['items'] if it['item_id'] == item_id), None)
                if item is None or item['status'] != 'queued':
                    continue
                staged = self._staged.get(item['crop_token'])
                if staged is None:
                    item['status'] = 'error'
                    item['error'] = 'Staged crop cache expired before processing.'
                    continue
                item['status'] = 'running'
                item['started_at'] = time.time()
                self._worker_running = True
                self._active_run_id = run_id
                self._active_item_id = item_id
                settings = copy.deepcopy(run['settings'])
                staged_snap = copy.copy(staged)
                item_prep_preset = item.get('prep_preset', settings.get('prep_preset', 'auto'))
                item_prep_strength = item.get('prep_strength', settings.get('prep_strength', 3.0))
                item_meta_snap = {
                    'item_id': item['item_id'],
                    'order_index': item['order_index'],
                    'source_type': item['source_type'],
                    'source_filename': item.get('source_filename', ''),
                    'frame_index': item['frame_index'],
                    'timestamp_sec': item['timestamp_sec'],
                    'face_label': item['face_label'],
                    'bbox': copy.deepcopy(item['bbox']),
                    'landmarks_5pt': copy.deepcopy(item['landmarks_5pt']),
                    'subject_group': item['subject_group'],
                    'prep_preset': item_prep_preset,
                    'prep_strength': item_prep_strength,
                    'prep_preset_label': item.get('prep_preset_label', ''),
                }

            # Strictly sequential single-worker execution through existing Step 2 + Step 3 pipeline.
            try:
                is_video = staged_snap['source_type'] == 'video_frame' and bool(staged_snap.get('capture_evidence'))
                input_review = 'video_capture' if is_video else 'picture_upload'
                contents = staged_snap['uploaded_bytes']
                picture_crop_str = (
                    json.dumps(staged_snap['picture_crop'])
                    if (not is_video and staged_snap.get('picture_crop') is not None)
                    else ''
                )
                capture_id = staged_snap['capture_id'] if is_video else ''

                def _run_one():
                    started = time.monotonic()
                    appmod._set_restore_progress(8, 'decoding', f"Decoding {item_meta_snap['face_label']}...")
                    try:
                        return appmod._execute_restore_pipeline(
                            started=started,
                            contents=contents,
                            input_review=input_review,
                            restoration=settings['restoration'],
                            preparation_mode=settings['preparation_mode'],
                            protect=None,
                            apply=None,
                            radius=1.0,
                            preview_id='',
                            confirmed=False,
                            include_bundle=settings['include_bundle'],
                            model=settings['model'],
                            capture_id=capture_id,
                            owner=None,
                            picture_crop=picture_crop_str,
                            match_blur=False,
                            include_smoothed_frame=False,
                            apply_periodic_filter=settings['apply_periodic_filter'],
                            prefilter_token='',
                            prep_preset=item_prep_preset,
                            prep_strength=item_prep_strength,
                            capture_evidence_override=staged_snap.get('capture_evidence') if is_video else None,
                            return_payloads=True,
                        )
                    finally:
                        appmod._set_restore_progress(100, 'done', 'Complete', active=False)

                def _invoke_with_backoff(fn, max_wait_sec: float = 10.0):
                    deadline = time.monotonic() + max_wait_sec
                    wait_step = 0.05
                    while True:
                        if self._shutdown:
                            raise HTTPException(409, 'Queue worker is shutting down.')
                        if appmod.STATE.get('uncertain'):
                            raise HTTPException(503, 'Service temporarily unavailable.')
                        try:
                            return appmod.invoke(fn)
                        except HTTPException as lock_exc:
                            if lock_exc.status_code != 409 or time.monotonic() >= deadline:
                                raise
                            time.sleep(min(wait_step, max(0.01, deadline - time.monotonic())))
                            wait_step = min(0.25, wait_step * 1.5)

                result, item_payloads = _invoke_with_backoff(_run_one)
                # Annotate item-level queue provenance into metadata without mutating frozen model outputs.
                if isinstance(result.get('metadata'), dict):
                    result['metadata']['queue_item'] = {
                        'run_id': run_id,
                        **item_meta_snap,
                    }
                    if item_meta_snap['timestamp_sec'] is not None and 'source_time' not in result['metadata']:
                        result['metadata']['source_time'] = item_meta_snap['timestamp_sec']
                    if item_meta_snap['frame_index'] is not None:
                        result['metadata']['frame_index'] = item_meta_snap['frame_index']
                    item_payloads['restoration.json'] = _canonical_json(result['metadata'])

                # Admit completed queue item into Step 5 completion registry so REMOVE COVERING
                # works seamlessly directly from batch/multi-frame review.
                try:
                    from . import completion_api
                    completion_api.admit_restoration_result(result, uploaded_original_bytes=contents)
                except Exception as adm_exc:
                    try:
                        from . import completion_api
                        completion_api.STATE['admission_error'] = str(adm_exc)[:1000]
                    except Exception:
                        pass

                # Prune unneeded heavy payload keys and drop duplicate base64 ZIP bundle after completion admission.
                if isinstance(item_payloads, dict):
                    item_payloads = {
                        k: item_payloads[k]
                        for k in _RETAINED_ITEM_PAYLOAD_KEYS
                        if k in item_payloads
                    }
                    if isinstance(result, dict):
                        result.pop('bundle', None)

                with self._lock:
                    item['result'] = result
                    item['payloads'] = item_payloads
                    item['status'] = 'done'
                    item['completed_at'] = time.time()
                    self._active_item_id = None
                    # Release raw full-frame upload bytes from RAM if no other pending item still needs this token.
                    tok = item['crop_token']
                    still_pending = any(
                        it['crop_token'] == tok and it['status'] in ('queued', 'running')
                        for r_chk in self._runs.values()
                        for it in r_chk['items']
                    )
                    if not still_pending and tok in self._staged:
                        self._staged[tok]['uploaded_bytes'] = None
                    self._cond.notify_all()
            except HTTPException as exc:
                if getattr(exc, 'status_code', 500) >= 500:
                    logging.getLogger(__name__).error('Queue item %s HTTP %s: %s', item_id, exc.status_code, exc.detail)
                    err_msg = 'Service temporarily unavailable.'
                else:
                    err_msg = str(exc.detail) if getattr(exc, 'detail', None) else 'Restoration failed.'
                with self._lock:
                    item['status'] = 'error'
                    item['error'] = err_msg
                    item['completed_at'] = time.time()
                    self._active_item_id = None
                    if appmod.STATE.get('uncertain'):
                        for rem in run['items']:
                            if rem['status'] == 'queued':
                                rem['status'] = 'cancelled'
                    self._cond.notify_all()
            except ValueError as exc:
                with self._lock:
                    item['status'] = 'error'
                    item['error'] = str(exc) or 'Restoration failed.'
                    item['completed_at'] = time.time()
                    self._active_item_id = None
                    if appmod.STATE.get('uncertain'):
                        for rem in run['items']:
                            if rem['status'] == 'queued':
                                rem['status'] = 'cancelled'
                    self._cond.notify_all()
            except Exception as exc:
                logging.getLogger(__name__).error('Queue item %s failed: %s', item_id, exc)
                with self._lock:
                    item['status'] = 'error'
                    item['error'] = 'Could not process photo due to an internal error.'
                    item['completed_at'] = time.time()
                    self._active_item_id = None
                    if appmod.STATE.get('uncertain'):
                        for rem in run['items']:
                            if rem['status'] == 'queued':
                                rem['status'] = 'cancelled'
                    self._cond.notify_all()
            finally:
                # Reclaim temporary numpy / PIL / full-frame buffers between sequential FIFO jobs.
                contents = None
                staged_snap = None
                gc.collect()


def _load_contact_font(size: int = 13, *, bold: bool = False):
    candidates = (
        ('C:/Windows/Fonts/segoeuib.ttf', 'C:/Windows/Fonts/arialbd.ttf')
        if bold
        else ('C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf')
    )
    for fp in candidates:
        try:
            if Path(fp).is_file():
                return ImageFont.truetype(fp, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _decode_panel_image(raw: bytes | None, size: int = 256) -> Image.Image:
    if isinstance(raw, (bytes, bytearray)) and len(raw) > 0:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert('RGB')
                if rgb.size != (size, size):
                    rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
                return rgb
        except Exception:
            pass
    return Image.new('RGB', (size, size), (42, 48, 46))


def _fmt_num(val, digits: int = 2) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return f'{float(val):.{digits}f}'
    return 'n/a'


def _extract_item_diagnostic_row(idx: int, item: dict, *, best_id: str | None) -> dict:
    md = (item.get('result') or {}).get('metadata') if isinstance(item.get('result'), dict) else {}
    md = md if isinstance(md, dict) else {}
    oc = md.get('operating_condition') or {}
    oc_meas = oc.get('measurements') or {}
    r1 = md.get('r1_ffhq_alignment') or {}
    auto_dec = md.get('automatic_preparation') or {}
    prep = md.get('preparation') or {}
    diag = md.get('output_diagnostics') or {}
    b_bv = (diag.get('before') or {}).get('blur_variance')
    p_bv = (diag.get('prepared') or {}).get('blur_variance')
    a_bv = (diag.get('after') or {}).get('blur_variance')
    if p_bv is None:
        p_bv = b_bv

    delta_bv = None
    if isinstance(b_bv, (int, float)) and isinstance(a_bv, (int, float)) and math.isfinite(float(b_bv)) and math.isfinite(float(a_bv)):
        delta_bv = round(float(a_bv) - float(b_bv), 3)

    stages = list(auto_dec.get('applied_stages') or prep.get('applied_stages') or ())
    step2_route = str(auto_dec.get('route') or ('direct' if not stages else ','.join(stages)))
    step2_stages_str = ','.join(str(s) for s in stages) if stages else step2_route
    step2_rollback = bool(auto_dec.get('step2_sharpness_collapse_rollback'))

    align_route = str(r1.get('route') or (
        'clean_fast_path' if auto_dec.get('reason') == 'clean_control_v34_fast_path' else 'none'
    ))
    align_fb_reason = str(r1.get('fallback_reason') or r1.get('skip_reason') or '')

    adv_list = md.get('input_advisories') or []
    adv_codes = list(oc.get('advisory_codes') or [a.get('code') for a in adv_list if isinstance(a, dict) and a.get('code')])
    adv_titles = [str(a.get('title') or a.get('code') or '') for a in adv_list if isinstance(a, dict)]

    native_size = item.get('native_size') or (md.get('geometry') or {}).get('native_size') or [
        oc_meas.get('native_crop_width_px'),
        oc_meas.get('native_crop_height_px'),
    ]
    orig_src_size = (
        (md.get('full_frame_ingestion') or {}).get('original_source_size')
        or item.get('original_source_size')
        or md.get('source_size')
        or native_size
    )
    crop_rect = item.get('picture_crop') or md.get('picture_crop') or md.get('capture_crop')
    crop_size_str = f'{int(crop_rect[2])}x{int(crop_rect[3])}' if isinstance(crop_rect, (list, tuple)) and len(crop_rect) == 4 else (
        f'{int(native_size[0])}x{int(native_size[1])}' if isinstance(native_size, (list, tuple)) and len(native_size) == 2 and native_size[0] else 'n/a'
    )
    native_size_str = (
        f'{int(native_size[0])}x{int(native_size[1])}'
        if isinstance(native_size, (list, tuple)) and len(native_size) == 2 and native_size[0]
        else 'n/a'
    )
    orig_size_str = (
        f'{int(orig_src_size[0])}x{int(orig_src_size[1])}'
        if isinstance(orig_src_size, (list, tuple)) and len(orig_src_size) == 2 and orig_src_size[0]
        else native_size_str
    )

    secs = md.get('seconds')
    if secs is None and item.get('started_at') and item.get('completed_at'):
        secs = max(0.0, float(item['completed_at']) - float(item['started_at']))

    anomalies: list[str] = []
    if item.get('status') == 'error':
        anomalies.append(f"error:{item.get('error') or 'failed'}")
    if 'extreme_blur' in adv_codes or (isinstance(b_bv, (int, float)) and math.isfinite(float(b_bv)) and float(b_bv) < 6.5):
        anomalies.append('severe_blur')
    if 'low_native_resolution' in adv_codes or (
        isinstance(oc_meas.get('native_face_width_px'), (int, float)) and int(oc_meas['native_face_width_px']) <= 23
    ):
        anomalies.append('native_width<=23px')
    if 'screen_moire' in adv_codes:
        anomalies.append('screen_moire')
    if 'behind_glass_glare' in adv_codes:
        anomalies.append('behind_glass_glare')
    if 'crushed_luminance_floor' in adv_codes:
        anomalies.append('crushed_luminance_floor')
    if 'steep_pose' in adv_codes:
        anomalies.append('steep_pose')
    if step2_rollback:
        anomalies.append('step2_sharpness_rollback')
    elif (
        isinstance(b_bv, (int, float)) and isinstance(p_bv, (int, float))
        and math.isfinite(float(b_bv)) and math.isfinite(float(p_bv))
        and float(b_bv) >= 15.0 and float(p_bv) < 0.50 * float(b_bv)
    ):
        anomalies.append('step2_sharpness_drop>50%')
    if align_route == 'unaligned_fallback':
        anomalies.append('unaligned_fallback')
    missing_feats = list(oc.get('missing_features') or ())
    missing_feats_str = '; '.join(f"{mf.get('label')}:{mf.get('status')}" for mf in missing_feats if isinstance(mf, dict))
    if missing_feats:
        anomalies.append(f"missing_features({','.join(str(mf.get('feature')) for mf in missing_feats if isinstance(mf, dict))})")

    tier = str(oc.get('tier') or ('error' if item.get('status') == 'error' else 'optimal'))
    source_name = str(item.get('source_filename') or item.get('face_label') or item['item_id'])
    return {
        'item_number': idx,
        'item_id': item['item_id'],
        'source_filename': source_name,
        'face_label': str(item.get('face_label') or item['item_id']),
        'subject_group': str(item.get('subject_group') or ''),
        'source_type': str(item.get('source_type') or 'picture'),
        'frame_index': item.get('frame_index'),
        'timestamp_sec': item.get('timestamp_sec'),
        'original_source_size': orig_size_str,
        'native_size': native_size_str,
        'crop_size': crop_size_str,
        'sharpness_before': round(float(b_bv), 3) if isinstance(b_bv, (int, float)) and math.isfinite(float(b_bv)) else None,
        'sharpness_prepared': round(float(p_bv), 3) if isinstance(p_bv, (int, float)) and math.isfinite(float(p_bv)) else None,
        'sharpness_after': round(float(a_bv), 3) if isinstance(a_bv, (int, float)) and math.isfinite(float(a_bv)) else None,
        'sharpness_delta': delta_bv,
        'alignment_route': align_route,
        'alignment_fallback_reason': align_fb_reason,
        'step2_route': step2_route,
        'step2_stages': step2_stages_str,
        'prep_preset': str(item.get('prep_preset') or 'auto'),
        'prep_strength': item.get('prep_strength', 3.0),
        'step2_rollback': step2_rollback,
        'operating_tier': tier,
        'advisories': '; '.join(adv_codes) if adv_codes else 'none',
        'advisory_codes': adv_codes,
        'advisory_titles': adv_titles,
        'missing_features': missing_feats_str or 'none',
        'processing_seconds': round(float(secs), 2) if isinstance(secs, (int, float)) and math.isfinite(float(secs)) else None,
        'is_best_frame': bool(best_id is not None and best_id == item['item_id']),
        'status': str(item.get('status') or 'done'),
        'error': str(item.get('error') or ''),
        'anomalies': anomalies,
    }


_SHORT_PREP_LABELS = {
    'auto': 'Auto',
    'none': 'None (Direct)',
    'pixelate_degrid': 'Pixelate + Smooth',
    'gaussian_blur': 'Gaussian Blur',
    'mosaic_pixelation': 'Mosaic Cleanup',
    'lcd_moire_scanlines': 'LCD Stripes',
    'macroblock_deblocking': 'Macroblock Deblock',
    'noise_denoise': 'Noise Denoise',
    'motion_blur': 'Motion Blur',
    'edge_deringing': 'Edge Deringing',
    'gradient_debanding': 'Gradient Debanding',
    'tangent_antialiasing': 'Antialiasing',
    'chroma_debleeding': 'Color Bleeding',
    'low_light_haze_glare': 'Low-Light / Haze',
}


def _short_filter_title(row: dict) -> str:
    preset = str(row.get('prep_preset') or 'auto').strip().lower()
    base = _SHORT_PREP_LABELS.get(preset, preset)
    if preset in ('auto', 'none'):
        return base
    strength = row.get('prep_strength')
    if isinstance(strength, (int, float)) and not isinstance(strength, bool) and math.isfinite(float(strength)):
        return f'{base} ({float(strength):.1f})'
    return base


def _truncate_text(text: str, max_chars: int) -> str:
    s = str(text or '').strip()
    if len(s) <= max_chars:
        return s
    return s[: max(1, max_chars - 3)].rstrip() + '...'


def _wrap_lines(text: str, max_chars: int, max_lines: int = 2) -> list[str]:
    words = str(text or '').strip().split()
    if not words:
        return ['']
    lines: list[str] = []
    cur = ''
    for w in words:
        if len(w) > max_chars:
            if cur:
                lines.append(cur)
                cur = ''
            lines.append(_truncate_text(w, max_chars))
        elif not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur = f'{cur} {w}'
        else:
            lines.append(cur)
            cur = w
        if len(lines) >= max_lines:
            break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if len(lines) == max_lines and len(' '.join(words)) > sum(len(l) for l in lines) + max_lines - 1:
        lines[-1] = _truncate_text(lines[-1], max_chars)
    return lines[:max_lines]


def _render_comparison_table(
    *,
    run_id: str,
    completed_items: list[dict],
    diag_rows_by_id: dict[str, dict],
) -> bytes:
    """Render ONE single unified comparison table PNG for all completed outputs in the ZIP.

    - Single-face multi-filter (2..6 outputs sharing one crop_token): horizontal comparison table
      with Original on the left and each filter's Restored (top) + Prepared (bottom) side-by-side.
    - Multi-face / general batch: single vertical comparison table with Item/Filter & Diagnostics |
      Before | Prepared | Restored (highlighted) and adaptive panel sizing.
    """
    font_title = _load_contact_font(16, bold=True)
    font_head = _load_contact_font(13, bold=True)
    font_body = _load_contact_font(12, bold=False)
    font_small = _load_contact_font(11, bold=True)

    tier_colors = {
        'optimal': (23, 107, 82),
        'advisory': (180, 118, 22),
        'out_of_scope_warning': (176, 54, 42),
        'hard_blocked': (145, 28, 28),
    }

    tokens = [str(it.get('crop_token') or '') for it in completed_items]
    is_single_face_multifilter = (
        2 <= len(completed_items) <= 6
        and bool(tokens[0])
        and len(set(tokens)) == 1
    )

    if is_single_face_multifilter:
        panel = 256
        gap = 12
        pad = 16
        header_h = 56
        col_head_h = 48
        row_lbl_h = 20
        footer_h = 68
        num_cols = len(completed_items) + 1
        sheet_w = pad * 2 + num_cols * panel + (num_cols - 1) * gap
        y_col_head = header_h + 8
        y_row1_lbl = y_col_head + col_head_h + 8
        y_row1_img = y_row1_lbl + row_lbl_h
        y_row2_lbl = y_row1_img + panel + 10
        y_row2_img = y_row2_lbl + row_lbl_h
        y_footer = y_row2_img + panel + 8
        sheet_h = y_footer + footer_h + pad

        canvas = Image.new('RGB', (sheet_w, sheet_h), (18, 26, 24))
        draw = ImageDraw.Draw(canvas)

        first_row = diag_rows_by_id[completed_items[0]['item_id']]
        draw.rectangle([0, 0, sheet_w, header_h], fill=(15, 44, 36))
        draw.text(
            (pad, 10),
            f'Forensic DGP — Single-Face Multi-Filter Comparison Table ({len(completed_items)} Filters)',
            fill=(232, 244, 236),
            font=font_title,
        )
        draw.text(
            (pad, 33),
            _truncate_text(
                f"Run {run_id[:8]}  |  Source: {first_row['source_filename']}  |  Native: {first_row['native_size']}  |  Top row: Restored outputs  |  Bottom row: Prepared inputs",
                148,
            ),
            fill=(186, 212, 198),
            font=font_body,
        )

        # Column 0: Original reference input + summary card
        x0 = pad
        draw.rectangle([x0, y_col_head, x0 + panel - 1, y_col_head + col_head_h - 1], fill=(24, 38, 34), outline=(56, 82, 74), width=1)
        draw.text((x0 + 8, y_col_head + 7), 'Original (Before)', fill=(238, 246, 241), font=font_head)
        draw.text((x0 + 8, y_col_head + 26), f"Native {first_row['native_size']}  |  Raw {_fmt_num(first_row['sharpness_before'])} px^2", fill=(182, 206, 194), font=font_body)
        draw.text((x0 + 2, y_row1_lbl + 2), 'INPUT CROP (256)', fill=(186, 212, 198), font=font_small)
        im_orig = _decode_panel_image((completed_items[0].get('payloads') or {}).get('original-256.png'), panel)
        canvas.paste(im_orig, (x0, y_row1_img))
        draw.rectangle([x0, y_row1_img, x0 + panel - 1, y_row1_img + panel - 1], outline=(82, 114, 104), width=1)

        draw.text((x0 + 2, y_row2_lbl + 2), 'INPUT SUMMARY', fill=(186, 212, 198), font=font_small)
        draw.rectangle([x0, y_row2_img, x0 + panel - 1, y_row2_img + panel - 1], fill=(22, 34, 31), outline=(56, 82, 74), width=1)
        best_row = next((diag_rows_by_id[it['item_id']] for it in completed_items if diag_rows_by_id[it['item_id']]['is_best_frame']), None)
        summary_lines = [
            f"Source: {_truncate_text(first_row['source_filename'], 28)}",
            f"Native: {first_row['native_size']}",
            f"Before Sharpness: {_fmt_num(first_row['sharpness_before'])} px^2",
            f"Tier: {first_row['operating_tier']}",
            f"Route: {_truncate_text(first_row['alignment_route'], 26)}",
            f"Advisories: {_truncate_text(first_row['advisories'], 24)}",
            f"Missing: {_truncate_text(first_row.get('missing_features', 'none'), 25)}",
        ]
        if best_row:
            summary_lines.append('')
            summary_lines.append(f"Best Frame: {_truncate_text(_short_filter_title(best_row), 22)}")
        sy = y_row2_img + 14
        for sline in summary_lines:
            color = (219, 236, 135) if sline.startswith('Best Frame:') else (210, 228, 218)
            draw.text((x0 + 10, sy), sline, fill=color, font=font_small if sline.startswith('Best Frame:') else font_body)
            sy += 24 if sline else 10

        draw.rectangle([x0, y_footer, x0 + panel - 1, y_footer + footer_h - 1], fill=(24, 38, 34), outline=(56, 82, 74), width=1)
        draw.text((x0 + 8, y_footer + 10), 'Compare restored outputs', fill=(219, 236, 135), font=font_small)
        draw.text((x0 + 8, y_footer + 28), 'across columns 1..' + str(len(completed_items)), fill=(182, 206, 194), font=font_body)
        draw.text((x0 + 8, y_footer + 46), 'See restored/ for full PNGs', fill=(154, 184, 170), font=font_body)

        # Columns 1..K: one column per preparation filter
        for idx, item in enumerate(completed_items, start=1):
            row = diag_rows_by_id[item['item_id']]
            payloads = item.get('payloads') or {}
            cx = pad + idx * (panel + gap)
            is_best = bool(row['is_best_frame'])
            hdr_bg = (22, 62, 50) if is_best else (24, 38, 34)
            hdr_border = (110, 231, 183) if is_best else (56, 82, 74)
            draw.rectangle([cx, y_col_head, cx + panel - 1, y_col_head + col_head_h - 1], fill=hdr_bg, outline=hdr_border, width=2 if is_best else 1)
            f_title = _truncate_text(f"{idx:02d}. {_short_filter_title(row)}", 30)
            draw.text((cx + 8, y_col_head + 6), f_title, fill=(244, 250, 246), font=font_head)

            tier = row['operating_tier']
            badge_bg = tier_colors.get(tier, (90, 96, 94))
            badge_txt = f"BEST · {tier.upper()}" if is_best else tier.upper()
            badge_w = min(panel - 16, max(72, len(badge_txt) * 7 + 12))
            draw.rectangle([cx + 8, y_col_head + 25, cx + 8 + badge_w, y_col_head + 43], fill=badge_bg)
            draw.text((cx + 13, y_col_head + 28), _truncate_text(badge_txt, 26), fill=(248, 252, 249), font=font_small)

            draw.text((cx + 2, y_row1_lbl + 2), 'RESTORED (PRIMARY)', fill=(219, 236, 135) if is_best else (164, 222, 198), font=font_small)
            im_after = _decode_panel_image(payloads.get('result.png'), panel)
            canvas.paste(im_after, (cx, y_row1_img))
            draw.rectangle([cx, y_row1_img, cx + panel - 1, y_row1_img + panel - 1], outline=(110, 231, 183) if is_best else (76, 128, 108), width=2 if is_best else 1)

            draw.text((cx + 2, y_row2_lbl + 2), 'PREPARED INPUT', fill=(186, 212, 198), font=font_small)
            im_prep = _decode_panel_image(payloads.get('prepared-256.png') or payloads.get('original-256.png'), panel)
            canvas.paste(im_prep, (cx, y_row2_img))
            draw.rectangle([cx, y_row2_img, cx + panel - 1, y_row2_img + panel - 1], outline=(56, 82, 74), width=1)

            draw.rectangle([cx, y_footer, cx + panel - 1, y_footer + footer_h - 1], fill=(24, 38, 34), outline=hdr_border, width=1)
            draw.text(
                (cx + 8, y_footer + 7),
                f"Sharp: {_fmt_num(row['sharpness_prepared'])} -> {_fmt_num(row['sharpness_after'])} px^2",
                fill=(232, 244, 236),
                font=font_small,
            )
            draw.text(
                (cx + 8, y_footer + 27),
                _truncate_text(f"Route: {row['alignment_route']}", 34),
                fill=(182, 206, 194),
                font=font_body,
            )
            draw.text(
                (cx + 8, y_footer + 46),
                _truncate_text(f"Adv: {row['advisories']}", 34),
                fill=(154, 184, 170),
                font=font_body,
            )

        buf = io.BytesIO()
        canvas.save(buf, format='PNG', optimize=True)
        return buf.getvalue()

    # Multi-face / general single-image vertical comparison table
    n_items = len(completed_items)
    panel = 256 if n_items <= 10 else (192 if n_items <= 24 else 144)
    info_w = 296
    gap = 12
    pad = 16
    header_h = 54
    col_bar_h = 28
    row_pad = 12
    row_h = panel + row_pad
    sheet_w = pad * 2 + info_w + panel * 3 + gap * 3
    sheet_h = max(400, header_h + col_bar_h + n_items * row_h + pad)

    canvas = Image.new('RGB', (sheet_w, sheet_h), (18, 26, 24))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, sheet_w, header_h], fill=(15, 44, 36))
    draw.text(
        (pad, 10),
        f'Forensic DGP — Restoration Comparison Table ({n_items} {"Output" if n_items == 1 else "Outputs"})',
        fill=(232, 244, 236),
        font=font_title,
    )
    draw.text(
        (pad, 32),
        f'Run {run_id[:8]}  |  Columns: Item & Diagnostics / Before / Prepared / Restored (Primary)',
        fill=(186, 212, 198),
        font=font_body,
    )

    col_y = header_h + 7
    x_info = pad
    x_before = x_info + info_w + gap
    x_prep = x_before + panel + gap
    x_after = x_prep + panel + gap
    draw.text((x_info + 4, col_y), 'Item / Filter & Diagnostics', fill=(186, 212, 198), font=font_small)
    draw.text((x_before + 4, col_y), 'Before (Original)', fill=(186, 212, 198), font=font_small)
    draw.text((x_prep + 4, col_y), 'Prepared Input', fill=(186, 212, 198), font=font_small)
    draw.text((x_after + 4, col_y), 'Restored (Primary)', fill=(219, 236, 135), font=font_small)

    prev_token = None
    for idx, item in enumerate(completed_items, start=1):
        row = diag_rows_by_id[item['item_id']]
        payloads = item.get('payloads') or {}
        y0 = header_h + col_bar_h + (idx - 1) * row_h
        cur_token = str(item.get('crop_token') or '')
        if idx > 1 and cur_token and prev_token and cur_token != prev_token:
            draw.line([(pad, y0 - 6), (sheet_w - pad, y0 - 6)], fill=(70, 128, 108), width=2)
        prev_token = cur_token

        is_best = bool(row['is_best_frame'])
        tier = row['operating_tier']
        card_bg = (22, 46, 39) if is_best else (24, 38, 34)
        card_border = (110, 231, 183) if is_best else (56, 82, 74)
        draw.rectangle([x_info, y0, x_info + info_w - 1, y0 + panel - 1], fill=card_bg, outline=card_border, width=2 if is_best else 1)

        badge_bg = tier_colors.get(tier, (90, 96, 94))
        badge_txt = f"BEST · {tier.upper()}" if is_best else tier.upper()
        badge_w = min(info_w - 78, max(72, len(badge_txt) * 7 + 12))
        draw.text((x_info + 10, y0 + 9), f'#{idx:02d}', fill=(219, 236, 135), font=font_head)
        draw.rectangle([x_info + info_w - badge_w - 8, y0 + 7, x_info + info_w - 8, y0 + 25], fill=badge_bg)
        draw.text((x_info + info_w - badge_w - 3, y0 + 10), _truncate_text(badge_txt, 24), fill=(248, 252, 249), font=font_small)

        ly = y0 + 30
        label_lines = _wrap_lines(row['face_label'] or row['source_filename'], 34, max_lines=2)
        for ll in label_lines:
            draw.text((x_info + 10, ly), ll, fill=(240, 248, 242), font=font_head)
            ly += 17
        meta_lines = [
            f"Filter: {_truncate_text(_short_filter_title(row), 28)}",
            f"Native: {row['native_size']}  |  {row['alignment_route']}",
            f"Sharp: {_fmt_num(row['sharpness_before'])} -> {_fmt_num(row['sharpness_prepared'])} -> {_fmt_num(row['sharpness_after'])}",
        ]
        if panel >= 192:
            meta_lines.append(f"Adv: {_truncate_text(row['advisories'], 30)}")
            if row.get('source_filename') and row['source_filename'] != row['face_label']:
                meta_lines.append(f"File: {_truncate_text(row['source_filename'], 30)}")
        line_step = 18 if panel >= 192 else 15
        for ml in meta_lines:
            if ly + 14 > y0 + panel - 4:
                break
            draw.text((x_info + 10, ly), ml, fill=(182, 206, 194), font=font_body)
            ly += line_step

        im_before = _decode_panel_image(payloads.get('original-256.png'), panel)
        im_prep = _decode_panel_image(payloads.get('prepared-256.png') or payloads.get('original-256.png'), panel)
        im_after = _decode_panel_image(payloads.get('result.png'), panel)
        for px, img_panel, border_col, border_w in (
            (x_before, im_before, (56, 82, 74), 1),
            (x_prep, im_prep, (56, 82, 74), 1),
            (x_after, im_after, (110, 231, 183) if is_best else (76, 132, 112), 2 if is_best else 1),
        ):
            canvas.paste(img_panel, (px, y0))
            draw.rectangle([px, y0, px + panel - 1, y0 + panel - 1], outline=border_col, width=border_w)

    buf = io.BytesIO()
    canvas.save(buf, format='PNG', optimize=True)
    return buf.getvalue()


def _build_diagnostic_reports(
    *,
    run_id: str,
    settings: dict,
    rows: list[dict],
) -> tuple[bytes, bytes]:
    """Generate diagnostic_summary.md and diagnostic_summary.csv with Needs Review / Anomalies triage."""
    csv_fields = [
        'item_number',
        'item_id',
        'source_filename',
        'face_label',
        'subject_group',
        'source_type',
        'frame_index',
        'timestamp_sec',
        'original_source_size',
        'native_size',
        'crop_size',
        'sharpness_before',
        'sharpness_prepared',
        'sharpness_after',
        'sharpness_delta',
        'alignment_route',
        'alignment_fallback_reason',
        'step2_route',
        'step2_stages',
        'prep_preset',
        'prep_strength',
        'step2_rollback',
        'operating_tier',
        'advisories',
        'missing_features',
        'processing_seconds',
        'is_best_frame',
        'status',
        'anomalies',
        'error',
    ]
    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=csv_fields, lineterminator='\n')
    writer.writeheader()
    for r in rows:
        out_r = {k: r.get(k) for k in csv_fields}
        out_r['anomalies'] = '; '.join(r.get('anomalies') or ())
        out_r = {k: _csv_safe_cell(out_r[k]) for k in csv_fields}
        writer.writerow(out_r)
    csv_bytes = csv_buf.getvalue().encode('utf-8')

    md_lines = [
        f'# Forensic DGP — Collective Diagnostic Summary (`run_{run_id[:8]}`)',
        '',
        f"- **Completed / Tracked Items:** {sum(1 for r in rows if r['status'] == 'done')} / {len(rows)}",
        f"- **Restoration Mode:** `{_md_cell(settings.get('restoration', 'auto'))}` | **Model:** `{_md_cell(settings.get('model', 'v3'))}` | **Periodic Filter Enabled:** `{settings.get('apply_periodic_filter', True)}`",
        '',
        '## Complete Item Triage Table',
        '',
        '| # | Filename / Label | Frame / Time | Orig -> Native (Crop) | Sharpness (Before -> Prep -> After, Delta) | Alignment Route (Reason) | Step 2 Stages | Tier | Advisories | Missing Features | Sec | Best |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for r in rows:
        ts_txt = format_timestamp_label(r['timestamp_sec']) if r['timestamp_sec'] is not None else '-'
        fr_txt = f"F{r['frame_index']} ({ts_txt})" if r['frame_index'] is not None else ts_txt
        size_txt = f"{r['original_source_size']} -> {r['native_size']} ({r['crop_size']})"
        sharp_txt = (
            f"{_fmt_num(r['sharpness_before'])} -> {_fmt_num(r['sharpness_prepared'])} -> "
            f"{_fmt_num(r['sharpness_after'])} (Δ {_fmt_num(r['sharpness_delta'])})"
        )
        route_txt = _md_cell(r['alignment_route'] + (f" ({r['alignment_fallback_reason']})" if r['alignment_fallback_reason'] else ''))
        s2_txt = _md_cell(r['step2_stages'] + (' [ROLLBACK]' if r['step2_rollback'] else ''))
        sec_txt = _fmt_num(r['processing_seconds'])
        best_txt = 'BEST' if r['is_best_frame'] else ''
        md_lines.append(
            f"| {r['item_number']:02d} | {_md_cell(r['source_filename'])} | {_md_cell(fr_txt)} | {_md_cell(size_txt)} | {_md_cell(sharp_txt)} | "
            f"{route_txt} | {s2_txt} | `{_md_cell(r['operating_tier'])}` | {_md_cell(r['advisories'])} | {_md_cell(r.get('missing_features', 'none'))} | {sec_txt} | {best_txt} |"
        )

    flagged = [r for r in rows if r.get('anomalies')]
    md_lines.extend(['', '## Needs Review / Anomalies', ''])
    if not flagged:
        md_lines.append('No anomalies flagged across this batch (all items met optimal conditions without fallback or rollback).')
    else:
        md_lines.append(f'Flagged **{len(flagged)}** of **{len(rows)}** items requiring reviewer attention:')
        md_lines.append('')
        for r in flagged:
            md_lines.append(
                f"- **Item {r['item_number']:02d} (`{_md_cell(r['source_filename'])}`)** — "
                f"Flags: `{_md_cell(', '.join(r['anomalies']))}` | Tier: `{_md_cell(r['operating_tier'])}` | "
                f"Sharpness: `{_fmt_num(r['sharpness_before'])} -> {_fmt_num(r['sharpness_prepared'])} -> {_fmt_num(r['sharpness_after'])}` | "
                f"Route: `{_md_cell(r['alignment_route'])}`"
            )
    md_lines.append('')
    md_bytes = '\n'.join(md_lines).encode('utf-8')
    return md_bytes, csv_bytes


def _decode_optional_json(raw) -> dict | None:
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return None
    try:
        parsed = json.loads(bytes(raw).decode('utf-8'))
        return parsed if isinstance(parsed, dict) else {'value': parsed}
    except Exception:
        return None


def build_multi_item_audit_zip(
    *,
    run_id: str,
    created_at: float,
    settings: dict,
    completed_items: list[dict],
    all_items: list[dict] | None = None,
) -> bytes:
    """Bundle all completed items into a compact, zero-duplication Audit ZIP:
      - comparison_table.png        (single unified visual comparison table for all outputs)
      - restored/01_<label>.png     (direct flat folder of restored PNGs, with _BEST suffix on winner)
      - audit/01_<label>/           (before.png, prepared.png, consolidated record.json)
      - diagnostic_summary.csv/.md  (tabular metrics + anomalies triage)
      - manifest.json               (SHA-256 integrity manifest covering every file)
    """
    best_id, ranking = rank_completed_items(completed_items)
    score_by_id = {row['item_id']: row['score'] for row in ranking}

    archive_files: OrderedDict[str, bytes] = OrderedDict()
    manifest_items = []
    manifest_files: dict[str, dict] = {}

    def _add_file(arc_name: str, raw_b: bytes) -> dict:
        archive_files[arc_name] = raw_b
        pin = {'bytes': len(raw_b), 'sha256': _sha256(raw_b)}
        manifest_files[arc_name] = pin
        return pin

    diag_rows_by_id: dict[str, dict] = {}
    for idx, item in enumerate(completed_items, start=1):
        diag_row = _extract_item_diagnostic_row(idx, item, best_id=best_id)
        diag_rows_by_id[item['item_id']] = diag_row

    # 1) Single unified comparison table image right at root.
    comparison_table_name = 'comparison_table.png'
    if completed_items:
        table_bytes = _render_comparison_table(
            run_id=run_id,
            completed_items=completed_items,
            diag_rows_by_id=diag_rows_by_id,
        )
        _add_file(comparison_table_name, table_bytes)

    # 2) Flat restored/ folder + compact audit/ per-item evidence (zero duplicated PNGs).
    for idx, item in enumerate(completed_items, start=1):
        diag_row = diag_rows_by_id[item['item_id']]
        payloads = item.get('payloads') or {}
        md = (item.get('result') or {}).get('metadata') or {}
        is_best = bool(best_id is not None and best_id == item['item_id'])
        item_slug = _slug(item.get('face_label') or item['item_id'])
        best_suffix = '_BEST' if is_best else ''

        restored_path = f'restored/{idx:02d}_{item_slug}{best_suffix}.png'
        audit_folder = f'audit/{idx:02d}_{item_slug}'
        item_file_refs: dict[str, dict] = {}

        after_raw = payloads.get('result.png')
        if isinstance(after_raw, (bytes, bytearray)) and len(after_raw) > 0:
            pin = _add_file(restored_path, bytes(after_raw))
            item_file_refs['restored'] = {'path': restored_path, **pin}

        before_raw = payloads.get('original-256.png')
        if isinstance(before_raw, (bytes, bytearray)) and len(before_raw) > 0:
            arc_before = f'{audit_folder}/before.png'
            pin = _add_file(arc_before, bytes(before_raw))
            item_file_refs['before'] = {'path': arc_before, **pin}

        prep_raw = payloads.get('prepared-256.png') or before_raw
        if isinstance(prep_raw, (bytes, bytearray)) and len(prep_raw) > 0:
            arc_prep = f'{audit_folder}/prepared.png'
            pin = _add_file(arc_prep, bytes(prep_raw))
            item_file_refs['prepared'] = {'path': arc_prep, **pin}

        advisory_banner = ' | '.join(t for t in diag_row['advisory_titles'] if t)
        inferred_group = 'out_of_scope' if diag_row['operating_tier'] in ('out_of_scope_warning', 'hard_blocked') else 'standard'
        record_payload = {
            'item_number': idx,
            'item_id': item['item_id'],
            'order_index': int(item.get('order_index', idx - 1)),
            'face_label': diag_row['face_label'],
            'source_filename': diag_row['source_filename'],
            'source_type': item.get('source_type'),
            'subject_group': item.get('subject_group') or '',
            'group': inferred_group,
            'frame_index': item.get('frame_index'),
            'timestamp_sec': item.get('timestamp_sec'),
            'prep_preset': diag_row['prep_preset'],
            'prep_strength': diag_row['prep_strength'],
            'operating_tier': diag_row['operating_tier'],
            'advisory_codes': diag_row['advisory_codes'],
            'advisory_banner': advisory_banner,
            'alignment_route': diag_row['alignment_route'],
            'is_best_frame': is_best,
            'best_frame_score': score_by_id.get(item['item_id']),
            'restored_path': restored_path,
            'restoration': _decode_optional_json(payloads.get('restoration.json')) or md,
            'automatic_decision': _decode_optional_json(payloads.get('automatic-decision.json')),
            'processing': _decode_optional_json(payloads.get('processing.json')),
            'capture': _decode_optional_json(payloads.get('capture/metadata.json')),
        }
        arc_record = f'{audit_folder}/record.json'
        rec_pin = _add_file(arc_record, _canonical_json(record_payload))
        item_file_refs['record'] = {'path': arc_record, **rec_pin}

        manifest_items.append({
            'item_id': item['item_id'],
            'order_index': int(item.get('order_index', idx - 1)),
            'folder': audit_folder,
            'restored_file': restored_path,
            'source_type': item.get('source_type'),
            'source_filename': diag_row['source_filename'],
            'frame_index': item.get('frame_index'),
            'timestamp_sec': item.get('timestamp_sec'),
            'face_label': item.get('face_label'),
            'subject_group': item.get('subject_group') or '',
            'prep_preset': diag_row['prep_preset'],
            'prep_strength': diag_row['prep_strength'],
            'bbox': item.get('bbox'),
            'landmarks_5pt': item.get('landmarks_5pt'),
            'operating_condition': md.get('operating_condition'),
            'r1_ffhq_alignment': md.get('r1_ffhq_alignment'),
            'output_diagnostics': md.get('output_diagnostics'),
            'best_frame_score': score_by_id.get(item['item_id']),
            'is_best_frame': is_best,
            'files': item_file_refs,
        })

    # 3) Compact diagnostic summary CSV + MD (including any failed items from all_items).
    all_diag_rows = [diag_rows_by_id[it['item_id']] for it in completed_items]
    if all_items:
        next_num = len(all_diag_rows) + 1
        for extra in all_items:
            if extra['item_id'] not in diag_rows_by_id:
                all_diag_rows.append(_extract_item_diagnostic_row(next_num, extra, best_id=best_id))
                next_num += 1
    diag_md_bytes, diag_csv_bytes = _build_diagnostic_reports(
        run_id=run_id,
        settings=settings,
        rows=all_diag_rows,
    )
    _add_file('diagnostic_summary.md', diag_md_bytes)
    _add_file('diagnostic_summary.csv', diag_csv_bytes)

    manifest = {
        'policy': 'forensic-dgp-multi-frame-audit-v1',
        'layout': 'compact-v2',
        'run_id': run_id,
        'created_at_epoch': round(float(created_at), 3),
        'settings': settings,
        'completed_count': len(completed_items),
        'best_item_id': best_id,
        'best_frame_ranking': ranking,
        'comparison_table': comparison_table_name if completed_items else None,
        'restored_dir': 'restored/',
        'diagnostic_reports': ['diagnostic_summary.md', 'diagnostic_summary.csv'],
        'items': manifest_items,
        'sha256_manifest': manifest_files,
    }
    archive_files['manifest.json'] = _canonical_json(manifest)

    total_uncompressed = sum(len(v) for v in archive_files.values())
    if total_uncompressed > MAX_MULTI_BUNDLE_BYTES:
        raise ValueError('Multi-item Audit ZIP exceeds 96 MiB limit.')

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for arc_name, raw_b in archive_files.items():
            zf.writestr(arc_name, raw_b)
    if buf.tell() > MAX_MULTI_BUNDLE_BYTES:
        raise ValueError('Compressed multi-item Audit ZIP exceeds 96 MiB limit.')
    return buf.getvalue()


QUEUE_MANAGER = RestorationQueueManager()


def is_queue_busy() -> bool:
    return QUEUE_MANAGER.is_busy()


def register(app) -> None:
    if getattr(app, '_queue_api_registered', False):
        return
    app._queue_api_registered = True

    from . import app as appmod

    @app.post('/face/restoration/queue/stage')
    async def queue_stage(
        request: Request,
        file: UploadFile = File(...),
        source_type: Annotated[str, Form()] = 'picture',
        frame_index: Annotated[int | None, Form()] = None,
        timestamp_sec: Annotated[float | None, Form()] = None,
        face_label: Annotated[str, Form()] = '',
        face_number: Annotated[int, Form()] = 1,
        bbox: Annotated[str, Form()] = '',
        picture_crop: Annotated[str, Form()] = '',
        landmarks_5pt: Annotated[str, Form()] = '',
        subject_group: Annotated[str, Form()] = '',
        capture_id: Annotated[str, Form()] = '',
    ):
        appmod._enforce_same_origin_post(request)
        owner = None
        if capture_id:
            from .capture_api import _guard
            owner = _guard(request)
        contents = await file.read(MAX_UPLOAD_BYTES + 1)

        def execute():
            try:
                parsed_bbox = _parse_optional_bbox(bbox)
                parsed_crop = appmod.picture_rectangle(picture_crop) if picture_crop else None
                parsed_lms = _parse_optional_landmarks(landmarks_5pt)
                return QUEUE_MANAGER.stage_crop(
                    contents,
                    source_type=source_type,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    face_label=face_label,
                    face_number=face_number,
                    bbox=parsed_bbox,
                    picture_crop=parsed_crop,
                    landmarks_5pt=parsed_lms,
                    subject_group=subject_group,
                    capture_id=capture_id,
                    capture_owner=owner,
                    source_filename=getattr(file, 'filename', '') or '',
                )
            except HTTPException:
                raise
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except (RuntimeError, OSError) as exc:
                logging.getLogger(__name__).error('Queue stage failed: %s', exc)
                raise HTTPException(503, 'Service temporarily unavailable.') from exc

        return await run_in_threadpool(execute)

    @app.post('/face/restoration/queue/stage-batch')
    async def queue_stage_batch(
        request: Request,
        files: list[UploadFile] = File(...),
        subject_group: Annotated[str, Form()] = '',
    ):
        appmod._enforce_same_origin_post(request)
        if not files:
            raise HTTPException(422, 'Select at least one PNG or JPEG photo.')
        if len(files) > MAX_ITEMS_PER_RUN:
            raise HTTPException(422, f'Batch photo upload accepts at most {MAX_ITEMS_PER_RUN} photos at once.')

        photo_uploads: list[tuple[str, bytes]] = []
        total_bytes = 0
        for f in files:
            raw = await f.read(MAX_UPLOAD_BYTES + 1)
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, 'An uploaded photo exceeds the 10 MiB limit.')
            total_bytes += len(raw)
            if total_bytes > MAX_BATCH_TOTAL_BYTES:
                raise HTTPException(413, 'Total batch upload size exceeds the 128 MiB limit.')
            photo_uploads.append((getattr(f, 'filename', '') or '', raw))

        def execute():
            try:
                return QUEUE_MANAGER.stage_batch_photos(photo_uploads, subject_group=subject_group)
            except HTTPException:
                raise
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except (RuntimeError, OSError) as exc:
                logging.getLogger(__name__).error('Queue stage-batch failed: %s', exc)
                raise HTTPException(503, 'Service temporarily unavailable.') from exc

        return await run_in_threadpool(execute)

    @app.post('/face/restoration/queue/enqueue')
    async def queue_enqueue(request: Request, body: EnqueueRequest):
        appmod._enforce_same_origin_post(request)

        def execute():
            try:
                return QUEUE_MANAGER.enqueue_items(body)
            except HTTPException:
                raise
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

        return await run_in_threadpool(execute)

    @app.get('/face/restoration/queue/active')
    def queue_active(request: Request, include_results: bool = False):
        appmod._enforce_local_host(request)
        return JSONResponse(
            QUEUE_MANAGER.get_active_run_status(include_results=include_results),
            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'},
        )

    @app.get('/face/restoration/queue/{run_id}/status')
    def queue_status(request: Request, run_id: str, include_results: bool = False):
        appmod._enforce_local_host(request)
        return JSONResponse(
            QUEUE_MANAGER.get_run_status(run_id, include_results=include_results),
            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'},
        )

    @app.get('/face/restoration/queue/{run_id}/items/{item_id}')
    def queue_item_result(request: Request, run_id: str, item_id: str):
        appmod._enforce_local_host(request)
        return JSONResponse(
            QUEUE_MANAGER.get_item_result(run_id, item_id),
            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'},
        )

    @app.delete('/face/restoration/queue/{run_id}/items/{item_id}')
    def queue_remove_item(request: Request, run_id: str, item_id: str):
        appmod._enforce_same_origin_post(request)
        return JSONResponse(
            QUEUE_MANAGER.remove_item(run_id, item_id),
            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'},
        )

    @app.post('/face/restoration/queue/{run_id}/cancel-pending')
    def queue_cancel_pending(request: Request, run_id: str):
        appmod._enforce_same_origin_post(request)
        return JSONResponse(
            QUEUE_MANAGER.cancel_pending(run_id),
            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'},
        )

    @app.get('/face/restoration/queue/{run_id}/bundle')
    def queue_bundle(request: Request, run_id: str):
        appmod._enforce_local_host(request)
        try:
            zip_bytes, filename = QUEUE_MANAGER.build_run_bundle(run_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return Response(
            zip_bytes,
            media_type='application/zip',
            headers={
                'Content-Disposition': f'attachment; filename="{filename}"',
                'Cache-Control': 'no-store',
                'X-Content-Type-Options': 'nosniff',
            },
        )
