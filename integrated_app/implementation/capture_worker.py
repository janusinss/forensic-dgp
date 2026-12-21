"""Disposable RTSP reader or frozen-frame face detector."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
import time

YUNET_MODEL = Path(__file__).with_name('assets') / 'face_detection_yunet_2023mar.onnx'
YUNET_SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
MAX_SCAN_SIDE = 1600
AUTO_CROP_MARGIN_RATIO = 0.32
_SCRFD_MODULE_CACHE = None

def main():
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|protocol_whitelist;rtsp,rtp,tcp|timeout;5000000'
    import cv2
    cfg = json.loads(sys.stdin.buffer.readline(8192))
    cap = cv2.VideoCapture(cfg['url'], cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    try:
        if not cap.isOpened():
            return 1
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if not ok or frame is None:
                return 1
            h, w = frame.shape[:2]
            if w < 1 or h < 1 or max(w, h) > 4096 or w * h > 8388608:
                return 1
            ok, png = cv2.imencode('.png', frame)
            if not ok or len(png) > 24 * 1024 * 1024:
                return 1
            sys.stdout.buffer.write(struct.pack('!I', len(png)))
            sys.stdout.buffer.write(png.tobytes())
            sys.stdout.buffer.flush()
            time.sleep(0.25)
    finally:
        cap.release()
    return 0

def native_face_boxes(rows, original_size, detector_size):
    if rows is None:
        return []
    width, height = original_size
    detector_width, detector_height = detector_size
    scale_x, scale_y = width / detector_width, height / detector_height
    boxes = []
    for row in rows:
        x, y, box_width, box_height = map(float, row[:4])
        right, bottom = x + box_width, y + box_height
        if not all(map(math.isfinite, (x, y, right, bottom))) or min(box_width, box_height) <= 0:
            continue
        left = max(0, math.floor(x * scale_x))
        top = max(0, math.floor(y * scale_y))
        right = min(width, math.ceil(right * scale_x))
        bottom = min(height, math.ceil(bottom * scale_y))
        if min(right - left, bottom - top) < 16:
            continue
        boxes.append([left, top, right - left, bottom - top])
        if len(boxes) == 100:
            break
    return boxes


def checked_model():
    with YUNET_MODEL.open('rb') as source:
        model = source.read(232590)
    if hashlib.sha256(model).hexdigest() != YUNET_SHA256:
        raise RuntimeError('The YuNet face detector file does not match the bundled model.')
    return model


def _valid_face_landmarks(row_scaled, bw, bh):
    """Validate 5-point YuNet landmarks against face box proportions."""
    if row_scaled is None or len(row_scaled) < 14:
        return False
    bx, by = float(row_scaled[0]), float(row_scaled[1])
    bw, bh = float(bw), float(bh)
    if not all(map(math.isfinite, (bx, by, bw, bh))) or min(bw, bh) <= 0:
        return False
    pts = []
    for idx in range(5):
        px = float(row_scaled[4 + 2 * idx])
        py = float(row_scaled[5 + 2 * idx])
        if not (math.isfinite(px) and math.isfinite(py)):
            return False
        nx, ny = (px - bx) / bw, (py - by) / bh
        if not (-0.20 <= nx <= 1.20 and -0.20 <= ny <= 1.20):
            return False
        pts.append((px, py))
    re, le, nose, rm, lm = pts
    d_eye = math.hypot(le[0] - re[0], le[1] - re[1])
    emx, emy = 0.5 * (re[0] + le[0]), 0.5 * (re[1] + le[1])
    mmx, mmy = 0.5 * (rm[0] + lm[0]), 0.5 * (rm[1] + lm[1])
    d_em = math.hypot(mmx - emx, mmy - emy)
    min_b, max_b = min(bw, bh), max(bw, bh)
    if d_eye <= 0 or d_em <= 0:
        return False
    if not (0.14 * min_b <= d_eye <= 0.78 * max_b):
        return False
    if not (0.18 * min_b <= d_em <= 0.75 * max_b):
        return False
    if d_em < 0.32 * d_eye or d_eye < 0.25 * d_em:
        return False
    band_lo = min(emy, mmy) - 0.15 * d_em
    band_hi = max(emy, mmy) + 0.15 * d_em
    return band_lo <= nose[1] <= band_hi


def _padded_face_crop(box, img_w, img_h, max_side=1600):
    """Compute the +32% margin (-15% zoom-out) face crop rectangle bounded inside the image."""
    x, y, w, h = map(int, box)
    img_w, img_h = int(img_w), int(img_h)
    margin = int(max(w, h) * AUTO_CROP_MARGIN_RATIO + 0.5)
    left = max(0, x - margin)
    top = max(0, y - margin)
    right = min(img_w, x + w + margin)
    bottom = min(img_h, y + h + margin)
    return [left, top, min(max_side, right - left), min(max_side, bottom - top)]


def _box_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[0] + a[2], b[0] + b[2])
    iy2 = min(a[1] + a[3], b[1] + b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _box_intersection_area(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[0] + a[2], b[0] + b[2])
    iy2 = min(a[1] + a[3], b[1] + b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def _plausible_relaxed_face_patch(frame, left_f, top_f, right_f, bottom_f):
    """Reject uniform shadows, flat panels, and high-frequency striped grids in relaxed Pass 2."""
    import numpy as np

    dh, dw = frame.shape[:2]
    x0 = max(0, min(dw - 1, int(math.floor(left_f))))
    y0 = max(0, min(dh - 1, int(math.floor(top_f))))
    x1 = max(x0 + 1, min(dw, int(math.ceil(right_f))))
    y1 = max(y0 + 1, min(dh, int(math.ceil(bottom_f))))
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0 or min(patch.shape[:2]) < 8:
        return False
    gray = patch.astype(np.float32).mean(axis=2)
    if float(gray.std()) < 8.0:
        return False
    gx = float(np.abs(np.diff(gray, axis=1)).mean())
    gy = float(np.abs(np.diff(gray, axis=0)).mean())
    if max(gx, gy) < 1.5:
        return False
    # Reject strongly 1D striped/ticket-machine textures where one axis overwhelms the other.
    if max(gx, gy) > 4.5 * max(0.5, min(gx, gy)):
        return False
    return True


def _collect_records(
    detector,
    frame,
    original_size,
    threshold,
    pass_bias,
    relaxed_landmarks=False,
    pass_idx=0,
):
    det_height, det_width = frame.shape[:2]
    detector.setInputSize((int(det_width), int(det_height)))
    detector.setScoreThreshold(float(threshold))
    _, rows = detector.detect(frame)
    if rows is None:
        return []
    width, height = original_size
    scale_x, scale_y = width / det_width, height / det_height
    records = []
    for row in rows:
        if len(row) < 15:
            continue
        x, y, box_w, box_h = map(float, row[:4])
        raw_score = float(row[14])
        right, bottom = x + box_w, y + box_h
        if not all(map(math.isfinite, (x, y, right, bottom, raw_score))) or min(box_w, box_h) <= 0:
            continue
        left = max(0, math.floor(x * scale_x))
        top = max(0, math.floor(y * scale_y))
        right_i = min(width, math.ceil(right * scale_x))
        bottom_i = min(height, math.ceil(bottom * scale_y))
        bw_i, bh_i = right_i - left, bottom_i - top
        if min(bw_i, bh_i) < 16:
            continue
        row_scaled = [x * scale_x, y * scale_y, box_w * scale_x, box_h * scale_y]
        landmarks = []
        for idx in range(5):
            lx = float(row[4 + 2 * idx]) * scale_x
            ly = float(row[5 + 2 * idx]) * scale_y
            row_scaled.extend((lx, ly))
            landmarks.append([round(lx, 1), round(ly, 1)])
        valid_lm = _valid_face_landmarks(row_scaled, row_scaled[2], row_scaled[3])
        if not valid_lm:
            aspect = bw_i / max(1.0, float(bh_i))
            if not (
                relaxed_landmarks
                and raw_score >= 0.50
                and 0.60 <= aspect <= 1.38
                and _plausible_relaxed_face_patch(frame, x, y, right, bottom)
            ):
                continue
        re_pt, le_pt = landmarks[0], landmarks[1]
        roll_deg = round(math.degrees(math.atan2(le_pt[1] - re_pt[1], le_pt[0] - re_pt[0])), 2)
        if not math.isfinite(roll_deg):
            roll_deg = 0.0
        box = [left, top, bw_i, bh_i]
        crop = _padded_face_crop(box, width, height)
        records.append({
            'box': box,
            'crop': crop,
            'score': raw_score,
            'landmarks': landmarks,
            'roll_deg': roll_deg,
            '_priority': raw_score + pass_bias,
            '_pass': pass_idx,
            '_relaxed': not valid_lm,
        })
    return records


def _load_scrfd_detector():
    """Load sibling scrfd_detector cleanly under package import, CLI script, or runpy.run_path."""
    global _SCRFD_MODULE_CACHE
    if __package__:
        try:
            from . import scrfd_detector
            return scrfd_detector
        except ImportError:
            pass
    for mod_name in ('implementation.scrfd_detector', 'scrfd_detector'):
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return existing
    if _SCRFD_MODULE_CACHE is not None:
        return _SCRFD_MODULE_CACHE
    try:
        sibling = Path(__file__).with_name('scrfd_detector.py')
        info = sibling.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024 or not stat.S_ISREG(info.st_mode):
            return None
        spec = importlib.util.spec_from_file_location('scrfd_detector', str(sibling))
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SCRFD_MODULE_CACHE = module
        sys.modules.setdefault('scrfd_detector', module)
        return module
    except (ImportError, OSError, RuntimeError, ValueError, TypeError):
        return None


def _scan_scrfd_records(image):
    """Run SCRFD-2.5GF primary detector when available, returning None on backend failure."""
    mod = _load_scrfd_detector()
    if mod is None:
        return None
    fn = getattr(mod, 'scan_scrfd_face_records', None)
    if fn is None:
        return None
    return fn(image)


def _record_has_valid_landmarks(rec):
    box = rec.get('box')
    lms = rec.get('landmarks')
    if not (isinstance(box, (list, tuple)) and len(box) == 4 and isinstance(lms, (list, tuple)) and len(lms) == 5):
        return False
    row = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
    for pt in lms:
        if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
            return False
        row.extend((float(pt[0]), float(pt[1])))
    return _valid_face_landmarks(row, float(box[2]), float(box[3]))


def _refine_scrfd_roll_jitter(image, scrfd_records):
    """Guard tiny (<42px), occluded, or coarse-mosaic SCRFD landmark/roll jitter via YuNet cross-check."""
    if not scrfd_records:
        return scrfd_records
    flagged = []
    for idx, rec in enumerate(scrfd_records):
        roll = float(rec.get('roll_deg', 0.0))
        bw, bh = int(rec['box'][2]), int(rec['box'][3])
        valid_lm = _record_has_valid_landmarks(rec)
        score = float(rec.get('score', 0.0))
        high_roll = abs(roll) > 14.0 and (min(bw, bh) < 42 or not valid_lm or score < 0.85)
        low_conf = score < 0.72
        if high_roll or low_conf:
            flagged.append((idx, valid_lm, min(bw, bh), high_roll, low_conf))
    if not flagged:
        return scrfd_records

    yunet_errors = [ImportError, OSError, RuntimeError, ValueError]
    try:
        import cv2 as _cv2_mod
        _cv2_err = getattr(_cv2_mod, 'error', None)
        if isinstance(_cv2_err, type) and issubclass(_cv2_err, Exception) and _cv2_err not in yunet_errors:
            yunet_errors.append(_cv2_err)
    except ImportError:
        pass
    try:
        yunet_records = _scan_yunet_face_records(image)
    except tuple(yunet_errors):
        yunet_records = []
    refined = [dict(r) for r in scrfd_records]
    for idx, valid_lm, min_side, high_roll, low_conf in flagged:
        rec = refined[idx]
        roll = float(rec.get('roll_deg', 0.0))
        sc_score = float(rec.get('score', 0.0))
        best_yn = None
        best_iou = 0.0
        for yn in yunet_records:
            iou = _box_iou(rec['box'], yn['box'])
            if iou >= 0.45 and iou > best_iou:
                best_iou = iou
                best_yn = yn
        if best_yn is not None:
            yn_roll = float(best_yn.get('roll_deg', 0.0))
            yn_score = float(best_yn.get('score', 0.0))
            yn_valid_lm = _record_has_valid_landmarks(best_yn)
            if low_conf and yn_valid_lm and yn_score >= sc_score + 0.15:
                rec['box'] = best_yn['box']
                rec['crop'] = best_yn['crop']
                rec['score'] = round(yn_score, 4)
                rec['roll_deg'] = yn_roll
                rec['landmarks'] = best_yn['landmarks']
            elif high_roll and abs(roll - yn_roll) >= 8.0 and abs(yn_roll) < abs(roll):
                rec['roll_deg'] = yn_roll
                if yn_valid_lm:
                    rec['landmarks'] = best_yn['landmarks']
        elif high_roll:
            if not valid_lm:
                rec['roll_deg'] = 0.0
            elif min_side < 42:
                rec['roll_deg'] = round(max(-12.0, min(12.0, roll)), 2)
    return refined


def _scan_yunet_face_records(image):
    """Multi-pass YuNet face detection returning validated boxes, +32% padded crops, scores, and landmarks."""
    import cv2
    import numpy as np

    if image is None or getattr(image, 'ndim', 0) != 3 or image.shape[2] != 3:
        return []
    height, width = image.shape[:2]
    if min(width, height) < 16:
        return []

    if max(width, height) > MAX_SCAN_SIDE:
        scale = MAX_SCAN_SIDE / max(width, height)
        scan_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        scan_image = cv2.resize(image, scan_size, interpolation=cv2.INTER_AREA)
    else:
        scan_image = image
    scan_height, scan_width = scan_image.shape[:2]
    max_scan = max(scan_width, scan_height)
    original_size = (width, height)

    cv2.setNumThreads(2)
    detector = cv2.FaceDetectorYN.create('onnx', checked_model(), b'', (int(scan_width), int(scan_height)), 0.50, 0.3)

    # Pass 0: full bounded scan at 0.50 threshold.
    candidates = _collect_records(detector, scan_image, original_size, 0.50, pass_bias=0.02, pass_idx=0)

    max_raw_score = max((c['score'] for c in candidates), default=0.0)
    max_box_side = max((max(c['box'][2], c['box'][3]) for c in candidates), default=0)

    # Pass 1: multi-scale pyramid + mild Gaussian pre-smoothed pyramid for coarse mosaics/large faces.
    if not candidates or max_raw_score < 0.85 or max_box_side < 0.25 * min(width, height):
        for side in (480, 360, 240, 160):
            if side < max_scan:
                sc = side / max_scan
                tw, th = max(1, round(scan_width * sc)), max(1, round(scan_height * sc))
                resized = cv2.resize(scan_image, (tw, th), interpolation=cv2.INTER_AREA)
                candidates.extend(_collect_records(detector, resized, original_size, 0.45, pass_bias=0.01, pass_idx=1))

        sigma = max(1.2, 0.007 * max_scan)
        smoothed = cv2.GaussianBlur(scan_image, (0, 0), sigmaX=sigma, sigmaY=sigma)
        seen_sm = set()
        for side in (480, 360, 240, 160):
            sc = min(1.0, side / max_scan)
            tw, th = max(1, round(scan_width * sc)), max(1, round(scan_height * sc))
            if (tw, th) in seen_sm:
                continue
            seen_sm.add((tw, th))
            resized_sm = cv2.resize(smoothed, (tw, th), interpolation=cv2.INTER_AREA) if sc < 1.0 else smoothed
            candidates.extend(_collect_records(detector, resized_sm, original_size, 0.42, pass_bias=0.0, pass_idx=1))

    max_raw_score = max((c['score'] for c in candidates), default=0.0)
    had_prior_verified = any(not c.get('_relaxed', False) for c in candidates)

    # Pass 2: downscales + LAB-L CLAHE + dual unsharp filters for heavy defocus/motion/low-contrast blur.
    if not candidates or max_raw_score < 0.72:
        had_prior_candidates = bool(candidates)
        clahe = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(4, 4))
        seen_p2 = set()
        scales_p2 = (320, 200, 128, 96) if had_prior_candidates else (320, 200, 128, 96, 64)
        for side in scales_p2:
            sc = min(1.0, side / max_scan)
            tw, th = max(1, round(scan_width * sc)), max(1, round(scan_height * sc))
            if (tw, th) in seen_p2:
                continue
            seen_p2.add((tw, th))
            down = cv2.resize(scan_image, (tw, th), interpolation=cv2.INTER_AREA) if sc < 1.0 else scan_image
            lab = cv2.cvtColor(down, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe_bgr = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
            for sigma_u, amount_u, thresh_u in ((1.8, 1.5, 0.44), (2.6, 1.8, 0.40)):
                blurred = cv2.GaussianBlur(clahe_bgr, (0, 0), sigmaX=sigma_u, sigmaY=sigma_u)
                sharpened = cv2.addWeighted(clahe_bgr, 1.0 + amount_u, blurred, -amount_u, 0)
                candidates.extend(
                    _collect_records(
                        detector,
                        sharpened,
                        original_size,
                        thresh_u,
                        pass_bias=-0.04,
                        relaxed_landmarks=(not had_prior_verified),
                        pass_idx=2,
                    )
                )

    # Pass 2b: mild gamma lift on dark or backlit frames when no high-confidence face was found.
    max_raw_score = max((c['score'] for c in candidates), default=0.0)
    if not candidates or max_raw_score < 0.65:
        gray_scan = cv2.cvtColor(scan_image, cv2.COLOR_BGR2GRAY)
        p25, p50, p90 = [float(v) for v in np.percentile(gray_scan, [25, 50, 90])]
        is_dark_or_backlit = (
            p25 < 45.0
            or (p90 >= 180.0 and p25 < 75.0)
            or (not candidates and p50 < 72.0)
        )
        if is_dark_or_backlit:
            lut = np.clip(np.rint(((np.arange(256, dtype=np.float32) / 255.0) ** 0.55) * 255.0), 0, 255).astype(np.uint8)
            lifted = cv2.LUT(scan_image, lut)
            candidates.extend(_collect_records(detector, lifted, original_size, 0.48, pass_bias=-0.05, pass_idx=2))
            for side in (360, 200):
                if side < max_scan:
                    sc = side / max_scan
                    tw, th = max(1, round(scan_width * sc)), max(1, round(scan_height * sc))
                    resized_l = cv2.resize(lifted, (tw, th), interpolation=cv2.INTER_AREA)
                    candidates.extend(_collect_records(detector, resized_l, original_size, 0.46, pass_bias=-0.05, pass_idx=2))

    candidates.sort(key=lambda c: (c['_priority'], c['score'], c['box'][2] * c['box'][3]), reverse=True)
    kept = []
    for cand in candidates:
        if any(_box_iou(cand['box'], prev['box']) > 0.30 for prev in kept):
            continue
        kept.append(cand)

    filtered = []
    for cand in kept:
        cx_box = cand['box'][0] + cand['box'][2] / 2.0
        cy_box = cand['box'][1] + cand['box'][3] / 2.0
        cand_area = cand['box'][2] * cand['box'][3]
        suppressed = False
        if cand['score'] < 0.68:
            for other in kept:
                if other is cand or other['score'] < 0.82:
                    continue
                other_area = other['box'][2] * other['box'][3]
                if cand_area < 0.12 * other_area:
                    ox, oy, ow, oh = other['crop']
                    if ox <= cx_box <= ox + ow and oy <= cy_box <= oy + oh:
                        suppressed = True
                        break
        # Suppress giant low-confidence ghost boxes enclosing a smaller higher-score verified face.
        if not suppressed and cand['score'] < 0.72:
            for other in kept:
                if other is cand or other.get('_relaxed', False):
                    continue
                if other['score'] < max(0.50, cand['score'] + 0.10):
                    continue
                other_area = other['box'][2] * other['box'][3]
                if cand_area > 3.5 * other_area:
                    inter = _box_intersection_area(cand['box'], other['box'])
                    if inter >= 0.70 * other_area:
                        suppressed = True
                        break
        if not suppressed:
            filtered.append({
                'box': cand['box'],
                'crop': cand['crop'],
                'score': float(cand['score']),
                'landmarks': cand['landmarks'],
                'roll_deg': float(cand['roll_deg']),
            })
            if len(filtered) == 100:
                break
    return filtered


def _rank_foreground_face_records(records, image_width, image_height):
    """Promote a high-confidence large foreground face ahead of tiny background bystanders."""
    if not records or len(records) <= 1:
        return records
    top = records[0]
    top_area = max(1, int(top['box'][2]) * int(top['box'][3]))
    max_score = max(float(r.get('score', 0.0)) for r in records)
    fg_side_floor = int(round(0.14 * float(min(int(image_width), int(image_height)))))
    best_fg_idx = None
    best_fg_key = None
    for idx, rec in enumerate(records):
        if idx == 0:
            continue
        bw, bh = int(rec['box'][2]), int(rec['box'][3])
        area = bw * bh
        score = float(rec.get('score', 0.0))
        if (
            score >= 0.70
            and score >= max_score - 0.10
            and max(bw, bh) >= fg_side_floor
            and area >= 4 * top_area
            and _record_has_valid_landmarks(rec)
        ):
            key = (area, score)
            if best_fg_key is None or key > best_fg_key:
                best_fg_key = key
                best_fg_idx = idx
    if best_fg_idx is None:
        return records
    ranked = [records[best_fg_idx]]
    ranked.extend(rec for idx, rec in enumerate(records) if idx != best_fg_idx)
    return ranked


def scan_face_records(image):
    """Hybrid SCRFD-2.5GF primary face scan with YuNet fallback and tiny/occluded roll guard."""
    if image is None or getattr(image, 'ndim', 0) != 3 or image.shape[2] != 3:
        return []
    height, width = image.shape[:2]
    if min(width, height) < 16:
        return []
    scrfd_records = _scan_scrfd_records(image)
    if scrfd_records:
        refined = _refine_scrfd_roll_jitter(image, scrfd_records)
        max_scrfd_side = max((max(int(r['box'][2]), int(r['box'][3])) for r in refined), default=0)
        if max_scrfd_side < int(round(0.14 * float(min(width, height)))):
            yunet_errors = [ImportError, OSError, RuntimeError, ValueError]
            try:
                import cv2 as _cv2_mod
                _cv2_err = getattr(_cv2_mod, 'error', None)
                if isinstance(_cv2_err, type) and issubclass(_cv2_err, Exception) and _cv2_err not in yunet_errors:
                    yunet_errors.append(_cv2_err)
            except ImportError:
                pass
            try:
                yunet_records = _scan_yunet_face_records(image)
            except tuple(yunet_errors):
                yunet_records = []
            min_fg_side = max(64, int(round(2.0 * float(max_scrfd_side))))
            merged = list(refined)
            for yn in yunet_records:
                bw_y, bh_y = int(yn['box'][2]), int(yn['box'][3])
                if (
                    float(yn.get('score', 0.0)) >= 0.72
                    and max(bw_y, bh_y) >= min_fg_side
                    and _record_has_valid_landmarks(yn)
                    and all(_box_iou(yn['box'], prev['box']) < 0.30 for prev in merged)
                ):
                    merged.append(yn)
            if len(merged) > len(refined):
                merged.sort(key=lambda r: (float(r.get('score', 0.0)), int(r['box'][2]) * int(r['box'][3])), reverse=True)
                return _rank_foreground_face_records(merged[:100], width, height)
        return _rank_foreground_face_records(refined, width, height)
    return _rank_foreground_face_records(_scan_yunet_face_records(image), width, height)


def scan_faces(image):
    return [record['box'] for record in scan_face_records(image)]


def detect(details=False):
    import cv2
    import numpy as np
    raw = sys.stdin.buffer.read(24 * 1024 * 1024 + 1)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return 1
    h, w = image.shape[:2]
    if max(w, h) > 4096 or w * h > 8388608:
        return 1
    payload = scan_face_records(image) if details else scan_faces(image)
    sys.stdout.write(json.dumps(payload))
    return 0

if __name__ == '__main__':
    try:
        arg = sys.argv[1:]
        if arg == ['detect']:
            sys.exit(detect(details=False))
        if arg == ['detect-details']:
            sys.exit(detect(details=True))
        sys.exit(main())
    except Exception:
        sys.exit(1)
