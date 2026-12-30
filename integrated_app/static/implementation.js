/* Unmounted app-style V2 workflow. Existing brush geometry and exact PNG
   encoding are retained; this page never runs comparison or covering APIs. */
(() => {
    'use strict';
    const api = '/face/restoration', byId = id => document.getElementById(id);
    const { makeView, pointerToSource, isValidCropRect } = window.captureGeometry;
    let videoBatch, videoRunMode, videoToken, pictureMode, selectedVideoId;
    let videoRetryBlocked = false;
    const liveQueue = typeof window.createLiveRestorationQueue === 'function' ? window.createLiveRestorationQueue(24) : null;
    let basketBatchActive = false, livePollTimer = null, livePollInFlight = false, lastLivePollWarnMsg = '';
    let selectedLiveItemId = null, compareSideBySideOpen = false;
    let basketCollapsed = false, liveQueueDrawerOpen = false, liveQueueFilter = 'all';
    let lastMissingFeatures = [];
    const fetchingLiveItems = new Set();

    const dataUrlToPngFile = (dataUrl, filename = 'queued-face.png') => {
        if (typeof dataUrl !== 'string' || !dataUrl.startsWith('data:image/png;base64,')) return undefined;
        try {
            const b64 = dataUrl.split(',')[1] || '';
            const bin = typeof atob === 'function' ? atob(b64) : '';
            const bytes = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
            if (typeof File !== 'undefined') return new File([bytes], filename, { type: 'image/png' });
            if (typeof Blob !== 'undefined') return new Blob([bytes], { type: 'image/png' });
        } catch {
            return undefined;
        }
        return undefined;
    };

    const drawFeatureCalloutsOnCanvas = (canvasEl, features, show) => {
        if (!canvasEl) return;
        const ctx = typeof canvasEl.getContext === 'function' ? canvasEl.getContext('2d') : null;
        if (ctx && typeof ctx.clearRect === 'function') ctx.clearRect(0, 0, canvasEl.width || 256, canvasEl.height || 256);
        if (!show || !Array.isArray(features) || !features.length) {
            canvasEl.classList.add('hidden');
            return;
        }
        canvasEl.classList.remove('hidden');
        if (!ctx) return;
        const cw = canvasEl.width || 256;
        const ch = canvasEl.height || 256;
        for (const mf of features) {
            const box = Array.isArray(mf?.bbox_norm) && mf.bbox_norm.length === 4 ? mf.bbox_norm : null;
            if (!box) continue;
            const x = Math.round(box[0] * cw);
            const y = Math.round(box[1] * ch);
            const w = Math.max(12, Math.round(box[2] * cw));
            const h = Math.max(12, Math.round(box[3] * ch));
            const isMissing = mf.status === 'missing';
            const strokeColor = isMissing ? '#ef4444' : '#f59e0b';
            ctx.save();
            if (typeof ctx.setLineDash === 'function') ctx.setLineDash([4, 3]);
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = 2;
            ctx.strokeRect(x, y, w, h);
            if (typeof ctx.setLineDash === 'function') ctx.setLineDash([]);
            const tag = `${isMissing ? 'Missing' : 'Unreliable'}: ${mf.label || mf.feature}`;
            ctx.font = 'bold 10px sans-serif';
            const tw = typeof ctx.measureText === 'function' ? Math.ceil(ctx.measureText(tag).width) : tag.length * 6;
            const lx = Math.max(2, Math.min(cw - tw - 8, x));
            const ly = y >= 15 ? y - 14 : Math.min(ch - 15, y + h + 2);
            ctx.fillStyle = isMissing ? 'rgba(127, 29, 29, 0.90)' : 'rgba(120, 53, 15, 0.90)';
            ctx.fillRect(lx, ly, tw + 6, 13);
            ctx.fillStyle = '#fef3c7';
            if (typeof ctx.fillText === 'function') ctx.fillText(tag, lx + 3, ly + 10);
            ctx.restore();
        }
    };

    const renderMissingFeaturesOverlay = features => {
        const list = Array.isArray(features) ? features.filter(f => f && typeof f === 'object') : [];
        lastMissingFeatures = list;
        const bar = byId('missing-features-bar');
        const toggle = byId('toggle-missing-features');
        const summaryEl = byId('missing-features-summary');
        const hasAny = list.length > 0;
        if (bar) bar.classList.toggle('hidden', !hasAny);
        if (summaryEl) {
            summaryEl.textContent = hasAny
                ? list.map(f => `${f.status === 'missing' ? 'Missing' : 'Unreliable'}: ${f.label || f.feature}`).join(' · ')
                : '';
        }
        const show = hasAny && (!toggle || toggle.checked);
        drawFeatureCalloutsOnCanvas(byId('brush-result-input-overlay'), list, show);
        drawFeatureCalloutsOnCanvas(byId('brush-result-output-overlay'), list, show);
    };
    const canvas = byId('brush-editor'), context = canvas.getContext('2d');
    const cropCanvas = byId('picture-crop-canvas'), cropCtx = cropCanvas.getContext('2d');
    const protectColor = [45, 185, 90], applyColor = [55, 125, 220];
    let sourceFile, captureId, originalPixels, width = 0, height = 0, planes, undo = [];
    let pictureImage, pictureCrops = [], pictureBoxes = [], pictureLandmarks = [], pictureCrop, pictureLabel;
    let manualCropRect, manualDraftRect, manualCropMode = false, manualDrawing = false, manualGesture;
    let available = false, busy = false, revision = 0, operation = 0;
    let previewId, confirmedPreviewId, masks, drawing = false, previous, cursorX = 0, cursorY = 0;
    let overlayPixels, dirty, renderFrame = 0, protectCount = 0, applyCount = 0;
    let lastReferenceFile = null;
    let prefilterState = null, prefilterSeq = 0;
    let prepPreviewState = null, prepPreviewSeq = 0, prepDebounceTimer = null, prepPreviewInFlight = false, prepPreviewPending = false;
    let step2PreviewIdx = 0, prepFilterVariants = [], videoRunPrepKey = '';
    const MAX_PREP_VARIANTS = 6;
    const PREP_PRESET_SHORT_LABELS = {
        auto: 'Auto',
        none: 'None (Direct)',
        pixelate_degrid: 'Pixelate + Smooth',
        gaussian_blur: 'Gaussian Blur',
        mosaic_pixelation: 'Mosaic Cleanup',
        lcd_moire_scanlines: 'LCD Stripes',
        macroblock_deblocking: 'Macroblock Deblock',
        noise_denoise: 'Noise Denoise',
        motion_blur: 'Motion Blur',
        edge_deringing: 'Edge Deringing',
        gradient_debanding: 'Gradient Debanding',
        tangent_antialiasing: 'Antialiasing',
        chroma_debleeding: 'Color Bleeding',
        low_light_haze_glare: 'Low-Light / Haze',
    };
    const error = message => {
        byId('brush-error').textContent = message;
        byId('brush-error').classList.toggle('hidden', !message);
    };
    const progress = message => { byId('brush-progress').textContent = message; };
    const preparationSummary = metadata => {
        const decision = metadata.automatic_preparation;
        if (decision?.route === 'operator_prep_preset') {
            const summaryText = typeof decision.summary === 'string' && decision.summary.trim()
                ? decision.summary.trim()
                : (decision.preset_label || 'Custom preparation filter');
            return `Prepared with ${summaryText} before face restoration.`;
        }
        if (decision?.route === 'jpeg_mosaic_coordinated') {
            return decision.uniform_crop_smoothing
                ? 'Auto reduced JPEG seams and applied uniform whole-crop smoothing for the detected mosaic before face restoration.'
                : 'Auto lightly smoothed the detected mosaic and reduced JPEG seams in the surrounding image before face restoration.';
        }
        if (decision?.route === 'mosaic_regions_coordinated') {
            return decision.uniform_crop_smoothing
                ? 'Auto detected multiple mosaic regions and applied uniform whole-crop smoothing before face restoration.'
                : 'Auto applied separate preparation to distinct mosaic regions before face restoration.';
        }
        const stageLabels = {
            scanline_cleanup: 'scanline cleanup',
            vertical_moire: 'vertical monitor moire suppression',
            dark_socket_lift: 'dark-shadow eye-region lift',
            noise_denoise: 'noise denoising',
            motion_deblur: 'motion-blur conditioning',
            cast_dehaze: 'color cast and haze correction',
            color_cast_balance: 'color cast balancing',
            haze_dehaze: 'haze dehazing',
            low_light_recovery: 'low-light illumination recovery',
            glare_recovery: 'glare and washout recovery',
            spatial_comb: 'spatial comb cleanup',
            jpeg_deblocking: 'JPEG deblocking',
            macroblock_fbcnn: 'FBCNN macroblock deblocking',
            macroblock_hevc: 'adaptive macroblock deblocking',
            edge_deringing: 'edge deringing',
            gradient_debanding: 'gradient debanding',
            tangent_antialiasing: 'tangent anti-aliasing',
            chroma_debleeding: 'chroma debleeding',
            vertical_moire: 'vertical monitor moiré suppression',
            lcd_grid_notch: 'diagonal LCD grid notch suppression',
            protect_auto: 'Protect + Auto-match',
        };
        const mosaicExtraSuffix = () => {
            if (!Array.isArray(decision?.applied_stages) || !decision?.route) return '';
            const extra = decision.applied_stages.filter(stage => stage !== decision.route);
            if (!extra.length) return '';
            const names = extra.map(stage => stageLabels[stage] || String(stage).replaceAll('_', ' '));
            return ` and applied ${names.join(', ')}`;
        };
        if (decision?.route === 'scanline_mosaic_coordinated') {
            const streakText = decision.reason === 'strong_vertical_streak_pattern' ? 'vertical streak artifacts' : 'horizontal scanlines';
            return decision.uniform_crop_smoothing
                ? `Auto reduced ${streakText} and applied uniform whole-crop smoothing for the detected mosaic before face restoration.`
                : `Auto reduced ${streakText} and smoothed a separately detected mosaic before face restoration.`;
        }
        if (decision?.route === 'perspective_mosaic_gaussian') {
            const extra = mosaicExtraSuffix();
            return decision.uniform_crop_smoothing
                ? `Auto applied uniform whole-crop smoothing for a suspected perspective-warped mosaic${extra} before face restoration.`
                : `Auto smoothed a suspected perspective-warped mosaic${extra} before face restoration.`;
        }
        if (decision?.route === 'irregular_mosaic_gaussian') {
            const extra = mosaicExtraSuffix();
            return decision.uniform_crop_smoothing
                ? `Auto applied uniform whole-crop smoothing for a suspected irregular mosaic${extra} before face restoration.`
                : `Auto smoothed a suspected irregular mosaic${extra} before face restoration.`;
        }
        if (decision?.route === 'jpeg_deblocking') return 'Auto reduced strong JPEG block seams with FBCNN before face restoration.';
        if (decision?.route === 'rotated_mosaic_gaussian') {
            const extra = mosaicExtraSuffix();
            return decision.uniform_crop_smoothing
                ? `Auto found a tilted mosaic and applied uniform whole-crop smoothing${extra} before restoration.`
                : `Auto found a tilted mosaic and smoothed the detected region${extra} before restoration.`;
        }
        if (decision?.route === 'tiny_mosaic_gaussian') {
            return decision.uniform_crop_smoothing
                ? 'Auto applied uniform whole-crop smoothing for a strong block grid in this small crop before face restoration.'
                : 'Auto smoothed a strong block grid in this small crop before face restoration.';
        }
        if (decision?.route === 'direct' && metadata.softened_mosaic_detection?.crop_intersects) {
            return 'Auto flagged a possible softened mosaic and used direct restoration.';
        }
        if (decision?.route === 'scanline_cleanup') {
            const isVerticalStreak = decision.reason === 'strong_vertical_streak_pattern'
                || String(metadata?.scanline_cleanup?.policy || '').startsWith('vertical-streak')
                || metadata?.scanline_cleanup?.mode === 'aperiodic';
            return isVerticalStreak
                ? 'Auto reduced vertical streak artifacts before restoration.'
                : 'Auto reduced repeating horizontal scanlines and cleaned residual comb edges before restoration.';
        }
        if (decision?.route === 'compound_artifact_preparation') {
            const stages = Array.isArray(decision.stages) && decision.stages.length
                ? decision.stages
                : (Array.isArray(decision.applied_stages) ? decision.applied_stages : []);
            const names = stages.map(stage => stageLabels[stage] || String(stage).replaceAll('_', ' '));
            return names.length
                ? `Auto applied ${names.join(', ')} before face restoration.`
                : 'Auto applied multi-stage artifact preparation before face restoration.';
        }
        if (decision?.route === 'noise_denoise') return 'Auto reduced additive and chroma noise before face restoration.';
        if (decision?.route === 'motion_deblur') return 'Auto conditioned linear motion blur before face restoration.';
        if (decision?.route === 'cast_dehaze') return 'Auto balanced color cast and dehazed low-contrast regions before face restoration.';
        if (decision?.route === 'color_cast_balance') return 'Auto balanced residual color cast before face restoration.';
        if (decision?.route === 'haze_dehaze') return 'Auto reduced atmospheric haze and restored local contrast before face restoration.';
        if (decision?.route === 'low_light_recovery') return 'Auto lifted dark shadows with skin-tone-safe illumination recovery before face restoration.';
        if (decision?.route === 'glare_recovery') return 'Auto compressed glare washout and anchored dark tones before face restoration.';
        if (decision?.route === 'spatial_comb') return 'Auto cleaned residual spatial interlacing comb artifacts before face restoration.';
        if (decision?.route === 'macroblock_fbcnn') return 'Auto reduced compression macroblocking with FBCNN before face restoration.';
        if (decision?.route === 'macroblock_hevc') return 'Auto smoothed DCT macroblock boundaries with adaptive boundary deblocking before face restoration.';
        if (decision?.route === 'edge_deringing') return 'Auto suppressed ringing halos near sharp edges before face restoration.';
        if (decision?.route === 'gradient_debanding') return 'Auto smoothed quantized gradient banding with subtle dither before face restoration.';
        if (decision?.route === 'tangent_antialiasing') return 'Auto smoothed jagged diagonal contours along the edge tangent before face restoration.';
        if (decision?.route === 'chroma_debleeding') return 'Auto reduced chromatic bleeding across luma boundaries before face restoration.';
        if (['picture_region_gaussian', 'frame_region_gaussian', 'face_gaussian'].includes(decision?.route)) {
            const area = decision.route === 'face_gaussian' ? 'the detected face' : 'flagged regions';
            const radius = decision.Gaussian_radius_at256.toFixed(1);
            const surroundSuffix = decision.surround_matched_after_conditioning
                ? ' and surround-matched sharp surroundings'
                : '';
            const extra = mosaicExtraSuffix();
            if (decision.strength_basis === 'multipixel_block_noise') {
                return `Auto smoothed suspected multi-pixel block noise${surroundSuffix}${extra} before restoration.`;
            }
            if (decision.strength_basis === 'posterized_block_patch') {
                return `Auto conditioned a suspected posterized or blocked face region${surroundSuffix}${extra} before restoration.`;
            }
            if (decision.strength_basis === 'pasted_fine_grain') {
                return `Auto smoothed a suspected fine-grain degraded face patch${surroundSuffix}${extra} before restoration.`;
            }
            if (decision.uniform_crop_smoothing) {
                if (decision.strength_basis === 'measured_artifact_detail_tradeoff') {
                    return `Auto applied ${radius} px uniform whole-crop smoothing after detecting pixelation in ${area} based on remaining block edges and retained detail${extra}.`;
                }
                if (decision.strength_basis === 'default_weak_evidence') {
                    return `Auto applied ${radius} px uniform whole-crop default smoothing after detecting pixelation in ${area}${extra}.`;
                }
                return `Auto applied ${radius} px uniform whole-crop smoothing after detecting pixelation in ${area}${extra} before restoration.`;
            }
            if (decision.strength_basis === 'measured_artifact_detail_tradeoff') {
                return `Auto chose ${radius} px smoothing for ${area} based on remaining block edges and retained detail${extra}.`;
            }
            if (decision.strength_basis === 'default_weak_evidence') {
                return `Auto used the ${radius} px default for ${area} because the signal was too weak to estimate a different strength${extra}.`;
            }
            return `Auto applied ${radius} px smoothing to ${area}${extra} before restoration.`;
        }
        if (decision?.route === 'protect_auto') {
            const composed = Array.isArray(decision.composed_stages) && decision.composed_stages.length
                ? decision.composed_stages
                : (Array.isArray(decision.applied_stages) ? decision.applied_stages : []);
            const prior = composed.filter(stage => stage !== 'protect_auto');
            if (prior.length) {
                const names = prior.map(stage => stageLabels[stage] || String(stage).replaceAll('_', ' '));
                return `Auto applied ${names.join(', ')} and Protect + Auto-match before restoration.`;
            }
            return 'Auto used Protect + Auto-match before restoration.';
        }
        if (decision?.route === 'direct') {
            const directReasons = {
                clean_control_v34_fast_path: 'clean high-resolution face confirmed',
                face_detection_uncertain: 'no single face box confirmed',
                no_clear_blur_gap: 'no localized face blur gap detected',
                insufficient_edges: 'insufficient edge detail to estimate blur',
                no_supported_blurred_protection_region: 'no contiguous blurred face region found',
                no_surroundings_in_selected_crop: 'no sharp surroundings inside selected crop',
                no_additional_blur_needed: 'surroundings already matched',
                face_outside_selected_crop: 'detected face lies outside selected crop',
            };
            const detail = directReasons[decision.reason];
            return detail
                ? `Auto used direct restoration (${detail}).`
                : 'Auto used direct restoration.';
        }
        if (decision) return 'Auto used direct restoration.';
        return metadata.preparation_applied ? 'Your reviewed preparation was used.' : 'No preparation was applied.';
    };
    const manual = () => byId('brush-preparation').value === 'manual';
    const off = () => byId('brush-restoration').value === 'off';
    const automatic = () => byId('brush-restoration').value === 'auto';
    const matchBlur = () => byId('brush-match-blur').checked;
    const updateBlurStrength = () => {
        byId('brush-radius').disabled = busy || (matchBlur() && protectCount > 0 && applyCount === 0);
    };
    const preparationConfirmed = () => Boolean(previewId && masks && confirmedPreviewId === previewId);
    let currentRestoredResult = null, currentFullBgResult = null, showFullBackground = false;
    const applyRestoredBackgroundView = () => {
        const toggleBtn = byId('brush-toggle-full-bg');
        const hasFullBg = Boolean(currentFullBgResult);
        const showingFull = hasFullBg && showFullBackground;
        const activeSrc = showingFull ? currentFullBgResult : currentRestoredResult;
        if (activeSrc) {
            byId('brush-result-output').src = activeSrc;
            byId('brush-download-output').href = activeSrc;
            byId('brush-download-output').download = showingFull ? 'restored-picture-full-background.png' : 'restored-picture.png';
        }
        if (toggleBtn) {
            toggleBtn.classList.toggle('hidden', !hasFullBg);
            toggleBtn.disabled = !hasFullBg;
            toggleBtn.setAttribute('aria-pressed', String(showingFull));
            toggleBtn.textContent = showingFull ? 'Visible Face Only' : 'Show Full Background';
        }
    };
    const renderInputAdvisories = advisories => {
        const box = byId('brush-input-advisories');
        if (!box) return;
        box.replaceChildren();
        const items = Array.isArray(advisories) ? advisories.filter(item => item && typeof item.message === 'string') : [];
        if (!items.length) {
            box.classList.add('hidden');
            return;
        }
        for (const item of items) {
            const p = document.createElement('p');
            p.className = item.severity === 'info' ? 'advisory-item is-info' : 'advisory-item is-warning';
            const title = typeof item.title === 'string' && item.title.trim() ? `${item.title.trim()}: ` : '';
            p.textContent = `${title}${item.message}`;
            box.append(p);
        }
        box.classList.remove('hidden');
    };
    const clearResults = () => {
        currentRestoredResult = null;
        currentFullBgResult = null;
        showFullBackground = false;
        const toggleBtn = byId('brush-toggle-full-bg');
        if (toggleBtn) {
            toggleBtn.classList.add('hidden');
            toggleBtn.disabled = true;
            toggleBtn.setAttribute('aria-pressed', 'false');
            toggleBtn.textContent = 'Show Full Background';
        }
        byId('brush-results').classList.add('hidden');
        renderInputAdvisories([]);
        if (byId('toggle-missing-features')) byId('toggle-missing-features').checked = false;
        renderMissingFeaturesOverlay([]);
        byId('picture-result-metrics').replaceChildren();
        const resultSelector = byId('result-video-face-selector');
        if (resultSelector) {
            resultSelector.replaceChildren();
            resultSelector.classList.add('hidden');
        }
        if (!liveQueue || (!liveQueue.active && !selectedLiveItemId)) {
            byId('result-queue-toolbar')?.classList.add('hidden');
            byId('result-side-by-side')?.classList.add('hidden');
            byId('result-side-by-side')?.replaceChildren();
            byId('brush-result-multi-bundle')?.classList.add('hidden');
            byId('brush-result-multi-bundle')?.removeAttribute('href');
        }
        byId('brush-result-summary').classList.add('hidden');
        byId('brush-result-downloads').classList.add('hidden');
        byId('brush-full-picture-result').classList.add('hidden');
        byId('brush-post-sr-result')?.classList.add('hidden');
        byId('brush-download-post-sr')?.classList.add('hidden');
        byId('brush-download-post-sr')?.removeAttribute('href');
        byId('brush-standby').classList.remove('hidden');
        for (const id of ['brush-download-input', 'brush-download-prepared', 'brush-download-output', 'brush-result-bundle', 'brush-download-full-picture']) byId(id).removeAttribute('href');
        for (const id of ['brush-result-input', 'brush-result-prepared', 'brush-result-output']) byId(id).removeAttribute('src');
    };
    const updateManualCropSize = () => {
        const label = byId('picture-manual-size');
        if (!manualCropMode || !pictureImage) {
            label.textContent = 'Drag on the picture to select an area, or press Enter.';
            return;
        }
        if (!manualDraftRect) {
            label.textContent = pictureImage.naturalWidth < 16 || pictureImage.naturalHeight < 16
                ? 'Image must be at least 16 × 16 px to crop.'
                : 'Drag on the picture to select an area, or press Enter.';
            return;
        }
        const { x, y, width: w, height: h } = manualDraftRect;
        const valid = isValidCropRect(manualDraftRect, pictureImage.naturalWidth, pictureImage.naturalHeight, 16, 1600);
        label.textContent = valid
            ? `${w} × ${h} px at (${x}, ${y})`
            : `${w} × ${h} px at (${x}, ${y}) — choose 16–1600 px per side inside the picture.`;
    };
    const updateManualCropUI = () => {
        const pictureActive = Boolean(pictureImage && !captureId);
        const valid = pictureActive && manualCropMode && isValidCropRect(
            manualDraftRect, pictureImage.naturalWidth, pictureImage.naturalHeight, 16, 1600
        );
        byId('picture-manual-bar').classList.toggle('hidden', !pictureActive || manualCropMode);
        byId('picture-manual-controls').classList.toggle('hidden', !pictureActive || !manualCropMode);
        byId('picture-manual-crop').disabled = busy || !pictureActive || manualCropMode;
        byId('picture-manual-apply').disabled = busy || !valid;
        byId('picture-manual-cancel').disabled = busy || !pictureActive || !manualCropMode;
        const picAddBtn = byId('picture-add-queue');
        if (picAddBtn) {
            picAddBtn.classList.toggle('hidden', !pictureActive || manualCropMode || !liveQueue);
            picAddBtn.disabled = busy || !pictureActive || manualCropMode || !liveQueue;
        }
        updateManualCropSize();
    };
    const update = () => {
        document.querySelectorAll('#brush-form input, #brush-form select, #brush-form button').forEach(item => {
            if (!item.closest('[data-capture-controls], .capture-visual, #video-face-selector, #staged-faces-basket') && !item.matches('.video-comparison [data-zoom], .reference-comparison [data-zoom]')) item.disabled = busy;
        });
        byId('brush-continue').disabled = busy || !sourceFile || !planes;
        byId('brush-preview').disabled = busy || !available || !planes || !manual();
        byId('brush-preview-continue').disabled = busy || !previewId || !masks;
        updateBlurStrength();
        const basketReady = Boolean(basketBatchActive && liveQueue && liveQueue.staged.length > 0);
        byId('brush-run').disabled = busy || !available || (basketReady ? false : videoBatch ? videoRetryBlocked || !videoBatch.items.some(item => item.status !== 'completed') && videoRunMode === byId('brush-restoration').value
            : !sourceFile || !planes || (manual() && !off() && !automatic() && !preparationConfirmed()));
        byId('picture-preparation').classList.add('hidden');
        byId('picture-preparation-details').classList.add('hidden');
        updateManualCropUI();
        if (byId('basket-continue') && liveQueue) {
            byId('basket-continue').disabled = busy || !available || liveQueue.staged.length === 0;
        }
        if (byId('picture-batch-add')) {
            byId('picture-batch-add').disabled = busy || !liveQueue;
        }
        byId('brush-undo').disabled = busy || !undo.length;
        byId('brush-edit-section').classList.add('hidden');
        canvas.setAttribute('aria-disabled', String(busy));
        window.dispatchEvent(new CustomEvent('restoration:busy', {detail:{busy}}));
    };
    const invalidate = () => {
        revision++; previewId = confirmedPreviewId = masks = undefined;
        byId('brush-preview-section').classList.add('hidden');
        for (const id of ['brush-original', 'brush-overlay', 'brush-derived']) byId(id).removeAttribute('src');
        clearResults(); update();
    };
    const begin = () => { busy = true; const token = ++operation; update(); return token; };
    const finish = token => { if (token === operation) { busy = false; update(); } };
    const current = (token, version) => token === operation && version === revision;
    const PROGRESS_POLL_BASE_MS = 250;
    const PROGRESS_POLL_MAX_BACKOFF_MS = 4000;
    const readJsonStrict = async (response, label = 'response') => {
        if (!response || typeof response.json !== 'function') {
            throw new Error(`Invalid ${label} response.`);
        }
        let data;
        try {
            data = await response.json();
        } catch (err) {
            const detail = err instanceof Error ? err.message : String(err);
            throw new Error(`Invalid JSON in ${label} (${detail}).`);
        }
        if (data === null || typeof data !== 'object' || Array.isArray(data)) {
            throw new Error(`Expected JSON object in ${label}.`);
        }
        return data;
    };
    const readOptionalErrorJson = async (response, label = 'error response') => {
        if (!response || typeof response.json !== 'function') return {};
        try {
            const data = await response.json();
            return data !== null && typeof data === 'object' && !Array.isArray(data) ? data : {};
        } catch (err) {
            if (typeof console !== 'undefined' && typeof console.warn === 'function') {
                console.warn(`Invalid JSON in ${label}:`, err instanceof Error ? err.message : String(err));
            }
            return {};
        }
    };
    let restorationProgressTimer = null;
    let restorationProgressState = {
        startedAt: 0,
        shownPct: 0,
        serverPct: 0,
        serverLabel: '',
        batchIndex: 0,
        batchTotal: 1,
        pollFailures: 0,
        pollBackoffMs: PROGRESS_POLL_BASE_MS,
        nextPollAt: 0,
        pollInFlight: false,
        stopped: true,
        lastPollError: null,
        lastLoggedError: null,
    };
    const setRestorationProgressUI = (pct, stageText, detailText) => {
        const clamped = Math.max(0, Math.min(100, Math.round(pct)));
        const bar = byId('restoration-progress-bar');
        const stage = byId('restoration-progress-stage');
        const pctEl = byId('restoration-progress-pct');
        const detail = byId('restoration-progress-detail');
        if (bar) {
            bar.value = clamped;
            bar.setAttribute('value', String(clamped));
        }
        if (stage && typeof stageText === 'string' && stageText) stage.textContent = stageText;
        if (pctEl) pctEl.textContent = `${clamped}%`;
        if (detail && typeof detailText === 'string') detail.textContent = detailText;
    };
    const renderRestorationProgressSnapshot = (state, elapsedSec) => {
        const total = state.batchTotal;
        const facePrefix = total > 1
            ? `Face ${Math.min(total, state.batchIndex + 1)} of ${total} · `
            : '';
        const retryNotice = state.pollFailures >= 2 && state.lastPollError
            ? ` · Retrying progress in ${(state.pollBackoffMs / 1000).toFixed(1)}s (${state.lastPollError})`
            : '';
        setRestorationProgressUI(
            state.shownPct,
            facePrefix + state.serverLabel,
            `Local offline CPU · ${elapsedSec.toFixed(1)} s${retryNotice}`,
        );
    };
    const recordProgressPollFailure = (activeState, message) => {
        if (restorationProgressState !== activeState || activeState.stopped) return;
        const msg = message || 'Progress poll failed';
        activeState.pollFailures = (activeState.pollFailures || 0) + 1;
        activeState.pollBackoffMs = Math.min(
            PROGRESS_POLL_MAX_BACKOFF_MS,
            PROGRESS_POLL_BASE_MS * (2 ** Math.min(activeState.pollFailures, 4)),
        );
        activeState.nextPollAt = Date.now() + activeState.pollBackoffMs;
        activeState.lastPollError = msg;
        if (activeState.lastLoggedError !== msg) {
            activeState.lastLoggedError = msg;
            if (typeof console !== 'undefined' && typeof console.warn === 'function') {
                console.warn('Restoration progress poll failed:', msg);
            }
        }
        const elapsedSec = Math.max(0, (Date.now() - activeState.startedAt) / 1000);
        renderRestorationProgressSnapshot(activeState, elapsedSec);
    };
    const updateRestorationProgressPct = (state, elapsedSec) => {
        // Smooth forward glide between server milestones so CPU inference visibly progresses.
        const floorPct = Math.max(6, state.serverPct);
        const ceilingPct = floorPct >= 86 ? 96 : floorPct >= 52 ? 85 : floorPct >= 18 ? 50 : 28;
        const targetItemPct = Math.min(
            ceilingPct,
            Math.max(floorPct, floorPct + (ceilingPct - floorPct) * (1 - Math.exp(-elapsedSec / 3.8))),
        );
        const total = state.batchTotal;
        const overallPct = total > 1
            ? ((state.batchIndex + targetItemPct / 100) / total) * 100
            : targetItemPct;
        state.shownPct = Math.max(state.shownPct, Math.min(97, overallPct));
    };
    const updateRestorationBatchProgress = (completedCount, totalCount) => {
        restorationProgressState.batchIndex = Math.max(0, completedCount);
        restorationProgressState.batchTotal = Math.max(1, totalCount);
        restorationProgressState.serverPct = 0;
    };
    const stopRestorationProgress = (completed = false) => {
        if (restorationProgressTimer !== null && typeof clearInterval === 'function') {
            clearInterval(restorationProgressTimer);
            restorationProgressTimer = null;
        }
        restorationProgressState.stopped = true;
        restorationProgressState.pollInFlight = false;
        if (completed) {
            restorationProgressState.pollFailures = 0;
            restorationProgressState.pollBackoffMs = PROGRESS_POLL_BASE_MS;
            restorationProgressState.nextPollAt = 0;
            restorationProgressState.lastPollError = null;
            restorationProgressState.lastLoggedError = null;
            setRestorationProgressUI(100, 'Restoration complete', 'Ready to review');
        }
    };
    const startRestorationProgress = (initialStage, totalCount = 1) => {
        stopRestorationProgress(false);
        const now = Date.now();
        restorationProgressState = {
            startedAt: now,
            shownPct: 6,
            serverPct: 6,
            serverLabel: initialStage || 'Preparing restoration…',
            batchIndex: 0,
            batchTotal: Math.max(1, totalCount),
            pollFailures: 0,
            pollBackoffMs: PROGRESS_POLL_BASE_MS,
            nextPollAt: 0,
            pollInFlight: false,
            stopped: false,
            lastPollError: null,
            lastLoggedError: null,
        };
        const prefix = totalCount > 1 ? `Face 1 of ${totalCount} · ` : '';
        setRestorationProgressUI(6, prefix + restorationProgressState.serverLabel, 'Local offline CPU · 0.0 s');
        if (typeof setInterval !== 'function') return;
        const canPollServer = typeof window !== 'undefined' && /^https?:$/.test(String(window.location?.protocol || ''));
        restorationProgressTimer = setInterval(() => {
            const activeState = restorationProgressState;
            if (activeState.stopped) return;
            const nowMs = Date.now();
            const elapsedSec = Math.max(0, (nowMs - activeState.startedAt) / 1000);
            if (
                canPollServer
                && typeof fetch === 'function'
                && !activeState.pollInFlight
                && nowMs >= activeState.nextPollAt
            ) {
                activeState.pollInFlight = true;
                (async () => {
                    try {
                        const r = await fetch(api + '/progress');
                        if (restorationProgressState !== activeState || activeState.stopped) return;
                        if (!r || !r.ok) {
                            const statusText = r && Number.isFinite(r.status) ? `HTTP ${r.status}` : 'Unavailable response';
                            recordProgressPollFailure(activeState, `Progress poll failed (${statusText})`);
                            return;
                        }
                        const info = await readJsonStrict(r, '/progress');
                        if (restorationProgressState !== activeState || activeState.stopped) return;
                        const recovered = activeState.pollFailures > 0 || activeState.lastPollError !== null;
                        activeState.pollFailures = 0;
                        activeState.pollBackoffMs = PROGRESS_POLL_BASE_MS;
                        activeState.nextPollAt = 0;
                        activeState.lastPollError = null;
                        activeState.lastLoggedError = null;
                        if (info.active) {
                            if (Number.isFinite(info.percent) && info.percent >= activeState.serverPct) {
                                activeState.serverPct = Math.min(96, info.percent);
                            }
                            if (typeof info.label === 'string' && info.label.trim()) {
                                activeState.serverLabel = info.label.trim();
                            }
                        }
                        if (recovered || info.active) {
                            const updateElapsed = Math.max(0, (Date.now() - activeState.startedAt) / 1000);
                            updateRestorationProgressPct(activeState, updateElapsed);
                            renderRestorationProgressSnapshot(activeState, updateElapsed);
                        }
                    } catch (err) {
                        recordProgressPollFailure(
                            activeState,
                            err instanceof Error ? err.message : String(err || 'Progress poll failed'),
                        );
                    } finally {
                        activeState.pollInFlight = false;
                    }
                })();
            }
            updateRestorationProgressPct(activeState, elapsedSec);
            renderRestorationProgressSnapshot(activeState, elapsedSec);
        }, PROGRESS_POLL_BASE_MS);
    };
    const restorationLoading = (active, options = {}) => {
        if (videoBatch) {
            byId('restoration-idle').classList.add('hidden');
            byId('video-restore-gallery')?.classList.toggle('hidden', active);
        } else {
            byId('restoration-idle').classList.toggle('hidden', active);
        }
        const box = byId('restoration-loading');
        box.classList.toggle('hidden', !active);
        box.closest('.work-screen').classList.toggle('is-loading', active);
        if (active) {
            startRestorationProgress(options.stage, options.total || 1);
        } else {
            stopRestorationProgress(Boolean(options.completed));
        }
    };
    const validPNG = value => {
        if (typeof value !== 'string' || !value.startsWith('data:image/png;base64,')) throw new Error('The service returned an invalid image.');
        return value;
    };
    const safePngOrEmpty = value => (typeof value === 'string' && value.startsWith('data:image/png;base64,')) ? value : '';
    const QUEUE_BUNDLE_URL_RE = /^\/face\/restoration\/queue\/[0-9a-f]{32}\/bundle$/;
    const validZIP = value => {
        if (typeof value !== 'string' || !value.startsWith('data:application/zip;base64,')) throw new Error('The download could not be prepared. Please try again.');
        return value;
    };
    const checkpoint = () => {
        undo.push({ protect: planes.protect.slice(), apply: planes.apply.slice() });
        if (undo.length > 10) undo.shift();
    };
    const point = event => {
        const rect = canvas.getBoundingClientRect();
        return [Math.max(0, Math.min(width - 1, Math.floor((event.clientX - rect.left) * width / rect.width))),
            Math.max(0, Math.min(height - 1, Math.floor((event.clientY - rect.top) * height / rect.height)))];
    };
    const brushMode = () => byId('brush-action').value === 'erase' ? 'Erasing green and blue marks' : byId('brush-plane').value === 'protect' ? 'Painting green protection' : 'Painting blue blur';
    const cursorStatus = () => {
        const caption = byId('brush-cursor');
        const label = `${brushMode()} · ${cursorX}, ${cursorY}`;
        const title = `${label}. ${protectCount.toLocaleString()} protected pixels; ${applyCount.toLocaleString()} selected for blur. Green protection takes priority.`;
        if (caption.textContent !== label) caption.textContent = label;
        if (caption.title !== title) caption.title = title;
    };
    const cursor = (x, y) => {
        cursorX = x; cursorY = y;
        render();
    };
    const markDirty = (left, top, right, bottom) => {
        if (!dirty) dirty = [left, top, right, bottom];
        else { dirty[0] = Math.min(dirty[0], left); dirty[1] = Math.min(dirty[1], top); dirty[2] = Math.max(dirty[2], right); dirty[3] = Math.max(dirty[3], bottom); }
    };
    // Update masks immediately, but paint only touched pixels once per frame.
    const render = () => {
        if (!planes || !overlayPixels || renderFrame) return;
        renderFrame = requestAnimationFrame(() => {
            renderFrame = 0;
            if (!planes || !overlayPixels || !originalPixels) return;
            if (dirty) {
                const [left, top, right, bottom] = dirty;
                dirty = undefined;
                const original = originalPixels.data, pixels = overlayPixels.data;
                for (let y = top; y <= bottom; y++) for (let x = left; x <= right; x++) {
                    const i = y * width + x, offset = i * 4;
                    const color = planes.protect[i] ? protectColor : (planes.apply[i] ? applyColor : null);
                    for (let channel = 0; channel < 3; channel++) pixels[offset + channel] = color ? Math.round(original[offset + channel] * .6 + color[channel] * .4) : original[offset + channel];
                }
                context.putImageData(overlayPixels, 0, 0, left, top, right - left + 1, bottom - top + 1);
            }
            cursorStatus();
        });
    };
    const repaintAll = () => {
        protectCount = 0; applyCount = 0;
        for (let i = 0; i < planes.protect.length; i++) {
            if (planes.protect[i]) protectCount++;
            if (planes.apply[i]) applyCount++;
        }
        markDirty(0, 0, width - 1, height - 1);
        render();
    };
    const brushSettings = () => {
        const size = Number(byId('brush-size').value);
        if (!Number.isInteger(size) || size < 1 || size > 100) throw new Error('Choose a brush size from 1 to 100 pixels.');
        return { radius: (size - 1) / 2, erase: byId('brush-action').value === 'erase', planeName: byId('brush-plane').value };
    };
    const disk = (x, y, { radius, erase, planeName } = brushSettings()) => {
        const plane = planes[planeName];
        const left = Math.max(0, Math.ceil(x - radius)), right = Math.min(width - 1, Math.floor(x + radius));
        const top = Math.max(0, Math.ceil(y - radius)), bottom = Math.min(height - 1, Math.floor(y + radius));
        let changed = false;
        for (let yy = top; yy <= bottom; yy++) {
            for (let xx = left; xx <= right; xx++) {
                if ((xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2) {
                    const index = yy * width + xx;
                    if (erase) {
                        if (planes.protect[index]) { protectCount--; changed = true; }
                        if (planes.apply[index]) { applyCount--; changed = true; }
                        planes.protect[index] = 0; planes.apply[index] = 0;
                    } else if (!plane[index]) {
                        plane[index] = 255; changed = true;
                        if (planeName === 'protect') protectCount++; else applyCount++;
                    }
                }
            }
        }
        if (changed) markDirty(left, top, right, bottom);
        cursor(x, y);
    };
    const edit = callback => {
        if (busy || !planes || !manual()) return;
        try { checkpoint(); callback(); invalidate(); render(); error(''); }
        catch (problem) { error(problem.message); }
    };
    canvas.addEventListener('pointerdown', event => {
        if (busy || !planes || !manual() || event.button !== 0) return;
        event.preventDefault(); canvas.focus(); canvas.setPointerCapture(event.pointerId);
        checkpoint(); invalidate(); drawing = true; previous = point(event);
        try { disk(...previous); render(); error(''); }
        catch (problem) { drawing = false; error(problem.message); }
    });
    canvas.addEventListener('pointermove', event => {
        if (!drawing || busy) return;
        const next = point(event), count = Math.max(Math.abs(next[0] - previous[0]), Math.abs(next[1] - previous[1]), 1);
        try {
            const brush = brushSettings();
            for (let i = 1; i <= count; i++) disk(Math.round(previous[0] + (next[0] - previous[0]) * i / count), Math.round(previous[1] + (next[1] - previous[1]) * i / count), brush);
            previous = next; render();
        } catch (problem) { drawing = false; error(problem.message); }
    });
    for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(name, () => {
        drawing = false;
        updateBlurStrength();
    });
    canvas.addEventListener('keydown', event => {
        if (busy || !planes || !manual()) return;
        const x = cursorX, y = cursorY;
        const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
        if (moves[event.key]) { event.preventDefault(); cursor(Math.max(0, Math.min(width - 1, x + moves[event.key][0])), Math.max(0, Math.min(height - 1, y + moves[event.key][1]))); }
        if (event.key === ' ') { event.preventDefault(); edit(() => disk(x, y)); }
    });
    byId('brush-clear').addEventListener('click', () => edit(() => { planes.protect.fill(0); planes.apply.fill(0); protectCount = 0; applyCount = 0; markDirty(0, 0, width - 1, height - 1); }));
    byId('brush-undo').addEventListener('click', () => { if (busy || !undo.length) return; planes = undo.pop(); repaintAll(); invalidate(); });
    byId('brush-size').addEventListener('input', event => { byId('brush-size-value').textContent = `${event.target.value} px`; });
    byId('brush-radius').addEventListener('input', event => { byId('brush-radius-value').textContent = `${event.target.value} px`; });
    const updateBrushMode = () => {
        byId('brush-mode-summary').textContent = brushMode();
        if (planes) render();
    };
    for (const id of ['brush-plane', 'brush-action']) byId(id).addEventListener('change', updateBrushMode);
    for (const id of ['brush-radius', 'brush-size']) byId(id).addEventListener('input', invalidate);
    for (const id of ['brush-plane', 'brush-action', 'brush-restoration', 'brush-preparation', 'brush-match-blur']) byId(id).addEventListener('change', () => { drawing = false; invalidate(); });
    byId('brush-include-bundle').addEventListener('change', () => { revision++; clearResults(); update(); });
    byId('brush-enable-post-sr')?.addEventListener('change', event => {
        byId('brush-post-sr-options')?.classList.toggle('hidden', !event.target.checked);
    });

    // Exact grayscale8 binary mask PNG, retained from the reviewed brush UI.
    const crcTable = Uint32Array.from({ length: 256 }, (_, n) => { for (let i = 0; i < 8; i++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
    const chunk = (type, bytes) => {
        const result = new Uint8Array(bytes.length + 12), view = new DataView(result.buffer);
        view.setUint32(0, bytes.length); result.set(new TextEncoder().encode(type), 4); result.set(bytes, 8);
        let crc = 0xffffffff; for (let i = 4; i < bytes.length + 8; i++) crc = crcTable[(crc ^ result[i]) & 255] ^ (crc >>> 8);
        view.setUint32(bytes.length + 8, (crc ^ 0xffffffff) >>> 0); return result;
    };
    const grayPNG = async (values, nativeWidth, nativeHeight) => {
        if (typeof CompressionStream !== 'function') throw new Error('This browser cannot save the selected areas. Use an up-to-date Chrome or Edge browser.');
        const rows = new Uint8Array((nativeWidth + 1) * nativeHeight);
        for (let y = 0; y < nativeHeight; y++) rows.set(values.subarray(y * nativeWidth, (y + 1) * nativeWidth), y * (nativeWidth + 1) + 1);
        const compressed = new Uint8Array(await new Response(new Blob([rows]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());
        const header = new Uint8Array(13), view = new DataView(header.buffer);
        view.setUint32(0, nativeWidth); view.setUint32(4, nativeHeight); header[8] = 8;
        return new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header), chunk('IDAT', compressed), chunk('IEND', new Uint8Array())], { type: 'image/png' });
    };
    const post = async (route, data, headers) => {
        const response = await fetch(api + route, { method: 'POST', body: data, headers });
        let answer;
        try { answer = await response.json(); }
        catch { throw new Error('The app could not get a valid response. Select Check service before trying again.'); }
        if (!response.ok) {
            const detail = typeof answer.detail === 'string' ? answer.detail : '';
            if (/could not be confirmed stopped|do not retry|previous worker stopped unexpectedly/i.test(detail)) {
                const problem = new Error('Check the saved request and restart the app before restoring another face.');
                problem.restartRequired = true;
                throw problem;
            }
            if (/model|\bv3\b|preconditioned_v34/i.test(detail)) throw new Error('The restoration service is not ready. Check service or restart the app.');
            if (/mask/i.test(detail)) throw new Error('The app could not use the marked areas. Review your selections or choose Bypass.');
            throw new Error(detail || 'The request stopped. Check the picture and service status.');
        }
        return answer;
    };
    const form = file => { const data = new FormData(); data.append('file', file); return data; };
    const pictureForm = data => {
        data.append('input_review', 'picture_upload');
        if (pictureCrop) data.append('picture_crop', JSON.stringify(pictureCrop));
        return data;
    };
    const maskedForm = (file, savedMasks, radius) => {
        const data = form(file);
        data.append('protect_mask', savedMasks.protect, 'Protect.png'); data.append('apply_mask', savedMasks.apply, 'Apply.png');
        data.append('radius', radius);
        data.append('match_blur', String(matchBlur()));
        return data;
    };
    const renderManualCropCanvas = () => {
        if (!manualCropMode || !pictureImage) return;
        const imgW = pictureImage.naturalWidth, imgH = pictureImage.naturalHeight;
        if (cropCanvas.width !== imgW || cropCanvas.height !== imgH) {
            cropCanvas.width = imgW;
            cropCanvas.height = imgH;
        }
        cropCtx.clearRect(0, 0, imgW, imgH);
        cropCtx.drawImage(pictureImage, 0, 0, imgW, imgH);
        if (!manualDraftRect) return;
        const { x, y, width: w, height: h } = manualDraftRect;
        cropCtx.save();
        cropCtx.fillStyle = 'rgba(10, 20, 18, 0.55)';
        cropCtx.beginPath();
        cropCtx.rect(0, 0, imgW, imgH);
        cropCtx.rect(x, y, w, h);
        cropCtx.fill('evenodd');
        if (w > 0 && h > 0) {
            const unit = Math.max(1, Math.max(imgW, imgH) / 300);
            cropCtx.strokeStyle = '#dbec87';
            cropCtx.lineWidth = unit * 1.5;
            cropCtx.strokeRect(x, y, w, h);
            const handle = Math.max(2, Math.min(unit * 6, w, h));
            cropCtx.fillStyle = '#dbec87';
            cropCtx.fillRect(x + w - handle, y + h - handle, handle, handle);
        }
        cropCtx.restore();
    };
    const setManualDraftRect = next => {
        manualDraftRect = next;
        renderManualCropCanvas();
        updateManualCropUI();
    };
    const exitManualCrop = () => {
        manualCropMode = false;
        manualDrawing = false;
        manualGesture = undefined;
        manualDraftRect = undefined;
        byId('picture-preview').classList.remove('is-manual-crop');
        cropCanvas.classList.add('hidden');
        cropCanvas.width = 0;
        cropCanvas.height = 0;
        updateManualCropSize();
    };
    const enterManualCrop = () => {
        if (busy || !pictureImage || captureId || manualCropMode) return;
        manualCropMode = true;
        manualDrawing = false;
        manualGesture = undefined;
        manualDraftRect = Array.isArray(pictureCrop)
            ? { x: pictureCrop[0], y: pictureCrop[1], width: pictureCrop[2], height: pictureCrop[3] }
            : undefined;
        byId('picture-preview').classList.add('is-manual-crop');
        cropCanvas.classList.remove('hidden');
        renderManualCropCanvas();
        update();
        cropCanvas.focus({ preventScroll: true });
    };
    const applyManualCrop = () => {
        if (busy || !pictureImage || captureId || !manualCropMode) return false;
        const imgW = pictureImage.naturalWidth, imgH = pictureImage.naturalHeight;
        if (!isValidCropRect(manualDraftRect, imgW, imgH, 16, 1600)) return false;
        const { x, y, width: w, height: h } = manualDraftRect;
        manualCropRect = [x, y, w, h];
        const choices = byId('picture-face');
        let manualOption = choices.querySelector('option[value="manual"]');
        if (!manualOption) {
            manualOption = new Option('Manual crop', 'manual');
            const fullOption = choices.querySelector('option[value="-1"]');
            choices.add(manualOption, fullOption || null);
        }
        choices.value = 'manual';
        byId('picture-face-field').classList.remove('hidden');
        const status = byId('picture-face-status');
        status.textContent = `Using manual crop (${w} × ${h} px).`;
        status.classList.remove('hidden');
        exitManualCrop();
        selectPictureCrop(manualCropRect, 'Manual crop');
        return true;
    };
    const manualPoint = event => {
        const view = makeView(pictureImage.naturalWidth, pictureImage.naturalHeight);
        return pointerToSource(event.clientX, event.clientY, cropCanvas.getBoundingClientRect(), view);
    };
    cropCanvas.addEventListener('pointerdown', event => {
        if (busy || !manualCropMode || !pictureImage || captureId) return;
        if (event.button && event.button !== 0) return;
        event.preventDefault();
        cropCanvas.focus({ preventScroll: true });
        const p = manualPoint(event);
        const resize = manualDraftRect && Math.abs(p.x - manualDraftRect.x - manualDraftRect.width) < 20 / p.scale
            && Math.abs(p.y - manualDraftRect.y - manualDraftRect.height) < 20 / p.scale;
        const move = manualDraftRect && p.x >= manualDraftRect.x && p.x <= manualDraftRect.x + manualDraftRect.width
            && p.y >= manualDraftRect.y && p.y <= manualDraftRect.y + manualDraftRect.height;
        manualGesture = {
            start: p,
            rect: manualDraftRect ? { ...manualDraftRect } : undefined,
            mode: resize ? 'resize' : move ? 'move' : 'draw',
        };
        manualDrawing = true;
        cropCanvas.setPointerCapture(event.pointerId);
        if (manualGesture.mode === 'draw') setManualDraftRect({ x: p.x, y: p.y, width: 0, height: 0 });
    });
    cropCanvas.addEventListener('pointermove', event => {
        if (!manualDrawing || !manualGesture || !manualCropMode || busy || !pictureImage) return;
        const imgW = pictureImage.naturalWidth, imgH = pictureImage.naturalHeight;
        const p = manualPoint(event), s = manualGesture.start, r = manualGesture.rect;
        if (manualGesture.mode === 'move') {
            setManualDraftRect({
                ...r,
                x: Math.max(0, Math.min(imgW - r.width, r.x + p.x - s.x)),
                y: Math.max(0, Math.min(imgH - r.height, r.y + p.y - s.y)),
            });
        } else if (manualGesture.mode === 'resize') {
            const maxW = Math.min(1600, imgW - r.x);
            const maxH = Math.min(1600, imgH - r.y);
            setManualDraftRect({
                ...r,
                width: Math.max(Math.min(16, maxW), Math.min(maxW, p.x - r.x)),
                height: Math.max(Math.min(16, maxH), Math.min(maxH, p.y - r.y)),
            });
        } else {
            const left = p.x >= s.x ? s.x : Math.max(s.x - 1600, p.x);
            const top = p.y >= s.y ? s.y : Math.max(s.y - 1600, p.y);
            const right = p.x >= s.x ? Math.min(s.x + 1600, p.x) : s.x;
            const bottom = p.y >= s.y ? Math.min(s.y + 1600, p.y) : s.y;
            setManualDraftRect({ x: left, y: top, width: right - left, height: bottom - top });
        }
    });
    for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
        cropCanvas.addEventListener(name, () => {
            if (!manualDrawing) return;
            manualDrawing = false;
            const gestureMode = manualGesture?.mode;
            manualGesture = undefined;
            if (gestureMode === 'draw' && manualDraftRect && (manualDraftRect.width === 0 || manualDraftRect.height === 0)) {
                setManualDraftRect(undefined);
            } else {
                update();
            }
        });
    }
    cropCanvas.addEventListener('keydown', event => {
        if (busy || !manualCropMode || !pictureImage || captureId) return;
        const imgW = pictureImage.naturalWidth, imgH = pictureImage.naturalHeight;
        if (event.key === 'Enter' && !manualDraftRect) {
            event.preventDefault();
            if (imgW < 16 || imgH < 16) { updateManualCropSize(); return; }
            const w = Math.min(imgW, 1600, Math.max(16, Math.round(imgW / 2)));
            const h = Math.min(imgH, 1600, Math.max(16, Math.round(imgH / 2)));
            setManualDraftRect({ x: Math.floor((imgW - w) / 2), y: Math.floor((imgH - h) / 2), width: w, height: h });
            return;
        }
        if (!manualDraftRect || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
        event.preventDefault();
        const next = { ...manualDraftRect };
        const dx = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
        const dy = event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0;
        if (event.shiftKey) {
            const maxW = Math.min(1600, imgW - next.x);
            const maxH = Math.min(1600, imgH - next.y);
            next.width = Math.max(Math.min(16, maxW), Math.min(maxW, next.width + dx));
            next.height = Math.max(Math.min(16, maxH), Math.min(maxH, next.height + dy));
        } else {
            next.x = Math.max(0, Math.min(imgW - next.width, next.x + dx));
            next.y = Math.max(0, Math.min(imgH - next.height, next.y + dy));
        }
        setManualDraftRect(next);
    });
    byId('picture-manual-crop').addEventListener('click', enterManualCrop);
    byId('picture-manual-apply').addEventListener('click', () => {
        if (applyManualCrop()) byId('picture-manual-crop').focus({ preventScroll: true });
    });
    byId('picture-manual-cancel').addEventListener('click', () => {
        if (busy || !manualCropMode) return;
        exitManualCrop();
        update();
        byId('picture-manual-crop').focus({ preventScroll: true });
    });
    byId('brush-continue').addEventListener('click', () => {
        if (busy || !manualCropMode) return;
        if (!applyManualCrop()) {
            exitManualCrop();
            update();
        }
    });
    const currentPrepPreset = () => {
        const el = byId('step2-prep-preset');
        return el && typeof el.value === 'string' && el.value ? el.value : 'auto';
    };
    const currentPrepStrength = () => {
        const el = byId('step2-prep-strength');
        const val = el ? Number(el.value) : 3.0;
        return Number.isFinite(val) ? Math.max(0.5, Math.min(8.0, val)) : 3.0;
    };
    const currentPrepPresetLabel = preset => {
        const key = String(preset || 'auto');
        if (Object.prototype.hasOwnProperty.call(PREP_PRESET_SHORT_LABELS, key)) {
            return PREP_PRESET_SHORT_LABELS[key];
        }
        const sel = byId('step2-prep-preset');
        if (sel && Array.isArray(sel.options)) {
            const opt = sel.options.find(o => o && o.value === key);
            if (opt && opt.textContent) return String(opt.textContent).trim();
        }
        return key;
    };
    const prepVariantKey = (preset, strength) => (
        preset === 'auto' || preset === 'none'
            ? preset
            : `${preset}@${Number(strength).toFixed(1)}`
    );
    const formatPrepVariantChip = variant => {
        const lbl = currentPrepPresetLabel(variant.preset);
        if (variant.preset === 'auto' || variant.preset === 'none') return lbl;
        return `${lbl} (${Number(variant.strength).toFixed(1)})`;
    };
    const effectivePrepVariants = () => {
        if (automatic() && prepFilterVariants.length > 0) {
            return prepFilterVariants.map(v => ({ ...v }));
        }
        const preset = automatic() ? currentPrepPreset() : 'auto';
        const strength = currentPrepStrength();
        return [{ preset, strength, key: prepVariantKey(preset, strength), label: currentPrepPresetLabel(preset) }];
    };
    const activeFaceBatchCount = () => {
        if (basketBatchActive && liveQueue && liveQueue.staged.length > 0) return liveQueue.staged.length;
        if (videoBatch && Array.isArray(videoBatch.items) && videoBatch.items.length > 0) return videoBatch.items.length;
        return sourceFile ? 1 : 0;
    };
    const syncRunButtonTextForVariants = () => {
        const runBtn = byId('brush-run');
        if (!runBtn || busy || videoRetryBlocked) return;
        const faceCount = activeFaceBatchCount();
        const variantCount = automatic() && prepFilterVariants.length > 0 ? prepFilterVariants.length : 1;
        if (variantCount > 1 && faceCount > 0) {
            const total = faceCount * variantCount;
            runBtn.textContent = `Restore ${faceCount} ${faceCount === 1 ? 'face' : 'faces'} × ${variantCount} filters (${total} outputs)`;
            return;
        }
        if (basketBatchActive && liveQueue && liveQueue.staged.length > 0) {
            runBtn.textContent = liveQueue.staged.length === 1 ? 'Restore face' : `Restore ${liveQueue.staged.length} faces`;
        } else if (videoBatch && Array.isArray(videoBatch.items) && videoBatch.items.length > 0) {
            runBtn.textContent = videoBatch.items.some(item => item.status === 'failed')
                ? 'Retry remaining faces'
                : (videoBatch.items.length === 1 ? 'Restore face' : 'Restore faces');
        } else {
            runBtn.textContent = 'Restore selected input';
        }
    };
    const renderPrepFilterVariants = () => {
        const listEl = byId('step2-prep-variants');
        const noteEl = byId('step2-prep-variants-note');
        const clearBtn = byId('step2-clear-filter-variants');
        const addBtn = byId('step2-add-filter-variant');
        const curKey = prepVariantKey(currentPrepPreset(), currentPrepStrength());
        const hasCurrent = prepFilterVariants.some(v => v.key === curKey);
        if (addBtn) {
            addBtn.disabled = !automatic() || hasCurrent || prepFilterVariants.length >= MAX_PREP_VARIANTS;
            addBtn.textContent = hasCurrent
                ? '✓ Filter in outputs'
                : (prepFilterVariants.length >= MAX_PREP_VARIANTS ? `Max ${MAX_PREP_VARIANTS} filters` : '+ Add filter to outputs');
        }
        if (clearBtn) clearBtn.classList.toggle('hidden', prepFilterVariants.length === 0);
        if (listEl) {
            listEl.replaceChildren();
            listEl.classList.toggle('hidden', prepFilterVariants.length === 0);
            for (const variant of prepFilterVariants) {
                const chip = document.createElement('span');
                chip.className = 'prep-variant-chip';
                if (variant.key === curKey) chip.classList.add('is-active');
                chip.setAttribute('role', 'listitem');
                chip.dataset.variantKey = variant.key;

                const lblBtn = document.createElement('button');
                lblBtn.type = 'button';
                lblBtn.className = 'prep-variant-chip-label';
                lblBtn.textContent = formatPrepVariantChip(variant);
                lblBtn.title = 'Click to preview this preparation filter';
                lblBtn.addEventListener('click', () => {
                    const sel = byId('step2-prep-preset');
                    const rng = byId('step2-prep-strength');
                    if (sel) sel.value = variant.preset;
                    if (rng && variant.preset !== 'auto' && variant.preset !== 'none') {
                        rng.value = Number(variant.strength).toFixed(1);
                    }
                    syncStep2PrepControlUI();
                    renderPrepFilterVariants();
                    if (activeScreen === 'options' && automatic()) void runStep2PrepPreview({ force: true });
                });

                const rmBtn = document.createElement('button');
                rmBtn.type = 'button';
                rmBtn.className = 'prep-variant-chip-remove';
                rmBtn.textContent = '×';
                rmBtn.setAttribute('aria-label', `Remove ${formatPrepVariantChip(variant)} filter`);
                rmBtn.addEventListener('click', () => {
                    prepFilterVariants = prepFilterVariants.filter(v => v.key !== variant.key);
                    renderPrepFilterVariants();
                });

                chip.append(lblBtn, rmBtn);
                listEl.append(chip);
            }
        }
        if (noteEl) {
            if (prepFilterVariants.length > 0 && automatic()) {
                const faceCount = Math.max(1, activeFaceBatchCount());
                const total = faceCount * prepFilterVariants.length;
                const extraHint = !hasCurrent
                    ? ' · Previewed filter is not in list yet — click "+ Add filter to outputs" to include it.'
                    : '';
                noteEl.textContent = `${prepFilterVariants.length} ${prepFilterVariants.length === 1 ? 'filter' : 'filters'} per face (${total} total ${total === 1 ? 'output' : 'outputs'} for ${faceCount} ${faceCount === 1 ? 'face' : 'faces'})${extraHint}`;
                noteEl.classList.remove('hidden');
            } else {
                noteEl.textContent = '';
                noteEl.classList.add('hidden');
            }
        }
        syncRunButtonTextForVariants();
    };
    const getStep2PreviewTarget = () => {
        if (basketBatchActive && liveQueue && liveQueue.staged.length > 0) {
            const idx = Math.max(0, Math.min(step2PreviewIdx, liveQueue.staged.length - 1));
            step2PreviewIdx = idx;
            const entry = liveQueue.staged[idx];
            return {
                kind: 'basket',
                index: idx,
                entry,
                cropToken: entry.crop_token,
                label: entry.face_label || `Face ${idx + 1}`,
                thumbUrl: safePngOrEmpty(entry.thumbnail),
            };
        }
        if (videoBatch && Array.isArray(videoBatch.items) && videoBatch.items.length > 0) {
            const idx = Math.max(0, Math.min(step2PreviewIdx, videoBatch.items.length - 1));
            step2PreviewIdx = idx;
            const item = videoBatch.items[idx];
            return {
                kind: 'video',
                index: idx,
                item,
                file: item.file,
                captureId: item.captureId || '',
                label: `Face ${item.faceNumber}`,
                thumbUrl: item.url || '',
            };
        }
        if (sourceFile) {
            return {
                kind: 'picture',
                index: 0,
                file: sourceFile,
                captureId: captureId || '',
                pictureCrop,
                label: '',
                thumbUrl: byId('upload-preview')?.getAttribute('src') || '',
            };
        }
        return null;
    };
    const syncStep2GalleryPreviewHighlight = () => {
        const gallery = byId('video-settings-gallery');
        if (!gallery || !gallery.children) return;
        const cards = Array.from(gallery.children);
        cards.forEach((card, idx) => {
            if (!card || !card.classList) return;
            card.classList.toggle('is-preview-target', cards.length > 0 && idx === step2PreviewIdx);
        });
    };
    const selectStep2PreviewIndex = idx => {
        step2PreviewIdx = Math.max(0, Number(idx) || 0);
        syncStep2GalleryPreviewHighlight();
        if (activeScreen === 'options' && automatic()) {
            void runStep2PrepPreview({ force: true });
        }
    };
    const syncStep2PrepControlUI = () => {
        const box = byId('step2-prep-controls');
        const strengthRow = byId('step2-prep-strength-row');
        const strengthInput = byId('step2-prep-strength');
        const strengthVal = byId('step2-prep-strength-value');
        const strengthHint = byId('step2-prep-strength-hint');
        const preset = currentPrepPreset();
        const strength = currentPrepStrength();
        const showControls = automatic();
        if (box) box.classList.toggle('hidden', !showControls);
        const needsStrength = showControls && preset !== 'auto' && preset !== 'none';
        if (strengthRow) strengthRow.classList.toggle('hidden', !needsStrength);
        if (strengthInput) strengthInput.disabled = !needsStrength;
        if (strengthVal) strengthVal.textContent = strength.toFixed(1);
        if (strengthHint) {
            strengthHint.textContent = strength < 2.5
                ? 'Lighter than calibrated default'
                : strength > 3.5
                    ? 'Stronger conditioning'
                    : 'Calibrated default (3.0)';
        }
        renderPrepFilterVariants();
    };
    const resetStep2PrepPreview = ({ resetSelection = false } = {}) => {
        prepPreviewSeq++;
        prepPreviewPending = false;
        prepPreviewState = null;
        if (prepDebounceTimer !== null && typeof clearTimeout === 'function') {
            clearTimeout(prepDebounceTimer);
            prepDebounceTimer = null;
        }
        if (resetSelection) {
            const sel = byId('step2-prep-preset');
            const rng = byId('step2-prep-strength');
            if (sel) sel.value = 'auto';
            if (rng) rng.value = '3.0';
            prepFilterVariants = [];
            step2PreviewIdx = 0;
        }
        const compare = byId('options-prep-compare');
        const origImg = byId('options-prep-original');
        const prepImg = byId('options-prep-prepared');
        const sumEl = byId('step2-prep-summary');
        if (compare) compare.classList.add('hidden');
        if (origImg) origImg.removeAttribute('src');
        if (prepImg) prepImg.removeAttribute('src');
        if (sumEl) {
            sumEl.textContent = '';
            sumEl.classList.add('hidden');
        }
        syncStep2PrepControlUI();
    };
    const resetStep2Prefilter = () => {
        prefilterSeq++;
        prefilterState = null;
        resetStep2PrepPreview({ resetSelection: true });
        const card = byId('step2-prefilter-card');
        const compare = byId('options-prefilter-compare');
        const origImg = byId('options-prefilter-original');
        const filtImg = byId('options-prefilter-filtered');
        const filtFig = byId('options-prefilter-filtered-fig');
        const toggle = byId('step2-apply-periodic-filter');
        if (card) card.classList.add('hidden');
        if (compare) compare.classList.add('hidden');
        if (origImg) origImg.removeAttribute('src');
        if (filtImg) filtImg.removeAttribute('src');
        if (filtFig) filtFig.classList.remove('is-bypassed');
        if (toggle) toggle.checked = true;
        if (!videoBatch && !basketBatchActive) {
            byId('options-preview')?.classList.remove('hidden');
            byId('options-preview-caption')?.classList.remove('hidden');
        }
    };
    const renderStep2Prefilter = () => {
        syncStep2PrepControlUI();
        syncStep2GalleryPreviewHighlight();
        const preset = currentPrepPreset();
        const isBatch = Boolean(videoBatch || basketBatchActive);
        const card = byId('step2-prefilter-card');
        const badge = byId('step2-prefilter-badge');
        const toggle = byId('step2-apply-periodic-filter');
        const compare = byId('options-prefilter-compare');
        const origImg = byId('options-prefilter-original');
        const filtImg = byId('options-prefilter-filtered');
        const filtFig = byId('options-prefilter-filtered-fig');
        const caption = byId('options-prefilter-caption');
        const prepCompare = byId('options-prep-compare');
        const prepOrig = byId('options-prep-original');
        const prepImg = byId('options-prep-prepared');
        const prepCap = byId('options-prep-caption');
        const prepSum = byId('step2-prep-summary');

        const showPrefilterCard = Boolean(prefilterState && automatic() && preset === 'auto');
        if (card) card.classList.toggle('hidden', !showPrefilterCard);
        const showPrepSummary = Boolean(prepPreviewState && automatic());
        if (prepSum) {
            if (showPrepSummary) {
                const bv = prepPreviewState.beforeSharpness;
                const pv = prepPreviewState.preparedSharpness;
                const sharpNote = Number.isFinite(bv) && Number.isFinite(pv)
                    ? ` · Sharpness: ${bv.toFixed(1)} → ${pv.toFixed(1)} px²`
                    : '';
                const targetPrefix = prepPreviewState.targetLabel ? `[${prepPreviewState.targetLabel}] ` : '';
                prepSum.textContent = `${targetPrefix}${prepPreviewState.summaryText}${sharpNote}`;
                prepSum.classList.remove('hidden');
            } else {
                prepSum.textContent = '';
                prepSum.classList.add('hidden');
            }
        }

        const previewTarget = getStep2PreviewTarget();
        if (showPrefilterCard && compare && origImg && filtImg) {
            if (badge) badge.textContent = prefilterState.badgeText;
            if (toggle) toggle.checked = Boolean(prefilterState.apply);
            const origSrc = previewTarget?.thumbUrl || byId('upload-preview')?.getAttribute('src') || '';
            if (origSrc) origImg.src = origSrc;
            filtImg.src = prefilterState.filteredPreview;
            if (filtFig) filtFig.classList.toggle('is-bypassed', !prefilterState.apply);
            if (caption) {
                caption.textContent = prefilterState.apply
                    ? 'Filtered Preview (Lines Removed)'
                    : 'Filter bypassed (Original will be used)';
            }
            if (prepCompare) prepCompare.classList.add('hidden');
            byId('options-preview')?.classList.add('hidden');
            byId('options-preview-caption')?.classList.add('hidden');
            compare.classList.remove('hidden');
            return;
        }

        if (compare) compare.classList.add('hidden');
        const showPrepCompare = Boolean(
            prepPreviewState && automatic() && prepPreviewState.preparedPreview && prepCompare && prepOrig && prepImg
        );
        if (showPrepCompare) {
            prepOrig.src = prepPreviewState.originalPreview || previewTarget?.thumbUrl || byId('upload-preview')?.getAttribute('src') || '';
            prepImg.src = prepPreviewState.preparedPreview;
            if (prepCap) {
                const baseCap = prepPreviewState.preset === 'auto'
                    ? 'Auto output preview'
                    : `${prepPreviewState.presetLabel || 'Filtered'} preview`;
                prepCap.textContent = prepPreviewState.targetLabel
                    ? `${prepPreviewState.targetLabel} — ${baseCap}`
                    : baseCap;
            }
            byId('options-preview')?.classList.add('hidden');
            byId('options-preview-caption')?.classList.add('hidden');
            prepCompare.classList.remove('hidden');
            return;
        }

        if (prepCompare) prepCompare.classList.add('hidden');
        if (!isBatch) {
            byId('options-preview')?.classList.remove('hidden');
            byId('options-preview-caption')?.classList.remove('hidden');
        }
    };
    const runStep2PrepPreview = async ({ force = false } = {}) => {
        syncStep2PrepControlUI();
        if (!automatic() || !available || busy) {
            renderStep2Prefilter();
            return;
        }
        const target = getStep2PreviewTarget();
        if (typeof fetch !== 'function' || !target) {
            prepPreviewState = null;
            renderStep2Prefilter();
            return;
        }
        const preset = currentPrepPreset();
        const strength = currentPrepStrength();
        const applyPeriodic = prefilterState ? Boolean(prefilterState.apply) : true;
        const targetKey = target.kind === 'basket'
            ? `b:${target.cropToken || ''}`
            : target.kind === 'video'
                ? `v:${target.captureId || ''}:${target.file?.size || 0}:${target.index}`
                : `p:${target.file?.name || ''}:${target.file?.size || 0}:${JSON.stringify(target.pictureCrop || null)}`;
        const cacheKey = `${targetKey}:${preset}:${strength.toFixed(1)}:${applyPeriodic}`;
        if (!force && prepPreviewState && prepPreviewState.cacheKey === cacheKey) {
            renderStep2Prefilter();
            return;
        }
        if (prepPreviewInFlight) {
            prepPreviewPending = true;
            return;
        }
        prepPreviewInFlight = true;
        prepPreviewPending = false;
        const seq = ++prepPreviewSeq;
        const sumEl = byId('step2-prep-summary');
        if (sumEl) {
            sumEl.textContent = target.label ? `Updating ${target.label} prepared preview…` : 'Updating prepared preview…';
            sumEl.classList.remove('hidden');
        }
        try {
            const data = new FormData();
            const headers = {};
            if (target.kind === 'basket') {
                data.append('crop_token', target.cropToken);
            } else if (target.kind === 'video') {
                data.append('file', target.file);
                if (target.captureId) {
                    data.append('capture_id', target.captureId);
                    if (videoToken) headers['X-Capture-Token'] = videoToken;
                }
            } else {
                data.append('file', target.file);
                if (target.captureId) {
                    data.append('capture_id', target.captureId);
                    if (videoToken) headers['X-Capture-Token'] = videoToken;
                } else if (target.pictureCrop) {
                    data.append('picture_crop', JSON.stringify(target.pictureCrop));
                }
            }
            data.append('prep_preset', preset);
            data.append('prep_strength', strength.toFixed(1));
            data.append('apply_periodic_filter', applyPeriodic ? 'true' : 'false');
            const response = await fetch(api + '/prep-preview', { method: 'POST', body: data, headers });
            if (!response || !response.ok) {
                if (seq === prepPreviewSeq && automatic()) {
                    prepPreviewState = null;
                    renderStep2Prefilter();
                    if (sumEl) {
                        sumEl.textContent = 'Prepared preview unavailable.';
                        sumEl.classList.remove('hidden');
                    }
                }
                return;
            }
            const payload = await readJsonStrict(response, '/prep-preview');
            if (seq !== prepPreviewSeq || !automatic()) return;
            if (payload && typeof payload.prepared_preview === 'string' && payload.prepared_preview.startsWith('data:image/png;base64,')) {
                prepPreviewState = {
                    cacheKey,
                    targetLabel: target.label || '',
                    preset: typeof payload.preset === 'string' ? payload.preset : preset,
                    presetLabel: typeof payload.preset_label === 'string' ? payload.preset_label : preset,
                    strength: Number.isFinite(Number(payload.strength)) ? Number(payload.strength) : strength,
                    originalPreview: typeof payload.original_preview === 'string' && payload.original_preview.startsWith('data:image/png;base64,')
                        ? payload.original_preview
                        : '',
                    preparedPreview: validPNG(payload.prepared_preview),
                    beforeSharpness: Number.isFinite(Number(payload.before_sharpness)) ? Number(payload.before_sharpness) : null,
                    preparedSharpness: Number.isFinite(Number(payload.prepared_sharpness)) ? Number(payload.prepared_sharpness) : null,
                    summaryText: typeof payload.summary_text === 'string' && payload.summary_text.trim()
                        ? payload.summary_text.trim()
                        : 'Prepared preview ready',
                };
            } else {
                prepPreviewState = null;
            }
            renderStep2Prefilter();
        } catch (err) {
            if (typeof console !== 'undefined' && typeof console.warn === 'function') {
                console.warn('Step 2 prepared preview failed:', err instanceof Error ? err.message : String(err));
            }
            if (seq === prepPreviewSeq && automatic()) {
                prepPreviewState = null;
                renderStep2Prefilter();
                if (sumEl) {
                    sumEl.textContent = 'Prepared preview unavailable.';
                    sumEl.classList.remove('hidden');
                }
            }
        } finally {
            prepPreviewInFlight = false;
            if (prepPreviewPending && automatic() && available && !busy) {
                prepPreviewPending = false;
                void runStep2PrepPreview({ force: true });
            }
        }
    };
    const runStep2PrefilterCheck = async () => {
        syncStep2PrepControlUI();
        if (!automatic() || !available || busy) {
            renderStep2Prefilter();
            return;
        }
        if (typeof fetch !== 'function') return;
        if (basketBatchActive && liveQueue && liveQueue.staged.length > 0) {
            prefilterState = null;
            renderStep2Prefilter();
            void runStep2PrepPreview();
            return;
        }
        const activeVideo = videoBatch && videoBatch.items.length > 0
            ? (videoBatch.items[Math.min(step2PreviewIdx, videoBatch.items.length - 1)] || videoBatch.items[0])
            : null;
        const targetFile = activeVideo ? activeVideo.file : sourceFile;
        if (!targetFile) {
            resetStep2Prefilter();
            return;
        }
        const cacheKey = activeVideo
            ? `v:${activeVideo.captureId || ''}:${targetFile.size || 0}`
            : `p:${targetFile.name || ''}:${targetFile.size || 0}:${JSON.stringify(pictureCrop || null)}`;
        if (prefilterState && prefilterState.cacheKey === cacheKey) {
            renderStep2Prefilter();
            void runStep2PrepPreview();
            return;
        }
        const seq = ++prefilterSeq;
        try {
            const data = new FormData();
            data.append('file', targetFile);
            const headers = {};
            if (activeVideo && activeVideo.captureId) {
                data.append('capture_id', activeVideo.captureId);
                if (videoToken) headers['X-Capture-Token'] = videoToken;
            } else if (!captureId && pictureCrop) {
                data.append('picture_crop', JSON.stringify(pictureCrop));
            }
            const response = await fetch(api + '/prefilter-preview', { method: 'POST', body: data, headers });
            if (response && response.ok) {
                const payload = await readJsonStrict(response, '/prefilter-preview');
                if (seq !== prefilterSeq || !automatic()) return;
                if (payload && payload.detected === true && typeof payload.filtered_preview === 'string') {
                    prefilterState = {
                        cacheKey,
                        token: typeof payload.preview_token === 'string' ? payload.preview_token : '',
                        filterType: typeof payload.filter_type === 'string' ? payload.filter_type : '',
                        badgeText: typeof payload.badge_text === 'string' && payload.badge_text.trim()
                            ? payload.badge_text.trim()
                            : 'Periodic lines removed via Adaptive 2D-FFT Wedge Notch',
                        filteredPreview: validPNG(payload.filtered_preview),
                        apply: true,
                    };
                } else {
                    prefilterState = null;
                }
            } else {
                if (seq !== prefilterSeq || !automatic()) return;
                prefilterState = null;
            }
            renderStep2Prefilter();
            void runStep2PrepPreview();
        } catch (err) {
            if (typeof console !== 'undefined' && typeof console.warn === 'function') {
                console.warn('Step 2 prefilter check failed:', err instanceof Error ? err.message : String(err));
            }
            if (seq === prefilterSeq && automatic()) {
                prefilterState = null;
                renderStep2Prefilter();
                void runStep2PrepPreview();
            }
        }
    };
    const addFilterVariantBtn = byId('step2-add-filter-variant');
    if (addFilterVariantBtn) {
        addFilterVariantBtn.addEventListener('click', () => {
            if (!automatic() || prepFilterVariants.length >= MAX_PREP_VARIANTS) return;
            const preset = currentPrepPreset();
            const strength = currentPrepStrength();
            const key = prepVariantKey(preset, strength);
            if (!prepFilterVariants.some(v => v.key === key)) {
                prepFilterVariants.push({ preset, strength, key, label: currentPrepPresetLabel(preset) });
            }
            renderPrepFilterVariants();
        });
    }
    const clearFilterVariantsBtn = byId('step2-clear-filter-variants');
    if (clearFilterVariantsBtn) {
        clearFilterVariantsBtn.addEventListener('click', () => {
            prepFilterVariants = [];
            renderPrepFilterVariants();
        });
    }
    const prefilterToggleEl = byId('step2-apply-periodic-filter');
    if (prefilterToggleEl) {
        prefilterToggleEl.addEventListener('change', () => {
            if (!prefilterState) return;
            prefilterState.apply = Boolean(prefilterToggleEl.checked);
            renderStep2Prefilter();
            if (activeScreen === 'options') void runStep2PrepPreview({ force: true });
        });
    }
    const prepPresetEl = byId('step2-prep-preset');
    if (prepPresetEl) {
        prepPresetEl.addEventListener('change', () => {
            syncStep2PrepControlUI();
            if (activeScreen === 'options' && automatic()) {
                void runStep2PrepPreview({ force: true });
            } else {
                renderStep2Prefilter();
            }
        });
    }
    const prepStrengthEl = byId('step2-prep-strength');
    if (prepStrengthEl) {
        const onStrengthUpdate = () => {
            syncStep2PrepControlUI();
            if (activeScreen !== 'options' || !automatic()) return;
            if (prepDebounceTimer !== null && typeof clearTimeout === 'function') clearTimeout(prepDebounceTimer);
            if (typeof setTimeout === 'function') {
                prepDebounceTimer = setTimeout(() => {
                    prepDebounceTimer = null;
                    void runStep2PrepPreview({ force: true });
                }, 160);
            } else {
                void runStep2PrepPreview({ force: true });
            }
        };
        prepStrengthEl.addEventListener('input', onStrengthUpdate);
        prepStrengthEl.addEventListener('change', () => {
            if (prepDebounceTimer !== null && typeof clearTimeout === 'function') {
                clearTimeout(prepDebounceTimer);
                prepDebounceTimer = null;
            }
            syncStep2PrepControlUI();
            if (activeScreen === 'options' && automatic()) void runStep2PrepPreview({ force: true });
        });
    }
    let activeScreen = 'inspect';
    byId('brush-restoration').addEventListener('change', () => {
        if (!automatic()) {
            renderStep2Prefilter();
        } else if (activeScreen === 'options') {
            runStep2PrefilterCheck();
        }
    });
    window.addEventListener('workbench:screen', event => {
        activeScreen = event?.detail?.screen || activeScreen;
        if (activeScreen === 'options') {
            runStep2PrefilterCheck();
        }
        renderLiveQueueBar();
    });

    const resetInput = () => {
        resetStep2Prefilter();
        lastReferenceFile = null;
        if (renderFrame) cancelAnimationFrame(renderFrame);
        renderFrame = 0; overlayPixels = undefined; dirty = undefined; protectCount = 0; applyCount = 0;
        sourceFile = undefined; captureId = undefined; originalPixels = undefined; planes = undefined; undo = []; width = 0; height = 0; drawing = false;
        pictureImage = pictureCrop = undefined; pictureCrops = []; pictureBoxes = []; pictureLandmarks = [];
        manualCropRect = undefined;
        exitManualCrop();
        byId('picture-face').replaceChildren();
        byId('picture-face-field').classList.add('hidden');
        byId('picture-face-status').classList.add('hidden');
        canvas.width = 0; canvas.height = 0;
        byId('input-picture').classList.add('hidden');
        byId('upload-preview').removeAttribute('src'); byId('upload-preview').classList.add('hidden');
        const mainPreview = byId('picture-main-preview');
        if (mainPreview) {
            mainPreview.removeAttribute('src');
            mainPreview.classList.add('hidden');
        }
        byId('picture-empty')?.classList.remove('hidden');
        invalidate();
    };
    function selectPictureCrop(rectangle, label) {
        resetStep2Prefilter();
        pictureCrop = rectangle;
        const [x, y, w, h] = rectangle || [0, 0, pictureImage.naturalWidth, pictureImage.naturalHeight];
        width = canvas.width = w;
        height = canvas.height = h;
        context.drawImage(pictureImage, x, y, w, h, 0, 0, w, h);
        originalPixels = context.getImageData(0, 0, w, h);
        const preview = rectangle ? canvas.toDataURL('image/png') : pictureImage.src;
        overlayPixels = new ImageData(new Uint8ClampedArray(originalPixels.data), w, h);
        planes = { protect: new Uint8Array(w * h), apply: new Uint8Array(w * h) };
        undo = []; dirty = undefined; protectCount = applyCount = 0;
        cursorX = cursorY = 0;
        byId('input-picture').classList.remove('hidden');
        byId('input-picture-label').textContent = byId('upload-preview').alt = label;
        byId('upload-preview').src = preview;
        byId('upload-preview').classList.remove('hidden');
        const mainPreview = byId('picture-main-preview');
        if (mainPreview) {
            mainPreview.alt = label;
            mainPreview.width = w;
            mainPreview.height = h;
            mainPreview.src = preview;
            mainPreview.classList.remove('hidden');
        }
        byId('picture-empty')?.classList.add('hidden');
        byId('brush-dimensions').textContent = `Picture size: ${w} × ${h} pixels. No areas are marked yet.`;
        invalidate(); render();
    }
    byId('picture-face').addEventListener('change', event => {
        if (busy || !pictureImage || captureId) return;
        if (manualCropMode) exitManualCrop();
        const value = event.target.value;
        if (value === 'manual') {
            if (!manualCropRect) return;
            selectPictureCrop(manualCropRect, 'Manual crop');
            byId('picture-face-status').textContent = `Using manual crop (${manualCropRect[2]} × ${manualCropRect[3]} px).`;
            byId('picture-face-status').classList.remove('hidden');
            return;
        }
        const index = Number(value);
        const selected = Number.isInteger(index) && index >= 0 ? pictureCrops[index] : undefined;
        if (!selected) {
            selectPictureCrop(undefined, pictureLabel);
            byId('picture-face-status').textContent = 'Using the full picture.';
            return;
        }
        selectPictureCrop(selected, `Face ${index + 1} crop`);
        byId('picture-face-status').textContent = `Using the crop for Face ${index + 1}.`;
    });
    const usePicture = async (file, options = {}) => {
        if (busy) { error('Wait for the current task to finish, then choose the picture again.'); return false; }
        clearVideoBatch();
        resetInput(); error('');
        if (!file) return;
        if (file.size === 0 || file.size > 10 * 1024 ** 2 || !['image/png', 'image/jpeg'].includes(file.type)) { error('Choose a PNG or JPEG face picture smaller than 10 MB.'); return; }
        const token = begin(), version = revision;
        progress('Checking your picture.');
        try {
            const data = form(file);
            if (!options.captureId) data.append('scan_faces', 'true');
            const result = await post('/inspect', data);
            if (!current(token, version) || (options.isCurrent && !options.isCurrent())) return false;
            if (!Number.isInteger(result.width) || !Number.isInteger(result.height) || result.width < 1 || result.height < 1 || result.width > 1600 || result.height > 1600 || result.width * result.height > 2560000 || result.neural_calls !== 0) throw new Error('The app could not read the picture size. Please choose another image.');
            const image = new Image(); image.src = validPNG(result.source); await image.decode();
            if (!current(token, version) || (options.isCurrent && !options.isCurrent())) return false;
            if (image.naturalWidth !== result.width || image.naturalHeight !== result.height) throw new Error('The picture could not be prepared correctly. Please choose it again.');
            sourceFile = file; captureId = options.captureId; pictureImage = image;
            pictureLabel = options.label || 'Full uploaded picture';
            pictureCrops = Array.isArray(result.face_crops) ? result.face_crops : [];
            pictureBoxes = Array.isArray(result.face_boxes) ? result.face_boxes : [];
            pictureLandmarks = Array.isArray(result.face_landmarks) ? result.face_landmarks : [];
            const recommendedIndex = Number.isInteger(result.recommended_index) && result.recommended_index >= 0 && result.recommended_index < pictureCrops.length ? result.recommended_index : 0;
            const initialCrop = pictureCrops[recommendedIndex];
            selectPictureCrop(initialCrop, initialCrop ? `Face ${recommendedIndex + 1} crop` : pictureLabel);
            if (!captureId) {
                const choices = byId('picture-face');
                choices.replaceChildren();
                pictureCrops.forEach((_, index) => choices.add(new Option(`Face ${index + 1}`, String(index))));
                choices.add(new Option('Full picture', '-1'));
                choices.value = initialCrop ? String(recommendedIndex) : '-1';
                byId('picture-face-field').classList.toggle('hidden', !pictureCrops.length);
                const status = byId('picture-face-status');
                status.textContent = result.face_scan_unavailable ? 'Face scanning is unavailable. Use the full picture or upload a close-up.'
                    : !initialCrop ? 'No face detected. Use the full picture or upload a close-up.'
                    : pictureCrops.length > 1 ? `Face ${recommendedIndex + 1} is selected. Faces are numbered from left to right.`
                    : 'One face detected. Its crop is selected.';
                status.classList.remove('hidden');
            }
            progress('Picture ready. Select Continue.');
            window.dispatchEvent(new CustomEvent('picture:changed', {detail:{captured:!!captureId,file}}));
            return true;
        } catch (problem) { if (current(token, version)) { resetInput(); error(problem.message); progress('The picture could not be checked. Choose a clear face picture.'); } }
        finally { finish(token); }
    };
    const currentSubjectGroup = () => String(byId('basket-subject-group')?.value || '').trim().slice(0, 48);

    const pillClassForTone = tone => (
        tone === 'danger' ? 'precheck-pill is-danger'
            : tone === 'warning' ? 'precheck-pill is-warning'
                : tone === 'advisory' ? 'precheck-pill is-advisory'
                    : 'precheck-pill is-optimal'
    );
    const buildReviewCropTooltip = entry => {
        if (Number.isFinite(entry?.detection_score)) {
            return `Low-confidence detection (score ${Number(entry.detection_score).toFixed(2)}) — verify framing before restoring`;
        }
        return 'Low-confidence detection — verify framing before restoring';
    };
    const appendSoftReviewBadge = (parent, pill, pillInfo, entry) => {
        if (entry?.needs_crop_review !== true) return;
        const tip = buildReviewCropTooltip(entry);
        if (pillInfo?.label === 'Review crop') {
            pill.className = `${pill.className} staged-review-badge`;
            pill.title = pill.title ? `${pill.title} · ${tip}` : tip;
            return;
        }
        const badge = document.createElement('span');
        badge.className = 'precheck-pill is-advisory staged-review-badge';
        badge.textContent = 'Review crop';
        badge.title = tip;
        parent.append(badge);
    };

    const stageCropOnServer = async (file, opts = {}) => {
        const data = new FormData();
        data.append('file', file);
        data.append('source_type', opts.sourceType || 'picture');
        if (Number.isInteger(opts.frameIndex)) data.append('frame_index', String(opts.frameIndex));
        if (typeof opts.timestampSec === 'number' && Number.isFinite(opts.timestampSec)) {
            data.append('timestamp_sec', String(opts.timestampSec));
        }
        if (opts.faceLabel) data.append('face_label', String(opts.faceLabel));
        if (Number.isInteger(opts.faceNumber)) data.append('face_number', String(opts.faceNumber));
        if (Array.isArray(opts.bbox) && opts.bbox.length === 4) data.append('bbox', JSON.stringify(opts.bbox));
        if (Array.isArray(opts.pictureCrop) && opts.pictureCrop.length === 4) {
            data.append('picture_crop', JSON.stringify(opts.pictureCrop));
        }
        if (Array.isArray(opts.landmarks5pt) && opts.landmarks5pt.length === 5) {
            data.append('landmarks_5pt', JSON.stringify(opts.landmarks5pt));
        }
        const subjectGroup = opts.subjectGroup !== undefined ? opts.subjectGroup : currentSubjectGroup();
        if (subjectGroup) data.append('subject_group', subjectGroup);
        const headers = {};
        if (opts.captureId) {
            data.append('capture_id', opts.captureId);
            if (opts.token) headers['X-Capture-Token'] = opts.token;
        }
        return post('/queue/stage', data, headers);
    };

    const enqueueToBackend = async (stagedEntries, { runId = null, variants = null } = {}) => {
        const mode = byId('brush-restoration').value || 'auto';
        const prepMode = mode === 'auto' ? 'automatic' : 'bypass';
        const includeBundle = Boolean(byId('brush-include-bundle')?.checked);
        const applyPeriodic = prefilterState ? Boolean(prefilterState.apply) : true;
        const activeVariants = Array.isArray(variants) && variants.length > 0
            ? variants
            : effectivePrepVariants();
        const multiVariant = mode === 'auto' && activeVariants.length > 1;
        const expandedItems = [];
        for (const entry of stagedEntries) {
            if (multiVariant) {
                const baseLabel = entry.face_label || 'Face';
                for (const v of activeVariants) {
                    expandedItems.push({
                        crop_token: entry.crop_token,
                        face_label: `${baseLabel} · ${formatPrepVariantChip(v)}`,
                        subject_group: entry.subject_group || '',
                        prep_preset: v.preset,
                        prep_strength: v.strength,
                    });
                }
            } else {
                const single = activeVariants[0] || { preset: 'auto', strength: 3.0 };
                expandedItems.push({
                    crop_token: entry.crop_token,
                    face_label: entry.face_label || null,
                    subject_group: entry.subject_group || '',
                    prep_preset: mode === 'auto' ? single.preset : 'auto',
                    prep_strength: single.strength,
                });
            }
        }
        const primary = activeVariants[0] || { preset: 'auto', strength: 3.0 };
        const body = {
            run_id: runId || null,
            items: expandedItems,
            model: byId('brush-model').value || 'v3',
            restoration: mode,
            preparation_mode: prepMode,
            include_bundle: includeBundle,
            apply_periodic_filter: applyPeriodic,
            prep_preset: mode === 'auto' ? primary.preset : 'auto',
            prep_strength: primary.strength,
        };
        const response = await fetch(api + '/queue/enqueue', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!response || !response.ok) {
            const payload = await readOptionalErrorJson(response, '/queue/enqueue');
            if (typeof payload.detail === 'string' && payload.detail.trim()) {
                throw new Error(payload.detail);
            }
            if (Array.isArray(payload.detail) && payload.detail.length > 0) {
                const staleMultiFilter = payload.detail.some(item => {
                    if (!item || typeof item !== 'object') return false;
                    const loc = Array.isArray(item.loc) ? item.loc.map(String) : [];
                    const isExtra = item.type === 'extra_forbidden' || /extra inputs are not permitted/i.test(String(item.msg || ''));
                    return isExtra && (loc.includes('prep_preset') || loc.includes('prep_strength'));
                });
                if (staleMultiFilter) {
                    throw new Error('The running backend server is outdated for multi-filter outputs. Restart the Forensic DGP app/server and refresh this page.');
                }
                const summary = payload.detail
                    .slice(0, 2)
                    .map(item => {
                        if (!item || typeof item !== 'object') return '';
                        const loc = Array.isArray(item.loc) ? item.loc.map(String).join('.') : '';
                        const msg = typeof item.msg === 'string' ? item.msg.trim() : '';
                        return loc && msg ? `${loc}: ${msg}` : msg;
                    })
                    .filter(Boolean)
                    .join('; ');
                if (summary) throw new Error(summary);
            }
            throw new Error('Could not enqueue selected faces.');
        }
        return await readJsonStrict(response, '/queue/enqueue');
    };

    const renderStagedBasket = () => {
        if (!liveQueue) return;
        const basket = byId('staged-faces-basket');
        const body = byId('staged-basket-body');
        const collapseBtn = byId('basket-toggle-collapse');
        const strip = byId('staged-faces-strip');
        const countEl = byId('staged-basket-count');
        const continueBtn = byId('basket-continue');
        if (!basket || !strip) return;
        const entries = liveQueue.staged;
        basket.classList.toggle('hidden', entries.length === 0);
        if (countEl) countEl.textContent = String(entries.length);
        if (body) body.classList.toggle('hidden', basketCollapsed);
        if (collapseBtn) {
            collapseBtn.setAttribute('aria-expanded', String(!basketCollapsed));
            collapseBtn.textContent = basketCollapsed ? 'Expand' : 'Collapse';
        }
        strip.replaceChildren();
        for (const entry of entries) {
            const card = document.createElement('div');
            card.className = 'staged-face-card';
            card.setAttribute('role', 'listitem');
            card.dataset.itemId = entry.item_id;
            const img = document.createElement('img');
            img.className = 'staged-face-thumb';
            img.src = safePngOrEmpty(entry.thumbnail);
            img.alt = `${entry.face_label || 'Staged face'} thumbnail`;
            const info = document.createElement('div');
            info.className = 'staged-face-info';
            const labelEl = document.createElement('span');
            labelEl.className = 'staged-face-label';
            labelEl.textContent = entry.face_label || 'Face';
            labelEl.title = entry.face_label || 'Face';
            info.append(labelEl);
            if (entry.subject_group) {
                const grp = document.createElement('span');
                grp.className = 'staged-face-group';
                grp.textContent = entry.subject_group;
                grp.title = entry.subject_group;
                info.append(grp);
            }
            const pill = document.createElement('span');
            const pillInfo = entry.precheck_pill || { label: 'Optimal', tone: 'optimal', reasons: [] };
            pill.className = pillClassForTone(pillInfo.tone);
            pill.textContent = pillInfo.label || 'Optimal';
            if (Array.isArray(pillInfo.reasons) && pillInfo.reasons.length) {
                pill.title = pillInfo.reasons.join(' · ');
            }
            const removeBtn = document.createElement('button');
            removeBtn.type = 'button';
            removeBtn.className = 'staged-face-remove';
            removeBtn.textContent = '×';
            removeBtn.setAttribute('aria-label', `Remove ${entry.face_label || 'face'} from basket`);
            removeBtn.addEventListener('click', () => {
                liveQueue.unstage(entry.item_id);
                renderStagedBasket();
                if (basketBatchActive) syncBasketGallery();
                update();
            });
            card.append(img, info, pill);
            appendSoftReviewBadge(card, pill, pillInfo, entry);
            card.append(removeBtn);
            strip.append(card);
        }
        if (continueBtn) {
            continueBtn.disabled = busy || !available || entries.length === 0;
            continueBtn.textContent = liveQueue.active
                ? `Append ${entries.length} to Running Queue →`
                : `Restore Basket (${entries.length}) →`;
        }
    };

    const syncBasketGallery = () => {
        if (!liveQueue) return;
        const gallery = byId('video-settings-gallery');
        if (!gallery) return;
        gallery.replaceChildren();
        const entries = liveQueue.staged;
        if (!entries.length) {
            exitBasketBatch();
            window.dispatchEvent(new CustomEvent('queue:open-inspect'));
            return;
        }
        entries.forEach((entry, idx) => {
            const card = document.createElement('article');
            card.className = 'video-face-card is-preview-clickable';
            if (idx === step2PreviewIdx) card.classList.add('is-preview-target');
            card.setAttribute('tabindex', '0');
            card.setAttribute('title', 'Click to preview preparation filter on this face');
            card.addEventListener('click', () => selectStep2PreviewIndex(idx));
            card.addEventListener('keydown', ev => {
                if (ev.key === 'Enter' || ev.key === ' ') {
                    ev.preventDefault();
                    selectStep2PreviewIndex(idx);
                }
            });
            const title = document.createElement('h2');
            title.textContent = entry.subject_group
                ? `${entry.face_label} (${entry.subject_group})`
                : (entry.face_label || 'Staged face');
            const images = document.createElement('div');
            images.className = 'video-face-images';
            const img = new Image();
            img.src = safePngOrEmpty(entry.thumbnail);
            img.alt = `${entry.face_label || 'Staged face'} preview`;
            images.append(img);
            const pill = document.createElement('span');
            const pillInfo = entry.precheck_pill || { label: 'Optimal', tone: 'optimal' };
            pill.className = pillClassForTone(pillInfo.tone);
            pill.textContent = pillInfo.label;
            card.append(title, pill);
            appendSoftReviewBadge(card, pill, pillInfo, entry);
            card.append(images);
            gallery.append(card);
        });
        syncRunButtonTextForVariants();
    };

    const exitBasketBatch = () => {
        if (!basketBatchActive) return;
        basketBatchActive = false;
        byId('video-settings-gallery')?.replaceChildren();
        videoVisibility(false);
        byId('brush-run').textContent = 'Restore selected input';
        update();
    };

    const stopLiveQueuePolling = () => {
        if (livePollTimer !== null && typeof clearInterval === 'function') {
            clearInterval(livePollTimer);
            livePollTimer = null;
        }
        livePollInFlight = false;
    };

    const renderLiveQueueBar = () => {
        if (!liveQueue) return;
        const bar = byId('live-queue-bar');
        const summary = byId('live-queue-summary');
        const prog = byId('live-queue-progress');
        const drawerToggle = byId('live-queue-toggle-drawer');
        const drawer = byId('live-queue-drawer');
        const viewBtn = byId('live-queue-view-results');
        const cancelBtn = byId('live-queue-cancel-pending');
        const addMoreResultBtn = byId('result-add-more-face');
        if (!bar) return;
        const snap = liveQueue.snapshot;
        const hasRun = Boolean(snap.runId && snap.items.length > 0);
        const showBar = hasRun && snap.active;
        bar.classList.toggle('hidden', !showBar);
        if (addMoreResultBtn) {
            addMoreResultBtn.classList.toggle('hidden', !hasRun);
        }
        if (!showBar) {
            liveQueueDrawerOpen = false;
            if (drawer) {
                drawer.classList.add('hidden');
                drawer.replaceChildren();
            }
            return;
        }
        const activeIdx = Math.min(snap.totalCount, snap.completedCount + 1);
        const activeItem = snap.items.find(it => it.item_id === snap.activeItemId);
        const itemLabel = activeItem?.face_label ? ` • Current: ${activeItem.face_label}` : '';
        if (summary) {
            summary.textContent = `Restoring ${activeIdx} of ${Math.max(1, snap.totalCount)}${itemLabel} • ${snap.completedCount} done, ${snap.queuedCount} queued`;
        }
        const itemPct = Number.isFinite(snap.activeProgress?.percent) ? snap.activeProgress.percent : 0;
        const overallPct = snap.totalCount > 0
            ? Math.min(99, Math.round(((snap.completedCount + itemPct / 100) / snap.totalCount) * 100))
            : itemPct;
        if (prog) {
            prog.value = overallPct;
            prog.setAttribute('value', String(overallPct));
        }
        if (drawerToggle) {
            drawerToggle.textContent = liveQueueDrawerOpen ? `Hide Queue (${snap.totalCount})` : `View Queue (${snap.totalCount})`;
            drawerToggle.setAttribute('aria-expanded', String(liveQueueDrawerOpen));
        }
        if (drawer) {
            drawer.classList.toggle('hidden', !liveQueueDrawerOpen);
            drawer.replaceChildren();
            if (liveQueueDrawerOpen) {
                for (const item of snap.items) {
                    if (item.status === 'cancelled') continue;
                    const row = document.createElement('div');
                    row.className = 'live-queue-row';
                    if (item.status === 'running') row.classList.add('is-active');
                    row.setAttribute('role', 'listitem');
                    const safeThumb = safePngOrEmpty(item.thumbnail);
                    if (safeThumb) {
                        const th = document.createElement('img');
                        th.className = 'live-queue-row-thumb';
                        th.src = safeThumb;
                        th.alt = '';
                        row.append(th);
                    }
                    const lbl = document.createElement('span');
                    lbl.className = 'live-queue-row-label';
                    lbl.textContent = item.face_label || item.item_id;
                    const st = document.createElement('span');
                    st.className = 'live-queue-row-status';
                    st.textContent = item.status === 'done' ? 'Done ✓'
                        : item.status === 'running' ? 'Running ⏳'
                            : item.status === 'queued' ? 'Queued'
                                : 'Error';
                    row.append(lbl, st);
                    if (item.status === 'queued') {
                        const rm = document.createElement('button');
                        rm.type = 'button';
                        rm.className = 'queue-tab-remove';
                        rm.textContent = '×';
                        rm.setAttribute('aria-label', `Remove queued ${item.face_label || item.item_id}`);
                        rm.addEventListener('click', async () => {
                            try {
                                const resp = await fetch(`${api}/queue/${snap.runId}/items/${item.item_id}`, { method: 'DELETE' });
                                if (!resp || !resp.ok) {
                                    const errPayload = await readOptionalErrorJson(resp, 'remove queued item');
                                    throw new Error(typeof errPayload.detail === 'string' && errPayload.detail.trim() ? errPayload.detail : 'Could not remove queued item.');
                                }
                                const updated = await readJsonStrict(resp, 'remove queued item');
                                liveQueue.syncFromServer(updated);
                                renderLiveQueueBar();
                                renderLiveQueueResultUI();
                            } catch (err) {
                                error(err?.message || 'Could not remove queued item.');
                            }
                        });
                        row.append(rm);
                    }
                    drawer.append(row);
                }
            }
        }
        if (viewBtn) {
            viewBtn.classList.toggle('hidden', snap.completedCount < 1 || activeScreen === 'result');
            viewBtn.textContent = `View Results (${snap.completedCount} ready)`;
        }
        if (cancelBtn) {
            cancelBtn.classList.toggle('hidden', snap.queuedCount < 1);
            cancelBtn.textContent = `Cancel Queued (${snap.queuedCount})`;
        }
    };

    const renderSideBySideComparison = snap => {
        const box = byId('result-side-by-side');
        const toggleBtn = byId('result-compare-toggle');
        if (!box || !toggleBtn) return;
        const doneItems = snap.items.filter(it => it.status === 'done' && it.result);
        const canCompare = doneItems.length >= 2;
        toggleBtn.classList.toggle('hidden', !canCompare);
        if (!canCompare) {
            compareSideBySideOpen = false;
            toggleBtn.setAttribute('aria-pressed', 'false');
            box.classList.add('hidden');
            box.replaceChildren();
            return;
        }
        toggleBtn.setAttribute('aria-pressed', String(compareSideBySideOpen));
        toggleBtn.textContent = compareSideBySideOpen ? 'Hide Side-by-Side' : 'Compare Side-by-Side';
        box.classList.toggle('hidden', !compareSideBySideOpen);
        if (!compareSideBySideOpen) {
            box.replaceChildren();
            return;
        }
        box.replaceChildren();
        for (const item of doneItems) {
            const card = document.createElement('article');
            card.className = 'sbs-card';
            if (item.is_best_frame) card.classList.add('is-best');
            const head = document.createElement('div');
            head.className = 'sbs-card-head';
            const title = document.createElement('h3');
            title.className = 'sbs-card-title';
            title.textContent = item.subject_group
                ? `${item.face_label} · ${item.subject_group}`
                : (item.face_label || item.item_id);
            head.append(title);
            if (item.is_best_frame) {
                const badge = document.createElement('span');
                badge.className = 'best-frame-badge';
                badge.textContent = 'Best Frame';
                head.append(badge);
            }
            const imgs = document.createElement('div');
            imgs.className = 'sbs-card-images';
            const figBefore = document.createElement('figure');
            const imgB = document.createElement('img');
            imgB.src = safePngOrEmpty(item.result.original_input);
            imgB.alt = `${item.face_label} before`;
            const capB = document.createElement('figcaption');
            capB.textContent = 'Before';
            figBefore.append(imgB, capB);

            const figAfter = document.createElement('figure');
            const imgA = document.createElement('img');
            imgA.src = safePngOrEmpty(item.result.result);
            imgA.alt = `${item.face_label} restored`;
            const capA = document.createElement('figcaption');
            capA.textContent = 'Restored';
            figAfter.append(imgA, capA);
            imgs.append(figBefore, figAfter);

            const metaP = document.createElement('p');
            metaP.className = 'sbs-card-meta';
            const tier = item.operating_tier || item.result.metadata?.operating_condition?.tier || 'optimal';
            const route = item.alignment_route || item.result.metadata?.r1_ffhq_alignment?.route || 'direct';
            const bv = item.before_blur_variance ?? item.result.metadata?.output_diagnostics?.before?.blur_variance;
            const bvText = Number.isFinite(bv) ? `${bv.toFixed(1)} px²` : '—';
            const filterTag = item.prep_preset
                ? `Filter: ${item.prep_preset === 'auto' ? 'Auto' : (item.prep_preset_label || currentPrepPresetLabel(item.prep_preset))}${item.prep_preset !== 'auto' && item.prep_preset !== 'none' && Number.isFinite(Number(item.prep_strength)) ? ` (${Number(item.prep_strength).toFixed(1)})` : ''} · `
                : '';
            metaP.textContent = `${filterTag}Condition: ${tier} · Align: ${route} · Sharpness: ${bvText}`;

            const focusBtn = document.createElement('button');
            focusBtn.type = 'button';
            focusBtn.className = 'tool-btn';
            focusBtn.textContent = item.item_id === selectedLiveItemId ? 'Viewing' : 'Inspect Full View';
            focusBtn.disabled = item.item_id === selectedLiveItemId;
            focusBtn.addEventListener('click', () => selectLiveQueueItem(item.item_id));

            card.append(head, imgs, metaP, focusBtn);
            box.append(card);
        }
    };

    const renderLiveQueueResultUI = () => {
        if (!liveQueue) return;
        const snap = liveQueue.snapshot;
        const toolbar = byId('result-queue-toolbar');
        const tabs = byId('result-queue-tabs');
        const jumpSelect = byId('result-queue-select');
        const multiZip = byId('brush-result-multi-bundle');
        if (!toolbar || !tabs) return;
        const hasQueueRun = Boolean(snap.runId && snap.items.length > 0);
        toolbar.classList.toggle('hidden', !hasQueueRun);
        if (!hasQueueRun) {
            tabs.replaceChildren();
            if (jumpSelect) jumpSelect.replaceChildren();
            if (multiZip) {
                multiZip.classList.add('hidden');
                multiZip.removeAttribute('href');
            }
            renderSideBySideComparison(snap);
            return;
        }

        const itemTier = it => it.operating_tier || it.result?.metadata?.operating_condition?.tier || it.precheck_pill?.tier || 'optimal';
        const filteredItems = snap.items.filter(it => {
            if (liveQueueFilter === 'optimal') return itemTier(it) === 'optimal';
            if (liveQueueFilter === 'warnings') return itemTier(it) !== 'optimal';
            return true;
        });

        for (const [id, key] of [
            ['result-filter-all', 'all'],
            ['result-filter-optimal', 'optimal'],
            ['result-filter-warnings', 'warnings'],
        ]) {
            const pillBtn = byId(id);
            if (!pillBtn) continue;
            const active = liveQueueFilter === key;
            pillBtn.classList.toggle('is-active', active);
            pillBtn.setAttribute('aria-pressed', String(active));
        }

        if (jumpSelect) {
            jumpSelect.replaceChildren();
            const totalItems = snap.items.length;
            snap.items.forEach((it, idx) => {
                const opt = document.createElement('option');
                opt.value = it.item_id;
                const bestSuffix = it.is_best_frame ? ' [BEST]' : '';
                const stSuffix = it.status === 'done' ? '' : ` (${it.status})`;
                opt.textContent = `Item ${idx + 1} / ${totalItems} — ${it.face_label || it.item_id}${bestSuffix}${stSuffix}`;
                opt.disabled = it.status !== 'done' || !it.result;
                jumpSelect.append(opt);
            });
            if (selectedLiveItemId) jumpSelect.value = selectedLiveItemId;
        }

        tabs.replaceChildren();
        for (const item of filteredItems) {
            const wrap = document.createElement('div');
            wrap.className = 'queue-tab-wrap';
            if (item.item_id === selectedLiveItemId) wrap.classList.add('is-selected');
            if (item.status === 'cancelled') wrap.classList.add('is-cancelled');

            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'queue-tab-btn';
            btn.setAttribute('role', 'tab');
            btn.dataset.itemId = item.item_id;
            btn.setAttribute('aria-selected', String(item.item_id === selectedLiveItemId));
            const icon = item.status === 'done' ? '✓'
                : item.status === 'running' ? '⏳'
                    : item.status === 'queued' ? 'Queued'
                        : item.status === 'cancelled' ? 'Cancelled'
                            : 'Error';
            const labelSpan = document.createElement('span');
            labelSpan.textContent = `${item.face_label} ${icon}`;
            btn.append(labelSpan);
            if (item.is_best_frame) {
                const badge = document.createElement('span');
                badge.className = 'best-frame-badge';
                badge.textContent = 'Best Frame';
                btn.append(badge);
            }
            btn.disabled = item.status !== 'done' || !item.result;
            btn.addEventListener('click', () => selectLiveQueueItem(item.item_id));
            wrap.append(btn);

            if (item.status === 'queued') {
                const rmBtn = document.createElement('button');
                rmBtn.type = 'button';
                rmBtn.className = 'queue-tab-remove';
                rmBtn.textContent = '×';
                rmBtn.setAttribute('aria-label', `Remove queued ${item.face_label}`);
                rmBtn.addEventListener('click', async () => {
                    try {
                        const resp = await fetch(`${api}/queue/${snap.runId}/items/${item.item_id}`, { method: 'DELETE' });
                        if (!resp || !resp.ok) {
                            const errPayload = await readOptionalErrorJson(resp, 'remove queued item');
                            throw new Error(typeof errPayload.detail === 'string' && errPayload.detail.trim() ? errPayload.detail : 'Could not remove queued item.');
                        }
                        const updated = await readJsonStrict(resp, 'remove queued item');
                        liveQueue.syncFromServer(updated);
                        renderLiveQueueBar();
                        renderLiveQueueResultUI();
                        await fetchCompletedLiveItems(liveQueue.snapshot);
                        renderLiveQueueBar();
                        renderLiveQueueResultUI();
                    } catch (err) {
                        error(err?.message || 'Could not remove queued item.');
                    }
                });
                wrap.append(rmBtn);
            }
            tabs.append(wrap);
        }

        if (multiZip) {
            const validBundleUrl = typeof snap.bundleUrl === 'string' && QUEUE_BUNDLE_URL_RE.test(snap.bundleUrl);
            const showMulti = Boolean(validBundleUrl && snap.completedCount >= 2);
            multiZip.classList.toggle('hidden', !showMulti);
            if (showMulti) {
                multiZip.href = snap.bundleUrl;
                byId('brush-result-downloads')?.classList.remove('hidden');
            } else {
                multiZip.href = '';
                multiZip.removeAttribute('href');
            }
        }
        renderSideBySideComparison(snap);
    };

    const selectLiveQueueItem = itemId => {
        if (!liveQueue) return;
        const item = liveQueue.items.find(it => it.item_id === itemId && it.status === 'done' && it.result);
        if (!item) return;
        selectedLiveItemId = item.item_id;
        const queueOrigFile = dataUrlToPngFile(item.result.original_input, `${item.item_id}-original.png`);
        displayResult(item.result, queueOrigFile);
        renderLiveQueueResultUI();
    };

    const fetchCompletedLiveItems = async snap => {
        if (!liveQueue || !snap?.runId) return;
        const toFetch = snap.items.filter(
            it => it.status === 'done' && it.has_result && !it.result && !fetchingLiveItems.has(it.item_id)
        );
        for (const item of toFetch) {
            fetchingLiveItems.add(item.item_id);
            try {
                const resp = await fetch(`${api}/queue/${snap.runId}/items/${item.item_id}`, { cache: 'no-store' });
                if (!resp.ok) continue;
                const payload = await readJsonStrict(resp, `queue item ${item.item_id}`);
                if (payload.result) {
                    liveQueue.setItemResult(item.item_id, payload.result);
                    const queueOrigFile = dataUrlToPngFile(payload.result.original_input, `${item.item_id}-original.png`);
                    if (!selectedLiveItemId) {
                        selectedLiveItemId = item.item_id;
                        displayResult(payload.result, queueOrigFile);
                        if (activeScreen === 'run') {
                            window.dispatchEvent(new CustomEvent('queue:open-result'));
                        }
                    } else if (selectedLiveItemId === item.item_id) {
                        displayResult(payload.result, queueOrigFile);
                    }
                    renderLiveQueueBar();
                    renderLiveQueueResultUI();
                }
            } catch (err) {
                if (typeof console !== 'undefined' && typeof console.warn === 'function') {
                    console.warn(`Invalid queue item response (${item.item_id}):`, err instanceof Error ? err.message : String(err));
                }
            } finally {
                fetchingLiveItems.delete(item.item_id);
            }
        }
    };

    const pollLiveQueueOnce = async () => {
        if (!liveQueue || !liveQueue.runId || livePollInFlight) return;
        livePollInFlight = true;
        try {
            const resp = await fetch(`${api}/queue/${liveQueue.runId}/status`, { cache: 'no-store' });
            if (!resp.ok) return;
            const serverSnap = await readJsonStrict(resp, 'queue status');
            liveQueue.syncFromServer(serverSnap);
            lastLivePollWarnMsg = '';
            const snap = liveQueue.snapshot;
            renderLiveQueueBar();
            renderLiveQueueResultUI();
            if (activeScreen === 'run') {
                const pct = snap.totalCount > 0
                    ? Math.min(99, Math.round(((snap.completedCount + (snap.activeProgress?.percent || 0) / 100) / snap.totalCount) * 100))
                    : (snap.activeProgress?.percent || 0);
                const activeItem = snap.items.find(it => it.item_id === snap.activeItemId);
                setRestorationProgressUI(
                    pct,
                    `Face ${Math.min(snap.totalCount, snap.completedCount + 1)} of ${Math.max(1, snap.totalCount)} · ${activeItem?.face_label || snap.activeProgress?.label || 'Restoring…'}`,
                    'Single-worker sequential CPU queue'
                );
            }
            await fetchCompletedLiveItems(liveQueue.snapshot);
            if (!liveQueue.active) {
                stopLiveQueuePolling();
                restorationLoading(false, { completed: liveQueue.snapshot.completedCount > 0 });
                renderLiveQueueBar();
                renderLiveQueueResultUI();
                renderStagedBasket();
                update();
                const finalSnap = liveQueue.snapshot;
                if (finalSnap.completedCount > 0) {
                    progress(`Queue finished (${finalSnap.completedCount} completed).`);
                    if (!selectedLiveItemId) {
                        const firstDone = finalSnap.items.find(it => it.status === 'done' && it.result);
                        if (firstDone) selectLiveQueueItem(firstDone.item_id);
                    }
                    if (activeScreen === 'run') {
                        window.dispatchEvent(new CustomEvent('queue:open-result'));
                    }
                } else if (finalSnap.errorCount > 0) {
                    const errItem = finalSnap.items.find(it => it.status === 'error');
                    error(errItem?.error || 'Queued restoration failed.');
                }
            }
        } catch (err) {
            const msg = err instanceof Error ? err.message : String(err || 'Queue status poll failed');
            if (msg !== lastLivePollWarnMsg) {
                lastLivePollWarnMsg = msg;
                if (typeof console !== 'undefined' && typeof console.warn === 'function') {
                    console.warn('Live queue status poll failed:', msg);
                }
            }
        } finally {
            livePollInFlight = false;
        }
    };

    const startLiveQueuePolling = () => {
        stopLiveQueuePolling();
        lastLivePollWarnMsg = '';
        if (typeof setInterval === 'function') {
            livePollTimer = setInterval(pollLiveQueueOnce, 350);
        }
        pollLiveQueueOnce();
    };

    const startLiveQueueWithStaged = async (stagedEntries, variants, { appendRunId = null, clearBasket = false, hideVideo = false } = {}) => {
        if (!liveQueue || !available || !Array.isArray(stagedEntries) || stagedEntries.length === 0) return;
        error('');
        try {
            const resp = await enqueueToBackend(stagedEntries, { runId: appendRunId, variants });
            if (clearBasket) {
                liveQueue.clearStaged();
                basketBatchActive = false;
            }
            if (hideVideo || clearBasket) {
                videoVisibility(false);
            }
            if (!appendRunId) {
                selectedLiveItemId = null;
                compareSideBySideOpen = false;
                clearResults();
            }
            liveQueue.syncFromServer(resp);
            renderStagedBasket();
            renderLiveQueueBar();
            renderLiveQueueResultUI();
            const totalJobs = Number(resp?.total_count) || (stagedEntries.length * Math.max(1, (variants || []).length));
            if (!appendRunId) {
                restorationLoading(true, {
                    stage: `Queued ${totalJobs} ${totalJobs === 1 ? 'output' : 'outputs'} (sequential CPU)…`,
                    total: totalJobs,
                });
            }
            startLiveQueuePolling();
            update();
        } catch (problem) {
            error(problem?.message || 'Could not start queued restoration.');
        }
    };

    const startLiveQueueFromBasket = async () => {
        if (!liveQueue || !available || liveQueue.staged.length === 0) return;
        const stagedCopy = liveQueue.staged;
        const appendRunId = liveQueue.active ? liveQueue.runId : null;
        await startLiveQueueWithStaged(stagedCopy, effectivePrepVariants(), {
            appendRunId,
            clearBasket: true,
            hideVideo: true,
        });
        byId('brush-run').textContent = 'Restore selected input';
    };

    async function stageVideoCrops(crops, options = {}) {
        if (!liveQueue || !options.isCurrent?.() || !options.token || !Array.isArray(crops) || !crops.length) {
            return { ok: false, error: 'Unable to stage the selected video face.' };
        }
        error('');
        const stagedNow = [];
        try {
            for (const crop of crops) {
                const resp = await stageCropOnServer(crop.file, {
                    sourceType: 'video_frame',
                    captureId: crop.captureId,
                    token: options.token,
                    frameIndex: crop.frameIndex,
                    timestampSec: crop.timestampSec,
                    faceNumber: crop.faceNumber,
                    bbox: crop.bbox,
                    landmarks5pt: crop.landmarks_5pt,
                });
                if (!options.isCurrent?.()) return { ok: false };
                stagedNow.push(resp);
            }
            if (liveQueue.active && liveQueue.runId) {
                const updated = await enqueueToBackend(stagedNow, { runId: liveQueue.runId });
                liveQueue.syncFromServer(updated);
                renderLiveQueueBar();
                renderLiveQueueResultUI();
                startLiveQueuePolling();
                return { ok: true, enqueuedLive: true, basketCount: liveQueue.staged.length };
            }
            for (const rec of stagedNow) {
                liveQueue.stage(rec);
            }
            renderStagedBasket();
            update();
            return { ok: true, enqueuedLive: false, basketCount: liveQueue.staged.length };
        } catch (problem) {
            error(problem?.message || 'Could not stage the selected face.');
            return { ok: false, error: problem?.message || 'Could not stage the selected face.' };
        }
    }

    async function stageCurrentPictureCrop() {
        if (!liveQueue || busy || !sourceFile || !pictureImage || captureId) return false;
        error('');
        const selectVal = byId('picture-face')?.value;
        const idx = Number(selectVal);
        const isDetected = selectVal !== 'manual' && Number.isInteger(idx) && idx >= 0 && idx < pictureCrops.length;
        const bbox = isDetected && Array.isArray(pictureBoxes[idx])
            ? pictureBoxes[idx]
            : (Array.isArray(pictureCrop) ? pictureCrop : [0, 0, pictureImage.naturalWidth, pictureImage.naturalHeight]);
        const landmarks5pt = isDetected && Array.isArray(pictureLandmarks[idx]) ? pictureLandmarks[idx] : null;
        const faceNumber = isDetected ? idx + 1 : 1;
        const faceLabel = selectVal === 'manual'
            ? 'Picture • Manual crop'
            : (isDetected ? `Picture • Face ${idx + 1}` : 'Picture • Full');
        try {
            const rec = await stageCropOnServer(sourceFile, {
                sourceType: 'picture',
                pictureCrop: Array.isArray(pictureCrop) ? pictureCrop : null,
                bbox,
                landmarks5pt,
                faceNumber,
                faceLabel,
            });
            if (liveQueue.active && liveQueue.runId) {
                const updated = await enqueueToBackend([rec], { runId: liveQueue.runId });
                liveQueue.syncFromServer(updated);
                renderLiveQueueBar();
                renderLiveQueueResultUI();
                startLiveQueuePolling();
                progress(`Added ${rec.face_label} directly to the running queue.`);
            } else {
                liveQueue.stage(rec);
                renderStagedBasket();
                progress(`Added ${rec.face_label} to Selected Faces Basket (${liveQueue.staged.length} total).`);
            }
            update();
            return true;
        } catch (problem) {
            error(problem?.message || 'Could not add this picture crop to the queue.');
            return false;
        }
    }

    if (byId('picture-add-queue')) {
        byId('picture-add-queue').addEventListener('click', stageCurrentPictureCrop);
    }

    async function stageBatchPhotoFiles(fileList) {
        if (!liveQueue || busy) return { ok: false, stagedCount: 0, errors: [] };
        const rawFiles = Array.from(fileList || []).filter(Boolean);
        if (!rawFiles.length) return { ok: false, stagedCount: 0, errors: [] };
        error('');
        const validFiles = [];
        const skipped = [];
        for (const f of rawFiles) {
            const typeOk = ['image/png', 'image/jpeg'].includes(f.type) || /\.(png|jpe?g)$/i.test(f.name || '');
            if (!typeOk || f.size === 0 || f.size > 10 * 1024 ** 2) {
                skipped.push(`${f.name || 'photo'} (must be PNG/JPEG under 10 MB)`);
                continue;
            }
            validFiles.push(f);
        }
        if (!validFiles.length) {
            const msg = skipped.length ? `Skipped invalid photo(s): ${skipped.join('; ')}` : 'Choose PNG or JPEG photos smaller than 10 MB.';
            error(msg);
            return { ok: false, stagedCount: 0, errors: skipped };
        }
        const token = begin();
        progress(`Scanning ${validFiles.length} ${validFiles.length === 1 ? 'photo' : 'photos'} for faces…`);
        try {
            const data = new FormData();
            for (const f of validFiles) data.append('files', f, f.name || 'photo.png');
            const subjectGroup = currentSubjectGroup();
            if (subjectGroup) data.append('subject_group', subjectGroup);
            const resp = await post('/queue/stage-batch', data);
            const staged = Array.isArray(resp.staged) ? resp.staged : [];
            const serverErrors = Array.isArray(resp.errors)
                ? resp.errors.map(e => `${e.filename || 'photo'}: ${e.error || 'failed'}`)
                : [];
            const allErrors = [...skipped, ...serverErrors];

            if (staged.length > 0) {
                if (liveQueue.active && liveQueue.runId) {
                    const updated = await enqueueToBackend(staged, { runId: liveQueue.runId });
                    liveQueue.syncFromServer(updated);
                    renderLiveQueueBar();
                    renderLiveQueueResultUI();
                    startLiveQueuePolling();
                    progress(`Added ${staged.length} ${staged.length === 1 ? 'face' : 'faces'} from ${validFiles.length} ${validFiles.length === 1 ? 'photo' : 'photos'} directly to the running queue.`);
                } else {
                    for (const rec of staged) liveQueue.stage(rec);
                    renderStagedBasket();
                    progress(`Staged ${staged.length} ${staged.length === 1 ? 'face' : 'faces'} from ${validFiles.length} ${validFiles.length === 1 ? 'photo' : 'photos'} (${liveQueue.staged.length} in basket).`);
                }
            }
            if (allErrors.length) {
                error(`Some photos could not be staged: ${allErrors.join('; ')}`);
            } else if (!staged.length) {
                error('No usable faces could be staged from the selected photos.');
            }
            update();
            return { ok: staged.length > 0, stagedCount: staged.length, errors: allErrors };
        } catch (problem) {
            error(problem?.message || 'Could not batch-stage the selected photos.');
            return { ok: false, stagedCount: 0, errors: [problem?.message || 'Batch staging failed.'] };
        } finally {
            const batchInput = byId('picture-batch-files');
            if (batchInput) batchInput.value = '';
            finish(token);
        }
    }

    if (byId('picture-batch-add') && byId('picture-batch-files')) {
        byId('picture-batch-add').addEventListener('click', () => {
            if (busy || !liveQueue) return;
            byId('picture-batch-files').click();
        });
        byId('picture-batch-files').addEventListener('change', event => {
            const picked = event?.target?.files || byId('picture-batch-files').files;
            if (picked && picked.length) stageBatchPhotoFiles(picked);
        });
    }
    if (byId('basket-clear')) {
        byId('basket-clear').addEventListener('click', () => {
            if (!liveQueue) return;
            liveQueue.clearStaged();
            exitBasketBatch();
            renderStagedBasket();
            update();
        });
    }
    if (byId('basket-continue')) {
        byId('basket-continue').addEventListener('click', async () => {
            if (!liveQueue || !liveQueue.staged.length) return;
            if (liveQueue.active) {
                await startLiveQueueFromBasket();
                return;
            }
            clearVideoBatch();
            step2PreviewIdx = 0;
            basketBatchActive = true;
            syncBasketGallery();
            byId('brush-restoration').value = 'auto';
            byId('brush-restoration').dispatchEvent(new Event('change', { bubbles: true }));
            videoVisibility(true);
            progress('Choose one or more preparation filters for the staged faces.');
            update();
            window.dispatchEvent(new CustomEvent('queue:open-options'));
        });
    }
    if (byId('live-queue-add-more')) {
        byId('live-queue-add-more').addEventListener('click', () => {
            window.dispatchEvent(new CustomEvent('queue:open-inspect'));
        });
    }
    if (byId('result-add-more-face')) {
        byId('result-add-more-face').addEventListener('click', () => {
            window.dispatchEvent(new CustomEvent('queue:open-inspect'));
        });
    }
    if (byId('live-queue-view-results')) {
        byId('live-queue-view-results').addEventListener('click', () => {
            if (!liveQueue) return;
            const firstDone = liveQueue.items.find(it => it.item_id === selectedLiveItemId && it.result)
                || liveQueue.items.find(it => it.status === 'done' && it.result);
            if (firstDone) selectLiveQueueItem(firstDone.item_id);
            window.dispatchEvent(new CustomEvent('queue:open-result'));
        });
    }
    if (byId('live-queue-cancel-pending')) {
        byId('live-queue-cancel-pending').addEventListener('click', async () => {
            if (!liveQueue || !liveQueue.runId) return;
            try {
                const resp = await fetch(`${api}/queue/${liveQueue.runId}/cancel-pending`, { method: 'POST' });
                if (!resp || !resp.ok) {
                    const errPayload = await readOptionalErrorJson(resp, 'cancel queued items');
                    throw new Error(typeof errPayload.detail === 'string' && errPayload.detail.trim() ? errPayload.detail : 'Could not cancel queued items.');
                }
                const updated = await readJsonStrict(resp, 'cancel queued items');
                liveQueue.syncFromServer(updated);
                renderLiveQueueBar();
                renderLiveQueueResultUI();
                await fetchCompletedLiveItems(liveQueue.snapshot);
                renderLiveQueueBar();
                renderLiveQueueResultUI();
                progress('Cancelled queued items. Active job and completed results are preserved.');
            } catch (err) {
                error(err?.message || 'Could not cancel queued items.');
            }
        });
    }
    if (byId('basket-toggle-collapse')) {
        byId('basket-toggle-collapse').addEventListener('click', () => {
            basketCollapsed = !basketCollapsed;
            renderStagedBasket();
        });
    }
    if (byId('live-queue-toggle-drawer')) {
        byId('live-queue-toggle-drawer').addEventListener('click', () => {
            liveQueueDrawerOpen = !liveQueueDrawerOpen;
            renderLiveQueueBar();
        });
    }
    if (byId('result-queue-select')) {
        byId('result-queue-select').addEventListener('change', event => {
            const targetId = event?.target?.value;
            if (targetId) selectLiveQueueItem(targetId);
        });
    }
    for (const [btnId, filterKey] of [
        ['result-filter-all', 'all'],
        ['result-filter-optimal', 'optimal'],
        ['result-filter-warnings', 'warnings'],
    ]) {
        if (byId(btnId)) {
            byId(btnId).addEventListener('click', () => {
                liveQueueFilter = filterKey;
                renderLiveQueueResultUI();
            });
        }
    }
    if (byId('result-tabs-prev')) {
        byId('result-tabs-prev').addEventListener('click', () => {
            const el = byId('result-queue-tabs');
            if (el && typeof el.scrollBy === 'function') el.scrollBy({ left: -240, behavior: 'smooth' });
        });
    }
    if (byId('result-tabs-next')) {
        byId('result-tabs-next').addEventListener('click', () => {
            const el = byId('result-queue-tabs');
            if (el && typeof el.scrollBy === 'function') el.scrollBy({ left: 240, behavior: 'smooth' });
        });
    }
    if (byId('toggle-missing-features')) {
        byId('toggle-missing-features').addEventListener('change', () => {
            renderMissingFeaturesOverlay(lastMissingFeatures);
        });
    }
    if (byId('result-compare-toggle')) {
        byId('result-compare-toggle').addEventListener('click', () => {
            compareSideBySideOpen = !compareSideBySideOpen;
            if (liveQueue) renderSideBySideComparison(liveQueue.snapshot);
        });
    }

    function confirmPreparation() {
        if (busy || !previewId || !masks || !manual() || off()) return false;
        confirmedPreviewId = previewId;
        update();
        return true;
    }
    window.restorationInput = {
        use: usePicture,
        useVideo,
        clearVideoBatch,
        confirmPreparation,
        stageVideoCrops,
        stageCurrentPictureCrop,
        stageBatchPhotoFiles,
        exitBasketBatch,
        get liveQueue() { return liveQueue; },
        get liveQueueActive() { return Boolean(liveQueue && liveQueue.active); },
        get hasQueueRun() { return Boolean(liveQueue && liveQueue.runId && liveQueue.items.length > 0); },
        get basketBatchActive() { return Boolean(basketBatchActive); },
        get hasBasketItems() { return Boolean(liveQueue && liveQueue.staged.length > 0); },
        get video() { return Boolean(videoBatch); },
        get busy() { return busy; },
    };
    window.appendResultMetrics = appendResultMetrics;
    window.getLastReferenceFile = () => lastReferenceFile;
    byId('brush-file').addEventListener('change', () => usePicture(byId('brush-file').files[0]));
    byId('brush-preview').addEventListener('click', async () => {
        if (busy || !planes || !sourceFile || !manual()) return;
        const radius = byId('brush-radius').value;
        if (radius.trim() === '' || !Number.isFinite(Number(radius)) || Number(radius) < 0 || Number(radius) > 12 || Number(radius) * 2 % 1 !== 0) { error('Choose a blur radius from 0 to 12 in steps of 0.5.'); return; }
        invalidate(); error(''); const token = begin(), version = revision;
        const file = sourceFile, nativeWidth = width, nativeHeight = height;
        const savedPlanes = { protect: planes.protect.slice(), apply: planes.apply.slice() };
        progress('Preparing a preview from your original picture.');
        try {
            const savedMasks = { protect: await grayPNG(savedPlanes.protect, nativeWidth, nativeHeight), apply: await grayPNG(savedPlanes.apply, nativeWidth, nativeHeight) };
            if (!current(token, version)) return;
            const data = pictureForm(maskedForm(file, savedMasks, radius));
            const result = await post('/preview', data);
            if (!current(token, version)) return;
            if (!/^[a-f0-9]{64}$/.test(result.preview_id) || result.neural_calls !== 0 || result.metadata?.every_protected_native_RGB_exact !== true || result.metadata?.every_outside_Apply_native_RGB_exact !== true) throw new Error('The app could not verify that protected areas stayed unchanged. Use Bypass instead.');
            const original = validPNG(result.original), overlay = validPNG(result.protection_overlay), prepared = validPNG(result.prepared_input);
            previewId = result.preview_id; masks = savedMasks;
            byId('brush-original').src = original; byId('brush-overlay').src = overlay; byId('brush-derived').src = prepared;
            let explanation;
            const matching = result.metadata.algorithm.blur_matching;
            if (matching?.status === 'insufficient_edges') {
                explanation = 'Auto found too few reliable edges to estimate blur. No blur was added. Turn off Auto to set a strength manually.';
            } else if (matching) {
                const target = matching.target_radius_at256;
                const added = matching.maximum_added_radius_at256;
                explanation = result.metadata.no_effect ? `Auto estimated a ${target} px target. No visible blur was added.`
                    : `Auto estimated a ${target} px target and added up to ${added} px to sharper areas.`;
            } else if (result.metadata.no_effect) {
                if (Number(radius) === 0) explanation = 'Blur strength is 0, so the picture did not change. Increase the strength to add blur.';
                else if (result.metadata.resolved_Apply_native_pixels === 0 && !savedPlanes.protect.some(Boolean)) explanation = 'Paint green to blur the surroundings, or blue to blur a specific area.';
                else if (result.metadata.effective_Apply_native_pixels === 0) explanation = 'Green protects the entire blur area. Erase some green to allow blur.';
                else explanation = 'The selected pixels did not visibly change. Try a higher blur strength.';
            } else {
                const area = result.metadata.Apply_selection_mode === 'automatic_surroundings' ? 'Surrounding blur' : 'Painted blur';
                explanation = `${area} at ${radius} px. ${result.metadata.changed_native_pixels.toLocaleString()} pixels changed.`;
            }
            byId('brush-preservation').textContent = `${explanation} Protected areas stay unchanged during preparation; restoration can still change facial appearance.`;
            byId('brush-preview-section').classList.remove('hidden');
            progress('Review the preview. Select Continue to use it.');
        } catch (problem) { if (current(token, version)) { invalidate(); error(problem.message); progress('Could not prepare the picture. Review the selected areas or choose Bypass.'); } }
        finally { finish(token); }
    });
    async function restoreRequest(data, headers) {
        const result = await post('/restore', data, headers);
        const metadata = result.metadata;
        if (!metadata || ![0, 1].includes(metadata.neural_forward_returns) || metadata.neural_forward_attempts !== metadata.neural_forward_returns || metadata.selection !== 'preconditioned_v34_codeformer') throw new Error('The app could not verify the result. Check the service before trying again.');
        const previewUrls = [result.original_input, result.prepared_input, result.result];
        if (result.full_background_result) previewUrls.push(result.full_background_result);
        await Promise.all(previewUrls.map(async url => {
            const image = new Image(); image.src = validPNG(url); await image.decode();
            if (image.naturalWidth !== 256 || image.naturalHeight !== 256) throw new Error('The service returned an invalid result size.');
        }));
        const fullImage = result.scanline_cleaned_full_image || result.smoothed_full_picture || result.smoothed_full_frame;
        if (fullImage) {
            const image = new Image();
            image.src = validPNG(fullImage);
            await image.decode();
            const [width, height] = (metadata.scanline_cleanup || metadata.picture_pixelation || metadata.frame_pixelation).native_size;
            if (image.naturalWidth !== width || image.naturalHeight !== height) throw new Error('The full image has an invalid size.');
        }
        if (data.get('include_bundle') === 'true') validZIP(result.bundle);
        return result;
    }
    function displayResult(result, originalFile) {
        const metadata = result.metadata;
        currentRestoredResult = result.result || null;
        currentFullBgResult = result.full_background_result || null;
        showFullBackground = Boolean(currentFullBgResult);
        byId('brush-result-input').src = result.original_input;
        byId('brush-result-prepared').src = result.prepared_input;
        byId('brush-download-input').href = result.original_input;
        byId('brush-download-prepared').href = result.prepared_input;
        applyRestoredBackgroundView();
        const prepared = byId('brush-prepared-details');
        prepared.open = false;
        prepared.classList.add('hidden');
        const preparedHeading = byId('brush-prepared-heading');
        if (preparedHeading) {
            preparedHeading.textContent = !metadata.restoration_applied
                ? 'Input (Auto off)'
                : (metadata.automatic_preparation?.route === 'direct' ? 'Direct input' : 'Auto output');
        }
        byId('brush-output-heading').textContent = metadata.restoration_applied ? 'Restored' : 'Restored (resized original)';
        byId('brush-result-downloads').classList.toggle('hidden', !result.bundle);
        if (result.bundle) byId('brush-result-bundle').href = result.bundle;
        const fullPictureDownload = byId('brush-download-full-picture');
        const fullPicture = result.scanline_cleaned_full_image || result.smoothed_full_picture || result._videoFullFrame;
        byId('brush-full-picture-result').classList.toggle('hidden', !fullPicture);
        if (fullPicture) {
            const scanlines = Boolean(result.scanline_cleaned_full_image || result._videoFullFrameScanlines);
            const isVideoFrame = Boolean(result._videoFullFrame);
            fullPictureDownload.href = fullPicture;
            fullPictureDownload.download = scanlines
                ? (isVideoFrame ? 'scanline-cleaned-frame.png' : 'scanline-cleaned-picture.png')
                : (isVideoFrame ? 'frozen-frame-smoothed.png' : 'full-image-smoothed.png');
            fullPictureDownload.textContent = scanlines
                ? (isVideoFrame ? 'Download scanline-cleaned frame (PNG)' : 'Download scanline-cleaned picture (PNG)')
                : (isVideoFrame ? 'Download smoothed full frame (PNG)' : 'Download smoothed full picture (PNG)');
            byId('brush-full-picture-note').textContent = scanlines
                ? (String(metadata?.scanline_cleanup?.policy || '').startsWith('vertical-streak')
                    ? 'Original framing with vertical streaks reduced.'
                    : 'Original framing with repeating horizontal lines reduced.')
                : 'Original framing with Gaussian smoothing in the regions Auto flagged.';
        }
        else fullPictureDownload.removeAttribute('href');
        const postSrContainer = byId('brush-post-sr-result');
        const postSrDownload = byId('brush-download-post-sr');
        const postSrNote = byId('brush-post-sr-note');
        const postSrUrl = result.post_sr_result;
        const postSrMeta = metadata?.post_sr;
        if (postSrContainer && postSrDownload) {
            const hasPostSr = typeof postSrUrl === 'string' && postSrUrl.startsWith('data:image/png;base64,');
            postSrContainer.classList.toggle('hidden', !hasPostSr && !postSrMeta?.enabled);
            if (hasPostSr) {
                const scaleVal = postSrMeta?.scale === 2 ? 2 : 4;
                postSrDownload.href = postSrUrl;
                postSrDownload.download = `restored-display-${scaleVal}x.png`;
                postSrDownload.classList.remove('hidden');
                if (postSrNote) {
                    postSrNote.textContent = postSrMeta?.note
                        || 'Visual display only. Biometric metrics and review records apply to the native 256×256 restoration.';
                }
            } else {
                postSrDownload.removeAttribute('href');
                postSrDownload.classList.add('hidden');
                if (postSrNote && postSrMeta?.enabled && postSrMeta?.reason === 'clean_noop_bypass') {
                    postSrNote.textContent = 'Display upscale bypassed for clean input (no-op). Biometric metrics apply to the native 256×256 image.';
                }
            }
        }
        byId('brush-results').classList.remove('hidden');
        byId('brush-standby').classList.add('hidden');
        renderInputAdvisories(metadata.input_advisories);
        renderMissingFeaturesOverlay(metadata.operating_condition?.missing_features || []);
        const seconds = Number.isFinite(metadata.seconds) ? `${metadata.seconds.toFixed(1)} seconds. ` : '';
        const summary = `${seconds}${preparationSummary(metadata)}`;
        const summaryPrefix = (metadata.picture_crop || metadata.capture_crop) ? 'Before and After show the selected face crop. ' : '';
        byId('brush-result-summary').textContent = `${summaryPrefix}${summary}`;
        byId('brush-result-summary').classList.remove('hidden');
        progress('Result ready to review.');
        const pictureMetrics = byId('picture-result-metrics');
        pictureMetrics.replaceChildren();
        appendResultMetrics(pictureMetrics, 'Picture metrics', result);
        const resultSelector = byId('result-video-face-selector');
        if (resultSelector) {
            const completedItems = videoBatch ? videoBatch.items.filter(item => item.result) : [];
            if (completedItems.length > 1) {
                const existingIds = [...resultSelector.children].map(btn => btn.dataset?.faceId);
                const nextIds = completedItems.map(item => String(item.id));
                const matches = existingIds.length === nextIds.length && existingIds.every((id, i) => id === nextIds[i]);
                if (!matches) {
                    resultSelector.replaceChildren();
                    for (const item of completedItems) {
                        const button = document.createElement('button');
                        button.type = 'button';
                        button.className = 'tool-btn';
                        button.textContent = `Face ${item.faceNumber}`;
                        button.dataset.faceId = String(item.id);
                        button.setAttribute('aria-pressed', String(item.id === selectedVideoId));
                        button.addEventListener('click', () => selectVideoFace(item.id));
                        resultSelector.append(button);
                    }
                } else {
                    for (const button of resultSelector.children) {
                        button.setAttribute('aria-pressed', String(button.dataset?.faceId === String(selectedVideoId)));
                    }
                }
                resultSelector.classList.remove('hidden');
            } else {
                resultSelector.replaceChildren();
                resultSelector.classList.add('hidden');
            }
        }
        const eventFile = typeof File !== 'undefined' && originalFile instanceof File
            ? originalFile
            : (typeof Blob !== 'undefined' && typeof File !== 'undefined' && originalFile instanceof Blob
                ? new File([originalFile], 'captured-face.png', { type: originalFile.type || 'image/png' })
                : originalFile);
        window.dispatchEvent(new CustomEvent('restoration:completed', { detail: { result, originalFile: eventFile } }));
    }
    const toggleFullBgBtn = byId('brush-toggle-full-bg');
    if (toggleFullBgBtn) {
        toggleFullBgBtn.addEventListener('click', () => {
            if (!currentFullBgResult) return;
            showFullBackground = !showFullBackground;
            applyRestoredBackgroundView();
        });
    }
    byId('brush-form').addEventListener('submit', async event => {
        event.preventDefault();
        if (basketBatchActive && liveQueue && liveQueue.staged.length > 0) { await startLiveQueueFromBasket(); return; }
        if (videoBatch) { await restoreVideo(); return; }
        if (busy || !sourceFile || !planes || !available) return;
        const restoration = byId('brush-restoration').value;
        const mode = restoration === 'auto' ? 'automatic' : restoration === 'off' ? 'bypass' : byId('brush-preparation').value;
        if (mode === 'manual' && !preparationConfirmed()) { error('Review the marked areas and select Continue.'); return; }
        const chosenVariants = mode === 'automatic' ? effectivePrepVariants() : [];
        if (mode === 'automatic' && chosenVariants.length >= 2 && liveQueue) {
            error('');
            progress(`Staging input for ${chosenVariants.length} preparation filters…`);
            try {
                const stagedRec = await stageCropOnServer(sourceFile, {
                    sourceType: captureId ? 'video_frame' : 'picture',
                    captureId: captureId || '',
                    token: videoToken || '',
                    pictureCrop: captureId ? null : pictureCrop,
                    faceLabel: sourceFile.name ? sourceFile.name.replace(/\.[^.]+$/, '') : 'Picture',
                });
                await startLiveQueueWithStaged([stagedRec], chosenVariants, { hideVideo: false });
            } catch (problem) {
                error(problem?.message || 'Could not start multi-filter restoration.');
            }
            return;
        }
        const data = pictureForm(mode === 'manual' ? maskedForm(sourceFile, masks, byId('brush-radius').value) : form(sourceFile));
        data.append('restoration', restoration); data.append('preparation_mode', mode);
        data.append('model', byId('brush-model').value);
        if (mode === 'automatic') {
            const singleVar = chosenVariants[0] || { preset: currentPrepPreset(), strength: currentPrepStrength() };
            const preset = singleVar.preset;
            data.append('prep_preset', preset);
            data.append('prep_strength', Number(singleVar.strength).toFixed(1));
            if (prefilterState && preset === 'auto') {
                data.append('apply_periodic_filter', prefilterState.apply ? 'true' : 'false');
                if (prefilterState.apply && prefilterState.token) {
                    data.append('prefilter_token', prefilterState.token);
                }
            }
        }
        if (captureId) data.append('capture_id', captureId);
        const includeBundle = byId('brush-include-bundle').checked;
        data.append('include_bundle', includeBundle ? 'true' : 'false');
        if (byId('brush-enable-post-sr')?.checked) {
            data.append('enable_post_sr', 'true');
            data.append('post_sr_scale', String(byId('brush-post-sr-scale')?.value || '4'));
        }
        if (mode === 'manual') { data.append('preview_id', previewId); data.append('confirmed', 'true'); }
        error(''); clearResults(); const token = begin(), version = revision;
        restorationLoading(true, {
            stage: restoration === 'off' ? 'Resizing original crop (Off mode)…' : 'Decoding input & measuring quality…',
        });
        progress(restoration === 'off' ? 'Keeping your original picture and resizing it.' : 'Restoring your picture.');
        try {
            const result = await restoreRequest(data);
            if (!current(token, version)) return;
            restorationLoading(false, { completed: true });
            displayResult(result, sourceFile);
        } catch (problem) { if (current(token, version)) { restorationLoading(false); clearResults(); error(problem.message); progress('The request stopped. Read the message before trying again.'); } }
        finally { if (token === operation) restorationLoading(false); finish(token); }
    });
    function videoVisibility(active) {
        for (const id of ['video-settings-gallery', 'video-restore-gallery']) byId(id).classList.toggle('hidden', !active);
        for (const id of ['options-preview', 'options-preview-caption', 'restoration-idle', 'picture-restore-note']) {
            byId(id).classList.toggle('hidden', active);
        }
        if (active) {
            byId('options-prefilter-compare')?.classList.add('hidden');
            byId('options-prep-compare')?.classList.add('hidden');
        }
        byId('picture-preparation').classList.add('hidden');
        byId('picture-preparation-details').classList.add('hidden');
        byId('brush-form').classList.toggle('video-batch', active);
    }
    function clearVideoBatch() {
        if (!videoBatch || busy) return;
        resetStep2Prefilter();
        lastReferenceFile = null;
        for (const item of videoBatch.items) URL.revokeObjectURL(item.url);
        videoBatch = videoRunMode = videoToken = selectedVideoId = undefined;
        byId('video-settings-gallery').replaceChildren();
        byId('video-face-selector').replaceChildren();
        byId('video-face-panels').replaceChildren();
        setFrameDownload();
        byId('brush-run').textContent = 'Restore selected input';
        byId('brush-restoration').value = pictureMode;
        byId('brush-restoration').dispatchEvent(new Event('change', { bubbles: true }));
        videoVisibility(false);
        update();
    }
    function setFrameDownload(source, scanlines = false) {
        const link = byId('video-download-smoothed-frame');
        link.parentElement.classList.toggle('hidden', !source);
        if (source) {
            link.href = source;
            link.download = scanlines ? 'scanline-cleaned-frame.png' : 'frozen-frame-smoothed.png';
            link.textContent = scanlines ? 'Download scanline-cleaned frame (PNG)' : 'Download smoothed full frame (PNG)';
        }
        else link.removeAttribute('href');
    }
    function useVideo(crops, options) {
        if (busy || !options.isCurrent() || !options.token || !crops.length || crops.length > window.restorationQueueLimit) return false;
        clearVideoBatch();
        pictureMode = byId('brush-restoration').value;
        error('');
        clearResults();
        videoBatch = window.createRestorationQueue();
        videoToken = options.token;
        step2PreviewIdx = 0;
        videoRunPrepKey = '';
        videoBatch.addMany(crops.map(crop => ({ ...crop, url: URL.createObjectURL(crop.file) })));
        const items = videoBatch.items;
        items.forEach((item, idx) => {
            const previewCard = videoCard(item, false);
            previewCard.classList.add('is-preview-clickable');
            if (idx === 0) previewCard.classList.add('is-preview-target');
            previewCard.setAttribute('tabindex', '0');
            previewCard.setAttribute('title', 'Click to preview preparation filter on this face');
            previewCard.addEventListener('click', () => selectStep2PreviewIndex(idx));
            previewCard.addEventListener('keydown', ev => {
                if (ev.key === 'Enter' || ev.key === ' ') {
                    ev.preventDefault();
                    selectStep2PreviewIndex(idx);
                }
            });
            byId('video-settings-gallery').append(previewCard);
            byId('video-face-panels').append(videoCard(item, true));
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'tool-btn';
            button.textContent = `Face ${item.faceNumber}`;
            button.setAttribute('aria-controls', `video-face-${item.id}`);
            button.addEventListener('click', () => selectVideoFace(item.id));
            byId('video-face-selector').append(button);
        });
        selectVideoFace(items[0].id);
        byId('brush-restoration').value = 'auto';
        byId('brush-restoration').dispatchEvent(new Event('change', { bubbles: true }));
        videoVisibility(true);
        syncRunButtonTextForVariants();
        progress('Choose one or more preparation filters for the selected faces.');
        update();
        return true;
    }
    function selectVideoFace(id) {
        selectedVideoId = id;
        const panel = `video-face-${id}`;
        for (const button of byId('video-face-selector').children) {
            button.setAttribute('aria-pressed', String(button.getAttribute('aria-controls') === panel));
        }
        const resultSelector = byId('result-video-face-selector');
        if (resultSelector) {
            for (const button of resultSelector.children) {
                button.setAttribute('aria-pressed', String(button.dataset?.faceId === String(id)));
            }
        }
        for (const card of byId('video-face-panels').children) card.hidden = card.id !== panel;
        const item = videoBatch?.items.find(entry => entry.id === id);
        if (item?.result) displayResult(item.result, item.file);
    }
    function videoImage(src, alt) {
        const image = new Image();
        image.src = src;
        image.alt = alt;
        return image;
    }
    function videoCard(item, showResult) {
        const card = document.createElement('article');
        card.className = 'video-face-card';
        const name = `Face ${item.faceNumber}`;
        const title = document.createElement('h2');
        title.textContent = name;
        const images = document.createElement('div');
        images.className = 'video-face-images';
        card.append(title, images);
        if (!showResult) {
            images.append(videoImage(item.url, `${name} original crop`));
            return card;
        }
        card.id = `video-face-${item.id}`;
        card.setAttribute('aria-label', `${name} comparison`);
        images.classList.add('video-comparison');
        const details = document.createElement('div');
        details.className = 'video-face-details';
        card.append(details);
        showVideoResult(item, card);
        return card;
    }
    function videoComparisonImage(item, stage, source, bundle) {
        const slug = stage.toLowerCase().replace(/\s+/g, '-');
        const id = `video-face-${item.id}-${slug}`;
        const name = `Face ${item.faceNumber}`;
        const figure = document.createElement('figure');
        const image = videoImage(source, `${name} ${stage.toLowerCase()} restoration`);
        image.id = id;
        const caption = document.createElement('figcaption');
        caption.textContent = stage;
        figure.append(image, caption);
        const download = document.createElement('a');
        download.className = 'tool-btn';
        download.href = source;
        download.download = `face-${item.faceNumber}-${slug}.png`;
        download.textContent = 'Download PNG';
        download.setAttribute('aria-label', `Download PNG for ${name} ${stage.toLowerCase()}`);
        const enlarge = document.createElement('button');
        enlarge.type = 'button';
        enlarge.className = 'tool-btn';
        enlarge.dataset.zoom = id;
        enlarge.textContent = 'Enlarge';
        enlarge.setAttribute('aria-label', `Enlarge ${name} ${stage.toLowerCase()}`);
        const actions = document.createElement('div');
        actions.className = 'video-image-actions';
        actions.append(download, enlarge);
        if (bundle) {
            const zip = document.createElement('a');
            zip.className = 'tool-btn';
            zip.href = bundle;
            zip.download = `face-${item.faceNumber}-review-files.zip`;
            zip.textContent = 'Download ZIP';
            actions.append(zip);
        }
        figure.append(actions);
        return figure;
    }
    let referenceComparisonSeq = 0;
    function formatAccuracy(score) {
        if (typeof score?.accuracy === 'string' && score.accuracy) return score.accuracy;
        const m = Number(score?.mae);
        return score?.mae != null && score.mae !== '' && Number.isFinite(m)
            ? `${((1 - m / 255) * 100).toFixed(2)}%`
            : '—';
    }
    function restorationMetrics(caption, diagnostics) {
        const hasPrepared = Boolean(diagnostics?.prepared && typeof diagnostics.prepared === 'object');
        const table = document.createElement('table');
        table.className = 'video-metrics';
        table.createCaption().textContent = caption;
        const header = table.createTHead().insertRow();
        const columns = hasPrepared ? ['Metric', 'Before', 'Prepared', 'After'] : ['Metric', 'Before', 'After'];
        for (const title of columns) {
            const cell = document.createElement('th');
            cell.scope = 'col';
            cell.textContent = title;
            header.append(cell);
        }
        const body = table.createTBody();
        function metric(label, before, prepared, after) {
            const row = body.insertRow();
            const name = document.createElement('th');
            name.scope = 'row';
            name.textContent = label;
            row.append(name);
            const values = hasPrepared ? [before, prepared, after] : [before, after];
            return values.map(cellValue => {
                const cell = row.insertCell();
                cell.textContent = cellValue;
                return cell;
            });
        }
        const value = n => Number.isFinite(n) ? n.toFixed(2) : 'Unavailable';
        const formatNoise = entry => {
            const base = value(entry?.noise_sigma_255);
            if (Number.isFinite(entry?.noise_sigma_native) && Number.isFinite(entry?.noise_sigma_255)
                && Math.abs(entry.noise_sigma_native - entry.noise_sigma_255) >= 0.5) {
                return `${base} (native ${entry.noise_sigma_native.toFixed(2)})`;
            }
            return base;
        };
        const formatAfterSharpness = entry => {
            const base = value(entry?.blur_variance);
            if (Number.isFinite(entry?.face_blur_variance)) {
                return `${base} (face ${entry.face_blur_variance.toFixed(2)})`;
            }
            return base;
        };
        metric(
            'Sharpness (px² variance)',
            value(diagnostics?.before?.blur_variance),
            value(diagnostics?.prepared?.blur_variance),
            formatAfterSharpness(diagnostics?.after)
        );
        metric(
            'Noise estimate (σ, RGB levels)',
            formatNoise(diagnostics?.before),
            value(diagnostics?.prepared?.noise_sigma_255),
            value(diagnostics?.after?.noise_sigma_255)
        );
        const mae = metric('MAE (RGB levels)', '—', '—', '—');
        const psnr = metric('PSNR (dB)', '—', '—', '—');
        const accuracy = metric('Accuracy (%)', '—', '—', '—');
        return {
            table,
            setReference(scores) {
                const columns = hasPrepared
                    ? [[0, scores?.before], [1, scores?.prepared], [2, scores?.after]]
                    : [[0, scores?.before], [1, scores?.after]];
                columns.forEach(([col, score]) => {
                    mae[col].textContent = score?.mae ?? '—';
                    psnr[col].textContent = score?.psnr ?? '—';
                    accuracy[col].textContent = '—';
                });
                accuracy[hasPrepared ? 2 : 1].textContent = formatAccuracy(scores?.after);
            }
        };
    }
    function showVideoResult(item, card = byId(`video-face-${item.id}`), failure = '') {
        const images = card.querySelector('.video-face-images');
        const details = card.querySelector('.video-face-details');
        images.replaceChildren(videoComparisonImage(item, 'Before', item.result?.original_input || item.url));
        details.replaceChildren();
        const status = document.createElement('p');
        status.textContent = failure || (item.status === 'running' ? 'Processing…' : 'Waiting to restore.');
        status.setAttribute('role', 'status');
        details.append(status);
        if (!item.result) return;
        const { result } = item;
        images.append(
            videoComparisonImage(item, 'Auto output', result.prepared_input || result.original_input),
            videoComparisonImage(item, 'Restored', result.full_background_result || result.result, result.bundle)
        );
        status.textContent = result.metadata.automatic_preparation ? preparationSummary(result.metadata)
            : result.metadata.restoration_applied ? 'Original and restored result' : 'Original and resized result';
        appendResultMetrics(details, `Face ${item.faceNumber} metrics`, result);
    }
    function createReferenceFigure({ id, alt, captionText, downloadName, zoomLabel }) {
        const figure = document.createElement('figure');
        const img = document.createElement('img');
        img.id = id;
        img.width = 256;
        img.height = 256;
        img.alt = alt;
        const figcaption = document.createElement('figcaption');
        figcaption.textContent = captionText;
        const actions = document.createElement('div');
        actions.className = 'video-image-actions';
        const download = document.createElement('a');
        download.className = 'tool-btn';
        download.download = downloadName;
        download.textContent = 'Download PNG';
        const enlarge = document.createElement('button');
        enlarge.type = 'button';
        enlarge.className = 'zoom-btn';
        enlarge.dataset.wizardNav = '';
        enlarge.dataset.zoom = id;
        enlarge.setAttribute('data-wizard-nav', '');
        enlarge.setAttribute('data-zoom', id);
        enlarge.setAttribute('aria-label', zoomLabel);
        enlarge.textContent = 'Enlarge';
        actions.append(download, enlarge);
        figure.append(img, figcaption, actions);
        return { figure, img, download };
    }
    function isValidReferenceFile(file) {
        if (!file || typeof file !== 'object') return false;
        if (typeof File !== 'undefined' && file instanceof File) return file.size > 0;
        return typeof file.name === 'string' && file.name.length > 0 && Number.isFinite(file.size) && file.size > 0;
    }
    function appendResultMetrics(container, caption, result, options = {}) {
        const compId = ++referenceComparisonSeq;
        const afterLabel = typeof options?.afterLabel === 'string' && options.afterLabel.trim()
            ? options.afterLabel.trim()
            : 'Restored';
        const afterSlug = afterLabel.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'restored';
        const metrics = restorationMetrics(caption, result.metadata?.output_diagnostics);
        const score = document.createElement('p');
        score.textContent = 'Ground truth unavailable.';
        score.setAttribute('role', 'status');
        const reference = document.createElement('input');
        reference.type = 'file';
        reference.accept = 'image/png,image/jpeg,video/mp4,video/webm,video/quicktime';
        const label = document.createElement('label');
        label.append('Add clean reference', reference);
        const hint = document.createElement('p');
        hint.textContent = 'Upload the full original photo, a cropped face reference, a 256 × 256 padded frame, or a reference video. Scores measure pixel agreement.';

        const comparison = document.createElement('div');
        comparison.className = 'reference-comparison hidden';
        const gallery = document.createElement('div');
        gallery.className = 'visual-gallery reference-before-after';
        gallery.setAttribute('aria-label', `Ground truth and ${afterLabel}`);
        const gtPanel = createReferenceFigure({
            id: `reference-gt-img-${compId}`,
            alt: 'Ground truth reference, aligned',
            captionText: 'Ground truth',
            downloadName: 'ground-truth-256.png',
            zoomLabel: 'Enlarge ground truth image',
        });
        const restoredPanel = createReferenceFigure({
            id: `reference-restored-img-${compId}`,
            alt: `${afterLabel} picture`,
            captionText: afterLabel,
            downloadName: `${afterSlug}-256.png`,
            zoomLabel: `Enlarge ${afterLabel.toLowerCase()} comparison image`,
        });
        gallery.append(gtPanel.figure, restoredPanel.figure);

        const compTable = document.createElement('table');
        compTable.className = 'video-metrics reference-metrics';
        compTable.createCaption().textContent = `Ground truth vs. ${afterLabel}`;
        const compHeadRow = compTable.createTHead().insertRow();
        for (const title of ['Metric', `${afterLabel} vs. Ground truth`]) {
            const cell = document.createElement('th');
            cell.scope = 'col';
            cell.textContent = title;
            compHeadRow.append(cell);
        }
        const compBody = compTable.createTBody();
        const addCompRow = rowLabel => {
            const row = compBody.insertRow();
            const th = document.createElement('th');
            th.scope = 'row';
            th.textContent = rowLabel;
            row.append(th);
            const td = row.insertCell();
            td.textContent = '—';
            return td;
        };
        const compMae = addCompRow('MAE (RGB levels)');
        const compPsnr = addCompRow('PSNR (dB)');
        const compAccuracy = addCompRow('Accuracy (%)');
        comparison.append(gallery, compTable);

        const resetComparison = () => {
            comparison.classList.add('hidden');
            gtPanel.img.removeAttribute('src');
            gtPanel.download.removeAttribute('href');
            restoredPanel.img.removeAttribute('src');
            restoredPanel.download.removeAttribute('href');
            compMae.textContent = '—';
            compPsnr.textContent = '—';
            compAccuracy.textContent = '—';
        };

        let referenceRevision = 0;
        const runReference = async file => {
            const version = ++referenceRevision;
            metrics.setReference();
            resetComparison();
            score.textContent = file ? 'Comparing reference…' : 'Ground truth unavailable.';
            if (!file) return;
            try {
                const scores = await window.scoreVideoReference(file, result);
                if (version === referenceRevision) {
                    metrics.setReference(scores);
                    const gtSrc = scores?.reference_256 || '';
                    if (gtSrc) {
                        gtPanel.img.src = gtSrc;
                        gtPanel.download.href = gtSrc;
                    }
                    const activeRestoredSrc = result.full_background_result || result.result;
                    restoredPanel.img.src = activeRestoredSrc;
                    restoredPanel.download.href = activeRestoredSrc;
                    compMae.textContent = scores?.after?.mae ?? '—';
                    compPsnr.textContent = scores?.after?.psnr ?? '—';
                    compAccuracy.textContent = formatAccuracy(scores?.after);
                    comparison.classList.remove('hidden');
                    score.textContent = 'MAE, PSNR, and Accuracy (%) compare the images with your supplied reference. Padding is excluded.';
                }
            } catch (problem) {
                if (version === referenceRevision) {
                    resetComparison();
                    score.textContent = `Ground truth unavailable. ${problem.message}`;
                }
            }
        };

        reference.addEventListener('change', async () => {
            const file = reference.files[0] || null;
            lastReferenceFile = file;
            await runReference(file);
        });
        container.append(metrics.table, score, label, hint, comparison);
        if (isValidReferenceFile(options?.autoReferenceFile)) {
            runReference(options.autoReferenceFile);
        }
    }
    async function restoreVideo() {
        if (busy || !available || !videoBatch || videoRetryBlocked) return;
        const mode = byId('brush-restoration').value;
        const includeBundle = byId('brush-include-bundle').checked;
        const chosenVariants = mode === 'auto' ? effectivePrepVariants() : [];
        if (mode === 'auto' && chosenVariants.length >= 2 && liveQueue) {
            error('');
            progress(`Staging ${videoBatch.items.length} video ${videoBatch.items.length === 1 ? 'face' : 'faces'} × ${chosenVariants.length} filters…`);
            try {
                const stagedRecs = [];
                for (const item of videoBatch.items) {
                    const rec = await stageCropOnServer(item.file, {
                        sourceType: 'video_frame',
                        captureId: item.captureId,
                        token: videoToken,
                        frameIndex: item.frameIndex,
                        timestampSec: item.timestampSec,
                        faceNumber: item.faceNumber,
                        faceLabel: `Face ${item.faceNumber}`,
                        bbox: item.bbox,
                        landmarks5pt: item.landmarks_5pt,
                    });
                    stagedRecs.push(rec);
                }
                await startLiveQueueWithStaged(stagedRecs, chosenVariants, { hideVideo: true });
            } catch (problem) {
                error(problem?.message || 'Could not start multi-filter video restoration.');
            }
            return;
        }
        const singleVar = chosenVariants[0] || { preset: currentPrepPreset(), strength: currentPrepStrength() };
        const runKey = `${mode}:${singleVar.preset}:${Number(singleVar.strength).toFixed(1)}`;
        if ((videoRunMode && videoRunMode !== mode) || (videoRunPrepKey && videoRunPrepKey !== runKey)) {
            setFrameDownload();
            for (const item of videoBatch.items) {
                videoBatch.review(item.id);
                showVideoResult({ ...item, status: 'pending', result: undefined });
            }
        }
        videoRunMode = mode;
        videoRunPrepKey = runKey;
        for (const item of videoBatch.items) {
            if (item.status === 'completed') continue;
            const data = form(item.file);
            data.append('capture_id', item.captureId);
            data.append('input_review', 'video_capture');
            data.append('restoration', mode);
            data.append('preparation_mode', mode === 'auto' ? 'automatic' : 'bypass');
            data.append('model', byId('brush-model').value);
            if (mode === 'auto') {
                const preset = singleVar.preset;
                data.append('prep_preset', preset);
                data.append('prep_strength', Number(singleVar.strength).toFixed(1));
                if (prefilterState && preset === 'auto') {
                    data.append('apply_periodic_filter', prefilterState.apply ? 'true' : 'false');
                }
            }
            data.append('include_bundle', String(includeBundle));
            if (byId('brush-enable-post-sr')?.checked) {
                data.append('enable_post_sr', 'true');
                data.append('post_sr_scale', String(byId('brush-post-sr-scale')?.value || '4'));
            }
            videoBatch.approve(item.id, data);
            showVideoResult({ ...item, status: 'pending' });
        }
        const token = begin();
        let activeId;
        error('');
        progress('Processing the selected faces one at a time.');
        const pendingTotal = videoBatch.items.filter(i => i.status !== 'completed').length || 1;
        let completedBatchCount = 0;
        restorationLoading(true, { stage: 'Decoding video face crop…', total: pendingTotal });
        try {
            await videoBatch.run(async (request, item) => {
                activeId = item.id;
                updateRestorationBatchProgress(completedBatchCount, pendingTotal);
                showVideoResult(item);
                request.set('include_smoothed_frame', String(!byId('video-download-smoothed-frame').hasAttribute('href')));
                const result = await restoreRequest(request, { 'X-Capture-Token': videoToken });
                completedBatchCount += 1;
                updateRestorationBatchProgress(completedBatchCount, pendingTotal);
                const fullFrame = result.scanline_cleaned_full_image || result.smoothed_full_frame;
                if (fullFrame) {
                    const scanlines = Boolean(result.scanline_cleaned_full_image);
                    setFrameDownload(fullFrame, scanlines);
                    Object.defineProperty(result, '_videoFullFrame', { value: fullFrame, configurable: true });
                    Object.defineProperty(result, '_videoFullFrameScanlines', { value: scanlines, configurable: true });
                    delete result.scanline_cleaned_full_image;
                    delete result.smoothed_full_frame;
                }
                showVideoResult({ ...item, result });
                return result;
            });
            progress('All selected faces are ready to inspect.');
            const completedItem = videoBatch.items.find(i => i.id === selectedVideoId && i.result)
                || videoBatch.items.find(i => i.result);
            if (completedItem) {
                selectedVideoId = completedItem.id;
                selectVideoFace(completedItem.id);
            }
        } catch (problem) {
            videoRetryBlocked = Boolean(problem.restartRequired);
            const failed = videoBatch.items.find(item => item.id === activeId);
            if (failed) showVideoResult(failed, undefined, `Processing stopped. ${problem.message}`);
            error(videoRetryBlocked ? problem.message : 'The queue paused. Select Retry remaining faces to continue.');
        } finally {
            restorationLoading(false);
            byId('brush-run').textContent = videoRetryBlocked ? 'Restart required' : videoBatch.items.some(item => item.status === 'failed') ? 'Retry remaining faces'
                : videoBatch.items.length === 1 ? 'Restore face' : 'Restore faces';
            finish(token);
        }
    }
    const checkService = async () => {
        if (busy) return;
        const token = begin(), version = revision;
        try {
            const response = await fetch(api + '/status');
            if (!response.ok) throw new Error('The restoration service is unavailable. Start the app and try again.');
            const result = await response.json();
            if (!current(token, version)) return;
            available = result.available === true && result.maximum_restore_forwards === 1 && result.maximum_off_forwards === 0 && result.automatic_preparation === false && result.controller?.selection === 'preconditioned_v34_codeformer';
            if (!available) throw new Error('The restoration service is not ready. Restart the app or run installation again.');
            error(''); byId('brush-service-status').textContent = 'SERVICE READY'; byId('brush-status-indicator').classList.add('online');
            progress('Ready. Check your picture before continuing.');
        } catch (problem) {
            if (current(token, version)) { available = false; byId('brush-service-status').textContent = 'SERVICE UNAVAILABLE'; byId('brush-status-indicator').classList.remove('online'); error(problem.message); progress('The app is not ready yet. Select Check service after restarting it.'); }
        } finally { finish(token); }
    };
    byId('brush-refresh').addEventListener('click', checkService);
    byId('brush-model').addEventListener('change', () => { clearResults(); update(); });

    window.dgpUpdaterBridge = {
        endpoints: {
            version: '/app/version',
            check: '/app/update/check',
            install: '/app/update/install',
            status: '/app/update/status',
            events: '/app/update/events',
            cancel: '/app/update/cancel',
        },
        isBusy: () => Boolean(busy || (liveQueue && liveQueue.active)),
        hasActiveInput: () => Boolean(
            sourceFile
            || (videoBatch && Array.isArray(videoBatch.items) && videoBatch.items.length > 0)
            || (Array.isArray(videoBatch) && videoBatch.length > 0)
            || (liveQueue && (liveQueue.staged.length > 0 || liveQueue.items.length > 0))
        ),
    };

    const appMenuContainer = byId('app-menu-container');
    const appMenuButton = byId('app-menu-button');
    const appMenuDropdown = byId('app-menu-dropdown');
    const appCheckUpdate = byId('app-check-update');
    const appUpdateStatus = byId('app-update-status');
    const appUpdatePrompt = byId('app-update-prompt');
    const appUpdatePromptText = byId('app-update-prompt-text');
    const appInstallUpdate = byId('app-install-update');
    let updateBusy = false;

    const setMenuOpen = open => {
        if (!appMenuDropdown || !appMenuButton) return;
        appMenuDropdown.classList.toggle('hidden', !open);
        appMenuButton.setAttribute('aria-expanded', open ? 'true' : 'false');
    };

    const setUpdateStatus = (message, isError = false) => {
        if (!appUpdateStatus) return;
        appUpdateStatus.textContent = message;
        appUpdateStatus.classList.toggle('is-error', Boolean(isError));
        appUpdateStatus.classList.toggle('hidden', !message);
    };

    if (appMenuButton && appMenuDropdown && appCheckUpdate) {
        appMenuButton.addEventListener('click', event => {
            if (window.dgpUpdaterManaged === true) return;
            event.stopPropagation?.();
            const isOpen = !appMenuDropdown.classList.contains('hidden');
            setMenuOpen(!isOpen);
        });

        if (typeof document.addEventListener === 'function') {
            document.addEventListener('click', event => {
                if (window.dgpUpdaterManaged === true) return;
                if (appMenuDropdown.classList.contains('hidden')) return;
                if (appMenuContainer && typeof appMenuContainer.contains === 'function' && appMenuContainer.contains(event.target)) return;
                setMenuOpen(false);
            });
            document.addEventListener('keydown', event => {
                if (window.dgpUpdaterManaged === true) return;
                if (event.key === 'Escape' && !appMenuDropdown.classList.contains('hidden')) {
                    setMenuOpen(false);
                    appMenuButton.focus?.();
                }
            });
        }

        appCheckUpdate.addEventListener('click', async () => {
            if (window.dgpUpdaterManaged === true) return;
            if (updateBusy) return;
            updateBusy = true;
            appCheckUpdate.disabled = true;
            setUpdateStatus('Checking...');
            try {
                const response = await fetch('/app/update/check', { method: 'POST' });
                if (!response || !response.ok) {
                    const errPayload = await readOptionalErrorJson(response, '/app/update/check');
                    throw new Error(errPayload.detail || 'Could not check for updates.');
                }
                const payload = await readJsonStrict(response, '/app/update/check');
                if (payload.status === 'update_available' || payload.update_available === true) {
                    const latest = payload.latest_version || '';
                    setUpdateStatus(`Update available (${latest})`);
                    if (appUpdatePromptText) appUpdatePromptText.textContent = `Update ${latest} available`;
                    if (appUpdatePrompt) appUpdatePrompt.classList.remove('hidden');
                    if (appInstallUpdate) appInstallUpdate.disabled = false;
                } else if (
                    payload.status === 'up_to_date'
                    || payload.update_available === false
                    || (typeof payload.message === 'string' && payload.message.trim())
                ) {
                    setUpdateStatus(payload.message || 'Up to date');
                    if (appUpdatePrompt) appUpdatePrompt.classList.add('hidden');
                } else {
                    throw new Error('Unexpected response from update check.');
                }
            } catch (err) {
                setUpdateStatus(err?.message || 'Update check failed.', true);
            } finally {
                updateBusy = false;
                appCheckUpdate.disabled = false;
            }
        });
    }

    if (appInstallUpdate) {
        appInstallUpdate.addEventListener('click', async () => {
            if (window.dgpUpdaterManaged === true) return;
            if (updateBusy) return;
            updateBusy = true;
            appInstallUpdate.disabled = true;
            if (appUpdatePromptText) appUpdatePromptText.textContent = 'Installing update and restarting...';
            try {
                const response = await fetch('/app/update/install', { method: 'POST' });
                if (!response || !response.ok) {
                    const errPayload = await readOptionalErrorJson(response, '/app/update/install');
                    throw new Error(errPayload.detail || 'Update installation failed.');
                }
                const payload = await readJsonStrict(response, '/app/update/install');
                const targetVersion = typeof payload.target_version === 'string' ? payload.target_version.trim() : '';
                const deadline = Date.now() + 90000;
                const pollVersion = async () => {
                    while (Date.now() < deadline) {
                        try {
                            const versionResp = await fetch('/app/version', { cache: 'no-store' });
                            if (versionResp && versionResp.ok) {
                                const versionData = await readJsonStrict(versionResp, '/app/version');
                                const version = typeof versionData.version === 'string' ? versionData.version.trim() : '';
                                if (version && (!targetVersion || version === targetVersion)) {
                                    if (appUpdatePrompt) appUpdatePrompt.classList.add('hidden');
                                    setUpdateStatus(`Up to date (${version})`);
                                    if (typeof window.location?.reload === 'function') {
                                        window.location.reload();
                                    }
                                    return;
                                }
                            }
                        } catch (err) {
                            const msg = err instanceof Error ? err.message : String(err || '');
                            if (/Invalid JSON|Expected JSON object/i.test(msg) && typeof console !== 'undefined' && typeof console.warn === 'function') {
                                console.warn('Update reconnect received invalid version response:', msg);
                            }
                            // Server may be restarting; keep polling until deadline.
                        }
                        await new Promise(resolve => setTimeout(resolve, 1000));
                    }
                    if (appUpdatePromptText) appUpdatePromptText.textContent = 'Restart pending. Reopen the app if it does not reload.';
                };
                await pollVersion();
            } catch (err) {
                if (appUpdatePromptText) appUpdatePromptText.textContent = err?.message || 'Update failed.';
                appInstallUpdate.disabled = false;
            } finally {
                updateBusy = false;
            }
        });
    }

    update(); checkService();
})();
