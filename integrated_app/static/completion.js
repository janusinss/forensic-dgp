/* Optional R2 completion. V2 restoration remains owned by implementation.js. */
(() => {
    'use strict';
    const byId = id => document.getElementById(id), api = '/face/completion';
    const canvas = byId('completion-editor'), context = canvas.getContext('2d');
    const cursorX = byId('completion-x'), cursorY = byId('completion-y'), cursorLabel = byId('completion-cursor');
    let source, session, sessionInputUrl, imagePixels, bounds, mask = new Uint8Array(256 * 256), undo = [], redo = [];
    let faceRoiMask = new Uint8Array(256 * 256), faceRoiCount = 0, selectedInRoiCount = 0;
    let reviewId, reviewedMask, lastProposalId, serviceAvailable = true, busy = false, revision = 0, operation = 0, drawing = false, previous;
    let overlayPixels, selectedCount = 0, dirty, renderFrame = 0, hoverPoint = null, overlayAlpha = 0.45;
    let currentPrimaryResultUrl = null, currentAltResultUrl = null, currentAltMode = null, showAltResultView = false;
    const warn = (message, err) => { if (typeof console !== 'undefined' && typeof console.warn === 'function') console.warn(message, err); };
    const error = message => { byId('completion-error').textContent = message; byId('completion-error').classList.toggle('hidden', !message); };
    const progress = message => { byId('completion-progress').textContent = message; };
    let completionProgressTimer = null;
    const setCompletionProgressUI = (pct, stageText, detailText) => {
        const clamped = Math.max(0, Math.min(100, Math.round(pct)));
        const bar = byId('completion-progress-bar');
        const stage = byId('completion-progress-stage');
        const pctEl = byId('completion-progress-pct');
        const detail = byId('completion-progress-detail');
        if (bar) {
            bar.value = clamped;
            bar.setAttribute('value', String(clamped));
        }
        if (stage && typeof stageText === 'string') stage.textContent = stageText;
        if (pctEl) pctEl.textContent = `${clamped}%`;
        if (detail && typeof detailText === 'string') detail.textContent = detailText;
    };
    const stopCompletionProgress = () => {
        if (completionProgressTimer !== null && typeof clearInterval === 'function') {
            clearInterval(completionProgressTimer);
            completionProgressTimer = null;
        }
    };
    const setGenerating = (active, { auto = false } = {}) => {
        byId('completion-confirm-preview').classList.toggle('hidden', active);
        byId('completion-loading').classList.toggle('hidden', !active);
        byId('completion-loading').setAttribute('aria-hidden', String(!active));
        const confirmScreen = byId('completion-loading').closest('.work-screen');
        confirmScreen?.classList.toggle('is-loading', active);
        confirmScreen?.querySelector('.review-checks')?.classList.toggle('hidden', Boolean(active && auto));
        stopCompletionProgress();
        if (!active) {
            setCompletionProgressUI(100, 'Covering removal complete', 'Ready to review');
            return;
        }
        const startedAt = Date.now();
        setCompletionProgressUI(8, 'Validating reviewed removal mask…', 'Local offline Completion-R2 · 0.0 s');
        if (typeof setInterval !== 'function') return;
        completionProgressTimer = setInterval(() => {
            const elapsed = Math.max(0, (Date.now() - startedAt) / 1000);
            const pct = Math.min(95, 8 + 87 * (1 - Math.exp(-elapsed / 6.5)));
            const label = pct < 25
                ? 'Aligning face & checking mask coverage…'
                : pct < 72
                    ? 'Running Completion-R2 passes (CPU)…'
                    : 'Multi-band blending & packaging Audit ZIP…';
            setCompletionProgressUI(pct, label, `Local offline Completion-R2 · ${elapsed.toFixed(1)} s`);
        }, 250);
    };
    const pngURL = value => {
        if (typeof value !== 'string' || !value.startsWith('data:image/png;base64,')) throw new Error('The image could not be read. Please try again.');
        return value;
    };
    const zipURL = value => {
        if (typeof value !== 'string' || !value.startsWith('data:application/zip;base64,')) throw new Error('The download could not be created. Please try again.');
        return value;
    };
    const pngBlob = value => {
        const encoded = pngURL(value).split(',')[1], binary = atob(encoded);
        return new Blob([Uint8Array.from(binary, character => character.charCodeAt(0))], { type: 'image/png' });
    };
    const friendlyServiceError = (detail, route) => {
        if (typeof detail !== 'string') return 'The request stopped. Check the image and selected area, then try again.';
        if (route === '/review' && /exact RGB256 image or opaque black-and-white L256 mask|Removal masks must contain only black and white/i.test(detail)) return 'The app could not save the selected area. Clear it, paint it again, and review it.';
        if (/could not be confirmed stopped|do not retry/i.test(detail)) return 'The previous task may still be running. Do not retry. Check the saved request and stop the task before restarting the app.';
        if (/worker needs review|previous restoration worker error/i.test(detail)) return 'The previous task needs review. Check the saved request and restart the app before trying again.';
        const messages = [
            [/Use an exact RGB256 image or opaque black-and-white L256 mask|Removal masks must contain only black and white|mask must be opaque and contain only black and white pixels/i, 'The selected-area image must contain only solid black and white pixels.'],
            [/Use a PNG smaller than 1 MiB/i, 'Choose a PNG smaller than 1 MiB.'],
            [/Cannot read this PNG/i, 'The PNG could not be read. Choose another file.'],
            [/Removal must not include neutral padding/i, 'Keep the selected area inside the photo.'],
            [/Too little visible face remains/i, 'Too much of the face is hidden. Choose a clearer photo with more of the face visible.'],
            [/Confirm the removal area and sufficient visible facial structure/i, 'Confirm the selected area and that enough of the face is visible.'],
            [/The proposal is stale/i, 'The detected area is out of date. Detect or paint the area again.'],
            [/The removal mask or input changed/i, 'The selected area or image changed. Check and confirm it again.'],
            [/not produced in the current app session/i, 'This result is from an earlier session. Restore the photo again or choose Off.'],
            [/Completion review is full/i, 'Too many images are open for review. Restart the app to continue.'],
            [/at least 2\.5 GiB available RAM/i, 'There is not enough memory. Close unused apps and try again.'],
            [/exceeded 120 seconds/i, 'The request took too long and stopped. Your saved files are still available.'],
            [/6 GiB owned-worker memory limit/i, 'The request used too much memory and stopped. Close unused apps and try again.'],
        ];
        for (const [pattern, message] of messages) if (pattern.test(detail)) return message;
        if (/\b(?:R1|R2|V2|provenance|fingerprint|sha256|metadata|artifact|binary|bounds|receipt|review_id|proposal_id|neural)\b/i.test(detail)) {
            return 'The request could not be completed. Please review your image and try again.';
        }
        return detail;
    };
    const post = async (route, data) => {
        let response;
        try { response = await fetch(api + route, { method: 'POST', body: data }); }
        catch {
            throw new Error(route === '/generate'
                ? 'Connection to the local app was lost. The task may still be running. Check the app before generating again.'
                : 'Cannot reach the local app. Keep this page open, start the app, then try again. If you restarted it, restore the picture again first.');
        }
        let answer;
        try { answer = await response.json(); }
        catch { throw new Error('The request returned an invalid response. Your saved files are still available. Please try again.'); }
        if (!response.ok) throw new Error(friendlyServiceError(answer.detail, route));
        return answer;
    };
    const applyCompletionBackgroundView = () => {
        const toggleBtn = byId('completion-toggle-full-bg');
        const hasAlt = Boolean(currentPrimaryResultUrl && currentAltResultUrl && currentAltMode);
        const showingAlt = hasAlt && showAltResultView;
        const activeUrl = showingAlt ? currentAltResultUrl : currentPrimaryResultUrl;
        const isAltFullBg = currentAltMode === 'full_background';
        if (activeUrl) {
            byId('completion-result').src = activeUrl;
            const dl = byId('completion-result-download');
            dl.href = activeUrl;
            dl.download = showingAlt
                ? (isAltFullBg ? 'completed-result-full-background.png' : 'completed-result-visible-face.png')
                : (isAltFullBg ? 'completed-result.png' : 'completed-result-full-background.png');
        }
        if (toggleBtn) {
            toggleBtn.classList.toggle('hidden', !hasAlt);
            toggleBtn.disabled = !hasAlt;
            toggleBtn.setAttribute('aria-pressed', String(showingAlt));
            if (!hasAlt) toggleBtn.textContent = 'Show Full Background';
            else if (isAltFullBg) toggleBtn.textContent = showingAlt ? 'Show Visible Face Only' : 'Show Full Background';
            else toggleBtn.textContent = showingAlt ? 'Show Full Background' : 'Show Visible Face Only';
        }
    };
    const clearResult = () => {
        currentPrimaryResultUrl = null; currentAltResultUrl = null; currentAltMode = null; showAltResultView = false;
        const toggleBtn = byId('completion-toggle-full-bg');
        if (toggleBtn) {
            toggleBtn.classList.add('hidden');
            toggleBtn.disabled = true;
            toggleBtn.setAttribute('aria-pressed', 'false');
            toggleBtn.textContent = 'Show Full Background';
        }
        const maskDownload = byId('completion-mask-download');
        if (maskDownload) maskDownload.download = 'auto-detected-covering-mask.png';
        const resultDownload = byId('completion-result-download');
        if (resultDownload) resultDownload.download = 'completed-result.png';
        byId('completion-result-section').classList.add('hidden');
        for (const id of ['completion-original', 'completion-input', 'completion-result-mask', 'completion-result']) byId(id).removeAttribute('src');
        for (const id of ['completion-original-download', 'completion-input-download', 'completion-mask-download', 'completion-result-download', 'completion-bundle']) byId(id).removeAttribute('href');
        byId('completion-summary').textContent = '';
        byId('completion-result-metrics')?.replaceChildren();
    };
    const update = () => {
        const ready = Boolean(session && imagePixels);
        document.querySelectorAll('#completion-stage input, #completion-stage select, #completion-stage button:not([data-wizard-nav])').forEach(item => {
            if (!item.closest('#completion-result-section')) item.disabled = busy || !ready;
        });
        document.querySelectorAll('#completion-stage button[data-wizard-nav]').forEach(item => {
            item.disabled = busy;
        });
        byId('completion-start').disabled = busy || !source || !serviceAvailable;
        byId('completion-start').setAttribute('aria-busy', String(busy));
        const manualStartBtn = byId('completion-manual-start');
        if (manualStartBtn) {
            manualStartBtn.disabled = busy || !source || !serviceAvailable;
            manualStartBtn.setAttribute('aria-busy', String(busy));
        }
        byId('completion-undo').disabled = busy || !ready || !undo.length;
        const redoBtn = byId('completion-redo');
        if (redoBtn) redoBtn.disabled = busy || !ready || !redo.length;
        const refineBtn = byId('completion-refine-mask');
        if (refineBtn) refineBtn.disabled = busy || !ready || selectedCount <= 0;
        byId('completion-generate').disabled = busy || !ready || !reviewId || !byId('completion-mask-confirm').checked || !byId('completion-visible-confirm').checked;
        canvas.setAttribute('aria-disabled', String(busy || !ready));
    };
    const invalidateReview = () => {
        revision++; reviewId = undefined; reviewedMask = undefined;
        byId('completion-mask-confirm').checked = false;
        byId('completion-visible-confirm').checked = false;
        clearResult(); update();
    };
    const reset = () => {
        if (renderFrame) cancelAnimationFrame(renderFrame);
        renderFrame = 0; overlayPixels = undefined; selectedCount = 0; selectedInRoiCount = 0; dirty = undefined; hoverPoint = null;
        faceRoiMask = new Uint8Array(256 * 256); faceRoiCount = 0;
        setGenerating(false);
        byId('completion-confirm-preview').removeAttribute('src');
        operation++; revision++; source = undefined; session = undefined; sessionInputUrl = undefined; imagePixels = undefined; bounds = undefined;
        reviewId = undefined; reviewedMask = undefined; lastProposalId = undefined; serviceAvailable = true; busy = false; drawing = false; undo = []; redo = []; mask.fill(0);
        byId('completion-mask-confirm').checked = false; byId('completion-visible-confirm').checked = false;
        byId('completion-editor-section').classList.add('hidden'); byId('completion-stage').classList.add('hidden');
        byId('completion-import').value = ''; renderCoverageUI(null); clearResult(); error(''); context.clearRect(0, 0, 256, 256); update();
    };
    const begin = () => { busy = true; const token = ++operation; update(); return token; };
    const current = (token, version) => token === operation && version === revision && Boolean(source);
    const finish = token => { if (token === operation) { busy = false; update(); } };
    const remember = () => { undo.push(mask.slice()); if (undo.length > 10) undo.shift(); redo = []; };
    const inside = (x, y) => Boolean(bounds && x >= bounds[0] && y >= bounds[1] && x < bounds[2] && y < bounds[3]);
    const setCursor = (x, y) => { cursorX.value = String(x); cursorY.value = String(y); };
    const syncOpacityFromControl = () => {
        const slider = byId('completion-opacity');
        const out = byId('completion-opacity-value');
        const raw = slider ? Number(slider.value) : 45;
        const pct = slider && slider.value !== '' && Number.isFinite(raw) ? Math.max(15, Math.min(85, raw)) : 45;
        overlayAlpha = pct / 100;
        if (out) out.textContent = `${Math.round(pct)}%`;
        return overlayAlpha;
    };
    const updateLiveCoverageUI = () => {
        const panel = byId('completion-coverage-panel');
        const badge = byId('completion-coverage-badge');
        const banner = byId('completion-coverage-banner');
        if (!session || faceRoiCount <= 0) {
            if (badge) { badge.textContent = ''; badge.classList.add('hidden'); }
            if (banner) { banner.textContent = ''; banner.classList.add('hidden'); }
            if (panel) panel.classList.add('hidden');
            return;
        }
        const pct = Math.max(0, Math.min(100, (100 * selectedInRoiCount) / faceRoiCount));
        const tier = pct >= 65 ? 'blocked' : pct >= 50 ? 'caution' : 'ok';
        if (badge) {
            badge.textContent = `${pct.toFixed(1)}% of face covered (est.)`;
            badge.dataset.tier = tier;
            badge.classList.remove('hidden');
        }
        if (banner) {
            if (tier === 'blocked') {
                banner.textContent = `Estimated occlusion is high (${pct.toFixed(1)}% of face covered) — erase away from visible features before reviewing.`;
                banner.dataset.tier = 'blocked';
                banner.classList.remove('hidden');
            } else if (tier === 'caution') {
                banner.textContent = `Moderate-high estimated occlusion (${pct.toFixed(1)}% of face covered) — double-check visible facial features before reviewing.`;
                banner.dataset.tier = 'caution';
                banner.classList.remove('hidden');
            } else {
                banner.textContent = '';
                banner.classList.add('hidden');
            }
        }
        if (panel) panel.classList.remove('hidden');
    };
    const markDirty = (x, y) => {
        if (!dirty) dirty = [x, y, x, y];
        else { dirty[0] = Math.min(dirty[0], x); dirty[1] = Math.min(dirty[1], y); dirty[2] = Math.max(dirty[2], x); dirty[3] = Math.max(dirty[3], y); }
    };
    const drawHoverRing = () => {
        if (!hoverPoint || busy || !session || !imagePixels) return;
        if (typeof context.beginPath !== 'function' || typeof context.arc !== 'function' || typeof context.stroke !== 'function') return;
        let radius;
        try { radius = Math.max(1, brushSettings().radius); }
        catch (err) { warn('Skipping hover brush ring:', err); return; }
        const [hx, hy] = hoverPoint;
        if (typeof context.save === 'function') context.save();
        if (typeof context.setLineDash === 'function') context.setLineDash([]);
        context.lineWidth = 2;
        context.strokeStyle = 'rgba(16, 29, 29, 0.85)';
        context.beginPath();
        context.arc(hx + 0.5, hy + 0.5, radius + 0.5, 0, Math.PI * 2);
        context.stroke();
        context.lineWidth = 1;
        context.strokeStyle = 'rgba(255, 255, 255, 0.95)';
        context.beginPath();
        context.arc(hx + 0.5, hy + 0.5, radius, 0, Math.PI * 2);
        context.stroke();
        if (typeof context.restore === 'function') context.restore();
    };
    const repaintCleanOverlay = ({ withRing = false } = {}) => {
        if (!overlayPixels) return;
        context.putImageData(overlayPixels, 0, 0);
        if (withRing) drawHoverRing();
    };
    // Mask edits remain synchronous; only their visual presentation is batched.
    const paintOverlayNow = ({ updateCoverage = true } = {}) => {
        if (!imagePixels || !overlayPixels || !dirty) return;
        const [left, top, right, bottom] = dirty;
        dirty = undefined;
        const alpha = overlayAlpha, keep = 1 - alpha;
        const original = imagePixels.data, pixels = overlayPixels.data;
        for (let y = top; y <= bottom; y++) for (let x = left; x <= right; x++) {
            const i = y * 256 + x, offset = i * 4;
            pixels[offset] = mask[i] ? Math.round(original[offset] * keep + 238 * alpha) : original[offset];
            pixels[offset + 1] = mask[i] ? Math.round(original[offset + 1] * keep + 151 * alpha) : original[offset + 1];
            pixels[offset + 2] = mask[i] ? Math.round(original[offset + 2] * keep + 55 * alpha) : original[offset + 2];
        }
        if (hoverPoint) {
            context.putImageData(overlayPixels, 0, 0);
            drawHoverRing();
        } else {
            context.putImageData(overlayPixels, 0, 0, left, top, right - left + 1, bottom - top + 1);
        }
        const label = `${selectedCount.toLocaleString()} pixels selected`;
        if (cursorLabel.textContent !== label) cursorLabel.textContent = label;
        if (updateCoverage) updateLiveCoverageUI();
    };
    const render = () => {
        if (!imagePixels || !overlayPixels || !dirty || renderFrame) return;
        renderFrame = requestAnimationFrame(() => {
            renderFrame = 0;
            paintOverlayNow();
        });
    };
    const rebuildOverlay = ({ updateCoverage = true } = {}) => {
        if (!imagePixels) return;
        if (renderFrame) { cancelAnimationFrame(renderFrame); renderFrame = 0; }
        overlayPixels = new ImageData(new Uint8ClampedArray(imagePixels.data), 256, 256);
        selectedCount = 0;
        selectedInRoiCount = 0;
        for (let i = 0; i < mask.length; i++) {
            if (mask[i]) {
                selectedCount++;
                if (faceRoiMask[i]) selectedInRoiCount++;
            }
        }
        dirty = [0, 0, 255, 255];
        paintOverlayNow({ updateCoverage });
        const refineBtn = byId('completion-refine-mask');
        if (refineBtn) refineBtn.disabled = busy || !session || selectedCount <= 0;
    };
    const paintPixel = (x, y, value) => {
        const i = y * 256 + x;
        if (mask[i] === value) return;
        selectedCount += value ? 1 : -1;
        if (faceRoiMask[i]) selectedInRoiCount += value ? 1 : -1;
        mask[i] = value;
        markDirty(x, y);
    };
    const brushSettings = () => {
        const size = Number(byId('completion-size').value);
        if (String(byId('completion-size').value).trim() === '' || !Number.isInteger(size) || size < 1 || size > 100) throw new Error('Choose a brush size from 1 to 100.');
        return { radius: (size - 1) / 2, value: byId('completion-action').value === 'erase' ? 0 : 255 };
    };
    const paintDisk = (x, y, { radius, value }) => {
        for (let yy = Math.max(0, Math.ceil(y - radius)); yy <= Math.min(255, Math.floor(y + radius)); yy++) {
            for (let xx = Math.max(0, Math.ceil(x - radius)); xx <= Math.min(255, Math.floor(x + radius)); xx++) {
                if (inside(xx, yy) && (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2) paintPixel(xx, yy, value);
            }
        }
    };
    const coordinate = id => {
        const value = Number(byId(id).value);
        if (String(byId(id).value).trim() === '' || !Number.isInteger(value) || value < 0 || value > 255) throw new Error('Enter a whole number from 0 to 255.');
        return value;
    };
    const disk = (x, y) => {
        paintDisk(x, y, brushSettings());
        setCursor(x, y);
    };
    const point = event => {
        const rect = canvas.getBoundingClientRect();
        if (!rect || !rect.width || !rect.height) return [0, 0];
        return [Math.max(0, Math.min(255, Math.floor((event.clientX - rect.left) * 256 / rect.width))), Math.max(0, Math.min(255, Math.floor((event.clientY - rect.top) * 256 / rect.height)))];
    };
    const edit = callback => {
        if (busy || !session || !imagePixels) return;
        try { remember(); callback(); invalidateReview(); rebuildOverlay(); error(''); progress('The selected area changed. Check it and confirm your choices again.'); }
        catch (problem) { error(problem.message); }
    };
    canvas.addEventListener('pointerdown', event => {
        if (busy || !session || !imagePixels || event.button !== 0) return;
        event.preventDefault(); canvas.focus(); canvas.setPointerCapture(event.pointerId);
        remember(); invalidateReview(); drawing = true; previous = point(event); hoverPoint = previous;
        try { disk(...previous); render(); error(''); progress('The selected area changed. Check it and confirm your choices again.'); }
        catch (problem) { drawing = false; error(problem.message); }
    });
    canvas.addEventListener('pointermove', event => {
        if (busy || !session || !imagePixels) return;
        const next = point(event);
        hoverPoint = next;
        if (!drawing) {
            repaintCleanOverlay({ withRing: true });
            return;
        }
        const count = Math.max(Math.abs(next[0] - previous[0]), Math.abs(next[1] - previous[1]), 1);
        try {
            if (reviewId || byId('completion-mask-confirm').checked || byId('completion-visible-confirm').checked) invalidateReview();
            const brush = brushSettings();
            for (let i = 1; i <= count; i++) paintDisk(Math.round(previous[0] + (next[0] - previous[0]) * i / count), Math.round(previous[1] + (next[1] - previous[1]) * i / count), brush);
            previous = next; setCursor(...next); render();
        } catch (problem) { drawing = false; error(problem.message); }
    });
    canvas.addEventListener('pointerleave', () => {
        hoverPoint = null;
        if (!drawing && overlayPixels) repaintCleanOverlay({ withRing: false });
    });
    for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(name, () => {
        drawing = false;
        if (dirty) {
            if (renderFrame) { cancelAnimationFrame(renderFrame); renderFrame = 0; }
            paintOverlayNow();
        }
        update();
    });
    canvas.addEventListener('keydown', event => {
        if (busy || !session || !imagePixels) return;
        let x, y;
        try { x = coordinate('completion-x'); y = coordinate('completion-y'); }
        catch (problem) { error(problem.message); return; }
        const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
        if (moves[event.key]) { event.preventDefault(); setCursor(Math.max(0, Math.min(255, x + moves[event.key][0])), Math.max(0, Math.min(255, y + moves[event.key][1]))); }
        if (event.key === ' ') { event.preventDefault(); edit(() => disk(x, y)); }
    });
    const opacityInput = byId('completion-opacity');
    if (opacityInput) {
        const handleOpacity = () => {
            syncOpacityFromControl();
            if (imagePixels) rebuildOverlay({ updateCoverage: false });
        };
        opacityInput.addEventListener('input', handleOpacity);
        opacityInput.addEventListener('change', handleOpacity);
    }
    byId('completion-stamp').addEventListener('click', () => edit(() => disk(coordinate('completion-x'), coordinate('completion-y'))));
    byId('completion-clear').addEventListener('click', () => edit(() => { mask.fill(0); lastProposalId = undefined; }));
    byId('completion-propose')?.addEventListener('click', async () => {
        if (busy || !session || !imagePixels) return;
        invalidateReview(); error(''); const token = begin(), version = revision;
        progress('Detecting covered areas.');
        try {
            const proposeData = new FormData(); proposeData.append('session_id', session);
            const proposal = await post('/propose', proposeData);
            if (!current(token, version)) return;
            if (typeof proposal.proposal_id !== 'string' || !/^[a-f0-9]{24,64}$/.test(proposal.proposal_id)) throw new Error('Could not detect covered areas. Please try again.');
            const proposalURL = pngURL(proposal.proposal_png);
            const proposedValues = await decodeProposalMask(proposalURL);
            if (!current(token, version)) return;
            remember();
            lastProposalId = proposal.proposal_id;
            mask = proposedValues;
            const proposalVis = proposal.visibility || proposal.metadata?.visibility || null;
            rebuildOverlay({ updateCoverage: !proposalVis });
            if (proposalVis) renderCoverageUI(proposalVis);
            const hasRemoval = mask.some(Boolean) || (proposal.metadata?.proposed_mask_pixels ?? 0) > 0;
            if (proposalVis?.rejected) {
                progress(proposalVis.rejection_reason || proposal.message || 'Occlusion is too high to complete reliably. Erase covered regions or keep the restored image.');
            } else if (proposalVis?.coverage_tier === 'caution') {
                progress(proposal.message || 'Auto-detected a high-coverage area. Refine it carefully, then click Review.');
            } else {
                progress(hasRemoval
                    ? 'Auto-detected a covered area. Refine it if needed, then click Review.'
                    : 'No covering was detected automatically. Keep your restored image or paint the covered area manually.');
            }
        } catch (problem) {
            if (current(token, version)) {
                error(problem.message);
                progress('Could not auto-detect covered areas. Paint the area manually or try again.');
            }
        } finally {
            finish(token);
        }
    });
    byId('completion-refine-mask')?.addEventListener('click', async () => {
        if (busy || !session || !imagePixels || selectedCount <= 0) return;
        invalidateReview(); error(''); const token = begin(), version = revision;
        progress('Cleaning mask edges and filling holes.');
        try {
            const submittedMask = await maskPNG(mask.slice());
            const formData = new FormData();
            formData.append('session_id', session);
            formData.append('mask', submittedMask, 'manual-mask.png');
            if (!current(token, version)) return;
            const res = await post('/refine-mask', formData);
            if (!current(token, version)) return;
            const refinedUrl = pngURL(res.refined_mask_png);
            const refinedValues = await decodeProposalMask(refinedUrl);
            if (!current(token, version)) return;
            remember();
            mask = refinedValues;
            rebuildOverlay({ updateCoverage: false });
            if (res.visibility) renderCoverageUI(res.visibility);
            else updateLiveCoverageUI();
            const holes = Number.isFinite(res.holes_filled_px) ? res.holes_filled_px : 0;
            const trimmed = Number.isFinite(res.spill_trimmed_px) ? res.spill_trimmed_px : 0;
            const snapped = Number.isFinite(res.edge_snapped_px) ? res.edge_snapped_px : 0;
            progress(`Cleaned mask (${holes.toLocaleString()} hole px filled, ${trimmed.toLocaleString()} spill px trimmed, ${snapped.toLocaleString()} edge px snapped). Review before generating.`);
        } catch (problem) {
            if (current(token, version)) {
                warn('Mask refinement failed:', problem);
                error(problem.message);
                progress('Could not clean mask edges. Your previous selection is unchanged.');
            }
        } finally {
            finish(token);
        }
    });
    byId('completion-undo').addEventListener('click', () => {
        if (busy || !session || !undo.length) return;
        redo.push(mask.slice()); if (redo.length > 10) redo.shift();
        mask = undo.pop(); invalidateReview(); rebuildOverlay(); error(''); progress('Your last change was undone. Check the area again.');
    });
    byId('completion-redo')?.addEventListener('click', () => {
        if (busy || !session || !redo.length) return;
        undo.push(mask.slice()); if (undo.length > 10) undo.shift();
        mask = redo.pop(); invalidateReview(); rebuildOverlay(); error(''); progress('Your undone change was restored. Check the area again.');
    });
    byId('completion-rectangle').addEventListener('click', () => edit(() => {
        const left = coordinate('completion-left'), top = coordinate('completion-top'), right = coordinate('completion-right'), bottom = coordinate('completion-bottom');
        if (right < left || bottom < top) throw new Error('The right and bottom values must be greater than the left and top values.');
        if (!inside(left, top) || !inside(right, bottom)) throw new Error('Keep the rectangle inside the photo.');
        const value = byId('completion-action').value === 'erase' ? 0 : 255;
        for (let y = top; y <= bottom; y++) mask.fill(value, y * 256 + left, y * 256 + right + 1);
    }));
    // Only pixel changes invalidate a reviewed mask; changing brush size does not.
    const crcTable = Uint32Array.from({ length: 256 }, (_, n) => { for (let i = 0; i < 8; i++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
    const chunk = (type, bytes) => {
        const result = new Uint8Array(bytes.length + 12), view = new DataView(result.buffer);
        view.setUint32(0, bytes.length); result.set(new TextEncoder().encode(type), 4); result.set(bytes, 8);
        let crc = 0xffffffff;
        for (let i = 4; i < bytes.length + 8; i++) crc = crcTable[(crc ^ result[i]) & 255] ^ (crc >>> 8);
        view.setUint32(bytes.length + 8, (crc ^ 0xffffffff) >>> 0); return result;
    };
    const maskPNG = async values => {
        if (typeof CompressionStream !== 'function') throw new Error('Use an up-to-date version of Chrome or Edge to download the selected area.');
        const rows = new Uint8Array(257 * 256);
        for (let y = 0; y < 256; y++) rows.set(values.subarray(y * 256, (y + 1) * 256), y * 257 + 1);
        const compressed = new Uint8Array(await new Response(new Blob([rows]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());
        const header = new Uint8Array(13), view = new DataView(header.buffer);
        view.setUint32(0, 256); view.setUint32(4, 256); header[8] = 8;
        return new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header), chunk('IDAT', compressed), chunk('IEND', new Uint8Array())], { type: 'image/png' });
    };
    const readMask = async imageSource => {
        const image = new Image(); image.src = imageSource; await image.decode();
        if (image.naturalWidth !== 256 || image.naturalHeight !== 256) throw new Error('Choose a black-and-white PNG that is exactly 256 × 256 pixels.');
        const buffer = document.createElement('canvas'); buffer.width = buffer.height = 256;
        const ctx = buffer.getContext('2d'); ctx.drawImage(image, 0, 0);
        const pixels = ctx.getImageData(0, 0, 256, 256).data, values = new Uint8Array(256 * 256);
        for (let i = 0; i < values.length; i++) {
            const r = pixels[i * 4];
            if ((r !== 0 && r !== 255) || pixels[i * 4 + 1] !== r || pixels[i * 4 + 2] !== r || pixels[i * 4 + 3] !== 255) throw new Error('The selected-area image must contain only solid black and white pixels.');
            if (r && !inside(i % 256, Math.floor(i / 256))) throw new Error('The selected area must stay inside the photo.');
            values[i] = r;
        }
        return values;
    };
    byId('completion-import').addEventListener('change', async () => {
        const file = byId('completion-import').files[0];
        if (busy || !session || !file) return;
        if (!file.size || file.size > 1024 * 1024 || file.type !== 'image/png') { error('Choose a black-and-white PNG smaller than 1 MiB.'); return; }
        invalidateReview(); const token = begin(), version = revision, objectURL = URL.createObjectURL(file);
        try {
            const values = await readMask(objectURL);
            if (!current(token, version)) return;
            remember(); mask = values; rebuildOverlay(); error(''); progress('Area imported. Check all selected parts before continuing.');
        } catch (problem) { if (current(token, version)) error(problem.message); }
        finally { URL.revokeObjectURL(objectURL); byId('completion-import').value = ''; finish(token); }
    });
    byId('completion-download-mask').addEventListener('click', async () => {
        if (busy || !session) return;
        const version = revision;
        try {
            const bytes = await maskPNG(mask.slice());
            if (version !== revision || !session) return;
            const objectURL = URL.createObjectURL(bytes), link = document.createElement('a');
            link.href = objectURL; link.download = 'reviewed-removal-mask.png'; document.body.appendChild(link); link.click(); link.remove();
            setTimeout(() => URL.revokeObjectURL(objectURL), 1000);
        } catch (problem) { error(problem.message); }
    });
    const decodeProposalMask = async dataUrl => {
        const image = new Image(); image.src = pngURL(dataUrl); await image.decode();
        if (image.naturalWidth !== 256 || image.naturalHeight !== 256) throw new Error('The detected removal area has an unexpected size. Please try again.');
        const buffer = document.createElement('canvas'); buffer.width = buffer.height = 256;
        const ctx = buffer.getContext('2d'); ctx.drawImage(image, 0, 0);
        const pixels = ctx.getImageData(0, 0, 256, 256).data, values = new Uint8Array(256 * 256);
        for (let i = 0; i < values.length; i++) values[i] = pixels[i * 4] >= 128 ? 255 : 0;
        return values;
    };
    const selectCompletionInput = fixed => {
        const fullBg = typeof fixed.result.full_background_result === 'string' && fixed.result.full_background_result.length > 0
            ? fixed.result.full_background_result
            : null;
        const outputEl = byId('brush-result-output');
        const currentSrc = outputEl?.getAttribute?.('src') || outputEl?.src || '';
        const toggleBtn = byId('brush-toggle-full-bg');
        const toggleExplicitIsolated = Boolean(
            toggleBtn
            && !toggleBtn.disabled
            && !toggleBtn.classList?.contains?.('hidden')
            && toggleBtn.getAttribute?.('aria-pressed') === 'false'
        );
        const explicitlyIsolated = toggleExplicitIsolated
            || (Boolean(currentSrc) && currentSrc === fixed.result.result && currentSrc !== fullBg);
        const useFullBg = Boolean(fullBg && !explicitlyIsolated);
        return {
            url: useFullBg ? fullBg : fixed.result.result,
            filename: useFullBg ? 'restoration-full-bg.png' : 'restoration-result.png',
        };
    };
    const buildFallbackFaceRoi = b => {
        const roi = new Uint8Array(256 * 256);
        if (!Array.isArray(b) || b.length !== 4) return { roi, count: 0 };
        const bw = b[2] - b[0], bh = b[3] - b[1];
        if (bw <= 0 || bh <= 0) return { roi, count: 0 };
        const cx = (b[0] + b[2]) / 2, cy = b[1] + bh * 0.46;
        const rx = Math.max(1, bw * 0.31), ry = Math.max(1, bh * 0.38);
        let count = 0;
        for (let y = b[1]; y < b[3]; y++) {
            const dy = (y - cy) / ry, dy2 = dy * dy;
            if (dy2 > 1) continue;
            for (let x = b[0]; x < b[2]; x++) {
                const dx = (x - cx) / rx;
                if (dx * dx + dy2 <= 1) {
                    roi[y * 256 + x] = 255;
                    count++;
                }
            }
        }
        return { roi, count };
    };
    const loadFaceRoiMask = async (result, b) => {
        if (typeof result.face_roi_png === 'string' && result.face_roi_png.startsWith('data:image/png;base64,')) {
            try {
                const decoded = await decodeProposalMask(result.face_roi_png);
                let count = 0;
                for (let y = 0; y < 256; y++) {
                    for (let x = 0; x < 256; x++) {
                        const i = y * 256 + x;
                        if (x >= b[0] && x < b[2] && y >= b[1] && y < b[3] && decoded[i]) count++;
                        else decoded[i] = 0;
                    }
                }
                if (count > 0) return { roi: decoded, count };
            } catch (err) {
                warn('Could not decode face_roi_png; using fallback ellipse:', err);
            }
        }
        return buildFallbackFaceRoi(b);
    };
    const prepareSession = async (fixed, token, version) => {
        const chosen = selectCompletionInput(fixed);
        const data = new FormData(); data.append('file', pngBlob(chosen.url), chosen.filename);
        data.append('original', fixed.originalFile, fixed.originalFile.name); data.append('restoration_metadata', JSON.stringify(fixed.result.metadata));
        const result = await post('/prepare', data);
        if (!current(token, version)) return false;
        if (typeof result.session_id !== 'string' || !/^[a-f0-9]{24,64}$/.test(result.session_id) || !Array.isArray(result.bounds) || result.bounds.length !== 4 || result.bounds.some(value => !Number.isInteger(value))) throw new Error('The image could not be prepared. Please try again.');
        const b = result.bounds;
        if (!(0 <= b[0] && b[0] < b[2] && b[2] <= 256 && 0 <= b[1] && b[1] < b[3] && b[3] <= 256)) throw new Error('The image could not be prepared. Please try again.');
        const image = new Image(); image.src = pngURL(result.input_png); await image.decode();
        if (!current(token, version)) return false;
        if (image.naturalWidth !== 256 || image.naturalHeight !== 256) throw new Error('The restored image has an unexpected size. Please restore it again.');
        const roiInfo = await loadFaceRoiMask(result, b);
        if (!current(token, version)) return false;
        session = result.session_id; sessionInputUrl = chosen.url; bounds = b.slice(); mask = new Uint8Array(256 * 256); undo = []; redo = []; lastProposalId = undefined; hoverPoint = null;
        faceRoiMask = roiInfo.roi; faceRoiCount = roiInfo.count; selectedInRoiCount = 0;
        syncOpacityFromControl();
        context.drawImage(image, 0, 0); imagePixels = context.getImageData(0, 0, 256, 256); rebuildOverlay();
        return true;
    };
    const renderCoverageUI = (visibility) => {
        const panel = byId('completion-coverage-panel');
        const badge = byId('completion-coverage-badge');
        const banner = byId('completion-coverage-banner');
        const resultBadge = byId('completion-result-coverage-badge');
        const pct = visibility && Number.isFinite(visibility.face_roi_occlusion_pct)
            ? Number(visibility.face_roi_occlusion_pct)
            : (visibility && Number.isFinite(visibility.face_covered_fraction) ? Number(visibility.face_covered_fraction) * 100 : null);
        const tier = visibility?.rejected === true
            ? 'blocked'
            : (visibility?.coverage_tier || (visibility?.tight_closeup_override === true ? 'caution' : (pct !== null && pct >= 65 ? 'blocked' : pct !== null && pct >= 50 ? 'caution' : 'ok')));
        if (badge) {
            if (pct !== null) {
                badge.textContent = `${pct.toFixed(1)}% of face covered`;
                badge.dataset.tier = tier;
                badge.classList.remove('hidden');
            } else {
                badge.textContent = '';
                badge.classList.add('hidden');
            }
        }
        if (resultBadge) {
            if (pct !== null) {
                resultBadge.textContent = `${pct.toFixed(1)}% of face covered`;
                resultBadge.dataset.tier = tier;
                resultBadge.classList.remove('hidden');
            } else {
                resultBadge.textContent = '';
                resultBadge.classList.add('hidden');
            }
        }
        if (banner) {
            if (tier === 'blocked') {
                banner.textContent = visibility?.rejection_reason
                    || `Occlusion too high (${pct !== null ? pct.toFixed(1) : '65+'}% of face covered) — reliable reconstruction is not possible; face is indistinguishable.`;
                banner.dataset.tier = 'blocked';
                banner.classList.remove('hidden');
            } else if (tier === 'caution') {
                banner.textContent = `Moderate-high occlusion (${pct !== null ? pct.toFixed(1) : '50+'}% of face covered) — verify or refine the detected mask before generating.`;
                banner.dataset.tier = 'caution';
                banner.classList.remove('hidden');
            } else {
                banner.textContent = '';
                banner.classList.add('hidden');
            }
        }
        if (panel) {
            panel.classList.toggle('hidden', pct === null && tier === 'ok');
        }
        return { pct, tier };
    };
    const verifyReviewEcho = async (submittedMask, result, token, version) => {
        if (typeof result.review_id !== 'string' || !/^[a-f0-9]{24,64}$/.test(result.review_id)) throw new Error('Could not save the selected area. Please check and confirm it again.');
        renderCoverageUI(result.visibility);
        if (result.visibility?.rejected === true) throw new Error(result.visibility.rejection_reason || 'Too much of the face is hidden. Choose a clearer photo with more of the face visible.');
        // The service validates the binary mask and returns its original PNG
        // bytes. Compare those bytes directly: canvas image decoding can alter
        // colours on some displays, even when the PNG itself is valid.
        const echoed = pngBlob(pngURL(result.mask_png));
        const [sentBytes, returnedBytes] = await Promise.all([submittedMask.arrayBuffer(), echoed.arrayBuffer()]);
        if (!current(token, version)) return false;
        const sent = new Uint8Array(sentBytes), returned = new Uint8Array(returnedBytes);
        if (sent.length !== returned.length || sent.some((value, index) => value !== returned[index])) throw new Error('The saved area does not match your selection. Please check and confirm it again.');
        return true;
    };
    const presentResult = async (fixed, result, hasRemoval, token, version) => {
        const output = pngURL(result.result_png), removal = pngURL(result.mask_png), evidence = zipURL(result.bundle);
        const original = pngURL(fixed.result.original_input), input = pngURL(sessionInputUrl || fixed.result.result);
        byId('completion-original').src = original; byId('completion-original-download').href = original;
        byId('completion-input').src = input; byId('completion-input-download').href = input;
        byId('completion-result-mask').src = removal; byId('completion-mask-download').href = removal;
        const maskSource = result.metadata?.source;
        const maskHeading = byId('completion-result-mask-heading');
        if (maskHeading) {
            maskHeading.textContent = (maskSource === 'assisted_corrected' || maskSource === 'assisted_manual')
                ? 'Edited removal mask'
                : 'Auto-detected mask';
        }
        const maskDownload = byId('completion-mask-download');
        if (maskDownload) {
            maskDownload.download = maskSource === 'assisted_manual'
                ? 'manual-removal-mask.png'
                : maskSource === 'assisted_corrected'
                    ? 'edited-removal-mask.png'
                    : 'auto-detected-covering-mask.png';
        }
        currentPrimaryResultUrl = output;
        currentAltResultUrl = null;
        currentAltMode = null;
        showAltResultView = false;
        if (typeof result.full_background_result === 'string' && result.full_background_result.startsWith('data:image/png;base64,')) {
            currentAltResultUrl = result.full_background_result;
            currentAltMode = 'full_background';
        } else if (typeof result.visible_face_result === 'string' && result.visible_face_result.startsWith('data:image/png;base64,')) {
            currentAltResultUrl = result.visible_face_result;
            currentAltMode = 'visible_face';
        }
        applyCompletionBackgroundView();
        byId('completion-bundle').href = evidence;
        const calls = result.neural_calls ?? result.metadata?.neural_calls;
        const metaCalls = result.metadata?.neural_calls;
        const callsMismatch = result.neural_calls !== undefined && metaCalls !== undefined && result.neural_calls !== metaCalls;
        const validCalls = !callsMismatch && (hasRemoval ? (Number.isInteger(calls) && calls >= 1 && calls <= 3) : calls === 0);
        if (!validCalls) throw new Error('The result did not match the selected area. Please review the area and try again.');
        await Promise.all(['completion-original', 'completion-input', 'completion-result-mask', 'completion-result'].map(id => byId(id).decode()));
        if (!current(token, version)) return false;
        const srcMeta = fixed.result.metadata || {};
        const completionMeta = {
            output_diagnostics: result.metadata?.output_diagnostics,
            geometry: srcMeta.geometry,
        };
        for (const key of ['picture_crop', 'capture_crop', 'source_size', 'frame_size', 'source_time']) {
            if (srcMeta[key] !== undefined) completionMeta[key] = srcMeta[key];
        }
        const completionResult = { original_input: input, result: output, metadata: completionMeta };
        Object.defineProperty(completionResult, '_alignmentOriginalInput', { value: original, enumerable: false, configurable: true });
        const metricsContainer = byId('completion-result-metrics');
        if (metricsContainer) {
            metricsContainer.replaceChildren();
            window.appendResultMetrics?.(metricsContainer, 'Completion metrics', completionResult, {
                afterLabel: 'Completed result',
                autoReferenceFile: window.getLastReferenceFile?.(),
            });
            const quality = result.metadata?.completion_quality;
            if (quality && typeof quality === 'object' && Number.isFinite(quality.score_0_100) && typeof quality.grade === 'string') {
                const gradeLabel = quality.grade === 'high' ? 'High' : quality.grade === 'moderate' ? 'Moderate' : 'Low';
                const note = document.createElement('p');
                note.id = 'completion-quality-note';
                note.className = 'work-note completion-quality-note';
                note.dataset.qualityGrade = quality.grade;
                note.dataset.qualityScore = String(Math.round(quality.score_0_100));
                const firstWarning = Array.isArray(quality.warnings) && typeof quality.warnings[0] === 'string' ? quality.warnings[0].trim() : '';
                note.textContent = firstWarning
                    ? `Consistency check: ${gradeLabel} (${Math.round(quality.score_0_100)}/100) — ${firstWarning} Refine the removal area and retry if needed.`
                    : `Consistency check: ${gradeLabel} (${Math.round(quality.score_0_100)}/100).`;
                metricsContainer.append(note);
            }
        }
        renderCoverageUI(result.metadata?.visibility);
        const seconds = result.metadata?.seconds;
        const timing = Number.isFinite(seconds) ? `${seconds.toFixed(1)} seconds. ` : '';
        const summary = `${timing}${calls ? 'The image outside the selected area is unchanged. Hidden features are estimated and may not match the real person.' : 'Nothing was selected, so the restored image is unchanged.'}`;
        byId('completion-summary').textContent = summary;
        byId('completion-result-section').classList.remove('hidden');
        progress(summary);
        return true;
    };
    byId('completion-toggle-full-bg')?.addEventListener('click', () => {
        if (!currentAltResultUrl) return;
        showAltResultView = !showAltResultView;
        applyCompletionBackgroundView();
    });
    byId('completion-manual-start')?.addEventListener('click', async () => {
        if (busy || !source) return;
        invalidateReview(); renderCoverageUI(null); error(''); const token = begin(), version = revision, fixed = source;
        byId('completion-editor-section').classList.remove('hidden');
        progress('Preparing your result for manual painting.');
        try {
            if (!(await prepareSession(fixed, token, version))) return;
            window.dispatchEvent(new Event('completion:prepared'));
            progress('Paint over the covering you want to remove, then click Review.');
        } catch (problem) {
            if (current(token, version)) {
                warn('Manual completion prepare failed:', problem);
                clearResult();
                byId('completion-editor-section').classList.add('hidden');
                window.dispatchEvent(new Event('completion:failed'));
                error(problem.message);
                progress('Could not open manual editor. You can keep your result or try again.');
            }
        } finally {
            finish(token);
        }
    });
    byId('completion-start').addEventListener('click', async () => {
        if (busy || !source) return;
        invalidateReview(); renderCoverageUI(null); error(''); const token = begin(), version = revision, fixed = source;
        let proposalLoaded = false;
        byId('completion-editor-section').classList.remove('hidden');
        setGenerating(true, { auto: true });
        window.dispatchEvent(new Event('completion:generating'));
        progress('Preparing your result for covering removal.');
        try {
            if (!(await prepareSession(fixed, token, version))) return;
            progress('Detecting covered areas.');
            const proposeData = new FormData(); proposeData.append('session_id', session);
            const proposal = await post('/propose', proposeData);
            if (!current(token, version)) return;
            if (typeof proposal.proposal_id !== 'string' || !/^[a-f0-9]{24,64}$/.test(proposal.proposal_id)) throw new Error('Could not detect covered areas. Please try again.');
            lastProposalId = proposal.proposal_id;
            const proposalURL = pngURL(proposal.proposal_png);
            mask = await decodeProposalMask(proposalURL);
            if (!current(token, version)) return;
            rebuildOverlay();
            proposalLoaded = true;
            const proposalVis = proposal.visibility || proposal.metadata?.visibility || null;
            const { tier: coverageTier } = renderCoverageUI(proposalVis);
            const hasRemoval = mask.some(Boolean) || (proposal.metadata?.proposed_mask_pixels ?? 0) > 0;
            if (!hasRemoval) {
                setGenerating(false);
                window.dispatchEvent(new Event('completion:prepared'));
                progress('No covering was detected automatically. Keep your restored image or paint the covered area manually.');
                return;
            }
            if (coverageTier === 'blocked' || proposalVis?.rejected === true) {
                const reason = proposalVis?.rejection_reason
                    || 'Occlusion too high — reliable reconstruction is not possible; face is indistinguishable.';
                setGenerating(false);
                error(reason);
                window.dispatchEvent(new Event('completion:prepared'));
                progress(reason);
                return;
            }
            if (coverageTier === 'caution') {
                setGenerating(false);
                window.dispatchEvent(new Event('completion:prepared'));
                progress(proposal.message || 'Moderate-high occlusion detected. Review and confirm the mask before generating.');
                return;
            }
            const submittedMask = pngBlob(proposalURL);
            progress('Reviewing detected covering.');
            const reviewData = new FormData();
            reviewData.append('session_id', session);
            reviewData.append('mask', submittedMask, 'proposed-mask.png');
            reviewData.append('proposal_id', proposal.proposal_id);
            const reviewResult = await post('/review', reviewData);
            if (!current(token, version)) return;
            if (!(await verifyReviewEcho(submittedMask, reviewResult, token, version))) return;
            progress('Creating an estimate of the covered area. Please keep the app open.');
            const genData = new FormData();
            genData.append('session_id', session);
            genData.append('mask', submittedMask, 'proposed-mask.png');
            genData.append('review_id', reviewResult.review_id);
            genData.append('mask_confirmed', 'true');
            genData.append('visible_confirmed', 'true');
            genData.append('proposal_id', proposal.proposal_id);
            const result = await post('/generate', genData);
            if (!current(token, version)) return;
            await presentResult(fixed, result, hasRemoval, token, version);
        } catch (problem) {
            if (current(token, version)) {
                clearResult();
                setGenerating(false);
                if (proposalLoaded && session && imagePixels) {
                    byId('completion-editor-section').classList.remove('hidden');
                    window.dispatchEvent(new Event('completion:prepared'));
                    error(problem.message);
                    progress('Adjust the selected area and review it before generating.');
                } else {
                    byId('completion-editor-section').classList.add('hidden');
                    window.dispatchEvent(new Event('completion:failed'));
                    error(problem.message);
                    progress('Could not remove covering. You can keep your result or check the error and try again.');
                }
            }
        } finally {
            if (token === operation) setGenerating(false);
            finish(token);
        }
    });
    byId('completion-mask-confirm').addEventListener('change', async () => {
        reviewId = undefined; reviewedMask = undefined; clearResult(); update();
        if (!byId('completion-mask-confirm').checked || busy || !session) return;
        error(''); const token = begin(), version = revision;
        progress('Saving your selected area for this image.');
        try {
            const submittedMask = await maskPNG(mask.slice());
            const data = new FormData(); data.append('session_id', session); data.append('mask', submittedMask, 'reviewed-mask.png');
            if (lastProposalId) data.append('proposal_id', lastProposalId);
            if (!current(token, version)) return;
            const result = await post('/review', data);
            if (!current(token, version)) return;
            if (!(await verifyReviewEcho(submittedMask, result, token, version))) return;
            reviewId = result.review_id; reviewedMask = submittedMask;
            progress('Selection saved.');
        } catch (problem) { if (current(token, version)) { reviewId = undefined; reviewedMask = undefined; byId('completion-mask-confirm').checked = false; error(problem.message); progress('Could not save the area. Adjust it or choose a clearer photo.'); } }
        finally { finish(token); }
    });
    byId('completion-visible-confirm').addEventListener('change', () => { clearResult(); update(); });
    byId('completion-generate').addEventListener('click', async () => {
        if (busy || !session || !reviewId || !reviewedMask || !byId('completion-mask-confirm').checked || !byId('completion-visible-confirm').checked) return;
        error(''); clearResult(); const token = begin(), version = revision, fixed = source, fixedMask = mask.slice(), fixedReview = reviewId, fixedReviewedMask = reviewedMask;
        setGenerating(true);
        progress(mask.some(Boolean) ? 'Creating an estimate of the covered area. Please keep the app open.' : 'No area is selected, so your restored image will stay the same.');
        try {
            const data = new FormData(); data.append('session_id', session); data.append('mask', fixedReviewedMask, 'reviewed-mask.png');
            data.append('review_id', fixedReview); data.append('mask_confirmed', 'true'); data.append('visible_confirmed', 'true');
            if (lastProposalId) data.append('proposal_id', lastProposalId);
            if (!current(token, version)) return;
            const result = await post('/generate', data);
            if (!current(token, version)) return;
            if (!(await presentResult(fixed, result, fixedMask.some(Boolean), token, version))) return;
            // The server consumes a review after one successful generation.
            // Keep this result visible, but require a fresh review for another.
            reviewId = undefined; reviewedMask = undefined;
            byId('completion-mask-confirm').checked = false;
            byId('completion-visible-confirm').checked = false;
        } catch (problem) { if (current(token, version)) { clearResult(); error(problem.message); progress('Covering removal stopped. Your saved files are still available. Check the message before trying again.'); } }
        finally { if (token === operation) setGenerating(false); finish(token); }
    });
    const checkCompletionStatus = async activeSource => {
        if (typeof window.location !== 'object' || !window.location || !/^https?:$/.test(window.location.protocol || '')) return;
        try {
            const response = await fetch(api + '/status', { method: 'GET' });
            if (!response.ok) return;
            const info = await response.json();
            if (source !== activeSource) return;
            if (info && info.available === false) {
                serviceAvailable = false;
                const reason = typeof info.error === 'string' && info.error.trim()
                    ? 'Covering removal is unavailable because required local model files are missing or need attention.'
                    : 'Covering removal is currently unavailable.';
                progress(reason);
                update();
            } else {
                serviceAvailable = true;
                update();
            }
        } catch {
            // Leave Remove covering enabled so clicking surfaces the local connection message.
        }
    };
    window.addEventListener('restoration:completed', event => {
        reset();
        const detail = event.detail;
        try {
            if (!(detail?.originalFile instanceof File) || detail.result?.metadata?.selection !== 'preconditioned_v34_codeformer') throw new Error('The restored image is not available. Please restore the photo first.');
            pngURL(detail.result.result); pngURL(detail.result.original_input);
            source = { originalFile: detail.originalFile, result: detail.result };
            byId('completion-stage').classList.remove('hidden');
            progress('Your result is ready. Removal is optional; keep the image as it is if there is nothing to remove.'); update();
            void checkCompletionStatus(source);
        } catch (problem) { error(problem.message); }
    });
    // Existing restoration invalidations remove/hide its output. Observe only;
    // do not replace its network calls, controls, state or result pixels.
    new MutationObserver(() => {
        if (!source) return;
        const currentSrc = byId('brush-result-output').getAttribute('src');
        const matchesPrimary = currentSrc === source.result.result;
        const matchesFullBg = typeof source.result.full_background_result === 'string'
            && source.result.full_background_result.length > 0
            && currentSrc === source.result.full_background_result;
        if ((!matchesPrimary && !matchesFullBg) || byId('brush-results').classList.contains('hidden')) reset();
    }).observe(byId('brush-results'), { attributes: true, attributeFilter: ['src', 'class'], subtree: true });
    update();
})();
