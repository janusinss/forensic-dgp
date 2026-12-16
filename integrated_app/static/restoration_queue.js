(function (root) {
    'use strict';
    const defaultLimit = 12;
    const defaultLiveLimit = 24;

    const TIER_BASE_SCORE = {
        optimal: 1000,
        advisory: 600,
        out_of_scope_warning: 200,
        hard_blocked: 0,
    };

    const ALIGNMENT_ROUTE_SCORE = {
        aligned_5pt: 120,
        roll_only: 75,
        unaligned_fallback: 20,
    };

    function formatTimestamp(timestampSec) {
        if (typeof timestampSec !== 'number' || !Number.isFinite(timestampSec) || timestampSec < 0) {
            return '';
        }
        const totalTenths = Math.round(timestampSec * 10);
        const mins = Math.floor(totalTenths / 600);
        const secs = (totalTenths % 600) / 10;
        const mm = String(mins).padStart(2, '0');
        const ss = secs < 10 ? `0${secs.toFixed(1)}` : secs.toFixed(1);
        return `${mm}:${ss}`;
    }

    function computeBestFrameScore(metadata) {
        if (!metadata || typeof metadata !== 'object') return 0;
        const oc = metadata.operating_condition || {};
        const tier = String(oc.tier || 'advisory');
        const advCodes = Array.isArray(oc.advisory_codes) ? oc.advisory_codes : [];
        let score = Object.prototype.hasOwnProperty.call(TIER_BASE_SCORE, tier) ? TIER_BASE_SCORE[tier] : 200;
        score -= Math.min(150, 25 * advCodes.length);

        const r1 = metadata.r1_ffhq_alignment;
        const autoDec = metadata.automatic_preparation || {};
        if (r1 && typeof r1 === 'object' && r1.route) {
            score += Object.prototype.hasOwnProperty.call(ALIGNMENT_ROUTE_SCORE, r1.route)
                ? ALIGNMENT_ROUTE_SCORE[r1.route]
                : 40;
        } else if (autoDec.reason === 'clean_control_v34_fast_path') {
            score += 120;
        } else {
            score += 60;
        }

        const blurVar = metadata.output_diagnostics?.before?.blur_variance ?? metadata.quality_signals?.blur_variance;
        if (typeof blurVar === 'number' && Number.isFinite(blurVar)) {
            score += Math.min(80, 20 * Math.log1p(Math.max(0, blurVar)));
        }
        return Math.round(score * 1000) / 1000;
    }

    function rankCompletedItems(items) {
        const completed = (Array.isArray(items) ? items : []).filter(
            item => item && (item.status === 'done' || item.status === 'completed') && item.result && typeof item.result === 'object'
        );
        const scored = completed.map((item, idx) => ({
            item_id: item.item_id ?? item.id,
            order_index: Number.isInteger(item.order_index) ? item.order_index : idx,
            score: computeBestFrameScore(item.result.metadata),
        }));
        scored.sort((a, b) => (b.score - a.score) || (a.order_index - b.order_index));
        return {
            bestItemId: scored.length >= 2 ? scored[0].item_id : null,
            ranking: scored,
        };
    }

    function createQueue(limit = defaultLimit) {
        const items = [];
        let nextId = 0;
        let running = false;
        function idle() {
            if (running) throw new Error('The queue is running.');
        }
        function find(id) {
            const item = items.find(entry => entry.id === id);
            if (!item) throw new Error('This crop is no longer in the queue.');
            return item;
        }
        function addMany(crops) {
            idle();
            if (crops.length > limit - items.length) throw new Error(`The queue holds up to ${limit} crops.`);
            const added = crops.map((crop, index) => ({ ...crop, id: nextId + index + 1, status: 'pending' }));
            nextId += added.length;
            items.push(...added);
            return added.map(item => item.id);
        }
        return {
            get items() { return items.map(item => ({ ...item })); },
            get running() { return running; },
            get full() { return items.length >= limit; },
            get remaining() { return limit - items.length; },
            add(crop) {
                return addMany([crop])[0];
            },
            addMany,
            approve(id, request) {
                idle();
                Object.assign(find(id), { status: 'approved', request, result: undefined });
            },
            skip(id) {
                idle();
                Object.assign(find(id), { status: 'skipped', request: undefined, result: undefined });
            },
            review(id) {
                idle();
                Object.assign(find(id), { status: 'pending', request: undefined, result: undefined });
            },
            remove(id) {
                idle();
                items.splice(items.indexOf(find(id)), 1);
            },
            async run(restore) {
                idle();
                if (items.some(item => item.status === 'pending' || item.status === 'failed')) {
                    throw new Error('Review or skip every crop before running the queue.');
                }
                running = true;
                try {
                    for (const item of items) {
                        if (item.status !== 'approved') continue;
                        item.status = 'running';
                        try {
                            item.result = await restore(item.request, { ...item });
                            item.status = 'completed';
                        } catch (error) {
                            item.status = 'failed';
                            throw error;
                        }
                    }
                } finally {
                    running = false;
                }
            }
        };
    }

    function createLiveQueue(limit = defaultLiveLimit) {
        const staged = [];
        const items = [];
        const listeners = new Set();
        let nextStagedId = 0;
        let nextItemId = 0;
        let runId = null;
        let runStatus = 'idle';
        let activeItemId = null;
        let activeProgress = { active: false, percent: 0, stage: 'idle', label: '' };
        let bestItemId = null;
        let bundleUrl = null;
        let drainPromise = null;
        let executorFn = null;

        function emit() {
            const snap = getSnapshot();
            for (const fn of listeners) {
                try { fn(snap); } catch { /* listener errors do not stall queue */ }
            }
        }

        function recomputeRanking() {
            const ranked = rankCompletedItems(items);
            bestItemId = ranked.bestItemId;
            const scoreMap = new Map(ranked.ranking.map(r => [r.item_id, r.score]));
            for (const it of items) {
                const key = it.item_id;
                it.is_best_frame = bestItemId !== null && key === bestItemId;
                if (scoreMap.has(key)) it.best_frame_score = scoreMap.get(key);
            }
        }

        function updateDerivedStatus() {
            const hasRunning = items.some(it => it.status === 'running');
            const hasQueued = items.some(it => it.status === 'queued');
            const hasDone = items.some(it => it.status === 'done');
            const hasError = items.some(it => it.status === 'error');
            if (hasRunning || hasQueued) runStatus = 'running';
            else if (hasDone && !hasError) runStatus = 'done';
            else if (hasDone && hasError) runStatus = 'completed_with_errors';
            else if (hasError) runStatus = 'error';
            else if (items.length > 0) runStatus = 'cancelled';
            else runStatus = 'idle';
        }

        function getSnapshot() {
            const nonCancelled = items.filter(it => it.status !== 'cancelled');
            const completedCount = items.filter(it => it.status === 'done').length;
            const queuedCount = items.filter(it => it.status === 'queued').length;
            const runningCount = items.filter(it => it.status === 'running').length;
            const errorCount = items.filter(it => it.status === 'error').length;
            return {
                runId,
                status: runStatus,
                active: runStatus === 'running',
                activeItemId,
                activeProgress: { ...activeProgress },
                bestItemId,
                bundleUrl,
                completedCount,
                queuedCount,
                runningCount,
                errorCount,
                totalCount: nonCancelled.length,
                staged: staged.map(entry => ({ ...entry })),
                items: items.map(entry => ({ ...entry })),
            };
        }

        function stage(entry) {
            if (!entry || typeof entry !== 'object') throw new Error('Invalid face entry.');
            if (staged.length >= limit) throw new Error(`The Selected Faces Basket holds up to ${limit} faces.`);
            const item_id = entry.item_id || `staged-${++nextStagedId}`;
            const record = {
                source_type: 'picture',
                frame_index: null,
                timestamp_sec: null,
                face_label: 'Face',
                bbox: null,
                landmarks_5pt: null,
                subject_group: '',
                crop_token: null,
                thumbnail: '',
                precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] },
                ...entry,
                item_id,
            };
            staged.push(record);
            emit();
            return { ...record };
        }

        function unstage(itemId) {
            const idx = staged.findIndex(entry => entry.item_id === itemId);
            if (idx < 0) return false;
            staged.splice(idx, 1);
            emit();
            return true;
        }

        function setSubjectGroup(itemId, group) {
            const entry = staged.find(it => it.item_id === itemId);
            if (!entry) return false;
            entry.subject_group = String(group || '').trim().slice(0, 48);
            emit();
            return true;
        }

        function clearStaged() {
            if (!staged.length) return;
            staged.length = 0;
            emit();
        }

        function enqueue(entries) {
            const list = Array.isArray(entries) ? entries : [entries];
            const activeCount = items.filter(it => it.status !== 'cancelled').length;
            if (activeCount + list.length > limit) {
                throw new Error(`The queue holds up to ${limit} faces.`);
            }
            const added = list.map(entry => {
                const item_id = entry.item_id || `live-${++nextItemId}`;
                const rec = {
                    ...entry,
                    item_id,
                    order_index: items.length,
                    status: 'queued',
                    error: null,
                    result: undefined,
                    is_best_frame: false,
                };
                items.push(rec);
                return rec.item_id;
            });
            updateDerivedStatus();
            emit();
            if (executorFn && !drainPromise) {
                drainPromise = drain();
            }
            return added;
        }

        function removePending(itemId) {
            const entry = items.find(it => it.item_id === itemId);
            if (!entry) throw new Error('Queue item not found.');
            if (entry.status === 'running') throw new Error('Cannot remove an item while it is running.');
            if (entry.status === 'done') throw new Error('Cannot remove a completed item.');
            entry.status = 'cancelled';
            updateDerivedStatus();
            emit();
            return true;
        }

        function cancelPending() {
            let count = 0;
            for (const entry of items) {
                if (entry.status === 'queued') {
                    entry.status = 'cancelled';
                    count++;
                }
            }
            updateDerivedStatus();
            emit();
            return count;
        }

        async function drain() {
            try {
                while (true) {
                    const next = items.find(it => it.status === 'queued');
                    if (!next) break;
                    next.status = 'running';
                    activeItemId = next.item_id;
                    updateDerivedStatus();
                    emit();
                    try {
                        const result = await executorFn({ ...next });
                        next.result = result;
                        next.status = 'done';
                    } catch (err) {
                        next.status = 'error';
                        next.error = err?.message || 'Restoration failed.';
                    } finally {
                        activeItemId = null;
                        recomputeRanking();
                        updateDerivedStatus();
                        emit();
                    }
                }
            } finally {
                drainPromise = null;
                updateDerivedStatus();
                emit();
            }
        }

        function start(executor) {
            if (typeof executor !== 'function') throw new Error('Executor function required.');
            executorFn = executor;
            if (!drainPromise && items.some(it => it.status === 'queued')) {
                drainPromise = drain();
            }
            return drainPromise || Promise.resolve();
        }

        function syncFromServer(serverSnap) {
            if (!serverSnap || typeof serverSnap !== 'object') return;
            const prevResults = new Map(
                items.filter(it => it.result !== undefined).map(it => [it.item_id, it.result])
            );
            runId = serverSnap.run_id || runId;
            runStatus = serverSnap.status || 'idle';
            activeItemId = serverSnap.active_item_id || null;
            if (serverSnap.active_progress && typeof serverSnap.active_progress === 'object') {
                activeProgress = { ...serverSnap.active_progress };
            }
            bestItemId = serverSnap.best_item_id || null;
            bundleUrl = serverSnap.bundle_url || null;
            if (Array.isArray(serverSnap.items)) {
                items.length = 0;
                for (const srvItem of serverSnap.items) {
                    const preserved = srvItem.result !== undefined ? srvItem.result : prevResults.get(srvItem.item_id);
                    items.push({ ...srvItem, result: preserved });
                }
            }
            emit();
        }

        function setItemResult(itemId, result) {
            const entry = items.find(it => it.item_id === itemId);
            if (!entry) return false;
            entry.result = result;
            if (!bestItemId) recomputeRanking();
            emit();
            return true;
        }

        function resetRun() {
            if (runStatus === 'running') throw new Error('Cannot reset an active queue run.');
            runId = null;
            runStatus = 'idle';
            activeItemId = null;
            activeProgress = { active: false, percent: 0, stage: 'idle', label: '' };
            bestItemId = null;
            bundleUrl = null;
            items.length = 0;
            emit();
        }

        return {
            get staged() { return staged.map(entry => ({ ...entry })); },
            get items() { return items.map(entry => ({ ...entry })); },
            get running() { return runStatus === 'running'; },
            get active() { return runStatus === 'running'; },
            get runId() { return runId; },
            get bestItemId() { return bestItemId; },
            get bundleUrl() { return bundleUrl; },
            get snapshot() { return getSnapshot(); },
            stage,
            unstage,
            setSubjectGroup,
            clearStaged,
            enqueue,
            removePending,
            cancelPending,
            start,
            syncFromServer,
            setItemResult,
            resetRun,
            subscribe(fn) {
                listeners.add(fn);
                return () => listeners.delete(fn);
            },
        };
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = {
            createQueue,
            createLiveQueue,
            formatTimestamp,
            computeBestFrameScore,
            rankCompletedItems,
        };
    } else {
        root.createRestorationQueue = createQueue;
        root.createLiveRestorationQueue = createLiveQueue;
        root.restorationQueueLimit = defaultLimit;
        root.formatQueueTimestamp = formatTimestamp;
        root.computeBestFrameScore = computeBestFrameScore;
        root.rankCompletedQueueItems = rankCompletedItems;
    }
})(globalThis);
