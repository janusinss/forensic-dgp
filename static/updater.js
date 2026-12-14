/* Forensic DGP In-App Update Center Controller
   Strict CSP compliant: CSS classes and native progress attributes only; textContent only. */
(() => {
    'use strict';

    window.dgpUpdaterManaged = true;

    const PREFS_KEY = 'dgp_updater_prefs_v1';
    const SNOOZE_MS = 24 * 60 * 60 * 1000;
    const POLL_FALLBACK_MS = 500;
    const RECONNECT_POLL_MS = 1000;
    const RECONNECT_TIMEOUT_MS = 90000;
    const SHA256_RE = /^[0-9a-f]{64}$/i;

    async function safeReadJson(resp, fallback = null) {
        try {
            return await resp.json();
        } catch {
            return fallback;
        }
    }

    const ACTIVE_STATES = new Set([
        'checking', 'preflight', 'downloading', 'verifying', 'installing', 'restarting',
    ]);
    const CANCELLABLE_STATES = new Set([
        'checking', 'preflight', 'downloading', 'verifying', 'ready_to_install',
    ]);

    const byId = id => document.getElementById(id);

    const endpoints = (() => {
        const bridgeEndpoints = window.dgpUpdaterBridge && window.dgpUpdaterBridge.endpoints;
        return {
            version: (bridgeEndpoints && bridgeEndpoints.version) || '/app/version',
            status: (bridgeEndpoints && bridgeEndpoints.status) || '/app/update/status',
            events: (bridgeEndpoints && bridgeEndpoints.events) || '/app/update/events',
            check: (bridgeEndpoints && bridgeEndpoints.check) || '/app/update/check',
            install: (bridgeEndpoints && bridgeEndpoints.install) || '/app/update/install',
            cancel: (bridgeEndpoints && bridgeEndpoints.cancel) || '/app/update/cancel',
        };
    })();

    // Pure formatting helpers (exported on window.dgpUpdater for tests)
    function formatBytes(bytes) {
        if (bytes === null || bytes === undefined || !Number.isFinite(Number(bytes)) || Number(bytes) < 0) {
            return '—';
        }
        const n = Number(bytes);
        if (n < 1024) return `${Math.round(n)} B`;
        if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
        if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MiB`;
        return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
    }

    function formatSpeed(bps) {
        if (!Number.isFinite(Number(bps)) || Number(bps) <= 0) return '';
        return `${formatBytes(Number(bps))}/s`;
    }

    function formatEta(seconds) {
        if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds)) || Number(seconds) < 0) {
            return '';
        }
        const totalSec = Math.ceil(Number(seconds));
        if (totalSec <= 0) return '0s';
        if (totalSec < 60) return `${totalSec}s`;
        if (totalSec < 3600) {
            const mins = Math.floor(totalSec / 60);
            const secs = totalSec % 60;
            return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
        }
        const hrs = Math.floor(totalSec / 3600);
        const mins = Math.floor((totalSec % 3600) / 60);
        return mins > 0 ? `${hrs}h ${mins}m` : `${hrs}h`;
    }

    function formatTelemetry(progress) {
        if (!progress || typeof progress !== 'object') return '';
        const parts = [];
        const dl = Number(progress.downloaded_bytes);
        const total = progress.total_bytes !== null && progress.total_bytes !== undefined
            ? Number(progress.total_bytes)
            : null;
        const pct = progress.percent !== null && progress.percent !== undefined && Number.isFinite(Number(progress.percent))
            ? Number(progress.percent)
            : (total && total > 0 && Number.isFinite(dl) ? (dl / total) * 100 : null);

        if (Number.isFinite(dl) && total && total > 0) {
            const pctStr = pct !== null ? ` (${Math.max(0, Math.min(100, pct)).toFixed(1)}%)` : '';
            parts.push(`${formatBytes(dl)} / ${formatBytes(total)}${pctStr}`);
        } else if (Number.isFinite(dl) && dl > 0) {
            parts.push(formatBytes(dl));
        }

        const speedStr = formatSpeed(progress.speed_bps);
        if (speedStr) parts.push(speedStr);

        const etaStr = formatEta(progress.eta_seconds);
        if (etaStr && (pct === null || pct < 100)) parts.push(`ETA ${etaStr}`);

        return parts.join(' · ');
    }

    function modeLabel(mode) {
        if (mode === 'desktop_installer') return 'Desktop Installer';
        if (mode === 'reload') return 'Bundle Reload';
        if (mode === 'standalone_installer') return 'Standalone Setup';
        return 'Local App';
    }

    function loadPrefs() {
        const defaults = {
            autoCheck: true,
            snoozedUntil: 0,
            skippedVersion: null,
            dismissedResultKey: null,
        };
        try {
            if (typeof localStorage === 'undefined' || !localStorage) return defaults;
            const raw = localStorage.getItem(PREFS_KEY);
            if (!raw) return defaults;
            const parsed = JSON.parse(raw);
            return {
                autoCheck: typeof parsed.autoCheck === 'boolean' ? parsed.autoCheck : true,
                snoozedUntil: Number.isFinite(Number(parsed.snoozedUntil)) ? Number(parsed.snoozedUntil) : 0,
                skippedVersion: typeof parsed.skippedVersion === 'string' && parsed.skippedVersion ? parsed.skippedVersion : null,
                dismissedResultKey: typeof parsed.dismissedResultKey === 'string' && parsed.dismissedResultKey ? parsed.dismissedResultKey : null,
            };
        } catch {
            return defaults;
        }
    }

    function savePrefs(prefs) {
        try {
            if (typeof localStorage !== 'undefined' && localStorage) {
                localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
            }
        } catch {
            // Ignore storage quota or private-mode errors.
        }
    }

    function resultKeyFor(lastResult) {
        if (!lastResult || typeof lastResult !== 'object') return null;
        return [
            lastResult.status || '',
            lastResult.target_version || '',
            lastResult.installed_version || '',
            lastResult.exit_code !== undefined ? String(lastResult.exit_code) : '',
            lastResult.timestamp || '',
        ].join(':');
    }

    const state = {
        prefs: loadPrefs(),
        snapshot: null,
        sessionDismissedVersion: null,
        sessionDismissedBanner: false,
        manualCheckActive: false,
        requestInFlight: false,
        eventSource: null,
        pollTimer: null,
        reconnecting: false,
        reconnectTimer: null,
        reconnectTimedOut: false,
        reconnectMessage: '',
        preInstallInstanceId: null,
        targetVersion: '',
        sawConnectionDrop: false,
        copyStatusTimer: null,
    };

    // DOM refs
    const dom = {
        prompt: byId('app-update-prompt'),
        promptBadge: byId('app-update-prompt-badge'),
        promptText: byId('app-update-prompt-text'),
        bannerProgress: byId('app-update-banner-progress'),
        installBtn: byId('app-install-update'),
        detailsBtn: byId('app-update-details'),
        snoozeBtn: byId('app-update-snooze'),
        dismissBtn: byId('app-update-dismiss'),

        menuContainer: byId('app-menu-container'),
        menuButton: byId('app-menu-button'),
        menuIndicator: byId('app-menu-indicator'),
        menuDropdown: byId('app-menu-dropdown'),
        menuVersion: byId('app-menu-version'),
        menuStatePill: byId('app-menu-state-pill'),
        menuItems: byId('app-menu-items'),
        checkBtn: byId('app-check-update'),
        openCenterBtn: byId('app-open-update-center'),
        autoCheckBtn: byId('app-toggle-autocheck'),
        aboutBtn: byId('app-open-about'),
        updateStatus: byId('app-update-status'),

        aboutDialog: byId('about-dialog'),

        dialog: byId('app-update-dialog'),
        stepper: byId('app-update-stepper'),
        stageSummary: byId('app-update-stage-summary'),
        progressBar: byId('app-update-progress-bar'),
        telemetryText: byId('app-update-telemetry-text'),
        cacheBadge: byId('app-update-cache-badge'),
        lastResultBox: byId('app-update-last-result'),
        lastResultTitle: byId('app-update-last-result-title'),
        lastResultBody: byId('app-update-last-result-body'),
        lastResultLog: byId('app-update-last-result-log'),
        errorBox: byId('app-update-error-box'),
        errorText: byId('app-update-error-text'),
        busyWarning: byId('app-update-busy-warning'),
        busyText: byId('app-update-busy-text'),
        forceConfirm: byId('app-update-force-confirm'),
        releaseCard: byId('app-update-release-card'),
        currentVersion: byId('app-update-current-version'),
        targetVersionEl: byId('app-update-target-version'),
        modeBadge: byId('app-update-mode-badge'),
        pillOffline: byId('app-update-pill-offline'),
        pillPreview: byId('app-update-pill-preview'),
        pillSigned: byId('app-update-pill-signed'),
        filename: byId('app-update-filename'),
        size: byId('app-update-size'),
        sha256: byId('app-update-sha256'),
        copyShaBtn: byId('app-copy-sha256'),
        copyShaStatus: byId('app-copy-sha256-status'),
        notesBlock: byId('app-update-notes-block'),
        notes: byId('app-update-notes'),
        dialogCheck: byId('app-dialog-check'),
        dialogStage: byId('app-dialog-stage'),
        dialogInstall: byId('app-dialog-install'),
        dialogCancel: byId('app-dialog-cancel'),
        dialogSkip: byId('app-dialog-skip'),
    };

    function getBusyInfo() {
        const bridge = window.dgpUpdaterBridge;
        const clientBusy = Boolean(bridge && typeof bridge.isBusy === 'function' && bridge.isBusy());
        const clientHasInput = Boolean(bridge && typeof bridge.hasActiveInput === 'function' && bridge.hasActiveInput());
        const serverBusy = Boolean(state.snapshot && state.snapshot.busy);
        return {
            isBusy: clientBusy || serverBusy,
            hasActiveInput: clientHasInput,
            needsRestartGuard: clientBusy || serverBusy || clientHasInput,
        };
    }

    function setMenuOpen(open, focusTarget = null) {
        if (!dom.menuDropdown || !dom.menuButton) return;
        dom.menuDropdown.classList.toggle('hidden', !open);
        dom.menuButton.setAttribute('aria-expanded', open ? 'true' : 'false');
        if (open && dom.menuItems) {
            const items = getEnabledMenuItems();
            if (items.length > 0) {
                const target = focusTarget === 'last' ? items[items.length - 1] : items[0];
                target.focus?.();
            }
        }
    }

    function getEnabledMenuItems() {
        if (!dom.menuItems) return [];
        return [...dom.menuItems.querySelectorAll('[role="menuitem"], [role="menuitemcheckbox"]')]
            .filter(item => !item.disabled && !item.classList.contains('hidden'));
    }

    function setMenuStatus(message, isError = false) {
        if (!dom.updateStatus) return;
        dom.updateStatus.textContent = message || '';
        dom.updateStatus.classList.toggle('is-error', Boolean(isError));
        dom.updateStatus.classList.toggle('hidden', !message);
    }

    function openUpdateDialog() {
        setMenuOpen(false);
        render();
        if (dom.dialog && !dom.dialog.open) {
            if (typeof dom.dialog.showModal === 'function') {
                dom.dialog.showModal();
            } else {
                dom.dialog.open = true;
                dom.dialog.setAttribute('open', '');
            }
        }
    }

    function closeUpdateDialog() {
        if (dom.dialog && dom.dialog.open) {
            if (typeof dom.dialog.close === 'function') {
                dom.dialog.close();
            } else {
                dom.dialog.open = false;
                dom.dialog.removeAttribute('open');
            }
        }
    }

    function openAboutDialog() {
        setMenuOpen(false);
        if (!dom.aboutDialog) return;
        const snap = state.snapshot;
        const ver = snap && snap.current_version ? `v${snap.current_version}` : 'local build';
        const mode = snap && snap.mode ? modeLabel(snap.mode) : 'Local App';
        let verNode = byId('about-app-version');
        if (!verNode) {
            verNode = document.createElement('p');
            verNode.id = 'about-app-version';
            verNode.className = 'about-app-version';
            const closeBtn = dom.aboutDialog.querySelector('[data-close-dialog]');
            if (closeBtn && typeof dom.aboutDialog.insertBefore === 'function') {
                dom.aboutDialog.insertBefore(verNode, closeBtn);
            } else {
                dom.aboutDialog.appendChild(verNode);
            }
        }
        verNode.textContent = `Forensic DGP ${ver} · Update mode: ${mode}`;
        if (!dom.aboutDialog.open) {
            if (typeof dom.aboutDialog.showModal === 'function') {
                dom.aboutDialog.showModal();
            } else {
                dom.aboutDialog.open = true;
                dom.aboutDialog.setAttribute('open', '');
            }
        }
    }

    function setProgressElement(el, snapState, progress) {
        if (!el) return;
        const isDeterminate = progress && (
            (progress.percent !== null && progress.percent !== undefined && Number.isFinite(Number(progress.percent))) ||
            (progress.total_bytes && Number(progress.total_bytes) > 0 && Number.isFinite(Number(progress.downloaded_bytes)))
        );
        if (snapState === 'downloading' && isDeterminate) {
            const pct = progress.percent !== null && progress.percent !== undefined && Number.isFinite(Number(progress.percent))
                ? Number(progress.percent)
                : (Number(progress.downloaded_bytes) / Number(progress.total_bytes)) * 100;
            const scaled = Math.max(0, Math.min(1000, Math.round(pct * 10)));
            el.max = 1000;
            el.value = scaled;
            el.setAttribute('max', '1000');
            el.setAttribute('value', String(scaled));
            return;
        }
        if (snapState === 'verifying' || snapState === 'ready_to_install' || snapState === 'completed') {
            el.max = 1000;
            el.value = 1000;
            el.setAttribute('max', '1000');
            el.setAttribute('value', '1000');
            return;
        }
        if (snapState === 'cancelled' && isDeterminate) {
            const pct = progress.percent !== null && progress.percent !== undefined
                ? Number(progress.percent)
                : (Number(progress.downloaded_bytes) / Number(progress.total_bytes)) * 100;
            const scaled = Math.max(0, Math.min(1000, Math.round(pct * 10)));
            el.max = 1000;
            el.value = scaled;
            el.setAttribute('max', '1000');
            el.setAttribute('value', String(scaled));
            return;
        }
        if (snapState === 'checking' || snapState === 'preflight' || snapState === 'installing' || snapState === 'restarting') {
            el.removeAttribute('value');
            return;
        }
        el.max = 1000;
        el.value = 0;
        el.setAttribute('max', '1000');
        el.setAttribute('value', '0');
    }

    function updateStepper(snapState) {
        if (!dom.stepper) return;
        const steps = dom.stepper.querySelectorAll('li[data-stage]');
        const stageMap = {
            idle: -1,
            checking: 0,
            up_to_date: 0,
            update_available: 0,
            preflight: 1,
            downloading: 2,
            cancelled: 2,
            verifying: 3,
            ready_to_install: 3,
            installing: 4,
            restarting: 4,
            completed: 5,
            error: -2,
        };
        const currentIdx = stageMap[snapState] !== undefined ? stageMap[snapState] : -1;

        steps.forEach((li, idx) => {
            li.classList.remove('is-complete', 'is-current', 'is-upcoming', 'is-error');
            li.removeAttribute('aria-current');

            if (snapState === 'completed') {
                li.classList.add('is-complete');
            } else if (snapState === 'up_to_date' || snapState === 'update_available') {
                if (idx === 0) li.classList.add('is-complete');
                else li.classList.add('is-upcoming');
            } else if (snapState === 'ready_to_install') {
                if (idx <= 3) li.classList.add('is-complete');
                else {
                    li.classList.add('is-current');
                    li.setAttribute('aria-current', 'step');
                }
            } else if (snapState === 'error') {
                if (idx === 0) li.classList.add('is-error');
                else li.classList.add('is-upcoming');
            } else if (currentIdx >= 0) {
                if (idx < currentIdx) {
                    li.classList.add('is-complete');
                } else if (idx === currentIdx) {
                    li.classList.add('is-current');
                    li.setAttribute('aria-current', 'step');
                } else {
                    li.classList.add('is-upcoming');
                }
            } else {
                li.classList.add('is-upcoming');
            }
        });
    }

    function shouldSuppressAutoBanner(latestVersion) {
        if (state.manualCheckActive) return false;
        if (state.sessionDismissedBanner) return true;
        if (latestVersion && state.sessionDismissedVersion === latestVersion) return true;
        if (latestVersion && state.prefs.skippedVersion === latestVersion) return true;
        if (state.prefs.snoozedUntil && Date.now() < state.prefs.snoozedUntil) return true;
        return false;
    }

    function renderBanner(snap) {
        if (!dom.prompt) return;

        const snapState = snap ? snap.state : 'idle';
        const latest = (snap && (snap.latest_version || (snap.manifest && snap.manifest.version))) || '';
        const mode = (snap && snap.mode) || 'desktop_installer';
        const progress = (snap && snap.progress) || null;
        const manifest = (snap && snap.manifest) || null;
        const lastResult = (snap && snap.last_install_result) || null;
        const resultKey = resultKeyFor(lastResult);
        const showLastResult = Boolean(lastResult && resultKey && state.prefs.dismissedResultKey !== resultKey && !state.sessionDismissedBanner);

        dom.prompt.classList.remove('is-success', 'is-error', 'is-active');

        const isActiveTransfer = ACTIVE_STATES.has(snapState) && snapState !== 'checking';
        const isUpdateReady = Boolean(snap && (snap.update_available || snapState === 'update_available' || snapState === 'ready_to_install' || snapState === 'cancelled'));

        let visible = false;
        let badgeLabel = 'Update';
        let text = '';
        let showMiniProgress = false;
        let showInstall = false;
        let installLabel = 'Install Update';
        let installDisabled = false;
        let showSnooze = false;
        let showDismiss = true;

        if (state.reconnectTimedOut) {
            visible = true;
            badgeLabel = 'Restart Pending';
            text = state.reconnectMessage || 'Restart timed out in this tab. The desktop app reopens automatically, or reload this page.';
            showInstall = true;
            installLabel = 'Retry';
            installDisabled = false;
        } else if (state.reconnecting || snapState === 'restarting' || snapState === 'installing') {
            visible = true;
            dom.prompt.classList.add('is-active');
            badgeLabel = snapState === 'restarting' || state.reconnecting ? 'Restarting' : 'Installing';
            text = state.sawConnectionDrop
                ? `Waiting for Forensic DGP ${latest ? `v${latest} ` : ''}to come back online…`
                : `Installing update ${latest ? `v${latest} ` : ''}and restarting…`;
            showMiniProgress = true;
            showInstall = true;
            installLabel = 'Installing…';
            installDisabled = true;
            showDismiss = false;
        } else if (isActiveTransfer) {
            visible = true;
            dom.prompt.classList.add('is-active');
            badgeLabel = snapState === 'verifying' ? 'Verifying' : snapState === 'preflight' ? 'Preparing' : 'Downloading';
            const tele = formatTelemetry(progress);
            text = snapState === 'downloading'
                ? `Downloading v${latest}${tele ? ` · ${tele}` : ''}`
                : snapState === 'verifying'
                    ? `Verifying SHA-256 checksum for v${latest}…`
                    : `Preparing update v${latest}…`;
            showMiniProgress = true;
            showInstall = true;
            installLabel = 'View Progress';
            installDisabled = false;
            showDismiss = false;
        } else if (showLastResult && lastResult.status === 'failed') {
            visible = true;
            dom.prompt.classList.add('is-error');
            badgeLabel = 'Update Failed';
            text = `Previous update v${lastResult.target_version || latest || 'unknown'} failed — View diagnostics`;
            showInstall = isUpdateReady;
            installLabel = 'Retry';
            showSnooze = false;
            showDismiss = true;
        } else if (showLastResult && lastResult.status === 'succeeded' && !isUpdateReady) {
            visible = true;
            dom.prompt.classList.add('is-success');
            badgeLabel = 'Updated';
            text = `Updated to v${lastResult.installed_version || lastResult.target_version || snap.current_version}`;
            showInstall = false;
            showSnooze = false;
            showDismiss = true;
        } else if (snapState === 'error' && snap && snap.error) {
            visible = !state.sessionDismissedBanner;
            dom.prompt.classList.add('is-error');
            badgeLabel = 'Update Error';
            text = snap.error.message || 'Update operation failed.';
            showInstall = true;
            installLabel = snap.update_available === true ? 'Retry' : 'Retry Check';
            showDismiss = true;
        } else if (snapState === 'completed' && mode === 'standalone_installer') {
            visible = !state.sessionDismissedBanner;
            dom.prompt.classList.add('is-success');
            badgeLabel = 'Setup Ready';
            text = `Verified setup wizard for v${latest} launched from local cache.`;
            showInstall = false;
            showDismiss = true;
        } else if (isUpdateReady && !shouldSuppressAutoBanner(latest)) {
            visible = true;
            const sizeStr = manifest && manifest.bytes ? ` · ${formatBytes(manifest.bytes)}` : '';
            if (snapState === 'cancelled') {
                badgeLabel = 'Paused';
                const tele = formatTelemetry(progress);
                text = `Update ${latest} download paused${tele ? ` · ${tele}` : ''}`;
                installLabel = 'Resume Download';
            } else if (snapState === 'ready_to_install') {
                badgeLabel = 'Ready';
                text = `Update ${latest} verified and ready${sizeStr}`;
                installLabel = mode === 'standalone_installer' ? 'Launch Setup' : 'Install Update';
            } else {
                badgeLabel = 'Update';
                text = `Update ${latest} available${sizeStr}`;
                installLabel = mode === 'standalone_installer' ? 'Download Setup' : 'Install Update';
            }
            showInstall = true;
            showSnooze = true;
            showDismiss = true;
        }

        dom.prompt.classList.toggle('hidden', !visible);
        if (dom.promptBadge) dom.promptBadge.textContent = badgeLabel;
        if (dom.promptText) dom.promptText.textContent = text;
        if (dom.bannerProgress) {
            dom.bannerProgress.classList.toggle('hidden', !showMiniProgress);
            setProgressElement(dom.bannerProgress, snapState, progress);
        }
        if (dom.installBtn) {
            dom.installBtn.classList.toggle('hidden', !showInstall);
            dom.installBtn.textContent = installLabel;
            dom.installBtn.disabled = Boolean(installDisabled || state.requestInFlight);
        }
        if (dom.snoozeBtn) {
            dom.snoozeBtn.classList.toggle('hidden', !showSnooze);
        }
        if (dom.dismissBtn) {
            dom.dismissBtn.classList.toggle('hidden', !showDismiss);
        }
    }

    function renderMenu(snap) {
        const currentVer = snap && snap.current_version ? snap.current_version : '';
        const snapState = snap ? snap.state : 'idle';
        const latest = (snap && (snap.latest_version || (snap.manifest && snap.manifest.version))) || '';
        const progress = snap && snap.progress;

        if (dom.menuVersion) {
            dom.menuVersion.textContent = currentVer ? `Forensic DGP v${currentVer}` : 'Forensic DGP';
        }

        if (dom.autoCheckBtn) {
            dom.autoCheckBtn.setAttribute('aria-checked', state.prefs.autoCheck ? 'true' : 'false');
        }

        if (dom.checkBtn) {
            const isActive = (ACTIVE_STATES.has(snapState) && !state.reconnectTimedOut) || state.reconnecting;
            dom.checkBtn.disabled = Boolean(state.requestInFlight || isActive);
        }

        let pillText = 'Ready';
        let indicatorClass = '';
        let showIndicator = false;

        if (snapState === 'checking') {
            pillText = 'Checking…';
            indicatorClass = 'is-active';
            showIndicator = true;
        } else if (snapState === 'downloading') {
            const pct = progress && Number.isFinite(Number(progress.percent)) ? Math.round(Number(progress.percent)) : null;
            pillText = pct !== null ? `Downloading ${pct}%` : 'Downloading…';
            indicatorClass = 'is-active';
            showIndicator = true;
        } else if (snapState === 'preflight' || snapState === 'verifying' || snapState === 'installing' || snapState === 'restarting' || state.reconnecting) {
            pillText = snapState === 'restarting' || state.reconnecting ? 'Restarting' : 'Updating…';
            indicatorClass = 'is-active';
            showIndicator = true;
        } else if (snapState === 'ready_to_install') {
            pillText = `Ready v${latest}`;
            indicatorClass = 'is-available';
            showIndicator = true;
        } else if (snapState === 'update_available' || (snap && snap.update_available)) {
            pillText = `Update ${latest}`;
            indicatorClass = 'is-available';
            showIndicator = true;
        } else if (snapState === 'error' || (snap && snap.last_install_result && snap.last_install_result.status === 'failed')) {
            pillText = 'Attention';
            indicatorClass = 'is-error';
            showIndicator = true;
        } else if (snapState === 'up_to_date') {
            pillText = 'Up to date';
        } else if (snapState === 'cancelled') {
            pillText = 'Paused';
            indicatorClass = 'is-available';
            showIndicator = true;
        } else if (snapState === 'completed') {
            pillText = 'Updated';
            indicatorClass = 'is-success';
            showIndicator = false;
        }

        if (dom.menuStatePill) {
            dom.menuStatePill.textContent = pillText;
            dom.menuStatePill.classList.remove('is-available', 'is-active', 'is-error', 'is-success');
            if (indicatorClass) dom.menuStatePill.classList.add(indicatorClass);
        }

        if (dom.menuIndicator) {
            dom.menuIndicator.classList.remove('is-available', 'is-active', 'is-error', 'is-success');
            dom.menuIndicator.classList.toggle('hidden', !showIndicator);
            if (indicatorClass) dom.menuIndicator.classList.add(indicatorClass);
        }
    }

    function renderDialog(snap) {
        if (!dom.dialog) return;

        const snapState = snap ? snap.state : 'idle';
        const mode = (snap && snap.mode) || 'desktop_installer';
        const currentVer = (snap && snap.current_version) || '—';
        const manifest = (snap && snap.manifest) || null;
        const latest = (snap && (snap.latest_version || (manifest && manifest.version))) || '';
        const progress = (snap && snap.progress) || null;
        const hasUpdate = Boolean(
            snap &&
            snapState !== 'up_to_date' &&
            snapState !== 'completed' &&
            (snap.update_available === true || snapState === 'update_available' || snapState === 'ready_to_install' || snapState === 'cancelled')
        );
        const busyInfo = getBusyInfo();
        const isStandalone = mode === 'standalone_installer';
        const isStaged = Boolean(snapState === 'ready_to_install' || (snap && snap.cached_installer_path));
        const isRunning = (ACTIVE_STATES.has(snapState) && !state.reconnectTimedOut) || state.reconnecting;

        updateStepper(snapState);
        setProgressElement(dom.progressBar, snapState, progress);

        // Stage summary
        let summary = 'Select Check Now to query the latest Forensic DGP release.';
        if (state.reconnectTimedOut) {
            summary = state.reconnectMessage;
        } else if (state.reconnecting || snapState === 'restarting') {
            summary = state.sawConnectionDrop
                ? 'Server stopped for upgrade. Waiting for the new Forensic DGP instance to start…'
                : 'Handing off to installer and waiting for restart…';
        } else if (snapState === 'checking') {
            summary = 'Checking release manifest…';
        } else if (snapState === 'up_to_date') {
            summary = `Forensic DGP v${currentVer} is up to date.`;
        } else if (snapState === 'update_available') {
            summary = `Forensic DGP v${latest} is available (currently v${currentVer}).`;
        } else if (snapState === 'preflight') {
            summary = 'Checking local disk space and staging directory…';
        } else if (snapState === 'downloading') {
            summary = `Downloading Forensic DGP v${latest}…`;
        } else if (snapState === 'verifying') {
            summary = 'Verifying package SHA-256 integrity…';
        } else if (snapState === 'ready_to_install') {
            summary = isStandalone
                ? `Verified setup executable v${latest} is staged locally. Launch the setup wizard when ready.`
                : `Update v${latest} is downloaded, SHA-256 verified, and ready to install.`;
        } else if (snapState === 'installing') {
            summary = 'Launching verified update handoff…';
        } else if (snapState === 'cancelled') {
            summary = 'Download cancelled. Partial bytes were kept so you can resume without restarting from zero.';
        } else if (snapState === 'completed') {
            summary = isStandalone
                ? `Verified setup wizard for v${latest} was launched from local cache.`
                : `Update v${latest} completed.`;
        } else if (snapState === 'error') {
            summary = (snap && snap.error && snap.error.message) || 'Update error occurred.';
        }

        if (dom.stageSummary) dom.stageSummary.textContent = summary;

        // Telemetry & cache/resume badge
        if (dom.telemetryText) {
            dom.telemetryText.textContent = formatTelemetry(progress);
        }
        if (dom.cacheBadge) {
            let badgeMsg = '';
            if (progress && progress.cache_hit) {
                badgeMsg = 'Verified from local cache';
            } else if (progress && Number(progress.resumed_from_bytes) > 0) {
                badgeMsg = `Resumed from ${formatBytes(progress.resumed_from_bytes)}`;
            }
            dom.cacheBadge.textContent = badgeMsg;
            dom.cacheBadge.classList.toggle('hidden', !badgeMsg);
        }

        // Last install result diagnostics
        const lastResult = snap && snap.last_install_result;
        if (dom.lastResultBox) {
            const hasLast = Boolean(lastResult && typeof lastResult === 'object');
            dom.lastResultBox.classList.toggle('hidden', !hasLast);
            dom.lastResultBox.classList.remove('is-success', 'is-error');
            if (hasLast) {
                const failed = lastResult.status === 'failed';
                dom.lastResultBox.classList.add(failed ? 'is-error' : 'is-success');
                if (dom.lastResultTitle) {
                    dom.lastResultTitle.textContent = failed
                        ? `Previous update v${lastResult.target_version || ''} failed (exit code ${lastResult.exit_code ?? 'unknown'})`
                        : `Last update succeeded (v${lastResult.installed_version || lastResult.target_version || currentVer})`;
                }
                if (dom.lastResultBody) {
                    dom.lastResultBody.textContent = failed
                        ? (lastResult.log_path ? `Installer log saved at: ${lastResult.log_path}. Cached package was retained for fast retry.` : 'Cached package was retained for fast retry.')
                        : `Upgraded from v${lastResult.previous_version || '—'} to v${lastResult.installed_version || lastResult.target_version || currentVer}.`;
                }
                if (dom.lastResultLog) {
                    const excerpt = lastResult.log_excerpt ? String(lastResult.log_excerpt).trim() : '';
                    dom.lastResultLog.textContent = excerpt;
                    dom.lastResultLog.classList.toggle('hidden', !excerpt);
                }
            }
        }

        // Error box (suppressed during expected restart connection drops)
        if (dom.errorBox && dom.errorText) {
            const showErr = Boolean(!state.reconnecting && snapState === 'error' && snap && snap.error && snap.error.message);
            dom.errorBox.classList.toggle('hidden', !showErr);
            if (showErr) {
                const retryHint = snap.error.retry_after ? ` (Retry after ${snap.error.retry_after}s)` : '';
                dom.errorText.textContent = `${snap.error.message}${retryHint}`;
            } else {
                dom.errorText.textContent = '';
            }
        }

        // Busy guard warning
        const showBusyGuard = Boolean(busyInfo.needsRestartGuard && !isStandalone && hasUpdate && !isRunning);
        if (dom.busyWarning) {
            dom.busyWarning.classList.toggle('hidden', !showBusyGuard);
        }

        // Release & integrity card
        if (dom.currentVersion) dom.currentVersion.textContent = `v${currentVer}`;
        if (dom.targetVersionEl) dom.targetVersionEl.textContent = (latest && snapState !== 'up_to_date') ? `v${latest}` : 'Up to date';
        if (dom.modeBadge) dom.modeBadge.textContent = modeLabel(mode);
        if (dom.pillOffline) dom.pillOffline.classList.toggle('hidden', !(manifest && manifest.offline));
        if (dom.pillPreview) dom.pillPreview.classList.toggle('hidden', !(manifest && manifest.preview));
        if (dom.pillSigned) {
            const hasManifest = Boolean(manifest);
            dom.pillSigned.classList.toggle('hidden', !hasManifest);
            if (hasManifest) {
                dom.pillSigned.textContent = manifest.signed ? 'Signed' : 'Unsigned';
            }
        }
        if (dom.filename) dom.filename.textContent = (manifest && manifest.filename) || '—';
        if (dom.size) dom.size.textContent = manifest && manifest.bytes ? formatBytes(manifest.bytes) : '—';
        if (dom.sha256) dom.sha256.textContent = (manifest && manifest.sha256) || '—';
        if (dom.copyShaBtn) {
            const validSha = Boolean(manifest && typeof manifest.sha256 === 'string' && SHA256_RE.test(manifest.sha256));
            dom.copyShaBtn.disabled = !validSha;
        }
        if (dom.notesBlock && dom.notes) {
            const noteText = manifest && manifest.notes ? String(manifest.notes).trim() : '';
            dom.notes.textContent = noteText;
            dom.notesBlock.classList.toggle('hidden', !noteText);
        }

        // Action buttons
        if (dom.dialogCheck) {
            dom.dialogCheck.disabled = Boolean(state.requestInFlight || isRunning);
        }

        const canCancel = Boolean(
            snap &&
            snap.can_cancel &&
            CANCELLABLE_STATES.has(snapState) &&
            snapState !== 'ready_to_install'
        );
        if (dom.dialogCancel) {
            dom.dialogCancel.classList.toggle('hidden', !canCancel);
            dom.dialogCancel.disabled = Boolean(state.requestInFlight);
        }

        if (dom.dialogStage) {
            const hideStage = !hasUpdate || isStaged || isStandalone;
            dom.dialogStage.classList.toggle('hidden', hideStage);
            dom.dialogStage.disabled = Boolean(state.requestInFlight || isRunning);
            dom.dialogStage.textContent = showBusyGuard ? 'Download Only (Install Later)' : 'Download & Stage';
        }

        if (dom.dialogInstall) {
            dom.dialogInstall.classList.toggle('hidden', !hasUpdate);
            const forceChecked = Boolean(dom.forceConfirm && dom.forceConfirm.checked);
            let label = 'Install & Restart';
            if (isStandalone) {
                label = isStaged ? 'Launch Verified Setup Wizard' : 'Download & Verify Setup';
            } else if (snapState === 'cancelled') {
                label = 'Resume Download';
            } else if (snapState === 'error') {
                label = 'Retry Update';
            } else if (showBusyGuard && forceChecked) {
                label = 'Force Install & Restart';
            }
            dom.dialogInstall.textContent = label;
            dom.dialogInstall.disabled = Boolean(
                state.requestInFlight ||
                (isRunning && !state.reconnectTimedOut) ||
                (!hasUpdate)
            );
        }

        if (dom.dialogSkip) {
            const showSkip = Boolean(hasUpdate && latest && !isRunning);
            dom.dialogSkip.classList.toggle('hidden', !showSkip);
            dom.dialogSkip.textContent = state.prefs.skippedVersion === latest ? 'Version Skipped' : 'Skip This Version';
            dom.dialogSkip.disabled = Boolean(state.prefs.skippedVersion === latest);
        }
    }

    function render() {
        renderMenu(state.snapshot);
        renderBanner(state.snapshot);
        renderDialog(state.snapshot);
    }

    function applySnapshot(nextSnap) {
        if (!nextSnap || typeof nextSnap !== 'object') return;
        const prevSeq = state.snapshot && Number.isFinite(state.snapshot.seq) ? state.snapshot.seq : -1;
        const nextSeq = Number.isFinite(nextSnap.seq) ? nextSnap.seq : prevSeq + 1;
        // Ignore stale out-of-order SSE/poll frames from the same server instance.
        if (
            state.snapshot &&
            nextSnap.instance_id &&
            state.snapshot.instance_id === nextSnap.instance_id &&
            nextSeq < prevSeq
        ) {
            return;
        }
        state.snapshot = nextSnap;
        if (nextSnap.latest_version) {
            state.targetVersion = nextSnap.latest_version;
        } else if (nextSnap.manifest && nextSnap.manifest.version) {
            state.targetVersion = nextSnap.manifest.version;
        }

        if (nextSnap.state === 'restarting' && nextSnap.mode !== 'standalone_installer') {
            stopEventTracking();
            startRestartReconnect(
                state.preInstallInstanceId || nextSnap.instance_id,
                state.targetVersion || nextSnap.latest_version || '',
            );
        } else if (
            (nextSnap.state === 'ready_to_install' && !nextSnap.op_active) ||
            nextSnap.state === 'completed' ||
            nextSnap.state === 'cancelled' ||
            nextSnap.state === 'error' ||
            nextSnap.state === 'up_to_date' ||
            nextSnap.state === 'idle'
        ) {
            if (!state.reconnecting) {
                stopEventTracking();
            }
        }

        render();
    }

    function closeEventSource() {
        if (state.eventSource) {
            try { state.eventSource.close(); } catch { /* ignore */ }
            state.eventSource = null;
        }
    }

    function stopPollFallback() {
        if (state.pollTimer !== null) {
            clearTimeout(state.pollTimer);
            state.pollTimer = null;
        }
    }

    function stopEventTracking() {
        closeEventSource();
        stopPollFallback();
    }

    function schedulePollFallback() {
        stopPollFallback();
        if (state.reconnecting) return;
        state.pollTimer = setTimeout(async () => {
            state.pollTimer = null;
            try {
                const resp = await fetch(endpoints.status, { cache: 'no-store' });
                if (resp.ok) {
                    const data = await safeReadJson(resp, null);
                    if (data) applySnapshot(data);
                }
            } catch {
                // If install/handoff is underway, transition cleanly to restart reconnect.
                const cur = state.snapshot && state.snapshot.state;
                if (cur === 'installing' || cur === 'restarting') {
                    state.sawConnectionDrop = true;
                    startRestartReconnect(state.preInstallInstanceId || state.snapshot.instance_id, state.targetVersion);
                    return;
                }
            }
            const afterState = state.snapshot && state.snapshot.state;
            const stillRunning = ACTIVE_STATES.has(afterState) || (afterState === 'ready_to_install' && Boolean(state.snapshot && state.snapshot.op_active));
            if (!state.reconnecting && stillRunning) {
                schedulePollFallback();
            }
        }, POLL_FALLBACK_MS);
    }

    function startEventTracking() {
        if (state.reconnecting) return;
        if (state.eventSource) return;

        if (typeof EventSource === 'function') {
            try {
                const es = new EventSource(endpoints.events);
                state.eventSource = es;
                const handleMessage = evt => {
                    if (!evt || !evt.data) return;
                    try {
                        const parsed = JSON.parse(evt.data);
                        applySnapshot(parsed);
                    } catch {
                        // Ignore malformed frames.
                    }
                };
                es.addEventListener('status', handleMessage);
                es.onmessage = handleMessage;
                es.onerror = () => {
                    const cur = state.snapshot && state.snapshot.state;
                    closeEventSource();
                    if (cur === 'installing' || cur === 'restarting') {
                        state.sawConnectionDrop = true;
                        startRestartReconnect(state.preInstallInstanceId || state.snapshot.instance_id, state.targetVersion);
                    } else if (ACTIVE_STATES.has(cur)) {
                        schedulePollFallback();
                    }
                };
                return;
            } catch {
                closeEventSource();
            }
        }
        schedulePollFallback();
    }

    function stopRestartReconnect() {
        if (state.reconnectTimer !== null) {
            clearTimeout(state.reconnectTimer);
            state.reconnectTimer = null;
        }
        state.reconnecting = false;
    }

    function handleReconnectTimeout() {
        stopRestartReconnect();
        state.reconnectTimedOut = true;
        state.reconnectMessage = 'Restart timed out in this browser tab. If you use the desktop app, the new Forensic DGP window opens automatically; otherwise reload this page.';
        if (state.snapshot && state.snapshot.state === 'restarting') {
            state.snapshot = {
                ...state.snapshot,
                state: 'error',
                can_cancel: false,
                error: {
                    message: state.reconnectMessage,
                    code: 'reconnect_timeout',
                    retry_after: null,
                },
            };
        }
        render();
    }

    function startRestartReconnect(preInstallInstanceId, targetVersion) {
        if (state.reconnecting) return;
        stopEventTracking();
        state.reconnecting = true;
        state.reconnectTimedOut = false;
        state.reconnectMessage = '';
        state.preInstallInstanceId = preInstallInstanceId || null;
        if (targetVersion) state.targetVersion = targetVersion;

        const deadline = Date.now() + RECONNECT_TIMEOUT_MS;

        const pollOnce = async () => {
            state.reconnectTimer = null;
            if (!state.reconnecting) return;

            if (Date.now() >= deadline) {
                handleReconnectTimeout();
                return;
            }

            try {
                const resp = await fetch(endpoints.status, { cache: 'no-store' });
                if (resp.ok) {
                    const data = await safeReadJson(resp, null);
                    if (data) {
                        const hasIds = Boolean(state.preInstallInstanceId && data.instance_id);
                        const instanceChanged = hasIds && data.instance_id !== state.preInstallInstanceId;
                        const versionReadyAfterDrop = Boolean(
                            state.sawConnectionDrop &&
                            (!hasIds || data.instance_id !== state.preInstallInstanceId) &&
                            state.targetVersion &&
                            data.current_version === state.targetVersion
                        );
                        if (instanceChanged || versionReadyAfterDrop) {
                            stopRestartReconnect();
                            state.snapshot = data;
                            if (dom.prompt) dom.prompt.classList.add('hidden');
                            setMenuStatus(`Up to date (v${data.current_version || state.targetVersion})`);
                            render();
                            if (typeof window.location?.reload === 'function') {
                                window.location.reload();
                            }
                            return;
                        }
                    }
                } else {
                    state.sawConnectionDrop = true;
                }
            } catch {
                // Expected during server shutdown / Inno Setup swap.
                state.sawConnectionDrop = true;
                render();
            }

            if (Date.now() >= deadline) {
                handleReconnectTimeout();
                return;
            }

            state.reconnectTimer = setTimeout(pollOnce, RECONNECT_POLL_MS);
        };

        render();
        state.reconnectTimer = setTimeout(pollOnce, RECONNECT_POLL_MS);
    }

    function normalizeCheckPayloadToSnapshot(payload) {
        const prev = state.snapshot || {};
        const updateAvailable = Boolean(payload.update_available === true || payload.status === 'update_available');
        const latest = payload.latest_version || payload.version || null;
        const manifest = payload.manifest || (latest && (payload.download_url || payload.sha256) ? {
            schema: 1,
            version: latest,
            download_url: payload.download_url || '',
            sha256: payload.sha256 || '',
            bytes: payload.bytes ?? null,
            filename: payload.filename || '',
            signed: Boolean(payload.signed),
            preview: Boolean(payload.preview),
            offline: Boolean(payload.offline),
            notes: payload.notes || '',
            published_at: payload.published_at || '',
        } : prev.manifest || null);

        const nextState = payload.cached_ready
            ? 'ready_to_install'
            : (updateAvailable ? 'update_available' : 'up_to_date');

        return {
            instance_id: payload.instance_id || prev.instance_id || null,
            seq: Number.isFinite(payload.seq) ? payload.seq : ((prev.seq || 0) + 1),
            state: nextState,
            mode: payload.mode || prev.mode || 'desktop_installer',
            current_version: payload.current_version || prev.current_version || '',
            latest_version: latest,
            update_available: updateAvailable,
            manifest,
            progress: prev.progress || {
                downloaded_bytes: 0,
                total_bytes: manifest && manifest.bytes ? manifest.bytes : null,
                percent: payload.cached_ready ? 100 : null,
                speed_bps: 0,
                eta_seconds: null,
                resumed_from_bytes: 0,
                cache_hit: Boolean(payload.cached_ready),
            },
            busy: Boolean(payload.busy ?? prev.busy),
            can_cancel: false,
            cached_installer_path: payload.cached_installer_path || prev.cached_installer_path || null,
            error: null,
            last_install_result: prev.last_install_result || null,
        };
    }

    async function fetchStatus() {
        try {
            const resp = await fetch(endpoints.status, { cache: 'no-store' });
            if (!resp.ok) return null;
            const data = await safeReadJson(resp, null);
            if (!data) return null;
            applySnapshot(data);
            return data;
        } catch {
            return null;
        }
    }

    async function checkForUpdates({ force = true, manual = true } = {}) {
        if (state.requestInFlight) return;
        state.requestInFlight = true;
        if (manual) {
            state.manualCheckActive = true;
            state.sessionDismissedBanner = false;
            state.sessionDismissedVersion = null;
            state.reconnectTimedOut = false;
            setMenuStatus('Checking for updates…');
        }
        render();

        try {
            const resp = await fetch(endpoints.check, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ force: Boolean(force) }),
            });
            const payload = await safeReadJson(resp, {});
            if (!resp.ok) {
                throw new Error(payload.detail || 'Could not check for updates.');
            }
            const nextSnap = normalizeCheckPayloadToSnapshot(payload);
            applySnapshot(nextSnap);
            if (nextSnap.update_available) {
                setMenuStatus(`Update available (v${nextSnap.latest_version})`);
            } else if (manual) {
                setMenuStatus(payload.message || `Up to date (v${nextSnap.current_version})`);
            }
        } catch (err) {
            const msg = (err && err.message) || 'Update check failed.';
            if (manual) {
                setMenuStatus(msg, true);
                if (state.snapshot) {
                    applySnapshot({
                        ...state.snapshot,
                        seq: state.snapshot.seq,
                        state: 'error',
                        error: { message: msg, code: 'check_failed', retry_after: null },
                    });
                }
            }
        } finally {
            state.requestInFlight = false;
            render();
        }
    }

    async function triggerInstall({ stageOnly = false, launchInstaller = false, allowWhileBusy = false } = {}) {
        if (state.requestInFlight) return;
        const snap = state.snapshot;
        const mode = (snap && snap.mode) || 'desktop_installer';
        const isStandalone = mode === 'standalone_installer';
        const busyInfo = getBusyInfo();

        // Active-work busy guard for restart-requiring installs
        if (!stageOnly && !isStandalone && busyInfo.needsRestartGuard && !allowWhileBusy) {
            const forceChecked = Boolean(dom.forceConfirm && dom.forceConfirm.checked);
            if (!forceChecked) {
                openUpdateDialog();
                if (dom.stageSummary) {
                    dom.stageSummary.textContent = 'Active work detected. Use Download Only (Install Later) to prepare safely, or confirm force restart.';
                }
                if (dom.dialogStage && !dom.dialogStage.classList.contains('hidden')) {
                    dom.dialogStage.focus?.();
                } else if (dom.forceConfirm) {
                    dom.forceConfirm.focus?.();
                }
                return;
            }
            allowWhileBusy = true;
        }

        state.requestInFlight = true;
        state.reconnectTimedOut = false;
        state.reconnectMessage = '';
        state.sawConnectionDrop = false;
        state.preInstallInstanceId = (snap && snap.instance_id) || state.preInstallInstanceId;
        state.targetVersion = (snap && (snap.latest_version || (snap.manifest && snap.manifest.version))) || state.targetVersion;
        render();

        try {
            const resp = await fetch(endpoints.install, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    async: true,
                    stage_only: Boolean(stageOnly),
                    launch_installer: Boolean(launchInstaller),
                    allow_while_busy: Boolean(allowWhileBusy),
                }),
            });
            const payload = await safeReadJson(resp, {});
            if (!resp.ok) {
                if (resp.status === 409) {
                    openUpdateDialog();
                }
                throw new Error(payload.detail || 'Update installation failed.');
            }

            // Merge/apply snapshot returned by backend
            if (payload && typeof payload.state === 'string') {
                applySnapshot(payload);
            } else if (payload && payload.restart === true && !isStandalone) {
                startRestartReconnect(state.preInstallInstanceId, payload.target_version || state.targetVersion);
            }

            const curState = state.snapshot && state.snapshot.state;
            const shouldTrack = (ACTIVE_STATES.has(curState) || (curState === 'ready_to_install' && Boolean(state.snapshot && state.snapshot.op_active))) && curState !== 'restarting';
            if (!state.reconnecting && shouldTrack) {
                startEventTracking();
            }
        } catch (err) {
            const msg = (err && err.message) || 'Update installation failed.';
            setMenuStatus(msg, true);
            if (state.snapshot) {
                applySnapshot({
                    ...state.snapshot,
                    seq: state.snapshot.seq,
                    state: 'error',
                    error: { message: msg, code: 'install_failed', retry_after: null },
                });
            }
        } finally {
            state.requestInFlight = false;
            render();
        }
    }

    async function cancelDownload() {
        if (state.requestInFlight) return;
        state.requestInFlight = true;
        render();
        try {
            const resp = await fetch(endpoints.cancel, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({}),
            });
            const payload = await safeReadJson(resp, {});
            if (!resp.ok) {
                throw new Error(payload.detail || 'Could not cancel update.');
            }
            if (payload && typeof payload.state === 'string') {
                applySnapshot(payload);
            }
        } catch (err) {
            setMenuStatus((err && err.message) || 'Could not cancel update.', true);
        } finally {
            state.requestInFlight = false;
            render();
        }
    }

    async function copySha256() {
        const sha = state.snapshot && state.snapshot.manifest && state.snapshot.manifest.sha256;
        if (typeof sha !== 'string' || !SHA256_RE.test(sha) || !dom.copyShaStatus) return;
        if (state.copyStatusTimer !== null) {
            clearTimeout(state.copyStatusTimer);
            state.copyStatusTimer = null;
        }
        try {
            if (navigator && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
                await navigator.clipboard.writeText(sha);
                dom.copyShaStatus.textContent = 'Copied SHA-256';
            } else {
                dom.copyShaStatus.textContent = 'Select hash above to copy';
            }
        } catch {
            dom.copyShaStatus.textContent = 'Clipboard unavailable — copy manually';
        }
        state.copyStatusTimer = setTimeout(() => {
            state.copyStatusTimer = null;
            if (dom.copyShaStatus) dom.copyShaStatus.textContent = '';
        }, 3000);
    }

    function wireEvents() {
        // Menu open/close & keyboard navigation
        if (dom.menuButton && dom.menuDropdown) {
            dom.menuButton.addEventListener('click', event => {
                event.stopPropagation?.();
                const isOpen = !dom.menuDropdown.classList.contains('hidden');
                setMenuOpen(!isOpen, 'first');
            });

            dom.menuButton.addEventListener('keydown', event => {
                if (event.key === 'ArrowDown' || event.key === 'Enter' || event.key === ' ') {
                    if (dom.menuDropdown.classList.contains('hidden')) {
                        event.preventDefault();
                        setMenuOpen(true, 'first');
                    }
                } else if (event.key === 'ArrowUp') {
                    event.preventDefault();
                    setMenuOpen(true, 'last');
                }
            });
        }

        if (dom.menuItems) {
            dom.menuItems.addEventListener('keydown', event => {
                const items = getEnabledMenuItems();
                if (items.length === 0) return;
                const activeIdx = items.indexOf(document.activeElement);

                if (event.key === 'ArrowDown') {
                    event.preventDefault();
                    const nextIdx = activeIdx < 0 ? 0 : (activeIdx + 1) % items.length;
                    items[nextIdx].focus?.();
                } else if (event.key === 'ArrowUp') {
                    event.preventDefault();
                    const prevIdx = activeIdx <= 0 ? items.length - 1 : activeIdx - 1;
                    items[prevIdx].focus?.();
                } else if (event.key === 'Home') {
                    event.preventDefault();
                    items[0].focus?.();
                } else if (event.key === 'End') {
                    event.preventDefault();
                    items[items.length - 1].focus?.();
                } else if (event.key === 'Escape') {
                    event.preventDefault();
                    setMenuOpen(false);
                    dom.menuButton?.focus?.();
                } else if (event.key === 'Tab') {
                    setMenuOpen(false);
                }
            });
        }

        if (typeof document.addEventListener === 'function') {
            document.addEventListener('click', event => {
                if (!dom.menuDropdown || dom.menuDropdown.classList.contains('hidden')) return;
                if (dom.menuContainer && typeof dom.menuContainer.contains === 'function' && dom.menuContainer.contains(event.target)) {
                    return;
                }
                setMenuOpen(false);
            });
            document.addEventListener('keydown', event => {
                if (event.key === 'Escape' && dom.menuDropdown && !dom.menuDropdown.classList.contains('hidden')) {
                    setMenuOpen(false);
                    dom.menuButton?.focus?.();
                }
            });
        }

        // Menu items
        if (dom.checkBtn) {
            dom.checkBtn.addEventListener('click', () => {
                checkForUpdates({ force: true, manual: true });
            });
        }

        if (dom.openCenterBtn) {
            dom.openCenterBtn.addEventListener('click', () => {
                openUpdateDialog();
            });
        }

        if (dom.autoCheckBtn) {
            dom.autoCheckBtn.addEventListener('click', () => {
                state.prefs.autoCheck = !state.prefs.autoCheck;
                savePrefs(state.prefs);
                render();
            });
        }

        if (dom.aboutBtn) {
            dom.aboutBtn.addEventListener('click', () => {
                openAboutDialog();
            });
        }

        // Banner buttons
        if (dom.installBtn) {
            dom.installBtn.addEventListener('click', () => {
                const snap = state.snapshot;
                const snapState = snap && snap.state;
                const mode = (snap && snap.mode) || 'desktop_installer';
                if (!state.reconnectTimedOut && ACTIVE_STATES.has(snapState) && snapState !== 'checking') {
                    openUpdateDialog();
                    return;
                }
                if (snapState === 'error' && !(snap && snap.update_available === true)) {
                    checkForUpdates({ force: true, manual: true });
                    return;
                }
                if (mode === 'standalone_installer') {
                    const isStaged = Boolean(snapState === 'ready_to_install' || (snap && snap.cached_installer_path));
                    triggerInstall({ stageOnly: !isStaged, launchInstaller: isStaged, allowWhileBusy: true });
                    return;
                }
                triggerInstall({ stageOnly: false, launchInstaller: false, allowWhileBusy: false });
            });
        }

        if (dom.detailsBtn) {
            dom.detailsBtn.addEventListener('click', () => {
                openUpdateDialog();
            });
        }

        if (dom.snoozeBtn) {
            dom.snoozeBtn.addEventListener('click', () => {
                state.prefs.snoozedUntil = Date.now() + SNOOZE_MS;
                state.manualCheckActive = false;
                savePrefs(state.prefs);
                render();
            });
        }

        if (dom.dismissBtn) {
            dom.dismissBtn.addEventListener('click', () => {
                const snap = state.snapshot;
                const lastResult = snap && snap.last_install_result;
                const key = resultKeyFor(lastResult);
                if (key && state.prefs.dismissedResultKey !== key) {
                    state.prefs.dismissedResultKey = key;
                    savePrefs(state.prefs);
                }
                if (snap && snap.latest_version) {
                    state.sessionDismissedVersion = snap.latest_version;
                }
                state.sessionDismissedBanner = true;
                state.manualCheckActive = false;
                state.reconnectTimedOut = false;
                render();
            });
        }

        // Update Center dialog buttons
        if (dom.dialog) {
            const closers = dom.dialog.querySelectorAll('[data-close-dialog]');
            closers.forEach(btn => {
                btn.addEventListener('click', () => closeUpdateDialog());
            });
        }

        if (dom.dialogCheck) {
            dom.dialogCheck.addEventListener('click', () => {
                checkForUpdates({ force: true, manual: true });
            });
        }

        if (dom.dialogStage) {
            dom.dialogStage.addEventListener('click', () => {
                triggerInstall({ stageOnly: true, launchInstaller: false, allowWhileBusy: false });
            });
        }

        if (dom.dialogInstall) {
            dom.dialogInstall.addEventListener('click', () => {
                const snap = state.snapshot;
                const snapState = snap && snap.state;
                const mode = (snap && snap.mode) || 'desktop_installer';
                if (mode === 'standalone_installer') {
                    const isStaged = Boolean(snapState === 'ready_to_install' || (snap && snap.cached_installer_path));
                    triggerInstall({ stageOnly: !isStaged, launchInstaller: isStaged, allowWhileBusy: true });
                    return;
                }
                const allowBusy = Boolean(dom.forceConfirm && dom.forceConfirm.checked);
                triggerInstall({ stageOnly: false, launchInstaller: false, allowWhileBusy: allowBusy });
            });
        }

        if (dom.dialogCancel) {
            dom.dialogCancel.addEventListener('click', () => {
                cancelDownload();
            });
        }

        if (dom.dialogSkip) {
            dom.dialogSkip.addEventListener('click', () => {
                const latest = state.snapshot && (state.snapshot.latest_version || (state.snapshot.manifest && state.snapshot.manifest.version));
                if (!latest) return;
                state.prefs.skippedVersion = latest;
                state.manualCheckActive = false;
                savePrefs(state.prefs);
                render();
            });
        }

        if (dom.forceConfirm) {
            dom.forceConfirm.addEventListener('change', () => {
                render();
            });
        }

        if (dom.copyShaBtn) {
            dom.copyShaBtn.addEventListener('click', () => {
                copySha256();
            });
        }
    }

    async function bootstrap() {
        wireEvents();
        render();

        const snap = await fetchStatus();
        if (!snap) return;

        if ((ACTIVE_STATES.has(snap.state) || (snap.state === 'ready_to_install' && snap.op_active)) && snap.state !== 'restarting') {
            startEventTracking();
        } else if (snap.state === 'idle' && state.prefs.autoCheck) {
            await checkForUpdates({ force: false, manual: false });
        }
    }

    window.dgpUpdater = {
        formatBytes,
        formatSpeed,
        formatEta,
        formatTelemetry,
        checkForUpdates,
        triggerInstall,
        cancelDownload,
        openUpdateDialog,
        closeUpdateDialog,
        getState: () => state.snapshot,
        getPrefs: () => ({ ...state.prefs }),
    };

    bootstrap();
})();
