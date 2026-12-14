const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const APP_ROOT = path.join(__dirname, '..');
const UPDATER_JS_PATH = path.join(APP_ROOT, 'static', 'updater.js');
const UPDATER_CSS_PATH = path.join(APP_ROOT, 'static', 'updater.css');
const HTML_PATH = path.join(APP_ROOT, 'templates', 'implementation.html');
const IMPL_JS_PATH = path.join(APP_ROOT, 'static', 'implementation.js');
const VW_CSS_PATH = path.join(APP_ROOT, 'static', 'viewport-workbench.css');

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add(...names) { for (const n of names) if (n) set.add(n); },
    remove(...names) { for (const n of names) set.delete(n); },
    toggle(name, force) {
      if (force === undefined) {
        if (set.has(name)) { set.delete(name); return false; }
        set.add(name); return true;
      }
      if (force) set.add(name); else set.delete(name);
      return Boolean(force);
    },
    contains(name) { return set.has(name); },
    toArray() { return [...set]; },
  };
}

function createStyleGuard(nodeId, styleWrites) {
  return new Proxy({}, {
    set(target, prop, value) {
      styleWrites.push({ id: nodeId, prop: String(prop), value });
      target[prop] = value;
      return true;
    },
  });
}

class MockElement {
  constructor(tagName, id = '', { classes = [], attrs = {}, styleWrites = [] } = {}) {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.children = [];
    this.parentElement = null;
    this.classList = makeClassList(classes);
    this.attributes = new Map();
    this.listeners = new Map();
    this.dataset = {};
    this.textContent = '';
    this.disabled = false;
    this.checked = false;
    this.open = false;
    this.value = 0;
    this.max = 1000;
    this.focused = false;
    this._styleWrites = styleWrites;
    this.style = createStyleGuard(id || tagName, styleWrites);
    this._innerHTMLWrites = [];
    for (const [k, v] of Object.entries(attrs)) {
      this.setAttribute(k, v);
    }
  }

  get innerHTML() { return ''; }
  set innerHTML(val) {
    this._innerHTMLWrites.push({ id: this.id || this.tagName, value: val });
  }

  get className() { return this.classList.toArray().join(' '); }
  set className(val) {
    for (const existing of this.classList.toArray()) this.classList.remove(existing);
    for (const name of String(val || '').trim().split(/\s+/)) {
      if (name) this.classList.add(name);
    }
  }

  append(...nodes) {
    for (const n of nodes) {
      if (n && typeof n === 'object') {
        n.parentElement = this;
        this.children.push(n);
      }
    }
  }

  appendChild(node) {
    this.append(node);
    return node;
  }

  insertBefore(node, refNode) {
    node.parentElement = this;
    const idx = refNode ? this.children.indexOf(refNode) : -1;
    if (idx >= 0) this.children.splice(idx, 0, node);
    else this.children.push(node);
    return node;
  }

  contains(target) {
    if (target === this) return true;
    for (const child of this.children) {
      if (child.contains && child.contains(target)) return true;
    }
    return false;
  }

  setAttribute(name, val) {
    const str = String(val);
    this.attributes.set(name, str);
    if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = str;
    }
    if (name === 'value') this.value = Number(str);
    if (name === 'max') this.max = Number(str);
  }

  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }

  hasAttribute(name) {
    return this.attributes.has(name);
  }

  removeAttribute(name) {
    this.attributes.delete(name);
    if (name === 'value') this.value = 0;
  }

  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }

  removeEventListener(type, fn) {
    const list = this.listeners.get(type);
    if (!list) return;
    const idx = list.indexOf(fn);
    if (idx >= 0) list.splice(idx, 1);
  }

  async dispatchEvent(event) {
    const evt = {
      defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this.stopped = true; },
      target: this,
      currentTarget: this,
      ...event,
    };
    for (const fn of [...(this.listeners.get(evt.type) || [])]) {
      await fn(evt);
    }
    return !evt.defaultPrevented;
  }

  async click() {
    if (this.disabled) return;
    await this.dispatchEvent({ type: 'click', target: this });
  }

  focus() {
    this.focused = true;
    if (this._ownerDocument) {
      this._ownerDocument.activeElement = this;
    }
  }

  showModal() {
    this.open = true;
    this.setAttribute('open', '');
  }

  close() {
    this.open = false;
    this.removeAttribute('open');
  }

  closest(selector) {
    let cur = this;
    while (cur) {
      if (selector === 'dialog' && cur.tagName === 'DIALOG') return cur;
      if (selector.startsWith('#') && cur.id === selector.slice(1)) return cur;
      if (selector.startsWith('[') && selector.endsWith(']')) {
        const attr = selector.slice(1, -1);
        if (cur.hasAttribute(attr)) return cur;
      }
      cur = cur.parentElement;
    }
    return null;
  }

  querySelectorAll(selector) {
    const out = [];
    const matchNode = node => {
      if (selector === '[role="menuitem"], [role="menuitemcheckbox"]') {
        const role = node.getAttribute('role');
        return role === 'menuitem' || role === 'menuitemcheckbox';
      }
      if (selector === 'li[data-stage]') {
        return node.tagName === 'LI' && node.hasAttribute('data-stage');
      }
      if (selector === '[data-close-dialog]') {
        return node.hasAttribute('data-close-dialog');
      }
      if (selector === 'button') {
        return node.tagName === 'BUTTON';
      }
      if (selector.startsWith('.')) {
        return node.classList.contains(selector.slice(1));
      }
      return false;
    };
    const walk = node => {
      for (const child of node.children) {
        if (matchNode(child)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

function buildUpdaterHarness(options = {}) {
  const styleWrites = [];
  const elements = new Map();
  const docListeners = new Map();
  const winListeners = new Map();
  let fakeNow = options.initialNow ?? 1700000000000;
  let nextTimerId = 1;
  const timers = new Map();
  const eventSources = [];
  const clipboardWrites = [];
  const reloadCalls = [];
  const storageMap = new Map(Object.entries(options.localStorage || {}));

  const doc = {
    activeElement: null,
    getElementById(id) { return elements.get(id) || null; },
    createElement(tag) {
      const el = new MockElement(tag, '', { styleWrites });
      el._ownerDocument = doc;
      return el;
    },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    async dispatchEvent(event) {
      const evt = {
        defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() {},
        ...event,
      };
      for (const fn of [...(docListeners.get(evt.type) || [])]) {
        await fn(evt);
      }
    },
  };

  function makeEl(tag, id, opts = {}) {
    const el = new MockElement(tag, id, { ...opts, styleWrites });
    el._ownerDocument = doc;
    if (id) elements.set(id, el);
    return el;
  }

  // Banner
  const prompt = makeEl('aside', 'app-update-prompt', { classes: ['app-update-prompt', 'hidden'] });
  const promptBadge = makeEl('span', 'app-update-prompt-badge', { classes: ['app-update-badge'] });
  const promptText = makeEl('span', 'app-update-prompt-text', { classes: ['app-update-prompt-text'] });
  const bannerProgress = makeEl('progress', 'app-update-banner-progress', { classes: ['app-update-banner-progress', 'hidden'], attrs: { max: '1000', value: '0' } });
  const installBtn = makeEl('button', 'app-install-update', { classes: ['execute-btn', 'app-install-update-btn'] });
  const detailsBtn = makeEl('button', 'app-update-details', { classes: ['tool-btn'] });
  const snoozeBtn = makeEl('button', 'app-update-snooze', { classes: ['tool-btn'] });
  const dismissBtn = makeEl('button', 'app-update-dismiss', { classes: ['tool-btn'] });
  prompt.append(promptBadge, promptText, bannerProgress, installBtn, detailsBtn, snoozeBtn, dismissBtn);

  // Menu
  const menuContainer = makeEl('div', 'app-menu-container', { classes: ['app-menu-container'] });
  const menuButton = makeEl('button', 'app-menu-button', { attrs: { 'aria-expanded': 'false', 'aria-haspopup': 'menu' } });
  const menuIndicator = makeEl('span', 'app-menu-indicator', { classes: ['app-menu-indicator', 'hidden'] });
  menuButton.append(menuIndicator);
  const menuDropdown = makeEl('div', 'app-menu-dropdown', { classes: ['app-menu-dropdown', 'hidden'] });
  const menuVersion = makeEl('span', 'app-menu-version');
  const menuStatePill = makeEl('span', 'app-menu-state-pill');
  const menuItems = makeEl('div', 'app-menu-items', { attrs: { role: 'menu' } });
  const checkBtn = makeEl('button', 'app-check-update', { attrs: { role: 'menuitem' } });
  const openCenterBtn = makeEl('button', 'app-open-update-center', { attrs: { role: 'menuitem' } });
  const autoCheckBtn = makeEl('button', 'app-toggle-autocheck', { attrs: { role: 'menuitemcheckbox', 'aria-checked': 'true' } });
  const aboutBtn = makeEl('button', 'app-open-about', { attrs: { role: 'menuitem' } });
  menuItems.append(checkBtn, openCenterBtn, autoCheckBtn, aboutBtn);
  const updateStatus = makeEl('p', 'app-update-status', { classes: ['app-update-status', 'hidden'], attrs: { role: 'status' } });
  menuDropdown.append(menuVersion, menuStatePill, menuItems, updateStatus);
  menuContainer.append(menuButton, menuDropdown);

  // About dialog
  const aboutDialog = makeEl('dialog', 'about-dialog');
  const aboutHeading = makeEl('h2', 'about-heading');
  const aboutClose = makeEl('button', '', { attrs: { 'data-close-dialog': '' } });
  aboutDialog.append(aboutHeading, aboutClose);

  // Update Center dialog
  const dialog = makeEl('dialog', 'app-update-dialog');
  const dialogCloseX = makeEl('button', 'app-update-dialog-close-x', { attrs: { 'data-close-dialog': '' } });
  const stepper = makeEl('ol', 'app-update-stepper');
  for (const stage of ['check', 'preflight', 'download', 'verify', 'install']) {
    stepper.append(makeEl('li', '', { attrs: { 'data-stage': stage } }));
  }
  const stageSummary = makeEl('p', 'app-update-stage-summary');
  const progressBar = makeEl('progress', 'app-update-progress-bar', { attrs: { max: '1000', value: '0' } });
  const telemetryText = makeEl('span', 'app-update-telemetry-text');
  const cacheBadge = makeEl('span', 'app-update-cache-badge', { classes: ['hidden'] });
  const lastResultBox = makeEl('section', 'app-update-last-result', { classes: ['hidden'] });
  const lastResultTitle = makeEl('p', 'app-update-last-result-title');
  const lastResultBody = makeEl('p', 'app-update-last-result-body');
  const lastResultLog = makeEl('pre', 'app-update-last-result-log', { classes: ['hidden'] });
  lastResultBox.append(lastResultTitle, lastResultBody, lastResultLog);
  const errorBox = makeEl('div', 'app-update-error-box', { classes: ['hidden'] });
  const errorText = makeEl('p', 'app-update-error-text');
  errorBox.append(errorText);
  const busyWarning = makeEl('section', 'app-update-busy-warning', { classes: ['hidden'] });
  const busyText = makeEl('p', 'app-update-busy-text');
  const forceConfirm = makeEl('input', 'app-update-force-confirm', { attrs: { type: 'checkbox' } });
  busyWarning.append(busyText, forceConfirm);
  const releaseCard = makeEl('section', 'app-update-release-card');
  const curVer = makeEl('span', 'app-update-current-version');
  const tgtVer = makeEl('span', 'app-update-target-version');
  const modeBadge = makeEl('span', 'app-update-mode-badge');
  const pillOffline = makeEl('span', 'app-update-pill-offline', { classes: ['hidden'] });
  const pillPreview = makeEl('span', 'app-update-pill-preview', { classes: ['hidden'] });
  const pillSigned = makeEl('span', 'app-update-pill-signed', { classes: ['hidden'] });
  const filenameEl = makeEl('span', 'app-update-filename');
  const sizeEl = makeEl('span', 'app-update-size');
  const shaEl = makeEl('code', 'app-update-sha256');
  const copyShaBtn = makeEl('button', 'app-copy-sha256');
  const copyShaStatus = makeEl('span', 'app-copy-sha256-status');
  const notesBlock = makeEl('div', 'app-update-notes-block', { classes: ['hidden'] });
  const notesEl = makeEl('p', 'app-update-notes');
  notesBlock.append(notesEl);
  releaseCard.append(curVer, tgtVer, modeBadge, pillOffline, pillPreview, pillSigned, filenameEl, sizeEl, shaEl, copyShaBtn, copyShaStatus, notesBlock);
  const dialogCheck = makeEl('button', 'app-dialog-check');
  const dialogStage = makeEl('button', 'app-dialog-stage');
  const dialogInstall = makeEl('button', 'app-dialog-install');
  const dialogCancel = makeEl('button', 'app-dialog-cancel', { classes: ['hidden'] });
  const dialogSkip = makeEl('button', 'app-dialog-skip');
  const dialogClose = makeEl('button', 'app-dialog-close', { attrs: { 'data-close-dialog': '' } });
  dialog.append(
    dialogCloseX, stepper, stageSummary, progressBar, telemetryText, cacheBadge,
    lastResultBox, errorBox, busyWarning, releaseCard,
    dialogCheck, dialogStage, dialogInstall, dialogCancel, dialogSkip, dialogClose,
  );

  class FakeEventSource {
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      this.closed = false;
      this.listeners = new Map();
      this.onerror = null;
      this.onmessage = null;
      eventSources.push(this);
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    emit(type, data) {
      if (this.closed) return;
      const payload = typeof data === 'string' ? data : JSON.stringify(data);
      const evt = { type, data: payload };
      for (const fn of this.listeners.get(type) || []) fn(evt);
      if (type === 'message' && typeof this.onmessage === 'function') this.onmessage(evt);
      if (type === 'error' && typeof this.onerror === 'function') this.onerror(evt);
    }
    close() {
      this.closed = true;
      this.readyState = 2;
    }
  }

  const fakeDate = Object.assign(function FakeDate(...args) {
    return new Date(...args);
  }, {
    now: () => fakeNow,
  });

  function setTimer(fn, ms) {
    const id = nextTimerId++;
    timers.set(id, { fn, runAt: fakeNow + (Number(ms) || 0) });
    return id;
  }

  function clearTimer(id) {
    timers.delete(id);
  }

  async function advanceTime(ms) {
    fakeNow += ms;
    const due = [...timers.entries()]
      .filter(([, t]) => t.runAt <= fakeNow)
      .sort((a, b) => a[1].runAt - b[1].runAt);
    for (const [id, timer] of due) {
      if (!timers.has(id)) continue;
      timers.delete(id);
      await timer.fn();
    }
    await flushMicrotasks();
  }

  async function flushMicrotasks(rounds = 24) {
    for (let i = 0; i < rounds; i++) {
      await Promise.resolve();
    }
  }

  const localStorageObj = {
    getItem(key) { return storageMap.has(key) ? storageMap.get(key) : null; },
    setItem(key, val) { storageMap.set(key, String(val)); },
    removeItem(key) { storageMap.delete(key); },
  };

  const fetchCalls = [];
  const fetchImpl = async (url, init = {}) => {
    fetchCalls.push({ url, method: init.method || 'GET', body: init.body ? JSON.parse(init.body) : null, headers: init.headers || {} });
    if (options.fetch) {
      return options.fetch(url, init);
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };

  const win = {
    document: doc,
    localStorage: localStorageObj,
    fetch: fetchImpl,
    EventSource: options.disableEventSource ? undefined : FakeEventSource,
    navigator: {
      clipboard: {
        writeText: async text => {
          if (options.clipboardFail) throw new Error('Clipboard denied');
          clipboardWrites.push(text);
        },
      },
    },
    location: {
      reload() { reloadCalls.push(fakeNow); },
    },
    dgpUpdaterBridge: options.bridge || {
      endpoints: {
        version: '/app/version',
        check: '/app/update/check',
        install: '/app/update/install',
        status: '/app/update/status',
        events: '/app/update/events',
        cancel: '/app/update/cancel',
      },
      isBusy: () => Boolean(options.busy),
      hasActiveInput: () => Boolean(options.hasActiveInput),
    },
    setTimeout: setTimer,
    clearTimeout: clearTimer,
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
  };
  win.window = win;

  const sandbox = {
    window: win,
    document: doc,
    localStorage: localStorageObj,
    fetch: fetchImpl,
    EventSource: win.EventSource,
    navigator: win.navigator,
    location: win.location,
    setTimeout: setTimer,
    clearTimeout: clearTimer,
    Date: fakeDate,
    Math, Number, String, Boolean, Array, Object, JSON, Promise, Error, Set, Map, RegExp, parseInt, parseFloat, isFinite,
  };

  const source = fs.readFileSync(UPDATER_JS_PATH, 'utf8');
  vm.runInNewContext(source, sandbox, { filename: 'updater.js' });

  return {
    win,
    doc,
    elements,
    byId: id => elements.get(id),
    fetchCalls,
    eventSources,
    clipboardWrites,
    reloadCalls,
    styleWrites,
    storageMap,
    advanceTime,
    flushMicrotasks,
    getNow: () => fakeNow,
    setNow: v => { fakeNow = v; },
    source,
  };
}

function makeStatusSnapshot(overrides = {}) {
  return {
    instance_id: 'inst-aaa-111',
    seq: 1,
    state: 'idle',
    mode: 'desktop_installer',
    current_version: '0.3.4',
    latest_version: null,
    update_available: false,
    manifest: null,
    progress: {
      downloaded_bytes: 0,
      total_bytes: null,
      percent: null,
      speed_bps: 0,
      eta_seconds: null,
      resumed_from_bytes: 0,
      cache_hit: false,
    },
    busy: false,
    can_cancel: false,
    cached_installer_path: null,
    error: null,
    last_install_result: null,
    ...overrides,
  };
}

function makeManifest(overrides = {}) {
  return {
    schema: 1,
    version: '0.3.5',
    download_url: 'https://github.com/example/releases/download/v0.3.5/ForensicDGP-Setup-0.3.5.exe',
    sha256: 'a'.repeat(64),
    bytes: 1374389535, // ~1.28 GiB
    filename: 'ForensicDGP-Setup-0.3.5.exe',
    signed: false,
    preview: true,
    offline: true,
    notes: 'Resumable updater and improved face detail.',
    published_at: '2026-12-13T00:00:00Z',
    ...overrides,
  };
}

test('Scenario 1: startup loads /app/update/status, renders version in menu, respects autoCheck, 24h snooze, and skippedVersion', async () => {
  const manifest = makeManifest();

  // 1a. Default autoCheck=true triggers non-forced POST /app/update/check
  const h1 = buildUpdaterHarness({
    fetch: async (url, init) => {
      if (url === '/app/update/status') {
        return { ok: true, status: 200, json: async () => makeStatusSnapshot({ state: 'idle', current_version: '0.3.4' }) };
      }
      if (url === '/app/update/check') {
        const body = JSON.parse(init.body);
        assert.deepEqual(body, { force: false });
        return {
          ok: true,
          status: 200,
          json: async () => ({
            status: 'update_available',
            update_available: true,
            current_version: '0.3.4',
            latest_version: '0.3.5',
            ...manifest,
            mode: 'desktop_installer',
            instance_id: 'inst-aaa-111',
            seq: 2,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h1.flushMicrotasks();

  assert.equal(h1.win.dgpUpdaterManaged, true);
  assert.equal(h1.byId('app-menu-version').textContent, 'Forensic DGP v0.3.4');
  assert.equal(h1.byId('app-update-prompt').classList.contains('hidden'), false);
  assert.match(h1.byId('app-update-prompt-text').textContent, /0\.3\.5/);
  assert.match(h1.byId('app-update-prompt-text').textContent, /1\.28 GiB/);

  // Snooze for 24h hides banner and persists snoozedUntil
  await h1.byId('app-update-snooze').click();
  await h1.flushMicrotasks();
  assert.equal(h1.byId('app-update-prompt').classList.contains('hidden'), true);
  const savedPrefs = JSON.parse(h1.storageMap.get('dgp_updater_prefs_v1'));
  assert.equal(savedPrefs.snoozedUntil, h1.getNow() + 24 * 60 * 60 * 1000);

  // 1b. Reload within 24h snooze window suppresses auto-banner
  const h2 = buildUpdaterHarness({
    initialNow: h1.getNow() + 60 * 60 * 1000, // 1h later
    localStorage: { dgp_updater_prefs_v1: JSON.stringify(savedPrefs) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'update_available',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h2.flushMicrotasks();
  assert.equal(h2.byId('app-update-prompt').classList.contains('hidden'), true);

  // 1c. autoCheck=false prevents startup POST /app/update/check, and toggling menuitemcheckbox persists it
  const h3 = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: '0.3.5' }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return { ok: true, status: 200, json: async () => makeStatusSnapshot({ state: 'idle' }) };
      }
      throw new Error(`Unexpected auto-check when autoCheck=false: ${url}`);
    },
  });
  await h3.flushMicrotasks();
  assert.equal(h3.fetchCalls.filter(c => c.url === '/app/update/check').length, 0);
  assert.equal(h3.byId('app-toggle-autocheck').getAttribute('aria-checked'), 'false');

  await h3.byId('app-toggle-autocheck').click();
  await h3.flushMicrotasks();
  assert.equal(h3.byId('app-toggle-autocheck').getAttribute('aria-checked'), 'true');
  assert.equal(JSON.parse(h3.storageMap.get('dgp_updater_prefs_v1')).autoCheck, true);

  // 1d. skippedVersion suppresses banner for 0.3.5
  const h4 = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: '0.3.5' }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'update_available',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h4.flushMicrotasks();
  assert.equal(h4.byId('app-update-prompt').classList.contains('hidden'), true);
});

test('Scenario 2: async install progression, byte/MiB/GiB/speed/ETA formatting, <progress> updates, and strict CSP zero .style.* writes', async () => {
  const manifest = makeManifest();
  const h = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async (url, init) => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'update_available',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
          }),
        };
      }
      if (url === '/app/update/install') {
        const body = JSON.parse(init.body);
        assert.deepEqual(body, {
          async: true,
          stage_only: false,
          launch_installer: false,
          allow_while_busy: false,
        });
        return {
          ok: true,
          status: 202,
          json: async () => makeStatusSnapshot({
            seq: 2,
            state: 'preflight',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            can_cancel: true,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h.flushMicrotasks();

  // Verify formatters directly
  assert.equal(h.win.dgpUpdater.formatBytes(512), '512 B');
  assert.equal(h.win.dgpUpdater.formatBytes(542.4 * 1024 * 1024), '542.4 MiB');
  assert.equal(h.win.dgpUpdater.formatBytes(1374389535), '1.28 GiB');
  assert.equal(h.win.dgpUpdater.formatSpeed(24.6 * 1024 * 1024), '24.6 MiB/s');
  assert.equal(h.win.dgpUpdater.formatEta(31), '31s');
  assert.equal(h.win.dgpUpdater.formatEta(125), '2m 5s');

  // Start install
  await h.byId('app-install-update').click();
  await h.flushMicrotasks();
  assert.equal(h.eventSources.length, 1);
  assert.equal(h.eventSources[0].url, '/app/update/events');

  const es = h.eventSources[0];
  const emitStage = async (seq, state, extra = {}) => {
    es.emit('status', makeStatusSnapshot({
      seq,
      state,
      latest_version: '0.3.5',
      update_available: true,
      manifest,
      ...extra,
    }));
    await h.flushMicrotasks();
  };

  await emitStage(3, 'downloading', {
    can_cancel: true,
    progress: {
      downloaded_bytes: Math.round(542.4 * 1024 * 1024),
      total_bytes: 1374389535,
      percent: 41.4,
      speed_bps: 24.6 * 1024 * 1024,
      eta_seconds: 31,
      resumed_from_bytes: 0,
      cache_hit: false,
    },
  });

  assert.equal(h.byId('app-update-progress-bar').value, 414);
  assert.equal(h.byId('app-update-banner-progress').value, 414);
  assert.equal(h.byId('app-update-banner-progress').classList.contains('hidden'), false);
  assert.match(h.byId('app-update-telemetry-text').textContent, /542\.4 MiB \/ 1\.28 GiB \(41\.4%\)/);
  assert.match(h.byId('app-update-telemetry-text').textContent, /24\.6 MiB\/s/);
  assert.match(h.byId('app-update-telemetry-text').textContent, /ETA 31s/);
  assert.equal(h.byId('app-dialog-cancel').classList.contains('hidden'), false);

  await emitStage(4, 'verifying', {
    can_cancel: true,
    progress: {
      downloaded_bytes: 1374389535,
      total_bytes: 1374389535,
      percent: 100,
      speed_bps: 0,
      eta_seconds: 0,
      resumed_from_bytes: 0,
      cache_hit: false,
    },
  });
  const verifyStep = h.byId('app-update-stepper').querySelectorAll('li[data-stage]')[3];
  assert.equal(verifyStep.classList.contains('is-current'), true);

  await emitStage(5, 'ready_to_install', {
    op_active: true,
    can_cancel: true,
    cached_installer_path: 'C:\\Users\\test\\AppData\\Local\\DGP\\updater\\packages\\ForensicDGP-0.3.5.exe',
    progress: {
      downloaded_bytes: 1374389535,
      total_bytes: 1374389535,
      percent: 100,
      speed_bps: 0,
      eta_seconds: 0,
      resumed_from_bytes: 0,
      cache_hit: true,
    },
  });
  assert.equal(es.closed, false, 'SSE must remain open during ready_to_install when op_active is true');
  assert.equal(h.byId('app-update-cache-badge').classList.contains('hidden'), false);
  assert.match(h.byId('app-update-cache-badge').textContent, /Verified from local cache/i);

  await emitStage(6, 'installing', { op_active: true, can_cancel: false });
  assert.equal(es.closed, false);
  assert.equal(h.byId('app-dialog-cancel').classList.contains('hidden'), true);

  await emitStage(7, 'restarting', { op_active: false, can_cancel: false });
  assert.equal(es.closed, true);

  // Strict CSP: ZERO element.style.* writes and ZERO innerHTML writes anywhere!
  assert.equal(h.styleWrites.length, 0, `Unexpected inline style writes: ${JSON.stringify(h.styleWrites)}`);
  assert.doesNotMatch(h.source, /\.style\./, 'updater.js must never mutate .style.*');
  assert.doesNotMatch(h.source, /\.innerHTML\b/, 'updater.js must never assign innerHTML');
});

test('Scenario 3: Cancel -> cancelled -> Resume transitions and SHA-256 clipboard copy', async () => {
  const manifest = makeManifest({ sha256: 'b'.repeat(64) });
  let installAttempts = 0;

  const h = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async (url, init) => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'downloading',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            can_cancel: true,
            progress: {
              downloaded_bytes: 540 * 1024 * 1024,
              total_bytes: 1374389535,
              percent: 41.2,
              speed_bps: 15 * 1024 * 1024,
              eta_seconds: 50,
              resumed_from_bytes: 0,
              cache_hit: false,
            },
          }),
        };
      }
      if (url === '/app/update/cancel') {
        assert.deepEqual(JSON.parse(init.body), {});
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            seq: 5,
            state: 'cancelled',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            can_cancel: false,
            progress: {
              downloaded_bytes: 540 * 1024 * 1024,
              total_bytes: 1374389535,
              percent: 41.2,
              speed_bps: 0,
              eta_seconds: null,
              resumed_from_bytes: 0,
              cache_hit: false,
            },
          }),
        };
      }
      if (url === '/app/update/install') {
        installAttempts += 1;
        return {
          ok: true,
          status: 202,
          json: async () => makeStatusSnapshot({
            seq: 6,
            state: 'downloading',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            can_cancel: true,
            progress: {
              downloaded_bytes: 542 * 1024 * 1024,
              total_bytes: 1374389535,
              percent: 41.4,
              speed_bps: 22 * 1024 * 1024,
              eta_seconds: 34,
              resumed_from_bytes: 540 * 1024 * 1024,
              cache_hit: false,
            },
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h.flushMicrotasks();

  // Copy SHA-256
  await h.byId('app-copy-sha256').click();
  await h.flushMicrotasks();
  assert.deepEqual(h.clipboardWrites, ['b'.repeat(64)]);
  assert.match(h.byId('app-copy-sha256-status').textContent, /Copied/i);

  // Cancel active download
  await h.byId('app-dialog-cancel').click();
  await h.flushMicrotasks();
  assert.match(h.byId('app-update-stage-summary').textContent, /cancelled/i);
  assert.match(h.byId('app-dialog-install').textContent, /Resume/i);

  // Resume download
  await h.byId('app-dialog-install').click();
  await h.flushMicrotasks();
  assert.equal(installAttempts, 1);
  assert.equal(h.byId('app-update-cache-badge').classList.contains('hidden'), false);
  assert.match(h.byId('app-update-cache-badge').textContent, /Resumed from 540\.0 MiB/i);
});

test('Scenario 4: instance_id restart handshake ignores premature version, reloads on new instance_id, and recovers on timeout', async () => {
  const manifest = makeManifest();
  let statusPollCount = 0;

  // 4a. Premature version on same instance_id -> ignore; drop -> new instance_id -> reload
  const h1 = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        statusPollCount += 1;
        if (statusPollCount === 1) {
          return {
            ok: true,
            status: 200,
            json: async () => makeStatusSnapshot({
              instance_id: 'old-instance-1',
              state: 'update_available',
              latest_version: '0.3.5',
              update_available: true,
              manifest,
            }),
          };
        }
        if (statusPollCount === 2) {
          // Premature: same instance_id AND no connection drop yet, even though version says 0.3.5!
          return {
            ok: true,
            status: 200,
            json: async () => makeStatusSnapshot({
              instance_id: 'old-instance-1',
              state: 'restarting',
              current_version: '0.3.5',
            }),
          };
        }
        if (statusPollCount === 3) {
          // Expected disconnect during restart
          throw new Error('Failed to fetch');
        }
        // New instance is up!
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            instance_id: 'new-instance-2',
            state: 'idle',
            current_version: '0.3.5',
          }),
        };
      }
      if (url === '/app/update/install') {
        return {
          ok: true,
          status: 202,
          json: async () => makeStatusSnapshot({
            instance_id: 'old-instance-1',
            seq: 2,
            state: 'restarting',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h1.flushMicrotasks();

  await h1.byId('app-install-update').click();
  await h1.flushMicrotasks();

  // Poll 2 (premature same instance_id) -> must NOT reload!
  await h1.advanceTime(1000);
  assert.equal(h1.reloadCalls.length, 0, 'Must ignore premature version while instance_id unchanged');

  // Poll 3 (network drop) -> suppressed error, no reload yet
  await h1.advanceTime(1000);
  assert.equal(h1.reloadCalls.length, 0);
  assert.equal(h1.byId('app-update-error-box').classList.contains('hidden'), true);

  // Poll 4 (new instance_id) -> triggers reload!
  await h1.advanceTime(1000);
  assert.equal(h1.reloadCalls.length, 1);

  // 4b. Timeout recovery after 90s re-enables buttons gracefully
  let t2Polls = 0;
  const h2 = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        t2Polls += 1;
        if (t2Polls === 1) {
          return {
            ok: true,
            status: 200,
            json: async () => makeStatusSnapshot({
              instance_id: 'old-instance-9',
              state: 'update_available',
              latest_version: '0.3.5',
              update_available: true,
              manifest,
            }),
          };
        }
        throw new Error('ECONNREFUSED');
      }
      if (url === '/app/update/install') {
        return {
          ok: true,
          status: 202,
          json: async () => makeStatusSnapshot({
            instance_id: 'old-instance-9',
            seq: 2,
            state: 'restarting',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h2.flushMicrotasks();
  await h2.byId('app-install-update').click();
  await h2.flushMicrotasks();
  assert.equal(h2.byId('app-install-update').disabled, true);

  // Advance past 90s budget
  for (let i = 0; i < 92; i++) {
    await h2.advanceTime(1000);
  }
  assert.equal(h2.reloadCalls.length, 0);
  assert.equal(h2.byId('app-install-update').disabled, false, 'Install button must re-enable cleanly after restart timeout');
  assert.equal(h2.byId('app-dialog-install').disabled, false);
  assert.equal(h2.byId('app-check-update').disabled, false, 'Menu Check button must unlock after restart timeout');
  assert.equal(h2.byId('app-dialog-check').disabled, false, 'Dialog Check button must unlock after restart timeout');
  assert.equal(h2.win.dgpUpdater.getState().state, 'error');
  assert.equal(h2.win.dgpUpdater.getState().error.code, 'reconnect_timeout');
  assert.match(h2.byId('app-update-stage-summary').textContent, /desktop|reload/i);

  // Dismissing the timed-out banner must hide it cleanly (not fall back into restarting)
  await h2.byId('app-update-dismiss').click();
  await h2.flushMicrotasks();
  assert.equal(h2.byId('app-update-prompt').classList.contains('hidden'), true);

  // 4c. Clicking banner Retry after reconnect timeout actually sends a new POST /app/update/install
  let t3Installs = 0;
  let t3Statuses = 0;
  const h3 = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        t3Statuses += 1;
        if (t3Statuses === 1) {
          return {
            ok: true,
            status: 200,
            json: async () => makeStatusSnapshot({
              instance_id: 'old-instance-10',
              state: 'update_available',
              latest_version: '0.3.5',
              update_available: true,
              manifest,
            }),
          };
        }
        throw new Error('ECONNREFUSED');
      }
      if (url === '/app/update/install') {
        t3Installs += 1;
        return {
          ok: true,
          status: 202,
          json: async () => makeStatusSnapshot({
            instance_id: 'old-instance-10',
            seq: 2 + t3Installs,
            state: t3Installs === 1 ? 'restarting' : 'downloading',
            op_active: t3Installs > 1,
            latest_version: '0.3.5',
            update_available: true,
            manifest,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h3.flushMicrotasks();
  await h3.byId('app-install-update').click();
  await h3.flushMicrotasks();
  for (let i = 0; i < 92; i++) {
    await h3.advanceTime(1000);
  }
  assert.equal(t3Installs, 1);
  await h3.byId('app-install-update').click();
  await h3.flushMicrotasks();
  assert.equal(t3Installs, 2, 'Clicking Retry on timed-out banner must initiate a new install POST');
});

test('Scenario 5: active-work busy warning blocks accidental restart until stage_only or explicit force confirm, and standalone_installer launches wizard truthfully', async () => {
  const manifest = makeManifest();
  const installBodies = [];

  const h = buildUpdaterHarness({
    busy: true,
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async (url, init) => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'update_available',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            busy: true,
          }),
        };
      }
      if (url === '/app/update/install') {
        const body = JSON.parse(init.body);
        installBodies.push(body);
        return {
          ok: true,
          status: 202,
          json: async () => makeStatusSnapshot({
            seq: 2 + installBodies.length,
            state: body.stage_only ? 'ready_to_install' : 'installing',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            busy: true,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await h.flushMicrotasks();

  // Clicking Install while busy MUST NOT send install POST; must open Update Center with busy warning
  await h.byId('app-install-update').click();
  await h.flushMicrotasks();
  assert.equal(installBodies.length, 0, 'Must block accidental restart while busy');
  assert.equal(h.byId('app-update-dialog').open, true);
  assert.equal(h.byId('app-update-busy-warning').classList.contains('hidden'), false);

  // Download & Stage (stage_only: true) succeeds safely while busy
  await h.byId('app-dialog-stage').click();
  await h.flushMicrotasks();
  assert.equal(installBodies.length, 1);
  assert.equal(installBodies[0].stage_only, true);
  assert.equal(installBodies[0].allow_while_busy, false);

  // Explicit force confirmation allows install with allow_while_busy: true
  h.byId('app-update-force-confirm').checked = true;
  await h.byId('app-update-force-confirm').dispatchEvent({ type: 'change' });
  await h.byId('app-dialog-install').click();
  await h.flushMicrotasks();
  assert.equal(installBodies.length, 2);
  assert.equal(installBodies[1].stage_only, false);
  assert.equal(installBodies[1].allow_while_busy, true);

  // Standalone installer mode shows truthful "Launch Verified Setup Wizard" and passes launch_installer: true
  const standaloneBodies = [];
  const hStandalone = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async (url, init) => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            mode: 'standalone_installer',
            state: 'ready_to_install',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            cached_installer_path: 'C:\\Users\\test\\AppData\\Local\\DGP\\updater\\packages\\ForensicDGP-0.3.5.exe',
          }),
        };
      }
      if (url === '/app/update/install') {
        const body = JSON.parse(init.body);
        standaloneBodies.push(body);
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            mode: 'standalone_installer',
            state: 'completed',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            cached_installer_path: 'C:\\Users\\test\\AppData\\Local\\DGP\\updater\\packages\\ForensicDGP-0.3.5.exe',
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hStandalone.flushMicrotasks();
  assert.match(hStandalone.byId('app-dialog-install').textContent, /Launch Verified Setup Wizard/i);
  await hStandalone.byId('app-dialog-install').click();
  await hStandalone.flushMicrotasks();
  assert.equal(standaloneBodies.length, 1);
  assert.equal(standaloneBodies[0].launch_installer, true);
  assert.equal(hStandalone.reloadCalls.length, 0);
});

test('Scenario 6: WAI-ARIA keyboard navigation on menu and post-update last_install_result success/failure banners', async () => {
  // 6a. Success post-update result + keyboard navigation + About dialog wiring
  const hSuccess = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'idle',
            current_version: '0.3.5',
            last_install_result: {
              status: 'succeeded',
              target_version: '0.3.5',
              previous_version: '0.3.4',
              installed_version: '0.3.5',
              exit_code: 0,
              timestamp: '2026-12-13T12:00:00Z',
            },
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hSuccess.flushMicrotasks();

  assert.equal(hSuccess.byId('app-update-prompt').classList.contains('hidden'), false);
  assert.match(hSuccess.byId('app-update-prompt-text').textContent, /Updated to v0\.3\.5/);

  // Open menu and test ArrowDown / ArrowUp / Home / End / Escape / Tab
  await hSuccess.byId('app-menu-button').click();
  assert.equal(hSuccess.byId('app-menu-dropdown').classList.contains('hidden'), false);
  assert.equal(hSuccess.byId('app-menu-button').getAttribute('aria-expanded'), 'true');
  assert.equal(hSuccess.doc.activeElement, hSuccess.byId('app-check-update'));

  await hSuccess.byId('app-menu-items').dispatchEvent({ type: 'keydown', key: 'ArrowDown' });
  assert.equal(hSuccess.doc.activeElement, hSuccess.byId('app-open-update-center'));

  await hSuccess.byId('app-menu-items').dispatchEvent({ type: 'keydown', key: 'End' });
  assert.equal(hSuccess.doc.activeElement, hSuccess.byId('app-open-about'));

  await hSuccess.byId('app-menu-items').dispatchEvent({ type: 'keydown', key: 'Home' });
  assert.equal(hSuccess.doc.activeElement, hSuccess.byId('app-check-update'));

  await hSuccess.byId('app-menu-items').dispatchEvent({ type: 'keydown', key: 'ArrowUp' });
  assert.equal(hSuccess.doc.activeElement, hSuccess.byId('app-open-about'));

  await hSuccess.byId('app-menu-items').dispatchEvent({ type: 'keydown', key: 'Escape' });
  assert.equal(hSuccess.byId('app-menu-dropdown').classList.contains('hidden'), true);
  assert.equal(hSuccess.doc.activeElement, hSuccess.byId('app-menu-button'));

  // Reopen and test Tab closes menu
  await hSuccess.byId('app-menu-button').click();
  await hSuccess.byId('app-menu-items').dispatchEvent({ type: 'keydown', key: 'Tab' });
  assert.equal(hSuccess.byId('app-menu-dropdown').classList.contains('hidden'), true);

  // Open About Forensic DGP dialog from menu and verify version text injected cleanly
  await hSuccess.byId('app-menu-button').click();
  await hSuccess.byId('app-open-about').click();
  assert.equal(hSuccess.byId('about-dialog').open, true);
  const aboutVersionNode = hSuccess.byId('about-dialog').children.find(c => c.id === 'about-app-version');
  assert.ok(aboutVersionNode, 'Expected #about-app-version injected into #about-dialog');
  assert.match(aboutVersionNode.textContent, /v0\.3\.5/);

  // 6b. Failed post-update result renders diagnostics banner and log excerpt in Update Center
  const hFail = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'update_available',
            current_version: '0.3.4',
            latest_version: '0.3.5',
            update_available: true,
            manifest: makeManifest(),
            last_install_result: {
              status: 'failed',
              target_version: '0.3.5',
              previous_version: '0.3.4',
              exit_code: 5,
              code: 'installer_nonzero_exit',
              log_path: 'C:\\Users\\test\\AppData\\Local\\DGP\\updater\\logs\\inno-install-0.3.5.log',
              log_excerpt: 'Inno Setup failed with exit code 5 (access denied).',
              timestamp: '2026-12-13T12:05:00Z',
            },
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hFail.flushMicrotasks();

  assert.equal(hFail.byId('app-update-prompt').classList.contains('hidden'), false);
  assert.match(hFail.byId('app-update-prompt-text').textContent, /failed/i);
  assert.equal(hFail.byId('app-update-last-result').classList.contains('hidden'), false);
  assert.equal(hFail.byId('app-update-last-result-log').classList.contains('hidden'), false);
  assert.match(hFail.byId('app-update-last-result-log').textContent, /exit code 5/);
});

test('Scenario 7: regression guards for SSE ready_to_install(op_active), client seq drift, and invalid SHA-256 clipboard blocking', async () => {
  const manifest = makeManifest();

  // 7a. ready_to_install with op_active: false (stage_only) closes SSE cleanly
  const hStage = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            seq: 1,
            state: 'update_available',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
          }),
        };
      }
      if (url === '/app/update/install') {
        return {
          ok: true,
          status: 202,
          json: async () => makeStatusSnapshot({
            seq: 2,
            state: 'downloading',
            op_active: true,
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            can_cancel: true,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hStage.flushMicrotasks();
  await hStage.byId('app-dialog-stage').click();
  await hStage.flushMicrotasks();
  assert.equal(hStage.eventSources.length, 1);
  assert.equal(hStage.eventSources[0].closed, false);
  hStage.eventSources[0].emit('status', makeStatusSnapshot({
    seq: 3,
    state: 'ready_to_install',
    op_active: false,
    latest_version: '0.3.5',
    update_available: true,
    manifest,
  }));
  await hStage.flushMicrotasks();
  assert.equal(hStage.eventSources[0].closed, true, 'SSE must close when ready_to_install has op_active: false');

  // 7b. Client-synthesized errors (2x 409) must NOT drift seq ahead of server seq
  let attempt = 0;
  const hSeq = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            instance_id: 'inst-seq-1',
            seq: 2,
            state: 'update_available',
            latest_version: '0.3.5',
            update_available: true,
            manifest,
          }),
        };
      }
      if (url === '/app/update/install') {
        attempt += 1;
        if (attempt <= 2) {
          return {
            ok: false,
            status: 409,
            json: async () => ({ detail: 'Active processing is running.' }),
          };
        }
        return {
          ok: true,
          status: 202,
          json: async () => makeStatusSnapshot({
            instance_id: 'inst-seq-1',
            seq: 3,
            state: 'downloading',
            op_active: true,
            latest_version: '0.3.5',
            update_available: true,
            manifest,
            can_cancel: true,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hSeq.flushMicrotasks();

  await hSeq.byId('app-dialog-install').click();
  await hSeq.flushMicrotasks();
  assert.equal(hSeq.win.dgpUpdater.getState().state, 'error');
  assert.equal(hSeq.win.dgpUpdater.getState().seq, 2);

  await hSeq.byId('app-dialog-install').click();
  await hSeq.flushMicrotasks();
  assert.equal(hSeq.win.dgpUpdater.getState().state, 'error');
  assert.equal(hSeq.win.dgpUpdater.getState().seq, 2);

  // 3rd attempt succeeds with server seq=3 -> must NOT be dropped, must open SSE!
  await hSeq.byId('app-dialog-install').click();
  await hSeq.flushMicrotasks();
  assert.equal(hSeq.win.dgpUpdater.getState().state, 'downloading');
  assert.equal(hSeq.win.dgpUpdater.getState().seq, 3);
  assert.equal(hSeq.eventSources.length, 1);

  // 7c. Non-64-hex manifest.sha256 disables Copy button and blocks clipboard write
  const badShaManifest = makeManifest({ sha256: 'not-a-valid-sha256; rm -rf /' });
  const hBadSha = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'up_to_date',
            current_version: '0.3.5',
            manifest: badShaManifest,
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hBadSha.flushMicrotasks();
  assert.equal(hBadSha.byId('app-copy-sha256').disabled, true, 'Invalid SHA-256 must disable copy button');
  // Even if click event is dispatched directly bypassing disabled attribute, clipboard write must be blocked
  await hBadSha.byId('app-copy-sha256').dispatchEvent({ type: 'click' });
  await hBadSha.flushMicrotasks();
  assert.equal(hBadSha.clipboardWrites.length, 0, 'Invalid SHA-256 must never be written to clipboard');
});

test('Scenario 8: up_to_date/completed hide install controls, check-phase error retries check, and dgpUpdaterBridge.hasActiveInput detects createRestorationQueue items', async () => {
  // 8a. up_to_date with latest_version === current_version hides Install, Stage, and Skip controls
  const hUpToDate = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'up_to_date',
            current_version: '0.3.4',
            latest_version: '0.3.4',
            update_available: false,
            manifest: makeManifest({ version: '0.3.4' }),
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hUpToDate.flushMicrotasks();
  assert.equal(hUpToDate.byId('app-dialog-install').classList.contains('hidden'), true, 'Install must stay hidden when up_to_date');
  assert.equal(hUpToDate.byId('app-dialog-stage').classList.contains('hidden'), true, 'Stage must stay hidden when up_to_date');
  assert.equal(hUpToDate.byId('app-dialog-skip').classList.contains('hidden'), true, 'Skip must stay hidden when up_to_date');
  assert.equal(hUpToDate.byId('app-update-target-version').textContent, 'Up to date');

  // 8b. completed hides Install, Stage, and Skip controls even if latest_version is populated
  const hCompleted = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            mode: 'standalone_installer',
            state: 'completed',
            current_version: '0.3.4',
            latest_version: '0.3.5',
            update_available: true,
            manifest: makeManifest(),
          }),
        };
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hCompleted.flushMicrotasks();
  assert.equal(hCompleted.byId('app-dialog-install').classList.contains('hidden'), true, 'Install must stay hidden when completed');
  assert.equal(hCompleted.byId('app-dialog-stage').classList.contains('hidden'), true, 'Stage must stay hidden when completed');
  assert.equal(hCompleted.byId('app-dialog-skip').classList.contains('hidden'), true, 'Skip must stay hidden when completed');

  // 8c. Check-phase error (!update_available) banner Retry retries /app/update/check, NOT /app/update/install
  let retryCheckCount = 0;
  let retryInstallCount = 0;
  const hCheckErr = buildUpdaterHarness({
    localStorage: { dgp_updater_prefs_v1: JSON.stringify({ autoCheck: false, snoozedUntil: 0, skippedVersion: null }) },
    fetch: async url => {
      if (url === '/app/update/status') {
        return {
          ok: true,
          status: 200,
          json: async () => makeStatusSnapshot({
            state: 'error',
            current_version: '0.3.4',
            latest_version: '0.3.4',
            update_available: false,
            error: { message: 'Manifest server returned HTTP 503.', code: 'check_failed', retry_after: null },
          }),
        };
      }
      if (url === '/app/update/check') {
        retryCheckCount += 1;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            status: 'up_to_date',
            update_available: false,
            current_version: '0.3.4',
            latest_version: '0.3.4',
            message: 'Up to date',
          }),
        };
      }
      if (url === '/app/update/install') {
        retryInstallCount += 1;
        throw new Error('Should not call /app/update/install on check-phase error retry');
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });
  await hCheckErr.flushMicrotasks();
  assert.equal(hCheckErr.byId('app-install-update').textContent, 'Retry Check');
  await hCheckErr.byId('app-install-update').click();
  await hCheckErr.flushMicrotasks();
  assert.equal(retryCheckCount, 1);
  assert.equal(retryInstallCount, 0);

  // 8d. Real implementation.js + restoration_queue.js: dgpUpdaterBridge.hasActiveInput() detects queue .items
  const implNodes = new Map();
  const makeImplEl = (tag = 'div', id = '') => {
    const el = new MockElement(tag, id);
    el.options = el.children;
    el.files = [];
    el.hidden = false;
    el.replaceChildren = (...nodes) => {
      el.children.length = 0;
      el.append(...nodes);
    };
    el.getContext = () => ({
      clearRect() {},
      drawImage() {},
      fillRect() {},
      strokeRect() {},
      beginPath() {},
      moveTo() {},
      lineTo() {},
      stroke() {},
      fill() {},
      save() {},
      restore() {},
      setLineDash() {},
      putImageData() {},
      getImageData: () => ({ data: new Uint8ClampedArray(16) }),
      createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w * h * 4)) }),
    });
    if (id) implNodes.set(id, el);
    return el;
  };
  const implBody = makeImplEl('body');
  const implDoc = {
    body: implBody,
    documentElement: makeImplEl('html'),
    getElementById(id) {
      if (!implNodes.has(id)) {
        const created = makeImplEl(id.includes('canvas') || id === 'brush-editor' ? 'canvas' : 'div', id);
        created.parentElement = implBody;
      }
      return implNodes.get(id);
    },
    createElement(tag) { return makeImplEl(tag); },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    addEventListener() {},
  };
  const implWin = {
    document: implDoc,
    location: { reload() {} },
    addEventListener() {},
    dispatchEvent() {},
    captureGeometry: require('../static/capture_geometry.js'),
  };
  implWin.window = implWin;
  const implSandbox = {
    window: implWin,
    document: implDoc,
    Event: class { constructor(type) { this.type = type; } },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; Object.assign(this, init); } },
    Image: class { constructor() { this.naturalWidth = 256; this.naturalHeight = 256; } async decode() {} },
    URL: { createObjectURL: () => 'blob:mock-face', revokeObjectURL() {} },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
    fetch: async url => {
      if (url === '/face/restoration/status') {
        return {
          ok: true,
          json: async () => ({
            available: true,
            maximum_restore_forwards: 1,
            maximum_off_forwards: 0,
            automatic_preparation: false,
            controller: { selection: 'preconditioned_v34_codeformer' },
          }),
        };
      }
      throw new Error(`Unexpected implementation.js fetch: ${url}`);
    },
    Uint8Array, Uint8ClampedArray, Uint32Array, DataView, TextEncoder, Array, Math, Number, String, Boolean, JSON, Promise, Error, Object, Set, Map,
  };
  const queueSrc = fs.readFileSync(path.join(APP_ROOT, 'static', 'restoration_queue.js'), 'utf8');
  const implSrc = fs.readFileSync(IMPL_JS_PATH, 'utf8');
  vm.runInNewContext(queueSrc, implSandbox, { filename: 'restoration_queue.js' });
  implWin.createRestorationQueue = implSandbox.createRestorationQueue;
  vm.runInNewContext(implSrc, implSandbox, { filename: 'implementation.js' });
  for (let i = 0; i < 12; i++) await Promise.resolve();
  assert.equal(typeof implWin.dgpUpdaterBridge.hasActiveInput, 'function');
  assert.equal(implWin.dgpUpdaterBridge.isBusy(), false);
  assert.equal(implWin.dgpUpdaterBridge.hasActiveInput(), false, 'hasActiveInput must be false when no file or video queue loaded');

  const adopted = implWin.restorationInput.useVideo([
    { faceNumber: 1, file: { name: 'face1.png', size: 128, type: 'image/png' }, box: [0, 0, 100, 100] },
  ], { token: 'tok-1', isCurrent: () => true });
  assert.equal(adopted, true);
  assert.equal(implWin.dgpUpdaterBridge.hasActiveInput(), true, 'hasActiveInput must detect populated createRestorationQueue() items');

  implWin.restorationInput.clearVideoBatch();
  assert.equal(implWin.dgpUpdaterBridge.hasActiveInput(), false, 'hasActiveInput must return false after clearVideoBatch()');
});

test('Static markup, CSS, CSP, and regression guardrails remain intact', () => {
  const html = fs.readFileSync(HTML_PATH, 'utf8');
  const implJs = fs.readFileSync(IMPL_JS_PATH, 'utf8');
  const vwCss = fs.readFileSync(VW_CSS_PATH, 'utf8');
  const updaterCss = fs.readFileSync(UPDATER_CSS_PATH, 'utf8');

  // Zero inline style attributes in implementation.html & hardened CSP directives
  assert.doesNotMatch(html, /\sstyle\s*=/i, 'implementation.html must not contain inline style attributes');
  assert.match(html, /base-uri 'self'/);
  assert.match(html, /object-src 'none'/);
  assert.match(html, /form-action 'self'/);

  // Cache-busting versions and script/link references
  assert.match(html, /\/static\/implementation\.js\?v=5\d+/);
  assert.match(html, /\/static\/viewport-workbench\.css\?v=37/);
  assert.match(html, /\/static\/updater\.css\?v=1/);
  assert.match(html, /\/static\/updater\.js\?v=1/);

  // Required legacy IDs & Update Center dialog
  const requiredIds = [
    'app-update-prompt', 'app-update-prompt-text', 'app-install-update',
    'app-menu-container', 'app-menu-button', 'app-menu-dropdown',
    'app-check-update', 'app-update-status', 'app-update-dialog',
    'app-update-progress-bar', 'app-menu-items',
  ];
  assert.ok(requiredIds.length > 0);
  for (const id of requiredIds) {
    assert.ok(html.includes(`id="${id}"`), `Missing id="${id}" in implementation.html`);
  }

  // Required CSS substrings for test_app_updater.py
  assert.ok(vwCss.includes('.app-update-prompt.hidden { display: none !important; }'));
  assert.ok(vwCss.includes('.app-menu-dropdown.hidden { display: none !important; }'));
  assert.ok(vwCss.includes('z-index: 1200;'));

  // Required endpoint literals and bridge in implementation.js
  assert.ok(implJs.includes("'/app/version'"));
  assert.ok(implJs.includes("'/app/update/check'"));
  assert.ok(implJs.includes("'/app/update/install'"));
  assert.ok(implJs.includes('window.dgpUpdaterBridge'));
  assert.ok(implJs.includes('window.dgpUpdaterManaged'));

  // Updater CSS covers responsive breakpoints and reduced motion
  assert.match(updaterCss, /@media\s*\(max-width:\s*800px\)/);
  assert.match(updaterCss, /prefers-reduced-motion/);
});
