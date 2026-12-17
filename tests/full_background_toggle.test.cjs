const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const captureGeometry = require('../static/capture_geometry.js');

const PNG_1X1 = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
const PNG_ISO = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=';
const PNG_FULL_BG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=';

function makeClassList() {
  const set = new Set();
  return {
    add(...names) { for (const n of names) set.add(n); },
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
    clear() { set.clear(); },
  };
}

class MockNode {
  constructor(tagName = 'div', id = '') {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.children = [];
    this.parentElement = null;
    this.attributes = new Map();
    this.listeners = new Map();
    this.classList = makeClassList();
    this.dataset = {};
    this.style = {};
    this.textContent = '';
    this.value = '';
    this.disabled = false;
    this.checked = false;
    this.open = false;
    this.hidden = false;
    this.width = 0;
    this.height = 0;
    this.files = [];
    this.options = this.children;
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n && typeof n === 'object') { n.parentElement = this; this.children.push(n); }
    }
  }
  appendChild(node) { this.append(node); return node; }
  replaceChildren(...nodes) { this.children.length = 0; this.append(...nodes); }
  add(opt) { this.append(opt); }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  async dispatchEvent(event) {
    const evt = { preventDefault() {}, target: this, ...event };
    for (const fn of this.listeners.get(evt.type) || []) await fn(evt);
  }
  setAttribute(name, val) { this.attributes.set(name, String(val)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  hasAttribute(name) { return this.attributes.has(name); }
  removeAttribute(name) {
    this.attributes.delete(name);
    if (name === 'href') delete this.href;
    if (name === 'src') delete this.src;
  }
  createCaption() { const el = new MockNode('caption'); this.append(el); return el; }
  createTHead() { const el = new MockNode('thead'); this.append(el); return el; }
  createTBody() { const el = new MockNode('tbody'); this.append(el); return el; }
  insertRow() { const el = new MockNode('tr'); this.append(el); return el; }
  insertCell() { const el = new MockNode('td'); this.append(el); return el; }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  closest(sel) { return sel === '.work-screen' ? (this._screen || (this._screen = new MockNode('section'))) : null; }
  matches() { return false; }
  focus() {}
  getBoundingClientRect() { return { left: 0, top: 0, width: 256, height: 256 }; }
  getContext() {
    return {
      clearRect() {},
      drawImage() {},
      getImageData(x, y, w, h) { return { data: new Uint8ClampedArray(w * h * 4), width: w, height: h }; },
      putImageData() {},
      save() {},
      restore() {},
      beginPath() {},
      rect() {},
      fill() {},
      strokeRect() {},
      fillRect() {},
    };
  }
  toDataURL() { return PNG_1X1; }
}

function createHarness(restorePayloadProvider) {
  const elements = new Map();
  const byId = id => {
    if (!elements.has(id)) {
      const tag = id === 'picture-face' || id === 'brush-model' || id === 'brush-restoration' || id === 'brush-preparation'
        ? 'select'
        : id === 'brush-editor' || id === 'picture-crop-canvas' ? 'canvas' : 'div';
      const el = new MockNode(tag, id);
      if (id === 'brush-restoration') el.value = 'auto';
      if (id === 'brush-preparation') el.value = 'bypass';
      if (id === 'brush-model') el.value = 'v3';
      if (id === 'brush-size') el.value = '10';
      if (id === 'brush-radius') el.value = '1';
      if (id === 'brush-action') el.value = 'paint';
      if (id === 'brush-plane') el.value = 'protect';
      if (id === 'brush-toggle-full-bg') {
        el.classList.add('hidden');
        el.disabled = true;
        el.setAttribute('aria-pressed', 'false');
        el.textContent = 'Show Full Background';
      }
      elements.set(id, el);
    }
    return elements.get(id);
  };

  class MockImage {
    constructor() { this.src = ''; this.naturalWidth = 256; this.naturalHeight = 256; }
    async decode() { this.naturalWidth = 256; this.naturalHeight = 256; }
  }

  class MockFormData {
    constructor() { this._map = new Map(); }
    append(k, v) { this._map.set(k, v); }
    get(k) { return this._map.get(k); }
  }

  class MockCustomEvent {
    constructor(type, init = {}) { this.type = type; this.detail = init.detail; }
  }

  const windowObj = {
    captureGeometry,
    addEventListener() {},
    dispatchEvent() {},
    location: {},
  };

  const sandbox = {
    window: windowObj,
    document: {
      getElementById: byId,
      createElement: tag => new MockNode(tag),
      querySelector: () => null,
      querySelectorAll: () => [],
    },
    Image: MockImage,
    ImageData: class { constructor(data, w, h) { this.data = data; this.width = w; this.height = h; } },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
    FormData: MockFormData,
    Option: class extends MockNode { constructor(t, v) { super('option'); this.textContent = t; this.value = v; } },
    Event: class { constructor(type) { this.type = type; } },
    CustomEvent: MockCustomEvent,
    URL: { createObjectURL: () => PNG_1X1, revokeObjectURL() {} },
    Blob: class { constructor(parts, opts) { this.parts = parts; this.type = opts?.type || ''; this.size = 16; } },
    File: class { constructor(parts, name, opts) { this.name = name; this.type = opts?.type || ''; this.size = 16; } },
    fetch: async url => {
      if (url.endsWith('/status')) {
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
      if (url.endsWith('/inspect')) {
        return {
          ok: true,
          json: async () => ({
            width: 256,
            height: 256,
            neural_calls: 0,
            source: PNG_1X1,
            face_crops: [],
            recommended_index: 0,
          }),
        };
      }
      if (url.endsWith('/restore')) {
        return { ok: true, json: async () => restorePayloadProvider() };
      }
      return { ok: true, json: async () => ({}) };
    },
    setTimeout,
    clearTimeout,
    console,
  };
  sandbox.globalThis = sandbox;
  const code = fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8');
  vm.runInNewContext(code, sandbox);
  return { byId, sandbox };
}

test('implementation.html includes hidden disabled #brush-toggle-full-bg button with zero inline styles', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'templates', 'implementation.html'), 'utf8');
  const match = html.match(/<button[^>]*id="brush-toggle-full-bg"[^>]*>Show Full Background<\/button>/);
  assert.ok(match, 'Expected #brush-toggle-full-bg button in Step 4 Restored panel');
  assert.match(match[0], /class="[^"]*\bhidden\b[^"]*"/);
  assert.match(match[0], /\bdisabled\b/);
  assert.match(match[0], /aria-pressed="false"/);
  assert.doesNotMatch(match[0], /\bstyle=/);
});

test('Step 4 defaults to Full Background when full_background_result is present, toggles to Visible Face Only, and hides when absent', async () => {
  let nextPayload = {
    original_input: PNG_1X1,
    prepared_input: PNG_1X1,
    result: PNG_ISO,
    full_background_result: PNG_FULL_BG,
    metadata: {
      selection: 'preconditioned_v34_codeformer',
      neural_forward_attempts: 1,
      neural_forward_returns: 1,
      restoration_applied: true,
      seconds: 0.4,
      output_diagnostics: { before: { blur_variance: 10, noise_sigma_255: 2 }, after: { blur_variance: 30, noise_sigma_255: 1 } },
    },
  };

  const { byId, sandbox } = createHarness(() => nextPayload);
  await new Promise(r => setTimeout(r, 0));

  // Load a picture input via restorationInput.use so submit runs cleanly.
  const file = new sandbox.File([new Uint8Array([1, 2, 3])], 'face.png', { type: 'image/png' });
  const loaded = await sandbox.window.restorationInput.use(file);
  assert.equal(loaded, true, `usePicture failed: ${byId('brush-error').textContent}`);

  // Run restore with full_background_result present -> default ON (Full Background).
  await byId('brush-form').dispatchEvent({ type: 'submit' });
  assert.equal(byId('brush-error').textContent, '', `submit failed: ${byId('brush-error').textContent}`);
  const btn = byId('brush-toggle-full-bg');
  const img = byId('brush-result-output');
  const dl = byId('brush-download-output');

  assert.equal(btn.classList.contains('hidden'), false);
  assert.equal(btn.disabled, false);
  assert.equal(btn.getAttribute('aria-pressed'), 'true');
  assert.equal(btn.textContent, 'Visible Face Only');
  assert.equal(img.src, PNG_FULL_BG);
  assert.equal(dl.href, PNG_FULL_BG);
  assert.equal(dl.download, 'restored-picture-full-background.png');

  // Click toggle -> switches to Visible Face Only (isolated result).
  await btn.dispatchEvent({ type: 'click' });
  assert.equal(btn.getAttribute('aria-pressed'), 'false');
  assert.equal(btn.textContent, 'Show Full Background');
  assert.equal(img.src, PNG_ISO);
  assert.equal(dl.href, PNG_ISO);
  assert.equal(dl.download, 'restored-picture.png');

  // Click again -> switches back to Full Background.
  await btn.dispatchEvent({ type: 'click' });
  assert.equal(btn.getAttribute('aria-pressed'), 'true');
  assert.equal(btn.textContent, 'Visible Face Only');
  assert.equal(img.src, PNG_FULL_BG);
  assert.equal(dl.href, PNG_FULL_BG);
  assert.equal(dl.download, 'restored-picture-full-background.png');

  // Run restore WITHOUT full_background_result -> button hidden & disabled.
  nextPayload = { ...nextPayload };
  delete nextPayload.full_background_result;
  await byId('brush-form').dispatchEvent({ type: 'submit' });
  assert.equal(btn.classList.contains('hidden'), true);
  assert.equal(btn.disabled, true);
  assert.equal(btn.getAttribute('aria-pressed'), 'false');
  assert.equal(img.src, PNG_ISO);
});

function createCompletionHarness(fetchImpl) {
  const elements = new Map();
  const observers = [];
  const notifyObservers = (id) => {
    if (id !== 'brush-results' && id !== 'brush-result-output') return;
    for (const cb of observers) cb();
  };

  class ObservedMockNode extends MockNode {
    constructor(tagName, id) {
      super(tagName, id);
      const baseClassList = this.classList;
      this.classList = {
        add(...names) { baseClassList.add(...names); notifyObservers(id); },
        remove(...names) { baseClassList.remove(...names); notifyObservers(id); },
        toggle(name, force) { const r = baseClassList.toggle(name, force); notifyObservers(id); return r; },
        contains(name) { return baseClassList.contains(name); },
        clear() { baseClassList.clear(); notifyObservers(id); },
      };
    }
    get src() { return this.attributes.get('src') ?? ''; }
    set src(val) { this.attributes.set('src', String(val)); notifyObservers(this.id); }
    setAttribute(name, val) { super.setAttribute(name, val); if (name === 'src' || name === 'class') notifyObservers(this.id); }
    removeAttribute(name) { super.removeAttribute(name); if (name === 'src' || name === 'class') notifyObservers(this.id); }
  }

  const byId = id => {
    if (!elements.has(id)) {
      const tag = id === 'completion-editor' ? 'canvas' : 'div';
      const el = new ObservedMockNode(tag, id);
      if (id === 'completion-size') el.value = '17';
      if (id === 'completion-action') el.value = 'paint';
      elements.set(id, el);
    }
    return elements.get(id);
  };

  const windowListeners = new Map();
  const windowObj = {
    addEventListener(type, fn) {
      if (!windowListeners.has(type)) windowListeners.set(type, []);
      windowListeners.get(type).push(fn);
    },
    dispatchEvent(evt) {
      for (const fn of windowListeners.get(evt.type) || []) fn(evt);
    },
    location: {},
  };

  class MockMutationObserver {
    constructor(cb) { this._cb = cb; }
    observe() { observers.push(this._cb); }
    disconnect() {}
  }

  class MockBlob {
    constructor(parts, opts) {
      this.parts = parts;
      this.type = opts?.type || '';
      this._bytes = parts && parts[0] instanceof Uint8Array ? parts[0] : new Uint8Array();
      this.size = this._bytes.length;
    }
    async arrayBuffer() { return this._bytes.buffer.slice(this._bytes.byteOffset, this._bytes.byteOffset + this._bytes.byteLength); }
  }

  class MockFile extends MockBlob {
    constructor(parts, name, opts) { super(parts, opts); this.name = name; }
  }

  class MockFormData {
    constructor() { this._map = new Map(); }
    append(k, v) { this._map.set(k, v); }
    get(k) { return this._map.get(k); }
  }

  const sandbox = {
    window: windowObj,
    document: {
      getElementById: byId,
      createElement: tag => new ObservedMockNode(tag),
      querySelector: () => null,
      querySelectorAll: () => [],
    },
    MutationObserver: MockMutationObserver,
    Image: class { constructor() { this.src = ''; this.naturalWidth = 256; this.naturalHeight = 256; } async decode() {} },
    ImageData: class { constructor(data, w, h) { this.data = data; this.width = w; this.height = h; } },
    Uint8Array,
    Uint8ClampedArray,
    Uint32Array,
    DataView,
    TextEncoder,
    atob,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
    FormData: MockFormData,
    Event: class { constructor(type) { this.type = type; } },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; this.detail = init.detail; } },
    URL: { createObjectURL: () => PNG_1X1, revokeObjectURL() {} },
    Blob: MockBlob,
    File: MockFile,
    fetch: fetchImpl || (async () => ({ ok: true, json: async () => ({ available: true }) })),
    setTimeout,
    clearTimeout,
    console,
  };
  sandbox.globalThis = sandbox;
  const code = fs.readFileSync(path.join(__dirname, '..', 'static', 'completion.js'), 'utf8');
  vm.runInNewContext(code, sandbox);
  return { byId, sandbox, windowObj };
}

test('completion.js keeps #completion-start enabled across toggle and sends active full_background_result by default or face-only when toggled', async () => {
  const fetchCalls = [];
  const { byId, sandbox, windowObj } = createCompletionHarness(async (url, opts) => {
    fetchCalls.push({ url, body: opts?.body });
    if (url.endsWith('/prepare')) {
      return {
        ok: true,
        json: async () => ({ session_id: 'a'.repeat(32), bounds: [0, 0, 256, 256], input_png: PNG_FULL_BG }),
      };
    }
    if (url.endsWith('/propose')) {
      return {
        ok: true,
        json: async () => ({ proposal_id: 'b'.repeat(32), proposal_png: PNG_1X1, metadata: { proposed_mask_pixels: 0 } }),
      };
    }
    return { ok: true, json: async () => ({ available: true }) };
  });

  const brushResults = byId('brush-results');
  const outputImg = byId('brush-result-output');
  const compStart = byId('completion-start');
  const compStage = byId('completion-stage');

  brushResults.classList.remove('hidden');
  outputImg.src = PNG_FULL_BG;

  const originalFile = new sandbox.File([new Uint8Array([1, 2, 3])], 'face.png', { type: 'image/png' });
  windowObj.dispatchEvent(new sandbox.CustomEvent('restoration:completed', {
    detail: {
      originalFile,
      result: {
        original_input: PNG_1X1,
        result: PNG_ISO,
        full_background_result: PNG_FULL_BG,
        metadata: { selection: 'preconditioned_v34_codeformer' },
      },
    },
  }));

  assert.equal(compStart.disabled, false, '#completion-start should be enabled after restoration:completed');
  assert.equal(compStage.classList.contains('hidden'), false);

  // Default view is Full Background -> clicking #completion-start sends full_background_result bytes.
  await compStart.dispatchEvent({ type: 'click' });
  const firstPrepare = fetchCalls.find(c => c.url.endsWith('/prepare'));
  assert.ok(firstPrepare, 'Expected POST /face/completion/prepare call');
  const expectedIsoBytes = Uint8Array.from(atob(PNG_ISO.split(',')[1]), c => c.charCodeAt(0));
  const fullBgBytes = Uint8Array.from(atob(PNG_FULL_BG.split(',')[1]), c => c.charCodeAt(0));
  assert.deepEqual(firstPrepare.body.get('file')._bytes, fullBgBytes, 'POST /prepare must receive full_background_result bytes by default');
  assert.notDeepEqual(firstPrepare.body.get('file')._bytes, expectedIsoBytes);

  // Toggle to Visible Face Only -> must remain enabled and send face-only result PNG bytes.
  outputImg.src = PNG_ISO;
  assert.equal(compStart.disabled, false, '#completion-start must remain enabled when viewing Visible Face Only');
  assert.equal(compStage.classList.contains('hidden'), false);
  fetchCalls.length = 0;
  await compStart.dispatchEvent({ type: 'click' });
  const secondPrepare = fetchCalls.find(c => c.url.endsWith('/prepare'));
  assert.ok(secondPrepare, 'Expected second POST /face/completion/prepare call');
  assert.deepEqual(secondPrepare.body.get('file')._bytes, expectedIsoBytes, 'POST /prepare must receive face-only result PNG bytes when toggled to Visible Face Only');

  // Toggle back to Full Background -> must STILL stay enabled.
  outputImg.src = PNG_FULL_BG;
  assert.equal(compStart.disabled, false, '#completion-start must remain enabled after toggling back to Full Background');
  assert.equal(compStage.classList.contains('hidden'), false);
});

test('completion.js still resets on unrelated/empty src, absent full_background_result, or hidden #brush-results', () => {
  const { byId, sandbox, windowObj } = createCompletionHarness();
  const brushResults = byId('brush-results');
  const outputImg = byId('brush-result-output');
  const compStart = byId('completion-start');
  const compStage = byId('completion-stage');
  const originalFile = new sandbox.File([new Uint8Array([1, 2, 3])], 'face.png', { type: 'image/png' });

  const emitCompleted = (withFullBg) => {
    brushResults.classList.remove('hidden');
    outputImg.src = PNG_ISO;
    const result = {
      original_input: PNG_1X1,
      result: PNG_ISO,
      metadata: { selection: 'preconditioned_v34_codeformer' },
    };
    if (withFullBg) result.full_background_result = PNG_FULL_BG;
    windowObj.dispatchEvent(new sandbox.CustomEvent('restoration:completed', {
      detail: { originalFile, result },
    }));
    assert.equal(compStart.disabled, false);
    assert.equal(compStage.classList.contains('hidden'), false);
  };

  // 1. Unrelated URL triggers reset().
  emitCompleted(true);
  outputImg.src = PNG_1X1;
  assert.equal(compStart.disabled, true, 'Unrelated src must reset and disable #completion-start');
  assert.equal(compStage.classList.contains('hidden'), true);

  // 2. Empty/removed src triggers reset().
  emitCompleted(true);
  outputImg.removeAttribute('src');
  assert.equal(compStart.disabled, true, 'Removed src must reset and disable #completion-start');
  assert.equal(compStage.classList.contains('hidden'), true);

  // 3. Changing src to full_background_result when full_background_result is absent triggers reset().
  emitCompleted(false);
  outputImg.src = PNG_FULL_BG;
  assert.equal(compStart.disabled, true, 'Missing full_background_result must reset on non-primary src');
  assert.equal(compStage.classList.contains('hidden'), true);

  // 4. Hiding #brush-results triggers reset().
  emitCompleted(true);
  brushResults.classList.add('hidden');
  assert.equal(compStart.disabled, true, 'Hiding #brush-results must reset and disable #completion-start');
  assert.equal(compStage.classList.contains('hidden'), true);
});
