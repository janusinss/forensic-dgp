'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class MockClassList {
  constructor() { this._set = new Set(); }
  add(...items) { items.forEach(i => this._set.add(i)); }
  remove(...items) { items.forEach(i => this._set.delete(i)); }
  toggle(item, force) {
    if (force === undefined) {
      if (this._set.has(item)) this._set.delete(item);
      else this._set.add(item);
    } else if (force) this._set.add(item);
    else this._set.delete(item);
  }
  contains(item) { return this._set.has(item); }
}

class MockNode {
  constructor(tag, id = '') {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.classList = new MockClassList();
    this.attributes = new Map();
    this.listeners = new Map();
    this.children = [];
    this.textContent = '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.style = {};
    this.dataset = {};
    this.src = '';
    this.href = '';
    this.width = 256;
    this.height = 256;
  }
  setAttribute(k, v) { this.attributes.set(k, String(v)); if (k === 'src') this.src = String(v); }
  getAttribute(k) { return k === 'src' ? (this.src || null) : (this.attributes.get(k) ?? null); }
  removeAttribute(k) { this.attributes.delete(k); if (k === 'src') this.src = ''; if (k === 'href') this.href = ''; }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  async dispatchEvent(evt) {
    for (const fn of this.listeners.get(evt.type) || []) await fn(evt);
  }
  closest() { return null; }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  replaceChildren() { this.children = []; }
  append(...nodes) { this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  focus() {}
  setPointerCapture() {}
  getBoundingClientRect() { return { left: 0, top: 0, width: 256, height: 256 }; }
  getContext() {
    if (!this._ctx) {
      const ctxOps = [];
      const self = this;
      this._ctx = {
        _ops: ctxOps,
        _lastImageData: null,
        lineWidth: 1,
        strokeStyle: '',
        clearRect() { ctxOps.push('clearRect'); },
        drawImage() { ctxOps.push('drawImage'); },
        getImageData: () => ({ data: self._imageDataBytes ? new Uint8ClampedArray(self._imageDataBytes) : new Uint8ClampedArray(256 * 256 * 4), width: 256, height: 256 }),
        putImageData(imgData) { this._lastImageData = imgData; ctxOps.push('putImageData'); },
        save() { ctxOps.push('save'); },
        restore() { ctxOps.push('restore'); },
        setLineDash(dash) { ctxOps.push(['setLineDash', dash]); },
        beginPath() { ctxOps.push('beginPath'); },
        arc(x, y, r, s, e) { ctxOps.push(['arc', x, y, r, s, e]); },
        stroke() { ctxOps.push('stroke'); },
      };
    }
    return this._ctx;
  }
  toDataURL() { return this._canvasDataUrl || ''; }
  async decode() {}
}

function buildCompletionHarness({ fetchImpl, locationObj = undefined }) {
  const elements = new Map();
  const screens = ['inspect', 'options', 'run', 'result', 'completion-paint', 'completion-tools', 'completion-confirm', 'completion-result'].map(name => {
    const s = new MockNode('section');
    s.dataset = { screen: name };
    s.querySelector = sel => sel === 'h1' ? new MockNode('h1') : sel === '.feedback-slot' ? new MockNode('div') : null;
    s.closest = sel => {
      if (sel === '.hidden') {
        if (['completion-paint', 'completion-tools', 'completion-confirm'].includes(name) && elements.get('completion-editor-section')?.classList.contains('hidden')) {
          return elements.get('completion-editor-section');
        }
        if (name === 'completion-result' && s.classList.contains('hidden')) return s;
        return null;
      }
      return s;
    };
    if (name === 'completion-result') {
      s.id = 'completion-result-section';
      s.classList.add('hidden');
      elements.set('completion-result-section', s);
    }
    return s;
  });

  const confirmScreen = screens.find(s => s.dataset.screen === 'completion-confirm');
  const completionStage = new MockNode('div', 'completion-stage');
  completionStage.classList.add('hidden');
  completionStage.contains = node => screens.some(s => s.dataset.screen.startsWith('completion-') && s === node);
  elements.set('completion-stage', completionStage);

  const observerCallbacks = new Map();
  const byId = id => {
    if (!elements.has(id)) {
      const tag = id === 'brush-form' ? 'form' : id === 'completion-editor' ? 'canvas' : 'div';
      const el = new MockNode(tag, id);
      if (id === 'brush-form') el.contains = () => false;
      if (id === 'completion-loading') el.closest = sel => sel === '.work-screen' ? confirmScreen : null;
      if (id === 'completion-editor-section' || id === 'completion-result-section') el.classList.add('hidden');
      if (id === 'brush-result-output') {
        const origSetAttr = el.setAttribute.bind(el);
        el.setAttribute = (k, v) => {
          origSetAttr(k, v);
          if (k === 'src') {
            for (const cb of observerCallbacks.get(byId('brush-results')) || []) cb();
          }
        };
      }
      if (id === 'completion-size') el.value = '17';
      if (id === 'completion-action') el.value = 'paint';
      if (id === 'completion-opacity') el.value = '45';
      if (id === 'completion-toggle-full-bg') {
        el.classList.add('hidden');
        el.disabled = true;
        el.setAttribute('aria-pressed', 'false');
        el.textContent = 'Show Full Background';
      }
      elements.set(id, el);
    }
    return elements.get(id);
  };

  const resultSection = byId('completion-result-section');
  const origRemove = resultSection.classList.remove.bind(resultSection.classList);
  resultSection.classList.remove = (...names) => {
    origRemove(...names);
    if (!resultSection.classList.contains('hidden')) {
      for (const cb of observerCallbacks.get(resultSection) || []) cb();
    }
  };

  const wizardNavButtons = [new MockNode('button', 'wizard-back-btn')];
  wizardNavButtons[0].dataset = { nav: 'completion-paint', wizardNav: '' };
  elements.set('wizard-back-btn', wizardNavButtons[0]);

  const windowListeners = new Map();
  const sandbox = {
    window: {
      location: locationObj,
      restorationInput: { video: false, clearVideoBatch() {}, confirmPreparation: () => true },
      addEventListener(type, fn) {
        if (!windowListeners.has(type)) windowListeners.set(type, []);
        windowListeners.get(type).push(fn);
      },
      dispatchEvent(evt) {
        for (const fn of windowListeners.get(evt.type) || []) fn(evt);
      },
    },
    document: {
      title: '',
      getElementById: byId,
      querySelectorAll: sel => {
        if (sel === '.work-screen') return screens;
        if (sel === '#completion-stage button[data-wizard-nav]') return wizardNavButtons;
        return [];
      },
      createElement: tag => new MockNode(tag),
      addEventListener(type, fn) {
        if (!windowListeners.has(`doc:${type}`)) windowListeners.set(`doc:${type}`, []);
        windowListeners.get(`doc:${type}`).push(fn);
      },
    },
    MutationObserver: class {
      constructor(cb) { this.cb = cb; }
      observe(target) {
        if (!observerCallbacks.has(target)) observerCallbacks.set(target, []);
        observerCallbacks.get(target).push(this.cb);
      }
    },
    ResizeObserver: class { observe() {} },
    Image: class {
      constructor() { this.src = ''; this.naturalWidth = 256; this.naturalHeight = 256; }
      async decode() {}
    },
    ImageData: class { constructor(data, w, h) { this.data = data; this.width = w; this.height = h; } },
    Blob: class {
      constructor(parts, opts = {}) { this.parts = parts; this.type = opts.type || ''; }
      stream() { return { pipeThrough: () => ({}) }; }
      async arrayBuffer() { return this.parts[0].buffer || new Uint8Array([1, 2, 3]).buffer; }
    },
    Response: class {
      async arrayBuffer() { return new Uint8Array([1, 2, 3, 4]).buffer; }
    },
    CompressionStream: class {},
    File: class {
      constructor(parts, name, opts = {}) { this.parts = parts; this.name = name; this.type = opts.type || ''; this.size = 10; }
    },
    FormData: class {
      constructor() { this._entries = new Map(); }
      append(k, v) { this._entries.set(k, v); }
      get(k) { return this._entries.get(k); }
    },
    Event: class { constructor(type) { this.type = type; } },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; Object.assign(this, init); } },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
    atob: str => Buffer.from(str, 'base64').toString('binary'),
    fetch: fetchImpl,
    console,
    Uint8Array, Uint8ClampedArray, Uint32Array, DataView, TextEncoder, Array, Math, Number, JSON, Promise, Error, Object, Set, Map,
  };

  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'static', 'viewport-workbench.js'), 'utf8'), sandbox, { filename: 'viewport-workbench.js' });
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'static', 'completion.js'), 'utf8'), sandbox, { filename: 'completion.js' });
  return { sandbox, byId, screens };
}

test('implementation.html exposes Auto-detect, Edit removal area, dynamic mask caption, and bumps cache-busting query versions', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'templates', 'implementation.html'), 'utf8');
  assert.match(html, /<button id="completion-propose" class="tool-btn" type="button">Auto-detect<\/button>/);
  assert.match(html, /<button id="completion-manual-start" class="tool-btn" type="button" disabled>Paint manually<\/button>/);
  assert.match(html, /<button id="completion-refine-mask" class="tool-btn" type="button" disabled>Clean edges &amp; fill holes<\/button>/);
  assert.match(html, /<button id="completion-redo" class="tool-btn" type="button" disabled>Redo<\/button>/);
  assert.match(html, /<input id="completion-opacity" type="range" min="15" max="85" step="5" value="45">/);
  assert.match(html, /<output id="completion-opacity-value" for="completion-opacity">45%<\/output>/);
  assert.match(html, /<button id="completion-toggle-full-bg" class="tool-btn hidden" type="button" aria-pressed="false" disabled>Show Full Background<\/button>/);
  assert.match(html, /<span id="step2-prep-strength-hint" class="field-hint">Calibrated default \(3\.0\)<\/span>/);
  assert.match(html, /<button id="completion-edit-mask" class="tool-btn" type="button" data-nav="completion-paint" data-wizard-nav>Edit removal area<\/button>/);
  assert.match(html, /<figcaption id="completion-result-mask-heading">Auto-detected mask<\/figcaption>/);
  assert.match(html, /\/static\/completion\.css\?v=5/);
  assert.match(html, /\/static\/viewport-workbench\.css\?v=38/);
  assert.match(html, /\/static\/implementation\.js\?v=57/);
  assert.match(html, /\/static\/completion\.js\?v=22/);
  assert.match(html, /\/static\/viewport-workbench\.js\?v=26/);
  assert.match(html, /\/static\/restoration_reference\.js\?v=10/);
});

test('completion.js short-circuits 0-pixel proposals to manual editor and forwards proposal_id on manual edits', async () => {
  const PNG_INPUT = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const PNG_RESTORED = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
  const PNG_EMPTY = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const ZIP_EVIDENCE = 'data:application/zip;base64,UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA==';
  const SESSION_ID = 'a'.repeat(32);
  const PROPOSAL_ID = 'd'.repeat(32);
  const REVIEW_ID = 'e'.repeat(32);

  const calls = [];
  let savedMaskPngDataUrl = PNG_EMPTY;

  const { sandbox, byId, screens } = buildCompletionHarness({
    fetchImpl: async (url, init) => {
      calls.push({ url, form: init?.body });
      if (url === '/face/completion/prepare') {
        return { ok: true, json: async () => ({ session_id: SESSION_ID, bounds: [0, 0, 256, 256], input_png: PNG_RESTORED }) };
      }
      if (url === '/face/completion/propose') {
        return { ok: true, json: async () => ({ proposal_id: PROPOSAL_ID, proposal_png: PNG_EMPTY, metadata: { proposed_mask_pixels: 0 } }) };
      }
      if (url === '/face/completion/review') {
        const blob = init.body.get('mask');
        const buf = Buffer.from(await blob.arrayBuffer());
        savedMaskPngDataUrl = 'data:image/png;base64,' + buf.toString('base64');
        return { ok: true, json: async () => ({ review_id: REVIEW_ID, mask_png: savedMaskPngDataUrl, visibility: { rejected: false } }) };
      }
      if (url === '/face/completion/generate') {
        return {
          ok: true,
          json: async () => ({
            result_png: PNG_RESTORED,
            mask_png: savedMaskPngDataUrl,
            bundle: ZIP_EVIDENCE,
            neural_calls: 0,
            metadata: { seconds: 0.2 },
          }),
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  const detail = {
    originalFile: new sandbox.File(['orig'], 'face.png', { type: 'image/png' }),
    result: {
      original_input: PNG_INPUT,
      result: PNG_RESTORED,
      metadata: { selection: 'preconditioned_v34_codeformer', geometry: { observed_bounds_256: [0, 0, 256, 256] } },
    },
  };
  sandbox.window.dispatchEvent(new sandbox.CustomEvent('restoration:completed', { detail }));
  await byId('completion-start').dispatchEvent({ type: 'click' });

  // Short-circuited after /propose: zero /review or /generate calls and switched to completion-paint.
  assert.deepEqual(calls.map(c => c.url), ['/face/completion/prepare', '/face/completion/propose']);
  const paintScreen = screens.find(s => s.dataset.screen === 'completion-paint');
  assert.equal(paintScreen.classList.contains('is-active'), true);
  assert.match(byId('completion-progress').textContent, /No covering was detected automatically/i);

  // Manual review + generate forwards the captured proposal_id.
  byId('completion-mask-confirm').checked = true;
  await byId('completion-mask-confirm').dispatchEvent({ type: 'change' });
  byId('completion-visible-confirm').checked = true;
  await byId('completion-visible-confirm').dispatchEvent({ type: 'change' });
  await byId('completion-generate').dispatchEvent({ type: 'click' });

  assert.deepEqual(calls.map(c => c.url), [
    '/face/completion/prepare',
    '/face/completion/propose',
    '/face/completion/review',
    '/face/completion/generate',
  ]);
  assert.equal(calls[2].form.get('proposal_id'), PROPOSAL_ID);
  assert.equal(calls[3].form.get('proposal_id'), PROPOSAL_ID);
});

test('completion.js disables Remove covering when /face/completion/status reports unavailable in browser', async () => {
  const PNG_INPUT = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const PNG_RESTORED = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
  const statusCalls = [];

  const { sandbox, byId } = buildCompletionHarness({
    locationObj: { protocol: 'http:', origin: 'http://127.0.0.1:8000' },
    fetchImpl: async (url) => {
      statusCalls.push(url);
      if (url === '/face/completion/status') {
        return { ok: true, json: async () => ({ available: false, error: 'missing codeformer_completion_r2.pth' }) };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  const detail = {
    originalFile: new sandbox.File(['orig'], 'face.png', { type: 'image/png' }),
    result: {
      original_input: PNG_INPUT,
      result: PNG_RESTORED,
      metadata: { selection: 'preconditioned_v34_codeformer', geometry: { observed_bounds_256: [0, 0, 256, 256] } },
    },
  };
  sandbox.window.dispatchEvent(new sandbox.CustomEvent('restoration:completed', { detail }));
  await new Promise(resolve => setTimeout(resolve, 10));

  assert.deepEqual(statusCalls, ['/face/completion/status']);
  assert.equal(byId('completion-start').disabled, true);
  assert.match(byId('completion-progress').textContent, /unavailable/i);
});

test('completion.js renders completion_quality badge with warnings and clears on reset', async () => {
  const PNG_INPUT = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const PNG_RESTORED = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
  const ZIP_EVIDENCE = 'data:application/zip;base64,UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA==';
  const SESSION_ID = 'b'.repeat(32);
  const PROPOSAL_ID = 'c'.repeat(32);
  const REVIEW_ID = 'f'.repeat(32);

  let savedMaskPngDataUrl = PNG_RESTORED;
  const { sandbox, byId } = buildCompletionHarness({
    fetchImpl: async (url, init) => {
      if (url === '/face/completion/prepare') {
        return { ok: true, json: async () => ({ session_id: SESSION_ID, bounds: [0, 0, 256, 256], input_png: PNG_RESTORED }) };
      }
      if (url === '/face/completion/propose') {
        return { ok: true, json: async () => ({ proposal_id: PROPOSAL_ID, proposal_png: PNG_RESTORED, metadata: { proposed_mask_pixels: 1200 } }) };
      }
      if (url === '/face/completion/review') {
        const blob = init.body.get('mask');
        const buf = Buffer.from(await blob.arrayBuffer());
        savedMaskPngDataUrl = 'data:image/png;base64,' + buf.toString('base64');
        return { ok: true, json: async () => ({ review_id: REVIEW_ID, mask_png: savedMaskPngDataUrl, visibility: { rejected: false } }) };
      }
      if (url === '/face/completion/generate') {
        return {
          ok: true,
          json: async () => ({
            result_png: PNG_RESTORED,
            mask_png: savedMaskPngDataUrl,
            bundle: ZIP_EVIDENCE,
            neural_calls: 1,
            metadata: {
              seconds: 1.4,
              completion_quality: {
                score_0_100: 48,
                grade: 'low',
                factors: { occluder_clear: 40, anatomy: 50, symmetry: 65, seam: 45, texture: 55 },
                warnings: ['Visible tone or edge seam at the mask boundary.'],
              },
            },
          }),
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  const detail = {
    originalFile: new sandbox.File(['orig'], 'face.png', { type: 'image/png' }),
    result: {
      original_input: PNG_INPUT,
      result: PNG_RESTORED,
      metadata: { selection: 'preconditioned_v34_codeformer', geometry: { observed_bounds_256: [0, 0, 256, 256] } },
    },
  };
  sandbox.window.dispatchEvent(new sandbox.CustomEvent('restoration:completed', { detail }));
  await byId('completion-start').dispatchEvent({ type: 'click' });

  const metrics = byId('completion-result-metrics');
  const note = metrics.children.find(n => n.id === 'completion-quality-note');
  assert.ok(note, 'completion-quality-note element should be rendered inside completion-result-metrics');
  assert.equal(note.dataset.qualityGrade, 'low');
  assert.equal(note.dataset.qualityScore, '48');
  assert.match(note.textContent, /Consistency check: Low \(48\/100\)/);
  assert.match(note.textContent, /Visible tone or edge seam at the mask boundary/);
});

test('completion.js accepts multi-pass neural_calls 1..3 for non-empty masks and rejects out-of-range or mismatched counts', async () => {
  const PNG_INPUT = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const PNG_RESTORED = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
  const PNG_EMPTY = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const ZIP_EVIDENCE = 'data:application/zip;base64,UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA==';
  const SESSION_ID = 'b'.repeat(32);
  const PROPOSAL_ID = 'c'.repeat(32);
  const REVIEW_ID = 'f'.repeat(32);

  async function runCompletionCase({ hasMask, generatePayload }) {
    let savedMaskPngDataUrl = hasMask ? PNG_RESTORED : PNG_EMPTY;
    const { sandbox, byId } = buildCompletionHarness({
      fetchImpl: async (url, init) => {
        if (url === '/face/completion/prepare') {
          return { ok: true, json: async () => ({ session_id: SESSION_ID, bounds: [0, 0, 256, 256], input_png: PNG_RESTORED }) };
        }
        if (url === '/face/completion/propose') {
          return {
            ok: true,
            json: async () => ({
              proposal_id: PROPOSAL_ID,
              proposal_png: hasMask ? PNG_RESTORED : PNG_EMPTY,
              metadata: { proposed_mask_pixels: hasMask ? 1200 : 0 },
            }),
          };
        }
        if (url === '/face/completion/review') {
          const blob = init.body.get('mask');
          const buf = Buffer.from(await blob.arrayBuffer());
          savedMaskPngDataUrl = 'data:image/png;base64,' + buf.toString('base64');
          return { ok: true, json: async () => ({ review_id: REVIEW_ID, mask_png: savedMaskPngDataUrl, visibility: { rejected: false } }) };
        }
        if (url === '/face/completion/generate') {
          return {
            ok: true,
            json: async () => ({
              result_png: PNG_RESTORED,
              mask_png: savedMaskPngDataUrl,
              bundle: ZIP_EVIDENCE,
              ...generatePayload,
            }),
          };
        }
        throw new Error(`Unexpected URL: ${url}`);
      },
    });

    const detail = {
      originalFile: new sandbox.File(['orig'], 'face.png', { type: 'image/png' }),
      result: {
        original_input: PNG_INPUT,
        result: PNG_RESTORED,
        metadata: { selection: 'preconditioned_v34_codeformer', geometry: { observed_bounds_256: [0, 0, 256, 256] } },
      },
    };
    sandbox.window.dispatchEvent(new sandbox.CustomEvent('restoration:completed', { detail }));
    await byId('completion-start').dispatchEvent({ type: 'click' });
    if (!hasMask) {
      byId('completion-mask-confirm').checked = true;
      await byId('completion-mask-confirm').dispatchEvent({ type: 'change' });
      byId('completion-visible-confirm').checked = true;
      await byId('completion-visible-confirm').dispatchEvent({ type: 'change' });
      await byId('completion-generate').dispatchEvent({ type: 'click' });
    }
    return { byId };
  }

  const validCallCounts = [2, 3];
  assert.ok(validCallCounts.length > 0);
  for (const validCalls of validCallCounts) {
    const { byId } = await runCompletionCase({
      hasMask: true,
      generatePayload: { neural_calls: validCalls, metadata: { neural_calls: validCalls, seconds: 4.2 } },
    });
    assert.equal(byId('completion-error').textContent, '', `Expected neural_calls=${validCalls} to succeed`);
    assert.equal(byId('completion-result-section').classList.contains('hidden'), false);
    assert.match(byId('completion-summary').textContent, /outside the selected area is unchanged/i);
  }

  const badPayloads = [
    { neural_calls: 0, metadata: { neural_calls: 0, seconds: 1.0 } },
    { neural_calls: 4, metadata: { neural_calls: 4, seconds: 1.0 } },
    { neural_calls: 1.5, metadata: { neural_calls: 1.5, seconds: 1.0 } },
    { neural_calls: 2, metadata: { neural_calls: 3, seconds: 1.0 } },
  ];
  assert.ok(badPayloads.length > 0);
  for (const badPayload of badPayloads) {
    const { byId } = await runCompletionCase({ hasMask: true, generatePayload: badPayload });
    assert.match(byId('completion-error').textContent, /did not match the selected area/i);
    assert.equal(byId('completion-result-section').classList.contains('hidden'), true);
  }

  const { byId: emptyReject } = await runCompletionCase({
    hasMask: false,
    generatePayload: { neural_calls: 1, metadata: { neural_calls: 1, seconds: 0.3 } },
  });
  assert.match(emptyReject('completion-error').textContent, /did not match the selected area/i);
  assert.equal(emptyReject('completion-result-section').classList.contains('hidden'), true);
});

test('Step 5 #completion-propose re-runs /propose with Undo, disables wizard nav while busy, recovers 422 to paint, shows overlay preview, and updates mask caption', async () => {
  const PNG_INPUT = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const PNG_RESTORED = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
  const PNG_OVERLAY = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==';
  const ZIP_EVIDENCE = 'data:application/zip;base64,UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA==';
  const SESSION_ID = 'a'.repeat(32);
  const PROPOSAL_1 = '1'.repeat(32);
  const PROPOSAL_2 = '2'.repeat(32);
  const REVIEW_ID = '3'.repeat(32);

  let proposeCount = 0;
  let reviewShouldFail = true;
  let wizardNavDisabledDuringPropose = false;
  const calls = [];

  const { sandbox, byId, screens } = buildCompletionHarness({
    fetchImpl: async (url, init) => {
      calls.push({ url, form: init?.body });
      if (url === '/face/completion/prepare') {
        return { ok: true, json: async () => ({ session_id: SESSION_ID, bounds: [0, 0, 256, 256], input_png: PNG_RESTORED }) };
      }
      if (url === '/face/completion/propose') {
        proposeCount++;
        wizardNavDisabledDuringPropose = byId('wizard-back-btn').disabled;
        const pid = proposeCount === 1 ? PROPOSAL_1 : PROPOSAL_2;
        return { ok: true, json: async () => ({ proposal_id: pid, proposal_png: PNG_RESTORED, metadata: { proposed_mask_pixels: 900 } }) };
      }
      if (url === '/face/completion/review') {
        if (reviewShouldFail) {
          return { ok: false, json: async () => ({ detail: 'Too little visible face remains.' }) };
        }
        const blob = init.body.get('mask');
        const buf = Buffer.from(await blob.arrayBuffer());
        const maskUrl = 'data:image/png;base64,' + buf.toString('base64');
        return { ok: true, json: async () => ({ review_id: REVIEW_ID, mask_png: maskUrl, visibility: { rejected: false } }) };
      }
      if (url === '/face/completion/generate') {
        const blob = init.body.get('mask');
        const buf = Buffer.from(await blob.arrayBuffer());
        const maskUrl = 'data:image/png;base64,' + buf.toString('base64');
        return {
          ok: true,
          json: async () => ({
            result_png: PNG_RESTORED,
            mask_png: maskUrl,
            bundle: ZIP_EVIDENCE,
            neural_calls: 0,
            metadata: { seconds: 0.5, source: 'assisted_corrected' },
          }),
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  byId('completion-editor')._canvasDataUrl = PNG_OVERLAY;
  byId('brush-result-output').setAttribute('src', PNG_RESTORED);

  const detail = {
    originalFile: new sandbox.File(['orig'], 'face.png', { type: 'image/png' }),
    result: {
      original_input: PNG_INPUT,
      result: PNG_RESTORED,
      metadata: { selection: 'preconditioned_v34_codeformer', geometry: { observed_bounds_256: [0, 0, 256, 256] } },
    },
  };
  sandbox.window.dispatchEvent(new sandbox.CustomEvent('restoration:completed', { detail }));

  // 1) #completion-start fails at /review (422) after /propose -> recovers to completion-paint (NOT result)
  await byId('completion-start').dispatchEvent({ type: 'click' });
  assert.equal(wizardNavDisabledDuringPropose, true, 'wizard nav buttons must be disabled while busy');
  assert.equal(byId('wizard-back-btn').disabled, false, 'wizard nav buttons must re-enable after settle');
  assert.equal(byId('completion-editor-section').classList.contains('hidden'), false);
  const paintScreen = screens.find(s => s.dataset.screen === 'completion-paint');
  assert.equal(paintScreen.classList.contains('is-active'), true, '422 on /review after /propose should route to completion-paint');
  assert.match(byId('completion-error').textContent, /Too much of the face is hidden/i);

  // 2) Standalone #completion-propose reuses active session, enables Undo, and does NOT auto-trigger /review or /generate
  const callsBeforePropose = calls.length;
  await byId('completion-propose').dispatchEvent({ type: 'click' });
  assert.deepEqual(calls.slice(callsBeforePropose).map(c => c.url), ['/face/completion/propose']);
  assert.equal(calls[calls.length - 1].form.get('session_id'), SESSION_ID);
  assert.equal(byId('completion-undo').disabled, false, 'Undo must be enabled after standalone Auto-detect');
  assert.match(byId('completion-progress').textContent, /Auto-detected a covered area/i);

  // Undo restores previous mask cleanly
  await byId('completion-undo').dispatchEvent({ type: 'click' });
  assert.match(byId('completion-progress').textContent, /undone/i);

  // 3) Navigating to completion-confirm renders #completion-editor overlay data URL into #completion-confirm-preview
  sandbox.window.dispatchEvent(new sandbox.Event('completion:generating'));
  assert.equal(byId('completion-confirm-preview').getAttribute('src'), PNG_OVERLAY);

  // 4) Manual review + generate with source='assisted_corrected' sets middle caption to 'Edited removal mask'
  reviewShouldFail = false;
  byId('completion-mask-confirm').checked = true;
  await byId('completion-mask-confirm').dispatchEvent({ type: 'change' });
  byId('completion-visible-confirm').checked = true;
  await byId('completion-visible-confirm').dispatchEvent({ type: 'change' });
  await byId('completion-generate').dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-result-mask-heading').textContent, 'Edited removal mask');
  assert.equal(byId('completion-mask-download').download, 'edited-removal-mask.png');
});

test('Direct manual paint entry, live coverage badge, undo/redo, opacity alpha, hover ring, refine-mask, clear proposal reset, and Step 5 bg toggle work end-to-end', async () => {
  const PNG_INPUT = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const PNG_RESTORED = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
  const PNG_ALT_BG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=';
  const PNG_ALT_VIS = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=';
  const ZIP_EVIDENCE = 'data:application/zip;base64,UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA==';
  const SESSION_ID = '1'.repeat(32);
  const PROPOSAL_ID = '2'.repeat(32);
  const REVIEW_ID = '3'.repeat(32);

  const calls = [];
  let failRefine = false;
  let proposeHighOverride = false;
  let genSource = 'assisted_manual';
  let genAltPayload = { full_background_result: PNG_ALT_BG };
  const warnings = [];
  let refineMaskCount = 0;

  const { sandbox, byId, screens } = buildCompletionHarness({
    fetchImpl: async (url, init) => {
      calls.push({ url, form: init?.body });
      if (url === '/face/completion/prepare') {
        return { ok: true, json: async () => ({ session_id: SESSION_ID, bounds: [0, 0, 256, 256], input_png: PNG_RESTORED }) };
      }
      if (url === '/face/completion/propose') {
        const visPayload = proposeHighOverride
          ? { face_roi_occlusion_pct: 72.4, tight_closeup_override: true, rejected: false }
          : { face_roi_occlusion_pct: 57.6, coverage_tier: 'caution', rejected: false };
        return {
          ok: true,
          json: async () => ({
            proposal_id: PROPOSAL_ID,
            proposal_png: PNG_RESTORED,
            visibility: visPayload,
            message: `Moderate-high occlusion (${visPayload.face_roi_occlusion_pct}% of face covered) — verify or refine the detected mask before generating.`,
            metadata: { proposed_mask_pixels: 120 },
          }),
        };
      }
      if (url === '/face/completion/refine-mask') {
        refineMaskCount++;
        if (failRefine) {
          return { ok: false, json: async () => ({ detail: 'Cannot read this PNG.' }) };
        }
        return {
          ok: true,
          json: async () => ({
            refined_mask_png: PNG_RESTORED,
            refined_mask_sha256: 'a'.repeat(64),
            visibility: { face_roi_occlusion_pct: 28.4, coverage_tier: 'ok', rejected: false },
            pixels_before: 100,
            pixels_after: 120,
            holes_filled_px: 12,
            spill_trimmed_px: 4,
            edge_snapped_px: 8,
            neural_calls: 0,
          }),
        };
      }
      if (url === '/face/completion/review') {
        const blob = init.body.get('mask');
        const buf = Buffer.from(await blob.arrayBuffer());
        const maskUrl = 'data:image/png;base64,' + buf.toString('base64');
        return { ok: true, json: async () => ({ review_id: REVIEW_ID, mask_png: maskUrl, visibility: { face_roi_occlusion_pct: 28.4, coverage_tier: 'ok', rejected: false } }) };
      }
      if (url === '/face/completion/generate') {
        const blob = init.body.get('mask');
        const buf = Buffer.from(await blob.arrayBuffer());
        const maskUrl = 'data:image/png;base64,' + buf.toString('base64');
        return {
          ok: true,
          json: async () => ({
            result_png: PNG_RESTORED,
            mask_png: maskUrl,
            bundle: ZIP_EVIDENCE,
            neural_calls: 0,
            ...genAltPayload,
            metadata: { seconds: 0.4, source: genSource, visibility: { face_roi_occlusion_pct: 28.4, coverage_tier: 'ok', rejected: false } },
          }),
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });
  sandbox.console = { warn: (...args) => warnings.push(args.map(String).join(' ')) };

  // Seed dark grey image pixels on editor canvas so opacity blending deltas are measurable.
  const editorCanvas = byId('completion-editor');
  const seed = new Uint8ClampedArray(256 * 256 * 4);
  for (let i = 0; i < seed.length; i += 4) { seed[i] = 20; seed[i + 1] = 20; seed[i + 2] = 20; seed[i + 3] = 255; }
  editorCanvas._imageDataBytes = seed;

  const detail = {
    originalFile: new sandbox.File(['orig'], 'face.png', { type: 'image/png' }),
    result: {
      original_input: PNG_INPUT,
      result: PNG_RESTORED,
      metadata: { selection: 'preconditioned_v34_codeformer', geometry: { observed_bounds_256: [0, 0, 256, 256] } },
    },
  };
  sandbox.window.dispatchEvent(new sandbox.CustomEvent('restoration:completed', { detail }));
  assert.equal(byId('completion-manual-start').disabled, false);

  // C1: Direct manual paint skips /propose and /generate, enters completion-paint, shows fallback live coverage.
  await byId('completion-manual-start').dispatchEvent({ type: 'click' });
  assert.deepEqual(calls.map(c => c.url), ['/face/completion/prepare']);
  const paintScreen = screens.find(s => s.dataset.screen === 'completion-paint');
  assert.equal(paintScreen.classList.contains('is-active'), true);
  assert.match(byId('completion-progress').textContent, /Paint over the covering/i);
  assert.equal(byId('completion-coverage-badge').classList.contains('hidden'), false);
  assert.match(byId('completion-coverage-badge').textContent, /0\.0% of face covered \(est\.\)/);
  assert.equal(byId('completion-coverage-badge').dataset.tier, 'ok');
  assert.equal(byId('completion-refine-mask').disabled, true);
  assert.equal(byId('completion-redo').disabled, true);

  // Hover brush ring draws on pointermove and clears cleanly on pointerleave.
  const ctx = editorCanvas.getContext('2d');
  ctx._ops.length = 0;
  await editorCanvas.dispatchEvent({ type: 'pointermove', clientX: 128, clientY: 128 });
  assert.ok(ctx._ops.some(op => Array.isArray(op) && op[0] === 'arc'), 'pointermove must draw hover brush radius arc');
  assert.ok(ctx._ops.includes('stroke'), 'pointermove must stroke hover brush ring');
  assert.ok(ctx._ops.includes('save') && ctx._ops.includes('restore'));
  ctx._ops.length = 0;
  await editorCanvas.dispatchEvent({ type: 'pointerleave' });
  assert.deepEqual(ctx._ops, ['putImageData'], 'pointerleave must repaint clean overlay without drawing ring');

  // Paint at center using stamp button -> updates live coverage > 0%, enables Undo & refine, clears Redo.
  byId('completion-x').value = '128';
  byId('completion-y').value = '128';
  byId('completion-size').value = '41';
  await byId('completion-stamp').dispatchEvent({ type: 'click' });
  assert.match(byId('completion-coverage-badge').textContent, /[1-9]\d*\.\d% of face covered \(est\.\)/);
  assert.equal(byId('completion-undo').disabled, false);
  assert.equal(byId('completion-refine-mask').disabled, false);

  // Opacity slider updates output label and canvas pixel blend alpha directly (no .style.*).
  const centerOffset = (128 * 256 + 128) * 4;
  byId('completion-opacity').value = '85';
  await byId('completion-opacity').dispatchEvent({ type: 'input' });
  assert.equal(byId('completion-opacity-value').textContent, '85%');
  const redAt85 = ctx._lastImageData.data[centerOffset];
  byId('completion-opacity').value = '15';
  await byId('completion-opacity').dispatchEvent({ type: 'input' });
  assert.equal(byId('completion-opacity-value').textContent, '15%');
  const redAt15 = ctx._lastImageData.data[centerOffset];
  assert.ok(redAt85 > redAt15 + 100, `Expected 85% alpha red (${redAt85}) >> 15% alpha red (${redAt15})`);

  // Undo + Redo stack, and new edit clears Redo.
  const pctBeforeUndo = byId('completion-coverage-badge').textContent;
  await byId('completion-undo').dispatchEvent({ type: 'click' });
  assert.match(byId('completion-coverage-badge').textContent, /0\.0% of face covered \(est\.\)/);
  assert.equal(byId('completion-redo').disabled, false);
  await byId('completion-redo').dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-coverage-badge').textContent, pctBeforeUndo);
  assert.equal(byId('completion-redo').disabled, true);
  await byId('completion-undo').dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-redo').disabled, false);
  await byId('completion-stamp').dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-redo').disabled, true, 'new edit must clear Redo stack');

  // Auto-detect renders server visibility caution state (including truthful >=65% tight_closeup_override
  // even when coverage_tier is omitted) and sets proposal_id; Clear area resets lastProposalId so /review omits proposal_id.
  proposeHighOverride = true;
  await byId('completion-propose').dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-coverage-badge').textContent, '72.4% of face covered');
  assert.equal(byId('completion-coverage-badge').dataset.tier, 'caution');
  proposeHighOverride = false;
  await byId('completion-propose').dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-coverage-badge').textContent, '57.6% of face covered');
  assert.equal(byId('completion-coverage-badge').dataset.tier, 'caution');
  assert.match(byId('completion-progress').textContent, /57\.6% of face covered/);
  await byId('completion-clear').dispatchEvent({ type: 'click' });
  assert.match(byId('completion-coverage-badge').textContent, /0\.0% of face covered \(est\.\)/);

  // Re-stamp and test #completion-refine-mask failure (logs warning, shows error) + success (reports counts & server coverage).
  await byId('completion-stamp').dispatchEvent({ type: 'click' });
  failRefine = true;
  await byId('completion-refine-mask').dispatchEvent({ type: 'click' });
  assert.equal(refineMaskCount, 1);
  assert.match(byId('completion-error').textContent, /PNG could not be read/i);
  assert.ok(warnings.some(w => /Mask refinement failed/i.test(w)));

  failRefine = false;
  await byId('completion-refine-mask').dispatchEvent({ type: 'click' });
  assert.equal(refineMaskCount, 2);
  assert.equal(byId('completion-error').textContent, '');
  assert.match(byId('completion-progress').textContent, /12 hole px filled, 4 spill px trimmed, 8 edge px snapped/);
  assert.equal(byId('completion-coverage-badge').textContent, '28.4% of face covered');

  // Review omits stale proposal_id after Clear; generate with assisted_manual uses manual-removal-mask.png & toggles full_background_result.
  byId('completion-mask-confirm').checked = true;
  await byId('completion-mask-confirm').dispatchEvent({ type: 'change' });
  const reviewCall = calls.filter(c => c.url === '/face/completion/review').pop();
  assert.equal(reviewCall.form.get('proposal_id'), undefined, 'Clear area must reset stale proposal_id');
  byId('completion-visible-confirm').checked = true;
  await byId('completion-visible-confirm').dispatchEvent({ type: 'change' });
  await byId('completion-generate').dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-mask-download').download, 'manual-removal-mask.png');
  const toggleBtn = byId('completion-toggle-full-bg');
  assert.equal(toggleBtn.classList.contains('hidden'), false);
  assert.equal(toggleBtn.disabled, false);
  assert.equal(toggleBtn.getAttribute('aria-pressed'), 'false');
  assert.equal(toggleBtn.textContent, 'Show Full Background');
  await toggleBtn.dispatchEvent({ type: 'click' });
  assert.equal(toggleBtn.getAttribute('aria-pressed'), 'true');
  assert.equal(toggleBtn.textContent, 'Show Visible Face Only');
  assert.equal(byId('completion-result').src, PNG_ALT_BG);
  assert.equal(byId('completion-result-download').download, 'completed-result-full-background.png');

  // visible_face_result mode toggles from Full Background to Visible Face Only and clears cleanly on reset.
  genAltPayload = { visible_face_result: PNG_ALT_VIS };
  genSource = 'auto';
  byId('completion-mask-confirm').checked = true;
  await byId('completion-mask-confirm').dispatchEvent({ type: 'change' });
  byId('completion-visible-confirm').checked = true;
  await byId('completion-visible-confirm').dispatchEvent({ type: 'change' });
  await byId('completion-generate').dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-mask-download').download, 'auto-detected-covering-mask.png');
  assert.equal(toggleBtn.textContent, 'Show Visible Face Only');
  await toggleBtn.dispatchEvent({ type: 'click' });
  assert.equal(byId('completion-result').src, PNG_ALT_VIS);
  assert.equal(byId('completion-result-download').download, 'completed-result-visible-face.png');
  assert.equal(toggleBtn.textContent, 'Show Full Background');

  // Mutating restoration output away triggers reset() and hides toggle.
  byId('brush-result-output').setAttribute('src', PNG_INPUT);
  assert.equal(toggleBtn.classList.contains('hidden'), true);
  assert.equal(toggleBtn.disabled, true);
});

test('Lane C frontend files pass strict CSP checks (zero innerHTML, outerHTML, insertAdjacentHTML, .style.*, inline style=, inline script, or on* handlers)', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'templates', 'implementation.html'), 'utf8');
  const compJs = fs.readFileSync(path.join(__dirname, '..', 'static', 'completion.js'), 'utf8');
  const implJs = fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8');

  assert.equal(/\bstyle\s*=/i.test(html), false);
  assert.equal(/<script(?![^>]*\bsrc=)[^>]*>/i.test(html), false);
  assert.equal(/\son[a-z]+\s*=/i.test(html), false);
  const cspTargets = [['completion.js', compJs], ['implementation.js', implJs]];
  assert.equal(cspTargets.length, 2);
  for (const [name, src] of cspTargets) {
    assert.equal(/\.style\./.test(src), false, `${name} must not write .style.*`);
    assert.equal(/\binnerHTML\b/.test(src), false, `${name} must not use innerHTML`);
    assert.equal(/\bouterHTML\b/.test(src), false, `${name} must not use outerHTML`);
    assert.equal(/\binsertAdjacentHTML\b/.test(src), false, `${name} must not use insertAdjacentHTML`);
  }
});
