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
  getContext() {
    return {
      clearRect() {},
      drawImage() {},
      getImageData: () => ({ data: new Uint8ClampedArray(256 * 256 * 4), width: 256, height: 256 }),
      putImageData() {},
    };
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
      if (id === 'completion-size') el.value = '17';
      if (id === 'completion-action') el.value = 'paint';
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
    Uint8Array, Uint8ClampedArray, Uint32Array, DataView, TextEncoder, Array, Math, Number, JSON, Promise, Error, Object, Set, Map,
  };

  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'static', 'viewport-workbench.js'), 'utf8'), sandbox, { filename: 'viewport-workbench.js' });
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'static', 'completion.js'), 'utf8'), sandbox, { filename: 'completion.js' });
  return { sandbox, byId, screens };
}

test('implementation.html exposes Auto-detect, Edit removal area, dynamic mask caption, and bumps cache-busting query versions', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'templates', 'implementation.html'), 'utf8');
  assert.match(html, /<button id="completion-propose" class="tool-btn" type="button">Auto-detect<\/button>/);
  assert.match(html, /<button id="completion-edit-mask" class="tool-btn" type="button" data-nav="completion-paint" data-wizard-nav>Edit removal area<\/button>/);
  assert.match(html, /<figcaption id="completion-result-mask-heading">Auto-detected mask<\/figcaption>/);
  assert.match(html, /\/static\/implementation\.js\?v=55/);
  assert.match(html, /\/static\/completion\.js\?v=20/);
  assert.match(html, /\/static\/viewport-workbench\.js\?v=25/);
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
});
