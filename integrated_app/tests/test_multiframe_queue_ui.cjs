'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const {
  createQueue,
  createLiveQueue,
  formatTimestamp,
  computeBestFrameScore,
  rankCompletedItems,
} = require('../static/restoration_queue.js');

const PNG_1X1 = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';

function deferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}

test('createLiveQueue supports persistent basket, live enqueue while running, FIFO order, cancel pending, and Best Frame ranking', async () => {
  const q = createLiveQueue(12);
  assert.equal(formatTimestamp(4.2), '00:04.2');
  assert.equal(formatTimestamp(65.34), '01:05.3');

  const st1 = q.stage({
    crop_token: 'tok-1',
    source_type: 'video_frame',
    frame_index: 1,
    timestamp_sec: 4.2,
    face_label: '00:04.2 • Face 1',
    subject_group: 'Subject A',
    precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] },
  });
  const st2 = q.stage({
    crop_token: 'tok-2',
    source_type: 'video_frame',
    frame_index: 2,
    timestamp_sec: 9.8,
    face_label: '00:09.8 • Face 1',
    subject_group: 'Subject A',
    precheck_pill: { label: '<=23 px', tone: 'danger', reasons: ['Sub-threshold'] },
  });
  assert.equal(q.staged.length, 2);
  q.setSubjectGroup(st2.item_id, 'Subject A');
  assert.equal(q.staged[1].subject_group, 'Subject A');

  const ids = q.enqueue([st1, st2]);
  assert.equal(ids.length, 2);

  let activeCount = 0;
  let maxConcurrent = 0;
  const seen = [];
  const firstStarted = deferred();
  const firstRelease = deferred();

  const running = q.start(async item => {
    activeCount++;
    maxConcurrent = Math.max(maxConcurrent, activeCount);
    seen.push(item.crop_token);
    if (item.crop_token === 'tok-1') {
      firstStarted.resolve();
      await firstRelease.promise;
    }
    activeCount--;
    if (item.crop_token === 'tok-2') {
      return {
        metadata: {
          operating_condition: { tier: 'out_of_scope_warning', advisory_codes: ['low_native_resolution'] },
          r1_ffhq_alignment: { route: 'unaligned_fallback' },
          output_diagnostics: { before: { blur_variance: 4.0 } },
        },
      };
    }
    return {
      metadata: {
        operating_condition: { tier: 'optimal', advisory_codes: [] },
        r1_ffhq_alignment: { route: 'aligned_5pt' },
        output_diagnostics: { before: { blur_variance: 45.0 } },
      },
    };
  });

  await firstStarted.promise;
  assert.equal(q.running, true);

  // Enqueue two more items WHILE item 1 is running, then cancel the 4th pending item cleanly.
  const [id3, id4] = q.enqueue([
    { crop_token: 'tok-3', face_label: '00:14.1 • Face 1' },
    { crop_token: 'tok-4', face_label: '00:18.0 • Face 2' },
  ]);
  assert.throws(() => q.removePending(ids[0]), /while it is running/i);
  q.removePending(id4);

  firstRelease.resolve();
  await running;

  assert.equal(maxConcurrent, 1);
  assert.deepEqual(seen, ['tok-1', 'tok-2', 'tok-3']);
  assert.equal(q.snapshot.completedCount, 3);
  assert.equal(q.items.find(i => i.item_id === id4).status, 'cancelled');
  assert.equal(q.bestItemId, ids[0]);
  assert.ok(computeBestFrameScore(q.items[0].result.metadata) > computeBestFrameScore(q.items[1].result.metadata));

  // Verify rankCompletedItems returns null when < 2 items are completed.
  assert.equal(rankCompletedItems([q.items[0]]).bestItemId, null);
  assert.equal(rankCompletedItems([q.items[0], q.items[1]]).bestItemId, ids[0]);
});

test('capture.js cross-frame basket persists selections across video scrubs without breaking single-frame Use', async () => {
  class El {
    constructor(tag = 'DIV') {
      this.tagName = tag;
      this.listeners = {};
      this.dataset = {};
      this.children = [];
      this.attrs = {};
      this.value = '';
      this.disabled = false;
      this.textContent = '';
      this.files = [];
      this.classList = {
        values: new Set(),
        add: (...x) => x.forEach(v => this.classList.values.add(v)),
        remove: (...x) => x.forEach(v => this.classList.values.delete(v)),
        toggle: (v, f) => {
          const on = f === undefined ? !this.classList.values.has(v) : Boolean(f);
          if (on) this.classList.values.add(v); else this.classList.values.delete(v);
          return on;
        },
        contains: v => this.classList.values.has(v),
      };
      this.nextElementSibling = { textContent: '' };
    }
    addEventListener(name, fn) { (this.listeners[name] ||= []).push(fn); }
    async fire(name, extra = {}) { for (const fn of this.listeners[name] || []) await fn({ target: this, ...extra }); }
    dispatchEvent(evt) { for (const fn of this.listeners[evt.type] || []) fn(evt); return true; }
    setAttribute(k, v) { this.attrs[k] = String(v); }
    getAttribute(k) { return this.attrs[k] ?? null; }
    removeAttribute(k) { delete this.attrs[k]; }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = [...items]; }
    querySelectorAll() { return []; }
    querySelector() { return new El('P'); }
    after() {}
    focus() {}
    close() {}
  }

  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new El());
    return elements.get(id);
  };
  const ctx = { clearRect() {}, drawImage() {}, save() {}, translate() {}, strokeRect() {}, fillRect() {}, fillText() {}, restore() {} };
  const makeCanvas = () => {
    const c = new El('CANVAS');
    c.width = 0; c.height = 0;
    c.getContext = () => ctx;
    c.toBlob = fn => fn(new Blob(['frame'], { type: 'image/png' }));
    c.getBoundingClientRect = () => ({ left: 0, top: 0, width: 200, height: 150 });
    c.setPointerCapture = () => {};
    return c;
  };
  elements.set('capture-canvas', makeCanvas());
  const video = get('capture-video');
  Object.assign(video, {
    videoWidth: 200, videoHeight: 150, duration: 30, currentTime: 4.2,
    playbackRate: 1, defaultPlaybackRate: 1, paused: true, seeking: false, readyState: 4, src: '',
  });
  video.pause = () => { video.paused = true; };
  video.play = async () => { video.paused = false; };
  video.load = () => { if (video.src && video.onloadeddata) queueMicrotask(() => video.onloadeddata?.()); };

  const screen = new El(); screen.classList.add('is-active');
  const stagedBasket = [];
  let frameSeq = 0;
  let cropSeq = 0;
  const fetchImpl = async url => {
    if (url === '/capture/status') return { ok: true, status: 200, json: async () => ({ token: 'tok' }) };
    if (url === '/capture/frames') {
      frameSeq++;
      return {
        ok: true,
        status: 200,
        json: async () => ({
          frame_id: `frame-${frameSeq}`,
          faces: [[20, 20, 40, 48]],
          face_crops: [[10, 10, 64, 72]],
          face_landmarks: [[[30, 35], [50, 35], [40, 45], [32, 56], [48, 56]]],
        }),
      };
    }
    cropSeq++;
    return { ok: true, status: 200, json: async () => ({ capture_id: `cap-${cropSeq}`, image: 'data:image/png;base64,YQ==' }) };
  };

  const win = {
    captureGeometry: { makeView: (w, h) => ({ x: 0, y: 0, width: w, height: h }), pointerToSource: (x, y) => ({ x, y, scale: 1 }) },
    restorationInput: {
      busy: false,
      async stageVideoCrops(crops) {
        stagedBasket.push(...crops);
        return { ok: true, enqueuedLive: false, basketCount: stagedBasket.length };
      },
      async useVideo() { return true; },
    },
    addEventListener() {},
    dispatchEvent() {},
  };

  const sandbox = {
    document: {
      body: new El('BODY'),
      activeElement: new El('BODY'),
      hidden: false,
      getElementById: get,
      createElement: t => t === 'canvas' ? makeCanvas() : new El(t.toUpperCase()),
      querySelector: s => s === '[data-screen=inspect]' ? screen : s === '.capture-visual' ? new El() : s === '.capture-transport' ? get('transport') : null,
      addEventListener() {},
    },
    window: win,
    navigator: {},
    fetch: fetchImpl,
    Blob, File, FormData, Uint8Array, atob,
    CustomEvent: class { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
    MutationObserver: class { observe() {} },
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    URL: { createObjectURL: () => 'blob:v', revokeObjectURL() {} },
    setTimeout, clearTimeout, queueMicrotask,
  };

  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '..', 'static', 'capture.js'), 'utf8'),
    sandbox,
    { filename: 'capture.js' }
  );

  await get('input-mode-video').fire('click');
  get('capture-source').value = 'video';
  await get('capture-source').fire('change');
  get('capture-video-file').files = [{ name: 'clip.mp4', size: 100 }];
  await get('capture-video-file').fire('change');

  // Frame 1 at t = 4.2s -> freeze -> select Face 1 -> + Add to Queue
  video.currentTime = 4.2;
  await get('capture-freeze').fire('click');
  await get('capture-faces').children[0].fire('click');
  assert.equal(get('capture-add-queue').disabled, false);
  await get('capture-add-queue').fire('click');
  assert.equal(stagedBasket.length, 1);
  assert.equal(stagedBasket[0].timestampSec, 4.2);
  assert.equal(stagedBasket[0].frameIndex, 1);
  assert.equal(stagedBasket[0].landmarks_5pt.length, 5);

  // Resume video, scrub to t = 9.8s -> freeze frame 2 -> select Face 1 -> + Add to Queue
  await get('capture-resume').fire('click');
  video.currentTime = 9.8;
  await get('capture-freeze').fire('click');
  await get('capture-faces').children[0].fire('click');
  await get('capture-add-queue').fire('click');

  // Basket retains BOTH cross-frame picks!
  assert.equal(stagedBasket.length, 2);
  assert.deepEqual(stagedBasket.map(c => [c.frameIndex, c.timestampSec, c.captureId]), [
    [1, 4.2, 'cap-1'],
    [2, 9.8, 'cap-2'],
  ]);
});

test('implementation.js live queue UI handles staging, live enqueue during restoration, incremental tabs, Best Frame, side-by-side compare, and cancel pending', async () => {
  class MockClassList {
    constructor() { this._set = new Set(); }
    add(...items) { items.forEach(i => this._set.add(i)); }
    remove(...items) { items.forEach(i => this._set.delete(i)); }
    toggle(item, force) {
      const on = force === undefined ? !this._set.has(item) : Boolean(force);
      if (on) this._set.add(item); else this._set.delete(item);
      return on;
    }
    contains(item) { return this._set.has(item); }
  }
  class MockNode {
    constructor(tag = 'DIV', id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.classList = new MockClassList();
      this.attributes = new Map();
      this.listeners = new Map();
      this.children = [];
      this.textContent = '';
      this.title = '';
      this.value = '';
      this.checked = false;
      this.disabled = false;
      this.dataset = {};
      this.files = [];
      this.src = '';
      this.href = '';
      this.width = 256;
      this.height = 256;
      this.naturalWidth = 256;
      this.naturalHeight = 256;
      this._bodies = [];
    }
    setAttribute(k, v) { this.attributes.set(k, String(v)); if (k === 'src') this.src = String(v); }
    getAttribute(k) { return k === 'src' ? (this.src || null) : (this.attributes.get(k) ?? null); }
    hasAttribute(k) { return this.attributes.has(k) || (k === 'href' && Boolean(this.href)); }
    removeAttribute(k) { this.attributes.delete(k); if (k === 'src') this.src = ''; if (k === 'href') this.href = ''; }
    addEventListener(type, fn) { (this.listeners.get(type) || this.listeners.set(type, []).get(type)).push(fn); }
    async dispatchEvent(evt) {
      const e = { preventDefault() {}, target: this, ...evt };
      for (const fn of this.listeners.get(e.type) || []) await fn(e);
    }
    append(...nodes) {
      for (const n of nodes) {
        if (n && typeof n === 'object') n.parentElement = this;
        this.children.push(n);
      }
    }
    replaceChildren(...nodes) {
      this.children = [];
      this.append(...nodes);
    }
    closest(sel) { return sel === '.work-screen' ? new MockNode('section') : null; }
    querySelector() { return null; }
    querySelectorAll() { return []; }
    createCaption() { const c = new MockNode('caption'); this.append(c); return c; }
    createTHead() { const h = new MockNode('thead'); h.insertRow = () => { const r = new MockNode('tr'); h.append(r); return r; }; this.append(h); return h; }
    createTBody() { const b = new MockNode('tbody'); b.insertRow = () => { const r = new MockNode('tr'); r.insertCell = () => { const td = new MockNode('td'); r.append(td); return td; }; b.append(r); return r; }; this._bodies.push(b); this.append(b); return b; }
    getContext() { return { clearRect() {}, drawImage() {}, getImageData: (x, y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }), putImageData() {}, save() {}, restore() {}, beginPath() {}, rect() {}, fill() {}, strokeRect() {}, fillRect() {} }; }
    toDataURL() { return PNG_1X1; }
    focus() {}
  }

  const elements = new Map();
  const byId = id => {
    if (!elements.has(id)) {
      const tag = id === 'brush-form' ? 'form' : (id.includes('canvas') || id === 'brush-editor') ? 'canvas' : 'div';
      const el = new MockNode(tag, id);
      if (id === 'brush-model') el.value = 'v3';
      if (id === 'brush-restoration') el.value = 'auto';
      if (id === 'brush-preparation') el.value = 'bypass';
      if (id === 'brush-include-bundle') el.checked = true;
      if (id === 'brush-match-blur') el.checked = true;
      if (id === 'brush-radius') el.value = '1';
      if (id === 'brush-size') el.value = '10';
      if (id === 'brush-plane') el.value = 'protect';
      if (id === 'brush-action') el.value = 'paint';
      if (id === 'live-queue-bar' || id === 'staged-faces-basket') el.classList.add('hidden');
      elements.set(id, el);
    }
    return elements.get(id);
  };

  let stageSeq = 0;
  let enqueueCalls = [];
  let deleteCalls = [];
  let cancelCalls = [];
  let serverPhase = 'running_1';

  const makeItemResult = (label, tier, blurVar) => ({
    original_input: PNG_1X1,
    prepared_input: PNG_1X1,
    result: PNG_1X1,
    bundle: 'data:application/zip;base64,UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA==',
    metadata: {
      selection: 'preconditioned_v34_codeformer',
      neural_forward_attempts: 1,
      neural_forward_returns: 1,
      restoration_applied: true,
      preparation_applied: false,
      seconds: 1.2,
      operating_condition: { tier, advisory_codes: [] },
      r1_ffhq_alignment: { route: 'aligned_5pt' },
      output_diagnostics: { before: { blur_variance: blurVar, noise_sigma_255: 1.5 }, after: { blur_variance: blurVar + 15, noise_sigma_255: 1.0 } },
    },
  });

  const makeStatusPayload = () => {
    if (serverPhase === 'running_1') {
      return {
        run_id: 'a1b2c3d4e5f60718293a4b5c6d7e8f90',
        status: 'running',
        active_item_id: 'item-1',
        active_progress: { active: true, percent: 54, stage: 'inference', label: 'Running V3.4…' },
        completed_count: 0,
        queued_count: 1,
        running_count: 1,
        error_count: 0,
        cancelled_count: 0,
        total_count: 2,
        best_item_id: null,
        bundle_url: null,
        items: [
          { item_id: 'item-1', order_index: 0, face_label: '00:04.2 • Face 1', subject_group: 'Subject A', status: 'running', has_result: false, is_best_frame: false },
          { item_id: 'item-2', order_index: 1, face_label: '00:09.8 • Face 1', subject_group: 'Subject A', status: 'queued', has_result: false, is_best_frame: false },
        ],
      };
    }
    if (serverPhase === 'item_1_done_plus_live_3') {
      return {
        run_id: 'a1b2c3d4e5f60718293a4b5c6d7e8f90',
        status: 'running',
        active_item_id: 'item-2',
        active_progress: { active: true, percent: 40, stage: 'inference', label: 'Running V3.4…' },
        completed_count: 1,
        queued_count: 1,
        running_count: 1,
        error_count: 0,
        cancelled_count: 0,
        total_count: 3,
        best_item_id: null,
        bundle_url: '/face/restoration/queue/a1b2c3d4e5f60718293a4b5c6d7e8f90/bundle',
        items: [
          { item_id: 'item-1', order_index: 0, face_label: '00:04.2 • Face 1', subject_group: 'Subject A', status: 'done', has_result: true, is_best_frame: false, operating_tier: 'optimal', alignment_route: 'aligned_5pt', before_blur_variance: 48.0 },
          { item_id: 'item-2', order_index: 1, face_label: '00:09.8 • Face 1', subject_group: 'Subject A', status: 'running', has_result: false, is_best_frame: false },
          { item_id: 'item-3', order_index: 2, face_label: '00:14.1 • Face 1', subject_group: 'Subject A', status: 'queued', has_result: false, is_best_frame: false },
        ],
      };
    }
    return {
      run_id: 'a1b2c3d4e5f60718293a4b5c6d7e8f90',
      status: 'done',
      active_item_id: null,
      active_progress: { active: false, percent: 100, stage: 'done', label: '' },
      completed_count: 2,
      queued_count: 0,
      running_count: 0,
      error_count: 0,
      cancelled_count: 1,
      total_count: 2,
      best_item_id: 'item-1',
      bundle_url: '/face/restoration/queue/a1b2c3d4e5f60718293a4b5c6d7e8f90/bundle',
      items: [
        { item_id: 'item-1', order_index: 0, face_label: '00:04.2 • Face 1', subject_group: 'Subject A', status: 'done', has_result: true, is_best_frame: true, operating_tier: 'optimal', alignment_route: 'aligned_5pt', before_blur_variance: 48.0 },
        { item_id: 'item-2', order_index: 1, face_label: '00:09.8 • Face 1', subject_group: 'Subject A', status: 'done', has_result: true, is_best_frame: false, operating_tier: 'advisory', alignment_route: 'roll_only', before_blur_variance: 18.0 },
        { item_id: 'item-3', order_index: 2, face_label: '00:14.1 • Face 1', subject_group: 'Subject A', status: 'cancelled', has_result: false, is_best_frame: false },
      ],
    };
  };

  let intervalCb = null;
  const dispatchedEvents = [];
  const winListeners = new Map();
  const winObj = {
    location: { protocol: 'http:' },
    captureGeometry: { makeView: (w, h) => ({ x: 0, y: 0, width: w, height: h }), pointerToSource: (x, y) => ({ x, y, scale: 1 }), isValidCropRect: () => true },
    createRestorationQueue: require('../static/restoration_queue.js').createQueue,
    createLiveRestorationQueue: createLiveQueue,
    restorationQueueLimit: 12,
    addEventListener(type, fn) { (winListeners.get(type) || winListeners.set(type, []).get(type)).push(fn); },
    dispatchEvent(evt) {
      dispatchedEvents.push(evt.type);
      for (const fn of winListeners.get(evt.type) || []) fn(evt);
    },
  };

  const fetchImpl = async (url, opts = {}) => {
    if (url === '/face/restoration/status') {
      return {
        ok: true, status: 200,
        json: async () => ({
          available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
          automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
        }),
      };
    }
    if (url === '/face/restoration/queue/stage') {
      stageSeq++;
      const pill = stageSeq === 2
        ? { label: '<=23 px', tone: 'danger', reasons: ['Sub-threshold'] }
        : { label: 'Optimal', tone: 'optimal', reasons: [] };
      return {
        ok: true, status: 200,
        json: async () => ({
          crop_token: `ctok-${stageSeq}`,
          source_type: 'video_frame',
          frame_index: stageSeq,
          timestamp_sec: stageSeq * 4.2,
          face_label: `00:0${(stageSeq * 4.2).toFixed(1).slice(0, 3)} • Face 1`,
          subject_group: 'Subject A',
          thumbnail: PNG_1X1,
          precheck_pill: pill,
          neural_calls: 0,
        }),
      };
    }
    if (url === '/face/restoration/queue/stage-batch') {
      return {
        ok: true, status: 200,
        json: async () => ({
          staged: [
            {
              crop_token: 'batch-tok-1',
              source_type: 'picture',
              source_filename: 'cctv_01.jpg',
              face_label: 'cctv_01 • Face 1',
              subject_group: 'Batch A',
              thumbnail: PNG_1X1,
              precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] },
              neural_calls: 0,
            },
            {
              crop_token: 'batch-tok-2',
              source_type: 'picture',
              source_filename: 'cctv_02.jpg',
              face_label: 'cctv_02 • Face 1',
              subject_group: 'Batch A',
              thumbnail: PNG_1X1,
              precheck_pill: { label: 'Advisory', tone: 'warning', reasons: ['Severe blur'] },
              neural_calls: 0,
            },
          ],
          errors: [],
          files_processed: 2,
          neural_calls: 0,
        }),
      };
    }
    if (url === '/face/restoration/queue/enqueue') {
      const body = JSON.parse(opts.body);
      enqueueCalls.push(body);
      if (body.run_id) serverPhase = 'item_1_done_plus_live_3';
      return { ok: true, status: 200, json: async () => makeStatusPayload() };
    }
    if (url === '/face/restoration/queue/a1b2c3d4e5f60718293a4b5c6d7e8f90/status') {
      return { ok: true, status: 200, json: async () => makeStatusPayload() };
    }
    if (url === '/face/restoration/queue/a1b2c3d4e5f60718293a4b5c6d7e8f90/items/item-1') {
      return {
        ok: true, status: 200,
        json: async () => ({
          item_id: 'item-1',
          result: {
            ...makeItemResult('00:04.2 • Face 1', 'optimal', 48.0),
            metadata: {
              ...makeItemResult('00:04.2 • Face 1', 'optimal', 48.0).metadata,
              operating_condition: {
                tier: 'advisory',
                advisory_codes: ['missing_facial_features'],
                missing_features: [
                  { feature: 'left_eye', label: 'Left Eye', status: 'missing', bbox_norm: [0.22, 0.28, 0.22, 0.14], signal_score: 0.08, reason: 'no structural signal' },
                ],
              },
            },
          },
        }),
      };
    }
    if (url === '/face/restoration/queue/a1b2c3d4e5f60718293a4b5c6d7e8f90/items/item-2') {
      return { ok: true, status: 200, json: async () => ({ item_id: 'item-2', result: makeItemResult('00:09.8 • Face 1', 'advisory', 18.0) }) };
    }
    if (opts.method === 'DELETE' && url.includes('/items/item-3')) {
      deleteCalls.push(url);
      serverPhase = 'all_done';
      return { ok: true, status: 200, json: async () => makeStatusPayload() };
    }
    if (url === '/face/restoration/queue/a1b2c3d4e5f60718293a4b5c6d7e8f90/cancel-pending') {
      cancelCalls.push(url);
      return { ok: true, status: 200, json: async () => makeStatusPayload() };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };

  class MockImage {
    constructor() { this.src = ''; this.naturalWidth = 256; this.naturalHeight = 256; }
    async decode() {}
  }

  const sandbox = {
    window: winObj,
    document: {
      getElementById: byId,
      createElement: tag => new MockNode(tag),
      querySelectorAll: () => [],
      addEventListener() {},
    },
    fetch: fetchImpl,
    Image: MockImage,
    ImageData: class { constructor(data, w, h) { this.data = data; this.width = w; this.height = h; } },
    Blob, File, FormData, Uint8Array, Uint8ClampedArray, Uint32Array, DataView, TextEncoder, atob,
    CustomEvent: class { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
    Event: class { constructor(type) { this.type = type; } },
    URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} },
    requestAnimationFrame: fn => { fn(); return 1; },
    cancelAnimationFrame() {},
    setInterval: fn => { intervalCb = fn; return 1; },
    clearInterval: () => { intervalCb = null; },
    setTimeout, clearTimeout,
  };

  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8'),
    sandbox,
    { filename: 'implementation.js' }
  );
  await new Promise(r => setImmediate(r));

  // 1) Stage 2 video crops across timestamps into the persistent basket.
  byId('basket-subject-group').value = 'Subject A';
  const r1 = await winObj.restorationInput.stageVideoCrops(
    [{ file: new Blob(['a'], { type: 'image/png' }), captureId: 'c1', faceNumber: 1, frameIndex: 1, timestampSec: 4.2 }],
    { token: 'tok', isCurrent: () => true }
  );
  const r2 = await winObj.restorationInput.stageVideoCrops(
    [{ file: new Blob(['b'], { type: 'image/png' }), captureId: 'c2', faceNumber: 1, frameIndex: 2, timestampSec: 9.8 }],
    { token: 'tok', isCurrent: () => true }
  );
  assert.equal(r1.ok, true);
  assert.equal(r1.enqueuedLive, false);
  assert.equal(r2.basketCount, 2);
  assert.equal(byId('staged-faces-basket').classList.contains('hidden'), false);
  assert.equal(byId('staged-faces-strip').children.length, 2);
  assert.equal(byId('staged-basket-count').textContent, '2');

  // 2) Restore Basket -> Step 2 -> submit -> starts backend FIFO queue!
  await byId('basket-continue').dispatchEvent({ type: 'click' });
  assert.equal(winObj.restorationInput.basketBatchActive, true);
  await byId('brush-form').dispatchEvent({ type: 'submit' });
  await new Promise(r => setImmediate(r));

  assert.equal(enqueueCalls.length, 1);
  assert.equal(enqueueCalls[0].run_id, null);
  assert.equal(enqueueCalls[0].items.length, 2);
  assert.equal(byId('live-queue-bar').classList.contains('hidden'), false);
  assert.match(byId('live-queue-summary').textContent, /Restoring 1 of 2/);

  // 3) Click "+ Add Another Face / Frame" while running -> appends directly to active run_id!
  await byId('live-queue-add-more').dispatchEvent({ type: 'click' });
  assert.ok(dispatchedEvents.includes('queue:open-inspect'));
  const r3 = await winObj.restorationInput.stageVideoCrops(
    [{ file: new Blob(['c'], { type: 'image/png' }), captureId: 'c3', faceNumber: 1, frameIndex: 3, timestampSec: 14.1 }],
    { token: 'tok', isCurrent: () => true }
  );
  assert.equal(r3.ok, true);
  assert.equal(r3.enqueuedLive, true);
  assert.equal(enqueueCalls.length, 2);
  assert.equal(enqueueCalls[1].run_id, 'a1b2c3d4e5f60718293a4b5c6d7e8f90');

  // Poll to fetch completed item-1 while item-2 runs and item-3 is queued
  if (intervalCb) await intervalCb();
  await new Promise(r => setImmediate(r));
  assert.equal(byId('result-queue-toolbar').classList.contains('hidden'), false);
  assert.equal(byId('result-queue-tabs').children.length, 3);

  // Remove queued item-3 inline via its remove button (×) -> triggers DELETE and finishes run!
  const item3Wrap = byId('result-queue-tabs').children[2];
  const rmBtn = item3Wrap.children[1];
  await rmBtn.dispatchEvent({ type: 'click' });
  assert.equal(deleteCalls.length, 1);

  if (intervalCb) await intervalCb();
  await new Promise(r => setImmediate(r));
  await new Promise(r => setImmediate(r));

  // Both item-1 and item-2 completed -> Best Frame badge + Compare Side-by-Side + Multi-Item Audit ZIP!
  assert.equal(byId('result-compare-toggle').classList.contains('hidden'), false);
  assert.equal(byId('brush-result-multi-bundle').classList.contains('hidden'), false);
  assert.equal(byId('brush-result-multi-bundle').href, '/face/restoration/queue/a1b2c3d4e5f60718293a4b5c6d7e8f90/bundle');

  await byId('result-compare-toggle').dispatchEvent({ type: 'click' });
  assert.equal(byId('result-side-by-side').classList.contains('hidden'), false);
  assert.equal(byId('result-side-by-side').children.length, 2);
  assert.equal(byId('result-side-by-side').children[0].classList.contains('is-best'), true);

  // 4) Batch photo staging from Step 1 Picture Mode populates basket with filenames & Pre-Restore pills.
  const bRes = await winObj.restorationInput.stageBatchPhotoFiles([
    new File(['img1'], 'cctv_01.jpg', { type: 'image/jpeg' }),
    new File(['img2'], 'cctv_02.jpg', { type: 'image/jpeg' }),
  ]);
  assert.equal(bRes.ok, true);
  assert.equal(bRes.stagedCount, 2);
  assert.equal(byId('staged-faces-strip').children.length, 2);
  assert.equal(byId('staged-basket-count').textContent, '2');

  // 5) Collapsible Step 1 basket & Step 4 missing-feature overlay toggle + jump dropdown work cleanly.
  await byId('basket-toggle-collapse').dispatchEvent({ type: 'click' });
  assert.equal(byId('staged-basket-body').classList.contains('hidden'), true);
  await byId('basket-toggle-collapse').dispatchEvent({ type: 'click' });
  assert.equal(byId('staged-basket-body').classList.contains('hidden'), false);

  assert.equal(byId('missing-features-bar').classList.contains('hidden'), false);
  assert.equal(byId('toggle-missing-features').checked, false);
  assert.equal(byId('brush-result-input-overlay').classList.contains('hidden'), true);
  byId('toggle-missing-features').checked = true;
  await byId('toggle-missing-features').dispatchEvent({ type: 'change' });
  assert.equal(byId('brush-result-input-overlay').classList.contains('hidden'), false);
  byId('toggle-missing-features').checked = false;
  await byId('toggle-missing-features').dispatchEvent({ type: 'change' });
  assert.equal(byId('brush-result-input-overlay').classList.contains('hidden'), true);
  assert.ok(byId('result-queue-select').children.length >= 2);
});

test('strict CSP compliance and pinned cache-busting query versions remain intact', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'templates', 'implementation.html'), 'utf8');
  const implJs = fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8');
  const compJs = fs.readFileSync(path.join(__dirname, '..', 'static', 'completion.js'), 'utf8');
  const queueJs = fs.readFileSync(path.join(__dirname, '..', 'static', 'restoration_queue.js'), 'utf8');
  const capJs = fs.readFileSync(path.join(__dirname, '..', 'static', 'capture.js'), 'utf8');

  assert.equal(html.includes(' style='), false, 'implementation.html must have 0 inline style= attributes');
  assert.equal(/\.style\./.test(implJs), false, 'implementation.js must have 0 .style.* writes');
  assert.equal(/\.style\./.test(compJs), false, 'completion.js must have 0 .style.* writes');
  assert.equal(/\.style\./.test(queueJs), false, 'restoration_queue.js must have 0 .style.* writes');
  assert.equal(/\.style\./.test(capJs), false, 'capture.js must have 0 .style.* writes');

  assert.ok(html.includes('/static/completion.css?v=5'));
  assert.ok(html.includes('/static/viewport-workbench.css?v=38'));
  assert.ok(html.includes('/static/completion.js?v=22'));
  assert.ok(html.includes('/static/restoration_queue.js?v=4'));
  assert.ok(html.includes('/static/implementation.js?v=57'));
  assert.ok(html.includes('/static/viewport-workbench.js?v=26'));
  assert.ok(html.includes('/static/capture.js?v=22'));
  assert.ok(html.includes('id="staged-faces-basket"'));
  assert.ok(html.includes('id="basket-toggle-collapse"'));
  assert.ok(html.includes('id="live-queue-toggle-drawer"'));
  assert.ok(html.includes('id="live-queue-drawer"'));
  assert.ok(html.includes('id="result-queue-select"'));
  assert.ok(html.includes('id="missing-features-bar"'));
  assert.ok(html.includes('id="brush-result-input-overlay"'));
  assert.ok(html.includes('id="brush-result-output-overlay"'));
  assert.ok(html.includes('id="picture-batch-files"'));
  assert.ok(html.includes('id="picture-batch-add"'));
  assert.ok(html.includes('id="live-queue-bar"'));
  assert.ok(html.includes('id="result-queue-toolbar"'));
  assert.ok(html.includes('id="result-back-inspect"'));
  assert.ok(html.includes('id="step2-prep-preset"'));
  assert.ok(html.includes('id="step2-prep-strength"'));
  assert.ok(html.includes('id="options-prep-compare"'));
  assert.ok(html.includes('id="result-side-by-side"'));
  assert.ok(html.includes('<input id="toggle-missing-features" type="checkbox">'));
  assert.equal(html.includes('id="toggle-missing-features" type="checkbox" checked'), false);
  const resultSecIdx = html.indexOf('data-screen="result"');
  const rightPanelIdx = html.indexOf('class="work-visual gallery-visual picture-result-visual"', resultSecIdx);
  assert.ok(resultSecIdx > 0 && rightPanelIdx > resultSecIdx);
  const leftIds = ['id="result-queue-toolbar"', 'id="brush-input-advisories"', 'id="missing-features-bar"'];
  assert.equal(leftIds.length, 3);
  for (const leftId of leftIds) {
    const pos = html.indexOf(leftId, resultSecIdx);
    assert.ok(pos > resultSecIdx && pos < rightPanelIdx, `${leftId} must live in left .work-controls panel`);
  }
  assert.ok(html.indexOf('class="restored-primary-figure"', rightPanelIdx) > rightPanelIdx);
});

test('viewport-workbench allows Change input settings, run-back, Back to Step 1, and clickable journey steps after batch restoration', () => {
  class MiniClassList {
    constructor() { this._set = new Set(); }
    add(...items) { items.forEach(i => this._set.add(i)); }
    remove(...items) { items.forEach(i => this._set.delete(i)); }
    toggle(item, force) {
      const on = force === undefined ? !this._set.has(item) : Boolean(force);
      if (on) this._set.add(item); else this._set.delete(item);
      return on;
    }
    contains(item) { return this._set.has(item); }
  }
  class MiniNode {
    constructor(tag = 'div', id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.classList = new MiniClassList();
      this.attributes = new Map();
      this.children = [];
      this.parent = null;
      this.dataset = {};
      this.textContent = '';
      this.value = '';
      this.tabIndex = -1;
    }
    set className(val) {
      this.classList._set = new Set(String(val || '').split(/\s+/).filter(Boolean));
    }
    get className() {
      return [...this.classList._set].join(' ');
    }
    setAttribute(k, v) { this.attributes.set(k, String(v)); }
    getAttribute(k) { return this.attributes.get(k) ?? null; }
    removeAttribute(k) { this.attributes.delete(k); }
    addEventListener() {}
    append(...nodes) {
      for (const n of nodes) {
        if (n && typeof n === 'object') n.parent = this;
        this.children.push(n);
      }
    }
    prepend(...nodes) {
      for (const n of nodes) {
        if (n && typeof n === 'object') n.parent = this;
      }
      this.children.unshift(...nodes);
    }
    matches(sel) {
      if (sel === '[data-nav]') return Boolean(this.dataset.nav || this.attributes.has('data-nav'));
      if (sel === '.journey-progress') return this.classList.contains('journey-progress');
      if (sel === '.journey-progress [data-nav]') return this.matches('[data-nav]') && Boolean(this.closest('.journey-progress'));
      if (sel === '.hidden') return this.classList.contains('hidden');
      return false;
    }
    closest(sel) {
      let cur = this;
      while (cur) {
        if (cur.matches(sel)) return cur;
        cur = cur.parent;
      }
      return null;
    }
    querySelector(sel) {
      if (sel === '.work-controls') return this._controls || null;
      if (sel === 'h1') return this._h1 || null;
      return null;
    }
    querySelectorAll() { return []; }
    focus() {}
  }

  const screens = ['inspect', 'options', 'run', 'result'].map(name => {
    const s = new MiniNode('section');
    s.dataset = { screen: name };
    s._controls = new MiniNode('div');
    s._h1 = new MiniNode('h1');
    s.append(s._controls);
    return s;
  });
  const elements = new Map();
  const byId = id => {
    if (!elements.has(id)) {
      const el = new MiniNode(id === 'brush-form' ? 'form' : 'div', id);
      if (id === 'upload-preview') el.classList.add('hidden');
      if (id === 'brush-preparation') el.value = 'bypass';
      if (id === 'brush-restoration') el.value = 'auto';
      elements.set(id, el);
    }
    return elements.get(id);
  };
  const listeners = new Map();
  const restInput = {
    video: false,
    basketBatchActive: false,
    hasBasketItems: false,
    hasQueueRun: true,
    busy: false,
    clearVideoBatch() {},
    confirmPreparation: () => true,
  };
  const sandbox = {
    window: {
      restorationInput: restInput,
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      dispatchEvent(evt) {
        for (const fn of listeners.get(evt.type) || []) fn(evt);
      },
    },
    document: {
      title: '',
      getElementById: byId,
      querySelectorAll: sel => sel === '.work-screen' ? screens : [],
      createElement: tag => new MiniNode(tag),
      addEventListener(type, fn) {
        if (!listeners.has(`doc:${type}`)) listeners.set(`doc:${type}`, []);
        listeners.get(`doc:${type}`).push(fn);
      },
    },
    MutationObserver: class { observe() {} },
    ResizeObserver: class { observe() {} },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; Object.assign(this, init); } },
    Event: class { constructor(type) { this.type = type; } },
    requestAnimationFrame: () => 1,
  };
  const vwSource = fs.readFileSync(path.join(__dirname, '..', 'static', 'viewport-workbench.js'), 'utf8');
  vm.runInNewContext(vwSource, sandbox, { filename: 'viewport-workbench.js' });

  const fireDoc = (type, evt) => {
    for (const fn of listeners.get(`doc:${type}`) || []) fn(evt);
  };
  const fireWin = (type, evt = {}) => {
    for (const fn of listeners.get(type) || []) fn(evt);
  };

  // 1) Move to Step 4 result (after batch restoration) -> clicking "Change input settings" goes cleanly to Step 1 inspect.
  fireWin('queue:open-result');
  assert.equal(screens[3].classList.contains('is-active'), true);
  const optionsBtn = new MiniNode('button');
  optionsBtn.dataset.nav = 'options';
  fireDoc('click', { target: optionsBtn });
  assert.equal(screens[0].classList.contains('is-active'), true);
  assert.equal(byId('workbench-notice').textContent, '');

  // 2) From Step 3 run during a batch run -> clicking Back ("run-back") returns cleanly to Step 1 inspect.
  fireWin('queue:open-run');
  assert.equal(screens[2].classList.contains('is-active'), true);
  const runBackBtn = new MiniNode('button');
  runBackBtn.dataset.nav = 'run-back';
  fireDoc('click', { target: runBackBtn });
  assert.equal(screens[0].classList.contains('is-active'), true);

  // 3) From Step 4 result -> clicking explicit "Back to Step 1" ([data-nav="inspect"]) returns to inspect.
  fireWin('queue:open-result');
  const backStep1Btn = new MiniNode('button');
  backStep1Btn.dataset.nav = 'inspect';
  fireDoc('click', { target: backStep1Btn });
  assert.equal(screens[0].classList.contains('is-active'), true);

  // 4) Completed "Picture" step in Step 4's .journey-progress navigates to inspect (and is blocked while busy).
  fireWin('queue:open-result');
  const progressNav = screens[3]._controls.children[0];
  const pictureStepLi = progressNav.children[0].children[0];
  assert.equal(pictureStepLi.dataset.nav, 'inspect');
  assert.equal(pictureStepLi.classList.contains('is-navigable'), true);

  restInput.busy = true;
  fireDoc('click', { target: pictureStepLi });
  assert.equal(screens[3].classList.contains('is-active'), true);

  restInput.busy = false;
  fireDoc('click', { target: pictureStepLi });
  assert.equal(screens[0].classList.contains('is-active'), true);

  // 5) With no upload, no basket, and no queue run, clicking options still shows the standard notice.
  restInput.hasQueueRun = false;
  fireDoc('click', { target: optionsBtn });
  assert.equal(screens[0].classList.contains('is-active'), true);
  assert.equal(byId('workbench-notice').textContent, 'Choose a picture before continuing.');
});

test('viewport-workbench flushFits excludes .feature-callout-canvas so Before overlay never stretches to 600px', () => {
  const vwSource = fs.readFileSync(path.join(__dirname, '..', 'static', 'viewport-workbench.js'), 'utf8');
  assert.ok(
    vwSource.includes("canvas:not(.ambient-shader):not(.feature-callout-canvas)"),
    'flushFits must exclude .feature-callout-canvas from full-pane editor sizing'
  );

  const overlayCanvas = {
    width: 256,
    height: 256,
    style: {},
    classList: { contains: c => c === 'feature-callout-canvas' },
  };
  let queriedSelector = null;
  const resultVisual = {
    clientWidth: 800,
    clientHeight: 700,
    getClientRects: () => [{ width: 800, height: 700 }],
    querySelector: sel => {
      queriedSelector = sel;
      if (sel.includes(':not(.feature-callout-canvas)')) return null;
      return overlayCanvas;
    },
    addEventListener() {},
  };
  const screens = ['inspect', 'result'].map(name => ({
    dataset: { screen: name },
    classList: {
      _s: new Set(),
      add(c) { this._s.add(c); },
      remove(c) { this._s.delete(c); },
      toggle(c, f) { if (f) this._s.add(c); else this._s.delete(c); },
      contains(c) { return this._s.has(c); },
    },
    closest: () => null,
    querySelector: () => null,
    querySelectorAll: sel => (name === 'result' && sel === '.work-visual') ? [resultVisual] : [],
  }));
  const elements = new Map();
  const byId = id => {
    if (!elements.has(id)) {
      elements.set(id, {
        id,
        textContent: '',
        value: '',
        classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
        getAttribute: () => null,
        setAttribute() {},
        removeAttribute() {},
        addEventListener() {},
        closest: () => null,
        contains: () => false,
        append() {},
      });
    }
    return elements.get(id);
  };
  let scheduledFit = null;
  const listeners = new Map();
  const sandbox = {
    window: {
      restorationInput: { video: false, basketBatchActive: false, hasBasketItems: false, hasQueueRun: false },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      dispatchEvent(evt) {
        for (const fn of listeners.get(evt.type) || []) fn(evt);
      },
    },
    document: {
      title: '',
      getElementById: byId,
      querySelectorAll: sel => sel === '.work-screen' ? screens : [],
      createElement: () => ({ className: '', setAttribute() {}, append() {} }),
      addEventListener() {},
    },
    getComputedStyle: () => ({ paddingLeft: '0', paddingRight: '0', paddingTop: '0', paddingBottom: '0', rowGap: '0' }),
    MutationObserver: class { observe() {} },
    ResizeObserver: class { observe() {} },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; Object.assign(this, init); } },
    Event: class { constructor(type) { this.type = type; } },
    requestAnimationFrame: fn => { scheduledFit = fn; return 1; },
  };
  vm.runInNewContext(vwSource, sandbox, { filename: 'viewport-workbench.js' });
  for (const fn of listeners.get('queue:open-result') || []) fn();
  assert.equal(typeof scheduledFit, 'function');
  scheduledFit();
  assert.equal(queriedSelector, 'canvas:not(.ambient-shader):not(.feature-callout-canvas)');
  assert.equal(overlayCanvas.style.width, undefined);
  assert.equal(overlayCanvas.style.height, undefined);
});

test('Step 2 preparation filter selector previews live Auto/preset output and forwards prep_preset + prep_strength', async () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'templates', 'implementation.html'), 'utf8');
  for (const preset of [
    'auto', 'none', 'pixelate_degrid', 'gaussian_blur', 'mosaic_pixelation',
    'lcd_moire_scanlines', 'macroblock_deblocking', 'noise_denoise', 'motion_blur',
    'edge_deringing', 'gradient_debanding', 'tangent_antialiasing',
    'chroma_debleeding', 'low_light_haze_glare',
  ]) {
    assert.ok(html.includes(`value="${preset}"`), `Missing Step 2 preset option: ${preset}`);
  }

  class MiniClassList {
    constructor() { this._s = new Set(); }
    add(...items) { items.forEach(i => this._s.add(i)); }
    remove(...items) { items.forEach(i => this._s.delete(i)); }
    toggle(item, force) {
      const on = force === undefined ? !this._s.has(item) : Boolean(force);
      if (on) this._s.add(item); else this._s.delete(item);
      return on;
    }
    contains(item) { return this._s.has(item); }
  }
  class MiniEl {
    constructor(tag = 'div', id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.classList = new MiniClassList();
      this.attrs = new Map();
      this.listeners = new Map();
      this.children = [];
      this.dataset = {};
      this.textContent = '';
      this.value = '';
      this.checked = false;
      this.disabled = false;
      this.src = '';
      this.href = '';
      this.width = 256;
      this.height = 256;
      this.naturalWidth = 256;
      this.naturalHeight = 256;
    }
    setAttribute(k, v) { this.attrs.set(k, String(v)); if (k === 'src') this.src = String(v); }
    getAttribute(k) { return k === 'src' ? (this.src || null) : (this.attrs.get(k) ?? null); }
    hasAttribute(k) { return this.attrs.has(k) || (k === 'href' && Boolean(this.href)); }
    removeAttribute(k) { this.attrs.delete(k); if (k === 'src') this.src = ''; if (k === 'href') this.href = ''; }
    addEventListener(t, fn) { (this.listeners.get(t) || this.listeners.set(t, []).get(t)).push(fn); }
    async dispatchEvent(evt) {
      const e = { preventDefault() {}, target: this, ...evt };
      for (const fn of this.listeners.get(e.type) || []) await fn(e);
    }
    append(...n) { this.children.push(...n); }
    replaceChildren(...n) { this.children = [...n]; }
    closest(sel) { return sel === '.work-screen' ? new MiniEl('section') : null; }
    querySelector() { return null; }
    querySelectorAll() { return []; }
    createCaption() { const c = new MiniEl('caption'); this.append(c); return c; }
    createTHead() { const h = new MiniEl('thead'); h.insertRow = () => { const r = new MiniEl('tr'); h.append(r); return r; }; this.append(h); return h; }
    createTBody() { const b = new MiniEl('tbody'); b.insertRow = () => { const r = new MiniEl('tr'); r.insertCell = () => { const td = new MiniEl('td'); r.append(td); return td; }; b.append(r); return r; }; this.append(b); return b; }
    getContext() { return { clearRect() {}, drawImage() {}, getImageData: (x, y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }), putImageData() {}, save() {}, restore() {}, strokeRect() {}, fillRect() {} }; }
    toDataURL() { return PNG_1X1; }
    focus() {}
  }

  const els = new Map();
  const byId = id => {
    if (!els.has(id)) {
      const el = new MiniEl(id === 'brush-form' ? 'form' : 'div', id);
      el.parentElement = new MiniEl('div');
      if (id === 'brush-model') el.value = 'v3';
      if (id === 'brush-restoration') el.value = 'auto';
      if (id === 'brush-preparation') el.value = 'bypass';
      if (id === 'step2-prep-preset') el.value = 'auto';
      if (id === 'step2-prep-strength') el.value = '3.0';
      if (id === 'step2-prep-strength-row') el.classList.add('hidden');
      if (id === 'options-prep-compare') el.classList.add('hidden');
      if (id === 'options-prefilter-compare') el.classList.add('hidden');
      if (id === 'step2-prefilter-card') el.classList.add('hidden');
      if (id === 'brush-include-bundle') el.checked = false;
      els.set(id, el);
    }
    return els.get(id);
  };
  const winListeners = new Map();
  const prepCalls = [];
  let lastRestoreForm = null;
  let lastEnqueueJson = null;

  class MockFormData {
    constructor() { this._m = new Map(); }
    append(k, v) { this._m.set(k, v); }
    set(k, v) { this._m.set(k, v); }
    get(k) { return this._m.get(k); }
  }
  const winObj = {
    captureGeometry: { makeView: () => ({}), pointerToSource: () => [0, 0], isValidCropRect: () => true },
    createLiveRestorationQueue: createLiveQueue,
    addEventListener(t, fn) { (winListeners.get(t) || winListeners.set(t, []).get(t)).push(fn); },
    dispatchEvent(evt) { for (const fn of winListeners.get(evt.type) || []) fn(evt); },
    location: { protocol: 'http:' },
  };
  const sandbox = {
    window: winObj,
    document: {
      getElementById: byId,
      createElement: tag => new MiniEl(tag),
      addEventListener() {},
      querySelectorAll: () => [],
    },
    FormData: MockFormData,
    Image: class { constructor() { this.naturalWidth = 256; this.naturalHeight = 256; } async decode() {} },
    ImageData: class { constructor(data, width, height) { this.data = data; this.width = width; this.height = height; } },
    Blob,
    File: class MockFile { constructor(parts, name, opts = {}) { this.name = name; this.type = opts.type || 'image/png'; this.size = 1024; } },
    Event: class { constructor(type) { this.type = type; } },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; Object.assign(this, init); } },
    fetch: async (url, opts = {}) => {
      if (url === '/face/restoration/status') {
        return { ok: true, json: async () => ({ available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0, automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' } }) };
      }
      if (url === '/face/restoration/inspect') {
        return { ok: true, json: async () => ({ width: 256, height: 256, source: PNG_1X1, neural_calls: 0, face_crops: [] }) };
      }
      if (url === '/face/restoration/prefilter-preview') {
        return { ok: true, json: async () => ({ detected: false, neural_calls: 0 }) };
      }
      if (url === '/face/restoration/prep-preview') {
        const preset = opts.body.get('prep_preset');
        const strength = opts.body.get('prep_strength');
        prepCalls.push({ preset, strength });
        return {
          ok: true,
          json: async () => ({
            neural_calls: 0,
            preset,
            preset_label: preset === 'pixelate_degrid' ? 'Pixelate + Smooth (LCD De-Grid)' : 'Auto (Recommended)',
            strength: Number(strength),
            original_preview: PNG_1X1,
            prepared_preview: PNG_1X1,
            before_sharpness: 85.7,
            prepared_sharpness: preset === 'pixelate_degrid' ? 12.4 : 65.2,
            summary_text: preset === 'pixelate_degrid' ? 'Pixelate + Smooth (LCD De-Grid)' : 'Auto: Direct',
          }),
        };
      }
      if (url === '/face/restoration/restore') {
        lastRestoreForm = opts.body;
        return {
          ok: true,
          json: async () => ({
            original_input: PNG_1X1,
            prepared_input: PNG_1X1,
            result: PNG_1X1,
            metadata: {
              selection: 'preconditioned_v34_codeformer',
              neural_forward_attempts: 1,
              neural_forward_returns: 1,
              restoration_applied: true,
              seconds: 0.5,
              automatic_preparation: { route: 'operator_prep_preset', preset: 'pixelate_degrid', summary: 'Pixelate + Smooth (LCD De-Grid)' },
              output_diagnostics: { before: { blur_variance: 85.7, noise_sigma_255: 1.2 }, prepared: { blur_variance: 12.4, noise_sigma_255: 0.5 }, after: { blur_variance: 140.0, noise_sigma_255: 0.6 } },
            },
          }),
        };
      }
      if (url === '/face/restoration/queue/stage') {
        return { ok: true, json: async () => ({ crop_token: 'tok-p1', face_label: 'Picture • Face 1', thumbnail: PNG_1X1, precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] } }) };
      }
      if (url === '/face/restoration/queue/enqueue') {
        lastEnqueueJson = JSON.parse(opts.body);
        return { ok: true, json: async () => ({ run_id: 'run-p1', status: 'done', active: false, items: [], total_count: 1, completed_count: 0, queued_count: 0, error_count: 0 }) };
      }
      return { ok: false, json: async () => ({}) };
    },
    setInterval: () => 1,
    clearInterval: () => {},
    setTimeout: fn => { fn(); return 1; },
    clearTimeout: () => {},
    requestAnimationFrame: fn => { fn(); return 1; },
    cancelAnimationFrame: () => {},
    URL: { createObjectURL: () => 'blob:mock', revokeObjectURL: () => {} },
    Uint8Array, Uint8ClampedArray, Number, String, Array, Object, Boolean, Math, JSON, Set, Map, Promise, Error, Date,
  };
  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8'),
    sandbox,
    { filename: 'implementation.js' }
  );
  await new Promise(r => setTimeout(r, 0));

  const mockFile = new sandbox.File(['x'], 'lcd.png', { type: 'image/png' });
  await winObj.restorationInput.use(mockFile);
  winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await new Promise(r => setTimeout(r, 0));

  // Entering Step 2 automatically fetches & renders Auto output preview!
  assert.equal(prepCalls.length >= 1 && prepCalls[0].preset === 'auto', true);
  assert.equal(byId('options-prep-compare').classList.contains('hidden'), false);
  assert.equal(byId('step2-prep-strength-row').classList.contains('hidden'), true);
  assert.match(byId('step2-prep-summary').textContent, /85\.7.*65\.2/);

  // Switching to Pixelate + Smooth reveals strength slider, re-fetches preview, and forwards on /restore!
  byId('step2-prep-preset').value = 'pixelate_degrid';
  await byId('step2-prep-preset').dispatchEvent({ type: 'change' });
  await new Promise(r => setTimeout(r, 0));
  assert.equal(byId('step2-prep-strength-row').classList.contains('hidden'), false);
  byId('step2-prep-strength').value = '4.0';
  await byId('step2-prep-strength').dispatchEvent({ type: 'change' });
  await new Promise(r => setTimeout(r, 0));
  assert.equal(prepCalls[prepCalls.length - 1].preset, 'pixelate_degrid');
  assert.equal(prepCalls[prepCalls.length - 1].strength, '4.0');
  assert.match(byId('step2-prep-summary').textContent, /12\.4/);

  await byId('brush-form').dispatchEvent({ type: 'submit' });
  await new Promise(r => setTimeout(r, 0));
  assert.equal(lastRestoreForm.get('prep_preset'), 'pixelate_degrid');
  assert.equal(lastRestoreForm.get('prep_strength'), '4.0');

  // Batch queue also forwards prep_preset & prep_strength!
  await winObj.restorationInput.stageCurrentPictureCrop();
  await byId('basket-continue').dispatchEvent({ type: 'click' });
  byId('step2-prep-preset').value = 'pixelate_degrid';
  byId('step2-prep-strength').value = '4.0';
  await byId('brush-form').dispatchEvent({ type: 'submit' });
  await new Promise(r => setTimeout(r, 0));
  assert.equal(lastEnqueueJson.prep_preset, 'pixelate_degrid');
  assert.equal(lastEnqueueJson.prep_strength, 4.0);
});

test('Step 2 prep-preview works in Video CCTV and Multi-Frame Basket, and multi-filter expands per face across Picture, Video, and Basket', async () => {
  class MiniClassList {
    constructor() { this._set = new Set(); }
    add(...xs) { xs.forEach(x => this._set.add(x)); }
    remove(...xs) { xs.forEach(x => this._set.delete(x)); }
    contains(x) { return this._set.has(x); }
    toggle(x, force) {
      const next = force === undefined ? !this._set.has(x) : Boolean(force);
      if (next) this._set.add(x); else this._set.delete(x);
      return next;
    }
  }
  class MiniEl {
    constructor(tag, id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.classList = new MiniClassList();
      this.attributes = new Map();
      this.listeners = new Map();
      this.children = [];
      this.dataset = {};
      this.textContent = '';
      this.value = '';
      this.checked = false;
      this.disabled = false;
      this.hidden = false;
      this.src = '';
    }
    get className() { return [...this.classList._set].join(' '); }
    set className(v) {
      this.classList._set = new Set(String(v || '').trim().split(/\s+/).filter(Boolean));
    }
    setAttribute(k, v) { this.attributes.set(k, String(v)); }
    getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; }
    removeAttribute(k) { this.attributes.delete(k); if (k === 'src') this.src = ''; }
    hasAttribute(k) { return this.attributes.has(k); }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    async dispatchEvent(evt) {
      const e = evt || { type: '' };
      if (!e.preventDefault) e.preventDefault = () => {};
      for (const fn of this.listeners.get(e.type) || []) await fn(e);
    }
    append(...nodes) {
      for (const n of nodes) {
        if (n && typeof n === 'object') n.parentElement = this;
        this.children.push(n);
      }
    }
    replaceChildren(...nodes) {
      this.children = [];
      this.append(...nodes);
    }
    _matches(sel) {
      const s = String(sel || '').trim();
      if (!s) return false;
      if (s.startsWith('.')) return Boolean(this.classList?.contains(s.slice(1)));
      if (s.startsWith('#')) return this.id === s.slice(1);
      return this.tagName === s.toUpperCase();
    }
    querySelectorAll(sel) {
      const out = [];
      const walk = nodes => {
        for (const n of nodes || []) {
          if (n && typeof n._matches === 'function' && n._matches(sel)) out.push(n);
          if (n && Array.isArray(n.children)) walk(n.children);
        }
      };
      walk(this.children);
      return out;
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    closest(sel) { return sel === '.work-screen' ? new MockNode('section') : null; }
    getContext() {
      return {
        drawImage() {},
        getImageData: () => ({ data: new Uint8ClampedArray(256 * 256 * 4) }),
        putImageData() {},
        clearRect() {},
      };
    }
    focus() {}
  }

  const els = new Map();
  const byId = id => {
    if (!els.has(id)) {
      const el = new MiniEl(id === 'brush-form' ? 'form' : 'div', id);
      el.parentElement = new MiniEl('div');
      if (id === 'brush-model') el.value = 'v3';
      if (id === 'brush-restoration') el.value = 'auto';
      if (id === 'brush-preparation') el.value = 'bypass';
      if (id === 'step2-prep-preset') el.value = 'auto';
      if (id === 'step2-prep-strength') el.value = '3.0';
      if (id === 'step2-prep-strength-row') el.classList.add('hidden');
      if (id === 'options-prep-compare') el.classList.add('hidden');
      if (id === 'options-prefilter-compare') el.classList.add('hidden');
      if (id === 'step2-prefilter-card') el.classList.add('hidden');
      if (id === 'brush-include-bundle') el.checked = false;
      els.set(id, el);
    }
    return els.get(id);
  };
  const winListeners = new Map();
  const prepCalls = [];
  const enqueueBodies = [];
  let stageCounter = 0;
  let nextEnqueueError = null;

  class MockFormData {
    constructor() { this._m = new Map(); }
    append(k, v) { this._m.set(k, v); }
    set(k, v) { this._m.set(k, v); }
    get(k) { return this._m.get(k); }
  }
  const winObj = {
    captureGeometry: { makeView: () => ({}), pointerToSource: () => [0, 0], isValidCropRect: () => true },
    createRestorationQueue: createQueue,
    restorationQueueLimit: 12,
    createLiveRestorationQueue: createLiveQueue,
    addEventListener(t, fn) { (winListeners.get(t) || winListeners.set(t, []).get(t)).push(fn); },
    dispatchEvent(evt) { for (const fn of winListeners.get(evt.type) || []) fn(evt); },
    location: { protocol: 'http:' },
  };
  const sandbox = {
    window: winObj,
    document: {
      getElementById: byId,
      createElement: tag => new MiniEl(tag),
      addEventListener() {},
      querySelectorAll: () => [],
    },
    FormData: MockFormData,
    Image: class { constructor() { this.naturalWidth = 256; this.naturalHeight = 256; } async decode() {} },
    ImageData: class { constructor(data, width, height) { this.data = data; this.width = width; this.height = height; } },
    Blob,
    File: class MockFile { constructor(parts, name, opts = {}) { this.name = name; this.type = opts.type || 'image/png'; this.size = 1024; } },
    Event: class { constructor(type) { this.type = type; } },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; Object.assign(this, init); } },
    fetch: async (url, opts = {}) => {
      if (url === '/face/restoration/status') {
        return { ok: true, json: async () => ({ available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0, automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' } }) };
      }
      if (url === '/face/restoration/inspect') {
        return { ok: true, json: async () => ({ width: 256, height: 256, source: PNG_1X1, neural_calls: 0, face_crops: [] }) };
      }
      if (url === '/face/restoration/prefilter-preview') {
        return { ok: true, json: async () => ({ detected: false, neural_calls: 0 }) };
      }
      if (url === '/face/restoration/prep-preview') {
        prepCalls.push({
          preset: opts.body.get('prep_preset'),
          strength: opts.body.get('prep_strength'),
          captureId: opts.body.get('capture_id') || '',
          cropToken: opts.body.get('crop_token') || '',
          hasFile: Boolean(opts.body.get('file')),
          tokenHeader: opts.headers?.['X-Capture-Token'] || '',
        });
        const preset = opts.body.get('prep_preset');
        return {
          ok: true,
          json: async () => ({
            neural_calls: 0,
            preset,
            preset_label: preset === 'pixelate_degrid' ? 'Pixelate + Smooth (LCD De-Grid)' : 'Auto (Recommended)',
            strength: Number(opts.body.get('prep_strength')),
            original_preview: PNG_1X1,
            prepared_preview: PNG_1X1,
            before_sharpness: 60.0,
            prepared_sharpness: preset === 'pixelate_degrid' ? 11.2 : 42.5,
            summary_text: preset === 'pixelate_degrid' ? 'Pixelate + Smooth' : 'Auto: Direct',
          }),
        };
      }
      if (url === '/face/restoration/queue/stage') {
        stageCounter += 1;
        return {
          ok: true,
          json: async () => ({
            crop_token: `tok-${stageCounter}`,
            face_label: opts.body.get('face_label') || `Face ${stageCounter}`,
            thumbnail: PNG_1X1,
            precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] },
          }),
        };
      }
      if (url === '/face/restoration/queue/enqueue') {
        if (nextEnqueueError) {
          const errPayload = nextEnqueueError;
          nextEnqueueError = null;
          return { ok: false, status: 422, json: async () => errPayload };
        }
        const body = JSON.parse(opts.body);
        enqueueBodies.push(body);
        return {
          ok: true,
          json: async () => ({
            run_id: `run-${enqueueBodies.length}`,
            status: 'done',
            active: false,
            items: [],
            total_count: body.items.length,
            completed_count: 0,
            queued_count: 0,
            error_count: 0,
          }),
        };
      }
      return { ok: false, json: async () => ({}) };
    },
    setInterval: () => 1,
    clearInterval: () => {},
    setTimeout: fn => { fn(); return 1; },
    clearTimeout: () => {},
    requestAnimationFrame: fn => { fn(); return 1; },
    cancelAnimationFrame: () => {},
    URL: { createObjectURL: () => 'blob:mock', revokeObjectURL: () => {} },
    Uint8Array, Uint8ClampedArray, Number, String, Array, Object, Boolean, Math, JSON, Set, Map, Promise, Error, Date,
  };
  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8'),
    sandbox,
    { filename: 'implementation.js' }
  );
  await new Promise(r => setTimeout(r, 0));

  // 1) Direct Video CCTV: Step 2 shows live preparation comparison preview (Auto + switched filter)!
  const vFile1 = new sandbox.File(['v1'], 'vid1.png', { type: 'image/png' });
  const vFile2 = new sandbox.File(['v2'], 'vid2.png', { type: 'image/png' });
  const okVideo = winObj.restorationInput.useVideo(
    [
      { file: vFile1, captureId: 'cap-v1', faceNumber: 1, frameIndex: 10, timestampSec: 1.5 },
      { file: vFile2, captureId: 'cap-v2', faceNumber: 2, frameIndex: 10, timestampSec: 1.5 },
    ],
    { isCurrent: () => true, token: 'tok-video-secret' }
  );
  assert.equal(okVideo, true);
  winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await new Promise(r => setTimeout(r, 0));
  assert.equal(prepCalls.length >= 1, true);
  assert.equal(prepCalls[prepCalls.length - 1].captureId, 'cap-v1');
  assert.equal(prepCalls[prepCalls.length - 1].tokenHeader, 'tok-video-secret');
  assert.equal(byId('options-prep-compare').classList.contains('hidden'), false);
  assert.match(byId('options-prep-caption').textContent, /Face 1/);

  // Switching Preparation filter in Video CCTV refreshes live preview!
  byId('step2-prep-preset').value = 'pixelate_degrid';
  await byId('step2-prep-preset').dispatchEvent({ type: 'change' });
  await new Promise(r => setTimeout(r, 0));
  assert.equal(prepCalls[prepCalls.length - 1].preset, 'pixelate_degrid');
  assert.equal(byId('options-prep-compare').classList.contains('hidden'), false);

  // Add 2 Preparation filter variants on Direct Video (2 faces x 2 filters = 4 enqueued items)!
  byId('step2-prep-preset').value = 'auto';
  await byId('step2-add-filter-variant').dispatchEvent({ type: 'click' });
  byId('step2-prep-preset').value = 'pixelate_degrid';
  byId('step2-prep-strength').value = '4.0';
  await byId('step2-add-filter-variant').dispatchEvent({ type: 'click' });
  assert.equal(byId('step2-prep-variants').children.length, 2);

  await byId('brush-form').dispatchEvent({ type: 'submit' });
  await new Promise(r => setTimeout(r, 0));
  const videoEnqueue = enqueueBodies[enqueueBodies.length - 1];
  assert.equal(videoEnqueue.items.length, 4);
  assert.equal(videoEnqueue.items[0].crop_token, videoEnqueue.items[1].crop_token);
  assert.equal(videoEnqueue.items[0].prep_preset, 'auto');
  assert.equal(videoEnqueue.items[1].prep_preset, 'pixelate_degrid');
  assert.equal(videoEnqueue.items[1].prep_strength, 4.0);

  // 2) Single Picture with 2 filters expands to 2 outputs sharing 1 crop_token!
  const pFile = new sandbox.File(['p1'], 'single.png', { type: 'image/png' });
  await winObj.restorationInput.use(pFile);
  winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await new Promise(r => setTimeout(r, 0));
  byId('step2-prep-preset').value = 'auto';
  await byId('step2-add-filter-variant').dispatchEvent({ type: 'click' });
  byId('step2-prep-preset').value = 'gaussian_blur';
  byId('step2-prep-strength').value = '2.5';
  await byId('step2-add-filter-variant').dispatchEvent({ type: 'click' });
  await byId('brush-form').dispatchEvent({ type: 'submit' });
  await new Promise(r => setTimeout(r, 0));
  const singleEnqueue = enqueueBodies[enqueueBodies.length - 1];
  assert.equal(singleEnqueue.items.length, 2);
  assert.equal(singleEnqueue.items[0].crop_token, singleEnqueue.items[1].crop_token);
  assert.deepEqual(
    singleEnqueue.items.map(it => [it.prep_preset, it.prep_strength]),
    [['auto', 3.0], ['gaussian_blur', 2.5]]
  );

  // 3) Multi-Frame Basket (Image/Video staged faces) previews via crop_token and expands 2 faces x 2 filters = 4!
  await winObj.restorationInput.stageCurrentPictureCrop();
  await winObj.restorationInput.stageCurrentPictureCrop();
  await byId('basket-continue').dispatchEvent({ type: 'click' });
  winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await new Promise(r => setTimeout(r, 0));
  assert.ok(prepCalls[prepCalls.length - 1].cropToken.startsWith('tok-'));
  assert.equal(byId('options-prep-compare').classList.contains('hidden'), false);

  await byId('step2-clear-filter-variants').dispatchEvent({ type: 'click' });
  assert.equal(byId('step2-prep-variants').children.length, 0);
  byId('step2-prep-preset').value = 'auto';
  await byId('step2-add-filter-variant').dispatchEvent({ type: 'click' });
  byId('step2-prep-preset').value = 'pixelate_degrid';
  byId('step2-prep-strength').value = '3.5';
  await byId('step2-add-filter-variant').dispatchEvent({ type: 'click' });
  await byId('brush-form').dispatchEvent({ type: 'submit' });
  await new Promise(r => setTimeout(r, 0));
  const basketEnqueue = enqueueBodies[enqueueBodies.length - 1];
  assert.equal(basketEnqueue.items.length, 4);
  assert.equal(basketEnqueue.items[0].crop_token, basketEnqueue.items[1].crop_token);
  assert.equal(basketEnqueue.items[2].crop_token, basketEnqueue.items[3].crop_token);
  assert.deepEqual(
    basketEnqueue.items.map(it => it.prep_preset),
    ['auto', 'pixelate_degrid', 'auto', 'pixelate_degrid']
  );

  // 4) Stale-backend 422 array detail (extra_forbidden on prep_preset) surfaces restart hint clearly!
  nextEnqueueError = {
    detail: [{ type: 'extra_forbidden', loc: ['body', 'items', 0, 'prep_preset'], msg: 'Extra inputs are not permitted' }],
  };
  await byId('brush-form').dispatchEvent({ type: 'submit' });
  await new Promise(r => setTimeout(r, 0));
  assert.match(byId('brush-error').textContent, /Restart the Forensic DGP app\/server/i);
});

test('L-1: queue bundle link and thumbnails reject unsafe URL schemes and non-PNG data URIs', async () => {
  class MockClassList {
    constructor() { this._set = new Set(); }
    add(...items) { items.forEach(i => this._set.add(i)); }
    remove(...items) { items.forEach(i => this._set.delete(i)); }
    toggle(item, force) {
      const on = force === undefined ? !this._set.has(item) : Boolean(force);
      if (on) this._set.add(item); else this._set.delete(item);
      return on;
    }
    contains(item) { return this._set.has(item); }
  }
  class MockNode {
    constructor(tag = 'DIV', id = '') {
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
      this.dataset = {};
      this.files = [];
      this.src = '';
      this.href = '';
    }
    setAttribute(k, v) { this.attributes.set(k, String(v)); if (k === 'src') this.src = String(v); if (k === 'href') this.href = String(v); }
    getAttribute(k) { return k === 'src' ? (this.src || null) : (k === 'href' ? (this.href || null) : (this.attributes.get(k) ?? null)); }
    hasAttribute(k) { return this.attributes.has(k) || (k === 'href' && Boolean(this.href)); }
    removeAttribute(k) { this.attributes.delete(k); if (k === 'src') this.src = ''; if (k === 'href') this.href = ''; }
    addEventListener(type, fn) { (this.listeners.get(type) || this.listeners.set(type, []).get(type)).push(fn); }
    async dispatchEvent(evt) {
      const e = { preventDefault() {}, target: this, ...evt };
      for (const fn of this.listeners.get(e.type) || []) await fn(e);
    }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = [...nodes]; }
    closest(sel) { return sel === '.work-screen' ? new MockNode('section') : null; }
    querySelector() { return null; }
    querySelectorAll() { return []; }
    getContext() {
      return {
        clearRect() {}, fillRect() {}, drawImage() {}, putImageData() {},
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
        getImageData: (_x, _y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
      };
    }
    toDataURL() { return PNG_1X1; }
  }
  const nodes = new Map();
  const byId = id => {
    if (!nodes.has(id)) {
      const el = new MockNode(id === 'brush-form' ? 'form' : 'div', id);
      if (id === 'brush-model') el.value = 'v3';
      if (id === 'brush-restoration') el.value = 'auto';
      if (id === 'brush-preparation') el.value = 'bypass';
      if (id === 'brush-include-bundle') el.checked = true;
      if (id === 'brush-match-blur') el.checked = true;
      if (id === 'brush-radius') el.value = '1';
      if (id === 'brush-size') el.value = '10';
      if (id === 'brush-plane') el.value = 'protect';
      if (id === 'brush-action') el.value = 'paint';
      nodes.set(id, el);
    }
    return nodes.get(id);
  };
  byId('brush-result-multi-bundle').setAttribute('href', 'javascript:stale()');
  const BAD_RUN_ID = 'deadbeefdeadbeefdeadbeefdeadbeef';
  let stageCounter = 0;
  const statusPayload = {
    run_id: BAD_RUN_ID,
    status: 'done',
    active_item_id: null,
    active_progress: { active: false, percent: 100, stage: 'done', label: '' },
    completed_count: 2,
    queued_count: 0,
    running_count: 0,
    error_count: 0,
    cancelled_count: 0,
    total_count: 2,
    best_item_id: 'item-1',
    bundle_url: 'javascript:alert(1)',
    items: [
      { item_id: 'item-1', order_index: 0, face_label: 'F1', status: 'done', has_result: true, thumbnail: 'javascript:alert(2)', is_best_frame: true },
      { item_id: 'item-2', order_index: 1, face_label: 'F2', status: 'done', has_result: true, thumbnail: 'data:text/html;base64,PHNjcmlwdD4=', is_best_frame: false },
    ],
  };
  let intervalCb = null;
  const fetchedUrls = [];
  const winObj = {
    location: { protocol: 'http:' },
    captureGeometry: { makeView: (w, h) => ({ x: 0, y: 0, width: w, height: h }), pointerToSource: (x, y) => ({ x, y, scale: 1 }), isValidCropRect: () => true },
    createRestorationQueue: require('../static/restoration_queue.js').createQueue,
    createLiveRestorationQueue: createLiveQueue,
    restorationQueueLimit: 12,
    addEventListener() {},
    dispatchEvent() {},
  };
  const sandbox = {
    window: winObj,
    document: {
      getElementById: byId,
      createElement: tag => new MockNode(tag),
      querySelectorAll: () => [],
      addEventListener() {},
    },
    fetch: async url => {
      fetchedUrls.push(url);
      if (url === '/face/restoration/status') {
        return {
          ok: true, status: 200,
          json: async () => ({
            available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
            automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
          }),
        };
      }
      if (url === '/face/restoration/queue/stage') {
        stageCounter += 1;
        return {
          ok: true, status: 200,
          json: async () => ({
            crop_token: `bad-tok-${stageCounter}`,
            source_type: 'video_frame',
            frame_index: stageCounter,
            timestamp_sec: stageCounter,
            face_label: `F${stageCounter}`,
            thumbnail: stageCounter === 1 ? 'javascript:alert(2)' : 'data:text/html;base64,PHNjcmlwdD4=',
            precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] },
            neural_calls: 0,
          }),
        };
      }
      if (url === '/face/restoration/queue/enqueue' || url === `/face/restoration/queue/${BAD_RUN_ID}/status`) {
        return { ok: true, status: 200, json: async () => statusPayload };
      }
      if (url.endsWith('/items/item-1') || url.endsWith('/items/item-2')) {
        const isFirst = url.endsWith('item-1');
        return {
          ok: true, status: 200,
          json: async () => ({
            item_id: isFirst ? 'item-1' : 'item-2',
            result: isFirst ? {
              original_input: PNG_1X1,
              prepared_input: PNG_1X1,
              result: PNG_1X1,
              bundle: 'data:application/zip;base64,UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA==',
              metadata: {
                selection: 'preconditioned_v34_codeformer',
                neural_forward_attempts: 1,
                neural_forward_returns: 1,
                restoration_applied: true,
                preparation_applied: false,
                seconds: 1.0,
                operating_condition: { tier: 'optimal', advisory_codes: [] },
                r1_ffhq_alignment: { route: 'aligned_5pt' },
              },
            } : {
              original_input: 'javascript:alert(3)',
              result: 'data:image/svg+xml;base64,PHN2Zz4=',
              metadata: { operating_condition: { tier: 'optimal' } },
            },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
    Image: class { constructor() { this.src = ''; } async decode() {} },
    ImageData: class { constructor(data, w, h) { this.data = data; this.width = w; this.height = h; } },
    Blob, File, FormData, Uint8Array, Uint8ClampedArray, Uint32Array, DataView, TextEncoder, atob,
    CustomEvent: class { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
    Event: class { constructor(type) { this.type = type; } },
    URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} },
    requestAnimationFrame: fn => { fn(); return 1; },
    cancelAnimationFrame() {},
    setInterval: fn => { intervalCb = fn; return 1; },
    clearInterval: () => { intervalCb = null; },
    setTimeout, clearTimeout,
  };
  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8'),
    sandbox,
    { filename: 'implementation.js' }
  );
  await new Promise(r => setImmediate(r));
  await winObj.restorationInput.stageVideoCrops(
    [{ file: new Blob(['a'], { type: 'image/png' }), captureId: 'c1', faceNumber: 1, frameIndex: 1, timestampSec: 1 }],
    { token: 'tok', isCurrent: () => true }
  );
  await winObj.restorationInput.stageVideoCrops(
    [{ file: new Blob(['b'], { type: 'image/png' }), captureId: 'c2', faceNumber: 1, frameIndex: 2, timestampSec: 2 }],
    { token: 'tok', isCurrent: () => true }
  );
  // Staged basket thumbnails must reject non-PNG schemes.
  const basketImgs = byId('staged-faces-strip').children
    .flatMap(card => card.children)
    .filter(el => el.tagName === 'IMG');
  assert.equal(basketImgs.length, 2);
  for (const img of basketImgs) assert.equal(img.src, '');

  await byId('basket-continue').dispatchEvent({ type: 'click' });
  await byId('brush-form').dispatchEvent({ type: 'submit' });
  await new Promise(r => setImmediate(r));
  if (intervalCb) await intervalCb();
  await new Promise(r => setImmediate(r));
  await new Promise(r => setImmediate(r));

  assert.ok(fetchedUrls.includes('/face/restoration/queue/enqueue'));
  assert.equal(byId('brush-result-multi-bundle').getAttribute('href'), null);
  assert.equal(byId('brush-result-multi-bundle').classList.contains('hidden'), true);
  // Open drawer and side-by-side compare to verify thumbnails and result images sanitize unsafe URLs.
  await byId('live-queue-toggle-drawer').dispatchEvent({ type: 'click' });
  const drawerImgs = byId('live-queue-drawer').children.flatMap(r => r.children).filter(c => c.tagName === 'IMG');
  assert.equal(drawerImgs.length, 0);
  await byId('result-compare-toggle').dispatchEvent({ type: 'click' });
  const sbsImgs = byId('result-side-by-side').children
    .flatMap(card => card.children)
    .flatMap(el => el.children || [])
    .flatMap(el => el.children || [])
    .filter(el => el.tagName === 'IMG');
  assert.equal(sbsImgs.length, 4);
  assert.deepEqual(sbsImgs.map(img => img.src), [PNG_1X1, PNG_1X1, '', '']);
});

function createImplementationHarness({ fetchImpl, onReload, consoleWarn, nowRef } = {}) {
  class MockClassList {
    constructor() { this._set = new Set(); }
    add(...items) { items.forEach(i => this._set.add(i)); }
    remove(...items) { items.forEach(i => this._set.delete(i)); }
    toggle(item, force) {
      const on = force === undefined ? !this._set.has(item) : Boolean(force);
      if (on) this._set.add(item); else this._set.delete(item);
      return on;
    }
    contains(item) { return this._set.has(item); }
  }
  class MockNode {
    constructor(tag = 'DIV', id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.classList = new MockClassList();
      this.attributes = new Map();
      this.listeners = new Map();
      this.children = [];
      this.textContent = '';
      this.title = '';
      this.value = '';
      this.checked = false;
      this.disabled = false;
      this.dataset = {};
      this.files = [];
      this.src = '';
      this.href = '';
      this.width = 256;
      this.height = 256;
      this.naturalWidth = 256;
      this.naturalHeight = 256;
      this._bodies = [];
    }
    setAttribute(k, v) { this.attributes.set(k, String(v)); if (k === 'src') this.src = String(v); if (k === 'href') this.href = String(v); }
    getAttribute(k) { return k === 'src' ? (this.src || null) : (k === 'href' ? (this.href || null) : (this.attributes.get(k) ?? null)); }
    hasAttribute(k) { return this.attributes.has(k) || (k === 'href' && Boolean(this.href)); }
    removeAttribute(k) { this.attributes.delete(k); if (k === 'src') this.src = ''; if (k === 'href') this.href = ''; }
    addEventListener(type, fn) { (this.listeners.get(type) || this.listeners.set(type, []).get(type)).push(fn); }
    async dispatchEvent(evt) {
      const e = { preventDefault() {}, target: this, ...evt };
      const handlers = this.listeners.get(e.type) || [];
      for (let i = 0; i < handlers.length; i += 1) await handlers[i](e);
    }
    append(...nodes) { this.children.push(...nodes); }
    add(opt) { this.children.push(opt); }
    replaceChildren(...nodes) { this.children = [...nodes]; }
    set className(val) {
      this.classList._set = new Set(String(val || '').split(/\s+/).filter(Boolean));
    }
    get className() { return [...this.classList._set].join(' '); }
    closest(sel) { return sel === '.work-screen' ? new MockNode('section') : null; }
    querySelector(sel) {
      if (typeof sel === 'string' && sel.startsWith('.')) {
        const cls = sel.slice(1);
        for (let i = 0; i < this.children.length; i += 1) {
          const child = this.children[i];
          if (child && child.classList && child.classList.contains(cls)) return child;
          const nested = child && typeof child.querySelector === 'function' ? child.querySelector(sel) : null;
          if (nested) return nested;
        }
      }
      return null;
    }
    querySelectorAll() { return []; }
    getContext() {
      return {
        clearRect() {}, fillRect() {}, drawImage() {}, putImageData() {},
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
        getImageData: (_x, _y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
      };
    }
    toDataURL() { return PNG_1X1; }
    focus() {}
  }

  const elements = new Map();
  const byId = id => {
    if (!elements.has(id)) {
      const el = new MockNode(id === 'brush-form' ? 'form' : 'div', id);
      if (id === 'brush-model') el.value = 'v3';
      if (id === 'brush-restoration') el.value = 'auto';
      if (id === 'brush-preparation') el.value = 'bypass';
      if (id === 'brush-include-bundle') el.checked = true;
      if (id === 'brush-match-blur') el.checked = true;
      if (id === 'brush-radius') el.value = '1';
      if (id === 'brush-size') el.value = '10';
      if (id === 'brush-plane') el.value = 'protect';
      if (id === 'brush-action') el.value = 'paint';
      if (id === 'live-queue-bar' || id === 'staged-faces-basket') el.classList.add('hidden');
      if (id === 'video-download-smoothed-frame') el.parentElement = new MockNode('div');
      elements.set(id, el);
    }
    return elements.get(id);
  };

  let nextTimerId = 1;
  const intervals = new Map();
  const winListeners = new Map();
  const winObj = {
    location: { protocol: 'http:', reload: () => { if (onReload) onReload(); } },
    captureGeometry: { makeView: (w, h) => ({ x: 0, y: 0, width: w, height: h }), pointerToSource: (x, y) => ({ x, y, scale: 1 }), isValidCropRect: () => true },
    createRestorationQueue: createQueue,
    createLiveRestorationQueue: createLiveQueue,
    restorationQueueLimit: 12,
    addEventListener(type, fn) { (winListeners.get(type) || winListeners.set(type, []).get(type)).push(fn); },
    dispatchEvent(evt) {
      const handlers = winListeners.get(evt.type) || [];
      for (let i = 0; i < handlers.length; i += 1) handlers[i](evt);
    },
  };

  const FakeDate = nowRef
    ? class extends Date {
        constructor(...args) { super(...(args.length ? args : [nowRef.value])); }
        static now() { return nowRef.value; }
      }
    : Date;

  const sandbox = {
    window: winObj,
    document: {
      getElementById: byId,
      createElement: tag => new MockNode(tag),
      querySelectorAll: () => [],
      addEventListener() {},
    },
    console: {
      warn: (...args) => { if (consoleWarn) consoleWarn(...args); },
      error() {},
      log() {},
    },
    Date: FakeDate,
    fetch: fetchImpl,
    Image: class { constructor() { this.src = ''; this.naturalWidth = 256; this.naturalHeight = 256; } async decode() {} },
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    ImageData: class { constructor(data, w, h) { this.data = data; this.width = w; this.height = h; } },
    Blob, File, FormData, Uint8Array, Uint8ClampedArray, Uint32Array, DataView, TextEncoder, atob,
    CustomEvent: class { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
    Event: class { constructor(type) { this.type = type; } },
    URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} },
    requestAnimationFrame: fn => { fn(); return 1; },
    cancelAnimationFrame() {},
    setInterval: (fn, delay) => {
      const id = nextTimerId++;
      intervals.set(id, { fn, delay });
      return id;
    },
    clearInterval: id => { intervals.delete(id); },
    setTimeout: (fn, ms) => {
      if (nowRef) {
        nowRef.value += ms;
        queueMicrotask(fn);
        return nextTimerId++;
      }
      return setTimeout(fn, ms);
    },
    clearTimeout,
  };

  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8'),
    sandbox,
    { filename: 'implementation.js' }
  );

  const getIntervalByDelay = delay => {
    const matches = [...intervals.values()].filter(entry => entry.delay === delay);
    return matches.length ? matches[matches.length - 1].fn : null;
  };
  const flush = async () => {
    await new Promise(r => setImmediate(r));
    await new Promise(r => setImmediate(r));
  };

  return { byId, winObj, intervals, getIntervalByDelay, flush };
}

test('implementation.js /progress polling enforces in-flight guard, ignores stale responses, applies bounded exponential backoff, surfaces lastPollError, and recovers', async () => {
  const nowRef = { value: 100000 };
  const warnings = [];
  const RUN1 = '11111111111111111111111111111111';
  const RUN2 = '22222222222222222222222222222222';
  let activeRun = RUN1;
  let run1Done = false;
  let stageSeq = 0;
  let progressCalls = 0;
  const staleDeferred = deferred();
  const progressScript = [
    () => staleDeferred.promise,
    () => Promise.reject(new Error('ECONNRESET')),
    async () => ({ ok: false, status: 500, json: async () => ({ detail: 'boom' }) }),
    async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } }),
    async () => ({ ok: true, status: 200, json: async () => ['not-an-object'] }),
    async () => ({ ok: false, status: 503, json: async () => ({ detail: 'busy' }) }),
    async () => ({ ok: true, status: 200, json: async () => ({ active: true, percent: 62, label: 'Enhancing face' }) }),
  ];

  const makeRunStatus = (runId, status) => ({
    run_id: runId,
    status,
    active_item_id: status === 'running' ? 'item-1' : null,
    active_progress: { active: status === 'running', percent: 10, stage: status, label: 'Working' },
    completed_count: status === 'done' ? 1 : 0,
    queued_count: 0,
    running_count: status === 'running' ? 1 : 0,
    error_count: 0,
    cancelled_count: 0,
    total_count: 1,
    best_item_id: status === 'done' ? 'item-1' : null,
    bundle_url: null,
    items: [{ item_id: 'item-1', order_index: 0, face_label: 'F1', status, has_result: false, is_best_frame: false }],
  });

  const h = createImplementationHarness({
    nowRef,
    consoleWarn: (...args) => warnings.push(args.join(' ')),
    fetchImpl: async url => {
      if (url === '/face/restoration/status') {
        return {
          ok: true, status: 200,
          json: async () => ({
            available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
            automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
          }),
        };
      }
      if (url === '/face/restoration/queue/stage') {
        stageSeq += 1;
        return {
          ok: true, status: 200,
          json: async () => ({
            crop_token: `tok-${stageSeq}`, source_type: 'video_frame', frame_index: stageSeq,
            timestamp_sec: stageSeq, face_label: `F${stageSeq}`, thumbnail: PNG_1X1,
            precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] }, neural_calls: 0,
          }),
        };
      }
      if (url === '/face/restoration/queue/enqueue') {
        return { ok: true, status: 200, json: async () => makeRunStatus(activeRun, 'running') };
      }
      if (url === `/face/restoration/queue/${RUN1}/status`) {
        return { ok: true, status: 200, json: async () => makeRunStatus(RUN1, run1Done ? 'done' : 'running') };
      }
      if (url === `/face/restoration/queue/${RUN2}/status`) {
        return { ok: true, status: 200, json: async () => makeRunStatus(RUN2, 'running') };
      }
      if (url === '/face/restoration/progress') {
        const idx = Math.min(progressCalls, progressScript.length - 1);
        progressCalls += 1;
        return progressScript[idx]();
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });

  await h.flush();

  // Start Run 1; first /progress call stays in flight.
  await h.winObj.restorationInput.stageVideoCrops(
    [{ file: new Blob(['a'], { type: 'image/png' }), captureId: 'c1', faceNumber: 1, frameIndex: 1, timestampSec: 1 }],
    { token: 'tok', isCurrent: () => true }
  );
  await h.byId('basket-continue').dispatchEvent({ type: 'click' });
  await h.byId('brush-form').dispatchEvent({ type: 'submit' });
  await h.flush();

  const run1ProgressCb = h.getIntervalByDelay(250);
  const run1QueueCb = h.getIntervalByDelay(350);
  assert.equal(typeof run1ProgressCb, 'function');
  assert.equal(typeof run1QueueCb, 'function');

  run1ProgressCb();
  assert.equal(progressCalls, 1);
  // Overlapping tick while Run 1's /progress request is still pending MUST NOT start a second fetch.
  nowRef.value += 250;
  run1ProgressCb();
  assert.equal(progressCalls, 1);

  // Finish Run 1 cleanly, then start Run 2 while Run 1's /progress promise is STILL unresolved.
  run1Done = true;
  await run1QueueCb();
  await h.flush();

  activeRun = RUN2;
  await h.winObj.restorationInput.stageVideoCrops(
    [{ file: new Blob(['b'], { type: 'image/png' }), captureId: 'c2', faceNumber: 1, frameIndex: 2, timestampSec: 2 }],
    { token: 'tok', isCurrent: () => true }
  );
  await h.byId('basket-continue').dispatchEvent({ type: 'click' });
  await h.byId('brush-form').dispatchEvent({ type: 'submit' });
  await h.flush();

  const run2ProgressCb = h.getIntervalByDelay(250);
  assert.equal(typeof run2ProgressCb, 'function');

  // Failure 1: network rejection -> 500ms backoff (no request at +250ms).
  run2ProgressCb();
  await h.flush();
  assert.equal(progressCalls, 2);
  nowRef.value += 250;
  run2ProgressCb();
  assert.equal(progressCalls, 2);

  // Failure 2: HTTP 500 -> 1000ms backoff, surfaces lastPollError in progress detail.
  nowRef.value += 250;
  run2ProgressCb();
  await h.flush();
  assert.equal(progressCalls, 3);
  assert.match(h.byId('restoration-progress-detail').textContent, /Retrying progress in 1\.0s.*HTTP 500/);

  // Resolve Run 1's stale /progress response -> MUST NOT reset pollFailures or revert Run 2's label.
  staleDeferred.resolve({ ok: true, status: 200, json: async () => ({ active: true, percent: 91, label: 'STALE RUN 1 LABEL' }) });
  await h.flush();
  assert.doesNotMatch(h.byId('restoration-progress-stage').textContent, /STALE RUN 1 LABEL/);
  assert.match(h.byId('restoration-progress-detail').textContent, /Retrying progress in 1\.0s.*HTTP 500/);

  // Backoff blocks premature poll at +500ms after Failure 2.
  nowRef.value += 500;
  run2ProgressCb();
  assert.equal(progressCalls, 3);

  // Failure 3: malformed 200 JSON syntax -> 2000ms backoff.
  nowRef.value += 500;
  run2ProgressCb();
  await h.flush();
  assert.equal(progressCalls, 4);
  assert.match(h.byId('restoration-progress-detail').textContent, /Retrying progress in 2\.0s.*Invalid JSON/);

  // Failure 4: non-object 200 JSON array -> 4000ms backoff.
  nowRef.value += 2000;
  run2ProgressCb();
  await h.flush();
  assert.equal(progressCalls, 5);
  assert.match(h.byId('restoration-progress-detail').textContent, /Retrying progress in 4\.0s.*Expected JSON object/);

  // Failure 5: HTTP 503 -> capped at 4000ms backoff (MUST NOT permanently stop after 5 failures!).
  nowRef.value += 4000;
  run2ProgressCb();
  await h.flush();
  assert.equal(progressCalls, 6);
  assert.match(h.byId('restoration-progress-detail').textContent, /Retrying progress in 4\.0s.*HTTP 503/);

  // Recovery: valid 200 JSON after 4000ms clears retry notice, resets backoff, and updates stage & pct.
  nowRef.value += 3000;
  run2ProgressCb();
  assert.equal(progressCalls, 6);
  nowRef.value += 1000;
  run2ProgressCb();
  await h.flush();
  assert.equal(progressCalls, 7);
  assert.equal(h.byId('restoration-progress-stage').textContent, 'Enhancing face');
  assert.doesNotMatch(h.byId('restoration-progress-detail').textContent, /Retrying progress/);
  assert.ok(h.byId('restoration-progress-bar').value >= 62);
  assert.ok(warnings.length >= 4);

  // Backoff was reset on recovery, so the very next tick (+250ms) polls immediately.
  nowRef.value += 250;
  run2ProgressCb();
  await h.flush();
  assert.equal(progressCalls, 8);
});

test('implementation.js enqueue fails closed on malformed or non-object HTTP 200 JSON without syncing empty queue state', async () => {
  const modes = ['syntax', 'array'];
  assert.equal(modes.length, 2);
  for (let i = 0; i < modes.length; i += 1) {
    const mode = modes[i];
    const h = createImplementationHarness({
      fetchImpl: async url => {
        if (url === '/face/restoration/status') {
          return {
            ok: true, status: 200,
            json: async () => ({
              available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
              automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
            }),
          };
        }
        if (url === '/face/restoration/queue/stage') {
          return {
            ok: true, status: 200,
            json: async () => ({
              crop_token: 'tok-malformed', source_type: 'video_frame', frame_index: 1,
              timestamp_sec: 1.0, face_label: 'F1', thumbnail: PNG_1X1,
              precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] }, neural_calls: 0,
            }),
          };
        }
        if (url === '/face/restoration/queue/enqueue') {
          return {
            ok: true, status: 200,
            json: async () => {
              if (mode === 'syntax') throw new SyntaxError('Unexpected end of JSON input');
              return ['invalid'];
            },
          };
        }
        return { ok: true, status: 200, json: async () => ({}) };
      },
    });
    await h.flush();
    await h.winObj.restorationInput.stageVideoCrops(
      [{ file: new Blob(['a'], { type: 'image/png' }), captureId: 'c1', faceNumber: 1, frameIndex: 1, timestampSec: 1 }],
      { token: 'tok', isCurrent: () => true }
    );
    await h.byId('basket-continue').dispatchEvent({ type: 'click' });
    await h.byId('brush-form').dispatchEvent({ type: 'submit' });
    await h.flush();

    const errPattern = mode === 'syntax' ? /Invalid JSON in \/queue\/enqueue/ : /Expected JSON object in \/queue\/enqueue/;
    assert.match(h.byId('brush-error').textContent, errPattern);
    assert.equal(h.byId('staged-faces-strip').children.length, 1);
    assert.equal(h.byId('staged-basket-count').textContent, '1');
    assert.equal(h.byId('live-queue-bar').classList.contains('hidden'), true);
    assert.equal(h.byId('live-queue-summary').textContent, '');
  }
});

test('implementation.js /app/update/check and /app/version fail closed on malformed or empty HTTP 200 JSON without false Up to date or reload', async () => {
  const nowRef = { value: 500000 };
  const warnings = [];
  let reloadCount = 0;
  let versionCalls = 0;
  let checkResponseMode = 'syntax';

  const h = createImplementationHarness({
    nowRef,
    onReload: () => { reloadCount += 1; },
    consoleWarn: (...args) => warnings.push(args.join(' ')),
    fetchImpl: async url => {
      if (url === '/face/restoration/status') {
        return {
          ok: true, status: 200,
          json: async () => ({
            available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
            automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
          }),
        };
      }
      if (url === '/app/update/check') {
        if (checkResponseMode === 'syntax') {
          return { ok: true, status: 200, json: async () => { throw new SyntaxError('Bad JSON'); } };
        }
        return { ok: true, status: 200, json: async () => ({}) };
      }
      if (url === '/app/update/install') {
        return { ok: true, status: 200, json: async () => ({ target_version: '0.3.7' }) };
      }
      if (url === '/app/version') {
        versionCalls += 1;
        if (versionCalls === 1) {
          return { ok: true, status: 200, json: async () => { throw new SyntaxError('Truncated'); } };
        }
        if (versionCalls === 2) {
          return { ok: true, status: 200, json: async () => ({}) };
        }
        return { ok: true, status: 200, json: async () => ({ version: '0.3.7' }) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  await h.flush();

  // Malformed HTTP 200 JSON on /app/update/check -> error status, NOT "Up to date".
  await h.byId('app-check-update').dispatchEvent({ type: 'click' });
  await h.flush();
  assert.equal(h.byId('app-update-status').classList.contains('is-error'), true);
  assert.match(h.byId('app-update-status').textContent, /Invalid JSON in \/app\/update\/check/);
  assert.doesNotMatch(h.byId('app-update-status').textContent, /Up to date/i);

  // Empty HTTP 200 JSON object {} on /app/update/check -> error status, NOT "Up to date".
  checkResponseMode = 'empty';
  await h.byId('app-check-update').dispatchEvent({ type: 'click' });
  await h.flush();
  assert.equal(h.byId('app-update-status').classList.contains('is-error'), true);
  assert.doesNotMatch(h.byId('app-update-status').textContent, /Up to date/i);

  // /app/update/install -> /app/version returns malformed JSON (call 1), empty {} (call 2), then valid 0.3.7 (call 3).
  await h.byId('app-install-update').dispatchEvent({ type: 'click' });
  await h.flush();
  assert.equal(versionCalls, 3);
  assert.equal(reloadCount, 1);
  assert.equal(h.byId('app-update-status').textContent, 'Up to date (0.3.7)');
  assert.ok(warnings.some(msg => msg.includes('invalid version response')));

  // When /app/version returns ONLY malformed HTTP 200 JSON until deadline, reload NEVER fires and status is NOT "Up to date".
  const nowRef2 = { value: 600000 };
  let reloadCount2 = 0;
  const h2 = createImplementationHarness({
    nowRef: nowRef2,
    onReload: () => { reloadCount2 += 1; },
    fetchImpl: async url => {
      if (url === '/face/restoration/status') {
        return {
          ok: true, status: 200,
          json: async () => ({
            available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
            automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
          }),
        };
      }
      if (url === '/app/update/install') {
        return { ok: true, status: 200, json: async () => ({ target_version: '' }) };
      }
      if (url === '/app/version') {
        return { ok: true, status: 200, json: async () => { throw new SyntaxError('HTML 200 page'); } };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  await h2.flush();
  await h2.byId('app-install-update').dispatchEvent({ type: 'click' });
  await h2.flush();
  assert.equal(reloadCount2, 0);
  assert.doesNotMatch(h2.byId('app-update-status').textContent, /Up to date/i);
  assert.match(h2.byId('app-update-prompt-text').textContent, /Restart pending/i);
});

test('implementation.js /prefilter-preview logs warning and clears stale prefilterState on malformed or non-object HTTP 200 JSON', async () => {
  const warnings = [];
  const restoreForms = [];
  let prefilterMode = 'valid';

  const makeValidRestoreResult = () => ({
    original_input: PNG_1X1,
    prepared_input: PNG_1X1,
    result: PNG_1X1,
    metadata: {
      selection: 'preconditioned_v34_codeformer',
      neural_forward_attempts: 1,
      neural_forward_returns: 1,
      restoration_applied: true,
      preparation_applied: false,
      seconds: 0.4,
      operating_condition: { tier: 'optimal', advisory_codes: [] },
    },
  });

  const h = createImplementationHarness({
    consoleWarn: (...args) => warnings.push(args.join(' ')),
    fetchImpl: async (url, opts = {}) => {
      if (url === '/face/restoration/status') {
        return {
          ok: true, status: 200,
          json: async () => ({
            available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
            automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
          }),
        };
      }
      if (url === '/face/restoration/inspect') {
        return { ok: true, status: 200, json: async () => ({ width: 256, height: 256, source: PNG_1X1, face_crops: [], neural_calls: 0 }) };
      }
      if (url === '/face/restoration/prefilter-preview') {
        if (prefilterMode === 'valid') {
          return {
            ok: true, status: 200,
            json: async () => ({
              detected: true, preview_token: 'tok-stale', filter_type: 'wedge_notch',
              filtered_preview: PNG_1X1, badge_text: 'Lines removed',
            }),
          };
        }
        if (prefilterMode === 'syntax') {
          return { ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } };
        }
        return { ok: true, status: 200, json: async () => ['bad'] };
      }
      if (url === '/face/restoration/prep-preview') {
        return {
          ok: true, status: 200,
          json: async () => ({
            prepared_preview: PNG_1X1, original_preview: PNG_1X1,
            preset: 'auto', preset_label: 'Auto', strength: 1.0, summary_text: 'Prep ready',
          }),
        };
      }
      if (url === '/face/restoration/restore') {
        restoreForms.push(opts.body);
        return { ok: true, status: 200, json: async () => makeValidRestoreResult() };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  await h.flush();
  h.byId('brush-include-bundle').checked = false;

  // 1) Prove catch clears a LIVE non-null prefilterState (no resetInput between frame 0 and frame 1).
  const okVideo = h.winObj.restorationInput.useVideo(
    [
      { file: new File(['frame0'], 'frame0.png', { type: 'image/png' }), captureId: 'cap-v0', faceNumber: 1 },
      { file: new File(['frame1'], 'frame1.png', { type: 'image/png' }), captureId: 'cap-v1', faceNumber: 2 },
    ],
    { token: 'vtok', isCurrent: () => true }
  );
  assert.equal(okVideo, true);
  prefilterMode = 'valid';
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await h.flush();
  assert.equal(h.byId('step2-prefilter-card').classList.contains('hidden'), false);

  prefilterMode = 'syntax';
  await h.byId('video-settings-gallery').children[1].dispatchEvent({ type: 'click' });
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await h.flush();
  assert.equal(h.byId('step2-prefilter-card').classList.contains('hidden'), true);
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /Step 2 prefilter check failed:.*Invalid JSON in \/prefilter-preview/);

  prefilterMode = 'valid';
  await h.byId('video-settings-gallery').children[0].dispatchEvent({ type: 'click' });
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await h.flush();
  assert.equal(h.byId('step2-prefilter-card').classList.contains('hidden'), false);

  prefilterMode = 'array';
  await h.byId('video-settings-gallery').children[1].dispatchEvent({ type: 'click' });
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await h.flush();
  assert.equal(h.byId('step2-prefilter-card').classList.contains('hidden'), true);
  assert.equal(warnings.length, 2);
  assert.match(warnings[1], /Step 2 prefilter check failed:.*Expected JSON object in \/prefilter-preview/);

  // 2) Picture flow: valid tok-stale -> switch image with malformed & non-object JSON -> /restore omits prefilter_token.
  prefilterMode = 'valid';
  h.byId('brush-file').files = [new File(['img1'], 'img1.png', { type: 'image/png' })];
  await h.byId('brush-file').dispatchEvent({ type: 'change' });
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await h.flush();
  assert.equal(h.byId('step2-prefilter-card').classList.contains('hidden'), false);

  prefilterMode = 'syntax';
  h.byId('brush-file').files = [new File(['img22'], 'img2.png', { type: 'image/png' })];
  await h.byId('brush-file').dispatchEvent({ type: 'change' });
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await h.flush();
  assert.equal(h.byId('step2-prefilter-card').classList.contains('hidden'), true);
  assert.equal(warnings.length, 3);
  assert.match(warnings[2], /Step 2 prefilter check failed:.*Invalid JSON in \/prefilter-preview/);
  await h.byId('brush-form').dispatchEvent({ type: 'submit' });
  await h.flush();
  assert.equal(restoreForms.length, 1);
  assert.equal(restoreForms[0].get('prefilter_token'), null);

  prefilterMode = 'array';
  h.byId('brush-file').files = [new File(['img333'], 'img3.png', { type: 'image/png' })];
  await h.byId('brush-file').dispatchEvent({ type: 'change' });
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await h.flush();
  assert.equal(h.byId('step2-prefilter-card').classList.contains('hidden'), true);
  assert.equal(warnings.length, 4);
  assert.match(warnings[3], /Step 2 prefilter check failed:.*Expected JSON object in \/prefilter-preview/);
  await h.byId('brush-form').dispatchEvent({ type: 'submit' });
  await h.flush();
  assert.equal(restoreForms.length, 2);
  assert.equal(restoreForms[1].get('prefilter_token'), null);
});

test('implementation.js /prep-preview logs warning, clears stale preview, and shows unavailable summary on HTTP error or bad JSON', async () => {
  const warnings = [];
  let prepMode = 'valid';

  const h = createImplementationHarness({
    consoleWarn: (...args) => warnings.push(args.join(' ')),
    fetchImpl: async url => {
      if (url === '/face/restoration/status') {
        return {
          ok: true, status: 200,
          json: async () => ({
            available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
            automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
          }),
        };
      }
      if (url === '/face/restoration/inspect') {
        return { ok: true, status: 200, json: async () => ({ width: 256, height: 256, source: PNG_1X1, face_crops: [], neural_calls: 0 }) };
      }
      if (url === '/face/restoration/prefilter-preview') {
        return { ok: true, status: 200, json: async () => ({ detected: false }) };
      }
      if (url === '/face/restoration/prep-preview') {
        if (prepMode === 'valid') {
          return {
            ok: true, status: 200,
            json: async () => ({
              prepared_preview: PNG_1X1, original_preview: PNG_1X1,
              preset: 'auto', preset_label: 'Auto', strength: 1.0, summary_text: 'Preview ready',
            }),
          };
        }
        if (prepMode === 'http500') {
          return { ok: false, status: 500, json: async () => ({ detail: 'boom' }) };
        }
        if (prepMode === 'syntax') {
          return { ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected end of JSON'); } };
        }
        return { ok: true, status: 200, json: async () => ['bad'] };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  await h.flush();

  h.byId('brush-file').files = [new File(['prep-img'], 'prep.png', { type: 'image/png' })];
  await h.byId('brush-file').dispatchEvent({ type: 'change' });
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'options' } });
  await h.flush();
  assert.equal(h.byId('options-prep-compare').classList.contains('hidden'), false);
  assert.match(h.byId('step2-prep-summary').textContent, /Preview ready/);

  // Malformed JSON -> clears preview, warns, shows unavailable message (not stuck on Updating…).
  prepMode = 'syntax';
  h.byId('step2-prep-preset').value = 'denoise';
  await h.byId('step2-prep-preset').dispatchEvent({ type: 'change' });
  await h.flush();
  assert.equal(h.byId('options-prep-compare').classList.contains('hidden'), true);
  assert.equal(h.byId('step2-prep-summary').classList.contains('hidden'), false);
  assert.equal(h.byId('step2-prep-summary').textContent, 'Prepared preview unavailable.');
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /Step 2 prepared preview failed:.*Invalid JSON in \/prep-preview/);

  // Restore valid preview, then trigger non-object JSON ['bad'].
  prepMode = 'valid';
  h.byId('step2-prep-preset').value = 'auto';
  await h.byId('step2-prep-preset').dispatchEvent({ type: 'change' });
  await h.flush();
  assert.equal(h.byId('options-prep-compare').classList.contains('hidden'), false);

  prepMode = 'array';
  h.byId('step2-prep-preset').value = 'denoise';
  await h.byId('step2-prep-preset').dispatchEvent({ type: 'change' });
  await h.flush();
  assert.equal(h.byId('options-prep-compare').classList.contains('hidden'), true);
  assert.equal(h.byId('step2-prep-summary').classList.contains('hidden'), false);
  assert.equal(h.byId('step2-prep-summary').textContent, 'Prepared preview unavailable.');
  assert.equal(warnings.length, 2);
  assert.match(warnings[1], /Step 2 prepared preview failed:.*Expected JSON object in \/prep-preview/);

  // Restore valid preview, then trigger non-OK HTTP 500.
  prepMode = 'valid';
  h.byId('step2-prep-preset').value = 'auto';
  await h.byId('step2-prep-preset').dispatchEvent({ type: 'change' });
  await h.flush();
  assert.equal(h.byId('options-prep-compare').classList.contains('hidden'), false);

  prepMode = 'http500';
  h.byId('step2-prep-preset').value = 'denoise';
  await h.byId('step2-prep-preset').dispatchEvent({ type: 'change' });
  await h.flush();
  assert.equal(h.byId('options-prep-compare').classList.contains('hidden'), true);
  assert.equal(h.byId('step2-prep-summary').classList.contains('hidden'), false);
  assert.equal(h.byId('step2-prep-summary').textContent, 'Prepared preview unavailable.');
});

test('implementation.js pollLiveQueueOnce deduplicates warnings on repeated malformed status JSON and resets on recovery', async () => {
  const warnings = [];
  const RUN_ID = '33333333333333333333333333333333';
  const makeStatus = (percent, label) => ({
    run_id: RUN_ID,
    status: 'running',
    active_item_id: 'item-1',
    active_progress: { active: true, percent, stage: 'inference', label },
    completed_count: 0,
    queued_count: 0,
    running_count: 1,
    error_count: 0,
    cancelled_count: 0,
    total_count: 1,
    best_item_id: null,
    bundle_url: null,
    items: [{ item_id: 'item-1', order_index: 0, face_label: label, status: 'running', has_result: false, is_best_frame: false }],
  });

  const statusScript = [
    async () => ({ ok: true, status: 200, json: async () => makeStatus(20, 'Initial frame') }),
    async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } }),
    async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } }),
    async () => ({ ok: true, status: 200, json: async () => ['bad'] }),
    async () => ({ ok: true, status: 200, json: async () => makeStatus(75, 'Recovered frame') }),
    async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } }),
  ];
  let statusCalls = 0;

  const h = createImplementationHarness({
    consoleWarn: (...args) => warnings.push(args.join(' ')),
    fetchImpl: async url => {
      if (url === '/face/restoration/status') {
        return {
          ok: true, status: 200,
          json: async () => ({
            available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0,
            automatic_preparation: false, controller: { selection: 'preconditioned_v34_codeformer' },
          }),
        };
      }
      if (url === '/face/restoration/queue/stage') {
        return {
          ok: true, status: 200,
          json: async () => ({
            crop_token: 'tok-poll', source_type: 'video_frame', frame_index: 1,
            timestamp_sec: 1.0, face_label: 'Initial frame', thumbnail: PNG_1X1,
            precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] }, neural_calls: 0,
          }),
        };
      }
      if (url === '/face/restoration/queue/enqueue') {
        return { ok: true, status: 200, json: async () => makeStatus(10, 'Initial frame') };
      }
      if (url === `/face/restoration/queue/${RUN_ID}/status`) {
        const idx = Math.min(statusCalls, statusScript.length - 1);
        statusCalls += 1;
        return statusScript[idx]();
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  await h.flush();
  h.winObj.dispatchEvent({ type: 'workbench:screen', detail: { screen: 'run' } });

  await h.winObj.restorationInput.stageVideoCrops(
    [{ file: new Blob(['a'], { type: 'image/png' }), captureId: 'c1', faceNumber: 1, frameIndex: 1, timestampSec: 1 }],
    { token: 'tok', isCurrent: () => true }
  );
  await h.byId('basket-continue').dispatchEvent({ type: 'click' });
  await h.byId('brush-form').dispatchEvent({ type: 'submit' });
  await h.flush();

  const pollCb = h.getIntervalByDelay(350);
  assert.equal(typeof pollCb, 'function');
  assert.equal(statusCalls, 1);
  assert.match(h.byId('live-queue-summary').textContent, /Restoring 1 of 1/);

  // Two consecutive polls with identical malformed JSON -> console.warn fires ONCE.
  await pollCb();
  await h.flush();
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /Live queue status poll failed:.*Invalid JSON in queue status/);
  await pollCb();
  await h.flush();
  assert.equal(warnings.length, 1);
  assert.equal(h.byId('live-queue-bar').classList.contains('hidden'), false);
  assert.match(h.byId('live-queue-summary').textContent, /Restoring 1 of 1/);

  // Distinct non-object JSON error -> console.warn fires for the new error message.
  await pollCb();
  await h.flush();
  assert.equal(warnings.length, 2);
  assert.match(warnings[1], /Live queue status poll failed:.*Expected JSON object in queue status/);

  // Valid snapshot recovers queue UI cleanly and resets deduplication.
  await pollCb();
  await h.flush();
  assert.equal(h.byId('live-queue-bar').classList.contains('hidden'), false);
  assert.match(h.byId('restoration-progress-stage').textContent, /Recovered frame/);
  assert.ok(h.byId('restoration-progress-bar').value >= 75);

  // Repeating the original malformed JSON error now warns again because recovery reset dedup state.
  await pollCb();
  await h.flush();
  assert.equal(warnings.length, 3);
  assert.match(warnings[2], /Live queue status poll failed:.*Invalid JSON in queue status/);
});

test('Step 2 strength slider stays visible/enabled on all 12 filter presets with dynamic hint, and soft-review badge renders in basket & gallery', async () => {
  class MiniClassList {
    constructor() { this._set = new Set(); }
    add(...xs) { xs.forEach(x => this._set.add(x)); }
    remove(...xs) { xs.forEach(x => this._set.delete(x)); }
    contains(x) { return this._set.has(x); }
    toggle(x, force) {
      const next = force === undefined ? !this._set.has(x) : Boolean(force);
      if (next) this._set.add(x); else this._set.delete(x);
      return next;
    }
  }
  class MiniEl {
    constructor(tag, id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.classList = new MiniClassList();
      this.className = '';
      this.children = [];
      this.attributes = new Map();
      this.listeners = new Map();
      this.dataset = {};
      this.textContent = '';
      this.title = '';
      this.value = '';
      this.disabled = false;
      this.checked = false;
    }
    append(...xs) { this.children.push(...xs); }
    replaceChildren(...xs) { this.children = [...xs]; }
    setAttribute(k, v) { this.attributes.set(k, String(v)); }
    getAttribute(k) { return this.attributes.get(k) ?? null; }
    removeAttribute(k) { this.attributes.delete(k); }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    async dispatchEvent(evt) {
      for (const fn of this.listeners.get(evt.type) || []) await fn(evt);
    }
    querySelector() { return null; }
    querySelectorAll() { return []; }
    closest() { return null; }
    getContext() { return { clearRect() {}, drawImage() {}, getImageData: () => ({ data: new Uint8ClampedArray(256 * 256 * 4) }), putImageData() {} }; }
  }
  const elements = new Map();
  const byId = id => {
    if (!elements.has(id)) {
      const el = new MiniEl(id === 'step2-prep-preset' || id === 'brush-restoration' ? 'select' : 'div', id);
      if (id === 'brush-restoration') el.value = 'auto';
      if (id === 'brush-preparation') el.value = 'bypass';
      if (id === 'step2-prep-preset') el.value = 'auto';
      if (id === 'step2-prep-strength') el.value = '3.0';
      if (id === 'step2-prep-strength-row') el.classList.add('hidden');
      elements.set(id, el);
    }
    return elements.get(id);
  };
  const winListeners = new Map();
  const winObj = {
    captureGeometry: require('../static/capture_geometry.js'),
    createLiveRestorationQueue: require('../static/restoration_queue.js').createLiveQueue,
    addEventListener(t, fn) {
      if (!winListeners.has(t)) winListeners.set(t, []);
      winListeners.get(t).push(fn);
    },
    dispatchEvent(evt) {
      for (const fn of winListeners.get(evt.type) || []) fn(evt);
    },
    location: {},
  };
  const PNG_1X1 = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  const sandbox = {
    window: winObj,
    document: {
      getElementById: byId,
      createElement: tag => new MiniEl(tag),
      querySelector: () => null,
      querySelectorAll: () => [],
    },
    Image: class { constructor() { this.src = ''; this.naturalWidth = 256; this.naturalHeight = 256; } async decode() {} },
    ImageData: class { constructor(d, w, h) { this.data = d; this.width = w; this.height = h; } },
    Blob: class { constructor(p, o) { this.parts = p; this.type = o?.type || ''; this.size = 10; } },
    File: class { constructor(p, n, o) { this.parts = p; this.name = n; this.type = o?.type || ''; this.size = 10; } },
    FormData: class { constructor() { this._m = new Map(); } append(k, v) { this._m.set(k, v); } get(k) { return this._m.get(k); } },
    Event: class { constructor(t) { this.type = t; } },
    CustomEvent: class { constructor(t, i = {}) { this.type = t; this.detail = i.detail; } },
    URL: { createObjectURL: () => PNG_1X1, revokeObjectURL() {} },
    fetch: async (url) => {
      if (url.endsWith('/status')) return { ok: true, json: async () => ({ available: true, maximum_restore_forwards: 1, maximum_off_forwards: 0, controller: { selection: 'preconditioned_v34_codeformer' } }) };
      if (url.endsWith('/stage-batch')) {
        return {
          ok: true,
          json: async () => ({
            staged: [
              {
                item_id: 'soft-1', crop_token: 'tok-1', face_label: 'cctv_low.png', thumbnail: PNG_1X1,
                needs_crop_review: true, detection_score: 0.42,
                precheck_pill: { label: 'Review crop', tone: 'advisory', reasons: ['Low-confidence face detection'] },
              },
              {
                item_id: 'soft-2', crop_token: 'tok-2', face_label: 'cctv_warn.png', thumbnail: PNG_1X1,
                needs_crop_review: true, detection_score: 0.51,
                precheck_pill: { label: 'Warning', tone: 'warning', reasons: ['Blur'] },
              },
              {
                item_id: 'ok-1', crop_token: 'tok-3', face_label: 'clear.png', thumbnail: PNG_1X1,
                needs_crop_review: false, detection_score: 0.95,
                precheck_pill: { label: 'Optimal', tone: 'optimal', reasons: [] },
              },
            ],
            errors: [],
          }),
        };
      }
      return { ok: true, json: async () => ({}) };
    },
    setTimeout, clearTimeout, setInterval, clearInterval, console,
    Uint8Array, Uint8ClampedArray, Number, String, Array, Object, Math, JSON, Promise, Set, Map,
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'static', 'implementation.js'), 'utf8'), sandbox, { filename: 'implementation.js' });
  await new Promise(r => setTimeout(r, 0));

  const presets = [
    'pixelate_degrid', 'gaussian_blur', 'mosaic_pixelation', 'lcd_moire_scanlines',
    'macroblock_deblocking', 'noise_denoise', 'motion_blur', 'edge_deringing',
    'gradient_debanding', 'tangent_antialiasing', 'chroma_debleeding', 'low_light_haze_glare',
  ];
  assert.equal(presets.length, 12);
  for (const preset of presets) {
    byId('step2-prep-preset').value = preset;
    await byId('step2-prep-preset').dispatchEvent({ type: 'change' });
    assert.equal(byId('step2-prep-strength-row').classList.contains('hidden'), false, `${preset} must show strength row`);
    assert.equal(byId('step2-prep-strength').disabled, false, `${preset} must enable strength input`);
  }
  for (const hiddenPreset of ['auto', 'none']) {
    byId('step2-prep-preset').value = hiddenPreset;
    await byId('step2-prep-preset').dispatchEvent({ type: 'change' });
    assert.equal(byId('step2-prep-strength-row').classList.contains('hidden'), true, `${hiddenPreset} must hide strength row`);
    assert.equal(byId('step2-prep-strength').disabled, true, `${hiddenPreset} must disable strength input`);
  }
  byId('step2-prep-preset').value = 'gaussian_blur';
  byId('step2-prep-strength').value = '1.5';
  await byId('step2-prep-strength').dispatchEvent({ type: 'input' });
  assert.equal(byId('step2-prep-strength-hint').textContent, 'Lighter than calibrated default');
  byId('step2-prep-strength').value = '3.0';
  await byId('step2-prep-strength').dispatchEvent({ type: 'input' });
  assert.equal(byId('step2-prep-strength-hint').textContent, 'Calibrated default (3.0)');
  byId('step2-prep-strength').value = '4.5';
  await byId('step2-prep-strength').dispatchEvent({ type: 'input' });
  assert.equal(byId('step2-prep-strength-hint').textContent, 'Stronger conditioning');

  // Batch stage soft-review badges appear in Step 1 basket AND Step 2 gallery with score tooltip.
  byId('picture-batch-files').files = [new sandbox.File(['a'], 'cctv_low.png', { type: 'image/png' })];
  await byId('picture-batch-files').dispatchEvent({ type: 'change' });
  await new Promise(r => setTimeout(r, 0));

  const basketCards = byId('staged-faces-strip').children;
  assert.equal(basketCards.length, 3);
  const b0Badges = basketCards[0].children.filter(c => String(c.className).includes('staged-review-badge'));
  const b1Badges = basketCards[1].children.filter(c => String(c.className).includes('staged-review-badge'));
  const b2Badges = basketCards[2].children.filter(c => String(c.className).includes('staged-review-badge'));
  assert.equal(b0Badges.length, 1, 'optimal->Review crop entry must carry .staged-review-badge without duplicating text');
  assert.equal(b0Badges[0].textContent, 'Review crop');
  assert.match(b0Badges[0].title, /0\.42/);
  assert.equal(b1Badges.length, 1, 'warning+needs_crop_review must append distinct .staged-review-badge');
  assert.equal(b1Badges[0].textContent, 'Review crop');
  assert.match(b1Badges[0].title, /0\.51/);
  assert.equal(b2Badges.length, 0, 'confident Optimal entry must not show .staged-review-badge');

  await byId('basket-continue').dispatchEvent({ type: 'click' });
  const galleryCards = byId('video-settings-gallery').children;
  assert.equal(galleryCards.length, 3);
  const g0Badges = galleryCards[0].children.filter(c => String(c.className).includes('staged-review-badge'));
  const g1Badges = galleryCards[1].children.filter(c => String(c.className).includes('staged-review-badge'));
  const g2Badges = galleryCards[2].children.filter(c => String(c.className).includes('staged-review-badge'));
  assert.equal(g0Badges.length, 1);
  assert.match(g0Badges[0].title, /0\.42/);
  assert.equal(g1Badges.length, 1);
  assert.match(g1Badges[0].title, /0\.51/);
  assert.equal(g2Badges.length, 0);
});
