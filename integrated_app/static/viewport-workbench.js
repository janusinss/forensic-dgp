(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const screens = [...document.querySelectorAll('.work-screen')];
  const form = byId('brush-form');
  const brushFeedback = byId('brush-feedback');
  const completionFeedback = byId('completion-feedback');
  let current = 'inspect', pendingPreview = false, pendingEstimate = false;
  const stageTitles = {
    inspect: '', options: 'Restoration settings',
    'brush-paint': 'Protect and blur', 'brush-preview': 'Review preparation',
    run: 'Restore the picture', result: 'Review restoration',
    'completion-paint': 'Select the removal area',
    'completion-tools': 'Removal tools', 'completion-confirm': 'Confirm removal',
    'completion-result': 'Review removal'
  };
  function updateTabTitle() {
    const screen = screens.find(item => item.dataset.screen === current);
    const loading = screen?.classList.contains('is-loading');
    const stage = loading && current === 'run' ? 'Restoring…'
      : loading && current === 'completion-confirm' ? 'Generating…' : stageTitles[current];
    document.title = stage ? `Forensic DGP · ${stage}` : 'Forensic DGP';
  }
  const titleObserver = new MutationObserver(updateTabTitle);
  screens.filter(screen => ['run', 'completion-confirm'].includes(screen.dataset.screen))
    .forEach(screen => titleObserver.observe(screen, { attributes: true, attributeFilter: ['class'] }));

  // This guide describes the current screen; it does not change the workflow.
  const journey = [
    { label: 'Picture', names: ['inspect'] },
    { label: 'Settings', names: ['options', 'brush-paint', 'brush-preview'] },
    { label: 'Restore', names: ['run'] },
    { label: 'Review', names: ['result'] },
    { label: 'Removal', names: ['completion-paint', 'completion-tools', 'completion-confirm', 'completion-result'], optional: true }
  ];
  screens.forEach(screen => {
    const controls = screen.querySelector('.intake-progress') || screen.querySelector('.work-controls');
    const currentStep = journey.findIndex(step => step.names.includes(screen.dataset.screen));
    if (!controls || currentStep < 0) return;
    const progress = document.createElement('nav');
    progress.className = 'journey-progress';
    progress.setAttribute('aria-label', 'Workflow progress');
    const list = document.createElement('ol');
    journey.forEach((step, index) => {
      const item = document.createElement('li');
      item.className = index === currentStep ? 'is-current' : index < currentStep ? 'is-complete' : 'is-upcoming';
      if (index === currentStep) item.setAttribute('aria-current', 'step');
      if (index < currentStep && (index === 0 || index === 1)) {
        item.dataset.nav = step.names[0];
        item.setAttribute('data-nav', step.names[0]);
        item.setAttribute('role', 'button');
        item.tabIndex = 0;
        item.classList.add('is-navigable');
      }
      const marker = document.createElement('span');
      marker.className = 'journey-marker';
      marker.setAttribute('aria-hidden', 'true');
      const label = document.createElement('span');
      label.className = 'journey-label';
      label.textContent = step.label;
      if (step.optional) {
        const optional = document.createElement('span');
        optional.className = 'journey-optional';
        optional.textContent = 'Optional';
        label.append(' ', optional);
      }
      item.append(marker, label);
      list.append(item);
    });
    progress.append(list);
    controls.prepend(progress);
  });

  // Native radios provide keyboard-accessible button choices while the existing
  // controls remain the source of truth for the restoration/completion logic.
  document.querySelectorAll('.choice-input').forEach(input => {
    const select = byId(input.dataset.select);
    input.addEventListener('change', () => {
      if (!input.checked || select.value === input.value) return;
      select.value = input.value;
      select.dispatchEvent(new Event('change', { bubbles: true }));
    });
    select.addEventListener('change', () => { input.checked = select.value === input.value; });
  });

  // Batch fitting into one frame: measure every affected panel before writing
  // sizes, so load, navigation and resize events do not repeatedly force layout.
  const previews = ['options-preview', 'restoration-idle', 'completion-confirm-preview'].map(byId);
  const previewByVisual = new Map(previews.map(image => [image.closest('.work-visual'), image]));
  const pendingFits = new Set();
  let fitFrame = 0;
  function queueFit(visual) {
    if (!visual) return;
    pendingFits.add(visual);
    if (!fitFrame) fitFrame = requestAnimationFrame(flushFits);
  }
  function flushFits() {
    fitFrame = 0;
    const sizes = [];
    pendingFits.forEach(visual => {
      if (!visual.getClientRects().length) return;
      const image = previewByVisual.get(visual);
      const canvas = visual.querySelector('canvas:not(.ambient-shader):not(.feature-callout-canvas)');
      const element = image && !image.classList.contains('hidden') ? image : canvas;
      const width = element === image ? image.naturalWidth : canvas?.width;
      const height = element === image ? image.naturalHeight : canvas?.height;
      if (!element || !width || !height) return;
      const styles = getComputedStyle(visual);
      const caption = visual.querySelector('.visual-caption');
      const gap = parseFloat(styles.rowGap) || 0;
      const availableWidth = Math.max(0, visual.clientWidth - parseFloat(styles.paddingLeft) - parseFloat(styles.paddingRight));
      const availableHeight = Math.max(0, visual.clientHeight - parseFloat(styles.paddingTop) - parseFloat(styles.paddingBottom) - (caption?.offsetHeight || 0) - (caption || canvas ? gap : 0));
      const scale = Math.min(availableWidth / width, availableHeight / height, 600 / width, 600 / height);
      if (scale > 0) sizes.push({ element, width: width * scale, height: height * scale });
    });
    pendingFits.clear();
    sizes.forEach(({ element, width, height }) => {
      // CSSOM normalizes fractional pixel strings, so compare their numeric
      // values rather than rewriting an unchanged size after serialization.
      const previousWidth = parseFloat(element.style.width), previousHeight = parseFloat(element.style.height);
      if (!Number.isFinite(previousWidth) || Math.abs(previousWidth - width) > .001) element.style.width = width + 'px';
      if (!Number.isFinite(previousHeight) || Math.abs(previousHeight - height) > .001) element.style.height = height + 'px';
    });
  }
  const fitObserver = new ResizeObserver(entries => entries.forEach(entry => queueFit(entry.target)));
  const previewObserver = new MutationObserver(entries => entries.forEach(entry => queueFit(entry.target.closest('.work-visual'))));
  new Set([...previewByVisual.keys(), ...document.querySelectorAll('.editor-visual')]).forEach(visual => fitObserver.observe(visual));
  previews.forEach(image => {
    image.addEventListener('load', () => queueFit(image.closest('.work-visual')));
    previewObserver.observe(image, { attributes: true, attributeFilter: ['class'] });
  });
  // One permanent handler also covers revisits interrupted before the reveal ends.
  screens.forEach(screen => {
    const visual = screen.querySelector('.work-visual');
    visual?.addEventListener('animationend', event => {
      if (event.target === visual && event.animationName === 'result-reveal') screen.classList.remove('result-enter');
    });
  });
  function syncProgress() {
    const progress = byId('brush-progress');
    const redundant = progress.textContent.startsWith('Check the face before continuing.') ||
      (current === 'inspect' && (
        progress.textContent.startsWith('Ready. Check your picture before continuing.') ||
        progress.textContent === 'Check your picture before continuing.'
      ));
    progress.classList.toggle('quiet-status', redundant);
  }
  new MutationObserver(syncProgress).observe(byId('brush-progress'), {childList: true, characterData: true, subtree: true});
  function showNotice(message) {
    const notice = byId('workbench-notice');
    notice.textContent = message;
    notice.classList.toggle('hidden', !message);
  }
  byId('brush-file').addEventListener('change', () => showNotice(''));
  function setPreviewSource(image, source) {
    const previous = image.getAttribute('src');
    if (source) {
      if (previous !== source) image.setAttribute('src', source);
    } else if (previous !== null) image.removeAttribute('src');
  }
  function show(name, focus = true, revealResult = false) {
    const screen = screens.find(item => item.dataset.screen === name);
    if (!screen || screen.closest('.hidden')) return false;
    if (name === 'options' && !window.restorationInput.video && !window.restorationInput.basketBatchActive) {
      const original = byId('upload-preview').getAttribute('src');
      setPreviewSource(byId('options-preview'), original);
    }
    if (name === 'run' && !window.restorationInput.video && !window.restorationInput.basketBatchActive) {
      const manual = byId('brush-preparation').value === 'manual' && byId('brush-restoration').value === 'on';
      const prepActive = byId('brush-restoration').value === 'auto'
        && byId('options-prep-compare') && !byId('options-prep-compare').classList.contains('hidden')
        && Boolean(byId('options-prep-prepared')?.getAttribute('src'));
      const prefilterActive = byId('brush-restoration').value === 'auto'
        && byId('options-prefilter-compare') && !byId('options-prefilter-compare').classList.contains('hidden')
        && byId('step2-apply-periodic-filter')?.checked
        && Boolean(byId('options-prefilter-filtered')?.getAttribute('src'));
      const image = byId(manual ? 'brush-derived' : prepActive ? 'options-prep-prepared' : prefilterActive ? 'options-prefilter-filtered' : 'upload-preview');
      const source = image.getAttribute('src');
      setPreviewSource(byId('restoration-idle'), source);
      byId('restoration-idle').alt = manual
        ? 'Reviewed prepared input before restoration'
        : prepActive
          ? 'Prepared input preview before restoration'
          : prefilterActive
            ? 'Filtered preview (lines removed) before restoration'
            : 'Original input before restoration';
    }
    if (name === 'completion-confirm') {
      const editor = byId('completion-editor');
      let source = '';
      if (editor && typeof editor.toDataURL === 'function' && editor.width > 0 && editor.height > 0) {
        try { source = editor.toDataURL('image/png'); } catch { source = ''; }
      }
      if (!source) source = byId('brush-result-output').getAttribute('src');
      setPreviewSource(byId('completion-confirm-preview'), source);
    }
    if (name === 'options' && current === 'result') byId('brush-progress').textContent = 'Choose restoration and preparation.';
    if (name === 'inspect' && current !== 'inspect') byId('brush-progress').textContent = 'Check your picture before continuing.';
    window.dispatchEvent(new CustomEvent('workbench:screen', {detail:{screen:name}}));
    current = name;
    updateTabTitle();
    syncProgress();
    screens.forEach(item => { item.classList.remove('result-enter'); item.classList.toggle('is-active', item === screen); });
    if (revealResult) screen.classList.add('result-enter');
    const slot = screen.querySelector('.feedback-slot');
    if (slot && form.contains(screen)) slot.append(brushFeedback);
    if (slot && (name === 'result' || byId('completion-stage').contains(screen))) slot.append(completionFeedback);
    showNotice('');
    screen.querySelectorAll('.work-visual').forEach(queueFit);
    if (focus) {
      const heading = screen.querySelector('h1');
      if (heading) { heading.tabIndex = -1; heading.focus({ preventScroll: true }); }
    }
    return true;
  }
  function go(name) {
    if (window.restorationInput.video || window.restorationInput.basketBatchActive) {
      if (name === 'inspect') {
        if (window.restorationInput.basketBatchActive && typeof window.restorationInput.exitBasketBatch === 'function') {
          window.restorationInput.exitBasketBatch();
        } else if (window.restorationInput.video && !window.restorationInput.liveQueueActive) {
          window.restorationInput.clearVideoBatch();
        }
      }
      if (name === 'options') return show('options');
      if (name === 'options-next') return show('run');
      if (name === 'run-back') return show('options');
    }
    const hasSingleUpload = !byId('upload-preview').classList.contains('hidden');
    if (name === 'options') {
      if (!hasSingleUpload && !window.restorationInput.hasBasketItems) {
        if (window.restorationInput.hasQueueRun) return show('inspect');
        return showNotice('Choose a picture before continuing.');
      }
    }
    if (name === 'options-next') {
      name = byId('brush-preparation').value === 'manual' && byId('brush-restoration').value === 'on' ? 'brush-paint' : 'run';
    }
    if (name === 'run-back') {
      if (!hasSingleUpload && !window.restorationInput.hasBasketItems && window.restorationInput.hasQueueRun) {
        return show('inspect');
      }
      name = byId('brush-preparation').value === 'manual' && byId('brush-restoration').value === 'on' ? 'brush-preview' : 'options';
    }
    if (name === 'run' && byId('brush-preparation').value === 'manual' && byId('brush-restoration').value === 'on') {
      if (current !== 'brush-preview' || !window.restorationInput.confirmPreparation()) return showNotice('Review the marked areas before continuing.');
    }
    show(name);
  }
  document.addEventListener('click', event => {
    const nav = event.target?.closest?.('[data-nav]');
    if (nav) {
      if (nav.disabled) return;
      if (nav.closest?.('.journey-progress') && window.restorationInput?.busy) return;
      go(nav.dataset.nav);
      return;
    }
    const opener = event.target?.closest?.('[data-dialog]');
    if (opener) { byId(opener.dataset.dialog).showModal(); return; }
    const closer = event.target?.closest?.('[data-close-dialog]');
    if (closer) { closer.closest('dialog').close(); return; }
    const zoom = event.target?.closest?.('[data-zoom]');
    if (zoom) {
      const image = byId(zoom.dataset.zoom);
      if (!image.getAttribute('src')) return;
      const view = byId('image-dialog-view');
      view.src = image.src; view.alt = image.alt;
      byId('image-dialog-title').textContent = image.alt;
      byId('image-dialog').showModal();
    }
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const nav = event.target?.closest?.('.journey-progress [data-nav]');
    if (!nav) return;
    event.preventDefault?.();
    if (window.restorationInput?.busy) return;
    go(nav.dataset.nav);
  });
  form.addEventListener('submit', event => {
    if (current !== 'run') { event.preventDefault(); event.stopImmediatePropagation(); }
  }, true);
  byId('brush-preview').addEventListener('click', () => { pendingPreview = true; });
  window.addEventListener('completion:prepared', () => {
    pendingEstimate = false;
    show('completion-paint');
  });
  window.addEventListener('completion:generating', () => {
    pendingEstimate = true;
    show('completion-confirm');
  });
  window.addEventListener('completion:failed', () => {
    pendingEstimate = false;
    show('result');
  });
  byId('completion-generate').addEventListener('click', () => { pendingEstimate = true; });
  const observe = (id, ready) => new MutationObserver(() => {
    if (!byId(id).classList.contains('hidden')) ready();
  }).observe(byId(id), { attributes: true, attributeFilter: ['class'] });
  observe('brush-preview-section', () => { if (pendingPreview) { pendingPreview = false; show('brush-preview'); } });
  observe('completion-result-section', () => { if (pendingEstimate) { pendingEstimate = false; show('completion-result', true, true); } });
  window.addEventListener('restoration:completed', () => show('result', current !== 'result', current !== 'result'));
  window.addEventListener('video:settings', () => show('options'));
  window.addEventListener('queue:open-inspect', () => show('inspect'));
  window.addEventListener('queue:open-options', () => show('options'));
  window.addEventListener('queue:open-run', () => show('run'));
  window.addEventListener('queue:open-result', () => show('result', current !== 'result', current !== 'result'));
  show('inspect', false);
})();
