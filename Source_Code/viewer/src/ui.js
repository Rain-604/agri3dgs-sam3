import { buildColorbarGradient } from './shaders.js';

/**
 * Wires DOM controls, keyboard shortcuts, drag-and-drop, inspector state,
 * HUD telemetry, and file downloads to the ViewerEngine instance.
 */
export function initUI(engine) {
  const el = {
    uploadBtn: document.getElementById('upload-btn'),
    emptyOpenBtn: document.getElementById('empty-open-btn'),
    fileInput: document.getElementById('file-input'),
    flipBtn: document.getElementById('flip-btn'),
    resetBtn: document.getElementById('reset-btn'),
    exportPlyBtn: document.getElementById('export-ply-btn'),
    screenshotBtn: document.getElementById('screenshot-btn'),
    inspectorToggleBtn: document.getElementById('inspector-toggle-btn'),
    inspector: document.getElementById('inspector'),
    toolbar: document.getElementById('toolbar'),
    hud: document.getElementById('hud'),
    emptyState: document.getElementById('empty-state'),
    dropOverlay: document.getElementById('drop-overlay'),
    toast: document.getElementById('toast'),
    status: document.getElementById('status'),
    fpsReadout: document.getElementById('fps-readout'),
    colorbar: document.getElementById('colorbar'),
    legendMin: document.getElementById('legend-min'),
    legendMax: document.getElementById('legend-max'),
    probeReadout: document.getElementById('probe-readout'),
    confSlider: document.getElementById('conf-slider'),
    confVal: document.getElementById('conf-val'),
    depthRange: document.getElementById('depth-range'),
    depthRangeVal: document.getElementById('depth-range-val'),
    colormapSelect: document.getElementById('colormap-select'),
    viewOptions: document.getElementById('view-options'),
    dotSize: document.getElementById('dot-size'),
    dotSizeVal: document.getElementById('dot-size-val'),
    dotDensity: document.getElementById('dot-density'),
    dotDensityVal: document.getElementById('dot-density-val'),
    dotMode: document.getElementById('dot-mode'),
    autoRangeWrap: document.getElementById('auto-range-wrap'),
    autoRange: document.getElementById('auto-range'),
    sideBySide: document.getElementById('side-by-side'),
    splitDivider: document.getElementById('split-divider'),
    panelLabelLeft: document.getElementById('panel-label-left'),
    panelLabelRight: document.getElementById('panel-label-right'),
    syncCrosshair: document.getElementById('sync-crosshair'),
    modeButtons: document.querySelectorAll('[data-mode]'),
  };

  let toastTimer = null;
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.add('visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.remove('visible'), 2600);
  }

  function updateLegend(nearDepth = engine.nearDepthRef, depthSpan = engine.depthSpan) {
    if (engine.viewMode === 'conf') {
      el.legendMin.textContent = 'Low Conf (0.00)';
      el.legendMax.textContent = 'High Conf (1.00)';
    } else {
      el.legendMin.textContent = `Near (${nearDepth.toFixed(2)} m)`;
      el.legendMax.textContent = `Far (${(nearDepth + depthSpan).toFixed(2)} m)`;
    }
    el.depthRange.value = Math.min(15, Math.max(0.1, depthSpan));
    el.depthRangeVal.textContent = `${depthSpan.toFixed(2)} m`;

    const isMetric = engine.viewMode === 'depth' || engine.viewMode === 'conf';
    el.viewOptions.hidden = !isMetric;
    el.autoRangeWrap.style.display = engine.viewMode === 'depth' || engine.viewMode === 'pip' ? 'flex' : 'none';
    el.panelLabelLeft.textContent = engine.viewMode === 'conf' ? 'Confidence Map (σ)' : 'Depth Map';
  }

  function updateColorbar() {
    el.colorbar.style.background = buildColorbarGradient(engine.colormapIndex);
  }

  function setMode(mode) {
    el.modeButtons.forEach((btn) => btn.classList.toggle('active', btn.dataset.mode === mode));
    engine.setViewMode(mode);
    updateLegend();
  }

  function triggerOpenFile() {
    el.fileInput.click();
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportFilteredPly() {
    const res = engine.exportFilteredPly();
    if (!res) {
      showToast('Load a binary .ply scene first to export');
      return;
    }
    downloadBlob(new Blob([res.bytes], { type: 'application/octet-stream' }), res.fileName);
    showToast(`Exported ${res.selected.toLocaleString()} / ${res.total.toLocaleString()} splats`);
  }

  function captureScreenshot() {
    const dataUrl = engine.captureScreenshotDataUrl();
    const a = document.createElement('a');
    a.href = dataUrl;
    const stem = (engine.currentFileName || 'agri3dgs').replace(/\.[^.]+$/, '');
    a.download = `${stem}_${engine.viewMode}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    showToast('Saved viewport PNG screenshot');
  }

  let hudHidden = false;
  function toggleHudVisibility() {
    hudHidden = !hudHidden;
    el.toolbar.classList.toggle('hud-hidden', hudHidden);
    el.inspector.classList.toggle('hud-hidden', hudHidden);
    el.hud.classList.toggle('hud-hidden', hudHidden);
    showToast(hudHidden ? 'HUD hidden (press H to restore)' : 'HUD visible');
  }

  function toggleInspector() {
    const collapsed = el.inspector.classList.toggle('collapsed');
    el.inspectorToggleBtn.classList.toggle('active', !collapsed);
    el.inspectorToggleBtn.setAttribute('aria-expanded', String(!collapsed));
  }

  // Wire button events
  el.uploadBtn.addEventListener('click', triggerOpenFile);
  el.emptyOpenBtn.addEventListener('click', triggerOpenFile);
  el.fileInput.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (file) {
      el.emptyState.classList.add('hidden');
      await engine.loadFromBuffer(await file.arrayBuffer(), file.name);
    }
    el.fileInput.value = '';
  });

  el.modeButtons.forEach((btn) => {
    btn.addEventListener('click', () => setMode(btn.dataset.mode));
  });

  el.flipBtn.addEventListener('click', () => {
    const flipped = engine.toggleFlip();
    el.flipBtn.classList.toggle('active', flipped);
    showToast(flipped ? 'Scene flipped 180°' : 'Scene orientation restored');
  });

  el.resetBtn.addEventListener('click', () => {
    engine.frameSplat();
    showToast('Camera reset');
  });

  el.exportPlyBtn.addEventListener('click', exportFilteredPly);
  el.screenshotBtn.addEventListener('click', captureScreenshot);
  el.inspectorToggleBtn.addEventListener('click', toggleInspector);

  // Sliders & checkboxes
  let filterTimer = null;
  el.confSlider.addEventListener('input', () => {
    const val = parseFloat(el.confSlider.value);
    el.confVal.textContent = val.toFixed(2);
    engine.setMinConfidence(val);
    clearTimeout(filterTimer);
    filterTimer = setTimeout(() => {
      engine.rebuildSparkMeshFromCache().catch((err) => console.error(err));
    }, 120);
  });

  el.depthRange.addEventListener('input', () => {
    const val = parseFloat(el.depthRange.value);
    el.autoRange.checked = false;
    engine.setDepthSpan(val);
  });

  el.colormapSelect.addEventListener('change', () => {
    engine.setColormap(parseInt(el.colormapSelect.value, 10));
    updateColorbar();
  });

  el.dotSize.addEventListener('input', () => {
    const val = parseFloat(el.dotSize.value);
    el.dotSizeVal.textContent = `${val.toFixed(1)}px`;
    engine.setDotSize(val);
  });

  el.dotDensity.addEventListener('input', () => {
    const val = parseInt(el.dotDensity.value, 10);
    el.dotDensityVal.textContent = `${val}%`;
    engine.setDotDensity(val);
  });

  el.dotMode.addEventListener('change', () => engine.setUseDots(el.dotMode.checked));
  el.autoRange.addEventListener('change', () => engine.setAutoRange(el.autoRange.checked));
  el.sideBySide.addEventListener('change', () => engine.setSideBySide(el.sideBySide.checked));

  // Drag-and-drop
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragDepth++;
    el.dropOverlay.classList.add('active');
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) el.dropOverlay.classList.remove('active');
  });
  window.addEventListener('drop', async (e) => {
    e.preventDefault();
    dragDepth = 0;
    el.dropOverlay.classList.remove('active');
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      el.emptyState.classList.add('hidden');
      await engine.loadFromBuffer(await file.arrayBuffer(), file.name);
    }
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement || e.target instanceof HTMLTextAreaElement) {
      return;
    }
    const key = e.key.toLowerCase();
    if (key === '1') setMode('rgb');
    else if (key === '2') setMode('depth');
    else if (key === '3') setMode('conf');
    else if (key === '4') setMode('pip');
    else if (key === 'f') el.flipBtn.click();
    else if (key === 'r') el.resetBtn.click();
    else if (key === 'i') toggleInspector();
    else if (key === 'h') toggleHudVisibility();
    else if (key === 'p') captureScreenshot();
    else if (key === 's') {
      el.sideBySide.checked = !el.sideBySide.checked;
      engine.setSideBySide(el.sideBySide.checked);
    } else if (key === 'd') {
      el.dotMode.checked = !el.dotMode.checked;
      engine.setUseDots(el.dotMode.checked);
    }
  });

  updateColorbar();
  updateLegend();

  // Callbacks exposed to ViewerEngine
  return {
    onStatus(text) {
      el.status.textContent = text;
      el.status.title = text;
    },
    onError(msg) {
      el.status.textContent = msg;
      showToast(msg);
    },
    onSceneLoaded(hasPly) {
      el.emptyState.classList.add('hidden');
      el.exportPlyBtn.disabled = !hasPly;
    },
    onDotDensityInit(density) {
      el.dotDensity.value = density;
      el.dotDensityVal.textContent = `${density}%`;
    },
    onRangeUpdate(nearDepth, depthSpan) {
      updateLegend(nearDepth, depthSpan);
    },
    onFps(fps) {
      el.fpsReadout.textContent = `${fps} FPS`;
    },
    onProbe(data) {
      if (data.valid) {
        const tag = data.confidence > engine.minConfidence ? 'Object' : 'Uncertain';
        el.probeReadout.textContent = `Depth: ${data.depth.toFixed(3)} m  |  Confidence (σ): ${data.confidence.toFixed(3)} [${tag}]`;
      } else {
        el.probeReadout.textContent = 'Background (no splat under cursor)';
      }
    },
    onLayoutChange(splitActive, viewW) {
      el.splitDivider.style.display = splitActive ? 'block' : 'none';
      el.splitDivider.style.left = `${viewW}px`;
      el.panelLabelLeft.style.display = splitActive ? 'block' : 'none';
      el.panelLabelRight.style.display = splitActive ? 'block' : 'none';
      el.panelLabelRight.style.left = `${viewW + 16}px`;
    },
    onSyncCrosshair(visible, x, y) {
      if (!visible) {
        el.syncCrosshair.style.display = 'none';
        return;
      }
      el.syncCrosshair.style.display = 'block';
      el.syncCrosshair.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
    },
  };
}
