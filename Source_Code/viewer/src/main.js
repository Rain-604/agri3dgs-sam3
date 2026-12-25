import './style.css';
import { ViewerEngine } from './viewerEngine.js';
import { initUI } from './ui.js';

const stageEl = document.getElementById('viewport-stage');
const mirrorCanvas = document.getElementById('mirror-canvas');

let uiCallbacks = {};
const engine = new ViewerEngine({
  stageEl,
  mirrorCanvas,
  callbacks: {
    onStatus: (t) => uiCallbacks.onStatus?.(t),
    onError: (m) => uiCallbacks.onError?.(m),
    onSceneLoaded: (hasPly) => uiCallbacks.onSceneLoaded?.(hasPly),
    onDotDensityInit: (d) => uiCallbacks.onDotDensityInit?.(d),
    onRangeUpdate: (n, s) => uiCallbacks.onRangeUpdate?.(n, s),
    onFps: (fps) => uiCallbacks.onFps?.(fps),
    onProbe: (data) => uiCallbacks.onProbe?.(data),
    onLayoutChange: (split, w, mode) => uiCallbacks.onLayoutChange?.(split, w, mode),
    onSyncCrosshair: (v, x, y) => uiCallbacks.onSyncCrosshair?.(v, x, y),
  },
});

uiCallbacks = initUI(engine);

// Optional default scene placed in public/scene.ply
fetch('./scene.ply')
  .then(async (res) => {
    const isHtml = res.headers.get('content-type')?.includes('text/html');
    if (!res.ok || isHtml) return;
    const buffer = await res.arrayBuffer();
    if (engine.buildId === 0) {
      await engine.loadFromBuffer(buffer, 'scene.ply');
    }
  })
  .catch(() => {});
