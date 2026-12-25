import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';
import {
  parsePlyBuffer,
  buildFilteredPlyBytes,
  buildPrunedPlyBytes,
} from './plyParser.js';
import {
  createSplatAccumMaterial,
  createPointsMaterial,
  createPostMaterial,
} from './shaders.js';

/**
 * Encapsulates Three.js + Spark 2.x rendering, WBOIT depth/confidence passes,
 * dual-panel side-by-side layout, throttled GPU pixel probing, and screenshot/PLY export.
 */
export class ViewerEngine {
  constructor({ stageEl, mirrorCanvas, callbacks }) {
    this.stageEl = stageEl;
    this.mirrorCanvas = mirrorCanvas;
    this.mirrorCtx = mirrorCanvas.getContext('2d');
    this.cb = callbacks;

    // Public viewer state
    this.viewMode = 'rgb'; // 'rgb' | 'depth' | 'conf' | 'pip'
    this.minConfidence = 0.50;
    this.depthSpan = 4.0;
    this.nearDepthRef = 0.5;
    this.colormapIndex = 0;
    this.dotSize = 2.0;
    this.useDots = true;
    this.autoRange = true;
    this.sideBySide = true;
    this.isFlipped = false;

    // Internal runtime state
    this.splitActive = false;
    this.viewW = window.innerWidth;
    this.viewH = window.innerHeight;
    this.currentSplat = null;
    this.gpuSplatMesh = null;
    this.depthPoints = null;
    this.parsedPlyCache = null;
    this.currentFileName = '';
    this.buildId = 0;
    this.needsFraming = false;

    // Throttling / telemetry
    this.lastRangeUpdate = 0;
    this.lastProbeTime = 0;
    this.fpsFrames = 0;
    this.fpsLastSample = performance.now();
    this.pointer = { active: false, px: -1, py: -1, panel: 'left', clientX: 0, clientY: 0 };

    this._initRenderer();
    this._initScenes();
    this._bindStageInteraction();
    this.layout();
    this._startLoop();
  }

  _initRenderer() {
    this.camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.05, 1000);
    this.camera.position.set(0, 1, 3);

    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.autoClear = false;
    this.renderer.domElement.id = 'webgl-canvas';
    this.stageEl.prepend(this.renderer.domElement);

    // Bind OrbitControls to the full stage so dragging/zooming works on BOTH panels in side-by-side mode
    this.controls = new OrbitControls(this.camera, this.stageEl);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    // Prefer Float32 render target when supported to avoid fp16 (65504) additive overflow on dense scenes
    const gl = this.renderer.getContext();
    const supportsFloatRT = this.renderer.capabilities.isWebGL2 && Boolean(gl.getExtension('EXT_color_buffer_float'));
    this.useFloatTarget = supportsFloatRT;

    const dpr = this.renderer.getPixelRatio();
    this.accumTarget = new THREE.WebGLRenderTarget(
      Math.max(1, Math.floor(window.innerWidth * dpr)),
      Math.max(1, Math.floor(window.innerHeight * dpr)),
      {
        type: supportsFloatRT ? THREE.FloatType : THREE.HalfFloatType,
        format: THREE.RGBAFormat,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        depthBuffer: false,
      }
    );
    this.pixelBuf = supportsFloatRT ? new Float32Array(4) : new Uint16Array(4);
  }

  _initScenes() {
    const dpr = this.renderer.getPixelRatio();

    // Scene 1: Spark RGB Gaussian Splatting
    this.scene = new THREE.Scene();
    this.spark = new SparkRenderer({ renderer: this.renderer });
    this.scene.add(this.spark);
    this.splatGroup = new THREE.Group();
    this.scene.add(this.splatGroup);

    // Scene 2: Offscreen WBOIT Depth & Confidence accumulation
    this.gpuScene = new THREE.Scene();
    this.gpuGroup = new THREE.Group();
    this.gpuScene.add(this.gpuGroup);
    this.splatAccumMaterial = createSplatAccumMaterial(
      window.innerWidth * dpr,
      window.innerHeight * dpr,
      this.minConfidence,
      this.nearDepthRef,
      this.depthSpan
    );

    // Scene 3: Sparse anti-aliased dots overlay
    this.pointsScene = new THREE.Scene();
    this.pointsGroup = new THREE.Group();
    this.pointsScene.add(this.pointsGroup);
    this.pointsMaterial = createPointsMaterial(
      this.minConfidence,
      this.dotSize * dpr,
      this.nearDepthRef,
      this.depthSpan
    );

    // Scene 4: Fullscreen colormap post-pass
    this.postScene = new THREE.Scene();
    this.postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.postMaterial = createPostMaterial(this.accumTarget.texture, this.nearDepthRef, this.depthSpan);
    this.postScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.postMaterial));
  }

  _bindStageInteraction() {
    this.stageEl.addEventListener('pointermove', (e) => {
      const rect = this.stageEl.getBoundingClientRect();
      const localX = e.clientX - rect.left;
      const localY = e.clientY - rect.top;
      const pr = this.renderer.getPixelRatio();

      let mappedX = localX;
      let panel = 'left';
      if (this.splitActive && localX >= this.viewW) {
        mappedX = localX - this.viewW;
        panel = 'right';
      }

      this.pointer.active = true;
      this.pointer.panel = panel;
      this.pointer.clientX = localX;
      this.pointer.clientY = localY;
      this.pointer.px = Math.floor(mappedX * pr);
      this.pointer.py = Math.floor((this.viewH - localY) * pr);

      if (this.splitActive) {
        const mirrorX = panel === 'left' ? localX + this.viewW : localX - this.viewW;
        this.cb.onSyncCrosshair?.(true, mirrorX, localY);
      } else {
        this.cb.onSyncCrosshair?.(false, 0, 0);
      }
    });

    this.stageEl.addEventListener('pointerleave', () => {
      this.pointer.active = false;
      this.cb.onSyncCrosshair?.(false, 0, 0);
    });

    window.addEventListener('resize', () => this.layout());
  }

  layout() {
    const pr = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(pr);
    this.viewW = this.splitActive ? Math.floor(window.innerWidth / 2) : window.innerWidth;
    this.viewH = window.innerHeight;

    this.camera.aspect = this.viewW / Math.max(1, this.viewH);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(this.viewW, this.viewH);

    const targetW = Math.max(1, Math.floor(this.viewW * pr));
    const targetH = Math.max(1, Math.floor(this.viewH * pr));
    this.accumTarget.setSize(targetW, targetH);
    this.splatAccumMaterial.uniforms.uViewport.value.set(targetW, targetH);
    this.pointsMaterial.uniforms.uPointSize.value = this.dotSize * pr;

    this.mirrorCanvas.style.display = this.splitActive ? 'block' : 'none';
    if (this.splitActive) {
      this.mirrorCanvas.width = this.renderer.domElement.width;
      this.mirrorCanvas.height = this.renderer.domElement.height;
      Object.assign(this.mirrorCanvas.style, {
        left: `${this.viewW}px`,
        width: `${window.innerWidth - this.viewW}px`,
        height: `${this.viewH}px`,
      });
    }

    this.cb.onLayoutChange?.(this.splitActive, this.viewW, this.viewMode);
  }

  // --- Scene construction helpers ---
  _buildGpuSplatMesh(parsed) {
    const geom = new THREE.InstancedBufferGeometry();
    const quadVerts = new Float32Array([-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0]);
    geom.setAttribute('position', new THREE.BufferAttribute(quadVerts, 3));
    geom.setIndex([0, 1, 2, 2, 1, 3]);

    geom.setAttribute('aCenter', new THREE.InstancedBufferAttribute(parsed.positions, 3));
    geom.setAttribute('aScale', new THREE.InstancedBufferAttribute(parsed.scales, 3));
    geom.setAttribute('aQuat', new THREE.InstancedBufferAttribute(parsed.quats, 4));
    geom.setAttribute('aAlphaConf', new THREE.InstancedBufferAttribute(parsed.alphaConf, 2));
    geom.instanceCount = parsed.vertexCount;

    const mesh = new THREE.Mesh(geom, this.splatAccumMaterial);
    mesh.frustumCulled = false;
    return mesh;
  }

  _buildDepthPoints(parsed) {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(parsed.positions, 3));
    geom.setAttribute('aAlphaConf', new THREE.BufferAttribute(parsed.alphaConf, 2));

    // Golden-ratio quasirandom rank in [0, 1) ensures uniform spatial thinning at any density
    const rank = new Float32Array(parsed.vertexCount);
    for (let i = 0; i < rank.length; i++) rank[i] = (i * 0.6180339887498949) % 1;
    geom.setAttribute('aRank', new THREE.BufferAttribute(rank, 1));

    const points = new THREE.Points(geom, this.pointsMaterial);
    points.frustumCulled = false;
    return points;
  }

  _disposeCurrentSplat() {
    if (!this.currentSplat) return;
    this.splatGroup.remove(this.currentSplat);
    if (typeof this.currentSplat.dispose === 'function') this.currentSplat.dispose();
    this.currentSplat = null;
  }

  _disposeAnalysisMeshes() {
    if (this.gpuSplatMesh) {
      this.gpuGroup.remove(this.gpuSplatMesh);
      this.gpuSplatMesh.geometry.dispose();
      this.gpuSplatMesh = null;
    }
    if (this.depthPoints) {
      this.pointsGroup.remove(this.depthPoints);
      this.depthPoints.geometry.dispose();
      this.depthPoints = null;
    }
  }

  async _showSplat(options, statusText) {
    const id = ++this.buildId;
    const splat = new SplatMesh(options);
    await splat.initialized;
    if (id !== this.buildId) {
      if (typeof splat.dispose === 'function') splat.dispose();
      return;
    }

    this._disposeCurrentSplat();
    this.splatGroup.add(splat);
    this.currentSplat = splat;
    this.cb.onStatus?.(statusText);
    this.cb.onSceneLoaded?.(Boolean(this.parsedPlyCache));

    if (this.needsFraming) {
      this.needsFraming = false;
      this.frameSplat();
    }
  }

  async rebuildSparkMeshFromCache() {
    if (!this.parsedPlyCache) return;
    const { bytes, selected } = buildFilteredPlyBytes(this.parsedPlyCache, this.minConfidence);
    const total = this.parsedPlyCache.vertexCount;
    const pct = ((100 * selected) / total).toFixed(1);
    const srcTag = this.parsedPlyCache.hasExplicitConf ? 'PLY σ' : 'est. σ';

    await this._showSplat(
      { fileBytes: bytes },
      `${this.currentFileName} · ${selected.toLocaleString()}/${total.toLocaleString()} splats (${pct}%, ${srcTag})`
    );
  }

  async loadFromBuffer(buffer, fileName) {
    this.cb.onStatus?.(`Parsing ${fileName}...`);
    this.currentFileName = fileName;
    this.needsFraming = true;
    this.buildId++;

    try {
      this._disposeCurrentSplat();
      this._disposeAnalysisMeshes();
      this.parsedPlyCache = null;

      const parsed = parsePlyBuffer(buffer);
      this.parsedPlyCache = parsed;

      if (parsed) {
        this.gpuSplatMesh = this._buildGpuSplatMesh(parsed);
        this.gpuGroup.add(this.gpuSplatMesh);

        this.depthPoints = this._buildDepthPoints(parsed);
        this.pointsGroup.add(this.depthPoints);

        // Cap initial sparse dot count at ~150k so RGB splats remain clearly visible between dots
        const density = Math.max(1, Math.min(100, Math.round((100 * 150000) / parsed.vertexCount)));
        this.setDotDensity(density);
        this.cb.onDotDensityInit?.(density);

        await this.rebuildSparkMeshFromCache();
      } else {
        await this._showSplat({ fileBytes: new Uint8Array(buffer), fileName }, `${fileName} (RGB only)`);
      }
    } catch (err) {
      console.error(err);
      if (this.currentFileName === fileName) {
        this.cb.onError?.(`Failed to load ${fileName}`);
      }
    }
  }

  frameSplat() {
    if (!this.currentSplat || typeof this.currentSplat.getBoundingBox !== 'function') return;
    this.splatGroup.updateMatrixWorld(true);
    const box = this.currentSplat.getBoundingBox().applyMatrix4(this.currentSplat.matrixWorld);
    if (box.isEmpty()) return;

    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z) || 2;

    this.controls.target.copy(center);
    this.camera.position.set(center.x, center.y + maxDim * 0.25, center.z + maxDim * 1.4);
    this.nearDepthRef = Math.max(0.05, maxDim * 0.4);
    this.depthSpan = Math.max(0.5, Math.round(maxDim * 2.0 * 2) / 2);
    this.controls.update();
    this.cb.onRangeUpdate?.(this.nearDepthRef, this.depthSpan);
  }

  // --- Controls & parameter setters ---
  setViewMode(mode) {
    this.viewMode = mode;
    this.cb.onRangeUpdate?.(this.nearDepthRef, this.depthSpan);
  }

  setMinConfidence(value) {
    this.minConfidence = value;
    this.splatAccumMaterial.uniforms.uMinConf.value = value;
    this.pointsMaterial.uniforms.uMinConf.value = value;
  }

  setDepthSpan(span) {
    this.autoRange = false;
    this.depthSpan = span;
    this.cb.onRangeUpdate?.(this.nearDepthRef, this.depthSpan);
  }

  setColormap(index) {
    this.colormapIndex = index;
    this.pointsMaterial.uniforms.uColormap.value = index;
    this.postMaterial.uniforms.uColormap.value = index;
  }

  setDotSize(px) {
    this.dotSize = px;
    this.pointsMaterial.uniforms.uPointSize.value = px * this.renderer.getPixelRatio();
  }

  setDotDensity(pct) {
    this.pointsMaterial.uniforms.uKeep.value = pct / 100;
  }

  setUseDots(enabled) {
    this.useDots = enabled;
  }

  setAutoRange(enabled) {
    this.autoRange = enabled;
  }

  setSideBySide(enabled) {
    this.sideBySide = enabled;
  }

  toggleFlip() {
    this.isFlipped = !this.isFlipped;
    const rotX = this.isFlipped ? Math.PI : 0;
    this.splatGroup.rotation.x = rotX;
    this.gpuGroup.rotation.x = rotX;
    this.pointsGroup.rotation.x = rotX;
    this.frameSplat();
    return this.isFlipped;
  }

  exportFilteredPly() {
    if (!this.parsedPlyCache) return null;
    const { bytes, selected } = buildPrunedPlyBytes(this.parsedPlyCache, this.minConfidence);
    const stem = this.currentFileName.replace(/\.ply$/i, '') || 'scene';
    const outName = `${stem}_conf_${this.minConfidence.toFixed(2)}.ply`;
    return { bytes, selected, total: this.parsedPlyCache.vertexCount, fileName: outName };
  }

  captureScreenshotDataUrl() {
    this._renderFrame(true);
    const leftCanvas = this.renderer.domElement;
    if (!this.splitActive) {
      return leftCanvas.toDataURL('image/png');
    }
    const composite = document.createElement('canvas');
    composite.width = leftCanvas.width + this.mirrorCanvas.width;
    composite.height = leftCanvas.height;
    const ctx = composite.getContext('2d');
    ctx.drawImage(leftCanvas, 0, 0);
    ctx.drawImage(this.mirrorCanvas, leftCanvas.width, 0);
    return composite.toDataURL('image/png');
  }

  // --- Auto depth range (2nd-98th percentile of visible points) ---
  _updateAutoRange() {
    if (!this.depthPoints || !this.parsedPlyCache) return;
    this.pointsGroup.updateMatrixWorld(true);
    this.camera.updateMatrixWorld();
    const mv = new THREE.Matrix4().multiplyMatrices(this.camera.matrixWorldInverse, this.depthPoints.matrixWorld).elements;
    const proj = this.camera.projectionMatrix.elements;

    const { positions, alphaConf } = this.parsedPlyCache;
    const count = alphaConf.length / 2;
    const step = Math.max(1, Math.floor(count / 20000));
    const depths = [];

    for (let i = 0; i < count; i += step) {
      if (alphaConf[i * 2 + 1] <= this.minConfidence || alphaConf[i * 2] < 0.1) continue;
      const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
      const depth = -(mv[2] * x + mv[6] * y + mv[10] * z + mv[14]);
      if (!(depth > 0.05)) continue;
      const ndcX = (proj[0] * (mv[0] * x + mv[4] * y + mv[8] * z + mv[12])) / depth;
      const ndcY = (proj[5] * (mv[1] * x + mv[5] * y + mv[9] * z + mv[13])) / depth;
      if (Math.abs(ndcX) <= 1 && Math.abs(ndcY) <= 1) depths.push(depth);
    }

    if (depths.length < 10) return;
    depths.sort((a, b) => a - b);
    this.nearDepthRef = depths[Math.floor(depths.length * 0.02)];
    this.depthSpan = Math.max(0.05, depths[Math.floor(depths.length * 0.98)] - this.nearDepthRef);
    this.cb.onRangeUpdate?.(this.nearDepthRef, this.depthSpan);
  }

  _readProbe(now) {
    if (!this.pointer.active || now - this.lastProbeTime < 65) return;
    const { px, py } = this.pointer;
    if (px < 0 || px >= this.accumTarget.width || py < 0 || py >= this.accumTarget.height) return;

    this.lastProbeTime = now;
    this.renderer.readRenderTargetPixels(this.accumTarget, px, py, 1, 1, this.pixelBuf);

    const sumR = this.useFloatTarget ? this.pixelBuf[0] : THREE.DataUtils.fromHalfFloat(this.pixelBuf[0]);
    const sumG = this.useFloatTarget ? this.pixelBuf[1] : THREE.DataUtils.fromHalfFloat(this.pixelBuf[1]);
    const sumW = this.useFloatTarget ? this.pixelBuf[2] : THREE.DataUtils.fromHalfFloat(this.pixelBuf[2]);

    if (Number.isFinite(sumW) && sumW > 0.02) {
      const depth = sumR / sumW;
      const conf = Math.min(1, Math.max(0, sumG / sumW));
      if (Number.isFinite(depth) && Number.isFinite(conf)) {
        this.cb.onProbe?.({ valid: true, depth, confidence: conf });
        return;
      }
    }
    this.cb.onProbe?.({ valid: false });
  }

  _renderFrame(skipProbe = false) {
    const now = performance.now();
    this.controls.update();

    const isMetricView = this.viewMode === 'depth' || this.viewMode === 'conf';
    const wantSplit = isMetricView && this.sideBySide && Boolean(this.depthPoints || this.gpuSplatMesh);
    if (wantSplit !== this.splitActive) {
      this.splitActive = wantSplit;
      this.layout();
    }

    const w = this.viewW;
    const h = this.viewH;

    if (this.autoRange && this.depthPoints && (this.viewMode === 'depth' || this.viewMode === 'pip') && now - this.lastRangeUpdate > 200) {
      this.lastRangeUpdate = now;
      this._updateAutoRange();
    }

    // Pass 1: Offscreen expected depth & confidence accumulation
    const wantProbe = !skipProbe && this.pointer.active && now - this.lastProbeTime >= 65;
    const needGpuMap = Boolean(this.gpuSplatMesh) && (this.viewMode !== 'rgb' || wantProbe);
    if (needGpuMap) {
      this.splatAccumMaterial.uniforms.uNearDepth.value = this.nearDepthRef;
      this.splatAccumMaterial.uniforms.uDepthSpan.value = this.depthSpan;

      this.renderer.setRenderTarget(this.accumTarget);
      this.renderer.setClearColor(0x000000, 0);
      this.renderer.clear();
      this.renderer.render(this.gpuScene, this.camera);
      this.renderer.setRenderTarget(null);

      if (!skipProbe) this._readProbe(now);
    }

    // Pass 2: Main viewport
    this.renderer.setViewport(0, 0, w, h);
    this.renderer.setScissorTest(false);
    this.renderer.setClearColor(0x0d0f12, 1);
    this.renderer.clear();

    if (isMetricView) {
      if (this.useDots && this.depthPoints) {
        this.renderer.render(this.scene, this.camera);
        if (this.splitActive) this.mirrorCtx.drawImage(this.renderer.domElement, 0, 0);
        this.pointsMaterial.uniforms.uMode.value = this.viewMode === 'conf' ? 1 : 0;
        this.pointsMaterial.uniforms.uNearDepth.value = this.nearDepthRef;
        this.pointsMaterial.uniforms.uDepthSpan.value = this.depthSpan;
        this.renderer.clearDepth();
        this.renderer.render(this.pointsScene, this.camera);
      } else if (this.gpuSplatMesh) {
        if (this.splitActive) {
          this.renderer.render(this.scene, this.camera);
          this.mirrorCtx.drawImage(this.renderer.domElement, 0, 0);
          this.renderer.clear();
        }
        this.postMaterial.uniforms.uChannel.value = this.viewMode === 'conf' ? 1 : 0;
        this.postMaterial.uniforms.uNearDepth.value = this.nearDepthRef;
        this.postMaterial.uniforms.uDepthSpan.value = this.depthSpan;
        this.renderer.render(this.postScene, this.postCamera);
      }
    } else {
      this.renderer.render(this.scene, this.camera);
    }

    // Optional Picture-in-Picture depth inset
    if (this.viewMode === 'pip' && this.gpuSplatMesh) {
      const pipW = Math.min(320, Math.floor(w * 0.28));
      const pipH = Math.max(1, Math.floor(pipW * (h / Math.max(1, w))));
      this.renderer.setScissorTest(true);
      this.renderer.setScissor(w - pipW - 16, 16, pipW, pipH);
      this.renderer.setViewport(w - pipW - 16, 16, pipW, pipH);
      this.postMaterial.uniforms.uChannel.value = 0;
      this.postMaterial.uniforms.uNearDepth.value = this.nearDepthRef;
      this.postMaterial.uniforms.uDepthSpan.value = this.depthSpan;
      this.renderer.render(this.postScene, this.postCamera);
      this.renderer.setScissorTest(false);
    }

    // FPS counter (updated twice per second)
    this.fpsFrames++;
    if (now - this.fpsLastSample >= 500) {
      const fps = Math.round((this.fpsFrames * 1000) / (now - this.fpsLastSample));
      this.fpsFrames = 0;
      this.fpsLastSample = now;
      this.cb.onFps?.(fps);
    }
  }

  _startLoop() {
    this.renderer.setAnimationLoop(() => this._renderFrame(false));
  }
}
