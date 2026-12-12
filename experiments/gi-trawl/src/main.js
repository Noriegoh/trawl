// App entry: wires the WebGPU renderer to the HTML controls and the orbit
// camera, and runs the frame loop.

import { Renderer } from './renderer.js';
import { OrbitControls } from './controls.js';
import { cameraBasis, orbitEye } from './math.js';

const INITIAL_CAMERA = {
  target: [0, 1.2, -2.5],
  yaw: 0.25,
  pitch: 0.2,
  distance: 7.5,
};
const FOV_DEG = 50;

const canvas = document.getElementById('gpu');
const renderer = new Renderer(canvas);
let controls = null;
let renderScale = 1;

function computeCamera() {
  const eye = orbitEye(controls.target, controls.yaw, controls.pitch, controls.distance);
  const basis = cameraBasis(eye, controls.target);
  return {
    position: eye,
    forward: basis.forward,
    right: basis.right,
    up: basis.up,
    tanHalfFov: Math.tan(((FOV_DEG * Math.PI) / 180) / 2),
    aspect: renderer.width / Math.max(1, renderer.height),
  };
}

function updateCamera() {
  if (controls) renderer.setCamera(computeCamera());
}

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let w = Math.max(1, canvas.clientWidth * dpr * renderScale);
  let h = Math.max(1, canvas.clientHeight * dpr * renderScale);
  // Keep three rgba32float accumulation buffers inside the default
  // maxStorageBufferBindingSize (128 MB) even on very large displays.
  const MAX_PIXELS = 2.2e6;
  const shrink = Math.min(1, Math.sqrt(MAX_PIXELS / (w * h)));
  w = Math.max(1, Math.round(w * shrink));
  h = Math.max(1, Math.round(h * shrink));
  renderer.resize(w, h);
  updateCamera();
}

function bindRange(id, key) {
  const el = document.getElementById(id);
  const label = document.getElementById(`${id}-value`);
  const apply = () => {
    if (label) label.textContent = el.value;
    renderer.setParams({ [key]: Number(el.value) });
  };
  el.addEventListener('input', apply);
  apply();
  return el;
}

const stats = {
  fps: document.getElementById('stat-fps'),
  ms: document.getElementById('stat-ms'),
  spp: document.getElementById('stat-spp'),
  rays: document.getElementById('stat-rays'),
  res: document.getElementById('stat-res'),
  adapter: document.getElementById('stat-adapter'),
  limits: document.getElementById('stat-limits'),
};

let smoothedMs = 16.7;
let lastTime = performance.now();
let lastStats = 0;

function updateStats(now) {
  stats.fps.textContent = (1000 / Math.max(smoothedMs, 0.01)).toFixed(1);
  stats.ms.textContent = smoothedMs.toFixed(2);
  stats.spp.textContent = String(renderer.sampleCount);
  stats.rays.textContent = String(renderer.raysPerPixel);
  stats.res.textContent = `${renderer.width}x${renderer.height}`;
  stats.adapter.textContent = renderer.adapterInfo;
  if (renderer.limits) {
    const l = renderer.limits;
    stats.limits.textContent =
      `storage-buffer=${(l.maxStorageBufferBindingSize / (1024 * 1024)).toFixed(0)}MB ` +
      `storage-buffers/stage=${l.maxStorageBuffersPerShaderStage} ` +
      `wg-invocations=${l.maxComputeInvocationsPerWorkgroup}`;
  }
  lastStats = now;
}

function loop(now) {
  const dt = now - lastTime;
  lastTime = now;
  if (dt > 0 && dt < 1000) {
    smoothedMs = smoothedMs * 0.9 + dt * 0.1;
  }
  renderer.frame();
  if (now - lastStats > 250) {
    updateStats(now);
  }
  requestAnimationFrame(loop);
}

async function boot() {
  try {
    await renderer.init();
  } catch (err) {
    const box = document.getElementById('error');
    box.hidden = false;
    box.textContent = `WebGPU init failed: ${err.message}`;
    console.error(err);
    return;
  }

  controls = new OrbitControls(canvas, INITIAL_CAMERA, updateCamera);

  bindRange('exposure', 'exposure');
  bindRange('light', 'lightIntensity');
  bindRange('bounces', 'bounces');
  bindRange('spp', 'spp');

  document.getElementById('denoise').addEventListener('change', (e) => {
    renderer.setParams({ denoise: e.target.checked });
  });
  document.getElementById('gi-mode').addEventListener('change', (e) => {
    renderer.setParams({ giMode: Number(e.target.value) });
  });
  document.getElementById('split').addEventListener('input', (e) => {
    document.getElementById('split-value').textContent = e.target.value;
    renderer.setParams({ splitPos: Number(e.target.value) });
  });
  document.getElementById('scale').addEventListener('input', (e) => {
    document.getElementById('scale-value').textContent = e.target.value;
    renderScale = Number(e.target.value);
    resize();
  });
  document.getElementById('reset-camera').addEventListener('click', () => {
    controls.reset(INITIAL_CAMERA);
  });

  window.addEventListener('resize', resize);
  resize();
  requestAnimationFrame(loop);
}

boot();
