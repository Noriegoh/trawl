// Application entry point: WebGPU setup, UI wiring, main loop and the
// in-browser GPU-vs-CPU validation.

import { GpuSim } from './gpu-sim.js';
import { Renderer } from './renderer.js';
import { CpuSim, DEFAULT_PARAMS, generateTerrain } from './cpu-reference.js';

const $ = (id) => document.getElementById(id);

const state = {
  playing: true,
  stepsPerFrame: 1,
  params: { ...DEFAULT_PARAMS },
  grid: 128,
  seed: 7,
  autoCfl: false,
};

let device;
let context;
let format;
let sim;
let renderer;

let initialTerrainMass = 0;
let lastDiag = null;
let diagPending = false;
let frameCount = 0;
let fpsFrames = 0;
let fpsTime = performance.now();
let fps = 0;

const sum = (arr) => arr.reduce((a, b) => a + b, 0);

function showFatal(message) {
  const panel = $('panel');
  const box = document.createElement('div');
  box.className = 'error';
  box.textContent = message;
  panel.prepend(box);
}

// ---------------------------------------------------------------------------
// Simulation lifecycle
// ---------------------------------------------------------------------------

function resetTerrain() {
  const terrain = new Float32Array(generateTerrain(state.grid, state.seed));
  sim.reset(terrain);
  initialTerrainMass = sum(terrain);
}

function setGrid(n) {
  state.grid = n;
  sim.resize(n);
  resetTerrain();
  renderer.setSim(sim);
  updateStats();
}

function stepOnce() {
  const encoder = device.createCommandEncoder();
  sim.step(encoder);
  device.queue.submit([encoder.finish()]);
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------

function frame() {
  const now = performance.now();
  fpsFrames++;
  if (now - fpsTime > 500) {
    fps = (fpsFrames * 1000) / (now - fpsTime);
    fpsFrames = 0;
    fpsTime = now;
  }

  if (state.playing) {
    const encoder = device.createCommandEncoder();
    for (let i = 0; i < state.stepsPerFrame; i++) sim.step(encoder);
    if (frameCount % 10 === 0) sim.encodeDiagnostics(encoder);
    device.queue.submit([encoder.finish()]);
    if (frameCount % 10 === 0) requestDiagnostics();
  }

  frameCount++;
  renderer.resize();
  renderer.render();
  if (frameCount % 15 === 0) updateStats();
  requestAnimationFrame(frame);
}

async function requestDiagnostics() {
  if (diagPending) return;
  diagPending = true;
  try {
    lastDiag = await sim.readDiagnostics();
    if (state.autoCfl) applyCflClamp(lastDiag);
  } catch (err) {
    console.error('diagnostics readback failed', err);
  } finally {
    diagPending = false;
  }
}

function estimatedCfl(diag) {
  const p = state.params;
  const depth = diag ? diag.maxDepth : 0;
  return (p.dt * (p.maxSpeed + Math.sqrt(p.gravity * depth))) / p.cellSize;
}

function applyCflClamp(diag) {
  const p = state.params;
  const denom = p.maxSpeed + Math.sqrt(p.gravity * diag.maxDepth);
  const dtMax = (0.8 * p.cellSize) / Math.max(denom, 1e-6);
  if (p.dt > dtMax) {
    p.dt = dtMax;
    sim.setParams(p);
    $('dt').value = dtMax.toFixed(5);
    $('dt-val').textContent = dtMax.toFixed(5);
  }
}

function updateStats() {
  const p = state.params;
  const cfl = estimatedCfl(lastDiag);
  $('stat-grid').textContent = `${state.grid} x ${state.grid}`;
  $('stat-fps').textContent = fps ? fps.toFixed(0) : '-';
  $('stat-steps').textContent = sim ? sim.stepCount.toLocaleString() : '-';
  $('stat-water').textContent = lastDiag ? lastDiag.water.toFixed(2) : '-';
  $('stat-sediment').textContent = lastDiag ? lastDiag.sediment.toFixed(3) : '-';
  $('stat-terrain').textContent = lastDiag
    ? (lastDiag.terrain - initialTerrainMass).toFixed(3)
    : '-';
  const cflEl = $('stat-cfl');
  cflEl.textContent = cfl.toFixed(3);
  cflEl.classList.toggle('warn', cfl > 1);
  $('stat-dt').textContent = p.dt.toFixed(4);
}

// ---------------------------------------------------------------------------
// GPU vs CPU validation
// ---------------------------------------------------------------------------

function compareField(name, gpu, cpu) {
  let max = 0;
  let sq = 0;
  for (let i = 0; i < gpu.length; i++) {
    const d = Math.abs(gpu[i] - cpu[i]);
    if (d > max) max = d;
    sq += d * d;
  }
  return { name, max, rms: Math.sqrt(sq / gpu.length) };
}

async function validate() {
  const out = $('validation');
  out.textContent = 'Running 64x64 one-step GPU vs CPU comparison...';
  try {
    const n = 64;
    const params = { ...DEFAULT_PARAMS };
    const terrain32 = new Float32Array(generateTerrain(n, 2024));
    const cells = n * n;
    const water = new Float32Array(cells).fill(params.initialWater);
    const sediment = new Float32Array(cells);
    const flux = new Float32Array(cells * 4);

    // GPU: a dedicated instance so the running simulation is untouched.
    const vSim = await GpuSim.create(device);
    vSim.resize(n);
    vSim.setParams(params);
    vSim.loadState({ terrain: terrain32, water, sediment, flux });
    const encoder = device.createCommandEncoder();
    vSim.step(encoder);
    vSim.encodeDiagnostics(encoder);
    device.queue.submit([encoder.finish()]);
    const gpu = await vSim.readState();
    const gpuDiag = await vSim.readDiagnostics();

    // CPU reference on exactly the same inputs (including the f32-rounded
    // initial water depth, so only arithmetic precision differs).
    const cpu = new CpuSim(n, params);
    cpu.reset(terrain32, water[0], 0);
    const before = cpu.mass();
    cpu.step();
    const after = cpu.mass();

    const tol = 1e-3;
    const results = [
      compareField('terrain', gpu.terrain, cpu.terrain),
      compareField('water', gpu.water, cpu.water),
      compareField('sediment', gpu.sediment, cpu.sediment),
    ];
    const expected =
      before.total +
      params.rainRate * params.dt * n * n -
      cpu.evaporated -
      cpu.clampedWater -
      cpu.clampedSediment;
    const massResidual = Math.abs(after.total - expected);
    const gpuTotal = gpuDiag.terrain + gpuDiag.water + gpuDiag.sediment;
    const totalDelta = Math.abs(gpuTotal - after.total);
    const depthDelta = Math.abs(gpuDiag.maxDepth - cpu.maxDepth());

    const lines = [
      'GPU vs CPU, one step, 64x64, f32 vs f64',
      `tolerance: max |Δ| <= ${tol}`,
      ...results.map(
        (r) =>
          `${r.name.padEnd(9)} max|Δ| = ${r.max.toExponential(3)}  rms = ${r.rms.toExponential(3)}  ${r.max <= tol ? 'PASS' : 'FAIL'}`,
      ),
      `GPU diagnostics total vs CPU total: |Δ| = ${totalDelta.toExponential(3)} ${totalDelta <= tol * 10 ? 'PASS' : 'FAIL'}`,
      `GPU max depth vs CPU max depth:    |Δ| = ${depthDelta.toExponential(3)} ${depthDelta <= tol ? 'PASS' : 'FAIL'}`,
      `CPU mass balance: |Δtotal - expected| = ${massResidual.toExponential(3)} ${massResidual < 1e-9 ? 'PASS' : 'FAIL'}`,
    ];
    out.textContent = lines.join('\n');
  } catch (err) {
    out.textContent = `Validation failed: ${err.message}`;
    console.error(err);
  }
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------

const SLIDERS = [
  ['rain', 'rainRate', (v) => v.toFixed(4)],
  ['capacity', 'capacity', (v) => v.toFixed(2)],
  ['erode', 'erodeRate', (v) => v.toFixed(2)],
  ['deposit', 'depositRate', (v) => v.toFixed(2)],
  ['evap', 'evaporation', (v) => v.toFixed(3)],
  ['dt', 'dt', (v) => v.toFixed(4)],
  ['thermal', 'thermalRate', (v) => v.toFixed(2)],
  ['talus', 'talus', (v) => v.toFixed(4)],
];

function wireUi() {
  for (const [id, key, fmt] of SLIDERS) {
    const input = $(id);
    const label = $(`${id}-val`);
    input.value = state.params[key];
    label.textContent = fmt(state.params[key]);
    input.addEventListener('input', () => {
      state.params[key] = parseFloat(input.value);
      sim.setParams(state.params);
      label.textContent = fmt(state.params[key]);
    });
  }

  const speed = $('speed');
  speed.addEventListener('input', () => {
    state.stepsPerFrame = parseInt(speed.value, 10);
    $('speed-val').textContent = speed.value;
  });

  $('grid').addEventListener('change', (e) => setGrid(parseInt(e.target.value, 10)));

  $('play').addEventListener('click', () => {
    state.playing = !state.playing;
    $('play').textContent = state.playing ? 'Pause' : 'Play';
  });
  $('step').addEventListener('click', () => {
    state.playing = false;
    $('play').textContent = 'Play';
    stepOnce();
  });
  $('reset').addEventListener('click', () => {
    state.seed++;
    resetTerrain();
  });
  $('validate').addEventListener('click', validate);
  $('auto-cfl').addEventListener('change', (e) => {
    state.autoCfl = e.target.checked;
  });

  // Orbit camera
  const canvas = $('gpu');
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  canvas.addEventListener('pointerdown', (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    renderer.camera.yaw -= dx * 0.008;
    renderer.camera.pitch = Math.max(
      0.12,
      Math.min(1.45, renderer.camera.pitch + dy * 0.006),
    );
  });
  canvas.addEventListener('pointerup', () => {
    dragging = false;
  });
  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      renderer.camera.distance = Math.max(
        1.2,
        Math.min(8, renderer.camera.distance * (1 + Math.sign(e.deltaY) * 0.08)),
      );
    },
    { passive: false },
  );
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

async function init() {
  const canvas = $('gpu');
  if (!navigator.gpu) {
    showFatal('WebGPU is not available in this browser.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    showFatal('No WebGPU adapter found.');
    return;
  }
  device = await adapter.requestDevice();
  device.lost.then((info) => showFatal(`GPU device lost: ${info.message}`));

  context = canvas.getContext('webgpu');
  format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  sim = await GpuSim.create(device);
  renderer = new Renderer(device, context, format);
  await renderer.init(sim.renderShaderSource);

  sim.resize(state.grid);
  sim.setParams(state.params);
  resetTerrain();
  renderer.setSim(sim);

  wireUi();
  updateStats();
  requestAnimationFrame(frame);
}

init().catch((err) => {
  console.error(err);
  showFatal(`Initialisation failed: ${err.message}`);
});
