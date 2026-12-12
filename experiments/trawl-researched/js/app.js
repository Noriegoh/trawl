// Browser entry point: owns the UI, the simulation clock, and the
// GPU <-> CPU reference comparison.
//
// Everything visible in the demo runs on the GPU. The CPU reference is only
// invoked on demand ("Validate one step"), on a small grid, and its output is
// compared cell-by-cell with the GPU state read back after one step.

import { defaultParams, PARAM_DEFS, MIN_GRID, MAX_GRID, DEFAULT_GRID, courantNumber } from './config.js';
import { Renderer } from './renderer.js';
import { GpuSimulation } from './gpuPipeline.js';
import { initialTerrain } from './terrainGrid.js';
import { GridState } from './gridState.js';
import { makeContext, stepCPU } from './cpuReference.js';
import { Diagnostics } from './diagnostics.js';
import { packState, unpackState } from './stateIO.js';
import { compareStates, TOLERANCE } from './compare.js';

const SHADER_DIR = new URL('../shaders', import.meta.url).href;
const VALIDATION_GRID = 64;

class App {
  constructor() {
    this.params = defaultParams();
    this.gridSize = DEFAULT_GRID;
    this.running = true;
    this.stepsPerFrame = 2;
    this.diag = new Diagnostics();
    this.frames = 0;
    this.pendingSteps = 0;
    this.readbackInterval = 10;
    this.fps = 0;
    this.lastTime = 0;
    this.state = null;
  }

  async start() {
    const canvas = document.getElementById('view');
    const { renderer, device } = await Renderer.create(canvas);
    this.renderer = renderer;
    this.device = device;
    // Surfaces device-wide validation errors that would otherwise only show
    // up as a black canvas.
    device.addEventListener('uncapturederror', (e) => {
      const el = document.getElementById('error');
      el.textContent = `WebGPU error: ${e.error.message}`;
      el.style.display = 'block';
      console.error(e.error);
    });
    this.sim = new GpuSimulation(device, renderer.context, SHADER_DIR);
    await this.sim.init(this.gridSize);
    this.buildControls();
    this.reset();
    requestAnimationFrame((t) => this.frame(t));
  }

  reset() {
    const n = this.gridSize;
    const h = initialTerrain(n);
    const st = new GridState(n);
    st.h.set(h);
    this.state = st;
    this.sim.uploadUniforms(this.params);
    this.sim.uploadState(packState(st));
    this.diag.reset();
    this.frames = 0;
    this.pendingSteps = 0;
  }

  async rebuildGrid(n) {
    this.gridSize = n;
    await this.sim.init(n);
    this.reset();
  }

  readAggregates() {
    // Retained for callers that want the cheap sampled version; the HUD uses
    // aggregates() from the exact readback snapshot instead.
    const n = this.gridSize;
    let maxD = 0;
    let wet = 0;
    let water = 0;
    if (this.state) {
      const d = this.state.d;
      let sampled = 0;
      for (let i = 0; i < d.length; i += 97) {
        if (d[i] > maxD) maxD = d[i];
        if (d[i] > 1e-4) wet++;
        sampled++;
      }
      wet = wet / Math.max(sampled, 1);
      water = this.state.waterVolume();
    }
    return { maxDepth: maxD, wetFraction: wet, water, cells: n * n };
  }

  async frame(time) {
    const dtMs = this.lastTime ? time - this.lastTime : 16.7;
    this.lastTime = time;
    this.fps = 0.9 * this.fps + 0.1 * (1000 / Math.max(dtMs, 1));
    this.renderer.resize();
    // A zero-sized canvas has no swap-chain texture; skip until it is laid out.
    if (this.renderer.canvas.width === 0 || this.renderer.canvas.height === 0) {
      requestAnimationFrame((t) => this.frame(t));
      return;
    }

    const encoder = this.device.createCommandEncoder();
    if (this.running) {
      this.sim.uploadUniforms(this.params);
      const ran = this.sim.encodeStep(encoder, this.stepsPerFrame);
      this.frames += ran;
      this.pendingSteps += ran;
    }
    this.sim.encodeDisplay(encoder, this.renderer.currentTextureView());
    this.device.queue.submit([encoder.finish()]);

    // Read back every few frames for the HUD and the diagnostics. The
    // diagnostics are then advanced by exactly the steps that ran since the
    // previous readback, so the water accounting stays consistent with the
    // snapshot it is compared against.
    if (this.running && this.pendingSteps >= this.readbackInterval) {
      const data = await this.sim.readState();
      this.state = unpackState(data, this.gridSize);
      this.advanceDiagnostics(this.pendingSteps);
      this.pendingSteps = 0;
    }
    this.updateHud();
    requestAnimationFrame((t) => this.frame(t));
  }

  // Exact aggregates come from the readback snapshot.
  aggregates() {
    const st = this.state;
    if (!st) return { maxDepth: 0, wetFraction: 0, water: 0, cells: this.gridSize * this.gridSize };
    let maxDepth = 0;
    let wet = 0;
    for (let i = 0; i < st.d.length; i++) {
      if (st.d[i] > maxDepth) maxDepth = st.d[i];
      if (st.d[i] > 1e-4) wet++;
    }
    return {
      maxDepth,
      wetFraction: wet / st.d.length,
      water: st.waterVolume(),
      cells: st.d.length,
    };
  }

  advanceDiagnostics(steps) {
    this.diag.update(this.aggregates(), this.params, this.params.dt * steps);
  }

  updateHud() {
    const agg = this.aggregates();
    const cfl = courantNumber(agg.maxDepth, this.params);
    const drift = this.diag.relativeDrift();
    setText('fps', this.fps.toFixed(0));
    setText('steps', String(this.frames));
    setText('cfl', cfl.toFixed(3));
    setText('cflWarn', cfl > 1 ? 'CFL > 1: reduce timestep' : 'stable');
    setText('maxDepth', agg.maxDepth.toFixed(4));
    setText('water', agg.water.toExponential(3));
    setText('drift', (drift * 100).toFixed(4) + '%');
    setText('gridLabel', `${this.gridSize} x ${this.gridSize}`);
  }

  buildControls() {
    const root = document.getElementById('controls');
    const grid = document.createElement('div');
    grid.className = 'control';
    grid.innerHTML = `
      <label for="gridSize">Grid size <span id="gridLabel"></span></label>
      <input id="gridSize" type="range" min="${MIN_GRID}" max="${MAX_GRID}" step="32" value="${this.gridSize}">
    `;
    root.appendChild(grid);

    for (const def of PARAM_DEFS) {
      const el = document.createElement('div');
      el.className = 'control';
      el.innerHTML = `
        <label for="p-${def.key}">${def.label} <span id="v-${def.key}"></span></label>
        <input id="p-${def.key}" type="range" min="${def.min}" max="${def.max}" step="${def.step}" value="${this.params[def.key]}">
      `;
      root.appendChild(el);
      const input = el.querySelector('input');
      const value = el.querySelector(`#v-${def.key}`);
      const show = () => {
        value.textContent = `${this.params[def.key].toFixed(4)} ${def.unit || ''}`;
      };
      show();
      input.addEventListener('input', () => {
        this.params[def.key] = parseFloat(input.value);
        show();
        this.sim.uploadUniforms(this.params);
      });
    }

    const toggle = document.createElement('label');
    toggle.className = 'check';
    toggle.innerHTML = `<input id="frozen" type="checkbox"> Freeze simulation (inspect the terrain)`;
    root.appendChild(toggle);
    toggle.querySelector('input').addEventListener('change', (e) => {
      this.running = !e.target.checked;
      document.getElementById('playPause').textContent = this.running ? 'Pause' : 'Play';
    });

    document.getElementById('gridSize').addEventListener('change', (e) => {
      const n = parseInt(e.target.value, 10);
      if (n !== this.gridSize) {
        // The GPU buffers are sized to the grid, so this reallocates and
        // restarts the simulation at the new resolution.
        this.rebuildGrid(n).catch((err) => console.error(err));
      }
    });

    document.getElementById('playPause').addEventListener('click', (e) => {
      this.running = !this.running;
      e.target.textContent = this.running ? 'Pause' : 'Play';
    });
    document.getElementById('reset').addEventListener('click', () => this.reset());
    document.getElementById('validate').addEventListener('click', () => this.validateOneStep());
  }

  // Two GPU steps vs two CPU steps on the same input, then per-field error.
  // Two steps because encodeStep always runs pairs (see gpuPipeline.js).
  async validateOneStep() {
    const n = VALIDATION_GRID;
    const out = document.getElementById('validation');
    out.textContent = 'Running...';
    this.running = false;
    this.gridSize = n;
    await this.sim.init(n);
    const h = initialTerrain(n, 4242);
    const init = new GridState(n);
    init.h.set(h);
    // A little rain water so every pass has non-trivial input.
    for (let i = 0; i < n * n; i++) init.d[i] = 0.002 + 0.001 * ((i * 7) % 5);

    this.sim.uploadUniforms(this.params);
    this.sim.uploadState(packState(init));
    const encoder = this.device.createCommandEncoder();
    // encodeStep runs even numbers of steps (the ping-pong needs pairs), so
    // one call is two steps; the CPU reference below runs exactly two.
    this.sim.encodeStep(encoder, 1);
    this.device.queue.submit([encoder.finish()]);
    const gpu = unpackState(await this.sim.readState(), n);

    const cpu = init.clone(Float64Array);
    const ctx = makeContext(this.params, n);
    stepCPU(cpu, ctx);
    stepCPU(cpu, ctx);

    const report = compareStates(gpu, cpu);
    const row = (name, label, unit) =>
      `<tr><td>${label} ${unit}</td><td>${report[name].max.toExponential(3)}</td>` +
      `<td>${report[name].rms.toExponential(3)}</td><td>${report[name].rel.toExponential(3)}</td></tr>`;
    out.innerHTML = `
      <table>
        <tr><th>field</th><th>max abs err</th><th>RMS err</th><th>max rel err</th></tr>
        ${row('h', 'h', '(m)')}
        ${row('d', 'd', '(m)')}
        ${row('s', 's', '(m)')}
        ${row('speed', 'speed', '(m/s)')}
      </table>
      <p class="${report.pass ? 'ok' : 'bad'}">${report.pass ? 'PASS' : 'FAIL'} at tolerance ${TOLERANCE} (max abs err / field scale)</p>
    `;
    // Restore the interactive grid.
    this.gridSize = DEFAULT_GRID;
    await this.sim.init(DEFAULT_GRID);
    this.reset();
    this.running = true;
  }
}

function setText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

const app = new App();
window.__app = app;
app.start().catch((err) => {
  const el = document.getElementById('error');
  el.textContent = String(err && err.stack ? err.stack : err);
  el.style.display = 'block';
  console.error(err);
});
