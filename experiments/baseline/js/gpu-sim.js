// WebGPU simulation driver: buffer management, ping-pong swapping and the
// per-step compute pass schedule.
//
// Ping-pong bookkeeping
// ---------------------
// Every quantity that a pass reads *and* writes lives in a pair of buffers
// (PingPong).  A pass always reads `current` and writes `next`, then the pair is
// swapped.  Because each pass is dispatched to completion before the next one
// starts, a pass can safely read a buffer written by the previous pass.
// Within one simulation step terrain/water/sediment are swapped twice (back to
// their original half) while flux is swapped once, so `current` always points
// at the newest data.

import { DEFAULT_PARAMS } from './cpu-reference.js';

const PASSES = [
  'flux',
  'water',
  'velocity',
  'erode',
  'transport',
  'evaporate',
  'thermal',
  'diagnostics',
];
const WORKGROUP_SIZE = 8;

class PingPong {
  constructor(a, b) {
    this.buffers = [a, b];
    this.index = 0;
  }
  get current() {
    return this.buffers[this.index];
  }
  get next() {
    return this.buffers[1 - this.index];
  }
  swap() {
    this.index = 1 - this.index;
  }
  reset() {
    this.index = 0;
  }
}

export class GpuSim {
  constructor(device) {
    this.device = device;
    this.n = 0;
    this.params = { ...DEFAULT_PARAMS };
    this.stepCount = 0;
    this.pipelines = {};
    this.renderShaderSource = '';

    this.paramsBuffer = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.paramsData = new ArrayBuffer(64);
    this.paramsF32 = new Float32Array(this.paramsData);
    this.paramsU32 = new Uint32Array(this.paramsData);
  }

  static async create(device) {
    const sim = new GpuSim(device);
    await sim._loadShaders();
    return sim;
  }

  async _loadShaders() {
    const load = async (name) => {
      const url = new URL(`../shaders/${name}.wgsl`, import.meta.url);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`Failed to load ${url.toString()}: ${res.status}`);
      return res.text();
    };
    const common = await load('common');
    this.renderShaderSource = await load('render');
    for (const name of PASSES) {
      const code = `${common}\n${await load(name)}`;
      const module = this.device.createShaderModule({ code, label: `${name}.wgsl` });
      const pipeline = this.device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
        label: `sim-${name}`,
      });
      this.pipelines[name] = pipeline;
    }
  }

  // -------------------------------------------------------------------------
  // Buffers
  // -------------------------------------------------------------------------
  resize(n) {
    if (this.n === n) return;
    this.n = n;
    const cells = n * n;
    const usage =
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const mk = (size) => this.device.createBuffer({ size, usage });

    this.terrain = new PingPong(mk(cells * 4), mk(cells * 4));
    this.water = new PingPong(mk(cells * 4), mk(cells * 4));
    this.sediment = new PingPong(mk(cells * 4), mk(cells * 4));
    this.flux = new PingPong(mk(cells * 16), mk(cells * 16));
    this.velocityBuffer = mk(cells * 8);

    const workgroups = Math.ceil(n / WORKGROUP_SIZE);
    const diagBytes = workgroups * workgroups * 16;
    this.diagBuffer = this.device.createBuffer({
      size: diagBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.diagReadBuffer = this.device.createBuffer({
      size: diagBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.stepCount = 0;
  }

  setParams(partial) {
    Object.assign(this.params, partial);
  }

  reset(terrain) {
    const cells = this.n * this.n;
    this.terrain.reset();
    this.water.reset();
    this.sediment.reset();
    this.flux.reset();
    const queue = this.device.queue;
    queue.writeBuffer(this.terrain.current, 0, terrain);
    queue.writeBuffer(
      this.water.current,
      0,
      new Float32Array(cells).fill(this.params.initialWater),
    );
    queue.writeBuffer(this.sediment.current, 0, new Float32Array(cells));
    queue.writeBuffer(this.flux.current, 0, new Float32Array(cells * 4));
    this.stepCount = 0;
  }

  /** Upload a complete state (used by the GPU-vs-CPU validation). */
  loadState({ terrain, water, sediment, flux }) {
    const cells = this.n * this.n;
    this.terrain.reset();
    this.water.reset();
    this.sediment.reset();
    this.flux.reset();
    const queue = this.device.queue;
    queue.writeBuffer(this.terrain.current, 0, terrain);
    queue.writeBuffer(this.water.current, 0, water);
    queue.writeBuffer(this.sediment.current, 0, sediment);
    queue.writeBuffer(this.flux.current, 0, flux);
    queue.writeBuffer(this.terrain.next, 0, new Float32Array(cells));
    queue.writeBuffer(this.water.next, 0, new Float32Array(cells));
    queue.writeBuffer(this.sediment.next, 0, new Float32Array(cells));
    queue.writeBuffer(this.flux.next, 0, new Float32Array(cells * 4));
    this.stepCount = 0;
  }

  // -------------------------------------------------------------------------
  // Passes
  // -------------------------------------------------------------------------
  _writeParams() {
    const p = this.params;
    this.paramsU32[0] = this.n;
    this.paramsU32[1] = this.stepCount;
    this.paramsF32[2] = p.dt;
    this.paramsF32[3] = p.rainRate;
    this.paramsF32[4] = p.capacity;
    this.paramsF32[5] = p.erodeRate;
    this.paramsF32[6] = p.depositRate;
    this.paramsF32[7] = p.evaporation;
    this.paramsF32[8] = p.thermalRate;
    this.paramsF32[9] = p.talus;
    this.paramsF32[10] = p.gravity;
    this.paramsF32[11] = p.cellSize;
    this.paramsF32[12] = p.maxSpeed;
    this.paramsF32[13] = p.eps;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramsData);
  }

  _pass(encoder, name, buffers) {
    const pipeline = this.pipelines[name];
    const entries = [
      { binding: 0, resource: { buffer: this.paramsBuffer } },
      ...buffers.map((buffer, i) => ({ binding: i + 1, resource: { buffer } })),
    ];
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });
    const wg = Math.ceil(this.n / WORKGROUP_SIZE);
    const pass = encoder.beginComputePass({ label: name });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(wg, wg);
    pass.end();
  }

  /** Encode one full simulation step. */
  step(encoder) {
    this._writeParams();
    const t = this.terrain;
    const w = this.water;
    const s = this.sediment;
    const f = this.flux;

    // 1. flux from the current surface
    this._pass(encoder, 'flux', [t.current, w.current, f.current, f.next]);
    f.swap();
    // 2. water depth from the new flux
    this._pass(encoder, 'water', [w.current, w.next, f.current]);
    w.swap();
    // 3. velocity from the new water depth and flux
    this._pass(encoder, 'velocity', [w.current, f.current, this.velocityBuffer]);
    // 4. erosion / deposition
    this._pass(encoder, 'erode', [
      t.current, t.next, w.current, s.current, s.next, this.velocityBuffer,
    ]);
    t.swap();
    s.swap();
    // 5. sediment transport
    this._pass(encoder, 'transport', [s.current, s.next, this.velocityBuffer]);
    s.swap();
    // 6. evaporation
    this._pass(encoder, 'evaporate', [w.current, w.next]);
    w.swap();
    // 7. thermal slumping
    this._pass(encoder, 'thermal', [t.current, t.next]);
    t.swap();

    this.stepCount++;
  }

  encodeDiagnostics(encoder) {
    this._pass(encoder, 'diagnostics', [
      this.terrain.current,
      this.water.current,
      this.sediment.current,
      this.diagBuffer,
    ]);
  }

  // -------------------------------------------------------------------------
  // Readback
  // -------------------------------------------------------------------------
  async readDiagnostics() {
    const workgroups = Math.ceil(this.n / WORKGROUP_SIZE);
    const count = workgroups * workgroups;
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.diagBuffer, 0, this.diagReadBuffer, 0, count * 16);
    this.device.queue.submit([encoder.finish()]);
    await this.diagReadBuffer.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(this.diagReadBuffer.getMappedRange().slice(0));
    this.diagReadBuffer.unmap();
    let terrain = 0, water = 0, sediment = 0, maxDepth = 0;
    for (let i = 0; i < count; i++) {
      terrain += data[4 * i];
      water += data[4 * i + 1];
      sediment += data[4 * i + 2];
      maxDepth = Math.max(maxDepth, data[4 * i + 3]);
    }
    return { terrain, water, sediment, maxDepth };
  }

  async readState() {
    const n = this.n;
    const cells = n * n;
    const bytes = cells * 4;
    const staging = this.device.createBuffer({
      size: bytes * 3,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.terrain.current, 0, staging, 0, bytes);
    encoder.copyBufferToBuffer(this.water.current, 0, staging, bytes, bytes);
    encoder.copyBufferToBuffer(this.sediment.current, 0, staging, bytes * 2, bytes);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return {
      terrain: copy.slice(0, cells),
      water: copy.slice(cells, cells * 2),
      sediment: copy.slice(cells * 2, cells * 3),
    };
  }
}
