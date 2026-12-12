// WebGPU pipeline and resource management for the hydraulic-erosion sim.
//
// Four storage buffers of n*n vec4<f32>:
//   A, C, D  state  = (h, d, s, speed)
//   B        flux   = (fluxL, fluxR, fluxT, fluxB)   m^3/s per edge
//
// One step, all five dispatches encoded into a single compute pass:
//   1 flux      A            -> B
//   2 water     A, B         -> C
//   3 erosion   C            -> C   (in place: each cell touches only itself)
//   4 thermal   C            -> D   (out of place: gather from neighbours)
//   5 sediment  D, B         -> A
// The step ends with the newest state in A, exactly where the next step
// begins, so no bind group has to be rebuilt between steps. WebGPU guarantees
// that storage-buffer writes from one dispatch are visible to later dispatches
// in the same pass, and each dispatch's reads and writes hit different buffers.

import { packUniforms, UNIFORM_BYTES } from './config.js';
import { loadPass } from './wgslLoader.js';

const WORKGROUP = 8;
const TEXEL_BYTES = 16; // one vec4<f32> per cell per buffer

export class GpuSimulation {
  constructor(device, context, shaderDir) {
    this.device = device;
    this.context = context;
    this.shaderDir = shaderDir;
    this.gridSize = 0;
    this.buffers = null;
    this.uniformBuffer = null;
    this.pipelines = {};
    this.bindGroups = null;
  }

  async init(gridSize) {
    const device = this.device;
    const passes = {
      flux: ['stateIn', 'fluxOut'],
      water: ['stateIn', 'stateOut', 'fluxIn'],
      erosion: ['state'],
      thermal: ['stateIn', 'stateOut'],
      sediment: ['stateIn', 'fluxIn', 'stateOut'],
    };

    // Explicit bind-group layouts so one pass can bind different buffers.
    this.layouts = {};
    for (const [name, buffers] of Object.entries(passes)) {
      const entries = [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ];
      buffers.forEach((b, idx) => {
        const isOut = b === 'stateOut' || b === 'fluxOut' || b === 'state';
        entries.push({
          binding: idx + 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: isOut ? 'storage' : 'read-only-storage' },
        });
      });
      const layout = device.createBindGroupLayout({ entries });
      this.layouts[name] = layout;
      const code = await loadPass(this.shaderDir, name);
      const module = device.createShaderModule({ code, label: `${name}.wgsl` });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      if (errors.length) {
        throw new Error(
          `${name}.wgsl compile error: ` +
            errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join('; '),
        );
      }
      this.pipelines[name] = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module, entryPoint: 'main' },
        label: `compute-${name}`,
      });
    }

    // Display pipeline (render).
    const displayCode = await loadPass(this.shaderDir, 'display');
    const displayModule = device.createShaderModule({ code: displayCode, label: 'display.wgsl' });
    const displayInfo = await displayModule.getCompilationInfo();
    const displayErrors = displayInfo.messages.filter((m) => m.type === 'error');
    if (displayErrors.length) {
      throw new Error(
        'display.wgsl compile error: ' +
          displayErrors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join('; '),
      );
    }
    this.displayLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.displayPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.displayLayout] }),
      vertex: { module: displayModule, entryPoint: 'vsMain' },
      fragment: {
        module: displayModule,
        entryPoint: 'fsMain',
        targets: [{ format: navigator.gpu.getPreferredCanvasFormat() }],
      },
      primitive: { topology: 'triangle-list' },
      label: 'display-pipeline',
    });

    this.uniformBuffer = device.createBuffer({
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      label: 'params',
    });
    // A fresh buffer must be written even if the parameters did not change.
    this.uniformKey = null;
    this.allocateGrid(gridSize);
  }

  allocateGrid(gridSize) {
    const device = this.device;
    if (this.buffers) for (const b of Object.values(this.buffers)) b.destroy();
    const bytes = gridSize * gridSize * TEXEL_BYTES;
    const mk = (label) =>
      device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        label,
      });
    this.buffers = { A: mk('stateA'), B: mk('fluxB'), C: mk('stateC'), D: mk('stateD') };
    this.gridSize = gridSize;
    this.buildBindGroups();
  }

  buildBindGroups() {
    const device = this.device;
    const { A, B, C, D } = this.buffers;
    const buf = (binding, buffer) => ({ binding, resource: { buffer } });
    const uni = { binding: 0, resource: { buffer: this.uniformBuffer } };
    this.bindGroups = {
      flux: device.createBindGroup({
        layout: this.layouts.flux,
        entries: [uni, buf(1, A), buf(2, B)],
      }),
      water: device.createBindGroup({
        layout: this.layouts.water,
        entries: [uni, buf(1, A), buf(2, C), buf(3, B)],
      }),
      erosion: device.createBindGroup({
        layout: this.layouts.erosion,
        entries: [uni, buf(1, C)],
      }),
      thermal: device.createBindGroup({
        layout: this.layouts.thermal,
        entries: [uni, buf(1, C), buf(2, D)],
      }),
      sediment: device.createBindGroup({
        layout: this.layouts.sediment,
        entries: [uni, buf(1, D), buf(2, B), buf(3, A)],
      }),
    };
    this.displayBindGroup = device.createBindGroup({
      layout: this.displayLayout,
      entries: [uni, buf(1, A)],
    });
  }

  uploadUniforms(params) {
    // Cache the packed bytes: identical input would otherwise be re-uploaded
    // every frame, and a uniform-buffer write forces a submission flush.
    const data = packUniforms(params, this.gridSize);
    const key = Array.from(new Uint8Array(data)).join(',');
    if (key === this.uniformKey) return;
    this.uniformKey = key;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, data);
  }

  // Upload packed (h,d,s,speed) texels into state buffer A.
  uploadState(typedArray) {
    this.device.queue.writeBuffer(this.buffers.A, 0, typedArray);
  }

  async readState() {
    const n = this.gridSize;
    const size = n * n * TEXEL_BYTES;
    const readback = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'readback',
    });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.buffers.A, 0, readback, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    readback.destroy();
    return data;
  }

  encodeStep(encoder, steps = 1) {
    const n = this.gridSize;
    const groups = Math.ceil(n / WORKGROUP);
    // One step ends with the newest state back in A, so the ping-pong is only
    // transparent for an even number of steps. An odd request is rounded up so
    // that A (the display source) always holds the latest state.
    const pairs = Math.ceil(steps / 2);
    const pass = encoder.beginComputePass({ label: 'erosion-step' });
    for (let k = 0; k < pairs; k++) {
      for (let s = 0; s < 2; s++) {
        for (const name of ['flux', 'water', 'erosion', 'thermal', 'sediment']) {
          pass.setPipeline(this.pipelines[name]);
          pass.setBindGroup(0, this.bindGroups[name]);
          pass.dispatchWorkgroups(groups, groups, 1);
        }
      }
    }
    pass.end();
    return pairs * 2;
  }

  encodeDisplay(encoder, targetView) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: targetView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.05, g: 0.06, b: 0.08, a: 1.0 },
        },
      ],
    });
    pass.setPipeline(this.displayPipeline);
    pass.setBindGroup(0, this.displayBindGroup);
    pass.draw(3, 1, 0, 0);
    pass.end();
  }
}
