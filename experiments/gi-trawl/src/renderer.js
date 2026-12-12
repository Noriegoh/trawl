// WebGPU renderer: two passes per frame.
//   1. compute  pathtrace.wgsl  - 1 sample per pixel per invocation,
//                                  accumulating into two storage buffers.
//   2. render   present.wgsl    -  bilateral denoise + tonemap + present.
//
// All buffers live at the canvas backing-store resolution; changing the
// resolution recreates them and resets the accumulation.

import { UNIFORM_BYTES, U, PRIM_STRIDE_BYTES } from './layout.js';
import { buildScene, packPrims } from './scene.js';

const WORKGROUP_SIZE = 8;

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.scene = buildScene();
    this.primsData = packPrims(this.scene.prims);

    this.uniformData = new ArrayBuffer(UNIFORM_BYTES);
    this.uniformF32 = new Float32Array(this.uniformData);
    this.uniformU32 = new Uint32Array(this.uniformData);

    this.width = 0;
    this.height = 0;
    this.sampleCount = 0;
    this.frameIndex = 0;

    this.params = {
      exposure: 1.0,
      lightIntensity: 1.0,
      bounces: 2,
      spp: 1,
      denoise: true,
      giMode: 1,
      splitPos: 0.5,
    };

    this.camera = {
      position: [0, 1, 5],
      forward: [0, 0, -1],
      right: [1, 0, 0],
      up: [0, 1, 0],
      tanHalfFov: Math.tan((25 * Math.PI) / 180),
      aspect: 1,
    };

    this.adapterInfo = 'unknown adapter';
    this.limits = null;
  }

  async init() {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not available in this browser (navigator.gpu missing).');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('No suitable GPU adapter was found.');
    }
    this.adapter = adapter;
    this.device = await adapter.requestDevice();
    this.device.lost.then((info) => {
      console.error(`WebGPU device lost: ${info.message}`);
    });

    this.context = this.canvas.getContext('webgpu');
    if (!this.context) {
      throw new Error('Could not create a WebGPU canvas context.');
    }
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });

    let info = adapter.info;
    if (!info && typeof adapter.requestAdapterInfo === 'function') {
      info = await adapter.requestAdapterInfo();
    }
    info = info || {};
    this.adapterInfo = `${info.vendor || 'unknown vendor'} | ${info.architecture || 'unknown architecture'} | ${info.device || ''}`.trim();

    // Record the real device limits (the design assumes defaults; this makes
    // any mismatch visible instead of silent).
    this.limits = {
      maxStorageBufferBindingSize: this.device.limits.maxStorageBufferBindingSize,
      maxStorageBuffersPerShaderStage: this.device.limits.maxStorageBuffersPerShaderStage,
      maxComputeInvocationsPerWorkgroup: this.device.limits.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX: this.device.limits.maxComputeWorkgroupSizeX,
      maxComputeWorkgroupSizeY: this.device.limits.maxComputeWorkgroupSizeY,
    };

    const [traceCode, presentCode] = await Promise.all([
      fetch(new URL('../shaders/pathtrace.wgsl', import.meta.url)).then((r) => {
        if (!r.ok) throw new Error(`Failed to load pathtrace.wgsl (${r.status})`);
        return r.text();
      }),
      fetch(new URL('../shaders/present.wgsl', import.meta.url)).then((r) => {
        if (!r.ok) throw new Error(`Failed to load present.wgsl (${r.status})`);
        return r.text();
      }),
    ]);

    const traceModule = await this.createModule(traceCode, 'pathtrace.wgsl');
    const presentModule = await this.createModule(presentCode, 'present.wgsl');

    this.tracePipeline = this.device.createComputePipeline({
      label: 'pathtrace',
      layout: 'auto',
      compute: { module: traceModule, entryPoint: 'main' },
    });

    this.presentPipeline = this.device.createRenderPipeline({
      label: 'present',
      layout: 'auto',
      vertex: { module: presentModule, entryPoint: 'vsMain' },
      fragment: {
        module: presentModule,
        entryPoint: 'fsMain',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.primBuffer = this.device.createBuffer({
      label: 'prims',
      size: this.primsData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.primBuffer, 0, this.primsData);

    this.uniformBuffer = this.device.createBuffer({
      label: 'uniforms',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  async createModule(code, label) {
    const module = this.device.createShaderModule({ code, label });
    if (typeof module.getCompilationInfo === 'function') {
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      if (errors.length > 0) {
        const text = errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n');
        throw new Error(`WGSL compile error in ${label}:\n${text}`);
      }
    }
    return module;
  }

  createStorageBuffer(size, label) {
    if (size > this.limits.maxStorageBufferBindingSize) {
      throw new Error(
        `${label}: ${size} bytes exceeds maxStorageBufferBindingSize (${this.limits.maxStorageBufferBindingSize}). Lower the resolution.`,
      );
    }
    return this.device.createBuffer({
      label,
      size,
      usage: GPUBufferUsage.STORAGE,
    });
  }

  resize(width, height) {
    width = Math.max(1, Math.floor(width));
    height = Math.max(1, Math.floor(height));
    if (width === this.width && height === this.height) {
      return;
    }
    this.width = width;
    this.height = height;
    this.canvas.width = width;
    this.canvas.height = height;

    for (const key of ['accumFull', 'accumDirect', 'gbuffer']) {
      if (this[key]) this[key].destroy();
    }

    const pixels = width * height;
    const bytes = pixels * 16;
    this.accumFull = this.createStorageBuffer(bytes, 'accumFull');
    this.accumDirect = this.createStorageBuffer(bytes, 'accumDirect');
    this.gbuffer = this.createStorageBuffer(bytes, 'gbuffer');

    this.traceBindGroup = this.device.createBindGroup({
      label: 'trace',
      layout: this.tracePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.primBuffer } },
        { binding: 1, resource: { buffer: this.accumFull } },
        { binding: 2, resource: { buffer: this.accumDirect } },
        { binding: 3, resource: { buffer: this.gbuffer } },
        { binding: 4, resource: { buffer: this.uniformBuffer } },
      ],
    });

    this.presentBindGroup = this.device.createBindGroup({
      label: 'present',
      layout: this.presentPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.accumFull } },
        { binding: 1, resource: { buffer: this.accumDirect } },
        { binding: 2, resource: { buffer: this.gbuffer } },
        { binding: 3, resource: { buffer: this.uniformBuffer } },
      ],
    });

    this.reset();
  }

  setCamera(camera) {
    this.camera = camera;
    this.reset();
  }

  setParams(params) {
    const prev = this.params;
    this.params = { ...prev, ...params };
    const needsReset =
      this.params.lightIntensity !== prev.lightIntensity ||
      this.params.bounces !== prev.bounces ||
      this.params.spp !== prev.spp;
    if (needsReset) this.reset();
  }

  reset() {
    this.sampleCount = 0;
  }

  get raysPerPixel() {
    // primary ray + one indirect ray and one shadow ray per bounce
    return this.params.spp * (1 + 2 * this.params.bounces);
  }

  writeUniforms() {
    const f = this.uniformF32;
    const u = this.uniformU32;
    const setF = (offset, value) => {
      f[offset / 4] = value;
    };
    const setU = (offset, value) => {
      u[offset / 4] = value >>> 0;
    };
    const setVec3 = (offset, v) => {
      const i = offset / 4;
      f[i] = v[0];
      f[i + 1] = v[1];
      f[i + 2] = v[2];
    };

    setU(U.resolution, this.width);
    setU(U.resolution + 4, this.height);
    setU(U.frameIndex, this.frameIndex);
    setU(U.sampleCount, this.sampleCount);
    setVec3(U.camPos, this.camera.position);
    setF(U.tanHalfFov, this.camera.tanHalfFov);
    setVec3(U.camForward, this.camera.forward);
    setF(U.aspect, this.camera.aspect);
    setVec3(U.camRight, this.camera.right);
    setU(U.maxBounces, this.params.bounces);
    setVec3(U.camUp, this.camera.up);
    setU(U.spp, this.params.spp);
    setF(U.lightIntensity, this.params.lightIntensity);
    setF(U.exposure, this.params.exposure);
    setU(U.denoise, this.params.denoise ? 1 : 0);
    setF(U.splitPos, this.params.splitPos);
    setU(U.giMode, this.params.giMode);
    setU(U.seed, 0);
    setU(U.lightIndex, this.scene.lightIndex);
    setU(U.primCount, this.scene.prims.length);
  }

  frame() {
    if (!this.width || !this.height) {
      return;
    }
    this.writeUniforms();
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);

    const encoder = this.device.createCommandEncoder();

    const compute = encoder.beginComputePass();
    compute.setPipeline(this.tracePipeline);
    compute.setBindGroup(0, this.traceBindGroup);
    compute.dispatchWorkgroups(
      Math.ceil(this.width / WORKGROUP_SIZE),
      Math.ceil(this.height / WORKGROUP_SIZE),
    );
    compute.end();

    const view = this.context.getCurrentTexture().createView();
    const render = encoder.beginRenderPass({
      colorAttachments: [
        {
          view,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    render.setPipeline(this.presentPipeline);
    render.setBindGroup(0, this.presentBindGroup);
    render.draw(3);
    render.end();

    this.device.queue.submit([encoder.finish()]);
    this.sampleCount += this.params.spp;
    this.frameIndex += 1;
  }
}
