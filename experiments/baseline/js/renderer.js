// WebGPU renderer: procedural grid mesh displaced by the terrain heightfield,
// shaded with a water-depth overlay.
//
// The heightfield is read from r32float textures (see render.wgsl) because
// WebGPU's default maxStorageBuffersInVertexStage is 0. The textures are
// refreshed from the simulation's storage buffers every frame with
// copyBufferToTexture.

import { perspective, lookAt, multiply, orbitEye } from './camera.js';

const UNIFORM_FLOATS = 44; // 176 bytes, see RenderParams in render.wgsl

export class Renderer {
  constructor(device, context, format) {
    this.device = device;
    this.context = context;
    this.format = format;
    this.canvas = context.canvas;
    this.sim = null;
    this.pipeline = null;
    this.depthTexture = null;
    this.terrainTexture = null;
    this.waterTexture = null;
    this.textureSize = 0;

    this.uniformBuffer = device.createBuffer({
      size: UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniformData = new Float32Array(UNIFORM_FLOATS);

    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float' },
        },
      ],
    });
    this.pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.bindGroupLayout],
    });

    this.camera = { yaw: Math.PI * 0.25, pitch: 0.6, distance: 2.9 };
    this.worldSize = 2.0;
    this.heightScale = 1.4;
  }

  async init(shaderSource) {
    const module = this.device.createShaderModule({
      code: shaderSource,
      label: 'render.wgsl',
    });
    this.pipeline = this.device.createRenderPipeline({
      layout: this.pipelineLayout,
      vertex: { module, entryPoint: 'vs' },
      fragment: {
        module,
        entryPoint: 'fs',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
      label: 'terrain',
    });
  }

  setSim(sim) {
    this.sim = sim;
  }

  _ensureTextures(n) {
    if (this.textureSize === n) return;
    this.terrainTexture?.destroy();
    this.waterTexture?.destroy();
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
    this.terrainTexture = this.device.createTexture({
      size: [n, n],
      format: 'r32float',
      usage,
      label: 'terrain-tex',
    });
    this.waterTexture = this.device.createTexture({
      size: [n, n],
      format: 'r32float',
      usage,
      label: 'water-tex',
    });
    this.textureSize = n;
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.depthTexture?.destroy();
      this.depthTexture = this.device.createTexture({
        size: [width, height],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
  }

  render() {
    if (!this.sim || !this.sim.n || !this.depthTexture) return;
    const n = this.sim.n;
    const { width, height } = this.canvas;
    this._ensureTextures(n);

    const target = [0, 0, 0];
    const eye = orbitEye(
      this.camera.yaw,
      this.camera.pitch,
      this.camera.distance,
      target,
    );
    const view = lookAt(eye, target, [0, 1, 0]);
    const proj = perspective(Math.PI / 4, width / height, 0.05, 100);
    const viewProj = multiply(proj, view);

    const u = this.uniformData;
    u.set(viewProj, 0);
    u.set(eye, 16);
    u[19] = 1;
    u.set([0.55, 0.75, 0.35, 0], 20);
    u[24] = n;
    u[25] = this.heightScale;
    u[26] = this.worldSize;
    u[27] = performance.now() / 1000;
    u.set([0.12, 0.38, 0.62, 1], 28);
    u.set([0.62, 0.52, 0.34, 1], 32);
    u.set([0.28, 0.46, 0.22, 1], 36);
    u.set([0.44, 0.41, 0.38, 1], 40);
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.terrainTexture.createView() },
        { binding: 2, resource: this.waterTexture.createView() },
      ],
    });

    const encoder = this.device.createCommandEncoder();
    const bytesPerRow = n * 4;
    encoder.copyBufferToTexture(
      { buffer: this.sim.terrain.current, bytesPerRow, rowsPerImage: n },
      { texture: this.terrainTexture },
      [n, n, 1],
    );
    encoder.copyBufferToTexture(
      { buffer: this.sim.water.current, bytesPerRow, rowsPerImage: n },
      { texture: this.waterTexture },
      [n, n, 1],
    );

    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.05, g: 0.06, b: 0.09, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(6 * (n - 1) * (n - 1));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
