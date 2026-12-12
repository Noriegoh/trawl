// WebGPU renderer: G-buffer -> initial GI samples -> temporal ReSTIR ->
// spatial ReSTIR -> resolve (filter) -> composite (direct + AO + GI + tonemap).
// Reservoir textures are ping-ponged; the previous frame's final set is the
// history buffer for temporal reuse.

import { loadShader } from "./shader.js";
import { packPrimitives, SCENE, LIGHT } from "./scene.js";
import { invert } from "./mat4.js";

const GBUF_FORMAT = "rgba16float";
const RES_FORMAT = "rgba16float";

// 3 mat4 (48) + 9 vec4 (36) = 84 floats
const UNIFORM_FLOATS = 84;

// Number of sampled textures each pass declares at bindings 2..N.
const PASS_TEXTURES = {
  gbuffer: 0,
  initial: 2,
  temporal: 12,
  spatial: 6,
  resolve: 7,
  composite: 4,
};

export class Renderer {
  constructor(device, context, canvas, outFormat = "bgra8unorm") {
    this.device = device;
    this.context = context;
    this.canvas = canvas;
    this.outFormat = outFormat;
    this.frame = 0;
    this.width = 0;
    this.height = 0;
    this.targets = null;
    this.pipelines = null;
    this.groups = {};
    this.historyIndex = 0;
    this.prevViewProj = null;
    this.params = {
      exposure: 1.0,
      giStrength: 1.0,
      giEnabled: true,
      bounces: 1,
      initialSamples: 1,
      spatialSamples: 4,
      spatialRadius: 6,
      lightIntensity: 1.0,
      maxHistory: 20,
      confidenceCap: 1.0,
      splitView: false,
      freeze: false,
    };
  }

  async init() {
    const device = this.device;
    const shaders = {};
    for (const name of ["gbuffer", "gi_initial", "temporal", "spatial", "resolve", "composite"]) {
      shaders[name] = await loadShader(`${name}.wgsl`);
    }

    const geomData = new Float32Array(packPrimitives(SCENE));
    this.geomBuffer = device.createBuffer({
      size: geomData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.geomBuffer, 0, geomData);

    this.uniformBuffer = device.createBuffer({
      size: UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Bind group layouts: base entries (uniform + storage) plus N textures.
    this.texLayouts = {};
    for (const count of new Set(Object.values(PASS_TEXTURES))) {
      this.texLayouts[count] = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
          ...Array.from({ length: count }, (_, i) => ({
            binding: 2 + i,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: "float" },
          })),
        ],
      });
    }

    const makePipeline = (shader, layout, targets, label) => device.createRenderPipeline({
      label,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: shader, entryPoint: "vs_fullscreen" },
      fragment: { module: shader, entryPoint: "fs_main", targets },
      primitive: { topology: "triangle-list" },
    });

    // Compile a shader module and surface WGSL errors explicitly.
    const module = async (code, label) => {
      const m = device.createShaderModule({ code, label });
      const info = await m.getCompilationInfo();
      const errors = info.messages.filter((msg) => msg.type === "error");
      if (errors.length) {
        const text = errors.map((e) => `${label}:${e.lineNum}:${e.linePos} ${e.message}`).join("\n");
        throw new Error(`WGSL compile error\n${text}`);
      }
      return m;
    };

    const resTargets = () => [{ format: RES_FORMAT }, { format: RES_FORMAT }, { format: RES_FORMAT }, { format: RES_FORMAT }];
    device.pushErrorScope("validation");
    const mGbuffer = await module(shaders.gbuffer, "gbuffer");
    const mInitial = await module(shaders.gi_initial, "gi_initial");
    const mTemporal = await module(shaders.temporal, "temporal");
    const mSpatial = await module(shaders.spatial, "spatial");
    const mResolve = await module(shaders.resolve, "resolve");
    const mComposite = await module(shaders.composite, "composite");

    this.pipelines = {
      gbuffer: makePipeline(mGbuffer, this.texLayouts[PASS_TEXTURES.gbuffer],
        [{ format: GBUF_FORMAT }, { format: GBUF_FORMAT }, { format: GBUF_FORMAT }], "gbuffer"),
      initial: makePipeline(mInitial, this.texLayouts[PASS_TEXTURES.initial], resTargets(), "gi-initial"),
      temporal: makePipeline(mTemporal, this.texLayouts[PASS_TEXTURES.temporal], resTargets(), "temporal"),
      spatial: makePipeline(mSpatial, this.texLayouts[PASS_TEXTURES.spatial], resTargets(), "spatial"),
      resolve: makePipeline(mResolve, this.texLayouts[PASS_TEXTURES.resolve], [{ format: RES_FORMAT }], "resolve"),
      composite: makePipeline(mComposite, this.texLayouts[PASS_TEXTURES.composite], [{ format: this.outFormat }], "composite"),
    };
    // Surface any pipeline validation error (entry point, targets, layout).
    const err = await device.popErrorScope();
    if (err) throw new Error(`pipeline validation: ${err.message}`);
  }

  resize(width, height) {
    if (width === this.width && height === this.height && this.targets) return;
    this.width = width;
    this.height = height;
    this.canvas.width = width;
    this.canvas.height = height;
    this.destroyTargets();
    this.createTargets();
    this.historyIndex = 0;
    this.frame = 0;
  }

  destroyTargets() {
    if (!this.targets) return;
    for (const t of this.targets.all) t.destroy();
    this.targets = null;
  }

  tex(format) {
    return this.device.createTexture({
      size: [this.width, this.height],
      format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
  }

  makeResSet() {
    return {
      x: this.tex(RES_FORMAT), n: this.tex(RES_FORMAT),
      lo: this.tex(RES_FORMAT), stats: this.tex(RES_FORMAT),
    };
  }

  createTargets() {
    const g0 = this.tex(GBUF_FORMAT);
    const g1 = this.tex(GBUF_FORMAT);
    const g2 = this.tex(GBUF_FORMAT);
    const prevG0 = this.tex(GBUF_FORMAT);
    const prevG1 = this.tex(GBUF_FORMAT);
    const initial = this.makeResSet();
    const sets = [this.makeResSet(), this.makeResSet()];
    const indirect = this.tex(RES_FORMAT);

    this.targets = {
      g0, g1, g2, prevG0, prevG1, initial, sets, indirect,
      all: [g0, g1, g2, prevG0, prevG1, indirect,
        ...[initial, ...sets].flatMap((s) => [s.x, s.n, s.lo, s.stats])],
    };
  }

  bg(layout, textures) {
    return this.device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.geomBuffer } },
        ...textures.map((t, i) => ({ binding: 2 + i, resource: t.createView() })),
      ],
    });
  }

  writeUniforms(camera) {
    const U = new Float32Array(UNIFORM_FLOATS);
    U.set(camera.viewProj, 0);
    // previous frame's matrix, for reprojection
    U.set(this.prevViewProj ?? camera.viewProj, 16);
    U.set(invert(camera.viewProj), 32);
    let o = 48;
    const v4 = (a, b, c, d) => { U[o++] = a; U[o++] = b; U[o++] = c; U[o++] = d; };
    const pos = camera.position;
    v4(pos[0], pos[1], pos[2], 1);
    v4(this.width, this.height, 1 / this.width, 1 / this.height);
    v4(LIGHT.position[0], LIGHT.position[1], LIGHT.position[2], 0);
    v4(LIGHT.intensity[0] * this.params.lightIntensity, LIGHT.intensity[1] * this.params.lightIntensity,
      LIGHT.intensity[2] * this.params.lightIntensity, LIGHT.radius);
    v4(this.params.exposure, this.params.giStrength, this.params.bounces, this.frame);
    v4(1, this.params.maxHistory, 0.25, this.params.confidenceCap);
    v4(this.params.initialSamples, this.params.spatialRadius, this.params.spatialSamples, 0.5);
    v4(0.1, this.params.giEnabled ? 1 : 0, SCENE.length, 7);
    v4(0, this.params.splitView ? 0.5 : 1.0, this.params.splitView ? 1 : 0, 0);
    this.device.queue.writeBuffer(this.uniformBuffer, 0, U);
  }

  pass(encoder, pipeline, group, views) {
    const p = encoder.beginRenderPass({
      colorAttachments: views.map((view) => ({
        view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 },
      })),
    });
    p.setPipeline(pipeline);
    p.setBindGroup(0, group);
    p.draw(3);
    p.end();
  }

  render(camera) {
    const device = this.device;
    const t = this.targets;
    const L = this.texLayouts;
    // Paused: keep the last presented frame and do not advance history.
    if (this.params.freeze) return;
    const encoder = device.createCommandEncoder();

    // history = last frame's final (spatial) reservoir; cur is this frame's
    // temporal output. The spatial pass writes back into the history set.
    const history = t.sets[this.historyIndex];
    const cur = t.sets[1 - this.historyIndex];

    this.writeUniforms(camera);

    const g0v = t.g0.createView();
    const g1v = t.g1.createView();
    const g2v = t.g2.createView();

    // 1. G-buffer
    this.pass(encoder, this.pipelines.gbuffer, this.bg(L[PASS_TEXTURES.gbuffer], []), [g0v, g1v, g2v]);

    // 2. Initial GI samples
    this.pass(encoder, this.pipelines.initial, this.bg(L[PASS_TEXTURES.initial], [t.g0, t.g1]),
      [t.initial.x.createView(), t.initial.n.createView(), t.initial.lo.createView(), t.initial.stats.createView()]);

    // 3. Temporal reuse: initial + history -> cur
    this.pass(encoder, this.pipelines.temporal,
      this.bg(L[PASS_TEXTURES.temporal], [t.g0, t.g1, t.initial.x, t.initial.n, t.initial.lo, t.initial.stats,
        history.x, history.n, history.lo, history.stats, t.prevG0, t.prevG1]),
      [cur.x.createView(), cur.n.createView(), cur.lo.createView(), cur.stats.createView()]);

    // 4. Spatial reuse: cur -> history
    this.pass(encoder, this.pipelines.spatial,
      this.bg(L[PASS_TEXTURES.spatial], [t.g0, t.g1, cur.x, cur.n, cur.lo, cur.stats]),
      [history.x.createView(), history.n.createView(), history.lo.createView(), history.stats.createView()]);

    // 5. Resolve / filter history -> indirect
    this.pass(encoder, this.pipelines.resolve,
      this.bg(L[PASS_TEXTURES.resolve], [t.g0, t.g1, t.g2, history.x, history.n, history.lo, history.stats]),
      [t.indirect.createView()]);

    // 6. Composite to the canvas
    const canvasView = this.context.getCurrentTexture().createView();
    this.pass(encoder, this.pipelines.composite, this.bg(L[PASS_TEXTURES.composite], [t.g0, t.g1, t.g2, t.indirect]), [canvasView]);

    // G-buffer -> prev G-buffer for next frame's reprojection.
    encoder.copyTextureToTexture({ texture: t.g0 }, { texture: t.prevG0 }, [this.width, this.height, 1]);
    encoder.copyTextureToTexture({ texture: t.g1 }, { texture: t.prevG1 }, [this.width, this.height, 1]);

    device.queue.submit([encoder.finish()]);
    this.prevViewProj = Float32Array.from(camera.viewProj);
    this.frame++;
  }

  resetHistory() {
    this.frame = 0;
    this.invalidateHistory();
  }

  // Clear the history reservoirs and previous G-buffer without touching the
  // frame counter (used when the camera moves mid-accumulation).
  invalidateHistory() {
    if (!this.targets) return;
    const encoder = this.device.createCommandEncoder();
    const t = this.targets;
    for (const set of [...t.sets, t.initial]) {
      for (const tex of [set.x, set.n, set.lo, set.stats]) {
        encoder.beginRenderPass({
          colorAttachments: [{
            view: tex.createView(), loadOp: "clear", storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
          }],
        }).end();
      }
    }
    for (const tex of [t.prevG0, t.prevG1]) {
      encoder.beginRenderPass({
        colorAttachments: [{
          view: tex.createView(), loadOp: "clear", storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        }],
      }).end();
    }
    this.device.queue.submit([encoder.finish()]);
  }
}
