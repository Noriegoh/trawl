// Shared GPU data layout constants.
//
// This module is the single source of truth for the byte layout of the data
// uploaded to the GPU. It is imported by the renderer AND by the CPU-side
// check script (check.mjs), which re-derives the layout from the WGSL struct
// declarations and fails if they disagree.
//
// See the `Prim` and `Uniforms` structs in shaders/pathtrace.wgsl and
// shaders/present.wgsl.

// ---------------------------------------------------------------------------
// Prim: 16 floats / 64 bytes per primitive.
// ---------------------------------------------------------------------------
export const PRIM_STRIDE_FLOATS = 16;
export const PRIM_STRIDE_BYTES = 64;

// Field offsets in floats.
export const PRIM = Object.freeze({
  center: 0,
  radius: 3,
  extent: 4,
  kind: 7,
  albedo: 8,
  material: 11,
  emission: 12,
  pad: 15,
});

// ---------------------------------------------------------------------------
// Uniforms: 112 bytes.
// ---------------------------------------------------------------------------
export const UNIFORM_BYTES = 112;

// Byte offsets.
export const U = Object.freeze({
  resolution: 0,
  frameIndex: 8,
  sampleCount: 12,
  camPos: 16,
  tanHalfFov: 28,
  camForward: 32,
  aspect: 44,
  camRight: 48,
  maxBounces: 60,
  camUp: 64,
  spp: 76,
  lightIntensity: 80,
  exposure: 84,
  denoise: 88,
  splitPos: 92,
  giMode: 96,
  seed: 100,
  lightIndex: 104,
  primCount: 108,
});

// ---------------------------------------------------------------------------
// Expected bind group entries (must match the @group(0) @binding(n)
// declarations in the WGSL files).
// ---------------------------------------------------------------------------
export const TRACE_BINDINGS = Object.freeze([
  { binding: 0, name: 'prims', access: 'storage-read' },
  { binding: 1, name: 'accumFull', access: 'storage-read-write' },
  { binding: 2, name: 'accumDirect', access: 'storage-read-write' },
  { binding: 3, name: 'gbuffer', access: 'storage-read-write' },
  { binding: 4, name: 'uf', access: 'uniform' },
]);

export const PRESENT_BINDINGS = Object.freeze([
  { binding: 0, name: 'accumFull', access: 'storage-read' },
  { binding: 1, name: 'accumDirect', access: 'storage-read' },
  { binding: 2, name: 'gbuffer', access: 'storage-read' },
  { binding: 3, name: 'uf', access: 'uniform' },
]);

// GI display modes.
export const GI_OFF = 0;
export const GI_ON = 1;
export const GI_SPLIT = 2;
