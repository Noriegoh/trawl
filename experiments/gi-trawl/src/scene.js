// Scene definition shared by the WebGPU renderer (uploaded as a storage
// buffer) and by the CPU-side numerical checks (check.mjs), so both run
// against exactly the same geometry and materials.
//
// The scene is an open-fronted Cornell-style room with a ground plane,
// pillars / boxes as occluders, one spherical white light and one red
// emissive sphere on a pedestal (the colour-bleeding source).

import { PRIM, PRIM_STRIDE_FLOATS } from './layout.js';

export const KIND_BOX = 0;
export const KIND_SPHERE = 1;

export const MATERIAL_DIFFUSE = 0;
export const MATERIAL_LIGHT = 1;

export function buildScene() {
  const prims = [];

  const box = (center, half, albedo = [0.75, 0.75, 0.75], emission = [0, 0, 0]) => {
    prims.push({
      center,
      radius: 0,
      extent: half,
      kind: KIND_BOX,
      albedo,
      material: MATERIAL_DIFFUSE,
      emission,
    });
    return prims.length - 1;
  };

  const sphere = (center, radius, albedo = [0, 0, 0], emission = [0, 0, 0], material = MATERIAL_DIFFUSE) => {
    prims.push({
      center,
      radius,
      extent: [0, 0, 0],
      kind: KIND_SPHERE,
      albedo,
      material,
      emission,
    });
    return prims.length - 1;
  };

  // Room shell (the front, +z, is open so the camera can see inside).
  box([0, -0.1, -2], [6, 0.1, 6], [0.75, 0.72, 0.68]); // ground plane (top at y = 0)
  box([0, 2, -5], [6, 2.1, 0.1], [0.72, 0.72, 0.72]); // back wall
  box([-5, 2, -2], [0.1, 2, 4], [0.72, 0.72, 0.72]); // left wall
  box([5, 2, -2], [0.1, 2, 4], [0.72, 0.72, 0.72]); // right wall
  box([0, 4.1, -2], [6, 0.1, 4], [0.7, 0.7, 0.7]); // ceiling

  // Occluders / pillars.
  box([0.8, 1.0, -2.5], [0.3, 1.0, 0.3], [0.65, 0.65, 0.65]);
  box([-0.8, 0.6, -1.2], [0.25, 0.6, 0.25], [0.8, 0.8, 0.8]);
  box([1.8, 0.45, -3.8], [0.6, 0.45, 0.6], [0.55, 0.55, 0.6]);

  // Pedestal + red emissive sphere (colour-bleeding source).
  box([-2.2, 0.3, -3.2], [0.5, 0.3, 0.5], [0.8, 0.8, 0.8]);
  const emissiveIndex = sphere([-2.2, 1.0, -3.2], 0.45, [0.15, 0.02, 0.01], [3.0, 0.28, 0.1]);

  // White spherical light.
  const lightIndex = sphere([1.2, 3.4, -1.8], 0.32, [0, 0, 0], [30, 30, 30], MATERIAL_LIGHT);

  return { prims, lightIndex, emissiveIndex };
}

// Pack primitives into the GPU layout described by src/layout.js.
export function packPrims(prims) {
  const buffer = new ArrayBuffer(prims.length * PRIM_STRIDE_FLOATS * 4);
  const f = new Float32Array(buffer);
  const u = new Uint32Array(buffer);
  prims.forEach((p, i) => {
    const o = i * PRIM_STRIDE_FLOATS;
    f[o + PRIM.center + 0] = p.center[0];
    f[o + PRIM.center + 1] = p.center[1];
    f[o + PRIM.center + 2] = p.center[2];
    f[o + PRIM.radius] = p.radius;
    f[o + PRIM.extent + 0] = p.extent[0];
    f[o + PRIM.extent + 1] = p.extent[1];
    f[o + PRIM.extent + 2] = p.extent[2];
    u[o + PRIM.kind] = p.kind;
    f[o + PRIM.albedo + 0] = p.albedo[0];
    f[o + PRIM.albedo + 1] = p.albedo[1];
    f[o + PRIM.albedo + 2] = p.albedo[2];
    u[o + PRIM.material] = p.material;
    f[o + PRIM.emission + 0] = p.emission[0];
    f[o + PRIM.emission + 1] = p.emission[1];
    f[o + PRIM.emission + 2] = p.emission[2];
    f[o + PRIM.pad] = 0;
  });
  return buffer;
}
