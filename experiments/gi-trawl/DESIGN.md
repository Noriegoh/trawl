# Design notes

Internal design of the WebGPU GI demo. See `README.md` for the public summary,
the equations and the research adoption table.

## 1. Goals and constraints

* Self-contained WebGPU demo: `index.html`, vanilla ES modules, WGSL shaders,
  no build step, no dependencies.
* Correct direct lighting, at least one indirect bounce, colour bleeding and
  soft shadows/AO.
* Interactive camera and parameters, GI on/off/split comparison, diagnostics.
* Everything verifiable without a browser must be verified with node.

## 2. Module map

| File | Role |
| --- | --- |
| `src/layout.js` | Byte layout of GPU data + expected bindings (shared with checks) |
| `src/scene.js` | Primitive list, materials, light index; packing to the GPU layout |
| `src/math.js` | vec3 helpers, camera basis, orbit eye position |
| `src/renderer.js` | WebGPU device/pipelines/buffers/passes, uniform upload, reset |
| `src/controls.js` | Orbit/pan/zoom pointer controls |
| `src/main.js` | UI wiring, camera update, resize, stats, frame loop |
| `shaders/pathtrace.wgsl` | Compute pass: sampling, intersection, NEE, accumulation |
| `shaders/present.wgsl` | Render pass: bilateral denoise, view mode, tonemap, sRGB |
| `check.mjs` | CPU-side static + numerical verification |

## 3. Camera model

The camera is an orbit camera (`target`, `yaw`, `pitch`, `distance`) with a
vertical FOV of 50 degrees. No matrices are needed: `math.js` builds an
orthonormal basis `(right, up, forward)` and the shader generates rays as

```
ndc   = (2*(pixel + jitter)/resolution - 1, 1 - 2*(pixel.y + jitter.y)/resolution)
dir   = normalize(forward + right*ndc.x*tanHalfFov*aspect + up*ndc.y*tanHalfFov)
```

The aspect ratio is the backing-store width/height, so CSS upscaling (render
scale) does not distort the image.

## 4. Scene representation

Eleven primitives in one storage buffer, 64 bytes each:

```
struct Prim {              // byte offsets
  center:   vec3f,         //  0
  radius:   f32,           // 12   (sphere only)
  extent:   vec3f,         // 16   (box half extents)
  kind:     u32,           // 28   0 = box, 1 = sphere
  albedo:   vec3f,         // 32
  material: u32,           // 44   0 = diffuse, 1 = light
  emission: vec3f,         // 48
  pad:      f32,           // 60
};                         // 64
```

Boxes are intersected with the slab test (denominator guarded against 0),
spheres with the quadratic. The closest hit over all primitives wins. The
`lightIndex` uniform identifies the single sampled light.

## 5. Uniform block

112 bytes, written from JS with typed-array views (`layout.js` `U`):

```
vec2u resolution | u32 frameIndex | u32 sampleCount
vec3f camPos | f32 tanHalfFov | vec3f camForward | f32 aspect
vec3f camRight | u32 maxBounces | vec3f camUp | u32 spp
f32 lightIntensity | f32 exposure | u32 denoise | f32 splitPos
u32 giMode | u32 seed | u32 lightIndex | u32 primCount
```

`check.mjs` re-derives these offsets from the WGSL struct and fails on any
mismatch, so the JS writer and the shader cannot drift apart silently.

## 6. Passes and bindings

One command encoder per frame:

1. **Compute** `pathtrace.wgsl::main`, workgroup 8x8:
   `0 prims (storage, read)`, `1 accumFull (storage, rw)`,
   `2 accumDirect (storage, rw)`, `3 gbuffer (storage, rw)`,
   `4 uniforms`.
2. **Render** `present.wgsl::fsMain` (fullscreen triangle, no vertex buffers):
   `0 accumFull`, `1 accumDirect`, `2 gbuffer`, `3 uniforms`.

WebGPU inserts the required barriers between the two passes, so the fragment
pass reads the compute pass's output.

## 7. RNG

PCG hash, ported identically to JS in `check.mjs`:

```
pcg(v): state = v*747796405 + 2891336453
        word  = ((state >> ((state >> 28) + 4)) ^ state) * 277803737
        return (word >> 22) ^ word
```

Each pixel/sample seeds from `pcg(idx*1973 + pcg((frame*spp + s)*9277 + seed))`.
The RNG is consumed only through `rand(&state)` (pointer parameter), so the
sample streams are independent per pixel and reproducible.

## 8. Integrator

```
tracePath(origin, dir):
  radiance = 0; direct = 0; throughput = 1
  for bounce in 0..maxBounces:
    hit = nearest hit
    if miss: break
    if bounce == 0: gbuffer = (normal, hitDistance)
    if hit is light:
      if bounce == 0: radiance += Le; direct += Le   // camera-visible light
      break                                          // otherwise NEE covered it
    radiance += throughput * emission
    if bounce == 0: direct += emission                // emissive object
    if bounce == maxBounces: break
    dl = NEE(position, normal, albedo)                // samples the light surface
    radiance += throughput * dl
    if bounce == 0: direct += dl
    dir = cosineSample(normal); throughput *= albedo
    origin = position + normal*1e-3
```

No double counting: direct light is estimated only by NEE (plus camera-visible
emission); BSDF rays that hit the light add nothing. The emissive object is not
NEE-sampled, so its emission is added on any hit, including through bounces.

`accumFull` stores the whole estimator; `accumDirect` stores only the primary
vertex's direct term. The two are accumulated together, which gives the
GI on/off/split views for free and with identical noise characteristics.

## 9. Accumulation and reset semantics

`accum = accum + (x - accum)/n` (running mean). The host resets by setting
`sampleCount = 0`; the shader overwrites instead of averaging when `n == 1`, so
stale history is discarded without clearing buffers. Resets are triggered by
camera motion, light intensity, bounce count and samples-per-frame changes;
exposure, denoise, view mode and split position are display-only.

## 10. Denoiser and present

5x5 bilateral filter (radius 0 when disabled) with weights
`exp(-4|Δdepth|) * max(n·n0, 0)^16 * exp(-0.15 r²)`. Background pixels get
guide `(0,0,1, 1e4)` so they filter together and never mix with geometry. The
filtered value is selected per pixel from the full or direct buffer according
to `giMode` (on/off/split), then `exposure -> ACES -> sRGB` and written to the
canvas.

## 11. Why analytic primitives instead of a BVH

The corpus's WebGPU path tracer builds a CPU BVH ([Ef07af671d0]) because it
loads million-triangle glTF models. This demo has 11 primitives; a loop over 11
slab/quadratic tests is simpler, has no build step, no node buffer, and is
trivially portable. The BVH component is marked *partial* in the adoption
table rather than pretending it was implemented.

## 12. CPU validation strategy

`check.mjs` imports the same `scene.js`/`layout.js`/`math.js` the renderer uses
and ports the WGSL sampling/integration logic line by line. It verifies:

* **Static WGSL structure**: balanced delimiters, entry points, call targets
  declared before use, no recursion, known identifiers, `uf.*`/`prims[..].*`
  member names, bindings vs `layout.js`.
* **Layout**: WGSL struct offsets/sizes vs the JS constants.
* **Geometry**: analytic intersection cases.
* **Monte Carlo**: cosine distribution (mean `(2/3)n`, `E[cos]=2/3`), NEE vs an
  independent hemisphere estimator and the exact sphere-light irradiance,
  occluder shadows, white furnace energy, colour bleeding.
* **Post-processing**: running average, bilateral edge preservation, tonemap.
* **End to end**: determinism and 1/sqrt(N) convergence of a low-resolution CPU
  render.

It validates the algorithm; it cannot validate WGSL compilation or GPU
execution, which are explicitly listed as not executed in the README.

## 13. WebGPU portability notes

Used: storage buffers, uniform buffers, one compute pass and one render pass,
fullscreen triangle, PCG integer math, pointer parameters for the RNG.

Avoided deliberately: ray-query extension, bindless descriptor indexing,
workgroup shared memory, storage textures, timestamp queries, atomics,
recursion, dynamic-length loops over unbounded data.

The renderer checks the device's actual limits at startup and surfaces them in
the diagnostics panel, and clamps the backing resolution so three rgba32float
accumulation buffers stay within the default 128 MB storage-buffer binding
limit.

## 14. What a browser run would add

Compiling both shaders (the main unknown), visual tuning of exposure and the
denoiser radius, real frame timings, and a GPU-vs-CPU image comparison. The
code is structured so those are the only remaining unknowns: the data layout,
the algorithm and the scene are all verified on the CPU.
