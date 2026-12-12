# WebGPU global illumination - shared task

Implement an advanced real-time global illumination (GI) demo for a 3D scene
using WebGPU (WGSL shaders + a small JavaScript harness).

## Requirements

1. **Self-contained browser demo**: `index.html` + JavaScript modules + WGSL
   shaders. No build step and no external dependencies. Must run from a static
   file server.
2. **3D scene** with at least a ground plane, several occluders (boxes/pillars),
   one light source, and one colored emissive object so color bleeding is
   observable.
3. **Modern GI technique** - choose exactly one and justify it as a current
   approach:
   - radiance cascades,
   - ReSTIR / ReSTIR GI (spatiotemporal reservoir resampling),
   - path tracing with temporal accumulation and denoising,
   - voxel / SDF cone tracing (Lumen-style),
   - irradiance or radiance probes with spherical harmonics.
4. **Lighting correctness**: direct lighting must be correct; GI must add at
   least one indirect bounce including color bleeding and soft shadows or
   ambient occlusion.
5. **Interaction**: camera controls, parameter UI (exposure, light intensity,
   ray/probe count, bounces, GI on/off), and a toggle or side-by-side view with
   GI disabled for comparison.
6. **Diagnostics**: frame time, rays per pixel or probe count, and a
   deterministic check where feasible (GPU vs a CPU reference for a small
   resolution, or convergence/energy-conservation over frames).
7. **README.md**: technique choice and why it is current, pipeline diagram,
   equations, parameters, measured results, limitations, and exactly what was
   not executed.

## Constraints

- Do not modify files outside your assigned directory.
- Do not use network access, and do not read research artifacts unless
  explicitly assigned.
- Vanilla JavaScript only (no npm dependencies); WGSL for GPU code.
- WebGPU is available in the test browser, but you may not have browser access:
  still deliver correct code plus any CPU-side checks, and state exactly what
  you executed versus not.
- Do not create git commits.
