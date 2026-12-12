# WebGPU hydraulic erosion simulation - shared task

Implement an advanced, GPU-accelerated hydraulic erosion simulation for a
heightfield using WebGPU (WGSL compute shaders) and a small browser harness.

## Requirements

1. **Self-contained browser demo**: `index.html` + JavaScript modules + WGSL
   shaders. No build step and no external dependencies. It must run from any
   static file server.
2. **GPU simulation pipeline** using compute shaders with ping-pong storage
   buffers or textures:
   - water layer (height and velocity/flux),
   - erosion/deposition and sediment transport,
   - evaporation/infiltration,
   - thermal/slumping pass.
3. **Choose and justify one model**: virtual pipes / shallow water, or
   droplet-based particle erosion. Implement at least 2-3 distinct compute
   passes.
4. **Interactive controls**: grid size, rain rate, erosion strength,
   deposition, evaporation, timestep, reset, play/pause. Render the terrain to
   a WebGPU canvas with shading and a water overlay.
5. **Numerical care**: explicit CFL/time-step handling, mass-conservation
   diagnostics, boundary conditions, and correct ping-pong buffer
   synchronization.
6. **CPU reference implementation** for a small grid (e.g. 64x64) used to
   validate one GPU step against the CPU result with a stated tolerance, plus
   a mass-balance check.
7. **README.md**: design, equations, pipeline diagram, parameters, validation
   results, and limitations.

## Constraints

- Do not modify files outside your assigned directory.
- Do not use network access, and do not read research artifacts unless
  explicitly assigned.
- Vanilla JavaScript only (no npm dependencies); WGSL for GPU code.
- If WebGPU cannot run in this environment, still deliver correct code plus
  the CPU reference validation, and state exactly what was not executed.
- Do not create git commits.
