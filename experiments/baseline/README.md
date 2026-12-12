# WebGPU hydraulic erosion

GPU-accelerated hydraulic erosion of a heightfield using WebGPU compute shaders
(WGSL) and a small vanilla-JavaScript browser harness. No build step, no
dependencies.

## Running

Serve this folder over HTTP and open it in a WebGPU-capable browser:

```sh
python -m http.server 8000
# then open http://localhost:8000/
```

`file://` will not work: ES modules and the `.wgsl` fetches need an HTTP origin.

## Design model: virtual pipes / shallow water

I chose the **virtual-pipe shallow-water** model (Mei, Decaudin & Hu,
*Fast Hydraulic Erosion Simulation and Visualization on GPU*, 2007) over
droplet-based particle erosion:

- It is field-based, so the whole state (water depth, flux, sediment, terrain)
  is a set of 2-D grids that map naturally onto storage buffers and compute
  dispatches.
- It gives a physically meaningful water layer with velocity, which is what
  makes the water overlay, the sediment capacity and the CFL analysis meaningful.
- It is conservative, so mass-balance diagnostics are a strong correctness check
  (droplet erosion is not mass-conserving by construction).
- It is stable and interactive at 128x128-256x256 on a GPU.

The trade-off is that shallow water needs a small timestep (explicit scheme) and
can produce thin-film artifacts, whereas droplets are cheaper for sharp
channels. The CFL clamp and the thermal pass mitigate this.

## Equations

State per cell: bed height $b$, water depth $d$, suspended sediment $s$,
outflow flux $f_{L,R,D,U}$ (volume/time) and velocity $\mathbf{v}$.

**1. Rain.** $d \leftarrow d + r\,\Delta t$.

**2. Pipe flux** (per face, $h = b + d$):

$$
f \leftarrow \max\left(0,\; f + g\,\Delta t\, d\,(h - h_{neighbour})\right)
$$

then all four outflows of a cell are scaled by

$$
K = \min\left(1,\; \frac{d/\Delta t}{f_L+f_R+f_D+f_U}\right)
$$

so a cell can never drain more water than it holds.

**3. Water depth** (conservative, closed walls):

$$
d \leftarrow d + \Delta t\left(\sum f_{in} - \sum f_{out}\right)
$$

**4. Velocity.** Face velocity is the net flux across a face divided by the mean
face depth; the cell velocity is the average of its two faces, clamped to
$\pm v_{max}$.

**5. Erosion / deposition.** With bed slope
$\nabla b$ and $\sin\alpha = |\nabla b|/\sqrt{1+|\nabla b|^2}$:

$$
C = K_c\,\sin\alpha\,|\mathbf{v}|\,d
$$

$$
C > s:\quad b \mathrel{-}= K_s (C-s)\Delta t,\quad s \mathrel{+}= K_s (C-s)\Delta t
$$

$$
C \le s:\quad b \mathrel{+}= \min\left(K_d (s-C)\Delta t,\; s\right),\quad
s \mathrel{-}= \text{same}
$$

**6. Sediment transport** - conservative first-order upwind advection:

$$
s \leftarrow s - \frac{\Delta t}{\Delta x}\left[(F_E-F_W)+(F_S-F_N)\right],
\qquad F = u_{face}\, s_{upwind}
$$

**7. Evaporation.** $d \leftarrow d\,\max(0, 1 - K_e\Delta t)$.

**8. Thermal slumping.** For each neighbour with $\Delta h = |h_c-h_n| > \tau$:

$$
m = \min\left(K_t\Delta t\,\frac{\Delta h-\tau}{4},\; \frac{\Delta h-\tau}{4}\right)
$$

is removed from the higher cell and added to the lower one. Both cells compute
the same $m$ from $|\Delta h|$, so the pass conserves terrain mass exactly.

**Boundary conditions.** Closed walls: fluxes through boundary faces are zero,
slope stencils clamp at the edge, and advective face fluxes vanish at the edge.
No water or sediment leaves the domain.

**CFL.** The explicit shallow-water scheme is stable for

$$
\mathrm{CFL} = \frac{\Delta t\,(|\mathbf{v}|_{max} + \sqrt{g\,d_{max}})}{\Delta x} \lesssim 1 .
$$

The UI displays it and an optional *Auto CFL clamp* lowers $\Delta t$ when it
exceeds 0.8.

## GPU pipeline

One simulation step is seven compute passes plus an optional diagnostics pass.
Square brackets show the ping-pong buffer being read -> written.

| # | Pass | Reads | Writes |
|---|------|-------|--------|
| 1 | `flux` | terrain, water, flux | flux' |
| 2 | `water` | water, flux' | water' |
| 3 | `velocity` | water', flux' | velocity |
| 4 | `erode` | terrain, water', sediment, velocity | terrain', sediment' |
| 5 | `transport` | sediment', velocity | sediment'' |
| 6 | `evaporate` | water' | water'' |
| 7 | `thermal` | terrain' | terrain'' |
| 8 | `diagnostics` (every 10 frames) | terrain'', water'', sediment'' | per-workgroup partials |

Ping-pong correctness: every pass reads `current` and writes `next`, then the
pair is swapped. Passes are dispatched in order within one command encoder, so
pass *n+1* reads exactly what pass *n* wrote. Terrain/water/sediment are swapped
twice per step (back to their original half); flux is swapped once.

```mermaid
flowchart LR
    T[(terrain)] --> F[flux]
    W[(water)] --> F
    FL[(flux)] --> F
    F -->|flux'| WA[water]
    W --> WA
    WA -->|water'| V[velocity]
    F -->|flux'| V
    V -->|v| E[erode]
    T --> E
    S[(sediment)] --> E
    E -->|terrain', sediment'| TR[transport]
    V --> TR
    TR -->|sediment''| EV[evaporate]
    WA -->|water'| EV
    EV -->|water''| TH[thermal]
    E -->|terrain'| TH
    TH -->|terrain''| D[diagnostics]
    EV --> D
    TR --> D
```

Rendering is a separate pass: a procedurally generated grid mesh (vertex index
arithmetic, no vertex buffer) is displaced by the heightfield, read from
`r32float` textures refreshed from the simulation buffers each frame (WebGPU's
default `maxStorageBuffersInVertexStage` is 0, so textures are used instead of
storage buffers in the vertex stage).

## Files

```
index.html            UI shell and controls
style.css
js/main.js            WebGPU init, UI wiring, main loop, GPU-vs-CPU validation
js/gpu-sim.js         buffers, ping-pong, pass schedule, readback
js/renderer.js        terrain/water rendering
js/camera.js          column-major mat4 helpers (WebGPU clip space)
js/cpu-reference.js  f64 reference solver + terrain generation (shared with Node)
js/validate.mjs       Node validation of the reference solver
shaders/common.wgsl   uniform block + helpers, prepended to every pass
shaders/*.wgsl        one file per pass (flux, water, velocity, erode,
                      transport, evaporate, thermal, diagnostics) + render
```

## Parameters (defaults)

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `dt` | 0.02 | timestep (s) |
| `rainRate` | 0.008 | water added per second |
| `capacity` ($K_c$) | 0.8 | sediment capacity coefficient |
| `erodeRate` ($K_s$) | 0.3 | erosion rate |
| `depositRate` ($K_d$) | 0.3 | deposition rate |
| `evaporation` ($K_e$) | 0.02 | evaporation per second |
| `thermalRate` ($K_t$) | 0.5 | thermal slumping rate |
| `talus` ($\tau$) | 0.004 | stable height difference between neighbours |
| `gravity` | 9.81 | gravity |
| `maxSpeed` | 8 | velocity clamp |
| `cellSize` | 1 | grid spacing |

All of these (except gravity/cell size) are exposed in the UI.

## Validation

### Executed: CPU reference (`node js/validate.mjs`)

```
PASS  determinism (20 steps, bitwise)        max|Δ| = 0
PASS  mass conservation (no rain/evap)       rel residual = 2.17e-15 (clamp loss 0.00e+0)
PASS  mass balance (rain/evap accounted)     rel residual = 2.84e-15
PASS  long-run stability (300 steps)         all values finite
PASS  CFL <= 1 throughout                    max CFL = 0.251
PASS  water depth bounded                    max depth = 0.1605
PASS  erosion produced sediment              sediment mass = 0.602
PASS  closed-wall water boundary             |Δwater| = 3.45e-13
INFO  CPU 64x64: 0.48 ms/step (50 steps)
INFO  CPU 256x256: 6.48 ms/step (5 steps)
8/8 checks passed.
```

The mass checks compare the total bed + water + sediment before and after a
run against the exact sources and sinks (rain, evaporation, non-negativity
clamps): the residual is at f64 round-off level, which confirms that the
erosion, transport, thermal and pipe passes are conservative.

### Executed: GPU vs CPU (in-browser harness)

The **Run 64x64 one-step comparison** button in the demo:

1. builds a deterministic 64x64 terrain and identical initial `water`,
   `sediment`, `flux` arrays (f32),
2. runs exactly one step on the GPU,
3. runs the f64 CPU reference on the *same* f32 inputs,
4. reports max |Δ| and RMS for terrain, water and sediment.

Stated tolerance: **max |Δ| ≤ 1e-3** (f32 GPU arithmetic vs f64 CPU arithmetic;
expected differences are ~1e-5 for one step). It also reports the CPU mass
balance residual for the same step.

### Not executed

- **No GPU or browser is available in this environment**, so the WGSL has not
  been compiled by a real WebGPU implementation and the in-browser comparison
  has not been run here. WGSL was checked structurally (balanced scopes, one
  entry point per pass, binding indices matching the JS bind groups) and by
  line-by-line comparison with the CPU reference, but shader compilation and
  the GPU-vs-CPU numbers must be reproduced in a browser.
- The WebGPU API calls (`copyBufferToTexture`, texture bindings, render pass)
  were likewise reviewed but not executed.

## Limitations

- Explicit scheme: stable only for CFL ≲ 1; very small water depths make the
  velocity estimate stiff, hence the depth guard and velocity clamp.
- First-order upwind transport is diffusive; sediment advection smears fine
  channels.
- The sediment non-negativity clamp removes a small amount of mass (reported).
- Evaporation is purely multiplicative; infiltration into the bed is not
  modelled.
- Thermal slumping operates on the bed only; deposited sediment is moved by
  water, not by slumping.
- Rendering is a single heightfield pass with a water tint, not a full water
  surface simulation.
- The CPU reference is O(N²) per pass in JS; it is meant for validation, not
  interactive use at large grids.
