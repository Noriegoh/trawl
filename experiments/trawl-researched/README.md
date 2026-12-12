# WebGPU Hydraulic Erosion

A self-contained, GPU-accelerated hydraulic erosion simulation for a heightfield
using WebGPU compute shaders (WGSL) and vanilla JavaScript. No build step, no
dependencies: serve the directory statically and open `index.html` in a WebGPU
browser.

The simulation model is **virtual pipes / shallow water** (grid based), with
five compute passes per step: flux, water, erosion/deposition, thermal
slumping, and sediment advection. A CPU reference implementation mirrors the
GPU passes for validation.

---

## 1. Research grounding (what the corpus did and did not provide)

This implementation was produced with a research corpus from a *trawl* run on
"Advanced GPU-Based Hydraulic erosion simulation". The corpus was read before
design, and its honest bottom line is:

> **No paper in the corpus documents a complete GPU hydraulic-erosion
> simulator.** The closest work is abstract-only, so there is no published
> algorithm, equation set, or benchmark to reproduce.

What the corpus contains, and how relevant it is to this task:

| Paper | Relevance | What it actually contributes | Evidence |
| --- | --- | --- | --- |
| Real-Time Simulation of Hydraulic Erosion Based on Soil and Water Conservation Theory | closest, but abstract only | Real-time terrain hydraulic erosion using position-based fluids (PBF) and volume-map fluid-solid interaction; reports splash, vertical incision, lateral erosion and sedimentation. | [E20e36588d3] |
| Numerical Simulation of 3D Full Hydraulic Jumps Using a GPU-Based SPH Model | adjacent | GPU-accelerated SPH for hydraulic *jumps* (not erosion); reports up to 12x GPU acceleration over parallel CPU. | [E5827260bf4] |
| Clogging at Pore Scale and Pressure Induced Erosion | adjacent | Pore-scale LBM-DEM erosion; adhesion dominates clogging and cohesion is secondary; a critical pressure for erosive bursts scales as `Pcrit = K * Ldep / D`. | [E3b61638fe0], [E031e31f566] |
| Effect of Stokes number on erosion on Pelton buckets | adjacent | Sediment Stokes number controls the particle spatial distribution; a uniform mean-diameter assumption under-predicts impacts at geometric features. | [E6c1b92321c], [E15d8607990] |
| Hydrograph peak-shaving using a graph-theoretic algorithm ... | excluded | Stormwater controller placement; erosion is only a downstream motivation. | [E371a66a07b] |
| Next-Generation Hydraulic Fracture Optimization Enabled by AI and GPU-Based Simulation | excluded | Hydraulic *fracturing* and reservoir forecasting. | [E970e233bf7] |

The corpus's own confidence in any integrated GPU-erosion design is **low**.
This README therefore separates:

* **[corpus]** - something an evidence ID actually supports, and
* **[synthesis]** - a decision, equation, or constant from my own knowledge or
  engineering judgement, not from the corpus.

### Where the research was genuinely useful

* **[corpus]** Erosion is naturally split into entrainment, transport and
  deposition, with deposition on flat/concave areas: "splash erosion, vertical
  incision erosion, lateral erosion, sedimentation" [E20e36588d3]. This is the
  decomposition used by the erosion and sediment passes.
* **[corpus]** Detachment needs the driving force to overcome a resisting one:
  erosive bursts are triggered only once hydraulic pressure overcomes adhesion
  [E3b61638fe0], [E031e31f566]. This motivates the explicit
  **detachment threshold** in the capacity law (`criticalSpeed`).
* **[corpus]** Sediment size/distribution matters: a mean-diameter assumption
  under-predicts impact at geometric features, and Stokes number controls the
  distribution [E6c1b92321c], [E15d8607990]. This is why the README treats the
  single-fraction sediment model as a known simplification (see Limitations).
* **[corpus]** GPU speedups from a different solver do **not** transfer: the
  12x figure is for SPH hydraulic jumps [E5827260bf4], not for a grid erosion
  solver, so no speedup is claimed here.
* **[corpus]** The controller-placement and hydraulic-fracturing papers are not
  components of an erosion simulator [E371a66a07b], [E970e233bf7] and are not
  used.

### Where I fell back on my own knowledge

* **[synthesis]** The virtual-pipe/shallow-water equations, the upwind sediment
  transport, the semi-discrete thermal relaxation, the capacity law's
  `sqrt(excess speed)` form, all constants (`CAPACITY_SCALE`, `MAX_EROSION`,
  `CELL_SIZE = 0.5 m`), and the GPU ping-pong scheduling. The corpus did not
  contain a usable equation set (the closest paper was abstract-only).
* **[synthesis]** The choice of a grid model over a particle model, justified
  in section 3.

---

## 2. Repository layout

```
.
├── index.html                 UI shell (canvas, controls, HUD, validation panel)
├── js/
│   ├── app.js                 browser controller: clock, UI, GPU-vs-CPU button
│   ├── config.js              shared constants, parameter definitions, uniforms
│   ├── gpuPipeline.js         WebGPU buffers, bind groups, compute/render encoding
│   ├── renderer.js            canvas / swap-chain setup
│   ├── wgslLoader.js          fetches common.wgsl + each pass (no build step)
│   ├── cpuReference.js        CPU mirror of all five passes
│   ├── gridState.js           grid state layout (fp32 / fp64 storage)
│   ├── terrainGrid.js         deterministic terrain generation
│   ├── stateIO.js             pack/unpack for GPU upload and readback
│   ├── compare.js             per-field GPU-vs-CPU error metric (shared)
│   └── diagnostics.js         mass-conservation and CFL accounting
├── shaders/
│   ├── common.wgsl            Params uniform + shared helpers
│   ├── flux.wgsl              pass 1: virtual-pipe flux
│   ├── water.wgsl             pass 2: water balance + velocity
│   ├── erosion.wgsl           pass 3: capacity-driven erosion/deposition
│   ├── thermal.wgsl           pass 4: talus relaxation
│   ├── sediment.wgsl          pass 5: conservative upwind advection
│   └── display.wgsl           terrain + water rendering (vertex + fragment)
└── validate/
    ├── validate.mjs           CPU reference checks      (node)
    ├── check-shaders.mjs      static WGSL consistency    (node)
    └── check-modules.mjs      browser module checks      (node)
```

---

## 3. Model choice: virtual pipes (not droplet-based)

The task allows **virtual pipes / shallow water** or **droplet-based particle
erosion**. The corpus's closest paper is particle-based (PBF with volume-map
fluid-solid interaction [E20e36588d3]) **[corpus]**, but only at abstract level:
no equations, no GPU claim, no resolution or speedup.

**Chosen: virtual pipes / shallow water. [synthesis]**

Justification:

1. **It maintains a water layer, which the task explicitly requires** ("water
   layer (height and velocity/flux)"). A droplet model tracks particles that
   deposit and disappear, giving no persistent depth field, no evaporation or
   infiltration semantics, and no water overlay to render.
2. **Its pass structure is exactly the required pipeline**: a flux pass, a water
   balance pass, an erosion/deposition pass, an evaporation/infiltration term,
   and a thermal pass. Each maps to one compute dispatch.
3. **It is fully local**: every pass reads only a cell and its four neighbours,
   so no neighbour search or spatial hash is needed. That keeps both the GPU
   code and the CPU reference simple enough to validate exactly.
4. **It is deterministic** given the same inputs and operations, so a CPU
   reference can be compared cell-by-cell.

The particle/PBF route the corpus describes would require neighbour search,
constraint projection, and a volume map; it is a legitimate alternative, but
the corpus gives no reproducible detail and no GPU evidence for it, and it does
not naturally provide the water-depth field the task asks for.

---

## 4. Governing equations

Notation: `dx` cell size (m), `A = dx^2` cell area, `d` water depth (m),
`h` terrain height (m), `q` face discharge (m^3/s), `s` suspended sediment
depth (m), `dt` timestep (s).

### 4.1 Virtual-pipe flux (pass 1)

For each cell and each of its four faces, with `eta = h + d` the water surface:

```
q_face = A * g * (eta_i - eta_neighbour) / dx    if eta_i > eta_neighbour
q_face = 0                                      otherwise
```

This is the shallow-water momentum balance in pipe form (`dh/dt = -div q`,
`dq/dt = -A g grad eta`). The four outflows of a cell are then rescaled if their
sum exceeds the water available in the step:

```
if (qL + qR + qT + qB) > d * A / dt:  q *= (d * A / dt) / (qL + qR + qT + qB)
```

### 4.2 Water balance and velocity (pass 2)

```
d' = d + R*dt + (inflow - outflow)*dt/A - e*dt - min(i*dt, d)
```

with `R` rain rate (m/s), `e` evaporation (1/s), `i` infiltration (m/s). The
depth-averaged velocity uses the two opposing face discharges:

```
u = ( (qR(i) - qL(i)) + (qR(i-1)) - (qL(i+1)) ) / (2 * d * dx)
v = ( (qB(i) - qT(i)) + (qB(i-n)) - (qT(i+n)) ) / (2 * d * dx)
speed = hypot(u, v)
```

which is the discharge per unit width divided by depth: zero on flat water,
non-zero under a slope.

### 4.3 Erosion / deposition (pass 3)

```
excess   = max(speed - vc, 0)                 vc = detachment threshold (m/s)
capacity = C * Kc * sqrt(excess) * dx         C  = capacity scale, Kc = erosion strength
rate     = 1 if capacity > s else Kd          Kd = deposition coefficient
delta    = (capacity - s) * rate * dt
delta    = min(delta, maxErosion, h)          if delta > 0  (erosion)
delta    = max(delta, -s)                     if delta < 0  (deposition)
h' = h - delta,   s' = s + delta
```

`h + s` is invariant under this pass. The `sqrt(excess)` form is a shear-like
capacity law **[synthesis]**; the threshold idea is **[corpus]**
[E3b61638fe0], [E031e31f566].

### 4.4 Sediment advection (pass 4)

Conservative, first-order upwind transport in gather form:

```
conc(i)  = s(i) / d(i)
donR(i)  = qR(i) * dt * conc(i) / A
donB(i)  = qB(i) * dt * conc(i) / A
(rescale donR, donB by s(i)/(donR+donB) if their sum exceeds s(i))
s'(i)    = s(i) - donR(i) - donB(i) + donR(i-1) + donB(i-n)
```

Every face has exactly one donor and one receiver, so total load is invariant
up to floating-point rounding.

### 4.5 Thermal slumping (pass 5)

For each horizontal/vertical neighbour pair `(i, j)`:

```
move(a, b) = sign(a-b) * max(|a-b| - tan(talusAngle)*dx, 0) * 0.5 * thermalRate
h'(i) = h(i) - move(i,i+1) - move(i,i+n) + move(i-1,i) + move(i-n,i)
```

Both cells of a pair derive the same move from the immutable input, so the
update is deterministic and conserves bed volume.

---

## 5. GPU pipeline

All five dispatches are encoded into a **single compute pass** per step, with
four `storage` buffers of `n*n` `vec4<f32>`:

* `A`, `C`, `D` - state `(h, d, s, speed)`
* `B` - flux `(qL, qR, qT, qB)`

```mermaid
flowchart LR
    subgraph step["one simulation step (single compute pass)"]
        direction LR
        F["1 flux<br/>A -> B"] --> W["2 water<br/>A, B -> C"]
        W --> E["3 erosion<br/>C -> C (in place)"]
        E --> T["4 thermal<br/>C -> D"]
        T --> S["5 sediment<br/>D, B -> A"]
    end
    A1[("A: state")] --> F
    B1[("B: flux")] --> W
    S --> A2[("A: state<br/>(next step)")]
    A2 -.-> F
    A2 --> DISP["display pass<br/>(render)"]
```

**Synchronization.** The dispatches are ordered inside one compute pass; the
WebGPU specification guarantees that storage-buffer writes from one dispatch
are visible to later dispatches in the same pass. The ping-pong arrangement
makes every dispatch read and write *different* buffers, so there is no
read/write hazard:

| pass | reads | writes |
| --- | --- | --- |
| flux | A | B |
| water | A, B | C |
| erosion | C | C (each invocation touches only its own cell) |
| thermal | C | D |
| sediment | D, B | A |

Because one step ends with the newest state back in `A`, the schedule is only
transparent for an **even number of steps**; `encodeStep` therefore always runs
pairs and reports how many steps actually ran. This is a real correctness detail,
not a formality: with an odd count the display would read a stale buffer.

Workgroups are `8x8x1`, dispatched `ceil(n/8)` times in each dimension, with a
bounds check in every shader for the tail.

---

## 6. Parameters

Interactive (sidebar):

| Parameter | Symbol | Default | Range | Unit |
| --- | --- | --- | --- | --- |
| Grid size | `n` | 256 | 32-512 | cells |
| Rain rate | `R` | 0.008 | 0-0.05 | m/s |
| Erosion strength | `Kc` | 0.5 | 0-2 | - |
| Detachment threshold | `vc` | 0.05 | 0-0.5 | m/s |
| Deposition | `Kd` | 0.4 | 0-2 | - |
| Evaporation | `e` | 0.01 | 0-0.2 | 1/s |
| Infiltration | `i` | 0.004 | 0-0.1 | m/s |
| Timestep | `dt` | 0.05 | 0.005-0.2 | s |
| Thermal slumping | - | 0.02 | 0-0.2 | - |
| Talus angle | - | 38 | 15-60 | deg |

Fixed constants: `dx = 0.5 m`, `g = 9.81 m/s^2`, capacity scale `0.01`,
`maxErosion = 0.002 m/step`.

---

## 7. Numerical care

* **CFL / timestep control.** The free-surface gravity-wave speed
  `sqrt(g*d)` is the fastest signal in the flux equation, so the Courant number
  is `c = sqrt(g*d)*dt/dx`. The HUD shows `c` live and warns when `c > 1`.
  At default parameters `c ~ 0.16` (validated: max depth 0.263 m over 100 steps).
  A per-cell outflow cap (`q_total <= d*A/dt`) additionally guarantees the
  explicit depth update cannot go negative.
* **Boundary conditions.** Domain edges are closed walls: no flux leaves the
  grid (a cell only computes a face flux if the neighbour exists). This makes
  the water balance closed and checkable: `dV = rain - evaporation -
  infiltration`.
* **Ping-pong synchronization.** See section 5: distinct read/write buffers per
  dispatch, single pass, even-step pairing.
* **Mass diagnostics.** The HUD accumulates a source/sink budget (rain exactly;
  evaporation and infiltration from the wet fraction of the last snapshot) and
  reports the residual between stored water and that budget relative to the
  accumulated input. The residual is therefore an approximate indicator that
  also absorbs the wet-fraction approximation; `validate/validate.mjs` performs
  the exact balance with the sink terms switched off.
* **Determinism.** Gather-style passes (sediment, thermal) compute every
  neighbour contribution from the immutable input, so results do not depend on
  thread or iteration order.

### Known numerical caveat

The per-cell **outflow cap** rescales the four face fluxes of one cell. Because
the cap is applied per cell, the two cells sharing a face may rescale it
differently, so the flux is only *pairwise conservative while the cap is
inactive*. The cap is a stability safeguard; its water loss is exactly what the
mass diagnostic measures. The validation test with rain/evaporation/
infiltration off shows conservation to `2.3e-14` when the cap is inactive.

---

## 8. Validation

### 8.1 What was executed

All three scripts were run locally with Node.js v26 (`node` is installed).
No GPU or browser was available.

```
node validate/validate.mjs        # 20/20 checks passed
node validate/check-shaders.mjs    # all checks passed (static only)
node --experimental-vm-modules validate/check-modules.mjs   # all checks passed
```

**CPU reference (`validate/validate.mjs`), 20/20:**

| Group | Checks |
| --- | --- |
| determinism | two runs agree bit-for-bit |
| stability | finite after 200 steps; non-negative `h`, `d`, `s`; stable validation scene |
| conservation | erosion conserves `h+s`; advection conserves total load; thermal conserves bed volume; flux+water conserve water with sources off (`rel 2.3e-14`); water balance with rain matches the rain input (`rel 5.6e-15`) |
| CFL | `c < 1` over 100 steps (max `c = 0.161`) |
| precision | fp32 storage vs fp64 reference: relative error `h 9.0e-8`, `d 2.9e-5`, `s 9.3e-5` after one step |
| unit checks | flat water: zero flux and zero velocity; walls: zero flux; outflow cap respected; slope: positive velocity; no erosion below the detachment threshold; thermal move antisymmetric and zero below the talus threshold; terrain actually changes (`max |dh| = 2.3e-2 m`) |

**Static WGSL checks (`validate/check-shaders.mjs`):** balanced
braces/parentheses, ASCII only; every `P.<field>` exists in `Params`; every
non-pad field is used; the uniform struct is 16 fields / 64 bytes as packed; each
pass's bindings match the bind-group layout that `gpuPipeline.js` builds (count,
order, access mode); every declared binding is used; the display shader has
vertex and fragment entry points.

**Browser module checks (`validate/check-modules.mjs`):** every `js/*.js`
parses as an ES module; every relative import resolves; every imported name is
exported by its target; every `getElementById` id exists in `index.html` or is
created dynamically; every `index.html` asset reference exists.

### 8.2 GPU-vs-CPU comparison (harness delivered, not executed here)

The GPU comparison is implemented in two places and applies the same metric
(`js/compare.js`):

* the **"Validate vs CPU" button** in the demo: uploads a 64x64 scene, runs two
  GPU steps, runs two CPU steps on the identical input, reads back the GPU
  state and reports per-field max/RMS/relative error; and
* `compareStates(gpu, cpu)`, shared by the button and by any script.

**Tolerance: `1e-3`** on the relative metric `max|gpu-cpu| / max|cpu|` per
field. This is justified by the measured fp32-vs-fp64 floor of ~`1e-4`
(dominated by `s`), leaving an order of magnitude for FMA contraction and
summation-order differences between WGSL and JS. A pass-level bug produces
O(1) errors, so the tolerance is still discriminating.

**This was not executed**: the environment has no GPU, and Node exposes no
`navigator.gpu`.

### 8.3 What could not be executed

* The WGSL was **not compiled or run**. There is no GPU, no browser, and no WGSL
  compiler (naga) available offline. It was validated by careful review plus
  the static checks in 8.1; semantic errors that only a compiler would catch
  remain possible.
* The display shader and the interactive demo were **not rendered**.
* GPU speedup was **not measured** (and none is claimed; the corpus's 12x is for
  a different SPH workload [E5827260bf4]).

---

## 9. Limitations

* **No GPU execution in this environment.** The compute path is unverified at
  runtime; only the CPU reference and static checks ran. This is the main
  caveat on every GPU claim in this document.
* **Model fidelity.** The flux law is inviscid: there is no Manning/bed
  friction, so velocities are depth-averaged estimates rather than
  drag-limited flow. Friction is a natural next parameter.
* **Empirical erosion law.** The capacity law and its constants are
  calibration choices, not derived from the corpus or from first principles.
* **Single sediment fraction.** One grain size is carried. The corpus indicates
  that size distribution (Stokes number) changes where material is deposited
  and impacts [E6c1b92321c], [E15d8607990]; multi-fraction transport with
  Stokes-dependent settling would be the honest next step.
* **No pore-scale closure.** The corpus's pore-scale critical-pressure relation
  [E3b61638fe0] is used only as conceptual motivation for a threshold; it is not
  implemented or upscaled.
* **Explicit scheme.** Stable only while the CFL condition holds; the UI warns
  rather than sub-stepping automatically.
* **Outflow-cap conservation loss** (section 7).
* **Wetting/drying** is handled only by skipping cells with `d <= 1e-5`.
* **Rendering** is a simple height-gradient normal with Lambert shading and a
  depth/speed water tint; no shadowing or ambient occlusion.

---

## 10. Running

The demo needs a static server (ES modules and `fetch` do not work from
`file://`) and a WebGPU-capable browser (Chrome/Edge 113+):

```powershell
python -m http.server 8000
# then open http://localhost:8000/
```

Controls: play/pause, reset, grid-size slider, rain/erosion/threshold/
deposition/evaporation/infiltration/timestep/thermal/talus sliders, and a
"Validate vs CPU" button. The HUD shows fps, step count, max depth, stored
water, the water-balance residual, and the live CFL number.
