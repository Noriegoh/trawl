# ReSTIR GI - WebGPU global illumination demo

Real-time one-bounce (optionally two-bounce) global illumination with
**ReSTIR GI**: spatiotemporal reservoir resampling of indirect-light samples.
Vanilla JavaScript + WGSL, no build step, no dependencies.

## Technique and why it is current

**ReSTIR GI** (spatiotemporal reservoir resampling for global illumination) is
the extension of ReSTIR's weighted reservoir sampling (WRS) from direct lights
to *indirect* light samples. A per-pixel reservoir holds one indirect sample
`(q, n_q, L_o, \hat p, wSum, M)`. Each frame a small number of fresh samples is
generated, then merged with the reprojected previous-frame reservoir (temporal
reuse) and with neighbouring reservoirs (spatial reuse). Because the reservoir
keeps only `M` summary statistics, hundreds of effective samples are combined at
the cost of a handful of rays per pixel.

Why it is a current approach (as of 2026): reservoir reuse is what production
real-time renderers build on today - Unreal Engine 5's Lumen radiance cache,
NVIDIA RTX GI / RTXDI, and the follow-up literature (ReSTIR GI, ReSTIR GI++
2023, path reuse, neural denoising hybrids from 2023-2025). It needs no
precomputed probes, handles dynamic scenes, and degrades gracefully to a noisy
image when the ray budget is cut, which makes it the natural modern GI choice
for a WebGPU demo.

Alternatives considered: radiance cascades (excellent for 2D/pixel-art GI, more
complex to build), path tracing with temporal accumulation (simpler but needs
many more rays for the same quality), voxel/SDF cone tracing (needs an SDF
representation), and SH irradiance probes (fast but low-frequency).

## Pipeline

```mermaid
flowchart LR
    A[G-buffer<br/>position, normal, albedo] --> B[Initial GI samples<br/>cosine bounce + second hit<br/>+ area light + emission]
    B --> C[Temporal ReSTIR<br/>reproject history<br/>validate + merge]
    H[(History<br/>reservoirs)] --> C
    C --> D[Spatial ReSTIR<br/>neighbour merge]
    D --> E[Resolve<br/>RIS estimate + edge-aware blur]
    E --> F[Composite<br/>direct + AO + GI<br/>ACES + sRGB]
    A --> F
    G[(Previous<br/>G-buffer)] --> C
    D --> H
```

Passes (all fullscreen triangles, `draw(3)`):

| pass | shader | output | textures |
|---|---|---|---|
| G-buffer | `gbuffer.wgsl` | g0 position/depth, g1 normal/flag, g2 albedo/emission | 0 |
| initial samples | `gi_initial.wgsl` | reservoir x/n/Lo/stats | 2 |
| temporal reuse | `temporal.wgsl` | temporally merged reservoir | 12 |
| spatial reuse | `spatial.wgsl` | spatially merged reservoir | 6 |
| resolve | `resolve.wgsl` | filtered indirect radiance | 7 |
| composite | `composite.wgsl` | canvas (ACES + sRGB) | 4 |

Reservoirs are stored in four `rgba16float` textures (`x`, `n`, `Lo`, `stats`)
and ping-ponged between two sets; the previous frame's set is the history.

## Equations

Cosine-weighted bounce, Lambert BRDF and area-light estimator (all in
`shaders/`):

- Bounce direction: $p(\omega)=\frac{\cos\theta}{\pi}$
- Target function: $\hat p(q)=\mathrm{lum}(L_i(q))\,\cos\theta$
- RIS weight: $w=\frac{\hat p(q)}{p(\omega)}=\pi\,\mathrm{lum}(L_i)$
- Reservoir: $W=\frac{wSum}{M\,\hat p(x)}$
- Final estimate (cosine cancels): $\hat E=\frac{wSum}{M}\cdot\frac{L_i}{\mathrm{lum}(L_i)}$
- Outgoing radiance: $L_o=\frac{\rho}{\pi}\hat E$
- Reusing a reservoir at another pixel: $w'=\frac{\hat p_{now}}{\hat p_{src}}\,wSum$
- Area light (small disc of radius $r$, direction sampled in the cone
  $\theta_{max}=\arcsin(r/d)$, shadow ray for the visible fraction $V$):
  $L_o^{direct}=\frac{\rho}{\pi}\frac{I\cos\theta}{d^2}V$
- Merge (streaming WRS): $wSum \mathrel{+}= w$, $M \mathrel{+}= m$, accept if $u\cdot wSum < w$

## Scene

Ground plane, back wall, three boxes/pillars, one tall block and a coloured
**emissive sphere** (orange), plus one area light. The red and blue pillars and
the green box make the colour bleeding visible on the ground and walls.

## Interaction

- drag: orbit, shift+drag or right-drag: pan, wheel: zoom
- `G`: toggle GI, `B`: split view (left GI, right no GI), `R`: reset history,
  `V`: run the GPU-vs-CPU G-buffer check (logs to the console)
- Panel: exposure, light intensity, GI strength, GI on/off, side-by-side,
  initial samples, bounces (1 or 2), spatial samples, spatial radius, max
  history, pause, reset.

## Diagnostics

- HUD: frame time and fps, resolution, samples/px, indirect rays/px, M cap, frame.
- Deterministic GPU/CPU check (`V`): the G-buffer is deterministic (no RNG), so
  a readback of position/normal is compared pixel-for-pixel against a CPU ray
  trace of the same camera (`js/gpu_check.js`).
- Convergence/energy check on the CPU (`check/cpu_check.mjs`).

## Parameters (uniforms)

| uniform | meaning |
|---|---|
| `viewProj`, `prevViewProj`, `invViewProj` | camera matrices for reprojection |
| `resolution` | pixel size and its reciprocal |
| `lightPos`, `lightColor` | light position, intensity (rgb) and radius (w) |
| `params0` | exposure, GI strength, bounce count, frame index |
| `params1` | reconnection shift, M cap, light radius, confidence cap |
| `params2` | initial samples, spatial radius, spatial samples, normal threshold |
| `params3` | depth threshold, GI enabled, primitive count, seed |
| `params4` | history valid, split x, split enabled, tone map mode |

## Measured results (executed)

All of the following were executed in this environment.

**GPU validation** (headless Microsoft Edge with the SwiftShader WebGPU
adapter, driven over the DevTools protocol by `check/headless_probe.mjs`):

- All six WGSL shader modules compile with no errors
  (`shaderModule.getCompilationInfo()`), and all render pipelines are created
  without validation errors.
- The deterministic GPU-vs-CPU G-buffer check (`V` in the page, `?check=1` for
  automation): **1802 sampled pixels, 0 hit/miss mismatches, 1586 hits on both
  sides, max relative depth error 4.8e-4** (fp16 storage precision). The CPU
  reference traces the same rays with `intersectScene` in `js/scene.js`.
- The demo renders the scene with visible colour bleeding; the side-by-side
  mode (`B`) shows GI on the left half and no GI on the right.
- Frame time: about 0.5-1 fps at 694x440 on SwiftShader. This is software
  rasterisation and says nothing about real-GPU performance, so no hardware
  numbers are claimed.

**CPU checks** (`node check/cpu_check.mjs`, 31 checks) and WGSL lint
(`node check/wgsl_lint.mjs`):

- WGSL static lint (7 shaders): balanced delimiters, declared types/functions,
  contiguous bindings, no duplicate declarations, no reserved identifiers,
  no ambiguous operator mixing.
- Cross-language RNG constants match between `js/rng.js` and `common.wgsl`;
  PCG output is well distributed over 16 buckets with 16000 draws.
- The RIS estimator converges to a known analytic integral (mean within 8% of
  the exact value) and the importance target lowers variance versus uniform
  selection.
- Direct lighting matches the analytic inverse-square value; shadow rays are
  occluded by the occluder they start behind; primary rays hit the scene; the
  packed geometry is flat, finite and matches the scene; camera matrices
  round-trip and give depth in [0,1].
- Convergence of the reservoir pipeline in `js/reservoir.js` (exact CPU mirror
  of the WGSL merge/reuse rules, 64 pixels, 1 initial + 2 spatial samples per
  frame):

| frame | mean estimate | variance |
|---|---|---|
| 1 | 47371.9 | 3.03e8 |
| 4 | 47392.8 | 1.13e8 |
| 8 | 47544.3 | 5.11e7 |
| 16 | 48286.2 | 2.63e7 |
| 23 | 48510.7 | 1.81e7 |

The mean is stable while the variance drops **16.7x** from frame 1 to frame 23:
that is temporal reuse working. The large absolute magnitude is expected (the
light subtends a tiny solid angle, so the cone estimator's reciprocal pdf is
large); only relative values are meaningful.

## What was NOT executed

- **Real-GPU rendering and timing.** The renderer ran only on the SwiftShader
  software adapter, so no hardware frame times, and no comparison at 1080p.
- **Visual inspection by a human.** Screenshots were captured and inspected,
  but the noise level at low sample counts was not tuned interactively.
- **Safari / Firefox.** WebGPU support there was not tested; only Chromium
  (Edge) was used.

## Files

```
index.html            entry page
style.css             UI styling
js/main.js            WebGPU setup, input, render loop
js/renderer.js        passes, textures, bind groups, uniforms
js/camera.js          orbit camera
js/mat4.js            column-major matrix math
js/rng.js             PCG hash/RNG (mirrored in WGSL)
js/scene.js           scene, materials, CPU intersection, direct lighting
js/shader.js          WGSL loader (fetch in browser, fs in node)
js/ui.js              parameter panel and HUD
js/gpu_check.js       GPU vs CPU G-buffer readback check
js/reservoir.js       CPU mirror of the reservoir pipeline (used by the checks)
shaders/common.wgsl   shared structs, RNG, intersection, reservoir helpers
shaders/gbuffer.wgsl  primary visibility
shaders/gi_initial.wgsl  initial GI samples
shaders/temporal.wgsl   temporal reuse
shaders/spatial.wgsl    spatial reuse
shaders/resolve.wgsl    filtering and RIS estimate
shaders/composite.wgsl  direct + AO + GI + tone mapping
check/cpu_check.mjs   31 CPU checks
check/wgsl_lint.mjs   static WGSL lint
check/headless_probe.mjs  drives a headless browser over CDP (dev tool)
check/render.png      screenshot of the running demo (headless, SwiftShader)
check/render-split.png  side-by-side GI | no-GI screenshot
```

## Limitations

- One-bounce GI by default (a second bounce is optional); no multi-bounce path reuse.
- Simple box/sphere analytic intersection instead of a BVH; fine for this scene
  size but not scalable.
- No denoiser; residual noise is reduced by a 3x3 edge-aware blur only. At 1
  initial sample the image is visibly noisy.
- The direct-light penumbra uses the small-disc approximation (cosine constant
  across the light disc), not an exact area-light integral.
- Spatial reuse reads the current frame only (no spatiotemporal neighbour shift).
- The composite AO is a few-ray hemisphere estimate, not a full ambient-occlusion solution.
- Reservoirs are stored as fp16, which can bias very bright samples.
- ReSTIR reuse is biased in the classic sense (correlated samples, no pairwise
  MIS between temporal and spatial passes); the M-cap limits the error.

## Running

Serve the folder statically (the repo's `experiments/serve.mjs` works):
`node experiments/serve.mjs experiments/gi-baseline 8765`, then open
`http://127.0.0.1:8765/` in a WebGPU-capable browser (Chromium 113+ / Edge 113+
was used here; Safari 26+ and Firefox Nightly expose WebGPU too).

Automated validation:

```
node check/cpu_check.mjs        # CPU-side checks + WGSL lint
node check/wgsl_lint.mjs        # WGSL lint only
node check/headless_probe.mjs http://127.0.0.1:8765/?check=1 20 "document.getElementById('status').textContent"
```
