# WebGPU GI demo - path tracing with temporal accumulation and denoising

A self-contained WebGPU global-illumination demo: a storage-buffer path tracer in
WGSL with next-event estimation, progressive temporal accumulation and an
edge-aware spatial denoiser, plus a GI on/off/split comparison, an interactive
parameter panel and live diagnostics.

The design was grounded in a trawl research run over five papers (see
[Research grounding](#research-grounding)); every component taken from - or
rejected against - that run's proposal is recorded in
[Proposal adoption](#proposal-adoption).

## Running

No build step and no dependencies. Serve the directory over HTTP and open
`index.html` in a WebGPU-capable browser (recent Chrome/Edge; Safari and
Firefox support varies by version):

```sh
cd experiments/gi-trawl
python -m http.server 8000     # or any static file server
# open http://localhost:8000/
```

The WGSL files are fetched at runtime, so opening `index.html` from `file://`
will not work.

## Technique choice and why it is current

**Chosen: path tracing with temporal accumulation and denoising** - exactly one
of the five allowed modern techniques.

* Path tracing is the reference formulation of global illumination: it needs no
  precomputation, handles arbitrary dynamic geometry and lights, and produces
  colour bleeding and soft shadows/AO as a natural consequence of one indirect
  bounce.
* The corpus contains a working **WebGPU** path tracer with WGSL compute, a
  CPU-built BVH and OpenPBR shading (`P414`, evidence [Ef07af671d0]). Its
  measurements ([Ed89c3f6288]) also show why accumulation + denoising are
  mandatory at interactive rates: 100 spp at 512x512 takes 0.79-2.32 s.
* Progressive accumulation is exactly how that renderer reaches usable images
  (it accumulates samples over frames), and the corpus's evaluation methodology
  - a converged reference and RMSE ([Ed8a90453a1]) - is what this demo's CPU
  checks mirror.
* The chosen denoiser is a depth/normal-guided bilateral filter over the
  accumulated radiance. SVGF-style temporal variance and a-trous filtering were
  *not* adopted because the corpus contains no SVGF evidence and none of it
  could be validated without a browser (see Proposal adoption).

The other candidate techniques were considered and rejected for this demo:
radiance cascades has full mechanics only for 2D ([Eea2f39c33e], [Eba4b7ad5d2])
and no 3D/WebGPU implementation in the corpus (3D RC is abstract-only,
[Eb351ca93bd]); ReSTIR/MIS has no corpus support ([E0c84d3394e] only lists it as
related work); irradiance probes and cone tracing have no corpus evidence at
all. Path tracing is the technique with direct WebGPU evidence.

## Scene

An open-fronted Cornell-style room (11 analytic primitives):

* ground plane (large flat box, top at `y = 0`), back/left/right walls, ceiling
* three pillar/box occluders casting soft shadows
* a pedestal with a **red emissive sphere** (colour-bleeding source)
* a **white spherical light** (the single light source)

Rays are intersected analytically (slab test for boxes, quadratic for spheres)
rather than through a BVH - with 11 primitives, brute force is cheaper than
traversal bookkeeping.

## Pipeline

```
                 JS (main.js / controls.js / renderer.js)
                 -----------------------------------------
   pointer / wheel / UI sliders  ->  camera basis + params
                                            |
                                            v
                 +--------------------------+--------------------------+
                 |  GPU frame (one command encoder, two passes)        |
                 |                                                     |
                 |  [compute] shaders/pathtrace.wgsl                    |
                 |    per pixel: 1..4 samples                          |
                 |      primary ray -> analytic scene intersection     |
                 |      direct: next-event estimation to the sphere    |
                 |              light + visible emission               |
                 |      indirect: cosine-sampled bounce, up to N       |
                 |      fold into running mean (accumFull)            |
                 |      direct-only image  (accumDirect)              |
                 |      primary normal+depth guide (gbuffer)          |
                 |                                                     |
                 |  [render] shaders/present.wgsl                       |
                 |    5x5 bilateral filter (depth/normal weighted)     |
                 |    GI on / off / split selection                    |
                 |    exposure -> ACES tonemap -> sRGB -> canvas       |
                 +-----------------------------------------------------+
```

Bindings (group 0): compute `0 prims, 1 accumFull, 2 accumDirect, 3 gbuffer,
4 uniforms`; fragment `0 accumFull, 1 accumDirect, 2 gbuffer, 3 uniforms`.
Accumulation resets whenever the camera, light intensity, bounce count or
sample count changes; the first sample after a reset overwrites the stale
history (`n == 1` branch), so no buffer clears are needed.

## Equations

Rendering equation for the Lambertian surfaces used here:

```
L_o(x, w_o) = L_e(x, w_o) + ∫_Ω  f_r(x, w_i, w_o) · L_i(x, w_i) · cos θ_i dω_i
f_r = albedo / π
```

Path estimator with running throughput `T`:

```
⟨L⟩ = Σ_b T_b · (L_e,b + ⟨L_direct,b⟩),      T_b = Π_{k<b} albedo_k
```

Cosine-weighted bounce sampling (`p(ω) = cos θ / π`) makes the throughput
update simply `T *= albedo`.

Next-event estimation for the sphere light (area sampling, `p_A = 1/(4πr²)`):

```
G(x, y)  = cos θ_x · cos θ_y / |x - y|²
⟨L_direct⟩ = (albedo/π) · L_e · G / p_A
            = (albedo/π) · L_e · G · 4πr²
```

Progressive accumulation with the reset-overwrite branch:

```
C_n = C_{n-1} + (X_n - C_{n-1}) / n,   n = 1  =>  C_1 = X_1
```

Bilateral denoiser weights (depth `d`, normal `n`, pixel distance):

```
w_j = exp(-σ_d |d_j - d_0|) · max(n_j · n_0, 0)^σ_n · exp(-σ_s ‖p_j - p_0‖²)
```

Tonemap: `ACES(x) = clamp((x(2.51x + 0.03)) / (x(2.43x + 0.59) + 0.14))`, then
exposure and the sRGB transfer function.

## Parameters

| Control | Range | Default | Effect |
| --- | --- | --- | --- |
| GI view | on / off / split | on | indirect included, direct only, or side-by-side with a divider |
| Split at | 0.1-0.9 | 0.5 | divider position in split view |
| Exposure | 0.1-4 | 1 | linear exposure before the tonemap |
| Light | 0-3 | 1 | scales the sphere light's emitted radiance |
| Bounces | 0-4 | 2 | indirect path segments (0 = direct only) |
| Samples/frame | 1-4 | 1 | path samples accumulated per pixel per frame |
| Render scale | 0.5-1 | 1 | canvas backing-store scale (CSS upscales) |
| Bilateral denoise | on/off | on | enables the 5x5 edge-aware filter |

Camera: left-drag orbit, right-drag (or shift-drag) pan, wheel zoom, "Reset
camera" button. Rays per pixel per frame are `spp · (1 + 2·bounces)` (primary +
one indirect + one shadow ray per bounce).

## Diagnostics and determinism

* Live frame time (rAF interval, smoothed), FPS, accumulated spp, rays per
  pixel, render resolution, adapter identity and the **actual device limits**.
* Determinism: there are no atomics or cross-pixel writes; each pixel/sample
  gets a PCG hash of `(pixel, sample, seed)`, so a fixed sequence of settings
  reproduces the same image. The CPU port is verified deterministic in
  `check.mjs`.
* Offline reference checks: `node check.mjs` (29 checks, see below).

## Measured results

Only CPU-side results could be measured here; no GPU was executed.

`node check.mjs` - **29/29 checks passed** (latest run):

| Metric | Value |
| --- | --- |
| Direct-lighting mean, NEE estimator (200k samples) | 0.16421 |
| Direct-lighting mean, independent hemisphere estimator | 0.16571 |
| White-furnace escape fraction (albedo 1, env 1, 40 bounces) | 0.9519 |
| Colour-bleed delta RGB near the red emitter | 0.1000 / 0.0093 / 0.0033 |
| 24x18 CPU render mean, GI on | 0.4710 |
| 24x18 CPU render mean, direct only | 0.3788 |
| Mean abs. difference, 32 vs 64 spp | 0.0688 |
| Mean abs. difference, 64 vs 128 spp | 0.0530 |

Interpretation: the two independent direct-light estimators agree to 0.9%; the
furnace test conserves energy (every escaping path contributes exactly 1, and
95% escape within 40 bounces); the emissive sphere raises red indirect light by
roughly 10x more than green/blue; GI adds 24% to the mean image energy; and the
sample-to-sample error drops 23% between the two doubling intervals, as
expected from 1/sqrt(N) convergence.

No GPU frame times, images or comparisons are reported because no browser or
GPU was available in this environment (see below).

## Verification: what was executed vs not

**Executed locally:**

* `node check.mjs` - 29 static/numerical checks:
  * WGSL static lint (balanced delimiters, entry points, declared-before-use
    calls, no recursion, unknown call targets, `uf.*` and `prims[..].*` member
    names)
  * WGSL struct layouts re-derived and compared against `src/layout.js`
  * binding declarations compared against the renderer's expected layout
  * scene sanity and the primitive packing round-trip
  * analytic ray/box and ray/sphere cases
  * camera basis / FOV ray generation
  * Monte Carlo: cosine-hemisphere distribution, NEE vs hemisphere estimator,
    occluder shadows, white furnace, colour bleeding
  * accumulation arithmetic, bilateral weights, tonemap monotonicity
  * determinism and low-resolution convergence of the CPU port
* `node --check` on every JS module (ES module syntax).

**Not executed (no browser, GPU or WGSL toolchain available here):**

* WGSL compilation and WebGPU validation on real hardware
* rendering the demo, screenshot or visual inspection
* GPU frame timings / timestamp queries
* GPU-vs-CPU image comparison at any resolution
* cross-browser (Chrome/Safari/Firefox) testing
* the ablations in the research experiment plan (cascade levels, MIS vs
  disjoint, denoiser variants, ReSTIR baselines)

The WGSL was written to the portable spec subset (no ray query, no bindless,
no workgroup memory, explicit types, no recursion) and reviewed by hand, but it
has **not** been compiled by a WGSL implementation.

## Limitations

* Accumulation is progressive only while the view is static; there is no
  temporal reprojection, so moving the camera restarts accumulation and shows
  1-spp noise during motion.
* The path tracer is diffuse-only (Lambertian), one light, analytic primitives;
  no specular/glossy transport, no texture mapping, no BVH.
* The sphere light is sampled uniformly over its surface (unbiased, but higher
  variance than visible-cone sampling); no MIS between light and BSDF sampling
  (BSDF hits on the light are discarded, NEE is the sole direct estimator).
* The denoiser is a single bilateral pass over the accumulated image, not a
  temporal SVGF; it can overblur at silhouettes despite depth/normal weights.
* No ambient term: the GI-off view is direct light + emission only.
* No firefly clamp, no OIDN, no ReSTIR, no radiance cascades, no probe grid.
* The room's open front means the background is black outside the geometry.
* Resolution is capped at ~2.2M pixels so three rgba32float accumulation
  buffers stay inside the default 128 MB storage-buffer binding limit.

## Proposal adoption

The trawl proposal (`runs/gi/design_brief.md`) describes a large hybrid. The
task allows exactly one modern technique and this environment has no browser,
so the table records what was adopted, partially adopted or rejected, and why.
`basis` values are interpreted as instructed: *reported finding* = sourced,
*cross-paper synthesis* = trawl inference, *hypothesis* = unverified.

| Proposal component | Status | Reason | Evidence |
| --- | --- | --- | --- |
| 1. Sparse world-space cascade | rejected | Not selected: 3D cascade mechanics are abstract-only and the only detailed cascade paper is 2D; no 3D/WebGPU implementation or validation is possible here. | [Eb351ca93bd] [Ed1abe4294a] |
| 2. Hierarchical interval sampler | rejected | Depends on the cascade; the merge equations are demonstrated in 2D only, with a four-direction output that cannot express 3D specular/diffuse transport as-is. | [Eea2f39c33e] [Eba4b7ad5d2] [E59a1f7be85] |
| 3. Storage-buffer BVH path tracer | partial | Adopted the WebGPU compute path tracer with WGSL storage buffers, PCG RNG and progressive accumulation; the BVH is replaced by brute-force analytic intersection because the scene has 11 primitives. | [Ef07af671d0] [Ed89c3f6288] |
| 4. Reservoir and MIS layer | rejected | No corpus support for reservoir/MIS mechanics; pairwise MIS between deterministic cascade quadrature and reservoirs is unproven, and ReSTIR is not required by the task. | [E0c84d3394e] [E7fe5c4045d] |
| 5. SVGF-style denoiser | partial | Adopted a depth/normal-guided bilateral spatial denoiser over accumulated radiance; SVGF's temporal variance estimation and a-trous passes were not adopted because the corpus evaluates no denoiser and none of it could be validated without a browser. | [Ed89c3f6288] [Efce081a0c1] |
| 6. WebGPU resource layout | partial | Adopted fixed bind groups, storage buffers and runtime adapter-limit checks; the ping-pong cascade textures are not applicable without a cascade. | [Ef07af671d0] [Eea2f39c33e] |

Adopted / partial / rejected: **0 / 3 / 3**.

Design choices taken from the research (with evidence) versus my own
synthesis:

* **Corpus:** WebGPU compute path tracing with a CPU-built scene and storage
  buffers is viable ([Ef07af671d0]); progressive accumulation is how it becomes
  usable ([Ed89c3f6288]).
* **Corpus:** evaluate against a converged reference with an error metric
  rather than by eye ([Ed8a90453a1], [E0c84d3394e]).
* **Corpus:** cascade artifacts (overblur, checkerboard, bloom-like
  over-amplification, temporal instability) are real and are why a cascade was
  not attempted blind ([Ed1abe4294a], [E23b130c79a], [Efce081a0c1]).
* **Synthesis (not covered by the research):** the bilateral filter weights,
  the split-view comparison, the specific scene, the reset-overwrite
  accumulation trick, and the analytic-primitive decision are this demo's own
  design; the corpus has no SVGF paper and no 3D RC implementation details.

## Research grounding

Trawl run: `runs/gi` (1 research round, 5 sub-questions, 18 evidence items
from 5 sources, 2 papers abstract-only). Papers used: `P783` Split Radiance
Cascades (abstract only), `P414` WebGPU/OpenPBR path tracer (full text),
`Pee` Holographic Radiance Cascades (full text), `Pbb` Unity RC comparison
(full text), `P64` wavelet radiance caching (abstract only).
