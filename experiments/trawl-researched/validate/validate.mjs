// CPU reference validation. Runnable with node (no dependencies):
//   node validate/validate.mjs
//
// Checks, on a 64x64 grid unless stated otherwise:
//   1. determinism          two identical runs agree bit-for-bit
//   2. finiteness           no NaN/Inf after many steps
//   3. mass conservation    pair passes (erosion, sediment, thermal) conserve
//                           the quantities they must; total water is accounted
//                           for by rain minus evaporation/infiltration
//   4. CFL                  the reported Courant number stays below 1
//   5. precision floor      fp32 storage vs fp64 reference error (this is the
//                           tolerance the GPU comparison is judged against)
//   6. pass-level checks    each pass is exercised in isolation
//
// What this does NOT do: run the WGSL shaders. There is no GPU in this
// environment (node has no navigator.gpu), so the GPU path is validated only
// by the in-browser "Validate one step" button.

import { GridState } from '../js/gridState.js';
import { initialTerrain, validationTerrain } from '../js/terrainGrid.js';
import {
  makeContext,
  stepCPU,
  fluxPass,
  waterPass,
  erosionPass,
  sedimentPass,
  thermalPass,
  pairMove,
} from '../js/cpuReference.js';
import { defaultParams, courantNumber, CELL_SIZE } from '../js/config.js';

let failures = 0;
const results = [];

function check(name, ok, detail) {
  results.push({ name, ok, detail });
  if (!ok) failures++;
  const mark = ok ? 'PASS' : 'FAIL';
  console.log(`[${mark}] ${name}${detail ? ' - ' + detail : ''}`);
}

function makeState(n, seed = 4242) {
  const st = new GridState(n, Float64Array);
  st.h.set(initialTerrain(n, seed));
  // A little rain water and a little suspended load so every pass is active.
  for (let i = 0; i < n * n; i++) {
    st.d[i] = 0.002 + 0.001 * ((i * 7) % 5);
    st.s[i] = 1e-5 * ((i * 13) % 3);
  }
  return st;
}

function diff(a, b) {
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
  return max;
}

// -- 1. determinism ----------------------------------------------------------
{
  const n = 64;
  const p = makeContext(defaultParams(), n);
  const a = makeState(n);
  const b = makeState(n);
  for (let k = 0; k < 10; k++) {
    stepCPU(a, p);
    stepCPU(b, p);
  }
  check(
    'deterministic: two runs agree bit-for-bit',
    diff(a.h, b.h) === 0 && diff(a.d, b.d) === 0 && diff(a.s, b.s) === 0,
    `max |dh| = ${diff(a.h, b.h)}`,
  );
}

// -- 2. finiteness over a long run -------------------------------------------
{
  const n = 64;
  const p = makeContext(defaultParams(), n);
  const st = makeState(n);
  for (let k = 0; k < 200; k++) stepCPU(st, p);
  const finite = (arr) => arr.every((v) => Number.isFinite(v));
  const nonNegative = (arr) => arr.every((v) => v >= 0);
  check(
    'finite after 200 steps (no NaN/Inf)',
    finite(st.h) && finite(st.d) && finite(st.s) && finite(st.speed),
  );
  check(
    'non-negative depths, heights, loads',
    nonNegative(st.h) && nonNegative(st.d) && nonNegative(st.s),
  );
}

// -- 3a. erosion conserves h + s ---------------------------------------------
{
  const n = 64;
  const p = makeContext(defaultParams(), n);
  const st = makeState(n);
  fluxPass(st, p);
  waterPass(st, p);
  const before = st.bedPlusLoad();
  erosionPass(st, p);
  const after = st.bedPlusLoad();
  check(
    'erosion pass conserves h + s',
    Math.abs(after - before) <= 1e-9 * Math.max(1, Math.abs(before)),
    `sum(h+s): ${before.toFixed(6)} -> ${after.toFixed(6)}`,
  );
}

// -- 3b. sediment advection conserves total load -----------------------------
{
  const n = 64;
  const p = makeContext(defaultParams(), n);
  const st = makeState(n);
  for (let k = 0; k < 5; k++) stepCPU(st, p); // build up a real load
  const before = st.sedimentVolume();
  sedimentPass(st, p);
  const after = st.sedimentVolume();
  check(
    'sediment advection conserves total load',
    Math.abs(after - before) <= 1e-9 * Math.max(1, Math.abs(before)),
    `sum(s): ${before.toExponential(6)} -> ${after.toExponential(6)}`,
  );
}

// -- 3c. thermal pass conserves bed volume -----------------------------------
{
  const n = 64;
  const p = makeContext(defaultParams(), n);
  const st = makeState(n);
  const before = st.terrainVolume();
  thermalPass(st, p);
  const after = st.terrainVolume();
  check(
    'thermal pass conserves bed volume',
    Math.abs(after - before) <= 1e-9 * Math.max(1, Math.abs(before)),
    `sum(h): ${before.toFixed(6)} -> ${after.toFixed(6)}`,
  );
}

// -- 3d. water balance -------------------------------------------------------
// With no rain and no evaporation/infiltration, the flux/water pair must
// conserve water exactly (every face moves water from one cell to another).
{
  const n = 64;
  const params = defaultParams();
  params.rainRate = 0;
  params.evaporation = 0;
  params.infiltration = 0;
  const p = makeContext(params, n);
  const st = makeState(n);
  const before = st.waterVolume();
  for (let k = 0; k < 20; k++) {
    fluxPass(st, p);
    waterPass(st, p);
  }
  const after = st.waterVolume();
  const rel = Math.abs(after - before) / Math.max(before, 1e-12);
  check(
    'flux+water conserve water with rain/evap/infiltration off',
    rel <= 1e-9,
    `sum(d): ${before.toExponential(6)} -> ${after.toExponential(6)} (rel ${rel.toExponential(2)})`,
  );
}

// -- 4. CFL ---------------------------------------------------------------
{
  const n = 64;
  const params = defaultParams();
  const p = makeContext(params, n);
  const st = makeState(n);
  let maxDepth = 0;
  let maxCfl = 0;
  for (let k = 0; k < 100; k++) {
    stepCPU(st, p);
    for (let i = 0; i < st.d.length; i++) maxDepth = Math.max(maxDepth, st.d[i]);
    maxCfl = Math.max(maxCfl, courantNumber(maxDepth, params));
  }
  check(
    'CFL < 1 over 100 steps at default parameters',
    maxCfl < 1,
    `max depth ${maxDepth.toFixed(5)} m, max CFL ${maxCfl.toFixed(3)}, dt ${params.dt} s, dx ${CELL_SIZE} m`,
  );
}

// -- 5. precision floor: fp32 storage vs fp64 reference ----------------------
// The GPU stores each pass output as fp32. Running the same algorithm with
// Float32Array state and with Float64Array state, and comparing after one
// step, measures the rounding floor that the GPU-vs-CPU tolerance must
// accommodate.
{
  const n = 64;
  const p = makeContext(defaultParams(), n);
  const seedState = makeState(n);
  const f32 = new GridState(n, Float32Array);
  for (const k of ['h', 'd', 's', 'speed']) f32[k].set(seedState[k]);
  const f64 = new GridState(n, Float64Array);
  for (const k of ['h', 'd', 's', 'speed']) f64[k].set(seedState[k]);
  stepCPU(f32, p);
  stepCPU(f64, p);
  const relOf = (a, b) => {
    let max = 0;
    let scale = 0;
    for (let i = 0; i < a.length; i++) {
      max = Math.max(max, Math.abs(a[i] - b[i]));
      scale = Math.max(scale, Math.abs(b[i]));
    }
    return max / Math.max(scale, 1e-6);
  };
  const relH = relOf(f32.h, f64.h);
  const relD = relOf(f32.d, f64.d);
  const relS = relOf(f32.s, f64.s);
  const floor = Math.max(relH, relD, relS);
  check(
    'fp32-vs-fp64 one-step error below 1e-4 (GPU tolerance)',
    floor < 1e-4,
    `rel err h ${relH.toExponential(2)}, d ${relD.toExponential(2)}, s ${relS.toExponential(2)}`,
  );
}

// -- 6a. flux pass: zero on flat water, no outflow at walls -------------------
{
  const n = 32;
  const p = makeContext(defaultParams(), n);
  const st = new GridState(n, Float64Array);
  st.h.fill(5);
  st.d.fill(0.01);
  fluxPass(st, p);
  let flatMax = 0;
  for (let i = 0; i < n * n; i++) flatMax = Math.max(flatMax, st.fluxL[i], st.fluxR[i], st.fluxT[i], st.fluxB[i]);
  let wall = 0;
  for (let y = 0; y < n; y++) {
    wall = Math.max(wall, st.fluxL[y * n], st.fluxT[y]);
    wall = Math.max(wall, st.fluxR[y * n + n - 1], st.fluxB[(n - 1) * n + y]);
  }
  check('flux pass: zero outflow on flat water', flatMax === 0, `max flux ${flatMax}`);
  check('flux pass: no outflow through domain walls', wall === 0, `max wall flux ${wall}`);
}

// -- 6b. flux cap: a cell never exports more water than it holds ------------
{
  const n = 32;
  const p = makeContext(defaultParams(), n);
  const st = new GridState(n, Float64Array);
  st.h.fill(5);
  st.d.fill(0.001);
  st.h[16 * n + 16] = 20; // a tall spike surrounded by lower cells
  fluxPass(st, p);
  const i = 16 * n + 16;
  const total = st.fluxL[i] + st.fluxR[i] + st.fluxT[i] + st.fluxB[i];
  const maxRate = (st.d[i] * CELL_SIZE * CELL_SIZE) / p.dt;
  check(
    'flux cap: outflow <= available water / dt',
    total <= maxRate * (1 + 1e-12),
    `outflow ${total.toExponential(3)} vs cap ${maxRate.toExponential(3)}`,
  );
}

// -- 6c. velocity: zero on flat water, positive on a slope ------------------
{
  const n = 32;
  const p = makeContext(defaultParams(), n);
  const flat = new GridState(n, Float64Array);
  flat.h.fill(5);
  flat.d.fill(0.02);
  fluxPass(flat, p);
  waterPass(flat, p);
  let flatSpeed = 0;
  for (let i = 0; i < n * n; i++) flatSpeed = Math.max(flatSpeed, flat.speed[i]);

  const slope = new GridState(n, Float64Array);
  slope.d.fill(0.02);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) slope.h[y * n + x] = 5 + 0.02 * x;
  fluxPass(slope, p);
  waterPass(slope, p);
  let slopeSpeed = 0;
  for (let i = 0; i < n * n; i++) slopeSpeed = Math.max(slopeSpeed, slope.speed[i]);

  check('velocity: zero on flat water', flatSpeed < 1e-12, `max speed ${flatSpeed.toExponential(2)}`);
  check('velocity: positive on a slope', slopeSpeed > 1e-6, `max speed ${slopeSpeed.toExponential(3)} m/s`);
}

// -- 6f. detachment threshold: no erosion below the critical speed ---------
{
  const n = 32;
  const params = defaultParams();
  params.rainRate = 0;
  params.thermalRate = 0;
  const p = makeContext(params, n);
  const st = new GridState(n, Float64Array);
  st.h.set(validationTerrain(n));
  st.d.fill(0.01);
  // No flux has been computed, so speed is zero everywhere.
  st.speed.fill(0);
  const h0 = st.h.slice();
  erosionPass(st, p);
  const changed = diff(st.h, h0);
  check(
    'no erosion below the detachment threshold',
    changed === 0,
    `critical speed ${params.criticalSpeed} m/s, max |dh| = ${changed}`,
  );
}

// -- 6g. thermal pair move is antisymmetric --------------------------------
{
  const t = Math.tan((38 * Math.PI) / 180) * CELL_SIZE;
  const m1 = pairMove(6, 4, t, 0.02);
  const m2 = pairMove(4, 6, t, 0.02);
  check('thermal pair move is antisymmetric', Math.abs(m1 + m2) < 1e-15, `m1 ${m1}, m2 ${m2}`);
  const below = pairMove(5.0, 4.9, t, 0.02);
  check('thermal move is zero below the talus threshold', below === 0, `move ${below}`);
}

// -- 6e. validated scene is stable and actually evolves -------------------
{
  const n = 64;
  const p = makeContext(defaultParams(), n);
  const st = new GridState(n, Float64Array);
  st.h.set(validationTerrain(n));
  st.d.fill(0.003);
  const h0 = st.h.slice();
  for (let k = 0; k < 100; k++) stepCPU(st, p);
  const finite = (arr) => arr.every((v) => Number.isFinite(v));
  check('validation scene stable for 100 steps', finite(st.h) && finite(st.d) && finite(st.s));
  check(
    'validation scene actually erodes/deposits (terrain changed)',
    diff(st.h, h0) > 1e-4,
    `max |dh| = ${diff(st.h, h0).toExponential(3)} m`,
  );
}

// -- 6f. water balance with rain on --------------------------------------
// Stored water should change by roughly (rain - evaporation - infiltration)
// times the elapsed time and cell count; the residual is the numerical loss.
{
  const n = 64;
  const params = defaultParams();
  params.evaporation = 0;
  params.infiltration = 0;
  const p = makeContext(params, n);
  const st = makeState(n);
  const before = st.waterVolume();
  const steps = 50;
  for (let k = 0; k < steps; k++) stepCPU(st, p);
  const after = st.waterVolume();
  const expected = params.rainRate * params.dt * steps * n * n;
  const residual = Math.abs(after - before - expected) / Math.max(expected, 1e-12);
  check(
    'water balance with rain matches the rain input',
    residual <= 1e-6,
    `dV ${(after - before).toExponential(4)}, rain ${expected.toExponential(4)}, rel residual ${residual.toExponential(2)}`,
  );
}

console.log('');
const passed = results.filter((r) => r.ok).length;
console.log(`${passed}/${results.length} checks passed`);
if (failures > 0) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
