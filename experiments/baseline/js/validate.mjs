// Node validation for the CPU reference implementation.
//
// Runs the parts of the pipeline that can be executed without WebGPU:
// determinism, mass conservation (with and without rain/evaporation),
// CFL bound, long-run stability, and boundary-condition behaviour.
//
// The GPU-vs-CPU comparison itself runs in the browser harness because
// Node has no WebGPU implementation; see README.md ("Validation").
//
// Usage: node js/validate.mjs

import {
  CpuSim,
  DEFAULT_PARAMS,
  generateTerrain,
} from './cpu-reference.js';

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(38)} ${detail}`);
}

function maxAbsDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

function allFinite(sim) {
  for (const arr of [sim.terrain, sim.water, sim.sediment, sim.flux, sim.velocity]) {
    for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// 1. Determinism
// ---------------------------------------------------------------------------
{
  const n = 64;
  const terrain = generateTerrain(n, 42);
  const a = new CpuSim(n);
  const b = new CpuSim(n);
  a.reset(terrain);
  b.reset(terrain);
  for (let s = 0; s < 20; s++) { a.step(); b.step(); }
  const d = Math.max(
    maxAbsDiff(a.terrain, b.terrain),
    maxAbsDiff(a.water, b.water),
    maxAbsDiff(a.sediment, b.sediment),
  );
  check('determinism (20 steps, bitwise)', d === 0, `max|Δ| = ${d}`);
}

// ---------------------------------------------------------------------------
// 2. Mass balance without rain or evaporation
// ---------------------------------------------------------------------------
{
  const n = 64;
  const terrain = generateTerrain(n, 7);
  const sim = new CpuSim(n, { rainRate: 0, evaporation: 0 });
  sim.reset(terrain);
  const before = sim.mass();
  for (let s = 0; s < 10; s++) sim.step();
  const after = sim.mass();
  const lost = sim.clampedWater + sim.clampedSediment;
  const residual = Math.abs(after.total - before.total + lost);
  const rel = residual / Math.max(1, Math.abs(before.total));
  check(
    'mass conservation (no rain/evap)',
    rel < 1e-12,
    `rel residual = ${rel.toExponential(2)} (clamp loss ${lost.toExponential(2)})`,
  );
}

// ---------------------------------------------------------------------------
// 3. Mass balance with rain and evaporation (accounted sources/sinks)
// ---------------------------------------------------------------------------
{
  const n = 64;
  const p = DEFAULT_PARAMS;
  const terrain = generateTerrain(n, 11);
  const sim = new CpuSim(n);
  sim.reset(terrain);
  const before = sim.mass();
  const steps = 25;
  for (let s = 0; s < steps; s++) sim.step();
  const after = sim.mass();
  const expected =
    before.total +
    steps * p.rainRate * p.dt * n * n -
    sim.evaporated -
    sim.clampedWater -
    sim.clampedSediment;
  const residual = Math.abs(after.total - expected);
  const rel = residual / Math.max(1, before.total);
  check(
    'mass balance (rain/evap accounted)',
    rel < 1e-12,
    `rel residual = ${rel.toExponential(2)}`,
  );
}

// ---------------------------------------------------------------------------
// 4. CFL bound and long-run stability
// ---------------------------------------------------------------------------
{
  const n = 64;
  const terrain = generateTerrain(n, 3);
  const sim = new CpuSim(n);
  sim.reset(terrain);
  let maxCfl = 0;
  let steps = 0;
  for (; steps < 300; steps++) {
    sim.step();
    if (!allFinite(sim)) break;
    maxCfl = Math.max(maxCfl, sim.cfl());
  }
  const finite = allFinite(sim);
  check('long-run stability (300 steps)', finite, finite ? 'all values finite' : `non-finite at step ${steps}`);
  check('CFL <= 1 throughout', maxCfl <= 1, `max CFL = ${maxCfl.toFixed(3)}`);
  const m = sim.mass();
  check(
    'water depth bounded',
    sim.maxDepth() < 0.5,
    `max depth = ${sim.maxDepth().toFixed(4)}`,
  );
  check(
    'erosion produced sediment',
    m.sediment > 0,
    `sediment mass = ${m.sediment.toFixed(3)}`,
  );
}

// ---------------------------------------------------------------------------
// 5. Boundary conditions: closed walls (no water or sediment leaves)
// ---------------------------------------------------------------------------
{
  const n = 32;
  const terrain = generateTerrain(n, 5);
  const sim = new CpuSim(n, { rainRate: 0, evaporation: 0, thermalRate: 0 });
  sim.reset(terrain);
  const before = sim.mass();
  for (let s = 0; s < 5; s++) sim.step();
  const after = sim.mass();
  const residual = Math.abs(after.water - before.water);
  check(
    'closed-wall water boundary',
    residual < 1e-12,
    `|Δwater| = ${residual.toExponential(2)}`,
  );
}

// ---------------------------------------------------------------------------
// 6. Performance snapshot
// ---------------------------------------------------------------------------
{
  for (const n of [64, 256]) {
    const sim = new CpuSim(n);
    sim.reset(generateTerrain(n, 9));
    const t0 = performance.now();
    const steps = n === 64 ? 50 : 5;
    for (let s = 0; s < steps; s++) sim.step();
    const ms = (performance.now() - t0) / steps;
    console.log(`INFO  CPU ${n}x${n}: ${ms.toFixed(2)} ms/step (${steps} steps)`);
  }
}

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed.`);
if (failed.length) process.exitCode = 1;
