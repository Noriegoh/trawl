// CPU reference implementation of the virtual-pipe shallow-water erosion solver.
//
// This module is the single source of truth for the numerical scheme. The WGSL
// compute shaders in ../shaders mirror each pass formula-for-formula; the only
// intended difference is precision (f64 here, f32 on the GPU).
//
// Used by:
//   * validate.mjs          (Node: mass balance, CFL, determinism, stability)
//   * the browser harness   (GPU-vs-CPU one-step comparison, see gpu-sim.js)

export const DEFAULT_PARAMS = Object.freeze({
  dt: 0.02,          // seconds
  rainRate: 0.008,   // water depth added per second
  capacity: 0.8,     // Kc, sediment capacity coefficient
  erodeRate: 0.3,    // Ks, erosion rate
  depositRate: 0.3,  // Kd, deposition rate
  evaporation: 0.02, // Ke, per second
  thermalRate: 0.5,  // Kt, thermal slumping rate
  talus: 0.004,      // max stable height difference between neighbours
  gravity: 9.81,     // g
  maxSpeed: 8,       // velocity clamp (also bounds the CFL estimate)
  cellSize: 1,       // dx = dy
  eps: 1e-4,         // water-depth guard used by the velocity pass
  initialWater: 0.02,
});

// ---------------------------------------------------------------------------
// Deterministic terrain generation (shared by Node validation and the demo)
// ---------------------------------------------------------------------------

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function valueNoise(n, freq, rand) {
  const grid = [];
  for (let y = 0; y <= freq; y++) {
    const row = [];
    for (let x = 0; x <= freq; x++) row.push(rand());
    grid.push(row);
  }
  const out = new Float64Array(n * n);
  const smooth = (t) => t * t * (3 - 2 * t);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const fx = (x / (n - 1)) * freq;
      const fy = (y / (n - 1)) * freq;
      const x0 = Math.min(Math.floor(fx), freq - 1);
      const y0 = Math.min(Math.floor(fy), freq - 1);
      const tx = smooth(fx - x0);
      const ty = smooth(fy - y0);
      const v00 = grid[y0][x0];
      const v10 = grid[y0][x0 + 1];
      const v01 = grid[y0 + 1][x0];
      const v11 = grid[y0 + 1][x0 + 1];
      out[y * n + x] =
        (v00 * (1 - tx) + v10 * tx) * (1 - ty) +
        (v01 * (1 - tx) + v11 * tx) * ty;
    }
  }
  return out;
}

/** Fractal value-noise heightfield in roughly [0.15, 0.70]. */
export function generateTerrain(n, seed = 1337) {
  const rand = mulberry32(seed);
  const h = new Float64Array(n * n);
  let amp = 1;
  let total = 0;
  let freq = 4;
  for (let o = 0; o < 5; o++) {
    const noise = valueNoise(n, freq, rand);
    for (let i = 0; i < n * n; i++) h[i] += amp * noise[i];
    total += amp;
    amp *= 0.5;
    freq *= 2;
  }
  for (let i = 0; i < n * n; i++) h[i] = 0.15 + 0.55 * (h[i] / total);
  return h;
}

// ---------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------

export class CpuSim {
  constructor(n, params = {}) {
    this.n = n;
    this.p = { ...DEFAULT_PARAMS, ...params };
    const N = n * n;
    this.terrain = new Float64Array(N);
    this.water = new Float64Array(N);
    this.sediment = new Float64Array(N);
    this.flux = new Float64Array(4 * N); // per cell: [left, right, down(+y), up(-y)]
    this.velocity = new Float64Array(2 * N); // [u, v]

    this._terrainTmp = new Float64Array(N);
    this._waterTmp = new Float64Array(N);
    this._sedimentTmp = new Float64Array(N);
    this._fluxTmp = new Float64Array(4 * N);

    this.steps = 0;
    this.clampedWater = 0;   // water removed by the non-negativity guard
    this.clampedSediment = 0; // sediment removed by the non-negativity guard
    this.evaporated = 0;    // water removed by evaporation
  }

  reset(terrain, water = this.p.initialWater, sediment = 0) {
    this.terrain.set(terrain);
    this.water.fill(water);
    this.sediment.fill(sediment);
    this.flux.fill(0);
    this.velocity.fill(0);
    this.steps = 0;
    this.clampedWater = 0;
    this.clampedSediment = 0;
    this.evaporated = 0;
  }

  mass() {
    let terrain = 0, water = 0, sediment = 0;
    for (let i = 0; i < this.terrain.length; i++) {
      terrain += this.terrain[i];
      water += this.water[i];
      sediment += this.sediment[i];
    }
    return { terrain, water, sediment, total: terrain + water + sediment };
  }

  maxDepth() {
    let m = 0;
    for (let i = 0; i < this.water.length; i++) m = Math.max(m, this.water[i]);
    return m;
  }

  maxSpeed() {
    let m = 0;
    for (let i = 0; i < this.velocity.length; i += 2) {
      m = Math.max(m, Math.sqrt(this.velocity[i] ** 2 + this.velocity[i + 1] ** 2));
    }
    return m;
  }

  /**
   * Shallow-water CFL number: dt * (|v|max + sqrt(g * d_max)) / dx.
   * Values <= 1 are stable for the explicit scheme.
   */
  cfl() {
    const { dt, gravity, cellSize } = this.p;
    const wave = Math.sqrt(gravity * this.maxDepth());
    return (dt * (this.maxSpeed() + wave)) / cellSize;
  }

  step() {
    this.fluxPass();
    this.waterPass();
    this.velocityPass();
    this.erodePass();
    this.transportPass();
    this.evaporatePass();
    this.thermalPass();
    this.steps++;
  }

  // --- pass 1: virtual-pipe flux update ------------------------------------
  fluxPass() {
    const { n, p } = this;
    const t = this.terrain, w = this.water, f = this.flux, out = this._fluxTmp;
    const rainDt = p.rainRate * p.dt;
    const gdt = p.gravity * p.dt;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        const d = w[i] + rainDt;
        const h = t[i] + w[i];
        let fL = 0, fR = 0, fD = 0, fU = 0;
        if (x > 0) fL = Math.max(0, f[4 * i] + gdt * d * (h - (t[i - 1] + w[i - 1])));
        if (x < n - 1) fR = Math.max(0, f[4 * i + 1] + gdt * d * (h - (t[i + 1] + w[i + 1])));
        if (y < n - 1) fD = Math.max(0, f[4 * i + 2] + gdt * d * (h - (t[i + n] + w[i + n])));
        if (y > 0) fU = Math.max(0, f[4 * i + 3] + gdt * d * (h - (t[i - n] + w[i - n])));
        const total = fL + fR + fD + fU;
        const maxOut = d / p.dt;
        if (total > maxOut && total > 0) {
          const K = maxOut / total;
          fL *= K; fR *= K; fD *= K; fU *= K;
        }
        out[4 * i] = fL;
        out[4 * i + 1] = fR;
        out[4 * i + 2] = fD;
        out[4 * i + 3] = fU;
      }
    }
    this.flux = out;
    this._fluxTmp = f;
  }

  // --- pass 2: water height update -----------------------------------------
  waterPass() {
    const { n, p } = this;
    const w = this.water, f = this.flux, out = this._waterTmp;
    const rainDt = p.rainRate * p.dt;
    let clamped = 0;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        const d = w[i] + rainDt;
        const outflow = f[4 * i] + f[4 * i + 1] + f[4 * i + 2] + f[4 * i + 3];
        let inflow = 0;
        if (x > 0) inflow += f[4 * (i - 1) + 1];
        if (x < n - 1) inflow += f[4 * (i + 1)];
        if (y > 0) inflow += f[4 * (i - n) + 2];
        if (y < n - 1) inflow += f[4 * (i + n) + 3];
        let dn = d + p.dt * (inflow - outflow);
        if (dn < 0) { clamped += -dn; dn = 0; }
        out[i] = dn;
      }
    }
    this.clampedWater += clamped;
    this.water = out;
    this._waterTmp = w;
  }

  // --- pass 3: cell-centred velocity from face fluxes ----------------------
  faceU(x, y) {
    const { n, p } = this;
    if (x >= n - 1) return 0;
    const i = y * n + x, j = i + 1;
    const flux = this.flux[4 * i + 1] - this.flux[4 * j];
    const d = Math.max(0.5 * (this.water[i] + this.water[j]), p.eps);
    return flux / d;
  }

  faceV(x, y) {
    const { n, p } = this;
    if (y >= n - 1) return 0;
    const i = y * n + x, j = i + n;
    const flux = this.flux[4 * i + 2] - this.flux[4 * j + 3];
    const d = Math.max(0.5 * (this.water[i] + this.water[j]), p.eps);
    return flux / d;
  }

  velocityPass() {
    const { n, p } = this;
    const v = this.velocity;
    const clamp = (z) => Math.max(-p.maxSpeed, Math.min(p.maxSpeed, z));
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        const uW = x > 0 ? this.faceU(x - 1, y) : 0;
        const uE = this.faceU(x, y);
        const vN = y > 0 ? this.faceV(x, y - 1) : 0;
        const vS = this.faceV(x, y);
        v[2 * i] = clamp(0.5 * (uW + uE));
        v[2 * i + 1] = clamp(0.5 * (vN + vS));
      }
    }
  }

  // --- pass 4: erosion / deposition ----------------------------------------
  erodePass() {
    const { n, p } = this;
    const t = this.terrain, w = this.water, s = this.sediment, v = this.velocity;
    const tOut = this._terrainTmp, sOut = this._sedimentTmp;
    const dx = p.cellSize;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        const xl = Math.max(0, x - 1), xr = Math.min(n - 1, x + 1);
        const yl = Math.max(0, y - 1), yr = Math.min(n - 1, y + 1);
        const bx = (t[y * n + xr] - t[y * n + xl]) / ((xr - xl) * dx);
        const by = (t[yr * n + x] - t[yl * n + x]) / ((yr - yl) * dx);
        const slope = Math.sqrt(bx * bx + by * by);
        const sinA = slope / Math.sqrt(1 + slope * slope);
        const speed = Math.sqrt(v[2 * i] ** 2 + v[2 * i + 1] ** 2);
        const capacity = p.capacity * sinA * speed * w[i];
        let b = t[i];
        let sed = s[i];
        if (capacity > sed) {
          const amount = p.erodeRate * (capacity - sed) * p.dt;
          b -= amount;
          sed += amount;
        } else {
          const amount = Math.min(p.depositRate * (sed - capacity) * p.dt, sed);
          b += amount;
          sed -= amount;
        }
        tOut[i] = b;
        sOut[i] = sed;
      }
    }
    this.terrain = tOut;
    this._terrainTmp = t;
    this.sediment = sOut;
    this._sedimentTmp = s;
  }

  // --- pass 5: conservative upwind sediment transport ----------------------
  transportPass() {
    const { n, p } = this;
    const s = this.sediment, v = this.velocity, out = this._sedimentTmp;
    const dx = p.cellSize;
    let clamped = 0;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        // east face
        const FE = x < n - 1
          ? (() => {
              const j = i + 1;
              const u = 0.5 * (v[2 * i] + v[2 * j]);
              return u > 0 ? u * s[i] : u * s[j];
            })()
          : 0;
        // west face
        const FW = x > 0
          ? (() => {
              const j = i - 1;
              const u = 0.5 * (v[2 * j] + v[2 * i]);
              return u > 0 ? u * s[j] : u * s[i];
            })()
          : 0;
        // south face (+y)
        const FS = y < n - 1
          ? (() => {
              const j = i + n;
              const u = 0.5 * (v[2 * i + 1] + v[2 * j + 1]);
              return u > 0 ? u * s[i] : u * s[j];
            })()
          : 0;
        // north face (-y)
        const FN = y > 0
          ? (() => {
              const j = i - n;
              const u = 0.5 * (v[2 * j + 1] + v[2 * i + 1]);
              return u > 0 ? u * s[j] : u * s[i];
            })()
          : 0;
        let sn = s[i] - (p.dt / dx) * ((FE - FW) + (FS - FN));
        if (sn < 0) { clamped += -sn; sn = 0; }
        out[i] = sn;
      }
    }
    this.clampedSediment += clamped;
    this.sediment = out;
    this._sedimentTmp = s;
  }

  // --- pass 6: evaporation ------------------------------------------------
  evaporatePass() {
    const { p } = this;
    const factor = Math.max(0, 1 - p.evaporation * p.dt);
    let removed = 0;
    for (let i = 0; i < this.water.length; i++) {
      const before = this.water[i];
      this.water[i] *= factor;
      removed += before - this.water[i];
    }
    this.evaporated += removed;
  }

  // --- pass 7: thermal slumping -------------------------------------------
  thermalPass() {
    const { n, p } = this;
    const t = this.terrain, out = this._terrainTmp;
    const rate = p.thermalRate * p.dt;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        const h = t[i];
        let delta = 0;
        const neigh = [];
        if (x > 0) neigh.push(i - 1);
        if (x < n - 1) neigh.push(i + 1);
        if (y > 0) neigh.push(i - n);
        if (y < n - 1) neigh.push(i + n);
        for (const j of neigh) {
          const dh = h - t[j];
          const ad = Math.abs(dh);
          if (ad > p.talus) {
            const move = Math.min(rate * (ad - p.talus) * 0.25, (ad - p.talus) * 0.25);
            delta += dh > 0 ? -move : move;
          }
        }
        out[i] = h + delta;
      }
    }
    this.terrain = out;
    this._terrainTmp = t;
  }
}
