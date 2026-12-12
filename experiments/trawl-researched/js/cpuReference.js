// CPU reference for one simulation step.
//
// Mirrors the WGSL passes pass-for-pass:
//   1. flux        virtual-pipe outflow rates per edge
//   2. water       depth update + depth-averaged velocity
//   3. erosion     capacity-driven erosion/deposition (in place)
//   4. sediment    conservative upwind advection of the suspended load
//   5. thermal     symmetric pairwise talus relaxation (out of place)
//
// Intermediate arithmetic is fp64 (JS numbers). Every pass output is written
// into the state arrays, whose dtype is Float32Array by default, matching the
// fp32 storage-buffer writes on the GPU. Construct the state with
// Float64Array for a high-precision reference.

import { CELL_SIZE, GRAVITY, CAPACITY_SCALE, MAX_EROSION } from './config.js';

export function makeContext(params, gridSize) {
  return {
    n: gridSize,
    dt: params.dt,
    area: CELL_SIZE * CELL_SIZE,
    dx: CELL_SIZE,
    rain: params.rainRate,
    erosion: params.erosion,
    deposition: params.deposition,
    evaporation: params.evaporation,
    infiltration: params.infiltration,
    thermal: params.thermalRate,
    talusTan: Math.tan((params.talusAngle * Math.PI) / 180),
    maxErosion: MAX_EROSION,
    capacityScale: CAPACITY_SCALE,
    criticalSpeed: params.criticalSpeed,
  };
}

function alloc(st) {
  return new st.dtype(st.n * st.n);
}

// Pass 1: virtual-pipe outflow rates per edge (m^3/s).
// Domain edges are walls with zero outflow, which is what makes the water
// balance below closed and checkable.
export function fluxPass(st, p) {
  const n = st.n;
  const h = st.h, d = st.d;
  const fl = st.fluxL, fr = st.fluxR, ft = st.fluxT, fb = st.fluxB;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const i = y * n + x;
      const surface = h[i] + d[i];
      let l = 0, r = 0, t = 0, b = 0;
      if (x > 0) {
        const diff = surface - (h[i - 1] + d[i - 1]);
        if (diff > 0) l = (p.area * GRAVITY * diff) / p.dx;
      }
      if (x < n - 1) {
        const diff = surface - (h[i + 1] + d[i + 1]);
        if (diff > 0) r = (p.area * GRAVITY * diff) / p.dx;
      }
      if (y > 0) {
        const diff = surface - (h[i - n] + d[i - n]);
        if (diff > 0) t = (p.area * GRAVITY * diff) / p.dx;
      }
      if (y < n - 1) {
        const diff = surface - (h[i + n] + d[i + n]);
        if (diff > 0) b = (p.area * GRAVITY * diff) / p.dx;
      }
      const total = l + r + t + b;
      const maxRate = (d[i] * p.area) / p.dt;
      if (total > maxRate && total > 0) {
        const k = maxRate / total;
        l *= k; r *= k; t *= k; b *= k;
      }
      fl[i] = l; fr[i] = r; ft[i] = t; fb[i] = b;
    }
  }
}

// Pass 2: depth update and depth-averaged velocity.
// Face discharges are signed positive to the right/down:
//   Qx(i-1/2) = fr(i-1) - fl(i),   Qx(i+1/2) = fr(i) - fl(i+1)
// and the cell velocity is their average divided by depth and width:
//   u = (Qx(i-1/2) + Qx(i+1/2)) / (2 d dx)
// This is discharge per unit width over depth: non-zero for uniform
// slope-driven flow and zero on flat water. Missing faces at a wall are zero.
export function waterPass(st, p) {
  const n = st.n;
  const d = st.d, speed = st.speed;
  const fl = st.fluxL, fr = st.fluxR, ft = st.fluxT, fb = st.fluxB;
  const dNext = alloc(st);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const i = y * n + x;
      let inflow = 0;
      if (x > 0) inflow += fr[i - 1];
      if (x < n - 1) inflow += fl[i + 1];
      if (y > 0) inflow += fb[i - n];
      if (y < n - 1) inflow += ft[i + n];
      const outflow = fl[i] + fr[i] + ft[i] + fb[i];

      let dd = d[i] + p.rain * p.dt + ((inflow - outflow) * p.dt) / p.area;
      dd = Math.max(dd - p.evaporation * p.dt, 0);
      const infiltrated = Math.min(p.infiltration * p.dt, dd);
      dd = Math.max(dd - infiltrated, 0);
      dNext[i] = dd;

      let qx = (fr[i] - fl[i]) + (x > 0 ? fr[i - 1] : 0) - (x < n - 1 ? fl[i + 1] : 0);
      const qy = (fb[i] - ft[i]) + (y > 0 ? fb[i - n] : 0) - (y < n - 1 ? ft[i + n] : 0);
      const denom = 2 * Math.max(dd, 1e-4) * p.dx;
      const u = qx / denom;
      const v = qy / denom;
      speed[i] = Math.sqrt(u * u + v * v);
    }
  }
  st.d.set(dNext);
}

// Pass 3: capacity-driven erosion / deposition.
//   excess   = max(|v| - vc, 0)                        vc = detachment threshold
//   capacity = capacityScale * Kc * sqrt(excess) * dx   [m]
//   rate     = 1 for erosion, Kd for deposition
//   delta    = (capacity - s) * rate * dt               [m of bed -> load]
// Erosion (delta > 0) is limited by the available bed and by maxErosion;
// deposition (delta < 0) is limited by the suspended load. The bed loses
// exactly what the suspended load gains (dh = -ds).
export function erosionPass(st, p) {
  const n = st.n;
  const { h, d, s, speed } = st;
  for (let i = 0; i < n * n; i++) {
    if (d[i] <= 1e-5) continue;
    const excess = Math.max(speed[i] - p.criticalSpeed, 0);
    const capacity = p.capacityScale * p.erosion * Math.sqrt(excess) * p.dx;
    const rate = capacity > s[i] ? 1 : p.deposition;
    let delta = (capacity - s[i]) * rate * p.dt;
    if (delta > 0) {
      delta = Math.min(delta, p.maxErosion, h[i]);
    } else {
      delta = Math.max(delta, -s[i]);
    }
    h[i] -= delta;
    s[i] = Math.max(s[i] + delta, 0);
  }
}

// Pass 4: conservative upwind advection of suspended sediment (gather form).
// All quantities come from the immutable input state, so the result is
// independent of thread order and mirrors the GPU kernel exactly:
//   conc(i) = s(i)/d(i)
//   donR(i) = fluxR(i) * dt * conc(i) / area
//   donB(i) = fluxB(i) * dt * conc(i) / area
//   (both rescaled by k = s(i)/(r+b) if r+b > s(i))
//   s'(i)   = s(i) - donR(i) - donB(i) + donR(i-1) + donB(i-n)
// Every face has exactly one donor and one receiver, so total load is
// invariant up to fp rounding.
export function donationsOf(st, p, i, x, y) {
  const n = st.n;
  const conc = st.d[i] > 1e-6 ? st.s[i] / st.d[i] : 0;
  let r = x < n - 1 && st.fluxR[i] > 0 ? (st.fluxR[i] * p.dt * conc) / p.area : 0;
  let b = y < n - 1 && st.fluxB[i] > 0 ? (st.fluxB[i] * p.dt * conc) / p.area : 0;
  const total = r + b;
  if (total > st.s[i] && total > 0) {
    const k = st.s[i] / total;
    r *= k;
    b *= k;
  }
  return [r, b];
}

export function sedimentPass(st, p) {
  const n = st.n;
  const sNext = alloc(st);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const i = y * n + x;
      const [r, b] = donationsOf(st, p, i, x, y);
      let v = st.s[i] - r - b;
      if (x > 0) v += donationsOf(st, p, i - 1, x - 1, y)[0];
      if (y > 0) v += donationsOf(st, p, i - n, x, y - 1)[1];
      sNext[i] = Math.max(v, 0);
    }
  }
  st.s.set(sNext);
}

// Pass 5: symmetric pairwise thermal relaxation (gather form, out of place).
// Both cells of a pair derive the same move from the immutable input:
//   move(a,b) = sign(a-b) * max(|a-b| - talusTan*dx, 0) * 0.5 * thermalRate
//   h'(i) = h(i) - move(i,i+1) - move(i,i+n) + move(i-1,i) + move(i-n,i)
// Every pair contributes equal and opposite amounts, so bed volume is
// invariant. Writing to a separate buffer avoids the neighbour race that an
// in-place gather would have.
export function pairMove(ha, hb, threshold, rate) {
  const diff = ha - hb;
  const ad = Math.abs(diff);
  if (ad <= threshold) return 0;
  return Math.sign(diff) * (ad - threshold) * 0.5 * rate;
}

export function thermalPass(st, p) {
  const n = st.n;
  const h = st.h;
  const threshold = p.talusTan * p.dx;
  const out = alloc(st);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const i = y * n + x;
      let v = h[i];
      if (x < n - 1) v -= pairMove(h[i], h[i + 1], threshold, p.thermal);
      if (y < n - 1) v -= pairMove(h[i], h[i + n], threshold, p.thermal);
      if (x > 0) v += pairMove(h[i - 1], h[i], threshold, p.thermal);
      if (y > 0) v += pairMove(h[i - n], h[i], threshold, p.thermal);
      out[i] = v;
    }
  }
  st.h.set(out);
}

export function stepCPU(st, p) {
  fluxPass(st, p);
  waterPass(st, p);
  erosionPass(st, p);
  sedimentPass(st, p);
  thermalPass(st, p);
}
