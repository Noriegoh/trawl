// Deterministic terrain generation. The same function feeds the demo and the
// reference validation, so both start from bit-identical input.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function smoothstep(t) {
  return t * t * (3 - 2 * t);
}

// Value noise on a lattice filled by the seeded PRNG, bilinearly interpolated.
function makeNoiseGrid(size, rnd) {
  const g = new Float64Array((size + 1) * (size + 1));
  for (let i = 0; i < g.length; i++) g[i] = rnd();
  return { g, size };
}

function sampleNoise(layer, u, v) {
  const { g, size } = layer;
  const x = Math.min(Math.max(u, 0), 0.999999) * size;
  const y = Math.min(Math.max(v, 0), 0.999999) * size;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = smoothstep(x - x0);
  const fy = smoothstep(y - y0);
  const s = size + 1;
  const a = g[y0 * s + x0];
  const b = g[y0 * s + x0 + 1];
  const c = g[(y0 + 1) * s + x0];
  const d = g[(y0 + 1) * s + x0 + 1];
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}

export const BASE_HEIGHT = 10;

export function initialTerrain(n, seed = 1337) {
  const rnd = mulberry32(seed);
  const octaves = [
    { layer: makeNoiseGrid(3, rnd), freq: 2, amp: 1.0 },
    { layer: makeNoiseGrid(6, rnd), freq: 5, amp: 0.45 },
    { layer: makeNoiseGrid(12, rnd), freq: 12, amp: 0.18 },
  ];
  const totalAmp = octaves.reduce((acc, o) => acc + o.amp, 0);
  const h = new Float64Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const u = x / n;
      const v = y / n;
      let vv = 0;
      for (const o of octaves) vv += o.amp * sampleNoise(o.layer, u * o.freq, v * o.freq);
      vv /= totalAmp;
      // Gentle downhill slope towards the south edge so runoff forms channels,
      // plus a shallow bowl so the closed domain does not drain instantly.
      const slope = (1 - v) * 2.5;
      const bowl = 1.2 * ((u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5));
      h[y * n + x] = BASE_HEIGHT + vv * 5 + slope + bowl;
    }
  }
  return h;
}

// A small deterministic scene for validation: a tilted plane with a Gaussian
// bump and a shallow pit, so every pass (flux, erosion, deposition, thermal,
// advection) has something to act on.
export function validationTerrain(n) {
  const h = new Float64Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const u = x / (n - 1);
      const v = y / (n - 1);
      const bump = 1.5 * Math.exp(-(((u - 0.35) ** 2 + (v - 0.4) ** 2) / 0.02));
      const pit = -1.0 * Math.exp(-(((u - 0.7) ** 2 + (v - 0.65) ** 2) / 0.008));
      h[y * n + x] = 5 + 3 * u + 1.5 * v + bump + pit;
    }
  }
  return h;
}
