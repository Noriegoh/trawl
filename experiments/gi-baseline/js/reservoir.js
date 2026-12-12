// CPU mirror of the ReSTIR GI reservoir pipeline, used by check/cpu_check.mjs.
// It follows shaders/common.wgsl + gi_initial.wgsl + temporal.wgsl +
// spatial.wgsl line for line (same target, merge and reuse rules) so the
// estimator's convergence can be verified without a GPU.
//
// Scene: a simplified radiance field Li(q) of the demo scene evaluated with
// the same area-light model as the shaders (cone sampling replaced by the
// analytic cone integral, since this check only validates the estimator).

import { SCENE, LIGHT, intersectScene, anyHit, directLighting } from "./scene.js";
import { rngNext } from "./rng.js";

export const PI = Math.PI;
export const EPS = 1e-3;

export function luminance(c) {
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

// Closed test scene for the estimator check: the demo scene plus a ceiling
// and four walls so every bounce lands on a surface. The ceiling is a strong
// emitter, giving the estimator a non-trivial converged value. The demo point
// light is switched off in this check (intensity 0) so the only light source
// is the ceiling, which keeps the converged value interpretable.
export const TEST_LIGHT = { position: LIGHT.position, intensity: [0, 0, 0] };

function closedScene() {
  return [
    ...SCENE,
    { type: 1, min: [-8, 6, -8], max: [8, 6.2, 8], color: [0.9, 0.9, 0.9], emission: [3, 3, 3] },  // ceiling light
    { type: 1, min: [-8.2, 0, -8], max: [-8, 6, 8], color: [0.7, 0.2, 0.2], emission: [0, 0, 0] }, // red wall
    { type: 1, min: [8, 0, -8], max: [8.2, 6, 8], color: [0.2, 0.5, 0.7], emission: [0, 0, 0] },   // blue wall
    { type: 1, min: [-8, 0, 8], max: [8, 6, 8.2], color: [0.7, 0.7, 0.7], emission: [0, 0, 0] },   // front wall
  ];
}

export const TEST_SCENE = closedScene();

// Exact transcription of light_radiance_at (common.wgsl) with the cone sample
// replaced by its axis L (deterministic): same small-disc approximation.
export function lightRadianceAt(q, n, albedo, light = LIGHT, scene = SCENE, radius = light.radius ?? 0.5) {
  const toL = [light.position[0] - q[0], light.position[1] - q[1], light.position[2] - q[2]];
  const dist2 = Math.max(toL[0] ** 2 + toL[1] ** 2 + toL[2] ** 2, 1e-4);
  const dist = Math.sqrt(dist2);
  const L = [toL[0] / dist, toL[1] / dist, toL[2] / dist];
  const ndl = Math.max(0, n[0] * L[0] + n[1] * L[1] + n[2] * L[2]);
  if (ndl <= 0) return [0, 0, 0];
  if (anyHit(scene, [q[0] + n[0] * EPS, q[1] + n[1] * EPS, q[2] + n[2] * EPS], L, EPS, dist - EPS)) {
    return [0, 0, 0];
  }
  void radius;
  const k = ndl / (PI * dist2);
  return [albedo[0] * light.intensity[0] * k, albedo[1] * light.intensity[1] * k, albedo[2] * light.intensity[2] * k];
}
// Mirror of target_at: pHat = luminance(Li) * cos(theta).
export function targetAt(p, n, q, li) {
  const d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
  const len = Math.hypot(...d);
  const wi = [d[0] / len, d[1] / len, d[2] / len];
  return luminance(li) * Math.max(n[0] * wi[0] + n[1] * wi[1] + n[2] * wi[2], 0);
}

// Mirror of merge_sample.
export function mergeSample(r, x, nrm, lo, pHat, w, u, m) {
  r.wSum += w;
  r.M += m;
  if (w > 0 && u * Math.max(r.wSum, 1e-12) < w) {
    r.x = x;
    r.n = [nrm[0], nrm[1], nrm[2], pHat];
    r.Lo = [...lo, 0];
  }
}

// Mirror of reservoir_estimate: with pHat = lum(Li)*cos the cosine cancels.
export function reservoirEstimate(r) {
  const l = Math.max(luminance(r.Lo.slice(0, 3)), 1e-6);
  if (r.M <= 0 || r.wSum <= 0) return [0, 0, 0];
  const k = r.wSum / r.M / l;
  return [r.Lo[0] * k, r.Lo[1] * k, r.Lo[2] * k];
}

// Mirror of reuse_weight.
export function reuseWeight(r, pHatNow) {
  const pHatSrc = Math.max(r.n[3], 1e-6);
  if (r.M <= 0) return 0;
  return (pHatNow / pHatSrc) * r.wSum;
}

export function emptyReservoir() {
  return { x: [0, 0, 0, Infinity], n: [0, 0, 0, 0], Lo: [0, 0, 0, 0], wSum: 0, M: 0 };
}

// One initial sample (mirror of gi_initial.wgsl) with a random state object.
export function initialSample(p, n, rand) {
  const u1 = rand();
  const u2 = rand();
  const r = Math.sqrt(u1);
  const phi = 2 * PI * u2;
  // cosine hemisphere around n (n is axis aligned in this test)
  const [t, b] = tangentFrame(n);
  const local = [r * Math.cos(phi), r * Math.sin(phi), Math.sqrt(Math.max(0, 1 - u1))];
  const wi = [
    t[0] * local[0] + b[0] * local[1] + n[0] * local[2],
    t[1] * local[0] + b[1] * local[1] + n[1] * local[2],
    t[2] * local[0] + b[2] * local[1] + n[2] * local[2],
  ];
  const cosTheta = Math.max(wi[0] * n[0] + wi[1] * n[1] + wi[2] * n[2], 1e-4);
  const pdf = cosTheta / PI;
  const hit = intersectScene(TEST_SCENE, [p[0] + n[0] * EPS, p[1] + n[1] * EPS, p[2] + n[2] * EPS], wi);
  const res = emptyReservoir();
  if (!hit) return res;
  const q = [p[0] + wi[0] * hit.t, p[1] + wi[1] * hit.t, p[2] + wi[2] * hit.t];
  const li = lightRadianceAt(q, hit.normal, hit.albedo, TEST_LIGHT, TEST_SCENE);
  li[0] += hit.emission[0];
  li[1] += hit.emission[1];
  li[2] += hit.emission[2];
  const pHat = luminance(li) * cosTheta;
  mergeSample(res, [q[0], q[1], q[2], hit.t], n, li, pHat, pHat / pdf, rand(), 1);
  return res;
}

export function tangentFrame(n) {
  const up = Math.abs(n[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
  const t = [
    up[1] * n[2] - up[2] * n[1],
    up[2] * n[0] - up[0] * n[2],
    up[0] * n[1] - up[1] * n[0],
  ];
  const tl = Math.hypot(...t);
  const tt = [t[0] / tl, t[1] / tl, t[2] / tl];
  const b = [
    n[1] * tt[2] - n[2] * tt[1],
    n[2] * tt[0] - n[0] * tt[2],
    n[0] * tt[1] - n[1] * tt[0],
  ];
  return [tt, b];
}

// Full pipeline for one pixel over `frames` frames, each with `perFrame`
// initial candidates and `spatial` neighbours (reusing the previous result).
export function runPixel(frames, perFrame, spatial, seed) {
  let state = seed >>> 0;
  const rand = () => {
    const r = rngNext(state);
    state = r.state;
    return r.value / 4294967296;
  };
  const n = [0, 1, 0];
  // Point on the ground that sees the walls, the emissive ceiling and the pillars.
  const lit = [2.0, 0.001, 1.5];
  const cosT = Math.max(n[2], 1e-4);
  let history = emptyReservoir();
  const estimates = [];
  for (let f = 0; f < frames; f++) {
    const cur = emptyReservoir();
    for (let s = 0; s < perFrame; s++) {
      const init = initialSample(lit, n, rand);
      const pHat = targetAt(lit, n, init.x.slice(0, 3), init.Lo.slice(0, 3));
      mergeSample(cur, init.x, n, init.Lo.slice(0, 3), pHat, pHat / (cosT / PI), rand(), 1);
    }
    // temporal: merge history
    const merged = emptyReservoir();
    merged.wSum = cur.wSum;
    merged.M = cur.M;
    merged.x = cur.x;
    merged.n = cur.n;
    merged.Lo = cur.Lo;
    if (history.M > 0) {
      const pHatOld = targetAt(lit, n, history.x.slice(0, 3), history.Lo.slice(0, 3));
      // the history sample used the same cosine pdf, so only pHat changes
      const wOld = reuseWeight(history, pHatOld);
      mergeSample(merged, history.x, n, history.Lo.slice(0, 3), pHatOld, wOld, rand(), history.M);
    }
    // spatial: merge `spatial` neighbours (approximated by fresh initial
    // samples at the same point -- the neighbours are statistically identical)
    for (let s = 0; s < spatial; s++) {
      const nb = initialSample(lit, n, rand);
      const pHat = targetAt(lit, n, nb.x.slice(0, 3), nb.Lo.slice(0, 3));
      const w = pHat / (cosT / PI);   // same source pdf as the initial sample
      mergeSample(merged, nb.x, n, nb.Lo.slice(0, 3), pHat, w, rand(), 1);
    }
    history = merged;
    estimates.push(reservoirEstimate(merged));
  }
  return estimates;
}
