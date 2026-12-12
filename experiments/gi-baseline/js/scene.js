// Scene description shared by the renderer, the WGSL shaders and the CPU check.
// The same primitives, materials and light are uploaded to the GPU.

export const SPHERE = 0;
export const BOX = 1;

// Sphere:   params = [center.xyz, radius], material color = albedo
// Box (AABB): params = [min.xyz, unused], material color = albedo, extra = [max.xyz, emission]
export const MATERIALS = {
  ground: { albedo: [0.62, 0.6, 0.58], roughness: 1.0 },
  pillarA: { albedo: [0.85, 0.2, 0.18], roughness: 0.9 },   // red pillar
  pillarB: { albedo: [0.2, 0.45, 0.85], roughness: 0.9 },   // blue pillar
  wall: { albedo: [0.8, 0.78, 0.72], roughness: 1.0 },
  boxLow: { albedo: [0.3, 0.7, 0.35], roughness: 0.9 },     // green box
  emissive: { albedo: [0.9, 0.45, 0.1], roughness: 1.0, emission: [8.0, 2.6, 0.5] },
};

export const LIGHT = {
  position: [4.5, 7.5, 3.0],
  intensity: [55.0, 48.0, 42.0],
  // radius of the area light; also the soft-shadow cone half-angle source
  radius: 0.5,
};

// Static scene: ground plane (huge flattened box), pillars, wall, low box,
// emissive sphere. The emissive object is a sphere so the GPU sphere-intersect
// path is exercised; emissive boxes get their light from `extra.w`.
export const SCENE = [
  // ground plane
  { type: BOX, min: [-40, -0.5, -40], max: [40, 0, 40], color: MATERIALS.ground.albedo, emission: [0, 0, 0] },
  // back wall
  { type: BOX, min: [-8, 0, -9], max: [8, 6, -8.5], color: MATERIALS.wall.albedo, emission: [0, 0, 0] },
  // occluders
  { type: BOX, min: [-3.2, 0, -1.5], max: [-2.0, 3.4, -0.3], color: MATERIALS.pillarA.albedo, emission: [0, 0, 0] },
  { type: BOX, min: [1.4, 0, -3.0], max: [2.6, 2.6, -1.8], color: MATERIALS.pillarB.albedo, emission: [0, 0, 0] },
  { type: BOX, min: [-1.2, 0, 1.2], max: [0.6, 1.1, 3.0], color: MATERIALS.boxLow.albedo, emission: [0, 0, 0] },
  { type: BOX, min: [0.2, 0, -5.6], max: [3.4, 4.2, -4.4], color: MATERIALS.wall.albedo, emission: [0, 0, 0] },
  // colored emissive object (orange)
  { type: SPHERE, center: [-1.0, 1.6, -5.2], radius: 0.9, color: MATERIALS.emissive.albedo, emission: MATERIALS.emissive.emission },
];

// Pack into the flat GPU layout used by shaders/common.wgsl (one float per
// element, 16 floats per primitive).
// Geometry struct: p0(vec4), p1(vec4), color(vec4: rgb albedo, w roughness), extra(vec4: rgb emission, w type)
export function packPrimitives(scene) {
  const out = [];
  for (const p of scene) {
    const p0 = p.type === SPHERE ? [...p.center, p.radius] : [...p.min, 0];
    const p1 = p.type === SPHERE ? [0, 0, 0, 0] : [...p.max, 0];
    out.push(...p0, ...p1, ...[...p.color, 1.0], ...[...(p.emission || [0, 0, 0]), p.type]);
  }
  return out;
}

// --- CPU side intersection + BVH (used by the check script) ----------------
export function intersectSphere(ro, rd, center, radius) {
  const oc = [ro[0] - center[0], ro[1] - center[1], ro[2] - center[2]];
  const b = oc[0] * rd[0] + oc[1] * rd[1] + oc[2] * rd[2];
  const c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - radius * radius;
  const h = b * b - c;
  if (h < 0) return -1;
  return Math.max(-b - Math.sqrt(h), 0);
}

// Slab test, returns near distance or Infinity.
export function intersectBox(ro, rd, mn, mx) {
  let tmin = -Infinity;
  let tmax = Infinity;
  for (let a = 0; a < 3; a++) {
    const inv = rd[a] !== 0 ? 1 / rd[a] : 1e30;
    let t0 = (mn[a] - ro[a]) * inv;
    let t1 = (mx[a] - ro[a]) * inv;
    if (t0 > t1) { const t = t0; t0 = t1; t1 = t; }
    tmin = Math.max(tmin, t0);
    tmax = Math.min(tmax, t1);
    if (tmax < Math.max(tmin, 0)) return -1;
  }
  // ray origin inside the box: report the exit point so interior walls are visible
  if (tmin < 1e-3) tmin = tmax;
  return tmin;
}

export function boxNormal(p, mn, mx) {
  // normal of the face closest to p
  const eps = 1e-4;
  if (Math.abs(p[0] - mn[0]) < eps) return [-1, 0, 0];
  if (Math.abs(p[0] - mx[0]) < eps) return [1, 0, 0];
  if (Math.abs(p[1] - mn[1]) < eps) return [0, -1, 0];
  if (Math.abs(p[1] - mx[1]) < eps) return [0, 1, 0];
  if (Math.abs(p[2] - mn[2]) < eps) return [0, 0, -1];
  return [0, 0, 1];
}

// Brute-force closest hit over the scene. Returns
// { t, prim, normal, albedo, emission } or null.
export function intersectScene(scene, ro, rd, tMax = Infinity) {
  let best = tMax;
  let hit = null;
  for (let i = 0; i < scene.length; i++) {
    const p = scene[i];
    let t = -1;
    let n = null;
    if (p.type === SPHERE) {
      t = intersectSphere(ro, rd, p.center, p.radius);
      if (t > 0 && t < best) {
        const hp = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
        n = [hp[0] - p.center[0], hp[1] - p.center[1], hp[2] - p.center[2]];
        const l = Math.hypot(n[0], n[1], n[2]);
        n = [n[0] / l, n[1] / l, n[2] / l];
      }
    } else {
      t = intersectBox(ro, rd, p.min, p.max);
      if (t > 0 && t < best) {
        const hp = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
        n = boxNormal(hp, p.min, p.max);
      }
    }
    if (t > 0 && t < best) {
      best = t;
      hit = { t, prim: i, normal: n, albedo: p.color, emission: p.emission || [0, 0, 0] };
    }
  }
  return hit;
}

export function anyHit(scene, ro, rd, tMin, tMax) {
  for (const p of scene) {
    const t = p.type === SPHERE
      ? intersectSphere(ro, rd, p.center, p.radius)
      : intersectBox(ro, rd, p.min, p.max);
    if (t > tMin && t < tMax) return true;
  }
  return false;
}

// --- shading --------------------------------------------------------------
// Lambertian direct lighting from the area light (small-disc approximation,
// matches light_radiance_at in common.wgsl evaluated on the cone axis):
//   Lo = albedo/PI * I * cos / d^2 * V
export function directLighting(scene, hitPoint, normal, albedo, light, radius = light.radius ?? 0.5) {
  const toL = [light.position[0] - hitPoint[0], light.position[1] - hitPoint[1], light.position[2] - hitPoint[2]];
  const dist2 = toL[0] * toL[0] + toL[1] * toL[1] + toL[2] * toL[2];
  const dist = Math.sqrt(dist2);
  const L = [toL[0] / dist, toL[1] / dist, toL[2] / dist];
  const ndl = Math.max(0, normal[0] * L[0] + normal[1] * L[1] + normal[2] * L[2]);
  if (ndl <= 0) return [0, 0, 0];
  const nro = [hitPoint[0] + normal[0] * 1e-3, hitPoint[1] + normal[1] * 1e-3, hitPoint[2] + normal[2] * 1e-3];
  if (anyHit(scene, nro, L, 1e-3, dist - 1e-3)) return [0, 0, 0];
  const atten = ndl / (Math.PI * dist2);
  void radius;
  return [albedo[0] * light.intensity[0] * atten, albedo[1] * light.intensity[1] * atten, albedo[2] * light.intensity[2] * atten];
}
