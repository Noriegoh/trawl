// Shared WGSL declarations. Prepended to every pass by js/shader.js.
// Every pass binds:
//   0  U    : Uniforms (uniform)
//   1  geom : array<Geometry> (read-only storage)
// Pass-specific textures start at binding 2 and are declared in each pass.
//
// Reservoir formulation (ReSTIR GI)
// --------------------------------
// The quantity estimated at a shaded point p (normal n) is the indirect
// irradiance  E = integral over the hemisphere of Li(w) cos(theta) dw.
// A source sample draws wi from the cosine pdf  p(w) = cos(theta)/pi, traces
// to q and evaluates the incoming radiance Li(q). The target function is
//   pHat(q) = luminance(Li) * cos(theta)
// so a fresh sample's RIS weight is  w = pHat / p = pi * luminance(Li).
// A reservoir keeps the sample selected with probability proportional to
// pHat, its wSum and M. The RIS estimator is
//   E^ = wSum / (M * pHat(x)) * Li * cos(theta_now).
// Reusing a reservoir at another point reweights it by
//   w' = pHat_now / pHat_src * wSum,  M' = M_src.
// The outgoing radiance is  albedo / pi * E^  (applied in the resolve pass).

struct Uniforms {
  viewProj : mat4x4f,
  prevViewProj : mat4x4f,
  invViewProj : mat4x4f,
  cameraPos : vec4f,
  resolution : vec4f,      // xy = pixel size, zw = 1/size
  lightPos : vec4f,        // xyz
  lightColor : vec4f,      // rgb = intensity, w = radius
  params0 : vec4f,        // x exposure, y giStrength, z bounceCount, w frameIndex
  params1 : vec4f,        // x reconnectionShift, y maxHistory, z lightRadius, w confidenceCap
  params2 : vec4f,        // x initialSamples, y spatialRadius, z spatialSamples, w normalThreshold
  params3 : vec4f,        // x depthThreshold, y giEnabled, z primCount, w seed
  params4 : vec4f,        // x historyValid, y splitX, z splitEnabled, w toneMapMode
};

struct Geometry {
  p0 : vec4f,       // sphere: xyz center, w radius; box: xyz min
  p1 : vec4f,       // box: xyz max
  color : vec4f,    // rgb albedo, w roughness
  extra : vec4f,    // rgb emission, w type (0 sphere, 1 box)
};

struct VSOut {
  @builtin(position) pos : vec4f,
  @location(0) uv : vec2f,
};

struct GbufOut {
  @location(0) g0 : vec4f,
  @location(1) g1 : vec4f,
  @location(2) g2 : vec4f,
};

struct ReservoirOut {
  @location(0) x : vec4f,
  @location(1) n : vec4f,
  @location(2) lo : vec4f,
  @location(3) stats : vec4f,   // wSum, M, 0, 0
};

struct Reservoir {
  x : vec4f,        // sample position xyz, distance from shading point w
  n : vec4f,        // normal at the shading point xyz, pHat w
  Lo : vec4f,       // radiance arriving from the sample rgb, age w
  wSum : f32,
  M : f32,
};

struct Hit {
  t : f32,
  prim : i32,
  normal : vec3f,
  albedo : vec3f,
  emission : vec3f,
};

@group(0) @binding(0) var<uniform> U : Uniforms;
@group(0) @binding(1) var<storage, read> geom : array<Geometry>;

const PI : f32 = 3.14159265359;
const EPS : f32 = 1e-3;
const INF : f32 = 1e30;
const SPHERE : u32 = 0u;

// Fullscreen triangle: no vertex buffers, uv spans [0,1] over the viewport.
@vertex
fn vs_fullscreen(@builtin(vertex_index) vid : u32) -> VSOut {
  var out : VSOut;
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  out.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  out.uv = vec2f(x, y);
  return out;
}

// ---- hashing / RNG (mirrors js/rng.js) -----------------------------------
fn integer_hash(v_in : u32) -> u32 {
  var v = v_in * 0x343fdu + 0x269ec3u;
  v = (v ^ (v >> 15u)) * 0x2c1b3c6du;
  v = (v ^ (v >> 12u)) * 0x297a2d39u;
  return v ^ (v >> 15u);
}

fn hash_combine(seed : u32, x : u32, y : u32) -> u32 {
  return integer_hash(seed ^ integer_hash((x * 0x1746fu) ^ y));
}

fn pcg(state_in : ptr<function, u32>) -> u32 {
  let s = *state_in * 747796405u + 2891336453u;
  *state_in = s;
  var word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand01(state : ptr<function, u32>) -> f32 {
  return f32(pcg(state) >> 8u) / 16777216.0;
}

fn rand_float2(state : ptr<function, u32>) -> vec2f {
  return vec2f(rand01(state), rand01(state));
}

fn rand01_coord(c : vec2i, salt : u32) -> f32 {
  return f32(integer_hash(u32(c.x * 1973 + c.y * 9277) ^ salt) >> 8u) / 16777216.0;
}

fn luminance(c : vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// ---- basis / sampling ----------------------------------------------------
fn orthonormal_basis(n : vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  let t = vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
  let bt = vec3f(b, s + n.y * n.y * a, -n.y);
  return mat3x3f(t, bt, n);
}

fn sample_cosine_hemisphere(n : vec3f, u : vec2f) -> vec3f {
  let r = sqrt(u.x);
  let phi = 2.0 * PI * u.y;
  let x = r * cos(phi);
  let y = r * sin(phi);
  let z = sqrt(max(0.0, 1.0 - u.x));
  return normalize(orthonormal_basis(n) * vec3f(x, y, z));
}

fn cosine_pdf(n : vec3f, wi : vec3f) -> f32 {
  return max(dot(n, wi), 1e-4) / PI;
}

fn sample_cone(dir : vec3f, cos_theta_max : f32, u : vec2f) -> vec3f {
  let cos_theta = mix(cos_theta_max, 1.0, u.x);
  let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
  let phi = 2.0 * PI * u.y;
  return normalize(orthonormal_basis(dir) * vec3f(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta));
}

// ---- scene intersection --------------------------------------------------
fn intersect_sphere(ro : vec3f, rd : vec3f, center : vec3f, radius : f32) -> f32 {
  let oc = ro - center;
  let b = dot(oc, rd);
  let c = dot(oc, oc) - radius * radius;
  let h = b * b - c;
  if (h < 0.0) { return -1.0; }
  return max(-b - sqrt(h), 0.0);
}

fn intersect_box(ro : vec3f, rd : vec3f, mn : vec3f, mx : vec3f) -> f32 {
  let inv = vec3f(
    select(1e30, 1.0 / rd.x, abs(rd.x) > 1e-8),
    select(1e30, 1.0 / rd.y, abs(rd.y) > 1e-8),
    select(1e30, 1.0 / rd.z, abs(rd.z) > 1e-8)
  );
  let t0 = (mn - ro) * inv;
  let t1 = (mx - ro) * inv;
  var tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  if (tmax < max(tmin, 0.0)) { return -1.0; }
  // ray origin inside the box: report the exit point so interior walls are visible
  if (tmin < EPS) { tmin = tmax; }
  return tmin;
}

fn box_normal(p : vec3f, mn : vec3f, mx : vec3f) -> vec3f {
  let toMin = abs(p - mn);
  let toMax = abs(p - mx);
  let d = min(toMin, toMax);
  if (d.x <= d.y && d.x <= d.z) {
    return vec3f(select(1.0, -1.0, toMin.x < toMax.x), 0.0, 0.0);
  } else if (d.y <= d.z) {
    return vec3f(0.0, select(1.0, -1.0, toMin.y < toMax.y), 0.0);
  }
  return vec3f(0.0, 0.0, select(1.0, -1.0, toMin.z < toMax.z));
}

fn trace_scene(ro : vec3f, rd : vec3f, tMax : f32) -> Hit {
  var h : Hit;
  h.t = tMax;
  h.prim = -1;
  h.normal = vec3f(0.0);
  h.albedo = vec3f(0.0);
  h.emission = vec3f(0.0);
  let count = u32(U.params3.z);
  for (var i : u32 = 0u; i < count; i = i + 1u) {
    let g = geom[i];
    var t = -1.0;
    var nrm = vec3f(0.0);
    if (u32(g.extra.w) == SPHERE) {
      t = intersect_sphere(ro, rd, g.p0.xyz, g.p0.w);
      if (t > EPS && t < h.t) { nrm = normalize(ro + rd * t - g.p0.xyz); }
    } else {
      t = intersect_box(ro, rd, g.p0.xyz, g.p1.xyz);
      if (t > EPS && t < h.t) { nrm = box_normal(ro + rd * t, g.p0.xyz, g.p1.xyz); }
    }
    if (t > EPS && t < h.t) {
      h.t = t;
      h.prim = i32(i);
      h.normal = nrm;
      h.albedo = g.color.rgb;
      h.emission = g.extra.rgb;
    }
  }
  return h;
}

fn occluded(ro : vec3f, rd : vec3f, tMin : f32, tMax : f32) -> bool {
  let count = u32(U.params3.z);
  for (var i : u32 = 0u; i < count; i = i + 1u) {
    let g = geom[i];
    var t = -1.0;
    if (u32(g.extra.w) == SPHERE) {
      t = intersect_sphere(ro, rd, g.p0.xyz, g.p0.w);
    } else {
      t = intersect_box(ro, rd, g.p0.xyz, g.p1.xyz);
    }
    if (t > tMin && t < tMax) { return true; }
  }
  return false;
}

fn primary_ray(uv : vec2f) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let p = U.invViewProj * vec4f(ndc, 0.5, 1.0);
  return normalize(p.xyz / p.w - U.cameraPos.xyz);
}

fn reproject(world : vec3f) -> vec3f {
  let p = U.prevViewProj * vec4f(world, 1.0);
  if (p.w <= 1e-5) { return vec3f(-1.0); }
  let ndc = p.xyz / p.w;
  return vec3f(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5), ndc.z);
}

// Incoming radiance at q from the area light. lightColor.rgb is the radiant
// intensity I; the light disc is small, so its irradiance is
//   E = I * cos(theta) / d^2 * (visible fraction of the disc)
// and the visible fraction is estimated by sampling a direction inside the
// cone of half-angle asin(radius/distance) and casting a shadow ray. That
// gives soft penumbrae with far lower variance than dividing by the cone pdf,
// and is unbiased up to the small-disc approximation (cos is nearly constant
// across the disc). Lambert BRDF folded in: Lo = albedo/PI * E.
fn light_radiance_at(q : vec3f, n : vec3f, albedo : vec3f, state : ptr<function, u32>) -> vec3f {
  let toL = U.lightPos.xyz - q;
  let dist2 = max(dot(toL, toL), 1e-4);
  let dist = sqrt(dist2);
  let L = toL / dist;
  if (dot(n, L) <= 0.0) { return vec3f(0.0); }
  let radius = max(U.lightColor.w, 1e-4);
  let cosMax = sqrt(max(0.0, 1.0 - radius * radius / dist2));
  let Ls = sample_cone(L, cosMax, rand_float2(state));
  let ndls = max(dot(n, Ls), 0.0);
  if (ndls <= 0.0) { return vec3f(0.0); }
  if (occluded(q + n * EPS, Ls, EPS, dist - EPS)) { return vec3f(0.0); }
  return albedo * U.lightColor.rgb * ndls / (PI * dist2);
}

// ---- reservoir helpers ---------------------------------------------------
fn empty_reservoir() -> Reservoir {
  var r : Reservoir;
  r.x = vec4f(0.0, 0.0, 0.0, INF);
  r.n = vec4f(0.0);
  r.Lo = vec4f(0.0);
  r.wSum = 0.0;
  r.M = 0.0;
  return r;
}

fn load_reservoir(x : vec4f, n : vec4f, lo : vec4f, stats : vec2f) -> Reservoir {
  var r : Reservoir;
  r.x = x;
  r.n = n;
  r.Lo = lo;
  r.wSum = stats.x;
  r.M = stats.y;
  return r;
}

fn store_reservoir(r : Reservoir) -> ReservoirOut {
  var out : ReservoirOut;
  out.x = r.x;
  out.n = r.n;
  out.lo = r.Lo;
  out.stats = vec4f(r.wSum, r.M, 0.0, 0.0);
  return out;
}

fn reservoir_pHat(r : Reservoir) -> f32 {
  return max(r.n.w, 0.0);
}

// Merge one candidate into r (streaming weighted reservoir sampling).
//   pHat : unnormalised target value at the candidate (for this pixel)
//   w    : the candidate's weight = pHat / source-pdf (times M when the
//          candidate is a reused reservoir)
//   m    : how many samples the candidate represents (1 fresh, M when reused)
//   u    : acceptance random number in [0,1)
fn merge_sample(r : ptr<function, Reservoir>, x : vec4f, nrm : vec3f, lo : vec3f, pHat : f32, w : f32, u : f32, m : f32) {
  r.wSum += w;
  r.M += m;
  if (w > 0.0 && u * max(r.wSum, 1e-12) < w) {
    r.x = x;
    r.n = vec4f(nrm, pHat);
    r.Lo = vec4f(lo, 0.0);
  }
}

// RIS estimate of the indirect radiance at the stored sample.
// With pHat = lum(Li)*cos and f = Li*cos the cosine cancels:
//   E = wSum / M * Li / lum(Li)
fn reservoir_estimate(r : Reservoir) -> vec3f {
  let l = max(luminance(r.Lo.rgb), 1e-6);
  if (r.M <= 0.0 || r.wSum <= 0.0) { return vec3f(0.0); }
  return (r.wSum / r.M) * r.Lo.rgb / l;
}

// Contribution of a reservoir sampled at another pixel when merged here:
// its M samples carry wSum under pHat_src, which becomes
// pHat_now / pHat_src * wSum under the new target (same source pdf).
fn reuse_weight(r : Reservoir, pHatNow : f32) -> f32 {
  let pHatSrc = max(reservoir_pHat(r), 1e-6);
  if (r.M <= 0.0) { return 0.0; }
  return (pHatNow / pHatSrc) * r.wSum;
}

// Target function for a sample q seen from p with normal n:
//   pHat = luminance(Li) * cos(theta)
// With this target the cosine cancels in the final estimate
//   W * f = wSum/(M*pHat) * Li*cos = wSum/M * Li/luminance(Li).
fn target_at(p : vec3f, n : vec3f, q : vec3f, li : vec3f) -> f32 {
  let wi = normalize(q - p);
  return luminance(li) * max(dot(n, wi), 0.0);
}

// Validate a neighbour/history sample at p (reconnection-shift style): the
// sample position must be visible from p and the surfaces must be similar.
fn validate(r : Reservoir, p : vec3f, n : vec3f) -> bool {
  let dir = r.x.xyz - p;
  let dist = length(dir);
  if (dist < EPS) { return false; }
  let wi = dir / dist;
  if (dot(wi, n) <= 0.0) { return false; }
  if (dot(r.n.xyz, n) < U.params2.w) { return false; }
  if (occluded(p + n * EPS, wi, EPS, dist - EPS)) { return false; }
  return true;
}
