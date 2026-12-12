// Path tracer with next-event estimation for a single spherical light.
//
// One invocation per pixel; each invocation traces `spp` samples and folds
// them into a running average stored in `accumFull` (all light transport)
// and `accumDirect` (direct light only, used for the GI-off comparison).
// The host resets the accumulation by setting sampleCount back to 0; the
// `n == 1` branch overwrites stale history so no buffer clear is needed.

struct Prim {
  center: vec3f,
  radius: f32,
  extent: vec3f,
  kind: u32,
  albedo: vec3f,
  material: u32,
  emission: vec3f,
  pad: f32,
};

struct Uniforms {
  resolution: vec2u,
  frameIndex: u32,
  sampleCount: u32,
  camPos: vec3f,
  tanHalfFov: f32,
  camForward: vec3f,
  aspect: f32,
  camRight: vec3f,
  maxBounces: u32,
  camUp: vec3f,
  spp: u32,
  lightIntensity: f32,
  exposure: f32,
  denoise: u32,
  splitPos: f32,
  giMode: u32,
  seed: u32,
  lightIndex: u32,
  primCount: u32,
};

@group(0) @binding(0) var<storage, read> prims: array<Prim>;
@group(0) @binding(1) var<storage, read_write> accumFull: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> accumDirect: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> gbuffer: array<vec4f>;
@group(0) @binding(4) var<uniform> uf: Uniforms;

const PI: f32 = 3.14159265359;
const MISS_T: f32 = 1e30;
const SURFACE_EPS: f32 = 1e-3;

struct Hit {
  t: f32,
  index: u32,
  normal: vec3f,
};

// Returns Hit(MISS_T, 0u, vec3f(0.0)) on a miss.
fn intersectPrim(prim: Prim, ro: vec3f, rd: vec3f) -> Hit {
  var best = Hit(MISS_T, 0u, vec3f(0.0));
  if (prim.kind == 0u) {
    // Axis-aligned box: slab test. A tiny denominator guard keeps
    // axis-parallel rays from producing NaNs.
    let safe = select(rd, vec3f(1e-12), abs(rd) < vec3f(1e-12));
    let inv = 1.0 / safe;
    let lo = (prim.center - prim.extent - ro) * inv;
    let hi = (prim.center + prim.extent - ro) * inv;
    let tmin = min(lo, hi);
    let tmax = max(lo, hi);
    let tNear = max(max(tmin.x, tmin.y), tmin.z);
    let tFar = min(min(tmax.x, tmax.y), tmax.z);
    if (tFar >= max(tNear, 0.0) && tFar > 0.0) {
      var t = tFar;
      if (tNear > 0.0) {
        t = tNear;
      }
      let p = ro + rd * t;
      let d = p - prim.center;
      let a = abs(d) / max(prim.extent, vec3f(1e-6));
      var n = vec3f(0.0, 1.0, 0.0);
      if (a.x >= a.y && a.x >= a.z) {
        n = vec3f(sign(d.x), 0.0, 0.0);
      } else if (a.y >= a.z) {
        n = vec3f(0.0, sign(d.y), 0.0);
      } else {
        n = vec3f(0.0, 0.0, sign(d.z));
      }
      best = Hit(t, 0u, n);
    }
  } else {
    // Sphere.
    let oc = ro - prim.center;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - prim.radius * prim.radius;
    let disc = b * b - c;
    if (disc >= 0.0) {
      let sq = sqrt(disc);
      var t = -b - sq;
      if (t <= 0.0) {
        t = -b + sq;
      }
      if (t > 0.0) {
        let p = ro + rd * t;
        best = Hit(t, 0u, normalize(p - prim.center));
      }
    }
  }
  return best;
}

fn intersectScene(ro: vec3f, rd: vec3f) -> Hit {
  var best = Hit(MISS_T, 0u, vec3f(0.0));
  for (var i = 0u; i < uf.primCount; i = i + 1u) {
    let h = intersectPrim(prims[i], ro, rd);
    if (h.t < best.t) {
      best = Hit(h.t, i, h.normal);
    }
  }
  return best;
}

fn pcg(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand(state: ptr<function, u32>) -> f32 {
  *state = pcg(*state);
  return f32(*state) / 4294967296.0;
}

// Cosine-weighted hemisphere sample around n.
fn cosineSample(n: vec3f, state: ptr<function, u32>) -> vec3f {
  let u1 = rand(state);
  let u2 = rand(state);
  let phi = 2.0 * PI * u2;
  let r = sqrt(u1);
  let local = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
  var up = vec3f(0.0, 1.0, 0.0);
  if (abs(n.y) > 0.999) {
    up = vec3f(1.0, 0.0, 0.0);
  }
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return normalize(t * local.x + b * local.y + n * local.z);
}

fn sampleLightSurface(state: ptr<function, u32>) -> vec3f {
  let light = prims[uf.lightIndex];
  let u1 = rand(state);
  let u2 = rand(state);
  let z = 1.0 - 2.0 * u1;
  let r = sqrt(max(0.0, 1.0 - z * z));
  let phi = 2.0 * PI * u2;
  return light.center + light.radius * vec3f(r * cos(phi), r * sin(phi), z);
}

// Next-event estimation of the spherical light for a Lambertian surface.
fn directLight(pos: vec3f, n: vec3f, albedo: vec3f, state: ptr<function, u32>) -> vec3f {
  let light = prims[uf.lightIndex];
  let p = sampleLightSurface(state);
  let toL = p - pos;
  let dist2 = dot(toL, toL);
  let dist = sqrt(dist2);
  if (dist < 1e-4) {
    return vec3f(0.0);
  }
  let wi = toL / dist;
  let cosS = dot(n, wi);
  let cosL = dot(normalize(p - light.center), -wi);
  if (cosS <= 0.0 || cosL <= 0.0) {
    return vec3f(0.0);
  }
  let occl = intersectScene(pos + n * SURFACE_EPS, wi);
  if (occl.t < dist - 1e-2) {
    return vec3f(0.0);
  }
  let area = 4.0 * PI * light.radius * light.radius;
  let le = light.emission * uf.lightIntensity;
  // f = albedo / PI, area-light estimator: f * Le * G * A
  return albedo * le * (cosS * cosL / dist2) * area / PI;
}

// Traces one camera path.
//  directOut: direct-light estimate at the primary hit (GI-off image)
//  primaryOut: normal.xyz + primary hit distance (denoiser guide buffer)
fn tracePath(
  ro: vec3f,
  rd: vec3f,
  state: ptr<function, u32>,
  directOut: ptr<function, vec3f>,
  primaryOut: ptr<function, vec4f>,
) -> vec3f {
  var radiance = vec3f(0.0);
  var direct = vec3f(0.0);
  var throughput = vec3f(1.0);
  var origin = ro;
  var dir = rd;
  *primaryOut = vec4f(0.0, 0.0, 1.0, 1e4);

  for (var bounce = 0u; bounce <= uf.maxBounces; bounce = bounce + 1u) {
    let h = intersectScene(origin, dir);
    if (h.t >= MISS_T) {
      break;
    }
    let prim = prims[h.index];
    let pos = origin + dir * h.t;
    let n = h.normal;
    if (bounce == 0u) {
      *primaryOut = vec4f(n, h.t);
    }

    if (h.index == uf.lightIndex) {
      // Light is handled by next-event estimation except when it is
      // directly visible to the camera.
      if (bounce == 0u) {
        radiance += prim.emission * uf.lightIntensity;
        direct += prim.emission * uf.lightIntensity;
      }
      break;
    }

    radiance += throughput * prim.emission;
    if (bounce == 0u) {
      direct += prim.emission;
    }

    if (bounce == uf.maxBounces) {
      break;
    }

    let dl = directLight(pos, n, prim.albedo, state);
    radiance += throughput * dl;
    if (bounce == 0u) {
      direct += dl;
    }

    let nd = cosineSample(n, state);
    throughput *= prim.albedo;
    origin = pos + n * SURFACE_EPS;
    dir = nd;
  }

  *directOut = direct;
  return radiance;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let res = uf.resolution;
  if (gid.x >= res.x || gid.y >= res.y) {
    return;
  }
  let idx = gid.y * res.x + gid.x;
  var n = uf.sampleCount;
  var accF = accumFull[idx];
  var accD = accumDirect[idx];
  var gbuf = vec4f(0.0, 0.0, 1.0, 1e4);

  for (var s = 0u; s < uf.spp; s = s + 1u) {
    var rng = pcg(idx * 1973u + pcg((uf.frameIndex * uf.spp + s) * 9277u + uf.seed));
    // Consume the RNG in separate statements: argument evaluation order is
    // not something to rely on for side-effecting calls.
    let jitterX = rand(&rng);
    let jitterY = rand(&rng);
    let jitter = vec2f(jitterX, jitterY);
    let uv = (vec2f(f32(gid.x), f32(gid.y)) + jitter) / vec2f(f32(res.x), f32(res.y));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let dir = normalize(
      uf.camForward
        + uf.camRight * (ndc.x * uf.tanHalfFov * uf.aspect)
        + uf.camUp * (ndc.y * uf.tanHalfFov)
    );

    var directOut = vec3f(0.0);
    var primary = vec4f(0.0, 0.0, 1.0, 1e4);
    let full = tracePath(uf.camPos, dir, &rng, &directOut, &primary);
    if (s == 0u) {
      gbuf = primary;
    }

    n = n + 1u;
    if (n == 1u) {
      // First sample after a reset: overwrite stale history.
      accF = vec4f(full, 1.0);
      accD = vec4f(directOut, 1.0);
    } else {
      accF = accF + (vec4f(full, 1.0) - accF) / f32(n);
      accD = accD + (vec4f(directOut, 1.0) - accD) / f32(n);
    }
  }

  accumFull[idx] = accF;
  accumDirect[idx] = accD;
  gbuffer[idx] = gbuf;
}
