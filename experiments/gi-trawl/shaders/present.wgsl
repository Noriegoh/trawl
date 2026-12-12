// Presentation pass: edge-aware spatial denoise of the accumulated buffers,
// GI on/off/split selection, exposure, ACES-style tonemap and sRGB encode.
//
// The accumulation is already a temporal average; this pass only filters
// spatially (bilateral using the primary-hit normal/depth guide buffer).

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

@group(0) @binding(0) var<storage, read> accumFull: array<vec4f>;
@group(0) @binding(1) var<storage, read> accumDirect: array<vec4f>;
@group(0) @binding(2) var<storage, read> gbuffer: array<vec4f>;
@group(0) @binding(3) var<uniform> uf: Uniforms;

fn aces(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let x = clamp(c, vec3f(0.0), vec3f(1.0));
  let lo = x * 12.92;
  let hi = 1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, x <= vec3f(0.0031308));
}

@vertex
fn vsMain(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(pos[vi], 0.0, 1.0);
}

@fragment
fn fsMain(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let res = uf.resolution;
  let px = min(u32(fc.x), res.x - 1u);
  let py = min(u32(fc.y), res.y - 1u);
  let idx = py * res.x + px;

  let g0 = gbuffer[idx];
  let n0 = g0.xyz;
  let d0 = g0.w;

  // Radius 2 (5x5) when denoising, radius 0 (identity) otherwise.
  let radius: i32 = select(0i, 2i, uf.denoise == 1u);
  var sumF = vec3f(0.0);
  var sumD = vec3f(0.0);
  var wsum = 0.0;

  for (var dy = -radius; dy <= radius; dy = dy + 1) {
    let qy = i32(py) + dy;
    if (qy < 0 || qy >= i32(res.y)) {
      continue;
    }
    for (var dx = -radius; dx <= radius; dx = dx + 1) {
      let qx = i32(px) + dx;
      if (qx < 0 || qx >= i32(res.x)) {
        continue;
      }
      let j = u32(qy) * res.x + u32(qx);
      let gj = gbuffer[j];
      let normalTerm = max(dot(n0, gj.xyz), 0.0);
      let depthTerm = abs(d0 - gj.w);
      let w = exp(-depthTerm * 4.0)
        * pow(normalTerm, 16.0)
        * exp(-f32(dx * dx + dy * dy) * 0.15);
      sumF += w * accumFull[j].rgb;
      sumD += w * accumDirect[j].rgb;
      wsum += w;
    }
  }

  let inv = 1.0 / max(wsum, 1e-6);
  var col = sumF * inv;

  var showDirect = uf.giMode == 0u;
  if (uf.giMode == 2u) {
    showDirect = f32(px) > uf.splitPos * f32(res.x);
  }
  if (showDirect) {
    col = sumD * inv;
  }

  // Divider line for the split view.
  if (uf.giMode == 2u) {
    let sx = u32(uf.splitPos * f32(res.x));
    if (px == sx) {
      col = vec3f(1.0, 0.55, 0.1);
    }
  }

  col = aces(col * uf.exposure);
  return vec4f(linearToSrgb(col), 1.0);
}
