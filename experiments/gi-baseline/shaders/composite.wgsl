// Composite pass: direct lighting (area light, shadowed soft penumbra) +
// ambient occlusion + indirect GI, then ACES tone mapping and sRGB encode.
// Bindings: 2 gbuf0, 3 gbuf1, 4 gbuf2, 5 indirect (rgb).

@group(0) @binding(2) var gbuf0 : texture_2d<f32>;
@group(0) @binding(3) var gbuf1 : texture_2d<f32>;
@group(0) @binding(4) var gbuf2 : texture_2d<f32>;
@group(0) @binding(5) var indirect : texture_2d<f32>;

fn aces(x : vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linear_to_srgb(c : vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3f(0.0031308));
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  let coord = vec2i(in.uv * U.resolution.xy);
  let g0 = textureLoad(gbuf0, coord, 0);
  let exposure = U.params0.x;

  // sky background
  if (g0.w >= INF) {
    let sky = vec3f(0.05, 0.07, 0.1);
    return vec4f(linear_to_srgb(aces(sky * exposure)), 1.0);
  }

  let p = g0.xyz;
  let n = textureLoad(gbuf1, coord, 0).xyz;
  let g2 = textureLoad(gbuf2, coord, 0);
  let albedo = g2.rgb;
  var state = hash_combine(u32(U.params3.w), u32(coord.x), u32(coord.y));

  // direct lighting from the area light (soft shadow via cone sampling)
  let direct = light_radiance_at(p, n, albedo, &state);

  // ambient occlusion: short hemisphere occlusion for contact shading
  var occ = 0.0;
  let aoSamples = 6u;
  for (var i : u32 = 0u; i < aoSamples; i = i + 1u) {
    let d = sample_cosine_hemisphere(n, rand_float2(&state));
    if (occluded(p + n * EPS, d, EPS, 2.5)) { occ += 1.0; }
  }
  let ao = 1.0 - occ / f32(aoSamples);

  // indirect GI; side-by-side mode shows the right half without GI
  let giOn = U.params3.y > 0.5;
  let giMask = select(0.0, 1.0, giOn && (U.params4.z < 0.5 || in.uv.x < U.params4.y));
  let gi = select(vec3f(0.0), textureLoad(indirect, coord, 0).rgb, giMask > 0.5);

  let skyAmbient = albedo * vec3f(0.06, 0.085, 0.12);
  var color = direct + gi * U.params0.y + skyAmbient * ao;

  // emission of the visible object
  color += vec3f(1.0, 0.42, 0.12) * g2.w * 0.2;

  let mapped = aces(color * exposure);
  return vec4f(linear_to_srgb(mapped), 1.0);
}
