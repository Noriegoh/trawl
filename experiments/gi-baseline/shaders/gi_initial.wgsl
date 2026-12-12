// Initial GI sample pass: indirect irradiance at the visible surface.
//   1. cosine-weighted bounce direction wi (pdf = cos/pi)
//   2. nearest hit q along wi
//   3. incoming radiance Li(q) = area-light contribution + emission(q)
//      (+ one extra diffuse bounce when bounceCount > 1)
//   4. target pHat(q) = luminance(Li) * cos(theta), RIS weight = pi * luminance(Li)
// The ReSTIR passes resample many such samples (temporal + spatial).
// Bindings: 2 gbuf0, 3 gbuf1.

@group(0) @binding(2) var gbuf0 : texture_2d<f32>;
@group(0) @binding(3) var gbuf1 : texture_2d<f32>;

@fragment
fn fs_main(in : VSOut) -> ReservoirOut {
  let coord = vec2i(in.uv * U.resolution.xy);
  let g0 = textureLoad(gbuf0, coord, 0);
  if (g0.w >= INF) { return store_reservoir(empty_reservoir()); }

  let p = g0.xyz;
  let n = textureLoad(gbuf1, coord, 0).xyz;
  var state = hash_combine(u32(U.params3.w), (u32(coord.x) * 7u) ^ u32(coord.y), u32(U.params0.w));

  var r = empty_reservoir();
  let samples = u32(max(1.0, U.params2.x));
  for (var s : u32 = 0u; s < samples; s = s + 1u) {
    let wi = sample_cosine_hemisphere(n, rand_float2(&state));
    let cosTheta = max(dot(n, wi), 1e-4);
    let pdf = cosTheta / PI;
    let hit = trace_scene(p + n * EPS, wi, INF);
    if (hit.prim < 0) { continue; }
    let q = p + wi * hit.t;
    var li = light_radiance_at(q, hit.normal, hit.albedo, &state);
    li += hit.emission;
    // Optional second bounce: gather diffuse light reflected by q itself.
    if (U.params0.z > 1.5) {
      let wi2 = sample_cosine_hemisphere(hit.normal, rand_float2(&state));
      let hit2 = trace_scene(q + hit.normal * EPS, wi2, INF);
      if (hit2.prim >= 0) {
        let q2 = q + wi2 * hit2.t;
        var li2 = light_radiance_at(q2, hit2.normal, hit2.albedo, &state);
        li2 += hit2.emission;
        // Lambert BRDF of q applied to the radiance arriving from q2
        li += hit.albedo * li2 / PI;
      }
    }
    let pHat = luminance(li) * cosTheta;
    // w = pHat / pdf = pi * luminance(li)
    merge_sample(&r, vec4f(q, hit.t), n, li, pHat, pHat / pdf, rand01(&state), 1.0);
  }
  return store_reservoir(r);
}
