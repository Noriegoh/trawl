// Spatial resampling pass (ReSTIR GI spatial reuse).
// Neighbouring reservoirs of the current frame are validated against the
// centre pixel and merged with the same RIS rule.
// Bindings: 2 gbuf0, 3 gbuf1, 4..7 temporal reservoir.

@group(0) @binding(2) var gbuf0 : texture_2d<f32>;
@group(0) @binding(3) var gbuf1 : texture_2d<f32>;
@group(0) @binding(4) var temporalX : texture_2d<f32>;
@group(0) @binding(5) var temporalN : texture_2d<f32>;
@group(0) @binding(6) var temporalLo : texture_2d<f32>;
@group(0) @binding(7) var temporalStats : texture_2d<f32>;

@fragment
fn fs_main(in : VSOut) -> ReservoirOut {
  let coord = vec2i(in.uv * U.resolution.xy);
  let g0 = textureLoad(gbuf0, coord, 0);
  if (g0.w >= INF) { return store_reservoir(empty_reservoir()); }

  let p = g0.xyz;
  let n = textureLoad(gbuf1, coord, 0).xyz;
  let dims = vec2i(U.resolution.xy);

  // centre reservoir (already temporally resampled)
  var r = load_reservoir(textureLoad(temporalX, coord, 0), textureLoad(temporalN, coord, 0),
                         textureLoad(temporalLo, coord, 0), textureLoad(temporalStats, coord, 0).xy);
  if (r.M <= 0.0) { return store_reservoir(r); }

  let count = u32(U.params2.z);
  let radius = U.params2.y;
  for (var i : u32 = 0u; i < count; i = i + 1u) {
    let a1 = rand01_coord(coord, i * 2u + 11u);
    let a2 = rand01_coord(coord, i * 2u + 12u);
    let angle = 2.0 * PI * a1;
    let rr = sqrt(a2) * radius;
    let nc = clamp(coord + vec2i(vec2f(cos(angle), sin(angle)) * rr), vec2i(0), dims - 2);
    let ng0 = textureLoad(gbuf0, nc, 0);
    if (ng0.w >= INF) { continue; }
    let nn = textureLoad(gbuf1, nc, 0).xyz;
    if (dot(nn, n) < U.params2.w) { continue; }
    if (length(ng0.xyz - p) > U.params3.x * 8.0) { continue; }

    let cand = load_reservoir(textureLoad(temporalX, nc, 0), textureLoad(temporalN, nc, 0),
                              textureLoad(temporalLo, nc, 0), textureLoad(temporalStats, nc, 0).xy);
    if (cand.M <= 0.0 || !validate(cand, p, n)) { continue; }
    let pHat = target_at(p, n, cand.x.xyz, cand.Lo.rgb);
    let w = reuse_weight(cand, pHat);
    merge_sample(&r, cand.x, n, cand.Lo.rgb, pHat, w, rand01_coord(nc, i + 31u), cand.M);
  }
  return store_reservoir(r);
}
