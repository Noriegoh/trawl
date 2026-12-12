// Resolve pass: turn the final reservoir into filtered indirect radiance.
// Converts the RIS irradiance estimate into outgoing radiance with the
// Lambert BRDF of the visible surface, then applies an edge-aware 3x3 blur
// (normal / depth similarity) to cut residual ReSTIR noise.
// Bindings: 2 gbuf0, 3 gbuf1, 4 gbuf2, 5..8 final reservoir.

@group(0) @binding(2) var gbuf0 : texture_2d<f32>;
@group(0) @binding(3) var gbuf1 : texture_2d<f32>;
@group(0) @binding(4) var gbuf2 : texture_2d<f32>;
@group(0) @binding(5) var finalX : texture_2d<f32>;
@group(0) @binding(6) var finalN : texture_2d<f32>;
@group(0) @binding(7) var finalLo : texture_2d<f32>;
@group(0) @binding(8) var finalStats : texture_2d<f32>;

fn indirect_at(coord : vec2i) -> vec3f {
  let g0 = textureLoad(gbuf0, coord, 0);
  if (g0.w >= INF) { return vec3f(0.0); }
  let albedo = textureLoad(gbuf2, coord, 0).rgb;
  let r = load_reservoir(textureLoad(finalX, coord, 0), textureLoad(finalN, coord, 0),
                         textureLoad(finalLo, coord, 0), textureLoad(finalStats, coord, 0).xy);
  // the reservoir estimate is incoming radiance; the Lambert BRDF turns it
  // into outgoing radiance
  return albedo / PI * reservoir_estimate(r);
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  let coord = vec2i(in.uv * U.resolution.xy);
  let g0 = textureLoad(gbuf0, coord, 0);
  if (g0.w >= INF) { return vec4f(0.0); }
  let n = textureLoad(gbuf1, coord, 0).xyz;

  var sum = indirect_at(coord);
  var weight = 1.0;
  for (var y = -1; y <= 1; y = y + 1) {
    for (var x = -1; x <= 1; x = x + 1) {
      if (x == 0 && y == 0) { continue; }
      let nc = clamp(coord + vec2i(x, y), vec2i(0), vec2i(U.resolution.xy) - 2);
      let ng0 = textureLoad(gbuf0, nc, 0);
      if (ng0.w >= INF) { continue; }
      let nn = textureLoad(gbuf1, nc, 0).xyz;
      let wn = max(dot(nn, n), 0.0);
      let dz = abs(ng0.w - g0.w) / max(g0.w, 1e-3);
      if (wn < 0.8 || dz > 0.05) { continue; }
      let w = wn * exp(-dz * 20.0);
      sum += indirect_at(nc) * w;
      weight += w;
    }
  }
  return vec4f(sum / weight, 1.0);
}
