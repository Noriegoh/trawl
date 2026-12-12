// Temporal resampling pass (ReSTIR GI temporal reuse).
//   current sample : initial reservoir of this frame
//   history sample : previous frame's final reservoir, reprojected through
//                    the previous view-projection and validated
//   output         : reservoir with M capped to avoid stale history
// Bindings: 2 gbuf0, 3 gbuf1, 4..7 initial, 8..11 history, 12 prevG0, 13 prevG1.

@group(0) @binding(2) var gbuf0 : texture_2d<f32>;
@group(0) @binding(3) var gbuf1 : texture_2d<f32>;
@group(0) @binding(4) var initialX : texture_2d<f32>;
@group(0) @binding(5) var initialN : texture_2d<f32>;
@group(0) @binding(6) var initialLo : texture_2d<f32>;
@group(0) @binding(7) var initialStats : texture_2d<f32>;
@group(0) @binding(8) var historyX : texture_2d<f32>;
@group(0) @binding(9) var historyN : texture_2d<f32>;
@group(0) @binding(10) var historyLo : texture_2d<f32>;
@group(0) @binding(11) var historyStats : texture_2d<f32>;
@group(0) @binding(12) var prevG0 : texture_2d<f32>;
@group(0) @binding(13) var prevG1 : texture_2d<f32>;

@fragment
fn fs_main(in : VSOut) -> ReservoirOut {
  let coord = vec2i(in.uv * U.resolution.xy);
  let g0 = textureLoad(gbuf0, coord, 0);
  if (g0.w >= INF) { return store_reservoir(empty_reservoir()); }

  let p = g0.xyz;
  let n = textureLoad(gbuf1, coord, 0).xyz;
  let u = rand01_coord(coord, u32(U.params0.w) + 1u);

  // 1. current-frame reservoir
  let cur = load_reservoir(textureLoad(initialX, coord, 0), textureLoad(initialN, coord, 0),
                           textureLoad(initialLo, coord, 0), textureLoad(initialStats, coord, 0).xy);
  let pHatCur = target_at(p, n, cur.x.xyz, cur.Lo.rgb);
  let pdfCur = cosine_pdf(n, normalize(cur.x.xyz - p));

  var merged = empty_reservoir();
  merge_sample(&merged, cur.x, n, cur.Lo.rgb, pHatCur, pHatCur / max(pdfCur, 1e-6), u, 1.0);

  // 2. history reservoir, reprojected and validated (skipped on frame 0 /
  //    after a history reset, when prevG0 still holds stale data)
  let historyReady = U.params0.w > 0.0;
  var prevUv = vec3f(-1.0);
  if (historyReady) { prevUv = reproject(p); }
  if (historyReady && prevUv.z > 0.0 && prevUv.z < 1.0 && prevUv.x >= 0.0 && prevUv.y >= 0.0 && prevUv.x < 1.0 && prevUv.y < 1.0) {
    let hc = vec2i(prevUv.xy * U.resolution.xy);
    let pg0 = textureLoad(prevG0, hc, 0);
    let pn = textureLoad(prevG1, hc, 0).xyz;
    if (pg0.w < INF && dot(pn, n) > U.params2.w * 0.5) {
      let old = load_reservoir(textureLoad(historyX, hc, 0), textureLoad(historyN, hc, 0),
                               textureLoad(historyLo, hc, 0), textureLoad(historyStats, hc, 0).xy);
      if (old.M > 0.0 && validate(old, p, n)) {
        let pHatOld = target_at(p, n, old.x.xyz, old.Lo.rgb);
        let wOld = reuse_weight(old, pHatOld);
        merge_sample(&merged, old.x, n, old.Lo.rgb, pHatOld, wOld, u, old.M);
      }
    }
  }

  // 3. clamp the history length
  let maxM = max(1.0, U.params1.y * U.params1.w);
  if (merged.M > maxM) {
    merged.wSum *= maxM / merged.M;
    merged.M = maxM;
  }
  return store_reservoir(merged);
}
