// G-buffer pass: primary visibility and surface attributes.
//   g0 : rgb world position, w linear depth
//   g1 : rgb normal, w 1 if hit else 0
//   g2 : rgb albedo, w emission luminance

@fragment
fn fs_main(in : VSOut) -> GbufOut {
  let rd = primary_ray(in.uv);
  let hit = trace_scene(U.cameraPos.xyz, rd, INF);

  var out : GbufOut;
  if (hit.prim < 0) {
    out.g0 = vec4f(0.0, 0.0, 0.0, INF);
    out.g1 = vec4f(0.0, 1.0, 0.0, 0.0);
    out.g2 = vec4f(0.0);
    return out;
  }
  let p = U.cameraPos.xyz + rd * hit.t;
  out.g0 = vec4f(p, hit.t);
  out.g1 = vec4f(hit.normal, 1.0);
  out.g2 = vec4f(hit.albedo, luminance(hit.emission));
  return out;
}
