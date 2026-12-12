// Terrain + water display shader (vertex + fragment in one module).
// Loaded together with common.wgsl (for Params and P), like the compute passes.
// Reads the simulation state buffer (storage, read-only), derives a normal
// from the height gradient, applies Lambert shading with a sky term, and tints
// water by depth and flow speed. Also tints freshly moved sediment.

@group(0) @binding(1) var<storage, read> stateView: array<vec4<f32>>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vi: u32) -> VSOut {
  // (0,0), (2,0), (0,2) in clip space -> one triangle covering [-1,1]^2.
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var o: VSOut;
  o.pos = vec4<f32>(p[vi], 0.0, 1.0);
  o.uv = p[vi] * 0.5 + 0.5;
  return o;
}

fn sampleCell(x: i32, y: i32, n: i32) -> vec4<f32> {
  let cx = clamp(x, 0, n - 1);
  let cy = clamp(y, 0, n - 1);
  return stateView[u32(cy) * P.gridSize + u32(cx)];
}

fn terrainColor(height: f32, slope: f32) -> vec3<f32> {
  let rock = vec3<f32>(0.42, 0.38, 0.34);
  let grass = vec3<f32>(0.30, 0.46, 0.24);
  let sand = vec3<f32>(0.72, 0.65, 0.45);
  let snow = vec3<f32>(0.9, 0.92, 0.95);
  var c = mix(grass, sand, clamp((height - 8.0) / 6.0, 0.0, 1.0));
  c = mix(c, rock, clamp(slope * 1.4, 0.0, 1.0));
  c = mix(c, snow, clamp((height - 14.5) / 1.5, 0.0, 1.0));
  return c;
}

@fragment
fn fsMain(frag: VSOut) -> @location(0) vec4<f32> {
  let n = i32(P.gridSize);
  let x = i32(floor(frag.uv.x * f32(n)));
  let y = i32(floor(frag.uv.y * f32(n)));
  let c = sampleCell(x, y, n);
  let dx = (sampleCell(x + 1, y, n).x - sampleCell(x - 1, y, n).x) / (2.0 * P.cellSize);
  let dy = (sampleCell(x, y + 1, n).x - sampleCell(x, y - 1, n).x) / (2.0 * P.cellSize);
  let normal = normalize(vec3<f32>(-dx, -dy, 1.0));
  let slope = sqrt(dx * dx + dy * dy);

  let lightDir = normalize(vec3<f32>(0.4, 0.55, 0.8));
  let diffuse = max(dot(normal, lightDir), 0.0);
  var color = terrainColor(c.x, slope) * (0.35 + diffuse * 0.85);

  // Sediment tint: freshly moved material looks lighter and warmer.
  color = mix(color, vec3<f32>(0.55, 0.48, 0.34), clamp(c.z * 40.0, 0.0, 0.35));

  // Water overlay: depth tints towards blue, flow speed brightens to foam.
  if (c.y > 1e-4) {
    let alpha = clamp(c.y * 30.0, 0.0, 0.78);
    let water = mix(vec3<f32>(0.10, 0.32, 0.60), vec3<f32>(0.65, 0.85, 0.95),
                    clamp(c.w * 0.5, 0.0, 1.0));
    color = mix(color, water, alpha);
  }
  return vec4<f32>(color, 1.0);
}
