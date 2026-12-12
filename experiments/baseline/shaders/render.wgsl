// Terrain rendering: a procedurally generated grid mesh (no vertex/index
// buffers) displaced by the terrain heightfield, shaded in the fragment stage
// with a water-depth overlay.
//
// The heightfield is bound as r32float textures rather than storage buffers:
// WebGPU's default maxStorageBuffersInVertexStage is 0, while sampled textures
// are available in every stage. The textures are refreshed from the simulation
// buffers with copyBufferToTexture before each draw (see renderer.js).

struct RenderParams {
  viewProj: mat4x4<f32>,
  cameraPos: vec4<f32>,
  lightDir: vec4<f32>,
  gridSize: f32,
  heightScale: f32,
  worldSize: f32,
  time: f32,
  waterColor: vec4<f32>,
  terrainLow: vec4<f32>,
  terrainHigh: vec4<f32>,
  rockColor: vec4<f32>,
};

@group(0) @binding(0) var<uniform> rp: RenderParams;
@group(0) @binding(1) var terrainTex: texture_2d<f32>;
@group(0) @binding(2) var waterTex: texture_2d<f32>;

fn terrainAt(x: i32, y: i32) -> f32 {
  return textureLoad(terrainTex, vec2<i32>(x, y), 0).x;
}

fn waterAt(x: i32, y: i32) -> f32 {
  return textureLoad(waterTex, vec2<i32>(x, y), 0).x;
}

struct VSOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) height: f32,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VSOut {
  let n = i32(rp.gridSize);
  let quads = u32((n - 1) * (n - 1));
  let quad = vid / 6u;
  let corner = vid % 6u;
  if (quad >= quads) {
    var empty: VSOut;
    empty.position = vec4<f32>(0.0, 0.0, 2.0, 1.0); // outside the clip volume
    empty.uv = vec2<f32>(0.0);
    empty.height = 0.0;
    return empty;
  }
  let qx = i32(quad % u32(n - 1));
  let qy = i32(quad / u32(n - 1));
  // Two triangles per quad: (0,0) (1,0) (0,1) / (1,0) (1,1) (0,1)
  var cx = 0;
  var cy = 0;
  if (corner == 1u || corner == 3u) {
    cx = 1;
  }
  if (corner == 2u || corner == 5u) {
    cy = 1;
  }
  if (corner == 4u) {
    cx = 1;
    cy = 1;
  }
  let ix = qx + cx;
  let iy = qy + cy;
  let h = terrainAt(ix, iy);
  let u = f32(ix) / f32(n - 1);
  let v = f32(iy) / f32(n - 1);
  let wx = (u - 0.5) * rp.worldSize;
  let wz = (v - 0.5) * rp.worldSize;
  let wy = (h - 0.3) * rp.heightScale;
  var out: VSOut;
  out.position = rp.viewProj * vec4<f32>(wx, wy, wz, 1.0);
  out.uv = vec2<f32>(u, v);
  out.height = h;
  return out;
}

fn sampleNormal(n: i32, x: i32, y: i32, cellWorld: f32) -> vec3<f32> {
  let xl = max(0, x - 1);
  let xr = min(n - 1, x + 1);
  let yl = max(0, y - 1);
  let yr = min(n - 1, y + 1);
  let dx = (terrainAt(xr, y) - terrainAt(xl, y)) / f32(max(1, xr - xl));
  let dy = (terrainAt(x, yr) - terrainAt(x, yl)) / f32(max(1, yr - yl));
  let sx = dx * rp.heightScale / cellWorld;
  let sy = dy * rp.heightScale / cellWorld;
  return normalize(vec3<f32>(-sx, 1.0, -sy));
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let n = i32(rp.gridSize);
  let x = clamp(i32(in.uv.x * f32(n - 1) + 0.5), 0, n - 1);
  let y = clamp(i32(in.uv.y * f32(n - 1) + 0.5), 0, n - 1);
  let cellWorld = rp.worldSize / f32(n - 1);
  let normal = sampleNormal(n, x, y, cellWorld);
  let light = normalize(rp.lightDir.xyz);
  let diffuse = max(dot(normal, light), 0.0);

  let h = clamp(in.height / 0.7, 0.0, 1.0);
  var color = mix(rp.terrainLow.rgb, rp.terrainHigh.rgb, h);
  let slope = 1.0 - normal.y;
  color = mix(color, rp.rockColor.rgb, clamp(slope * 6.0, 0.0, 0.85));

  let depth = waterAt(x, y);
  let waterMix = clamp(depth * 10.0, 0.0, 0.8);
  let worldPos = vec3<f32>(
    (in.uv.x - 0.5) * rp.worldSize,
    (in.height - 0.3) * rp.heightScale,
    (in.uv.y - 0.5) * rp.worldSize
  );
  let viewDir = normalize(rp.cameraPos.xyz - worldPos);
  let halfV = normalize(light + viewDir);
  let spec = pow(max(dot(normal, halfV), 0.0), 64.0) * clamp(depth * 40.0, 0.0, 1.0);
  let waterCol = mix(rp.waterColor.rgb, vec3<f32>(0.95, 0.98, 1.0), spec);
  color = mix(color, waterCol, waterMix);

  let ambient = 0.35;
  let lit = color * (ambient + 0.85 * diffuse) + vec3<f32>(spec * 0.6);
  return vec4<f32>(lit, 1.0);
}
