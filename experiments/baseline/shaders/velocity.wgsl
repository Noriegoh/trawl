// Pass 3 - cell-centred velocity from face fluxes.
// Face velocity = net flux across the face / mean water depth on the face.
// The cell velocity is the average of its two faces, clamped for stability.

@group(0) @binding(1) var<storage, read> water: array<f32>;
@group(0) @binding(2) var<storage, read> flux: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> velocity: array<vec2<f32>>;

fn faceU(n: i32, x: i32, y: i32) -> f32 {
  if (x >= n - 1) {
    return 0.0;
  }
  let i = y * n + x;
  let j = i + 1;
  let fnet = flux[i].y - flux[j].x;
  let d = max(0.5 * (water[i] + water[j]), params.eps);
  return fnet / d;
}

fn faceV(n: i32, x: i32, y: i32) -> f32 {
  if (y >= n - 1) {
    return 0.0;
  }
  let i = y * n + x;
  let j = i + n;
  let fnet = flux[i].z - flux[j].w;
  let d = max(0.5 * (water[i] + water[j]), params.eps);
  return fnet / d;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(params.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) {
    return;
  }
  let i = y * n + x;

  var uW = 0.0;
  if (x > 0) {
    uW = faceU(n, x - 1, y);
  }
  var vN = 0.0;
  if (y > 0) {
    vN = faceV(n, x, y - 1);
  }
  let u = clamp(0.5 * (uW + faceU(n, x, y)), -params.maxSpeed, params.maxSpeed);
  let v = clamp(0.5 * (vN + faceV(n, x, y)), -params.maxSpeed, params.maxSpeed);
  velocity[i] = vec2<f32>(u, v);
}
