// Pass 5 - conservative upwind sediment transport.
// Face flux F = u_face * (u_face > 0 ? s_upwind_left : s_upwind_right), so the
// divergence telescopes and total sediment is conserved (closed walls).

@group(0) @binding(1) var<storage, read> sedimentIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> sedimentOut: array<f32>;
@group(0) @binding(3) var<storage, read> velocity: array<vec2<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(params.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) {
    return;
  }
  let i = y * n + x;

  var fE = 0.0;
  if (x < n - 1) {
    let j = i + 1;
    let u = 0.5 * (velocity[i].x + velocity[j].x);
    fE = select(u * sedimentIn[j], u * sedimentIn[i], u > 0.0);
  }
  var fW = 0.0;
  if (x > 0) {
    let j = i - 1;
    let u = 0.5 * (velocity[j].x + velocity[i].x);
    fW = select(u * sedimentIn[i], u * sedimentIn[j], u > 0.0);
  }
  var fS = 0.0;
  if (y < n - 1) {
    let j = i + n;
    let u = 0.5 * (velocity[i].y + velocity[j].y);
    fS = select(u * sedimentIn[j], u * sedimentIn[i], u > 0.0);
  }
  var fN = 0.0;
  if (y > 0) {
    let j = i - n;
    let u = 0.5 * (velocity[j].y + velocity[i].y);
    fN = select(u * sedimentIn[i], u * sedimentIn[j], u > 0.0);
  }

  let sn = sedimentIn[i] - (params.dt / params.cellSize) * ((fE - fW) + (fS - fN));
  sedimentOut[i] = max(0.0, sn);
}
