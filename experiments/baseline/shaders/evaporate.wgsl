// Pass 6 - evaporation / infiltration.
// d' = d * max(0, 1 - Ke*dt).  Multiplicative, so no cell can go negative.

@group(0) @binding(1) var<storage, read> waterIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> waterOut: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(params.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) {
    return;
  }
  let i = y * n + x;
  waterOut[i] = waterIn[i] * max(0.0, 1.0 - params.evaporation * params.dt);
}
