// Pass 2 - water depth update from the new flux field.
// d' = d + rain*dt + dt * (Σ inflow from neighbours - Σ outflow).
// The flux pass already guaranteed dt*outflow <= d, so d' >= 0; the max() is
// a guard against floating-point edge cases.

@group(0) @binding(1) var<storage, read> waterIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> waterOut: array<f32>;
@group(0) @binding(3) var<storage, read> flux: array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(params.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) {
    return;
  }
  let i = y * n + x;
  let d = waterIn[i] + params.rainRate * params.dt;
  let f = flux[i];
  let outflow = f.x + f.y + f.z + f.w;

  var inflow = 0.0;
  if (x > 0) {
    inflow += flux[i - 1].y;
  }
  if (x < n - 1) {
    inflow += flux[i + 1].x;
  }
  if (y > 0) {
    inflow += flux[i - n].z;
  }
  if (y < n - 1) {
    inflow += flux[i + n].w;
  }

  waterOut[i] = max(0.0, d + params.dt * (inflow - outflow));
}
