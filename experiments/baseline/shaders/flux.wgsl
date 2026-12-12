// Pass 1 - virtual-pipe flux update.
// For each of the four faces: f = max(0, f + g*dt*depth*Δh), then scale all
// outflows by K so that dt * Σf <= depth (no cell can drain more than it holds).

@group(0) @binding(1) var<storage, read> terrain: array<f32>;
@group(0) @binding(2) var<storage, read> water: array<f32>;
@group(0) @binding(3) var<storage, read> fluxIn: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fluxOut: array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(params.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) {
    return;
  }
  let i = y * n + x;
  let gdt = params.gravity * params.dt;
  let d = water[i] + params.rainRate * params.dt;
  let h = terrain[i] + water[i];
  let f = fluxIn[i];

  var fL = 0.0;
  var fR = 0.0;
  var fD = 0.0;
  var fU = 0.0;
  if (x > 0) {
    fL = max(0.0, f.x + gdt * d * (h - (terrain[i - 1] + water[i - 1])));
  }
  if (x < n - 1) {
    fR = max(0.0, f.y + gdt * d * (h - (terrain[i + 1] + water[i + 1])));
  }
  if (y < n - 1) {
    fD = max(0.0, f.z + gdt * d * (h - (terrain[i + n] + water[i + n])));
  }
  if (y > 0) {
    fU = max(0.0, f.w + gdt * d * (h - (terrain[i - n] + water[i - n])));
  }

  let total = fL + fR + fD + fU;
  let maxOut = d / params.dt;
  if (total > maxOut && total > 0.0) {
    let k = maxOut / total;
    fL *= k;
    fR *= k;
    fD *= k;
    fU *= k;
  }
  fluxOut[i] = vec4<f32>(fL, fR, fD, fU);
}
