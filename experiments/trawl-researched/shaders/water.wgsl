// Pass 2: water depth update and depth-averaged velocity.
//   d' = d + rain*dt + (inflow - outflow)*dt/A - evaporation*dt - infiltration
//   inflow  = fluxR(left) + fluxL(right) + fluxB(top) + fluxT(bottom)
//   outflow = fluxL + fluxR + fluxT + fluxB      (this cell)
// The velocity averages the two opposing face discharges and divides by depth
// and width, giving the physical discharge per unit width over depth. It is
// non-zero for uniform slope-driven flow and vanishes on flat water.

@group(0) @binding(1) var<storage, read> stateIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> stateOut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fluxIn: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(P.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) { return; }

  let i = cellIndex(x, y);
  let c = stateIn[i];
  let f = fluxIn[i];
  let area = P.cellSize * P.cellSize;

  var inflow = 0.0;
  if (x > 0) { inflow = inflow + fluxIn[i - 1u].y; }
  if (x < n - 1) { inflow = inflow + fluxIn[i + 1u].x; }
  if (y > 0) { inflow = inflow + fluxIn[i - P.gridSize].w; }
  if (y < n - 1) { inflow = inflow + fluxIn[i + P.gridSize].z; }
  let outflow = f.x + f.y + f.z + f.w;

  var d = c.y + P.rainRate * P.dt + (inflow - outflow) * P.dt / area;
  d = max(d - P.evaporation * P.dt, 0.0);
  let infiltrated = min(P.infiltration * P.dt, d);
  d = max(d - infiltrated, 0.0);

  let denom = 2.0 * max(d, 1e-4) * P.cellSize;
  // Face discharges are signed positive right/down:
  //   Qx(i-1/2) = fr(i-1) - fl(i),  Qx(i+1/2) = fr(i) - fl(i+1)
  // fl(i) is zero at the left wall and fr(i) at the right wall, so the two
  // interior terms are all that is needed; missing neighbour faces are zero.
  var qx = f.y - f.x;
  if (x > 0) { qx = qx + fluxIn[i - 1u].y; }
  if (x < n - 1) { qx = qx - fluxIn[i + 1u].x; }
  var qy = f.w - f.z;
  if (y > 0) { qy = qy + fluxIn[i - P.gridSize].w; }
  if (y < n - 1) { qy = qy - fluxIn[i + P.gridSize].z; }
  let u = qx / denom;
  let v = qy / denom;
  stateOut[i] = vec4<f32>(c.x, d, c.z, sqrt(u * u + v * v));
}
