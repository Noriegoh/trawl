// Pass 1: virtual-pipe flux.
// For each cell and each of its four edges, compute the outflow rate (m^3/s)
// driven by the difference in water-surface elevation:
//   q = A * g * dh / dx      [m^2 * m/s^2 * m / m = m^3/s]
// Domain edges are walls: no flux leaves the grid.
// The four rates are rescaled so a cell never exports more water than it holds
// in one timestep, which keeps the explicit update from going negative.

@group(0) @binding(1) var<storage, read> stateIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fluxOut: array<vec4<f32>>;

fn fluxTo(surface: f32, neighbour: vec4<f32>, area: f32, dx: f32, g: f32) -> f32 {
  let diff = surface - (neighbour.x + neighbour.y);
  if (diff <= 0.0) { return 0.0; }
  return area * g * diff / dx;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(P.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) { return; }

  let i = cellIndex(x, y);
  let c = stateIn[i];
  let surface = c.x + c.y;
  let area = P.cellSize * P.cellSize;

  var f = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  if (x > 0) { f.x = fluxTo(surface, stateIn[i - 1u], area, P.cellSize, P.gravity); }
  if (x < n - 1) { f.y = fluxTo(surface, stateIn[i + 1u], area, P.cellSize, P.gravity); }
  if (y > 0) { f.z = fluxTo(surface, stateIn[i - P.gridSize], area, P.cellSize, P.gravity); }
  if (y < n - 1) { f.w = fluxTo(surface, stateIn[i + P.gridSize], area, P.cellSize, P.gravity); }

  let total = f.x + f.y + f.z + f.w;
  let maxRate = c.y * area / P.dt;
  if (total > maxRate && total > 0.0) {
    f = f * (maxRate / total);
  }
  fluxOut[i] = f;
}
