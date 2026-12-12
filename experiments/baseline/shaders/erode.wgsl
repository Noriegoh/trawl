// Pass 4 - erosion / deposition.
// Sediment capacity C = Kc * sin(slope) * |v| * depth.  If C > s the bed erodes
// and sediment grows by the same amount; otherwise sediment deposits.  The
// exchange is exact, so terrain + sediment is conserved by this pass.

@group(0) @binding(1) var<storage, read> terrainIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> terrainOut: array<f32>;
@group(0) @binding(3) var<storage, read> water: array<f32>;
@group(0) @binding(4) var<storage, read> sedimentIn: array<f32>;
@group(0) @binding(5) var<storage, read_write> sedimentOut: array<f32>;
@group(0) @binding(6) var<storage, read> velocity: array<vec2<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(params.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) {
    return;
  }
  let i = y * n + x;

  // Central-difference bed slope, clamped at the wall boundaries.
  let xl = max(0, x - 1);
  let xr = min(n - 1, x + 1);
  let yl = max(0, y - 1);
  let yr = min(n - 1, y + 1);
  let bx = (terrainIn[y * n + xr] - terrainIn[y * n + xl]) / (f32(xr - xl) * params.cellSize);
  let by = (terrainIn[yr * n + x] - terrainIn[yl * n + x]) / (f32(yr - yl) * params.cellSize);
  let slope = sqrt(bx * bx + by * by);
  let sinA = slope / sqrt(1.0 + slope * slope);

  let v = velocity[i];
  let speed = sqrt(v.x * v.x + v.y * v.y);
  let capacity = params.capacity * sinA * speed * water[i];

  var bed = terrainIn[i];
  var sed = sedimentIn[i];
  if (capacity > sed) {
    let amount = params.erodeRate * (capacity - sed) * params.dt;
    bed -= amount;
    sed += amount;
  } else {
    let amount = min(params.depositRate * (sed - capacity) * params.dt, sed);
    bed += amount;
    sed -= amount;
  }
  terrainOut[i] = bed;
  sedimentOut[i] = sed;
}
