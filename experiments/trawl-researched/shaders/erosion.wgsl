// Pass 3: capacity-driven erosion / deposition.
//   excess   = max(|v| - vc, 0)                            vc = detachment threshold
//   capacity = capacityScale * Kc * sqrt(excess) * dx      [m]
//   rate     = 1 if capacity > s else Kd
//   delta    = (capacity - s) * rate * dt                  [m of bed -> load]
// Erosion (delta > 0) is limited by the available bed and by maxErosion;
// deposition (delta < 0) is limited by the suspended load. The bed loses
// exactly what the suspended load gains, so h + s is invariant.
// The threshold implements the corpus idea that detached material only moves
// once the driving force exceeds a resisting one; below vc the capacity is
// zero and no erosion occurs.
// Each invocation touches only its own cell, so this pass is safe in place.

@group(0) @binding(1) var<storage, read_write> state: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(P.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) { return; }

  let i = cellIndex(x, y);
  var c = state[i];
  if (c.y <= 1e-5) { return; }

  let excess = max(c.w - P.criticalSpeed, 0.0);
  let capacity = P.capacityScale * P.erosion * sqrt(excess) * P.cellSize;
  var rate = P.deposition;
  if (capacity > c.z) { rate = 1.0; }
  var delta = (capacity - c.z) * rate * P.dt;
  if (delta > 0.0) {
    delta = min(delta, P.maxErosion);
    delta = min(delta, c.x);
  } else {
    delta = max(delta, -c.z);
  }
  c.x = c.x - delta;
  c.z = max(c.z + delta, 0.0);
  state[i] = c;
}
