// Pass 5: symmetric pairwise thermal relaxation (gather form, out of place).
//   move(a,b) = sign(a-b) * max(|a-b| - talusTan*dx, 0) * 0.5 * thermalRate
//   mR(i) = move(h(i), h(i+1))     right pair, owned by the left cell
//   mD(i) = move(h(i), h(i+n))     bottom pair, owned by the top cell
//   h'(i) = h(i) - mR(i) - mD(i) + mR(i-1) + mD(i-n)
// Both cells of a pair derive the same move from the immutable input, so the
// gather is deterministic and conserves bed volume. Writing to stateOut rather
// than state avoids the read/write race an in-place gather would have.

@group(0) @binding(1) var<storage, read> stateIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> stateOut: array<vec4<f32>>;

fn pairMove(ha: f32, hb: f32, threshold: f32, rate: f32) -> f32 {
  let diff = ha - hb;
  let ad = abs(diff);
  if (ad <= threshold) { return 0.0; }
  return sign(diff) * (ad - threshold) * 0.5 * rate;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(P.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) { return; }

  let i = cellIndex(x, y);
  let c = stateIn[i];
  let threshold = P.talusTan * P.cellSize;

  var h = c.x;
  if (x < n - 1) { h = h - pairMove(c.x, stateIn[i + 1u].x, threshold, P.thermalRate); }
  if (y < n - 1) { h = h - pairMove(c.x, stateIn[i + P.gridSize].x, threshold, P.thermalRate); }
  if (x > 0) { h = h + pairMove(stateIn[i - 1u].x, c.x, threshold, P.thermalRate); }
  if (y > 0) { h = h + pairMove(stateIn[i - P.gridSize].x, c.x, threshold, P.thermalRate); }
  stateOut[i] = vec4<f32>(h, c.y, c.z, c.w);
}
