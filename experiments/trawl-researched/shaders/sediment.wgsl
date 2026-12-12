// Pass 4: conservative upwind advection of suspended sediment (gather form).
//   conc(i) = s(i) / d(i)
//   donR(i) = fluxR(i) * dt * conc(i) / area     (donation through right face)
//   donB(i) = fluxB(i) * dt * conc(i) / area     (donation through bottom face)
//   s'(i)   = s(i) - donR(i) - donB(i) + donR(i-1) + donB(i-n)
// A donor's two donations are rescaled together if their sum exceeds s(i), so
// no cell exports more load than it holds. Every face has exactly one donor and
// one receiver, so total suspended load is invariant.
// donations() is a pure function of one cell's input state, so the gather can
// recompute its neighbours' donations exactly as the CPU reference does.

@group(0) @binding(1) var<storage, read> stateIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fluxIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> stateOut: array<vec4<f32>>;

fn donations(i: u32, x: i32, y: i32, n: i32) -> vec2<f32> {
  let c = stateIn[i];
  let f = fluxIn[i];
  var r = 0.0;
  var b = 0.0;
  if (c.y > 1e-6) {
    let conc = c.z / c.y;
    let area = P.cellSize * P.cellSize;
    if (x < n - 1 && f.y > 0.0) { r = f.y * P.dt * conc / area; }
    if (y < n - 1 && f.w > 0.0) { b = f.w * P.dt * conc / area; }
  }
  let total = r + b;
  if (total > c.z && total > 0.0) {
    let k = c.z / total;
    r = r * k;
    b = b * k;
  }
  return vec2<f32>(r, b);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(P.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) { return; }

  let i = cellIndex(x, y);
  let c = stateIn[i];
  let own = donations(i, x, y, n);

  var sNew = c.z - own.x - own.y;
  if (x > 0) { sNew = sNew + donations(i - 1u, x - 1, y, n).x; }
  if (y > 0) { sNew = sNew + donations(i - P.gridSize, x, y - 1, n).y; }
  stateOut[i] = vec4<f32>(c.x, c.y, max(sNew, 0.0), c.w);
}
