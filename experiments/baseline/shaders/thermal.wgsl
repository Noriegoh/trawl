// Pass 7 - thermal slumping.
// Material moves between neighbours when |Δh| exceeds the talus angle.  The
// amount moved for a pair (c, n) is computed from |Δh| only, so both cells
// derive the same value: cell c loses exactly what cell n gains and the total
// terrain mass is conserved.

@group(0) @binding(1) var<storage, read> terrainIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> terrainOut: array<f32>;

fn slump(h: f32, hn: f32) -> f32 {
  let dh = h - hn;
  let ad = abs(dh);
  if (ad <= params.talus) {
    return 0.0;
  }
  let move = min(
    params.thermalRate * params.dt * (ad - params.talus) * 0.25,
    (ad - params.talus) * 0.25
  );
  return select(move, -move, dh > 0.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(params.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= n || y >= n) {
    return;
  }
  let i = y * n + x;
  let h = terrainIn[i];
  var delta = 0.0;
  if (x > 0) {
    delta += slump(h, terrainIn[i - 1]);
  }
  if (x < n - 1) {
    delta += slump(h, terrainIn[i + 1]);
  }
  if (y > 0) {
    delta += slump(h, terrainIn[i - n]);
  }
  if (y < n - 1) {
    delta += slump(h, terrainIn[i + n]);
  }
  terrainOut[i] = h + delta;
}
