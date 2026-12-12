// Pass 8 - mass diagnostics.
// Each workgroup reduces its 8x8 tile into one vec4 (terrain, water, sediment,
// 0) written to diagOut[workgroup].  The CPU sums the partials on readback; this
// avoids relying on f32 atomics, which WebGPU does not provide.

@group(0) @binding(1) var<storage, read> terrain: array<f32>;
@group(0) @binding(2) var<storage, read> water: array<f32>;
@group(0) @binding(3) var<storage, read> sediment: array<f32>;
@group(0) @binding(4) var<storage, read_write> diagOut: array<vec4<f32>>;

var<workgroup> partial: array<vec4<f32>, 64>;

@compute @workgroup_size(8, 8)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let n = i32(params.gridSize);
  let x = i32(gid.x);
  let y = i32(gid.y);
  var v = vec4<f32>(0.0);
  if (x < n && y < n) {
    let i = y * n + x;
    v = vec4<f32>(terrain[i], water[i], sediment[i], water[i]);
  }
  partial[lid] = v;
  workgroupBarrier();
  if (lid == 0u) {
    var sum = vec3<f32>(0.0);
    var maxDepth = 0.0;
    for (var k = 0u; k < 64u; k++) {
      sum += partial[k].xyz;
      maxDepth = max(maxDepth, partial[k].w);
    }
    let perRow = (u32(n) + 7u) / 8u;
    diagOut[wid.y * perRow + wid.x] = vec4<f32>(sum, maxDepth);
  }
}
