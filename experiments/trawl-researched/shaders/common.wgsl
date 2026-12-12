// Shared declarations prepended to every shader at load time.
// There is no build step: js/wgslLoader.js fetches common.wgsl and the pass
// file and concatenates them.
//
// struct Params must match js/config.js packUniforms() slot-for-slot:
// 16 x 4-byte fields = 64 bytes.

struct Params {
  gridSize: u32,
  cellSize: f32,
  gravity: f32,
  dt: f32,
  rainRate: f32,
  erosion: f32,
  deposition: f32,
  evaporation: f32,
  infiltration: f32,
  thermalRate: f32,
  talusTan: f32,
  maxErosion: f32,
  capacityScale: f32,
  criticalSpeed: f32,
  pad0: f32,
  pad1: f32,
};

@group(0) @binding(0) var<uniform> P: Params;

fn cellIndex(x: i32, y: i32) -> u32 {
  return u32(y) * P.gridSize + u32(x);
}
