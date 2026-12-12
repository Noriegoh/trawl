// Shared uniform block, prepended to every compute pass at load time
// (see gpu-sim.js). Keep the field order in sync with PARAM_FLOATS there.

struct Params {
  gridSize: u32,
  step: u32,
  dt: f32,
  rainRate: f32,
  capacity: f32,
  erodeRate: f32,
  depositRate: f32,
  evaporation: f32,
  thermalRate: f32,
  talus: f32,
  gravity: f32,
  cellSize: f32,
  maxSpeed: f32,
  eps: f32,
  pad0: f32,
  pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;

fn cellIndex(x: i32, y: i32, n: i32) -> u32 {
  return u32(y * n + x);
}
