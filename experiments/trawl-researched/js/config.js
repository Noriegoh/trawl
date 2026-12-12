// Shared constants and the parameter record used by both the GPU pipeline
// and the CPU reference. Both sides read the same numbers, which is what makes
// the GPU-vs-CPU comparison meaningful.

export const CELL_SIZE = 0.5; // m per grid cell (dx)
export const GRAVITY = 9.81; // m/s^2
export const MAX_GRID = 512;
export const MIN_GRID = 32;
export const DEFAULT_GRID = 256;

// Capacity law coefficient: capacity [m] = CAPACITY_SCALE * Kc * sqrt(|v|) * dx.
// The sqrt(speed) shear dependence and this constant are calibration choices
// of this implementation, not values taken from the research corpus. The
// virtual-pipe velocity has no drag term, so speeds are inviscid and large;
// the coefficient is chosen so a typical 1 m/s flow carries a few millimetres
// of sediment, which keeps the erosion cap a safety net rather than the
// normal operating regime.
export const CAPACITY_SCALE = 0.01; // s^0.5
export const MAX_EROSION = 0.002; // m per step, hard cap on bed change

export const PARAM_DEFS = [
  { key: 'rainRate', label: 'Rain rate', min: 0, max: 0.05, step: 0.0005, value: 0.008, unit: 'm/s' },
  { key: 'erosion', label: 'Erosion strength (Kc)', min: 0, max: 2, step: 0.01, value: 0.5 },
  { key: 'criticalSpeed', label: 'Detachment threshold', min: 0, max: 0.5, step: 0.005, value: 0.05, unit: 'm/s' },
  { key: 'deposition', label: 'Deposition (Kd)', min: 0, max: 2, step: 0.01, value: 0.4 },
  { key: 'evaporation', label: 'Evaporation', min: 0, max: 0.2, step: 0.001, value: 0.01, unit: '1/s' },
  { key: 'infiltration', label: 'Infiltration', min: 0, max: 0.1, step: 0.0005, value: 0.004, unit: 'm/s' },
  { key: 'dt', label: 'Timestep', min: 0.005, max: 0.2, step: 0.005, value: 0.05, unit: 's' },
  { key: 'thermalRate', label: 'Thermal slumping', min: 0, max: 0.2, step: 0.001, value: 0.02 },
  { key: 'talusAngle', label: 'Talus angle', min: 15, max: 60, step: 1, value: 38, unit: 'deg' },
];

export function defaultParams() {
  const p = {};
  for (const d of PARAM_DEFS) p[d.key] = d.value;
  return p;
}

// The uniform block must match `struct Params` in shaders/common.wgsl
// slot-for-slot. 16 fields of 4 bytes = 64 bytes (a multiple of 16).
export const UNIFORM_BYTES = 64;

export function packUniforms(params, gridSize) {
  const buf = new ArrayBuffer(UNIFORM_BYTES);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  u[0] = gridSize >>> 0;
  f[1] = CELL_SIZE;
  f[2] = GRAVITY;
  f[3] = params.dt;
  f[4] = params.rainRate;
  f[5] = params.erosion;
  f[6] = params.deposition;
  f[7] = params.evaporation;
  f[8] = params.infiltration;
  f[9] = params.thermalRate;
  f[10] = Math.tan((params.talusAngle * Math.PI) / 180);
  f[11] = MAX_EROSION;
  f[12] = CAPACITY_SCALE;
  f[13] = params.criticalSpeed;
  // f[14..15] padding
  return buf;
}

// Courant number for the virtual-pipe update: c = sqrt(g d) dt / dx. The free
// surface gravity-wave speed sqrt(g d) is the fastest signal carried by the
// flux equation, so this is the relevant CFL constraint.
export function courantNumber(maxDepth, params) {
  return (Math.sqrt(GRAVITY * Math.max(maxDepth, 0)) * params.dt) / CELL_SIZE;
}
