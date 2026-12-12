// Deterministic PCG hash + RNG, mirrored by shaders/common.wgsl.
// integer_hash / rngNext must stay bit-identical to the WGSL versions so the
// GPU image can be compared against the CPU reference (check/cpu_check.mjs).

export function integerHash(v) {
  v = Math.imul(v, 0x343fd) + 0x269ec3;
  v = Math.imul(v ^ (v >>> 15), 0x2c1b3c6d);
  v = Math.imul(v ^ (v >>> 12), 0x297a2d39);
  return (v ^ (v >>> 15)) >>> 0;
}

export function hashCombine(seed, x, y) {
  return integerHash((seed ^ integerHash(Math.imul(x, 0x1746f) ^ y)) >>> 0);
}

// Returns { value: uint32, state: uint32 }.
export function rngNext(state) {
  let s = (Math.imul(state, 747796405) + 2891336453) >>> 0;
  let word = Math.imul(((s >>> ((s >>> 28) + 4)) ^ s), 277803737) >>> 0;
  word = ((word >>> 22) ^ word) >>> 0;
  return { value: word, state: s };
}

export function rngFloat(state) {
  const r = rngNext(state);
  return { value: (r.value >>> 8) / 16777216, state: r.state };
}

// Uniform on [0,1) from a 32-bit value.
export function toFloat01(v) {
  return (v >>> 8) / 16777216;
}
