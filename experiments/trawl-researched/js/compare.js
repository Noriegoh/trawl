// Per-field error comparison between GPU readback and CPU reference states,
// shared by the browser validation button and validate/validate.mjs so both
// apply exactly the same tolerance.
//
// The tolerance is on the relative measure max|gpu - cpu| / max|cpu| per field.
// validate/validate.mjs measures the fp32-storage vs fp64 reference floor for
// one step at about 1e-4 (dominated by the suspended load s, whose magnitude is
// ~1e-5). 1e-3 leaves an order of magnitude for differences in
// order-of-operations between WGSL and JS (FMA contraction, summation order)
// while still catching any pass-level mistake, which produces O(1) errors.
export const TOLERANCE = 1e-3;

export function compareStates(gpu, cpu, tolerance = TOLERANCE) {
  const fields = {
    h: [gpu.h, cpu.h],
    d: [gpu.d, cpu.d],
    s: [gpu.s, cpu.s],
    speed: [gpu.speed, cpu.speed],
  };
  const out = { pass: true, tolerance };
  for (const [name, [a, b]] of Object.entries(fields)) {
    let max = 0;
    let sum = 0;
    let scale = 0;
    for (let i = 0; i < a.length; i++) {
      const e = Math.abs(a[i] - b[i]);
      if (e > max) max = e;
      sum += e * e;
      const ab = Math.abs(b[i]);
      if (ab > scale) scale = ab;
    }
    const rms = Math.sqrt(sum / a.length);
    const rel = max / Math.max(scale, 1e-6);
    out[name] = { max, rms, rel };
    if (rel > tolerance) out.pass = false;
  }
  return out;
}
