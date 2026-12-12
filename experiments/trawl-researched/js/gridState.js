// Flat-array layout for one simulation grid. Every field is an n*n array in
// row-major order (index = y*n + x).
//
// On the GPU the state lives in four storage buffers of vec4<f32>:
//   state = (terrain height h, water depth d, suspended sediment s, speed |v|)
//   flux  = (fluxL, fluxR, fluxT, fluxB)      per-edge discharge, m^3/s
// The CPU reference keeps the same fields plus the flux scratch, so the two
// implementations line up one-to-one.
//
// The dtype defaults to Float32Array. Pass Float64Array for the high-precision
// reference: JS arithmetic is fp64 either way, so a Float64Array state measures
// the algorithmic error while Float32Array measures the mixed-precision error
// the GPU actually produces (storage writes round to fp32).

export class GridState {
  constructor(n, dtype = Float32Array) {
    this.n = n;
    this.dtype = dtype;
    this.h = new dtype(n * n);
    this.d = new dtype(n * n);
    this.s = new dtype(n * n);
    this.speed = new dtype(n * n);
    this.fluxL = new dtype(n * n);
    this.fluxR = new dtype(n * n);
    this.fluxT = new dtype(n * n);
    this.fluxB = new dtype(n * n);
  }

  clone(dtype = this.dtype) {
    const c = new GridState(this.n, dtype);
    for (const k of ['h', 'd', 's', 'speed', 'fluxL', 'fluxR', 'fluxT', 'fluxB']) {
      c[k].set(this[k]);
    }
    return c;
  }

  waterVolume() {
    let sum = 0;
    for (let i = 0; i < this.d.length; i++) sum += this.d[i];
    return sum;
  }

  sedimentVolume() {
    let sum = 0;
    for (let i = 0; i < this.s.length; i++) sum += this.s[i];
    return sum;
  }

  terrainVolume() {
    let sum = 0;
    for (let i = 0; i < this.h.length; i++) sum += this.h[i];
    return sum;
  }

  // (h + s) is invariant under the erosion pass and the advection pass.
  bedPlusLoad() {
    let sum = 0;
    for (let i = 0; i < this.h.length; i++) sum += this.h[i] + this.s[i];
    return sum;
  }
}
