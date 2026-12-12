// Packing between the CPU GridState and the GPU storage-buffer layout.
// Texel layout is (h, d, s, speed).

import { GridState } from './gridState.js';

export function packState(state) {
  const n = state.n;
  const out = new Float32Array(n * n * 4);
  for (let i = 0; i < n * n; i++) {
    out[i * 4] = state.h[i];
    out[i * 4 + 1] = state.d[i];
    out[i * 4 + 2] = state.s[i];
    out[i * 4 + 3] = state.speed[i];
  }
  return out;
}

export function unpackState(data, n, dtype = Float32Array) {
  const st = new GridState(n, dtype);
  for (let i = 0; i < n * n; i++) {
    st.h[i] = data[i * 4];
    st.d[i] = data[i * 4 + 1];
    st.s[i] = data[i * 4 + 2];
    st.speed[i] = data[i * 4 + 3];
  }
  return st;
}
