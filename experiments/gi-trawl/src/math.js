// Small vector helpers shared by the renderer and the CPU-side checks.
// Vectors are plain 3-element arrays so they can be serialized or compared
// easily.

export const EPS = 1e-6;

export function add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function mul(a, b) {
  return [a[0] * b[0], a[1] * b[1], a[2] * b[2]];
}

export function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function length(a) {
  return Math.sqrt(dot(a, a));
}

export function normalize(a) {
  const l = length(a);
  if (l < EPS) return [0, 0, 0];
  return scale(a, 1 / l);
}

export function clamp(x, lo, hi) {
  return Math.min(Math.max(x, lo), hi);
}

// Orthonormal camera basis looking from `eye` towards `target`.
export function cameraBasis(eye, target, up = [0, 1, 0]) {
  const forward = normalize(sub(target, eye));
  let right = cross(forward, up);
  if (length(right) < EPS) {
    // Looking straight up/down: pick any perpendicular.
    right = cross(forward, [1, 0, 0]);
  }
  right = normalize(right);
  const trueUp = cross(right, forward);
  return { forward, right, up: trueUp };
}

// Eye position for an orbit camera.
export function orbitEye(target, yaw, pitch, distance) {
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  return [
    target[0] + distance * cp * Math.sin(yaw),
    target[1] + distance * sp,
    target[2] + distance * cp * Math.cos(yaw),
  ];
}
