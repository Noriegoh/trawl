// Camera: orbit controls + WebGPU clip-space matrix (perspectiveZO).

import { lookAt, multiply, perspectiveZO, add, scale, normalize, sub, dot } from "./mat4.js";

export class Camera {
  constructor() {
    this.target = [0, 1.6, -2.0];
    this.distance = 13.0;
    this.yaw = 0.45;
    this.pitch = 0.42;
    this.fovY = (50 * Math.PI) / 180;
    this.near = 0.1;
    this.far = 120;
    this.aspect = 16 / 9;
    this.position = [0, 0, 0];
    this.view = null;
    this.proj = null;
    this.viewProj = null;
  }

  update() {
    const cp = Math.cos(this.pitch);
    const offset = [
      Math.sin(this.yaw) * cp * this.distance,
      Math.sin(this.pitch) * this.distance,
      Math.cos(this.yaw) * cp * this.distance,
    ];
    this.position = add(this.target, offset);
    const up = [0, 1, 0];
    this.view = lookAt(this.position, this.target, up);
    this.proj = perspectiveZO(this.fovY, this.aspect, this.near, this.far);
    this.viewProj = multiply(this.proj, this.view);
    return this;
  }

  orbit(dx, dy) {
    this.yaw -= dx * 0.005;
    this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.005));
    this.update();
  }

  zoom(delta) {
    this.distance = Math.max(2.5, Math.min(40, this.distance * Math.exp(delta * 0.001)));
    this.update();
  }

  pan(dx, dy) {
    const forward = normalize(sub(this.target, this.position));
    const right = normalize([forward[2], 0, -forward[0]]);
    const up = [0, 1, 0];
    const k = this.distance * 0.002;
    this.target = add(this.target, add(scale(right, -dx * k), scale(up, dy * k)));
    this.update();
  }

  forward() {
    return normalize(sub(this.target, this.position));
  }
}
