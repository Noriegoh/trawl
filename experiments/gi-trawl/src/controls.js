// Orbit camera controls: left-drag orbits, right-drag (or shift-drag) pans,
// wheel zooms. Pointer events cover mouse, pen and touch.

import { add, clamp, normalize, scale } from './math.js';

export class OrbitControls {
  constructor(canvas, initial, onChange) {
    this.canvas = canvas;
    this.target = initial.target.slice();
    this.yaw = initial.yaw;
    this.pitch = initial.pitch;
    this.distance = initial.distance;
    this.onChange = onChange;
    this.drag = null;

    canvas.addEventListener('pointerdown', (e) => this.onPointerDown(e));
    canvas.addEventListener('pointermove', (e) => this.onPointerMove(e));
    canvas.addEventListener('pointerup', (e) => this.onPointerUp(e));
    canvas.addEventListener('pointercancel', (e) => this.onPointerUp(e));
    canvas.addEventListener('wheel', (e) => this.onWheel(e), { passive: false });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  onPointerDown(e) {
    this.canvas.setPointerCapture(e.pointerId);
    this.drag = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      pan: e.button === 2 || e.shiftKey,
    };
  }

  onPointerMove(e) {
    if (!this.drag || this.drag.id !== e.pointerId) return;
    const dx = e.clientX - this.drag.x;
    const dy = e.clientY - this.drag.y;
    this.drag.x = e.clientX;
    this.drag.y = e.clientY;

    if (this.drag.pan) {
      // Pan in the camera plane, scaled by distance.
      const cp = Math.cos(this.pitch);
      const forward = normalize([
        -cp * Math.sin(this.yaw),
        -Math.sin(this.pitch),
        -cp * Math.cos(this.yaw),
      ]);
      const right = normalize([Math.cos(this.yaw), 0, -Math.sin(this.yaw)]);
      const up = normalize([
        -Math.sin(this.pitch) * Math.sin(this.yaw),
        Math.cos(this.pitch),
        -Math.sin(this.pitch) * Math.cos(this.yaw),
      ]);
      const s = this.distance * 0.0015;
      this.target = add(this.target, add(scale(right, -dx * s), scale(up, dy * s)));
    } else {
      this.yaw -= dx * 0.005;
      this.pitch = clamp(this.pitch + dy * 0.005, -1.2, 1.2);
    }
    this.onChange();
  }

  onPointerUp(e) {
    if (this.drag && this.drag.id === e.pointerId) {
      this.drag = null;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
    }
  }

  onWheel(e) {
    e.preventDefault();
    this.distance = clamp(this.distance * Math.exp(e.deltaY * 0.001), 2, 25);
    this.onChange();
  }

  reset(initial) {
    this.target = initial.target.slice();
    this.yaw = initial.yaw;
    this.pitch = initial.pitch;
    this.distance = initial.distance;
    this.onChange();
  }
}
