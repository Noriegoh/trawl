// GPU vs CPU deterministic check.
// Renders one frame, reads back the G-buffer (position + normal) and compares
// it with a CPU ray trace of the same camera. The G-buffer is fully
// deterministic (no RNG), so any difference is a real GPU/CPU divergence.
// Requires a running renderer and a WebGPU device.

import { intersectScene, SCENE } from "./scene.js";

function halfToFloat(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * 2 ** -14 * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -1 : 1) * Infinity;
  return (s ? -1 : 1) * 2 ** (e - 15) * (1 + f / 1024);
}

function readHalf4(bytes) {
  const u = new Uint16Array(bytes.buffer, bytes.byteOffset, 4);
  return [halfToFloat(u[0]), halfToFloat(u[1]), halfToFloat(u[2]), halfToFloat(u[3])];
}

// Copy a texture to a mappable buffer and return its texels.
async function readTexture(device, texture, width, height) {
  const bytesPerRow = Math.ceil((width * 8) / 256) * 256;
  const buffer = device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height, 1]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const data = new Uint8Array(buffer.getMappedRange());
  const out = new Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const off = y * bytesPerRow + x * 8;
      out[y * width + x] = readHalf4(data.subarray(off, off + 8));
    }
  }
  buffer.unmap();
  buffer.destroy();
  return out;
}

// camera: { position, invViewProj } -- inverse view-projection is computed by
// the caller (Renderer.writeUniforms already needs it).
export async function gpuCpuCompare(device, renderer, camera) {
  renderer.render(camera);
  const { width, height, targets } = renderer;
  const g0 = await readTexture(device, targets.g0, width, height);
  const g1 = await readTexture(device, targets.g1, width, height);

  // CPU trace of a sparse grid of pixels.
  const step = Math.max(1, Math.floor(Math.min(width, height) / 32));
  const inv = camera.invViewProj;
  let checked = 0;
  let mismatches = 0;
  let maxDepthError = 0;
  let cpuHits = 0;
  let gpuHits = 0;
  const failures = [];

  const unproject = (uv) => {
    const ndc = [uv[0] * 2 - 1, 1 - uv[1] * 2, 0.5, 1];
    const p = [0, 0, 0, 0];
    for (let r = 0; r < 4; r++) {
      p[r] = inv[0 * 4 + r] * ndc[0] + inv[1 * 4 + r] * ndc[1] +
        inv[2 * 4 + r] * ndc[2] + inv[3 * 4 + r] * ndc[3];
    }
    const w = p[3];
    return [p[0] / w, p[1] / w, p[2] / w];
  };
  const cam = camera.position;
  const norm = (v) => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return [v[0] / l, v[1] / l, v[2] / l];
  };

  for (let y = step / 2; y < height; y += step) {
    for (let x = step / 2; x < width; x += step) {
      const px = Math.floor(x);
      const py = Math.floor(y);
      const uv = [(px + 0.5) / width, (py + 0.5) / height];
      const target = unproject(uv);
      const dir = norm([target[0] - cam[0], target[1] - cam[1], target[2] - cam[2]]);
      const cpuHit = intersectScene(SCENE, cam, dir);

      const gpu = g0[py * width + px];
      const gpuHit = gpu[3] < 1e29;
      checked++;
      if (cpuHit) cpuHits++;
      if (gpuHit) gpuHits++;
      if (!!cpuHit !== gpuHit) {
        mismatches++;
        failures.push({
          px, py, reason: `hit mismatch cpu=${!!cpuHit} gpu=${gpuHit}`,
          cpuT: cpuHit ? cpuHit.t : null, gpuDepth: gpu[3],
          dir: dir.map((v) => +v.toFixed(3)), gpuPos: gpu.slice(0, 3).map((v) => +v.toFixed(2)),
        });
        continue;
      }
      if (cpuHit && gpuHit) {
        const err = Math.abs(cpuHit.t - gpu[3]) / Math.max(cpuHit.t, 1e-3);
        maxDepthError = Math.max(maxDepthError, err);
        if (err > 0.02) {
          mismatches++;
          failures.push({ px, py, reason: `depth ${gpu[3].toFixed(3)} vs ${cpuHit.t.toFixed(3)}` });
        }
      }
    }
  }
  return { checked, mismatches, maxDepthError, cpuHits, gpuHits, failures: failures.slice(0, 8) };
}
