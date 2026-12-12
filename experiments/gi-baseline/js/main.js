// Entry point: WebGPU setup, camera input, render loop, diagnostics.

import { Camera } from "./camera.js";
import { Renderer } from "./renderer.js";
import { UI } from "./ui.js";
import { gpuCpuCompare } from "./gpu_check.js";
import { invert } from "./mat4.js";

async function main() {
  const canvas = document.getElementById("gpu");
  const status = document.getElementById("status");

  if (!navigator.gpu) {
    status.textContent = "WebGPU is not available in this browser.";
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    status.textContent = "No WebGPU adapter found.";
    return;
  }
  status.textContent = `WebGPU adapter: ${(adapter.info && adapter.info.description) || (adapter.info && adapter.info.vendor) || "available"}`;
  const device = await adapter.requestDevice();
  status.textContent = "device ready, compiling shaders...";
  const context = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "opaque" });

  const camera = new Camera();
  const renderer = new Renderer(device, context, canvas, format);
  await renderer.init();
  status.textContent = "";

  const ui = new UI(renderer.params, (key) => {
    if (key === "reset") renderer.resetHistory();
    if (key === "splitView") renderer.resetHistory();
  });

  // ---- camera input ------------------------------------------------------
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  let panning = false;
  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    panning = e.shiftKey || e.button === 2;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointerup", (e) => {
    dragging = false;
    canvas.releasePointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (panning) camera.pan(dx, dy);
    else camera.orbit(dx, dy);
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camera.zoom(e.deltaY);
  }, { passive: false });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  window.addEventListener("keydown", (e) => {
    if (e.key === "g") {
      renderer.params.giEnabled = !renderer.params.giEnabled;
      ui.sync();
    }
    if (e.key === "b") {
      renderer.params.splitView = !renderer.params.splitView;
      renderer.resetHistory();
      ui.sync();
    }
    if (e.key === "r") renderer.resetHistory();
    if (e.key === "v") {
      // deterministic GPU vs CPU check of the G-buffer
      camera.invViewProj = invert(camera.viewProj);
      gpuCpuCompare(device, renderer, camera).then((result) => {
        console.log("GPU/CPU G-buffer check", result);
        status.textContent = result.mismatches === 0
          ? `GPU/CPU check OK: ${result.checked} pixels, max depth error ${(result.maxDepthError * 100).toFixed(2)}%`
          : `GPU/CPU check: ${result.mismatches}/${result.checked} mismatches (see console)`;
      });
    }
  });

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    camera.aspect = w / h;
    renderer.resize(w, h);
    camera.update();
  };
  window.addEventListener("resize", resize);
  resize();

  // ?check=1 runs the deterministic GPU/CPU G-buffer comparison once and
  // reports the result in the status line (used by the headless validation).
  if (new URLSearchParams(location.search).has("check")) {
    status.textContent = "CHECK running";
    camera.update();
    camera.invViewProj = invert(camera.viewProj);
    const result = await gpuCpuCompare(device, renderer, camera);
    window.__gpuCheck = result;
    status.textContent = `CHECK checked=${result.checked} mismatches=${result.mismatches} maxDepthError=${result.maxDepthError.toExponential(3)}`;
    console.log("GPU/CPU G-buffer check", result);
  }

  // ---- render loop -------------------------------------------------------
  let last = performance.now();
  let smoothed = 16;
  camera.update();

  function frame(now) {
    const dt = now - last;
    last = now;
    smoothed = smoothed * 0.9 + dt * 0.1;
    camera.update();
    renderer.render(camera);
    ui.setStats({
      frameMs: smoothed,
      width: renderer.width,
      height: renderer.height,
      initialSamples: renderer.params.initialSamples,
      spatialSamples: renderer.params.spatialSamples,
      raysPerPixel: renderer.params.initialSamples + renderer.params.spatialSamples,
      maxHistory: renderer.params.maxHistory,
      frame: renderer.frame,
    });
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((err) => {
  const status = document.getElementById("status");
  status.textContent = `Error: ${err.message}`;
  console.error(err);
});
