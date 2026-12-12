// Parameter panel + diagnostics HUD. Built in plain DOM, no dependencies.

export class UI {
  constructor(params, onChange) {
    this.params = params;
    this.onChange = onChange;
    this.root = document.getElementById("panel");
    this.hud = document.getElementById("hud");
    this.build();
  }

  slider(label, key, min, max, step, format = (v) => v.toFixed(2)) {
    const row = document.createElement("label");
    row.className = "row";
    const name = document.createElement("span");
    name.textContent = label;
    const input = document.createElement("input");
    input.type = "range";
    input.min = min;
    input.max = max;
    input.step = step;
    input.value = this.params[key];
    const value = document.createElement("output");
    value.textContent = format(this.params[key]);
    input.dataset.key = key;
    input.dataset.format = "num";
    input.addEventListener("input", () => {
      this.params[key] = Number(input.value);
      value.textContent = format(this.params[key]);
      this.onChange(key);
    });
    row.append(name, input, value);
    this.root.append(row);
    return input;
  }

  toggle(label, key) {
    const row = document.createElement("label");
    row.className = "row toggle";
    const name = document.createElement("span");
    name.textContent = label;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = this.params[key];
    input.dataset.key = key;
    input.dataset.format = "bool";
    input.addEventListener("change", () => {
      this.params[key] = input.checked;
      this.onChange(key);
    });
    row.append(name, input);
    this.root.append(row);
    return input;
  }

  // Refresh every control from the params object (used after keyboard toggles).
  sync() {
    for (const input of this.root.querySelectorAll("input[data-key]")) {
      const key = input.dataset.key;
      if (input.dataset.format === "bool") input.checked = this.params[key];
      else {
        input.value = this.params[key];
        const out = input.parentElement.querySelector("output");
        if (out) out.textContent = Number(this.params[key]).toFixed(2);
      }
    }
  }

  button(label, action) {
    const b = document.createElement("button");
    b.textContent = label;
    b.addEventListener("click", action);
    this.root.append(b);
    return b;
  }

  section(title) {
    const h = document.createElement("h2");
    h.textContent = title;
    this.root.append(h);
  }

  build() {
    this.section("Lighting");
    this.slider("Exposure", "exposure", 0.1, 4, 0.01);
    this.slider("Light intensity", "lightIntensity", 0.0, 3, 0.01);
    this.slider("GI strength", "giStrength", 0.0, 3, 0.01);

    this.section("GI");
    this.toggle("Global illumination", "giEnabled");
    this.toggle("Side-by-side (GI | no GI)", "splitView");
    this.slider("Initial samples", "initialSamples", 1, 8, 1, (v) => String(v));
    this.slider("Bounces", "bounces", 1, 2, 1, (v) => String(v));
    this.slider("Spatial samples", "spatialSamples", 0, 16, 1, (v) => String(v));
    this.slider("Spatial radius (px)", "spatialRadius", 1, 24, 1, (v) => String(v));
    this.slider("Max history (M cap)", "maxHistory", 1, 60, 1, (v) => String(v));

    this.section("Debug");
    this.toggle("Pause", "freeze");
    this.button("Reset history", () => this.onChange("reset"));
  }

  setStats(stats) {
    const fps = stats.frameMs > 0 ? 1000 / stats.frameMs : 0;
    this.hud.innerHTML = [
      `<b>${fps.toFixed(1)} fps</b> (${stats.frameMs.toFixed(2)} ms/frame)`,
      `resolution: ${stats.width}x${stats.height}`,
      `initial samples/px: ${stats.initialSamples}`,
      `spatial samples/px: ${stats.spatialSamples}`,
      `indirect rays/px: ${stats.raysPerPixel.toFixed(1)}`,
      `history M cap: ${stats.maxHistory}`,
      `frame: ${stats.frame}`,
    ].join("<br>");
  }
}
