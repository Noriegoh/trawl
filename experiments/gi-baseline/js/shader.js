// Loads WGSL files and prepends the shared declarations.
// Browser: fetch(). Node (check script): reads from disk.

const COMMON = "common.wgsl";
const cache = new Map();

const isNode = typeof process !== "undefined" && !!process.versions?.node;

async function loadText(name, root) {
  const key = `${root}/${name}`;
  if (cache.has(key)) return cache.get(key);
  let text;
  if (!isNode) {
    const res = await fetch(`${root}/${name}`);
    if (!res.ok) throw new Error(`failed to fetch ${name}: ${res.status}`);
    text = await res.text();
  } else {
    const { readFile } = await import("node:fs/promises");
    const { join } = await import("node:path");
    text = await readFile(join(root, name), "utf8");
  }
  cache.set(key, text);
  return text;
}

export async function loadShader(name, root = "./shaders") {
  const common = await loadText(COMMON, root);
  const body = await loadText(name, root);
  return `${common}\n\n// ---- pass: ${name} ----\n${body}`;
}

export function clearShaderCache() {
  cache.clear();
}
