// Fetches WGSL sources and concatenates common.wgsl with each pass file.
// There is no build step, so this is the only "compilation" stage on the JS
// side. Requires the page to be served over http(s) (file:// blocks fetch).

const cache = new Map();

async function fetchText(url) {
  if (cache.has(url)) return cache.get(url);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load ${url}: ${res.status}`);
  const text = await res.text();
  cache.set(url, text);
  return text;
}

export async function loadPass(shaderDir, name) {
  const common = await fetchText(`${shaderDir}/common.wgsl`);
  const pass = await fetchText(`${shaderDir}/${name}.wgsl`);
  return `${common}\n${pass}`;
}
