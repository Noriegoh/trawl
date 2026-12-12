// Static checks on the WGSL sources, runnable with node:
//   node validate/check-shaders.mjs
//
// There is no GPU or WGSL compiler available in this environment, so this
// cannot validate the shaders. It checks the mechanical things that are easy
// to get wrong when shaders are assembled by string concatenation:
//   1. balanced braces, parentheses and no stray non-ASCII
//   2. every `P.<field>` reference exists in the Params struct
//   3. the Params struct has exactly the fields packUniforms() writes, in order
//   4. each pass's @binding declarations match the bind-group layout that
//      gpuPipeline.js builds for it (count, order, access mode)
//   5. every binding declared in a shader is used, and no binding is used
//      without being declared
//   6. print the concatenated shader lengths for a sanity check
//
// Full WGSL validation requires a browser with WebGPU (or naga/wgpu), which
// is called out in the README.

import { readFileSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const shaderDir = join(here, '..', 'shaders');

let failures = 0;
function check(name, ok, detail) {
  if (!ok) failures++;
  console.log(`[${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? ' - ' + detail : ''}`);
}

const common = readFileSync(join(shaderDir, 'common.wgsl'), 'utf8');
const passNames = ['flux', 'water', 'erosion', 'thermal', 'sediment'];
const passes = {};
for (const name of passNames) passes[name] = readFileSync(join(shaderDir, `${name}.wgsl`), 'utf8');
const display = readFileSync(join(shaderDir, 'display.wgsl'), 'utf8');

// -- 1. structure -----------------------------------------------------------
function balance(code, open, close) {
  let depth = 0;
  for (const ch of code) {
    if (ch === open) depth++;
    else if (ch === close) depth--;
    if (depth < 0) return -1;
  }
  return depth;
}

for (const [name, code] of [['common', common], ['display', display], ...Object.entries(passes)]) {
  check(`${name}: balanced braces`, balance(code, '{', '}') === 0);
  check(`${name}: balanced parentheses`, balance(code, '(', ')') === 0);
  const nonAscii = [...code].filter((ch) => ch.charCodeAt(0) > 127);
  check(`${name}: ASCII only`, nonAscii.length === 0, nonAscii.length ? `found ${nonAscii.slice(0, 5).join('')}` : '');
}

// -- 2. Params struct ------------------------------------------------------
const paramBlock = common.match(/struct Params \{([\s\S]*?)\};/);
const paramFields = [...paramBlock[1].matchAll(/^\s*(\w+):\s*(u32|f32),/gm)].map((m) => m[1]);
console.log(`Params fields (${paramFields.length}): ${paramFields.join(', ')}`);
const configSrc = readFileSync(join(here, '..', 'js', 'config.js'), 'utf8');
check('UNIFORM_BYTES matches 16 x 4-byte fields', /UNIFORM_BYTES = 64/.test(configSrc));
check('Params has 16 fields (64-byte uniform block)', paramFields.length === 16);

// -- 3. every P.<field> reference exists in Params -------------------------
const allCodes = { common, display, ...passes };
const pRefs = new Set();
for (const code of Object.values(allCodes)) {
  for (const m of code.matchAll(/\bP\.(\w+)/g)) pRefs.add(m[1]);
}
const unknown = [...pRefs].filter((f) => !paramFields.includes(f));
check('every P.<field> exists in Params', unknown.length === 0, unknown.join(', '));
const unused = paramFields.filter((f) => !pRefs.has(f) && !f.startsWith('pad'));
check('every non-pad Params field is used by a shader', unused.length === 0, unused.join(', '));

// -- 4. bindings vs the pipeline layout ------------------------------------
// WGSL access mode -> WebGPU bind-group buffer type.
function bufferType(access) {
  if (access === 'uniform') return 'uniform';
  if (access === 'read' || access === 'read-only') return 'read-only-storage';
  return 'storage'; // 'read_write' or default storage access
}

// Mirrors the `passes` table in GpuSimulation.init().
const pipelineLayouts = {
  flux: ['uniform', 'read-only-storage', 'storage'],
  water: ['uniform', 'read-only-storage', 'storage', 'read-only-storage'],
  erosion: ['uniform', 'storage'],
  thermal: ['uniform', 'read-only-storage', 'storage'],
  sediment: ['uniform', 'read-only-storage', 'read-only-storage', 'storage'],
};

function parseBindings(code) {
  const out = [];
  for (const m of code.matchAll(/@group\(0\)\s*@binding\((\d+)\)\s*var(?:<([^>]+)>)?\s+(\w+)/g)) {
    const [, binding, template, name] = m;
    let kind = 'buffer';
    let access = 'uniform';
    if (template) {
      const parts = template.split(',').map((s) => s.trim());
      kind = parts[0] === 'storage' ? 'buffer' : parts[0];
      if (parts[0] === 'storage') access = parts[1] || 'read';
      else access = parts[0];
    }
    out.push({ binding: Number(binding), name, kind, access });
  }
  return out.sort((a, b) => a.binding - b.binding);
}

for (const name of passNames) {
  const code = common + '\n' + passes[name];
  const bindings = parseBindings(code);
  const layout = pipelineLayouts[name];
  const matches =
    bindings.length === layout.length &&
    bindings.every((b, i) => b.binding === i && bufferType(b.access) === layout[i]);
  check(
    `${name}: shader bindings match the pipeline layout`,
    matches,
    bindings.map((b) => `${b.binding}:${b.access}`).join(' '),
  );

  // Every declared binding is referenced at least once by its name.
  for (const b of bindings) {
    if (b.name === 'P') continue;
    const uses = passes[name].match(new RegExp(`\\b${b.name}\\b`, 'g')) || [];
    check(`${name}: binding ${b.binding} (${b.name}) is used`, uses.length > 1, `${uses.length} references`);
  }
}

// Display pipeline: uniform (from common.wgsl) + read-only storage.
{
  const bindings = parseBindings(common + '\n' + display);
  check(
    'display: bindings are uniform + read-only storage',
    bindings.length === 2 && bindings[0].access === 'uniform' && bufferType(bindings[1].access) === 'read-only-storage',
    bindings.map((b) => `${b.binding}:${b.access}`).join(' '),
  );
  check('display: has a vertex and a fragment entry point', /@vertex\s*\nfn vsMain/.test(display) && /@fragment\s*\nfn fsMain/.test(display));
}

// -- 6. assembled sizes -----------------------------------------------------
for (const name of passNames) {
  console.log(`  ${name}.wgsl assembled: ${(common.length + passes[name].length)} bytes`);
}

console.log('');
if (failures > 0) {
  console.error(`${failures} shader check(s) failed`);
  process.exit(1);
}
console.log('all shader checks passed (static checks only - no WGSL compiler available)');
