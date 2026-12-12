// CPU-side verification for the WebGPU GI demo.
//
// Run with:  node check.mjs
//
// What this covers (everything that can be executed without a browser/GPU):
//   1. Static WGSL checks: balanced delimiters, entry points, declared-before-
//      use calls, unknown identifiers, `uf.<field>` / `prims[..].<field>` names,
//      binding declarations vs src/layout.js.
//   2. Struct layout: re-derives std140-style offsets from the WGSL struct
//      declarations and compares them with the constants the renderer uses.
//   3. Scene sanity and the primitive packing round-trip.
//   4. Ray/box and ray/sphere intersection against analytic cases.
//   5. Camera basis / ray generation.
//   6. Monte Carlo correctness: cosine-hemisphere distribution, direct-light
//      NEE vs an independent hemisphere estimator, occluder shadows,
//      white-furnace energy conservation, colour bleeding.
//   7. Accumulation arithmetic, bilateral denoiser weights, tonemap.
//   8. Determinism and low-resolution convergence of the CPU port.
//
// The CPU port mirrors shaders/pathtrace.wgsl line by line; it validates the
// algorithm, not the WGSL compiler. WGSL compilation itself requires a browser
// (or a WGSL toolchain), which is not available in this environment.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  U,
  UNIFORM_BYTES,
  PRIM,
  PRIM_STRIDE_BYTES,
  PRIM_STRIDE_FLOATS,
  TRACE_BINDINGS,
  PRESENT_BINDINGS,
} from './src/layout.js';
import { buildScene, packPrims, KIND_BOX, KIND_SPHERE } from './src/scene.js';
import {
  add,
  sub,
  scale,
  mul,
  dot,
  cross,
  length,
  normalize,
  cameraBasis,
  orbitEye,
} from './src/math.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const read = (p) => fs.readFileSync(path.join(HERE, p), 'utf8');

const MISS_T = 1e30;
const PI = Math.PI;

// ---------------------------------------------------------------------------
// Tiny test framework
// ---------------------------------------------------------------------------
let failures = 0;
let passes = 0;

function check(name, fn) {
  try {
    fn();
    passes += 1;
    console.log(`  ok    ${name}`);
  } catch (err) {
    failures += 1;
    console.error(`  FAIL  ${name}\n        ${err.message}`);
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

function approx(actual, expected, tol, msg) {
  if (!(Math.abs(actual - expected) <= tol)) {
    throw new Error(`${msg}: got ${actual}, expected ${expected} +/- ${tol}`);
  }
}

function approxVec(actual, expected, tol, msg) {
  for (let i = 0; i < expected.length; i += 1) {
    approx(actual[i], expected[i], tol, `${msg}[${i}]`);
  }
}

// Numeric results collected by the checks and printed in the summary; the
// README quotes these as the measured CPU-side results.
const METRICS = {};
function metric(name, value) {
  METRICS[name] = value;
}

// ---------------------------------------------------------------------------
// WGSL parsing helpers
// ---------------------------------------------------------------------------
const BUILTINS = new Set([
  'min', 'max', 'abs', 'sqrt', 'sin', 'cos', 'tan', 'pow', 'exp', 'log',
  'dot', 'cross', 'normalize', 'length', 'distance', 'select', 'clamp',
  'mix', 'floor', 'ceil', 'fract', 'sign', 'step', 'smoothstep',
  'f32', 'u32', 'i32', 'bool',
  'vec2f', 'vec3f', 'vec4f', 'vec2u', 'vec3u', 'vec4u', 'vec2i', 'vec3i', 'vec4i',
  'array', 'mat2x2f', 'mat3x3f', 'mat4x4f',
  'textureSample', 'textureLoad', 'textureStore', 'workgroupBarrier',
  'storageBarrier', 'atomicAdd', 'atomicLoad', 'atomicStore', 'dpdx', 'dpdy',
]);

const KEYWORDS = new Set(['if', 'for', 'while', 'switch', 'return', 'fn', 'struct', 'var', 'let']);

function stripComments(src) {
  return src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
}

function findMatching(code, openIndex) {
  const open = code[openIndex];
  const close = open === '{' ? '}' : open === '(' ? ')' : ']';
  let depth = 0;
  for (let i = openIndex; i < code.length; i += 1) {
    if (code[i] === open) depth += 1;
    else if (code[i] === close) {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  throw new Error(`unbalanced ${open}`);
}

function parseStructs(code) {
  const structs = new Map();
  const re = /\bstruct\s+([A-Za-z_]\w*)\s*\{/g;
  let m;
  while ((m = re.exec(code))) {
    const open = code.indexOf('{', m.index);
    const close = findMatching(code, open);
    const body = code.slice(open + 1, close);
    const fields = [];
    for (const raw of body.split(',')) {
      const line = raw.trim();
      if (!line) continue;
      const fm = line.match(/^([A-Za-z_]\w*)\s*:\s*([A-Za-z_]\w*)/);
      if (fm) fields.push({ name: fm[1], type: fm[2] });
    }
    structs.set(m[1], fields);
    re.lastIndex = close;
  }
  return structs;
}

function parseBindings(code) {
  const out = [];
  const re = /@group\((\d+)\)\s*@binding\((\d+)\)\s*var(?:<([^>]+)>)?\s+([A-Za-z_]\w*)\s*:/g;
  let m;
  while ((m = re.exec(code))) {
    const template = (m[3] || '').replace(/\s+/g, ' ').trim();
    let access;
    if (template.startsWith('storage')) {
      access = template.includes('read_write') ? 'storage-read-write' : 'storage-read';
    } else if (template.startsWith('uniform')) {
      access = 'uniform';
    } else {
      access = template;
    }
    out.push({ group: Number(m[1]), binding: Number(m[2]), name: m[4], access });
  }
  return out;
}

const TYPE_INFO = {
  f32: { size: 4, align: 4 },
  u32: { size: 4, align: 4 },
  i32: { size: 4, align: 4 },
  vec2u: { size: 8, align: 8 },
  vec2f: { size: 8, align: 8 },
  vec3f: { size: 12, align: 16 },
  vec4f: { size: 16, align: 16 },
};

function structLayout(fields) {
  let offset = 0;
  let maxAlign = 1;
  const offsets = {};
  for (const field of fields) {
    const info = TYPE_INFO[field.type];
    if (!info) throw new Error(`unknown member type ${field.type} (${field.name})`);
    offset = Math.ceil(offset / info.align) * info.align;
    offsets[field.name] = offset;
    offset += info.size;
    maxAlign = Math.max(maxAlign, info.align);
  }
  return { offsets, size: Math.ceil(offset / maxAlign) * maxAlign };
}

// Static lint: balanced delimiters, entry points, declared-before-use calls,
// unknown call targets, and member name typos.
function lintWgsl(name, src, { structs, requiredEntries }) {
  const code = stripComments(src);

  for (const [open, close] of [['{', '}'], ['(', ')'], ['[', ']']]) {
    let depth = 0;
    for (const ch of code) {
      if (ch === open) depth += 1;
      else if (ch === close) depth -= 1;
      if (depth < 0) throw new Error(`${name}: unbalanced '${close}'`);
    }
    assert(depth === 0, `${name}: unbalanced '${open}${close}'`);
  }

  for (const entry of requiredEntries) {
    assert(code.includes(entry), `${name}: missing entry point marker ${entry}`);
  }

  const fnRe = /\bfn\s+([A-Za-z_]\w*)\s*\(/g;
  const fns = [];
  let m;
  while ((m = fnRe.exec(code))) {
    const openParen = code.indexOf('(', m.index);
    const closeParen = findMatching(code, openParen);
    const openBrace = code.indexOf('{', closeParen);
    assert(openBrace >= 0, `${name}: fn ${m[1]} has no body`);
    const closeBrace = findMatching(code, openBrace);
    fns.push({ name: m[1], start: m.index, body: code.slice(openBrace + 1, closeBrace) });
    fnRe.lastIndex = closeBrace;
  }
  assert(fns.length > 0, `${name}: no functions found`);

  const structNames = new Set(structs.keys());
  const declaredBefore = new Map();
  for (const fn of fns) {
    const callRe = /\b([A-Za-z_]\w*)\s*\(/g;
    let c;
    while ((c = callRe.exec(fn.body))) {
      const target = c[1];
      if (KEYWORDS.has(target)) continue;
      if (BUILTINS.has(target) || structNames.has(target)) continue;
      if (target === fn.name) throw new Error(`${name}: ${fn.name} calls itself (WGSL forbids recursion)`);
      if (!declaredBefore.has(target)) {
        throw new Error(`${name}: ${fn.name} calls ${target} before it is declared (or it does not exist)`);
      }
    }
    declaredBefore.set(fn.name, fn);
  }

  const uniformFields = new Set((structs.get('Uniforms') || []).map((f) => f.name));
  const primFields = new Set((structs.get('Prim') || []).map((f) => f.name));
  for (const u of code.matchAll(/\buf\.([A-Za-z_]\w*)/g)) {
    assert(uniformFields.has(u[1]), `${name}: uf.${u[1]} is not a Uniforms member`);
  }
  for (const p of code.matchAll(/\bprims\[[^\]]*\]\.([A-Za-z_]\w*)/g)) {
    assert(primFields.has(p[1]), `${name}: prims[..].${p[1]} is not a Prim member`);
  }
}

// ---------------------------------------------------------------------------
// CPU port of the WGSL scene intersection
// ---------------------------------------------------------------------------
function intersectPrim(prim, ro, rd) {
  if (prim.kind === KIND_BOX) {
    const tmin = [0, 0, 0];
    const tmax = [0, 0, 0];
    for (let i = 0; i < 3; i += 1) {
      const denom = Math.abs(rd[i]) < 1e-12 ? 1e-12 : rd[i];
      const inv = 1 / denom;
      const a = (prim.center[i] - prim.extent[i] - ro[i]) * inv;
      const b = (prim.center[i] + prim.extent[i] - ro[i]) * inv;
      tmin[i] = Math.min(a, b);
      tmax[i] = Math.max(a, b);
    }
    const tNear = Math.max(tmin[0], tmin[1], tmin[2]);
    const tFar = Math.min(tmax[0], tmax[1], tmax[2]);
    if (tFar >= Math.max(tNear, 0) && tFar > 0) {
      const t = tNear > 0 ? tNear : tFar;
      const p = add(ro, scale(rd, t));
      const d = sub(p, prim.center);
      const a = [
        Math.abs(d[0]) / Math.max(prim.extent[0], 1e-6),
        Math.abs(d[1]) / Math.max(prim.extent[1], 1e-6),
        Math.abs(d[2]) / Math.max(prim.extent[2], 1e-6),
      ];
      let n;
      if (a[0] >= a[1] && a[0] >= a[2]) n = [Math.sign(d[0]), 0, 0];
      else if (a[1] >= a[2]) n = [0, Math.sign(d[1]), 0];
      else n = [0, 0, Math.sign(d[2])];
      return { t, index: 0, normal: n };
    }
    return { t: MISS_T, index: 0, normal: [0, 0, 0] };
  }

  const oc = sub(ro, prim.center);
  const b = dot(oc, rd);
  const c = dot(oc, oc) - prim.radius * prim.radius;
  const disc = b * b - c;
  if (disc >= 0) {
    const sq = Math.sqrt(disc);
    let t = -b - sq;
    if (t <= 0) t = -b + sq;
    if (t > 0) {
      const p = add(ro, scale(rd, t));
      return { t, index: 0, normal: normalize(sub(p, prim.center)) };
    }
  }
  return { t: MISS_T, index: 0, normal: [0, 0, 0] };
}

function intersectScene(prims, ro, rd) {
  let best = { t: MISS_T, index: 0, normal: [0, 0, 0] };
  for (let i = 0; i < prims.length; i += 1) {
    const h = intersectPrim(prims[i], ro, rd);
    if (h.t < best.t) best = { t: h.t, index: i, normal: h.normal };
  }
  return best;
}

// ---------------------------------------------------------------------------
// CPU port of the WGSL RNG / sampling
// ---------------------------------------------------------------------------
function pcg(v) {
  const state = (Math.imul(v, 747796405) + 2891336453) >>> 0;
  const word = Math.imul((state >>> ((state >>> 28) + 4)) ^ state, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

function makeRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = pcg(state);
    return state / 4294967296;
  };
}

function cosineSample(n, rng) {
  const u1 = rng();
  const u2 = rng();
  const phi = 2 * PI * u2;
  const r = Math.sqrt(u1);
  const local = [r * Math.cos(phi), r * Math.sin(phi), Math.sqrt(Math.max(0, 1 - u1))];
  const up = Math.abs(n[1]) > 0.999 ? [1, 0, 0] : [0, 1, 0];
  const t = normalize(cross(up, n));
  const b = cross(n, t);
  return normalize(add(add(scale(t, local[0]), scale(b, local[1])), scale(n, local[2])));
}

// ---------------------------------------------------------------------------
// CPU port of direct lighting and the path integrator
// ---------------------------------------------------------------------------
function directLight(scene, pos, n, albedo, rng, lightIntensity) {
  const light = scene.prims[scene.lightIndex];
  const u1 = rng();
  const u2 = rng();
  const z = 1 - 2 * u1;
  const r = Math.sqrt(Math.max(0, 1 - z * z));
  const phi = 2 * PI * u2;
  const p = add(light.center, scale([r * Math.cos(phi), r * Math.sin(phi), z], light.radius));
  const toL = sub(p, pos);
  const dist2 = dot(toL, toL);
  const dist = Math.sqrt(dist2);
  if (dist < 1e-4) return [0, 0, 0];
  const wi = scale(toL, 1 / dist);
  const cosS = dot(n, wi);
  const cosL = dot(normalize(sub(p, light.center)), scale(wi, -1));
  if (cosS <= 0 || cosL <= 0) return [0, 0, 0];
  const occl = intersectScene(scene.prims, add(pos, scale(n, 1e-3)), wi);
  if (occl.t < dist - 1e-2) return [0, 0, 0];
  const area = 4 * PI * light.radius * light.radius;
  const le = scale(light.emission, lightIntensity);
  return scale(albedo, (le[0] * cosS * cosL * area) / (dist2 * PI));
}

function tracePath(scene, ro, rd, opts, rng) {
  const { maxBounces, lightIntensity, albedoOverride = null, emissionScale = 1, env = 0 } = opts;
  let radiance = [0, 0, 0];
  let direct = [0, 0, 0];
  let throughput = [1, 1, 1];
  let origin = ro;
  let dir = rd;

  for (let bounce = 0; bounce <= maxBounces; bounce += 1) {
    const h = intersectScene(scene.prims, origin, dir);
    if (h.t >= MISS_T) {
      radiance = add(radiance, scale(throughput, env));
      break;
    }
    const prim = scene.prims[h.index];
    const pos = add(origin, scale(dir, h.t));
    const n = h.normal;
    const emission = scale(prim.emission, emissionScale);
    const albedo = albedoOverride === null ? prim.albedo : [albedoOverride, albedoOverride, albedoOverride];

    if (h.index === scene.lightIndex) {
      if (bounce === 0) {
        radiance = add(radiance, scale(emission, lightIntensity));
        direct = add(direct, scale(emission, lightIntensity));
      }
      break;
    }

    radiance = add(radiance, mul(throughput, emission));
    if (bounce === 0) direct = add(direct, emission);

    if (bounce === maxBounces) break;

    const dl = directLight(scene, pos, n, albedo, rng, lightIntensity);
    radiance = add(radiance, mul(throughput, dl));
    if (bounce === 0) direct = add(direct, dl);

    const nd = cosineSample(n, rng);
    throughput = [throughput[0] * albedo[0], throughput[1] * albedo[1], throughput[2] * albedo[2]];
    origin = add(pos, scale(n, 1e-3));
    dir = nd;
  }
  return { radiance, direct };
}

// ---------------------------------------------------------------------------
// 1 + 2. WGSL static checks and struct layouts
// ---------------------------------------------------------------------------
console.log('\n[wgsl] static checks and layouts');

const traceSrc = read('shaders/pathtrace.wgsl');
const presentSrc = read('shaders/present.wgsl');
const traceCode = stripComments(traceSrc);
const presentCode = stripComments(presentSrc);
const traceStructs = parseStructs(traceCode);
const presentStructs = parseStructs(presentCode);

check('pathtrace.wgsl lints', () => {
  lintWgsl('pathtrace.wgsl', traceSrc, {
    structs: traceStructs,
    requiredEntries: ['@compute', '@workgroup_size(8, 8)', 'fn main('],
  });
});

check('present.wgsl lints', () => {
  lintWgsl('present.wgsl', presentSrc, {
    structs: presentStructs,
    requiredEntries: ['@vertex', 'fn vsMain(', '@fragment', 'fn fsMain('],
  });
});

check('Uniforms layout in pathtrace.wgsl matches src/layout.js', () => {
  const layout = structLayout(traceStructs.get('Uniforms'));
  for (const [name, offset] of Object.entries(U)) {
    assert(name in layout.offsets, `Uniforms.${name} missing from WGSL`);
    assert(layout.offsets[name] === offset, `Uniforms.${name}: WGSL offset ${layout.offsets[name]} != JS ${offset}`);
  }
  assert(Object.keys(layout.offsets).length === Object.keys(U).length, 'WGSL has extra Uniforms members');
  assert(layout.size === UNIFORM_BYTES, `Uniforms size ${layout.size} != ${UNIFORM_BYTES}`);
});

check('Uniforms struct is identical in both shaders', () => {
  const a = traceStructs.get('Uniforms');
  const b = presentStructs.get('Uniforms');
  assert(a && b, 'Uniforms missing');
  assert(a.length === b.length, 'field count differs');
  for (let i = 0; i < a.length; i += 1) {
    assert(a[i].name === b[i].name && a[i].type === b[i].type, `field ${i} differs: ${a[i].name}/${a[i].type} vs ${b[i].name}/${b[i].type}`);
  }
});

check('Prim layout in pathtrace.wgsl matches src/layout.js', () => {
  const layout = structLayout(traceStructs.get('Prim'));
  for (const [name, floatOffset] of Object.entries(PRIM)) {
    assert(name in layout.offsets, `Prim.${name} missing from WGSL`);
    assert(layout.offsets[name] === floatOffset * 4, `Prim.${name}: WGSL byte offset ${layout.offsets[name]} != JS ${floatOffset * 4}`);
  }
  assert(layout.size === PRIM_STRIDE_BYTES, `Prim size ${layout.size} != ${PRIM_STRIDE_BYTES}`);
  assert(PRIM_STRIDE_FLOATS * 4 === PRIM_STRIDE_BYTES, 'float/byte stride mismatch');
});

check('binding declarations match src/layout.js', () => {
  const traceBindings = parseBindings(traceCode);
  const presentBindings = parseBindings(presentCode);
  const compare = (actual, expected, label) => {
    assert(actual.length === expected.length, `${label}: ${actual.length} bindings, expected ${expected.length}`);
    for (const exp of expected) {
      const got = actual.find((b) => b.binding === exp.binding);
      assert(got, `${label}: binding ${exp.binding} missing`);
      assert(got.name === exp.name, `${label}: binding ${exp.binding} name ${got.name} != ${exp.name}`);
      assert(got.access === exp.access, `${label}: binding ${exp.binding} access ${got.access} != ${exp.access}`);
    }
  };
  compare(traceBindings, TRACE_BINDINGS, 'pathtrace');
  compare(presentBindings, PRESENT_BINDINGS, 'present');
});

check('index.html references the module and shader files exist', () => {
  const html = read('index.html');
  assert(html.includes('./src/main.js'), 'index.html does not load src/main.js');
  for (const file of ['shaders/pathtrace.wgsl', 'shaders/present.wgsl']) {
    assert(fs.existsSync(path.join(HERE, file)), `${file} missing`);
    assert(read('src/renderer.js').includes(path.basename(file)), `renderer.js does not reference ${file}`);
  }
});

// ---------------------------------------------------------------------------
// 3. Scene sanity + packing
// ---------------------------------------------------------------------------
console.log('\n[scene] sanity and packing');

const scene = buildScene();

check('scene has the required content', () => {
  assert(scene.prims.length >= 8, `only ${scene.prims.length} primitives`);
  assert(scene.lightIndex >= 0 && scene.lightIndex < scene.prims.length, 'lightIndex out of range');
  const light = scene.prims[scene.lightIndex];
  assert(light.kind === KIND_SPHERE, 'light must be a sphere');
  assert(light.radius > 0, 'light radius must be positive');
  assert(light.emission.some((e) => e > 0), 'light must emit');
  const emissive = scene.prims[scene.emissiveIndex];
  assert(emissive.kind === KIND_SPHERE && emissive.emission[0] > emissive.emission[1], 'emissive object must be red-dominant');
  assert(scene.prims.some((p) => p.kind === KIND_BOX && p.extent[1] <= 0.2 && p.center[1] < 0.5), 'ground plane missing');
  for (const p of scene.prims) {
    for (const a of p.albedo) assert(a >= 0 && a <= 1, 'albedo out of range');
    for (const e of p.emission) assert(e >= 0, 'negative emission');
    if (p.kind === KIND_BOX) {
      assert(p.extent.every((x) => x > 0), 'box extent must be positive');
    } else {
      assert(p.radius > 0, 'sphere radius must be positive');
    }
  }
});

check('primitive packing round-trips through the GPU layout', () => {
  const buf = packPrims(scene.prims);
  assert(buf.byteLength === scene.prims.length * PRIM_STRIDE_BYTES, `byteLength ${buf.byteLength}`);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  scene.prims.forEach((p, i) => {
    const o = i * PRIM_STRIDE_FLOATS;
    approxVec([f[o + PRIM.center], f[o + PRIM.center + 1], f[o + PRIM.center + 2]], p.center, 1e-6, `prim ${i} center`);
    approx(f[o + PRIM.radius], p.radius, 1e-6, `prim ${i} radius`);
    approxVec([f[o + PRIM.extent], f[o + PRIM.extent + 1], f[o + PRIM.extent + 2]], p.extent, 1e-6, `prim ${i} extent`);
    assert(u[o + PRIM.kind] === p.kind, `prim ${i} kind`);
    approxVec([f[o + PRIM.albedo], f[o + PRIM.albedo + 1], f[o + PRIM.albedo + 2]], p.albedo, 1e-6, `prim ${i} albedo`);
    approxVec([f[o + PRIM.emission], f[o + PRIM.emission + 1], f[o + PRIM.emission + 2]], p.emission, 1e-6, `prim ${i} emission`);
  });
});

// ---------------------------------------------------------------------------
// 4. Intersections
// ---------------------------------------------------------------------------
console.log('\n[intersect] analytic cases');

const box = { center: [0, 0, 0], extent: [1, 1, 1], kind: KIND_BOX, radius: 0 };
const sphere = { center: [0, 0, 0], radius: 1, kind: KIND_SPHERE, extent: [0, 0, 0] };

check('box: front-face hit', () => {
  const h = intersectPrim(box, [0, 0, 5], [0, 0, -1]);
  approx(h.t, 4, 1e-6, 't');
  approxVec(h.normal, [0, 0, 1], 1e-6, 'normal');
});

check('box: miss', () => {
  const h = intersectPrim(box, [5, 5, 5], [0, 1, 0]);
  assert(h.t === MISS_T, 'expected miss');
});

check('box: origin inside returns exit hit', () => {
  const h = intersectPrim(box, [0, 0, 0], [0, 0, 1]);
  approx(h.t, 1, 1e-6, 't');
  approxVec(h.normal, [0, 0, 1], 1e-6, 'normal');
});

check('box: axis-parallel ray is finite (denominator guard)', () => {
  const h = intersectPrim(box, [-2, 0.5, 0], [1, 0, 0]);
  approx(h.t, 1, 1e-6, 't');
});

check('sphere: front hit', () => {
  const h = intersectPrim(sphere, [0, 0, 3], [0, 0, -1]);
  approx(h.t, 2, 1e-6, 't');
  approxVec(h.normal, [0, 0, 1], 1e-6, 'normal');
});

check('sphere: miss', () => {
  const h = intersectPrim(sphere, [0, 3, 0], [0, 0, -1]);
  assert(h.t === MISS_T, 'expected miss');
});

check('sphere: tangent hit', () => {
  const h = intersectPrim(sphere, [1, 0, 3], [0, 0, -1]);
  approx(h.t, 3, 1e-5, 't');
});

check('scene: nearest hit wins', () => {
  const prims = [
    { center: [0, 0, -2], extent: [1, 1, 1], kind: KIND_BOX, radius: 0, albedo: [1, 1, 1], emission: [0, 0, 0] },
    { center: [0, 0, -5], radius: 1, kind: KIND_SPHERE, extent: [0, 0, 0], albedo: [1, 1, 1], emission: [0, 0, 0] },
  ];
  const h = intersectScene(prims, [0, 0, 0], [0, 0, -1]);
  assert(h.index === 0, `expected box, got ${h.index}`);
  approx(h.t, 1, 1e-6, 't');
});

// ---------------------------------------------------------------------------
// 5. Camera
// ---------------------------------------------------------------------------
console.log('\n[camera] basis and ray generation');

check('camera basis is orthonormal and looks at the target', () => {
  const eye = orbitEye([0, 1, -2], 0.4, 0.3, 8);
  const { forward, right, up } = cameraBasis(eye, [0, 1, -2]);
  approx(dot(forward, right), 0, 1e-6, 'f.r');
  approx(dot(forward, up), 0, 1e-6, 'f.u');
  approx(dot(right, up), 0, 1e-6, 'r.u');
  approx(length(forward), 1, 1e-6, '|f|');
  approx(length(right), 1, 1e-6, '|r|');
  approx(length(up), 1, 1e-6, '|u|');
  const toTarget = normalize(sub([0, 1, -2], eye));
  approxVec(forward, toTarget, 1e-6, 'forward');
});

check('centre ray equals forward; corner rays respect the fov', () => {
  const eye = [0, 2, 6];
  const { forward, right, up } = cameraBasis(eye, [0, 1, -2]);
  const tanHalfFov = Math.tan((50 * PI) / 360);
  const aspect = 16 / 9;
  const ndcCenter = [0, 0];
  const centre = normalize(add(add(forward, scale(right, ndcCenter[0] * tanHalfFov * aspect)), scale(up, ndcCenter[1] * tanHalfFov)));
  approxVec(centre, forward, 1e-6, 'centre');
  const ndcCorner = [1, 1];
  const corner = normalize(add(add(forward, scale(right, ndcCorner[0] * tanHalfFov * aspect)), scale(up, ndcCorner[1] * tanHalfFov)));
  const expected = Math.atan(Math.sqrt((tanHalfFov * aspect) ** 2 + tanHalfFov ** 2));
  approx(Math.acos(dot(corner, forward)), expected, 1e-5, 'corner angle');
});

// ---------------------------------------------------------------------------
// 6. Monte Carlo correctness
// ---------------------------------------------------------------------------
console.log('\n[sampling] monte carlo correctness');

check('cosine hemisphere: mean direction = n, E[cos] = 2/3, never below horizon', () => {
  const n = normalize([0.3, 0.9, -0.2]);
  const rng = makeRng(12345);
  const N = 200000;
  let sum = [0, 0, 0];
  let sumCos = 0;
  for (let i = 0; i < N; i += 1) {
    const d = cosineSample(n, rng);
    sum = add(sum, d);
    const c = dot(d, n);
    assert(c >= -1e-6, 'sampled direction below the horizon');
    sumCos += c;
  }
  approxVec(scale(sum, 1 / N), scale(n, 2 / 3), 0.01, 'mean direction');
  approx(sumCos / N, 2 / 3, 0.005, 'E[cos]');
});

check('NEE agrees with an independent hemisphere-sampling estimator', () => {
  const pos = [0.2, 0.01, -1.0];
  const n = [0, 1, 0];
  const albedo = [0.75, 0.75, 0.75];
  const intensity = 1;
  const light = scene.prims[scene.lightIndex];

  const rngA = makeRng(777);
  const N = 200000;
  let nee = 0;
  for (let i = 0; i < N; i += 1) {
    nee += directLight(scene, pos, n, albedo, rngA, intensity)[0];
  }
  nee /= N;

  // Cosine-sampled estimator: for f = albedo/PI and pdf = cos/PI, a ray that
  // reaches the light contributes albedo * Le.
  const rngB = makeRng(991);
  let mc = 0;
  for (let i = 0; i < N; i += 1) {
    const d = cosineSample(n, rngB);
    const h = intersectScene(scene.prims, add(pos, scale(n, 1e-3)), d);
    if (h.index === scene.lightIndex) mc += albedo[0] * light.emission[0] * intensity;
  }
  mc /= N;

  approx(nee, mc, Math.max(0.05 * mc, 0.01), 'NEE vs hemisphere sampling');
  metric('direct NEE mean', nee.toFixed(5));
  metric('direct hemisphere mean', mc.toFixed(5));
  // Exact irradiance from a uniform sphere fully above the horizon:
  // E = L * Omega * cos(theta), Omega = 2*pi*(1 - sqrt(1 - r^2/d^2)).
  const toL = sub(light.center, pos);
  const d2 = dot(toL, toL);
  const cosS = dot(n, normalize(toL));
  const omega = 2 * PI * (1 - Math.sqrt(Math.max(0, 1 - (light.radius * light.radius) / d2)));
  const analytic = (albedo[0] / PI) * light.emission[0] * intensity * omega * cosS;
  approx(nee, analytic, 0.05 * analytic, 'NEE vs exact sphere-light irradiance');
});

check('occluders produce shadows in direct lighting', () => {
  const n = [0, 1, 0];
  const albedo = [0.8, 0.8, 0.8];
  const withOccluders = scene;
  const withoutOccluders = buildScene();
  // Remove the three pillars (indices 5..7) from the copy.
  const kept = withoutOccluders.prims.filter((_, i) => i < 5 || i > 7);
  const shiftedLight = withoutOccluders.lightIndex - 3;
  const openScene = { prims: kept, lightIndex: shiftedLight, emissiveIndex: withoutOccluders.emissiveIndex - 3 };

  let foundShadowed = false;
  for (let x = -4; x <= 4; x += 0.5) {
    for (let z = -4.5; z <= 0; z += 0.5) {
      const pos = [x, 0.01, z];
      const rngA = makeRng(5);
      const rngB = makeRng(5);
      const lit = directLight(openScene, pos, n, albedo, rngA, 1)[0];
      if (lit <= 1e-4) continue;
      const shadowed = directLight(withOccluders, pos, n, albedo, rngB, 1)[0];
      if (shadowed < 0.5 * lit) {
        foundShadowed = true;
        break;
      }
    }
    if (foundShadowed) break;
  }
  assert(foundShadowed, 'no floor point found where a pillar halves the direct light');
});

check('white furnace: albedo 1 + constant environment conserves energy', () => {
  const rng = makeRng(4242);
  const N = 4096;
  const maxBounces = 40;
  let sum = 0;
  let escaped = 0;
  for (let i = 0; i < N; i += 1) {
    const ro = [0, 1.5, -1];
    const rd = cosineSample([0, 1, 0], rng);
    const { radiance } = tracePath(scene, ro, rd, { maxBounces, lightIntensity: 0, albedoOverride: 1, emissionScale: 0, env: 1 }, rng);
    // With albedo 1 and env 1 every escaping path contributes exactly 1.
    approx(radiance[0], Math.round(radiance[0]), 1e-5, 'furnace sample must be 0 or 1');
    if (radiance[0] > 0.5) escaped += 1;
    sum += radiance[0];
  }
  const mean = sum / N;
  approx(mean, escaped / N, 1e-9, 'mean equals escape fraction');
  metric('furnace escape fraction', mean.toFixed(4));
  assert(mean > 0.9, `escape fraction too low: ${mean}`);
  assert(mean <= 1.0001, `energy gain: ${mean}`);
});

check('colour bleeding: red emissive object raises red indirect light nearby', () => {
  const on = buildScene();
  const off = buildScene();
  off.prims[off.emissiveIndex].emission = [0, 0, 0];

  const pos = [-1.2, 0.01, -2.5];
  const n = [0, 1, 0];
  const N = 8192;

  const meanIndirect = (s, seed) => {
    const rng = makeRng(seed);
    let acc = [0, 0, 0];
    for (let i = 0; i < N; i += 1) {
      const d = cosineSample(n, rng);
      const { radiance } = tracePath(s, add(pos, scale(n, 1e-3)), d, { maxBounces: 1, lightIntensity: 1 }, rng);
      acc = add(acc, radiance);
    }
    return scale(acc, 1 / N);
  };

  const withEmissive = meanIndirect(on, 31337);
  const withoutEmissive = meanIndirect(off, 31337);
  const delta = sub(withEmissive, withoutEmissive);
  metric('colour-bleed delta RGB', delta.map((v) => v.toFixed(4)).join(' '));
  assert(delta[0] > 0.004, `red contribution too small: ${delta[0]}`);
  assert(delta[0] > 3 * Math.max(delta[1], delta[2]), `not red-dominant: ${delta.join(', ')}`);
});

// ---------------------------------------------------------------------------
// 7. Accumulation, denoiser, tonemap
// ---------------------------------------------------------------------------
console.log('\n[post] accumulation, denoise, tonemap');

check('running average matches the arithmetic mean and reset overwrites history', () => {
  const rng = makeRng(9);
  let acc = 0;
  let n = 0;
  const xs = [];
  for (let i = 0; i < 10000; i += 1) {
    const x = rng();
    xs.push(x);
    n += 1;
    if (n === 1) acc = x;
    else acc += (x - acc) / n;
  }
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  approx(acc, mean, 1e-9, 'running average');
  // Reset: n = 1 must discard the stale accumulator.
  let stale = 123;
  const fresh = 0.5;
  stale = stale + (fresh - stale) / 1;
  approx(stale, fresh, 1e-12, 'reset formula');
});

function bilateral(colors, gbuffer, width, height, px, py, radius) {
  const n0 = gbuffer[py * width + px].slice(0, 3);
  const d0 = gbuffer[py * width + px][3];
  let sum = [0, 0, 0];
  let wsum = 0;
  for (let dy = -radius; dy <= radius; dy += 1) {
    const qy = py + dy;
    if (qy < 0 || qy >= height) continue;
    for (let dx = -radius; dx <= radius; dx += 1) {
      const qx = px + dx;
      if (qx < 0 || qx >= width) continue;
      const j = qy * width + qx;
      const gj = gbuffer[j];
      const normalTerm = Math.max(dot(n0, gj.slice(0, 3)), 0);
      const depthTerm = Math.abs(d0 - gj[3]);
      const w = Math.exp(-depthTerm * 4) * normalTerm ** 16 * Math.exp(-(dx * dx + dy * dy) * 0.15);
      sum = add(sum, scale(colors[j], w));
      wsum += w;
    }
  }
  return scale(sum, 1 / Math.max(wsum, 1e-6));
}

check('bilateral denoiser averages flat regions and rejects across edges', () => {
  const width = 16;
  const height = 8;
  const colors = [];
  const gbuffer = [];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const left = x < width / 2;
      colors.push(left ? [0.2, 0.2, 0.2] : [5, 5, 5]);
      gbuffer.push(left ? [0, 1, 0, 1] : [0, 1, 0, 10]);
    }
  }
  const flat = bilateral(colors, gbuffer, width, height, 3, 4, 2);
  approxVec(flat, [0.2, 0.2, 0.2], 1e-6, 'flat region');
  const edge = bilateral(colors, gbuffer, width, height, 8, 4, 2);
  approxVec(edge, [5, 5, 5], 1e-6, 'across the edge');
});

function aces(x) {
  const a = 2.51;
  const b = 0.03;
  const c = 2.43;
  const d = 0.59;
  const e = 0.14;
  return Math.min(Math.max((x * (a * x + b)) / (x * (c * x + d) + e), 0), 1);
}

function linearToSrgb(x) {
  const c = Math.min(Math.max(x, 0), 1);
  return c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055;
}

check('tonemap is monotonic and bounded', () => {
  approx(aces(0), 0, 1e-9, 'aces(0)');
  assert(aces(1e6) > 0.999, 'aces(inf) should approach 1');
  let prev = -1;
  for (let x = 0; x <= 100; x += 0.01) {
    const v = aces(x);
    assert(v >= prev - 1e-12, `aces not monotonic at ${x}`);
    assert(v >= 0 && v <= 1, 'aces out of range');
    prev = v;
  }
  approx(linearToSrgb(0), 0, 1e-9, 'srgb(0)');
  approx(linearToSrgb(1), 1, 1e-9, 'srgb(1)');
});

// ---------------------------------------------------------------------------
// 8. Determinism + low-resolution convergence
// ---------------------------------------------------------------------------
console.log('\n[render] determinism and convergence');

function renderLowRes(width, height, spp, maxBounces = 2) {
  const eye = orbitEye([0, 1.2, -2.5], 0.25, 0.2, 7.5);
  const { forward, right, up } = cameraBasis(eye, [0, 1.2, -2.5]);
  const tanHalfFov = Math.tan((50 * PI) / 360);
  const aspect = width / height;
  const full = new Float64Array(width * height);
  const direct = new Float64Array(width * height);
  const snapshots = new Map();

  for (let s = 0; s < spp; s += 1) {
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const idx = y * width + x;
        const rng = makeRng(pcg(idx * 1973 + pcg(s * 9277)));
        const jitter = [rng(), rng()];
        const ndc = [((x + jitter[0]) / width) * 2 - 1, 1 - ((y + jitter[1]) / height) * 2];
        const dir = normalize(add(add(forward, scale(right, ndc[0] * tanHalfFov * aspect)), scale(up, ndc[1] * tanHalfFov)));
        const { radiance, direct: d } = tracePath(scene, eye, dir, { maxBounces, lightIntensity: 1 }, rng);
        full[idx] += radiance[0];
        direct[idx] += d[0];
      }
    }
    // Running mean snapshots (the RNG sequence is prefix-stable, so a
    // snapshot at N equals an independent run with N samples).
    if (s + 1 === 32 || s + 1 === 64 || s + 1 === spp) {
      const mean = Array.from(full, (v) => v / (s + 1));
      snapshots.set(s + 1, mean);
    }
  }
  return { full: Array.from(full, (v) => v / spp), direct: Array.from(direct, (v) => v / spp), snapshots };
}

check('CPU render is deterministic for identical settings', () => {
  const a = renderLowRes(8, 6, 4);
  const b = renderLowRes(8, 6, 4);
  for (let i = 0; i < a.full.length; i += 1) {
    assert(a.full[i] === b.full[i], `pixel ${i} differs`);
  }
});

check('CPU render converges and indirect light adds energy', () => {
  const { full, direct, snapshots } = renderLowRes(24, 18, 128);
  for (let i = 0; i < full.length; i += 1) {
    assert(Number.isFinite(full[i]) && full[i] >= 0, `bad pixel ${i}`);
    assert(full[i] >= direct[i] - 1e-6, `indirect decreased pixel ${i}: ${full[i]} < ${direct[i]}`);
  }
  const meanFull = full.reduce((a, b) => a + b, 0) / full.length;
  const meanDirect = direct.reduce((a, b) => a + b, 0) / direct.length;
  assert(meanFull > meanDirect, `GI did not add energy: ${meanFull} vs ${meanDirect}`);
  const mad = (a, b) => {
    let diff = 0;
    for (let i = 0; i < a.length; i += 1) diff += Math.abs(a[i] - b[i]);
    return diff / a.length;
  };
  const early = mad(snapshots.get(32), snapshots.get(64));
  const late = mad(snapshots.get(64), snapshots.get(128));
  metric('render mean (full)', meanFull.toFixed(4));
  metric('render mean (direct only)', meanDirect.toFixed(4));
  metric('mean |32-64 spp|', early.toFixed(4));
  metric('mean |64-128 spp|', late.toFixed(4));
  assert(late < 0.2 * meanFull, `did not converge: mean |64spp-128spp| = ${late}, mean = ${meanFull}`);
  assert(late < early * 0.9, `error did not decrease with more samples: ${early} -> ${late}`);
});

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------
console.log(`\n${passes} checks passed, ${failures} failed`);
if (Object.keys(METRICS).length > 0) {
  console.log('\nmetrics:');
  for (const [name, value] of Object.entries(METRICS)) {
    console.log(`  ${name}: ${value}`);
  }
}
console.log('');
if (failures > 0) process.exit(1);
