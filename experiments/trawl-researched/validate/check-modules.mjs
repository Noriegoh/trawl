// Static checks on the browser modules, runnable with node:
//   node validate/check-modules.mjs
//
// The browser code cannot run here (no DOM, no WebGPU), so this checks:
//   1. every js/*.js module parses as an ES module (syntax)
//   2. every relative import resolves to an existing file
//   3. every named import is actually exported by the target module
//   4. every id referenced by getElementById in app.js exists in index.html
//   5. every element id the HTML provides for the controls is created or
//      already present (the controls are built dynamically, so only the static
//      ones are checked)
//
// Executing the GPU path needs a browser with WebGPU; that is stated in the
// README rather than pretended here.

import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import vm from 'node:vm';

const here = dirname(fileURLToPath(import.meta.url));
const jsDir = join(here, '..', 'js');
const root = join(here, '..');

let failures = 0;
function check(name, ok, detail) {
  if (!ok) failures++;
  console.log(`[${ok ? 'PASS' : 'FAIL'}] ${name}${detail ? ' - ' + detail : ''}`);
}

const files = readdirSync(jsDir).filter((f) => f.endsWith('.js'));
const sources = {};
for (const f of files) sources[f] = readFileSync(join(jsDir, f), 'utf8');

// -- 1. syntax --------------------------------------------------------------
for (const f of files) {
  let ok = true;
  let err = '';
  try {
    // Parse as an ES module without executing it.
    new vm.SourceTextModule(sources[f], { identifier: f });
  } catch (e) {
    ok = false;
    err = e.message;
  }
  check(`${f}: parses as an ES module`, ok, err);
}

// -- 2 + 3. imports resolve and names are exported ---------------------------
const exportNames = (src) => {
  const names = new Set();
  for (const m of src.matchAll(/export\s+(?:async\s+)?(?:function|class|const|let|var)\s+(\w+)/g)) {
    names.add(m[1]);
  }
  for (const m of src.matchAll(/export\s*\{([^}]*)\}/g)) {
    for (const part of m[1].split(',')) {
      const t = part.trim().split(/\s+as\s+/);
      if (t.length) names.add((t[1] || t[0]).trim());
    }
  }
  return names;
};

for (const f of files) {
  const src = sources[f];
  for (const m of src.matchAll(/import\s*\{([^}]*)\}\s*from\s*'(\.[^']*)'/g)) {
    const names = m[1].split(',').map((s) => s.trim().split(/\s+as\s+/)[0]).filter(Boolean);
    const targetPath = resolve(jsDir, m[2]);
    const exists = existsSync(targetPath);
    check(`${f}: import target ${m[2]} exists`, exists);
    if (!exists) continue;
    const targetFile = targetPath.split(/[\\/]/).pop();
    const exported = exportNames(sources[targetFile] || '');
    const missing = names.filter((n) => !exported.has(n));
    check(`${f}: all names imported from ${targetFile} are exported`, missing.length === 0, missing.join(', '));
  }
}

// -- 4. getElementById ids exist in index.html ------------------------------
const html = readFileSync(join(root, 'index.html'), 'utf8');
const htmlIds = new Set([...html.matchAll(/\bid="([\w-]+)"/g)].map((m) => m[1]));
const appSrc = sources['app.js'];
const createdIds = new Set([...appSrc.matchAll(/\bid="([\w-]+)"/g)].map((m) => m[1]));
const referenced = new Set([...appSrc.matchAll(/getElementById\('([\w-]+)'\)/g)].map((m) => m[1]));
for (const id of referenced) {
  check(
    `app.js: #${id} exists in index.html or is created dynamically`,
    htmlIds.has(id) || createdIds.has(id),
  );
}

// -- 5. the module entry point referenced by the HTML exists -----------------
const entry = html.match(/<script[^>]*src="([^"]+)"/);
check('index.html script src resolves to a file', !!entry && existsSync(join(root, entry[1])), entry ? entry[1] : 'none');

// -- 6. index.html references only files that exist -------------------------
const htmlRefs = [...html.matchAll(/(?:src|href)="([^"#][^"]*)"/g)].map((m) => m[1]);
for (const ref of htmlRefs) {
check(`index.html: ${ref} exists`, existsSync(join(root, ref)));
}

console.log('');
if (failures > 0) {
  console.error(`${failures} module check(s) failed`);
  process.exit(1);
}
console.log('all module checks passed (static checks only - the WebGPU path needs a browser)');
