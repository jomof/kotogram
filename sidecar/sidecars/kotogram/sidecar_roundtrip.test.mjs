/**
 * @fileoverview Live Node v24 sidecar stdio & HTTP round-trip tests (pure built-in `node:test`).
 *
 * Covers SC-02 (partial slot fill -> live `kg rpc` SIGKILL -> clean restart, exact resume,
 * idempotent `request_id` replay, zero duplicate credit), SC-04 (fail-closed token auth on
 * startup & `POST /api/rpc`), SC-05 (live `GET /kg-play.js` byte-identical to `web/kg-play.js`
 * and `sidecar/sidecars/kotogram/kg-play.js`), and zero pre-close canary/key leaks across HTTP
 * responses, stdout, and stderr.
 *
 * Honesty boundary: Live sandboxed Jetski host checks (SC-01, SC-03, SC-06, SC-07, SC-08)
 * remain UNVERIFIED outside a live Jetski host runtime (`rubric_points: 0`).
 */

import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import {
  chmodSync,
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { after, describe, test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import vm from 'node:vm';

import {
  KgRpcBridge,
  loadProfilesRegistry,
  saveProfilesRegistryAtomic,
  validateDbFile,
} from './rpc_bridge.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, '..', '..', '..');
const MAIN_MJS = join(__dirname, 'main.mjs');
const WEB_KG_PLAY_JS = join(REPO_ROOT, 'web', 'kg-play.js');
const SIDECAR_KG_PLAY_JS = join(__dirname, 'kg-play.js');
const WEB_KG_WASM = join(REPO_ROOT, 'web', 'kg-wasm-bridge.wasm');
const SIDECAR_KG_WASM = join(__dirname, 'kg-wasm-bridge.wasm');
const SIDECAR_INDEX_HTML = join(__dirname, 'index.html');
const SIDECAR_STYLES_CSS = join(__dirname, 'styles.css');

const FORBIDDEN_PRE_CLOSE_KEYS = new Set([
  'prompt_id',
  'slot_count',
  'display_mask',
  'target_lp_ids',
  'lp_id',
  'lp_ids',
  'matched_slot',
  'slot_id',
  'slot_ids',
  'hint_target_slot',
  'hint_target_lp',
  'recorded_evidence',
  'recorded_evidence_count',
  'closure_evidence',
  'answer_key',
  'expected_token',
  'expected_tokens',
  'lattice_id',
  'answer_glosses',
  'tried_attempts',
  'attempt_diffs',
]);

const ITEM1_PRE_CLOSE_CANARIES = [
  'CANARY_SC_ITEM_01',
  'lp:CANARY_SC_TARGET_01',
  'CANARY_SC_HINT_01',
  'CANARY_SC_ANSWER_01',
  'sym:CANARY_SC_LAT_01',
  'lp:CANARY_SC_REG_01',
  'CANARY_SC_SLOT_A',
  'CANARY_SC_SLOT_B',
  'CANARY_SC_REAL_A1',
  'CANARY_SC_REAL_B1',
  'lp:CANARY_SC_PROBED_A',
  'lp:CANARY_SC_BIND_01',
  'ぽぱ',
];

const ITEM2_PRE_CLOSE_CANARIES = [
  'CANARY_SC_ITEM_02',
  'lp:CANARY_SC_TARGET_02',
  'CANARY_SC_ANSWER_02',
  'sym:CANARY_SC_LAT_02',
  'CANARY_SC_SLOT_C',
  'CANARY_SC_REAL_C1',
  'ぬね',
];

const ALL_PRE_CLOSE_LOG_CANARIES = [
  ...ITEM1_PRE_CLOSE_CANARIES,
  'ぱぴ',
  ...ITEM2_PRE_CLOSE_CANARIES,
  'CANARY_SC_HINT_02',
];

function syntheticCanaryPack() {
  return {
    schema: 'kotogram-dev-preview/v1',
    author: 'symbolic_fixture',
    rubric_points: 0,
    labels: {
      preview: 'LBL_PREVIEW',
      teach: 'LBL_TEACH',
      example: 'LBL_EXAMPLE',
      practice: 'LBL_PRACTICE',
      so_far: 'LBL_SO_FAR',
      more_needed: '[LBL_MORE]',
      placed: 'LBL_PLACED',
      not_placed: 'LBL_NOT_PLACED',
      duplicate: 'LBL_DUPLICATE',
      bind: 'LBL_BIND',
      register_mismatch: 'LBL_REG_MISMATCH',
      order: 'LBL_ORDER',
      complete: 'LBL_COMPLETE',
      hint: 'LBL_HINT',
      answer: 'LBL_ANSWER',
      challenge: 'LBL_CHALLENGE',
      actions: 'LBL_ACTIONS :hint :giveup :challenge :next :quit',
      continue: 'LBL_CONTINUE',
      stop: 'LBL_STOP',
      again: 'LBL_AGAIN',
      saved: 'LBL_SAVED',
      review: 'LBL_REVIEW',
    },
    items: [
      {
        id: 'CANARY_SC_ITEM_01',
        target_lp: 'lp:CANARY_SC_TARGET_01',
        explanation: 'CANARY_SC_EXP_01',
        example: 'CANARY_SC_EX_01',
        prompt: 'PROMPT_SC_01',
        support: ['SUP_SC_01'],
        hint: 'CANARY_SC_HINT_01',
        answer: 'CANARY_SC_ANSWER_01',
        lattice: {
          lattice_id: 'sym:CANARY_SC_LAT_01',
          is_symbolic_fixture: true,
          register_policy: {
            kind: 'required',
            required: 'polite',
            required_target_lps: ['lp:CANARY_SC_REG_01'],
          },
          terminal_punctuation: '。',
          slots: [
            {
              id: 'CANARY_SC_SLOT_A',
              display_order: 0,
              optional: false,
              placeholder: '',
              requires_bound_host: true,
              realizations: [
                {
                  id: 'CANARY_SC_REAL_A1',
                  accepted_surfaces: ['ぱぴ'],
                  canonical_display: 'ぱぴ',
                  probed_lps: ['lp:CANARY_SC_PROBED_A'],
                },
              ],
            },
            {
              id: 'CANARY_SC_SLOT_B',
              display_order: 1,
              optional: false,
              placeholder: '',
              requires_bound_host: true,
              realizations: [
                {
                  id: 'CANARY_SC_REAL_B1',
                  accepted_surfaces: ['ぽぱ'],
                  canonical_display: 'ぽぱ',
                  register: 'polite',
                  probed_lps: ['lp:CANARY_SC_TARGET_01'],
                },
              ],
            },
          ],
          ordering: [{ before: 'CANARY_SC_SLOT_A', after: 'CANARY_SC_SLOT_B' }],
          lp_bindings: [
            {
              lp_id: 'lp:CANARY_SC_BIND_01',
              required_slots: ['CANARY_SC_SLOT_A', 'CANARY_SC_SLOT_B'],
            },
          ],
        },
      },
      {
        id: 'CANARY_SC_ITEM_02',
        target_lp: 'lp:CANARY_SC_TARGET_02',
        explanation: 'CANARY_SC_EXP_02',
        example: 'CANARY_SC_EX_02',
        prompt: 'PROMPT_SC_02',
        support: [],
        hint: 'CANARY_SC_HINT_02',
        answer: 'CANARY_SC_ANSWER_02',
        lattice: {
          lattice_id: 'sym:CANARY_SC_LAT_02',
          is_symbolic_fixture: true,
          register_policy: { kind: 'any' },
          terminal_punctuation: '',
          slots: [
            {
              id: 'CANARY_SC_SLOT_C',
              display_order: 0,
              optional: false,
              placeholder: '',
              requires_bound_host: true,
              realizations: [
                {
                  id: 'CANARY_SC_REAL_C1',
                  accepted_surfaces: ['ぬね'],
                  canonical_display: 'ぬね',
                  probed_lps: ['lp:CANARY_SC_TARGET_02'],
                },
              ],
            },
          ],
          ordering: [],
          lp_bindings: [],
        },
      },
    ],
  };
}

function resolveKgBinary() {
  const candidates = [
    process.env.KOTOGRAM_BIN,
    process.env.CARGO_BIN_EXE_kg,
    process.env.CARGO_TARGET_DIR ? join(process.env.CARGO_TARGET_DIR, 'debug', 'kg') : null,
    join(REPO_ROOT, 'target', 'debug', 'kg'),
  ].filter(Boolean);

  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return resolve(candidate);
    }
  }
  throw new Error(
    `Could not locate compiled kg binary (checked KOTOGRAM_BIN, CARGO_TARGET_DIR, target/debug/kg)`
  );
}

const tempDirsToCleanup = new Set();
const liveProcsToCleanup = new Set();

function makeScratchDir(prefix) {
  const base =
    process.env.KOTOGRAM_TEST_TMPDIR && existsSync(process.env.KOTOGRAM_TEST_TMPDIR)
      ? resolve(process.env.KOTOGRAM_TEST_TMPDIR)
      : tmpdir();
  const dir = mkdtempSync(join(base, prefix));
  tempDirsToCleanup.add(dir);
  return dir;
}

/**
 * Resolves the Jetski `sidecar_sdk` ESM loader (`register_loader.js`) so `main.mjs`
 * runs against the real installed `sidecar_sdk` whenever present. Only when running
 * in a clean container without Jetski installed (and when KOTOGRAM_REQUIRE_REAL_SIDECAR_SDK
 * is not '1') does it create an ephemeral pure-Node fallback loader under `/tmp`.
 */
function resolveSidecarSdkLoader() {
  const candidates = [
    process.env.KOTOGRAM_SIDECAR_SDK_LOADER,
    process.env.ANTIGRAVITY_APP_DATA_DIR
      ? join(
          process.env.ANTIGRAVITY_APP_DATA_DIR,
          'lib',
          'node_modules',
          'sidecar_sdk',
          'register_loader.js'
        )
      : null,
    join(homedir(), '.gemini', 'jetski', 'lib', 'node_modules', 'sidecar_sdk', 'register_loader.js'),
    join(
      homedir(),
      '.gemini',
      'antigravity',
      'lib',
      'node_modules',
      'sidecar_sdk',
      'register_loader.js'
    ),
  ].filter(Boolean);

  for (const loaderPath of candidates) {
    const indexPath = join(dirname(loaderPath), 'index.mjs');
    if (existsSync(loaderPath) && existsSync(indexPath)) {
      return {
        loaderUrl: pathToFileURL(resolve(loaderPath)).href,
        source: 'real-jetski-sidecar-sdk',
      };
    }
  }

  if (process.env.KOTOGRAM_REQUIRE_REAL_SIDECAR_SDK === '1') {
    throw new Error('Real Jetski sidecar_sdk register_loader.js not found');
  }

  const shimDir = makeScratchDir('kg-sidecar-sdk-shim-');
  const indexFile = join(shimDir, 'index.mjs');
  const resolverFile = join(shimDir, 'esm_resolver.js');
  const registerFile = join(shimDir, 'register_loader.js');

  writeFileSync(
    indexFile,
    `import { createServer } from 'node:http';
const BIND_HOST = '127.0.0.1';
export class Response {
  constructor(body, { contentType = 'text/plain', status = 200, headers } = {}) {
    this.body = body;
    this.contentType = contentType;
    this.status = status;
    this.headers = headers;
  }
}
export class SidecarApp {
  #token;
  #port;
  #server;
  #pages = new Map();
  #apis = new Map();
  constructor() {
    const lsAddr = process.env.ANTIGRAVITY_LS_ADDRESS;
    const csrf = process.env.ANTIGRAVITY_CSRF_TOKEN;
    const portStr = process.env.ANTIGRAVITY_SIDECAR_WEB_PORT;
    if (!lsAddr || !csrf || !portStr) {
      throw new Error('Missing required sidecar environment variables');
    }
    this.#token = process.env.ANTIGRAVITY_SIDECAR_UI_TOKEN;
    this.#port = parseInt(portStr, 10);
  }
  page(path, handler) { this.#pages.set(path, handler); }
  api(path, handler, method = 'POST') {
    if (!this.#apis.has(path)) this.#apis.set(path, new Map());
    this.#apis.get(path).set(method.toUpperCase(), handler);
  }
  run() {
    this.#pages.set('/preload.js', () => '// test preload shim\\n');
    const server = createServer(async (req, res) => {
      const url = new URL(req.url, \`http://localhost:\${this.#port}\`);
      if (req.method !== 'GET' && !this.#validateToken(req, url)) {
        res.writeHead(401, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'unauthorized' }));
        return;
      }
      if (req.method === 'GET' && this.#pages.has(url.pathname)) {
        const content = await this.#pages.get(url.pathname)();
        if (content instanceof Response) {
          res.writeHead(content.status || 200, { 'Content-Type': content.contentType, ...content.headers });
          res.end(content.body);
          return;
        }
        const isJS = url.pathname.endsWith('.js');
        res.writeHead(200, { 'Content-Type': isJS ? 'application/javascript' : 'text/html' });
        res.end(content);
        return;
      }
      if (this.#apis.has(url.pathname)) {
        const methodMap = this.#apis.get(url.pathname);
        if (methodMap.has(req.method)) {
          const handler = methodMap.get(req.method);
          let body = '';
          req.on('data', (chunk) => { body += chunk; });
          req.on('end', async () => {
            try {
              const data = {};
              if (req.method === 'GET' || url.searchParams.size > 0) {
                for (const [key, value] of url.searchParams.entries()) {
                  if (key.toLowerCase() !== 'token') data[key] = value;
                }
              }
              if (body) Object.assign(data, JSON.parse(body));
              const result = await handler(data);
              if (result instanceof Response || (result && typeof result === 'object' && result.contentType && result.body !== undefined)) {
                const status = result.status || 200;
                const respBody = typeof result.body === 'string' ? result.body : Buffer.from(result.body);
                res.writeHead(status, { 'Content-Type': result.contentType, ...result.headers });
                res.end(respBody);
                return;
              }
              res.writeHead(200, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify(result));
            } catch (err) {
              res.writeHead(500, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify({ error: err.message }));
            }
          });
          return;
        }
        res.writeHead(405, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Method Not Allowed' }));
        return;
      }
      res.writeHead(404);
      res.end('Not found');
    });
    return new Promise((resolveRun) => {
      this.#server = server.listen(this.#port, BIND_HOST, () => {
        console.log(\`[sidecar] listening on \${BIND_HOST}:\${server.address().port}\`);
        resolveRun(server);
      });
    });
  }
  close() {
    return new Promise((resolveClose) => this.#server ? this.#server.close(() => resolveClose()) : resolveClose());
  }
  #validateToken(req, url) {
    if (url.pathname === '/preload.js') return true;
    if (!this.#token) return true;
    const provided = req.headers['x-sidecar-token'] || url.searchParams.get('token');
    return provided === this.#token;
  }
}
`,
    'utf-8'
  );
  writeFileSync(
    resolverFile,
    `export async function resolve(specifier, context, nextResolve) {
  if (specifier === 'sidecar_sdk') {
    return { shortCircuit: true, url: new URL('./index.mjs', import.meta.url).href };
  }
  return nextResolve(specifier, context);
}
`,
    'utf-8'
  );
  writeFileSync(
    registerFile,
    `import { register } from 'node:module';
register(new URL('./esm_resolver.js', import.meta.url));
`,
    'utf-8'
  );

  return {
    loaderUrl: pathToFileURL(registerFile).href,
    source: 'fallback-node-http-shim',
  };
}

function findDirectChildPids(ppid, expectedArgSubstring = null) {
  if (process.platform === 'linux') {
    const pids = [];
    for (const entry of readdirSync('/proc')) {
      if (!/^\d+$/.test(entry)) continue;
      try {
        const statusText = readFileSync(`/proc/${entry}/status`, 'utf-8');
        const match = statusText.match(/^PPid:\s+(\d+)/m);
        if (!match || Number(match[1]) !== ppid) continue;
        // Skip zombies that are already dead awaiting waitpid.
        if (/^State:\s+Z/m.test(statusText)) continue;
        if (expectedArgSubstring) {
          const cmdline = readFileSync(`/proc/${entry}/cmdline`, 'utf-8');
          if (!cmdline.includes(expectedArgSubstring)) continue;
        }
        pids.push(Number(entry));
      } catch {
        // Process exited between readdir and readFile.
      }
    }
    return pids;
  }

  try {
    const out = execFileSync('pgrep', ['-P', String(ppid)], { encoding: 'utf-8' }).trim();
    if (!out) return [];
    return out
      .split(/\s+/)
      .map((s) => Number(s))
      .filter((n) => Number.isInteger(n) && n > 0);
  } catch {
    return [];
  }
}

function readProcessEnviron(pid) {
  if (process.platform !== 'linux') return null;
  try {
    return readFileSync(`/proc/${pid}/environ`, 'utf-8');
  } catch {
    return null;
  }
}

function assertNoForbiddenKeys(value, label) {
  if (Array.isArray(value)) {
    for (const item of value) {
      assertNoForbiddenKeys(item, label);
    }
    return;
  }
  if (value !== null && typeof value === 'object') {
    for (const [key, child] of Object.entries(value)) {
      assert.ok(
        !FORBIDDEN_PRE_CLOSE_KEYS.has(key),
        `${label}: forbidden pre-close key '${key}' in ${JSON.stringify(value)}`
      );
      assertNoForbiddenKeys(child, label);
    }
  }
}

function assertNoCanaryStrings(text, canaries, label) {
  for (const needle of canaries) {
    assert.ok(!text.includes(needle), `${label}: leaked forbidden token '${needle}' in ${text}`);
  }
}

function assertPreCloseClean(resultObj, canaries, label) {
  assertNoForbiddenKeys(resultObj, label);
  assertNoCanaryStrings(JSON.stringify(resultObj), canaries, label);
}

async function waitUntil(predicate, timeoutMs = 5_000, intervalMs = 15) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const val = await predicate();
    if (val) return val;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  return null;
}

const KG_BIN = resolveKgBinary();
const SDK = resolveSidecarSdkLoader();

async function spawnSidecar({
  token = `sc-tok-${randomUUID()}`,
  dataDir,
  profileId = 'sidecar-node-user',
  packPath = null,
  adminReset = false,
}) {
  const env = {
    PATH: process.env.PATH || '',
    LANG: process.env.LANG || 'C.UTF-8',
    ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:1',
    ANTIGRAVITY_CSRF_TOKEN: `csrf-${randomUUID()}`,
    ANTIGRAVITY_SIDECAR_WEB_PORT: '0',
    ANTIGRAVITY_SIDECAR_UI_TOKEN: token,
    ANTIGRAVITY_EXECUTABLE_DATA_DIR: dataDir,
    KOTOGRAM_BIN: KG_BIN,
    KOTOGRAM_PROFILE_ID: profileId,
  };
  if (packPath) {
    env.KOTOGRAM_PACK = packPath;
  }
  if (adminReset) {
    env.KOTOGRAM_ADMIN_RESET = '1';
  }

  const proc = spawn(process.execPath, [`--import=${SDK.loaderUrl}`, MAIN_MJS], {
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  liveProcsToCleanup.add(proc);

  const logs = { stdout: '', stderr: '' };
  proc.stderr.on('data', (chunk) => {
    logs.stderr += chunk.toString('utf-8');
  });

  const port = await new Promise((resolvePort, rejectPort) => {
    const timer = setTimeout(() => {
      rejectPort(
        new Error(
          `Timed out waiting for main.mjs startup (stdout=${JSON.stringify(logs.stdout)}, stderr=${JSON.stringify(logs.stderr)})`
        )
      );
    }, 8_000);

    proc.stdout.on('data', (chunk) => {
      logs.stdout += chunk.toString('utf-8');
      const match = logs.stdout.match(/listening on 127\.0\.0\.1:(\d+)/);
      if (match) {
        clearTimeout(timer);
        resolvePort(Number(match[1]));
      }
    });

    proc.once('exit', (code, signal) => {
      clearTimeout(timer);
      rejectPort(
        new Error(
          `main.mjs exited before listening (code=${code}, signal=${signal}, stdout=${JSON.stringify(logs.stdout)}, stderr=${JSON.stringify(logs.stderr)})`
        )
      );
    });
  });

  const baseUrl = `http://127.0.0.1:${port}`;
  const dbPath = join(resolve(dataDir), 'learner.redb');

  async function rpc(method, params = {}, { id = 1, authToken = token } = {}) {
    const headers = { 'Content-Type': 'application/json' };
    if (authToken !== null && authToken !== undefined) {
      headers['X-Sidecar-Token'] = authToken;
    }
    const res = await fetch(`${baseUrl}/api/rpc`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ jsonrpc: '2.0', id, method, params }),
    });
    const text = await res.text();
    const json = text ? JSON.parse(text) : null;
    return { status: res.status, json, text, headers: res.headers };
  }

  async function bridgeStatus({ authToken = token } = {}) {
    const headers = { 'Content-Type': 'application/json' };
    if (authToken !== null && authToken !== undefined) {
      headers['X-Sidecar-Token'] = authToken;
    }
    const res = await fetch(`${baseUrl}/api/bridge-status`, {
      method: 'POST',
      headers,
      body: '{}',
    });
    const text = await res.text();
    const json = text ? JSON.parse(text) : null;
    return { status: res.status, json, text };
  }

  function kgChildPids() {
    return findDirectChildPids(proc.pid, dbPath);
  }

  async function stop() {
    if (proc.exitCode === null && proc.signalCode === null) {
      const exitPromise = new Promise((resolveExit) => {
        proc.once('exit', (code, signal) => resolveExit({ code, signal }));
      });
      try {
        proc.kill('SIGTERM');
      } catch {
        // Already exited.
      }
      let killTimer = null;
      const exitInfo = await Promise.race([
        exitPromise,
        new Promise((resolveTimeout) => {
          killTimer = setTimeout(() => resolveTimeout(null), 4_000);
          killTimer.unref?.();
        }),
      ]);
      if (killTimer) clearTimeout(killTimer);
      if (!exitInfo) {
        for (const cpid of findDirectChildPids(proc.pid)) {
          try {
            process.kill(cpid, 'SIGKILL');
          } catch {}
        }
        try {
          proc.kill('SIGKILL');
        } catch {}
        await exitPromise;
      }
      liveProcsToCleanup.delete(proc);
      return exitInfo;
    }
    liveProcsToCleanup.delete(proc);
    return { code: proc.exitCode, signal: proc.signalCode };
  }

  return { proc, port, baseUrl, token, dataDir, dbPath, logs, rpc, bridgeStatus, kgChildPids, stop };
}

function runMainExpectFailure(envOverrides) {
  return new Promise((resolveExit, rejectExit) => {
    const proc = spawn(process.execPath, [`--import=${SDK.loaderUrl}`, MAIN_MJS], {
      env: {
        PATH: process.env.PATH || '',
        LANG: process.env.LANG || 'C.UTF-8',
        ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:1',
        ANTIGRAVITY_CSRF_TOKEN: 'fail-closed-csrf',
        ANTIGRAVITY_SIDECAR_WEB_PORT: '0',
        KOTOGRAM_BIN: KG_BIN,
        ...envOverrides,
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    liveProcsToCleanup.add(proc);
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (c) => {
      stdout += c.toString('utf-8');
    });
    proc.stderr.on('data', (c) => {
      stderr += c.toString('utf-8');
    });
    const timer = setTimeout(() => {
      try {
        proc.kill('SIGKILL');
      } catch {}
      liveProcsToCleanup.delete(proc);
      rejectExit(new Error(`main.mjs did not fail closed within 5s (stdout=${stdout})`));
    }, 5_000);
    proc.once('exit', (code, signal) => {
      clearTimeout(timer);
      liveProcsToCleanup.delete(proc);
      resolveExit({ code, signal, stdout, stderr });
    });
  });
}

after(() => {
  for (const proc of liveProcsToCleanup) {
    for (const cpid of findDirectChildPids(proc.pid)) {
      try {
        process.kill(cpid, 'SIGKILL');
      } catch {}
    }
    try {
      proc.kill('SIGKILL');
    } catch {}
  }
  liveProcsToCleanup.clear();

  for (const dir of tempDirsToCleanup) {
    rmSync(dir, { recursive: true, force: true });
  }
  tempDirsToCleanup.clear();
});

describe(`Kotogram live Node v24 sidecar round-trip (sdk=${SDK.source})`, () => {
  test('SC-04: fail-closed startup and POST /api/rpc token enforcement', async () => {
    const scratch = makeScratchDir('kg-sc04-');
    const dataDir = join(scratch, 'data');
    const packPath = join(scratch, 'canary-pack.json');
    writeFileSync(packPath, JSON.stringify(syntheticCanaryPack()), 'utf-8');

    // 1. Refuse startup when ANTIGRAVITY_SIDECAR_UI_TOKEN is unset, empty, or whitespace.
    for (const badToken of [undefined, '', '   \t\n']) {
      const env = { ANTIGRAVITY_EXECUTABLE_DATA_DIR: dataDir };
      if (badToken !== undefined) {
        env.ANTIGRAVITY_SIDECAR_UI_TOKEN = badToken;
      }
      const res = await runMainExpectFailure(env);
      assert.equal(res.code, 1, `expected exit 1 for token=${JSON.stringify(badToken)}`);
      assert.match(res.stderr, /ANTIGRAVITY_SIDECAR_UI_TOKEN/);
      assert.equal(res.stdout, '');
    }

    // 2. Refuse startup when ANTIGRAVITY_EXECUTABLE_DATA_DIR is unset or whitespace.
    for (const badDir of [undefined, '   ']) {
      const env = { ANTIGRAVITY_SIDECAR_UI_TOKEN: 'valid-token-check' };
      if (badDir !== undefined) {
        env.ANTIGRAVITY_EXECUTABLE_DATA_DIR = badDir;
      }
      const res = await runMainExpectFailure(env);
      assert.equal(res.code, 1, `expected exit 1 for dataDir=${JSON.stringify(badDir)}`);
      assert.match(res.stderr, /ANTIGRAVITY_EXECUTABLE_DATA_DIR/);
      assert.equal(res.stdout, '');
    }

    // 3. Launch live main.mjs against real `kg rpc --engine core --db ... --pack <canary>`.
    const secretToken = `sc04-secret-${randomUUID()}`;
    const sidecar = await spawnSidecar({
      token: secretToken,
      dataDir,
      profileId: 'sc04-learner',
      packPath,
    });

    try {
      // Missing token -> 401 fail-closed.
      const noTok = await sidecar.rpc('profile.summary', {}, { id: 1, authToken: null });
      assert.equal(noTok.status, 401);
      assert.equal(noTok.json?.error, 'unauthorized');

      // Wrong token -> 401 fail-closed.
      const wrongTok = await sidecar.rpc(
        'profile.summary',
        {},
        { id: 2, authToken: 'wrong-sidecar-token' }
      );
      assert.equal(wrongTok.status, 401);
      assert.equal(wrongTok.json?.error, 'unauthorized');

      // POST /api/bridge-status also requires valid X-Sidecar-Token.
      const statusNoTok = await sidecar.bridgeStatus({ authToken: null });
      assert.equal(statusNoTok.status, 401);
      const statusWrongTok = await sidecar.bridgeStatus({ authToken: 'wrong' });
      assert.equal(statusWrongTok.status, 401);

      // GET /api/rpc and GET /api/bridge-status are rejected (POST-only).
      const getRpc = await fetch(`${sidecar.baseUrl}/api/rpc`);
      assert.equal(getRpc.status, 405);
      const getStatus = await fetch(`${sidecar.baseUrl}/api/bridge-status`);
      assert.equal(getStatus.status, 405);

      // Valid X-Sidecar-Token succeeds against real kg rpc.
      const ok = await sidecar.rpc('profile.summary', {}, { id: 3 });
      assert.equal(ok.status, 200);
      assert.equal(ok.json.jsonrpc, '2.0');
      assert.equal(ok.json.id, 3);
      assert.equal(ok.json.result.profile_id, 'sc04-learner');
      assert.equal(ok.json.result.rubric_points, 0);
      assert.equal(ok.json.result.total_prompts_completed, 0);

      // Non-allowlisted method and malformed JSON-RPC envelopes fail closed with 400.
      const blockedMethod = await sidecar.rpc('admin.dump_answers', {}, { id: 4 });
      assert.equal(blockedMethod.status, 400);
      assert.equal(blockedMethod.json.error.code, -32601);

      const badVersionRes = await fetch(`${sidecar.baseUrl}/api/rpc`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Sidecar-Token': secretToken,
        },
        body: JSON.stringify({ jsonrpc: '1.0', id: 5, method: 'profile.summary', params: {} }),
      });
      assert.equal(badVersionRes.status, 400);
      assert.equal((await badVersionRes.json()).error.code, -32600);

      const badParamsRes = await fetch(`${sidecar.baseUrl}/api/rpc`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Sidecar-Token': secretToken,
        },
        body: JSON.stringify({ jsonrpc: '2.0', id: 6, method: 'profile.summary', params: [] }),
      });
      assert.equal(badParamsRes.status, 400);
      assert.equal((await badParamsRes.json()).error.code, -32602);

      // Verify bridge-status exposes strictly the 6 sanitized keys and UNVERIFIED host marker.
      const st = await sidecar.bridgeStatus();
      assert.equal(st.status, 200);
      assert.deepEqual(
        Object.keys(st.json).sort(),
        [
          'binaryPresent',
          'childRunning',
          'hostSpawnRoundTrip',
          'lastError',
          'pendingRequests',
          'spawnCount',
        ]
      );
      assert.equal(st.json.childRunning, true);
      assert.equal(st.json.binaryPresent, true);
      assert.equal(st.json.spawnCount, 1);
      assert.equal(st.json.hostSpawnRoundTrip, 'UNVERIFIED');
      assert.ok(!st.text.includes(dataDir), 'bridge-status must not leak dataDir');
      assert.ok(!st.text.includes(packPath), 'bridge-status must not leak packPath');
      assert.ok(!st.text.includes(secretToken), 'bridge-status must not leak UI token');

      // Verify kg rpc child does NOT inherit ANTIGRAVITY_SIDECAR_UI_TOKEN.
      const childPids = sidecar.kgChildPids();
      assert.equal(childPids.length, 1);
      const childEnviron = readProcessEnviron(childPids[0]);
      if (childEnviron !== null) {
        assert.ok(
          !childEnviron.includes('ANTIGRAVITY_SIDECAR_UI_TOKEN') &&
            !childEnviron.includes(secretToken),
          'kg rpc child process must not receive ANTIGRAVITY_SIDECAR_UI_TOKEN'
        );
      }

      // Stdout/stderr must never leak the secret token or pack/DB secrets.
      assert.ok(!sidecar.logs.stdout.includes(secretToken));
      assert.ok(!sidecar.logs.stderr.includes(secretToken));
      assert.equal(sidecar.logs.stderr, '');
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0, 'main.mjs must exit cleanly with code 0 on SIGTERM');
      assert.deepEqual(sidecar.kgChildPids(), [], 'no kg rpc child may linger after shutdown');
    }
  });

  test('SC-02 & zero pre-close leaks: partial fill, SIGKILL restart, exact resume, idempotent replay, zero duplicate credit', async () => {
    const scratch = makeScratchDir('kg-sc02-');
    const dataDir = join(scratch, 'data');
    const packPath = join(scratch, 'canary-pack.json');
    writeFileSync(packPath, JSON.stringify(syntheticCanaryPack()), 'utf-8');

    const secretToken = `sc02-secret-${randomUUID()}`;
    const sidecar = await spawnSidecar({
      token: secretToken,
      dataDir,
      profileId: 'sc02-learner',
      packPath,
    });

    try {
      const sessionId = 'sc02-session-1';

      // 1. session.next -> Teach card (rubric_points: 0, zero forbidden pre-close keys or answer tokens).
      const next1 = await sidecar.rpc(
        'session.next',
        { request_id: randomUUID(), session_rev: 0, session_id: sessionId },
        { id: 10 }
      );
      assert.equal(next1.status, 200);
      assert.equal(next1.json.result.session_rev, 1);
      assert.equal(next1.json.result.deal_mode, 'teach');
      assert.equal(next1.json.result.rubric_points, 0);
      assert.equal(next1.json.result.prompt.rubric_points_eligible, false);
      assert.equal(next1.json.result.prompt.teaching.explanation, 'CANARY_SC_EXP_01');
      assertPreCloseClean(
        next1.json.result,
        [...ITEM1_PRE_CLOSE_CANARIES, 'ぱぴ', ...ITEM2_PRE_CLOSE_CANARIES],
        'SC-02 session.next teach'
      );

      // 2. attempt.submit -> BEGIN_PRACTICE (teaching card stripped, zero canary leaks).
      const beginPractice = await sidecar.rpc(
        'attempt.submit',
        { request_id: randomUUID(), session_rev: 1, session_id: sessionId },
        { id: 11 }
      );
      assert.equal(beginPractice.status, 200);
      assert.equal(beginPractice.json.result.session_rev, 2);
      assert.equal(beginPractice.json.result.feedback_code, 'BEGIN_PRACTICE');
      assert.equal(beginPractice.json.result.deal_mode, 'practice');
      assert.equal(beginPractice.json.result.prompt.prompt, 'PROMPT_SC_01');
      const turnIdBeforeKill = beginPractice.json.result.prompt.turn_id;
      assert.equal(typeof turnIdBeforeKill, 'string');
      assert.ok(turnIdBeforeKill.length > 0);
      assertPreCloseClean(
        beginPractice.json.result,
        [
          ...ITEM1_PRE_CLOSE_CANARIES,
          'CANARY_SC_EXP_01',
          'CANARY_SC_EX_01',
          'ぱぴ',
          ...ITEM2_PRE_CLOSE_CANARIES,
        ],
        'SC-02 BEGIN_PRACTICE'
      );

      // 3. Partial slot fill via attempt.apply ("papi" -> "ぱぴ", slot B still open).
      const applyReqId = randomUUID();
      const apply1 = await sidecar.rpc(
        'attempt.apply',
        {
          request_id: applyReqId,
          session_rev: 2,
          session_id: sessionId,
          input: 'papi',
        },
        { id: 12 }
      );
      assert.equal(apply1.status, 200);
      assert.equal(apply1.json.result.accepted, true);
      assert.equal(apply1.json.result.more_needed, true);
      assert.equal(apply1.json.result.idempotent_replay, false);
      assert.equal(apply1.json.result.session_rev, 3);
      assert.deepEqual(apply1.json.result.placed_fragments, ['ぱぴ']);
      assertPreCloseClean(
        apply1.json.result,
        [...ITEM1_PRE_CLOSE_CANARIES, ...ITEM2_PRE_CLOSE_CANARIES],
        'SC-02 partial attempt.apply'
      );

      // Pre-close log check before SIGKILL.
      assertNoCanaryStrings(
        sidecar.logs.stdout + sidecar.logs.stderr,
        [...ALL_PRE_CLOSE_LOG_CANARIES, secretToken, packPath, dataDir],
        'pre-close logs before SIGKILL'
      );

      // 4. Identify live kg rpc child PID #1 and SIGKILL it!
      const pidsBefore = sidecar.kgChildPids();
      assert.equal(pidsBefore.length, 1, `expected 1 kg rpc child, got ${pidsBefore}`);
      const pid1 = pidsBefore[0];
      const statusBeforeKill = await sidecar.bridgeStatus();
      assert.equal(statusBeforeKill.json.spawnCount, 1);

      process.kill(pid1, 'SIGKILL');

      // 5. Immediately call session.resume (exercising EPIPE restart race recovery!).
      let resumed = await sidecar.rpc('session.resume', { session_id: sessionId }, { id: 13 });
      if (resumed.status === 502) {
        // Only if the kernel hadn't torn down pid1's pipe before write(); retry must succeed.
        resumed = await sidecar.rpc('session.resume', { session_id: sessionId }, { id: 13 });
      }
      assert.equal(resumed.status, 200, `post-SIGKILL session.resume failed: ${resumed.text}`);
      assert.equal(resumed.json.result.session_rev, 3);
      assert.equal(resumed.json.result.prompts_completed, 0);
      assert.equal(resumed.json.result.active_prompt.turn_id, turnIdBeforeKill);
      assert.deepEqual(resumed.json.result.active_prompt.placed_fragments, ['ぱぴ']);
      assertPreCloseClean(
        resumed.json.result,
        [...ITEM1_PRE_CLOSE_CANARIES, ...ITEM2_PRE_CLOSE_CANARIES],
        'SC-02 post-SIGKILL session.resume'
      );

      // Verify a NEW kg rpc child PID was spawned (pid2 !== pid1, spawnCount === 2).
      const pidsAfter1 = sidecar.kgChildPids();
      assert.equal(pidsAfter1.length, 1);
      const pid2 = pidsAfter1[0];
      assert.notEqual(pid2, pid1, 'expected freshly restarted kg rpc child PID');
      const statusAfter1 = await sidecar.bridgeStatus();
      assert.equal(statusAfter1.json.childRunning, true);
      assert.equal(statusAfter1.json.spawnCount, 2);

      // 6. Replay exact partial attempt.apply request_id after restart -> idempotent, zero duplicate!
      const applyReplay = await sidecar.rpc(
        'attempt.apply',
        {
          request_id: applyReqId,
          session_rev: 2,
          session_id: sessionId,
          input: 'papi',
        },
        { id: 14 }
      );
      assert.equal(applyReplay.status, 200);
      assert.equal(applyReplay.json.result.accepted, true);
      assert.equal(applyReplay.json.result.idempotent_replay, true);
      assert.equal(applyReplay.json.result.session_rev, 3);
      assert.deepEqual(applyReplay.json.result.placed_fragments, ['ぱぴ']);
      assertPreCloseClean(
        applyReplay.json.result,
        [...ITEM1_PRE_CLOSE_CANARIES, ...ITEM2_PRE_CLOSE_CANARIES],
        'SC-02 post-SIGKILL idempotent apply replay'
      );

      // Mutated payload with same request_id must fail with -32002 (payload mismatch).
      const applyTamper = await sidecar.rpc(
        'attempt.apply',
        {
          request_id: applyReqId,
          session_rev: 2,
          session_id: sessionId,
          input: 'popa',
        },
        { id: 15 }
      );
      assert.equal(applyTamper.status, 200);
      assert.equal(applyTamper.json.error.code, -32002);

      // Still zero leaks in stdout/stderr before item close!
      assertNoCanaryStrings(
        sidecar.logs.stdout + sidecar.logs.stderr,
        [...ALL_PRE_CLOSE_LOG_CANARIES, secretToken, packPath, dataDir],
        'pre-close logs after SIGKILL + resume + replay'
      );
      assert.equal(sidecar.logs.stderr, '');

      // 7. Complete Item 1 via attempt.submit ("popa" -> "ぱぴ ぽぱ。").
      const submitReqId = randomUUID();
      const submit1 = await sidecar.rpc(
        'attempt.submit',
        {
          request_id: submitReqId,
          session_rev: 3,
          session_id: sessionId,
          input: 'popa',
        },
        { id: 16 }
      );
      assert.equal(submit1.status, 200);
      assert.equal(submit1.json.result.completed, true);
      assert.equal(submit1.json.result.idempotent_replay, false);
      assert.equal(submit1.json.result.session_rev, 4);
      assert.equal(submit1.json.result.completed_sentence, 'ぱぴ ぽぱ。');

      // 8. Second SIGKILL (wait for exit notification first -> clean post-exit respawn path)
      //    then replay attempt.submit with the EXACT submitReqId -> ZERO duplicate credit!
      process.kill(pid2, 'SIGKILL');
      const sawExited = await waitUntil(async () => {
        const st = await sidecar.bridgeStatus();
        return st.status === 200 && st.json.childRunning === false;
      });
      assert.ok(sawExited, 'expected bridge-status to observe childRunning=false after SIGKILL');

      const submitReplay = await sidecar.rpc(
        'attempt.submit',
        {
          request_id: submitReqId,
          session_rev: 3,
          session_id: sessionId,
          input: 'popa',
        },
        { id: 17 }
      );
      assert.equal(submitReplay.status, 200);
      assert.equal(submitReplay.json.result.completed, true);
      assert.equal(submitReplay.json.result.idempotent_replay, true);
      assert.equal(submitReplay.json.result.session_rev, 4);

      const pidsAfter2 = sidecar.kgChildPids();
      assert.equal(pidsAfter2.length, 1);
      assert.notEqual(pidsAfter2[0], pid2);
      const statusAfter2 = await sidecar.bridgeStatus();
      assert.equal(statusAfter2.json.spawnCount, 3);

      // Verify strictly 1 completed prompt (zero duplicate credit) and rubric_points: 0.
      const summary = await sidecar.rpc('profile.summary', {}, { id: 18 });
      assert.equal(summary.status, 200);
      assert.equal(summary.json.result.total_prompts_completed, 1);
      assert.equal(summary.json.result.rubric_points, 0);

      // 9. Advance to Item 2 and verify session.hint has zero forbidden pre-close keys/answers.
      const next2 = await sidecar.rpc(
        'session.next',
        { request_id: randomUUID(), session_rev: 4, session_id: sessionId },
        { id: 19 }
      );
      assert.equal(next2.status, 200);
      assert.equal(next2.json.result.deal_mode, 'teach');
      assertPreCloseClean(
        next2.json.result,
        [...ITEM2_PRE_CLOSE_CANARIES, 'CANARY_SC_HINT_02'],
        'SC-02 item2 session.next'
      );

      const begin2 = await sidecar.rpc(
        'attempt.submit',
        { request_id: randomUUID(), session_rev: 5, session_id: sessionId },
        { id: 20 }
      );
      assert.equal(begin2.status, 200);
      assert.equal(begin2.json.result.deal_mode, 'practice');
      assertPreCloseClean(
        begin2.json.result,
        [...ITEM2_PRE_CLOSE_CANARIES, 'CANARY_SC_HINT_02'],
        'SC-02 item2 BEGIN_PRACTICE'
      );

      const hint2 = await sidecar.rpc(
        'session.hint',
        { request_id: randomUUID(), session_rev: 6, session_id: sessionId },
        { id: 21 }
      );
      assert.equal(hint2.status, 200);
      assertPreCloseClean(hint2.json.result, ITEM2_PRE_CLOSE_CANARIES, 'SC-02 item2 session.hint');

      // Verify stdout and stderr remained completely leak-free across the whole session.
      assertNoCanaryStrings(
        sidecar.logs.stdout + sidecar.logs.stderr,
        [...ALL_PRE_CLOSE_LOG_CANARIES, secretToken, packPath, dataDir],
        'full-session sidecar logs'
      );
      assert.equal(sidecar.logs.stderr, '');
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0, 'main.mjs must exit cleanly with code 0 on SIGTERM');
      assert.deepEqual(sidecar.kgChildPids(), [], 'no kg rpc child may linger after shutdown');
    }
  });

  test('SC-02 direct KgRpcBridge: immediate post-SIGKILL EPIPE restart race and default no-pack spawn', async () => {
    const scratch = makeScratchDir('kg-bridge-direct-');
    const dataDir = join(scratch, 'data');
    const bridge = new KgRpcBridge({
      binaryPath: KG_BIN,
      dataDir,
      profileId: 'direct-bridge-user',
    });

    try {
      const dbPath = join(resolve(dataDir), 'learner.redb');
      const r1 = await bridge.call('profile.summary', {});
      assert.equal(r1.result.profile_id, 'direct-bridge-user');
      assert.equal(r1.result.rubric_points, 0);
      assert.equal(bridge.status().spawnCount, 1);

      const pids1 = findDirectChildPids(process.pid, dbPath);
      assert.equal(pids1.length, 1);
      const pid1 = pids1[0];

      // SIGKILL and immediately call without awaiting exit; bridge must reap & respawn cleanly.
      process.kill(pid1, 'SIGKILL');
      let r2;
      try {
        r2 = await bridge.call('profile.summary', {});
      } catch {
        // Fallback only if SIGKILL hadn't closed the pipe fd before write().
        r2 = await bridge.call('profile.summary', {});
      }
      assert.equal(r2.result.profile_id, 'direct-bridge-user');
      assert.equal(bridge.status().spawnCount, 2);

      const pids2 = findDirectChildPids(process.pid, dbPath);
      assert.equal(pids2.length, 1);
      assert.notEqual(pids2[0], pid1);
    } finally {
      await bridge.close();
      const dbPath = join(resolve(dataDir), 'learner.redb');
      assert.deepEqual(findDirectChildPids(process.pid, dbPath), []);
    }
  });

  test('SC-05: live HTTP GET /kg-play.js is byte-identical to web/kg-play.js and sidecar copy', async () => {
    const scratch = makeScratchDir('kg-sc05-');
    const dataDir = join(scratch, 'data');
    const secretToken = `sc05-secret-${randomUUID()}`;
    const sidecar = await spawnSidecar({
      token: secretToken,
      dataDir,
      profileId: 'sc05-learner',
    });

    try {
      const webBuf = readFileSync(WEB_KG_PLAY_JS);
      const sidecarBuf = readFileSync(SIDECAR_KG_PLAY_JS);
      assert.ok(webBuf.length > 0, 'web/kg-play.js must be non-empty');
      assert.equal(
        Buffer.compare(webBuf, sidecarBuf),
        0,
        'SC-05: sidecar/sidecars/kotogram/kg-play.js must be byte-identical to web/kg-play.js'
      );

      const jsRes = await fetch(`${sidecar.baseUrl}/kg-play.js`);
      assert.equal(jsRes.status, 200);
      assert.match(
        jsRes.headers.get('content-type') || '',
        /^application\/javascript\b/i,
        'GET /kg-play.js must return application/javascript'
      );
      const servedBuf = Buffer.from(await jsRes.arrayBuffer());
      assert.equal(
        Buffer.compare(servedBuf, webBuf),
        0,
        'SC-05: live HTTP GET /kg-play.js must be byte-identical to web/kg-play.js'
      );
      assert.equal(
        Buffer.compare(servedBuf, sidecarBuf),
        0,
        'SC-05: live HTTP GET /kg-play.js must be byte-identical to sidecar/sidecars/kotogram/kg-play.js'
      );

      // Also verify static shell and stylesheet routes and zero token reflection.
      const indexRes = await fetch(`${sidecar.baseUrl}/`);
      assert.equal(indexRes.status, 200);
      const indexBuf = Buffer.from(await indexRes.arrayBuffer());
      assert.equal(Buffer.compare(indexBuf, readFileSync(SIDECAR_INDEX_HTML)), 0);
      assert.ok(!indexBuf.toString('utf-8').includes(secretToken));

      const cssRes = await fetch(`${sidecar.baseUrl}/styles.css`);
      assert.equal(cssRes.status, 200);
      assert.match(cssRes.headers.get('content-type') || '', /^text\/css\b/i);
      const cssBuf = Buffer.from(await cssRes.arrayBuffer());
      assert.equal(Buffer.compare(cssBuf, readFileSync(SIDECAR_STYLES_CSS)), 0);
      assert.ok(!cssBuf.toString('utf-8').includes(secretToken));
      assert.equal(sidecar.logs.stderr, '');
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0, 'main.mjs must exit cleanly with code 0 on SIGTERM');
      assert.deepEqual(sidecar.kgChildPids(), [], 'no kg rpc child may linger after shutdown');
    }
  });

  test('admin reset disabled by default (403) and capabilities reflect disabled state', async () => {
    const scratch = makeScratchDir('kg-admin-off-');
    const dataDir = join(scratch, 'data');
    const token = `adm-off-${randomUUID()}`;
    const sidecar = await spawnSidecar({
      token,
      dataDir,
      profileId: 'adm-off-user',
      adminReset: false,
    });

    try {
      const capRes = await fetch(`${sidecar.baseUrl}/api/admin/capabilities`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({}),
      });
      assert.equal(capRes.status, 200);
      const caps = await capRes.json();
      assert.equal(caps.adminResetEnabled, false);
      assert.equal(caps.adminInspectorEnabled, false);

      const resetRes = await fetch(`${sidecar.baseUrl}/api/admin/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ confirm: true }),
      });
      assert.equal(resetRes.status, 403);
      const body = await resetRes.json();
      assert.equal(body.ok, false);

      const inspRes = await fetch(`${sidecar.baseUrl}/api/admin/inspector`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ session_id: 'local-main' }),
      });
      assert.equal(inspRes.status, 403);
      const inspBody = await inspRes.json();
      assert.equal(inspBody.ok, false);

      const rpcInsp = await sidecar.rpc('admin.srs_inspector', { session_id: 'local-main' }, { id: 99 });
      assert.equal(rpcInsp.status, 400);
      assert.equal(rpcInsp.json.error.code, -32601);
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0);
      assert.deepEqual(sidecar.kgChildPids(), []);
    }
  });

  test('admin reset enabled requires confirm:true and wipes learner.redb back to rev 0', async () => {
    const scratch = makeScratchDir('kg-admin-on-');
    const dataDir = join(scratch, 'data');
    const token = `adm-on-${randomUUID()}`;
    const sidecar = await spawnSidecar({
      token,
      dataDir,
      profileId: 'adm-on-user',
      adminReset: true,
    });

    try {
      const capRes = await fetch(`${sidecar.baseUrl}/api/admin/capabilities`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({}),
      });
      assert.equal(capRes.status, 200);
      const caps = await capRes.json();
      assert.equal(caps.adminResetEnabled, true);
      assert.equal(caps.adminInspectorEnabled, true);

      // Even with admin enabled, /api/rpc must NEVER expose admin.srs_inspector.
      const rpcInsp = await sidecar.rpc('admin.srs_inspector', { session_id: 'local-main' }, { id: 98 });
      assert.equal(rpcInsp.status, 400);
      assert.equal(rpcInsp.json.error.code, -32601);

      const r1 = await sidecar.rpc('session.next', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: 'local-main',
      });
      assert.equal(r1.status, 200);
      assert.equal(r1.json.result.session_rev, 1);

      const unconfirmed = await fetch(`${sidecar.baseUrl}/api/admin/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ confirm: false }),
      });
      assert.equal(unconfirmed.status, 400);

      const confirmed = await fetch(`${sidecar.baseUrl}/api/admin/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ confirm: true }),
      });
      assert.equal(confirmed.status, 200);
      assert.deepEqual(await confirmed.json(), { ok: true, reset: true });

      const resumed = await sidecar.rpc('session.resume', { session_id: 'local-main' });
      assert.equal(resumed.status, 200);
      assert.equal(resumed.json.result.session_rev, 0);
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0);
      assert.deepEqual(sidecar.kgChildPids(), []);
    }
  });

  test('corrupt learner.redb triggers one-shot .bak recovery and clean restart', async () => {
    const scratch = makeScratchDir('kg-schema-heal-');
    const dataDir = join(scratch, 'data');
    const dbPath = join(resolve(dataDir), 'learner.redb');
    const { mkdirSync } = await import('node:fs');
    mkdirSync(dataDir, { recursive: true });
    writeFileSync(dbPath, Buffer.from('not-a-valid-redb-file-schema-v0'));

    const bridge = new KgRpcBridge({
      binaryPath: KG_BIN,
      dataDir,
      profileId: 'heal-user',
    });

    try {
      const r = await bridge.call('session.resume', { session_id: 'local-main' });
      assert.equal(r.result.session_rev, 0);
      assert.equal(existsSync(`${dbPath}.bak`), true);
      assert.equal(existsSync(dbPath), true);
      assert.equal(bridge.status().spawnCount, 2);
    } finally {
      await bridge.close();
      assert.deepEqual(findDirectChildPids(process.pid, dbPath), []);
    }
  });

  test('close() waits for OS reap after SIGKILL escalation when child ignores EOF and SIGTERM', async () => {
    const scratch = makeScratchDir('kg-reap-race-');
    const dataDir = join(scratch, 'data');
    const dbPath = join(resolve(dataDir), 'learner.redb');
    const stubBin = join(scratch, 'stub-kg.mjs');
    writeFileSync(
      stubBin,
      `#!${process.execPath}
import { createInterface } from 'node:readline';
process.on('SIGTERM', () => {});
process.stdin.resume();
const keepAlive = setInterval(() => {}, 10_000);
const rl = createInterface({ input: process.stdin });
rl.on('line', (line) => {
  if (!line.trim()) return;
  const req = JSON.parse(line);
  process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { profile_id: 'reap-user' } }) + '\\n');
});
rl.on('close', () => {
  // Intentionally refuse to exit on stdin EOF so bridge must escalate SIGTERM -> SIGKILL.
  void keepAlive;
});
`
    );
    chmodSync(stubBin, 0o755);

    const bridge = new KgRpcBridge({
      binaryPath: stubBin,
      dataDir,
      profileId: 'reap-user',
      shutdownGraceMs: 25,
    });

    try {
      const res = await bridge.call('profile.summary', {});
      assert.equal(res.result.profile_id, 'reap-user');
      const pids = findDirectChildPids(process.pid, dbPath);
      assert.equal(pids.length, 1);
      const childPid = pids[0];

      await bridge.close();
      assert.deepEqual(
        findDirectChildPids(process.pid, dbPath),
        [],
        'child PID must be fully reaped before bridge.close() resolves after SIGKILL'
      );
      assert.throws(() => process.kill(childPid, 0), { code: 'ESRCH' });
    } finally {
      await bridge.close();
    }
  });

  test('admin inspector returns all 5 sections when enabled and profile.boost_daily_new unlocks new items over /api/rpc', async () => {
    const scratch = makeScratchDir('kg-insp-pace-');
    const dataDir = join(scratch, 'data');
    const packPath = join(scratch, 'multi-lp-pack.json');
    const base = syntheticCanaryPack();
    const syllables = [
      'ぱ', 'ぴ', 'ぷ', 'ぺ', 'ぽ', 'ば', 'び', 'ぶ', 'べ', 'ぼ',
      'ま', 'み', 'む', 'め', 'も', 'な', 'に', 'ぬ', 'ね', 'の',
    ];
    const tokenFor = (i) => `${syllables[i % 20]}${syllables[(i * 7 + 3) % 20]}`;
    const vocab_items = [];
    for (let i = 0; i < 17; i += 1) {
      const tok = tokenFor(i);
      vocab_items.push({
        vocab_item_id: `vocab:canary_${i}`,
        lp_id: `lp:CANARY_PACE_${i}`,
        lp_kind: 'lexeme_sense',
        fixture_kind: 'production',
        rubric_points_eligible: false,
        band: 'N5',
        quiz_kind: 'meaning_to_surface',
        prompt_token: `PROMPT_VOCAB_${i}`,
        required_register: null,
        accepted_surfaces: [tok],
        canonical_display: tok,
        accepted_readings: [tok],
        hint_cues: [`HINT_VOCAB_${i}`],
        confusables: [],
        is_holdout: false,
        is_root: true,
      });
    }
    writeFileSync(packPath, JSON.stringify({ ...base, vocab_items }));

    const token = `insp-on-${randomUUID()}`;
    const sidecar = await spawnSidecar({
      token,
      dataDir,
      profileId: 'insp-pace-user',
      packPath,
      adminReset: true,
    });

    try {
      const setMode = await sidecar.rpc('session.set_mode', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: 'local-main',
        activity_mode: 'vocab_standalone',
      });
      assert.equal(setMode.status, 200);
      let rev = setMode.json.result.session_rev;

      for (let step = 0; step < 15; step += 1) {
        const expectedCap = step < 5 ? 5 : step < 8 ? 8 : step < 11 ? 11 : step < 14 ? 14 : 15;
        const next = await sidecar.rpc('session.next', {
          request_id: randomUUID(),
          session_rev: rev,
          session_id: 'local-main',
        });
        assert.equal(next.status, 200);
        assert.equal(next.json.result.activity_channel, 'vocab_standalone');
        assert.equal(next.json.result.pacing.early_consolidation, false);
        assert.equal(next.json.result.pacing.daily_new_cap, expectedCap);
        rev = next.json.result.session_rev;

        const idx = Number(next.json.result.prompt.cue_code.replace('PROMPT_VOCAB_', ''));
        const done = await sidecar.rpc('attempt.submit', {
          request_id: randomUUID(),
          session_rev: rev,
          session_id: 'local-main',
          input: tokenFor(idx),
        });
        assert.equal(done.json.result.completed, true);
        assert.equal(done.json.result.score_delta, 10);
        rev = done.json.result.session_rev;
      }

      // 16th new LP hits the Option C hard daily auto-cap of 15 -> EarlyConsolidation.
      const ecNext = await sidecar.rpc('session.next', {
        request_id: randomUUID(),
        session_rev: rev,
        session_id: 'local-main',
      });
      assert.equal(ecNext.status, 200);
      assert.equal(ecNext.json.result.pacing.early_consolidation, true);
      assert.equal(ecNext.json.result.pacing.daily_new_cap_reached, true);
      assert.equal(ecNext.json.result.pacing.new_introduced_today, 15);
      assert.equal(ecNext.json.result.pacing.daily_new_cap, 15);
      assert.equal(ecNext.json.result.score, 150);
      rev = ecNext.json.result.session_rev;

      // /api/rpc must STILL reject admin.srs_inspector even when admin is enabled.
      const rpcBlocked = await sidecar.rpc('admin.srs_inspector', { session_id: 'local-main' });
      assert.equal(rpcBlocked.status, 400);
      assert.equal(rpcBlocked.json.error.code, -32601);

      // /api/admin/inspector returns 200 with all 5 sections populated.
      const inspRes = await fetch(`${sidecar.baseUrl}/api/admin/inspector`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ session_id: 'local-main' }),
      });
      assert.equal(inspRes.status, 200);
      const insp = await inspRes.json();
      assert.equal(insp.ok, true);
      assert.equal(insp.selection.reason, 'EarlyConsolidation');
      assert.equal(insp.selection.activity_channel, 'vocab_standalone');
      assert.equal(insp.daily_budget.new_introduced_today, 15);
      assert.equal(insp.daily_budget.new_cap, 15);
      assert.equal(insp.daily_budget.base_new_cap, 5);
      assert.equal(insp.daily_budget.auto_overflow_enabled, true);
      assert.equal(insp.counts.tracked_vocab, 15);
      assert.ok(insp.active_lp_fsrs && insp.active_lp_fsrs.track === 'vocab');
      assert.ok(typeof insp.active_lp_fsrs.stability === 'number');
      assert.ok(insp.recent_deals.length >= 10);
      assert.ok(insp.last_question && insp.last_question.activity_channel === 'vocab_standalone');
      assert.equal(insp.last_question.affected_lps.length, 1);

      // Give up on active EarlyConsolidation turn and boost daily new cap over /api/rpc.
      const gu = await sidecar.rpc('session.give_up', {
        request_id: randomUUID(),
        session_rev: rev,
        session_id: 'local-main',
      });
      assert.equal(gu.json.result.score_delta, 0);
      assert.equal(gu.json.result.score, 150);
      rev = gu.json.result.session_rev;

      const boost = await sidecar.rpc('profile.boost_daily_new', {
        request_id: randomUUID(),
        session_rev: rev,
        session_id: 'local-main',
        delta: 2,
      });
      assert.equal(boost.status, 200);
      assert.equal(boost.json.result.ok, true);
      assert.equal(boost.json.result.daily_new_boost_today, 2);
      assert.equal(boost.json.result.daily_new_cap, 17);
      assert.equal(boost.json.result.pacing.daily_new_cap_reached, false);
      rev = boost.json.result.session_rev;

      const unlocked = await sidecar.rpc('session.next', {
        request_id: randomUUID(),
        session_rev: rev,
        session_id: 'local-main',
      });
      assert.equal(unlocked.status, 200);
      assert.equal(unlocked.json.result.pacing.early_consolidation, false);
      assert.equal(unlocked.json.result.pacing.daily_new_cap, 17);
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0);
      assert.deepEqual(sidecar.kgChildPids(), []);
    }
  });

  test('KgRpcBridge FIFO serialization, per-head timeout, startup grace, and backpressure', async () => {
    const scratch = makeScratchDir('kg-hol-grace-');
    const stubBin = join(scratch, 'delay-kg.mjs');
    writeFileSync(
      stubBin,
      `#!${process.execPath}
import { createInterface } from 'node:readline';
const rl = createInterface({ input: process.stdin });
let chain = Promise.resolve();
let inFlightLines = 0;
let maxInFlightLines = 0;
let seq = 0;
rl.on('line', (line) => {
  if (!line.trim()) return;
  inFlightLines += 1;
  if (inFlightLines > maxInFlightLines) maxInFlightLines = inFlightLines;
  const req = JSON.parse(line);
  const delayMs = Number(req.params?.delayMs || 0);
  const tag = req.params?.tag ?? null;
  chain = chain.then(
    () =>
      new Promise((resolve) => {
        setTimeout(() => {
          inFlightLines -= 1;
          seq += 1;
          process.stdout.write(
            JSON.stringify({
              jsonrpc: '2.0',
              id: req.id,
              result: { seq, tag, delayMs, maxInFlightLines },
            }) + '\\n'
          );
          resolve();
        }, delayMs);
      })
  );
});
`
    );
    chmodSync(stubBin, 0o755);

    // 1. HoL serialization & per-head timeout: two 220ms calls (total 440ms > 350ms) both pass,
    //    while startupTimeoutMs gives generous headroom for child-process spawn under heavy host load.
    const dataDir1 = join(scratch, 'data1');
    const bridge1 = new KgRpcBridge({
      binaryPath: stubBin,
      dataDir: dataDir1,
      profileId: 'hol-user-1',
      timeoutMs: 350,
      startupTimeoutMs: 1_500,
      shutdownGraceMs: 100,
    });
    try {
      const [r1, r2] = await Promise.all([
        bridge1.call('session.next', { delayMs: 220, tag: 'first' }),
        bridge1.call('attempt.submit', { delayMs: 220, tag: 'second' }),
      ]);
      assert.equal(r1.result.tag, 'first');
      assert.equal(r1.result.seq, 1);
      assert.equal(r1.result.maxInFlightLines, 1);
      assert.equal(r2.result.tag, 'second');
      assert.equal(r2.result.seq, 2);
      assert.equal(r2.result.maxInFlightLines, 1);

      // 2. Real single-request timeout fires (550ms > 350ms), late stdout line is dropped,
      //    and queued second request (40ms) is not wedged.
      const pSlow = bridge1.call('session.next', { delayMs: 550, tag: 'slow' });
      const pFast = bridge1.call('attempt.submit', { delayMs: 40, tag: 'fast' });
      await assert.rejects(pSlow, /kg rpc timeout after 350ms for session\.next/);
      const fastRes = await pFast;
      assert.equal(fastRes.result.tag, 'fast');
      assert.equal(fastRes.result.seq, 4);

      // 3. MAX_PENDING_REQUESTS = 32 cap rejects the 33rd concurrent request cleanly.
      const batch = [];
      for (let i = 0; i < 32; i += 1) {
        batch.push(bridge1.call('profile.summary', { delayMs: 5, tag: `b${i}` }));
      }
      assert.equal(bridge1.status().pendingRequests, 32);
      await assert.rejects(
        bridge1.call('profile.summary', { delayMs: 5 }),
        /Too many in-flight JSON-RPC requests/
      );
      const batchResults = await Promise.all(batch);
      assert.equal(batchResults.length, 32);
      assert.equal(bridge1.status().pendingRequests, 0);
    } finally {
      await bridge1.close();
    }

    // 4. Startup grace allows initial slow RPC (400ms) beyond steady-state timeoutMs (250ms),
    //    then enforces steady-state timeoutMs (250ms) on subsequent RPCs.
    const dataDir2 = join(scratch, 'data2');
    const bridge2 = new KgRpcBridge({
      binaryPath: stubBin,
      dataDir: dataDir2,
      profileId: 'hol-user-2',
      timeoutMs: 250,
      startupTimeoutMs: 1_500,
      shutdownGraceMs: 100,
    });
    try {
      const initRes = await bridge2.call('session.resume', { delayMs: 400, tag: 'startup' });
      assert.equal(initRes.result.tag, 'startup');

      await assert.rejects(
        bridge2.call('session.next', { delayMs: 400, tag: 'steady-slow' }),
        /kg rpc timeout after 250ms for session\.next/
      );

      // Wait briefly for the child's 400ms sleep to finish, then confirm queue remains healthy.
      const recovered = await bridge2.call('profile.summary', { delayMs: 10, tag: 'after-timeout' });
      assert.equal(recovered.result.tag, 'after-timeout');
    } finally {
      await bridge2.close();
    }
  });

  test('resetStore() skips #shouldHealStore() backup/retry race while in-flight call sees prior stderr', async () => {
    const scratch = makeScratchDir('kg-reset-heal-race-');
    const dataDir = join(scratch, 'data');
    const dbPath = join(resolve(dataDir), 'learner.redb');
    const { mkdirSync } = await import('node:fs');
    mkdirSync(dataDir, { recursive: true });
    writeFileSync(dbPath, Buffer.from('corrupt-store-sentinel'));

    const stubBin = join(scratch, 'stderr-hang-kg.mjs');
    writeFileSync(
      stubBin,
      `#!${process.execPath}
import { createInterface } from 'node:readline';
const rl = createInterface({ input: process.stdin });
rl.on('line', (line) => {
  if (!line.trim()) return;
  const req = JSON.parse(line);
  if (req.params?.emitHealStderr) {
    process.stderr.write('failed to open state store\\n');
    process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { ok: true } }) + '\\n');
  }
  // Requests without emitHealStderr intentionally stay pending until resetStore() closes stdin.
});
`
    );
    chmodSync(stubBin, 0o755);

    const bridge = new KgRpcBridge({
      binaryPath: stubBin,
      dataDir,
      profileId: 'reset-heal-race-user',
      timeoutMs: 5_000,
      startupTimeoutMs: 5_000,
      shutdownGraceMs: 50,
    });

    try {
      const prime = await bridge.call('profile.summary', { emitHealStderr: true });
      assert.equal(prime.result.ok, true);
      assert.equal(bridge.status().spawnCount, 1);

      const inFlight = bridge.call('session.next', {});
      await Promise.resolve();
      assert.equal(bridge.status().pendingRequests, 1);

      await Promise.all([
        assert.rejects(inFlight, /kg rpc bridge restarting/),
        bridge.resetStore(),
      ]);

      assert.equal(existsSync(dbPath), false);
      assert.equal(existsSync(`${dbPath}.bak`), false);
      assert.equal(bridge.status().spawnCount, 1);

      const postReset = await bridge.call('profile.summary', { emitHealStderr: true });
      assert.equal(postReset.result.ok, true);
      assert.equal(bridge.status().spawnCount, 2);
    } finally {
      await bridge.close();
      assert.deepEqual(findDirectChildPids(process.pid, dbPath), []);
    }
  });

  test('resetStore() archives learner.redb into <dataDir>/archive/learner-*.redb without overwriting and restarts at rev 0', async () => {
    const scratch = makeScratchDir('kg-reset-archive-');
    const dataDir = join(scratch, 'data');
    const dbPath = join(resolve(dataDir), 'learner.redb');
    const archiveDir = join(resolve(dataDir), 'archive');

    const bridge = new KgRpcBridge({
      binaryPath: KG_BIN,
      dataDir,
      profileId: 'archive-user',
    });

    try {
      const next1 = await bridge.call('session.next', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: 'local-main',
      });
      assert.equal(next1.result.session_rev, 1);
      assert.equal(existsSync(dbPath), true);
      const firstBytes = readFileSync(dbPath);
      assert.ok(firstBytes.length > 0, 'learner.redb must be non-empty before reset');

      await bridge.resetStore();
      assert.equal(existsSync(dbPath), false, 'active learner.redb must be moved out on reset');
      assert.equal(existsSync(archiveDir), true, 'archive directory must be created');

      const archivesAfterFirst = readdirSync(archiveDir).filter((name) =>
        /^learner-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z(?:-\d{3}(?:-\d+)?)?\.redb$/.test(name)
      );
      assert.equal(archivesAfterFirst.length, 1);
      const firstArchivePath = join(archiveDir, archivesAfterFirst[0]);
      const firstArchiveStat = statSync(firstArchivePath);
      assert.ok(firstArchiveStat.isFile() && firstArchiveStat.size > 0);
      const firstArchiveBytes = readFileSync(firstArchivePath);
      assert.equal(firstArchiveBytes.length, firstArchiveStat.size);

      // Restart cleanly at rev 0, make a new event, and reset again in the same second without overwrite.
      const resumed = await bridge.call('session.resume', { session_id: 'local-main' });
      assert.equal(resumed.result.session_rev, 0);
      const next2 = await bridge.call('session.next', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: 'local-main',
      });
      assert.equal(next2.result.session_rev, 1);

      await bridge.resetStore();
      const archivesAfterSecond = readdirSync(archiveDir).filter((name) =>
        /^learner-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z(?:-\d{3}(?:-\d+)?)?\.redb$/.test(name)
      );
      assert.equal(
        archivesAfterSecond.length,
        2,
        'consecutive resets must preserve both archive files without overwriting'
      );
      for (const name of archivesAfterSecond) {
        assert.ok(statSync(join(archiveDir, name)).size > 0);
      }

      const resumedAfterSecond = await bridge.call('session.resume', { session_id: 'local-main' });
      assert.equal(resumedAfterSecond.result.session_rev, 0);
    } finally {
      await bridge.close();
      assert.deepEqual(findDirectChildPids(process.pid, dbPath), []);
    }
  });

  test('D19 SC-05 & dual-mode: GET /kg-wasm-bridge.wasm byte identity, strict_server zero-leak canary, and wasm_batch prefetch -> WASM grade -> flush -> SIGKILL idempotency', async () => {
    const scratch = makeScratchDir('kg-d19-dual-');
    const dataDir = join(scratch, 'data');
    const packPath = join(scratch, 'd19-dual-pack.json');

    const basePack = syntheticCanaryPack();
    const extraItems = [1, 2, 3, 4].map((idx) => {
      const tok = ['あいう', 'かきく', 'さしす', 'たちつ'][idx - 1];
      const pid = `CANARY_D19_ITEM_0${idx}`;
      const lp = `lp:CANARY_D19_0${idx}`;
      return {
        id: pid,
        target_lp: lp,
        explanation: `CANARY_D19_EXP_0${idx}`,
        example: `CANARY_D19_EX_0${idx}`,
        prompt: `PROMPT_D19_0${idx}`,
        support: [],
        hint: `CANARY_D19_HINT_0${idx}`,
        answer: `${tok}。`,
        lattice: {
          lattice_id: `sym:CANARY_D19_LAT_0${idx}`,
          is_symbolic_fixture: true,
          register_policy: { kind: 'any' },
          terminal_punctuation: '。',
          slots: [
            {
              id: `CANARY_D19_SLOT_${idx}`,
              display_order: 0,
              optional: false,
              placeholder: '',
              requires_bound_host: true,
              realizations: [
                {
                  id: `CANARY_D19_REAL_${idx}`,
                  accepted_surfaces: [tok],
                  canonical_display: tok,
                  probed_lps: [lp],
                },
              ],
            },
          ],
          ordering: [],
          lp_bindings: [],
        },
      };
    });
    const d19Pack = {
      ...basePack,
      items: extraItems,
      vocab_items: [
        {
          vocab_item_id: 'vocab:d19_canary',
          lp_id: 'lp:CANARY_D19_VOCAB',
          lp_kind: 'lexeme_sense',
          fixture_kind: 'production',
          rubric_points_eligible: false,
          band: 'N5',
          quiz_kind: 'meaning_to_surface',
          prompt_token: 'D19_VOCAB_PROMPT',
          required_register: null,
          accepted_surfaces: ['水', 'みず'],
          canonical_display: '水',
          canonical_reading: 'みず',
          accepted_readings: ['みず'],
          hint_cues: ['CANARY_D19_VOCAB_HINT'],
          confusables: [
            {
              sibling_lp_id: 'lp:CANARY_D19_VOCAB_CONF',
              relation: 'near_miss',
              accepted_surfaces: ['お茶', 'おちゃ'],
            },
          ],
          is_holdout: false,
          is_root: true,
        },
      ],
    };
    writeFileSync(packPath, JSON.stringify(d19Pack), 'utf-8');

    const secretToken = `d19-dual-${randomUUID()}`;
    const sidecar = await spawnSidecar({
      token: secretToken,
      dataDir,
      profileId: 'd19-dual-learner',
      packPath,
    });

    try {
      // 1. SC-05 byte identity of GET /kg-wasm-bridge.wasm against web/ and sidecar/.
      const webWasm = readFileSync(WEB_KG_WASM);
      const sidecarWasm = readFileSync(SIDECAR_KG_WASM);
      assert.equal(Buffer.compare(webWasm, sidecarWasm), 0);

      const wasmRes = await fetch(`${sidecar.baseUrl}/kg-wasm-bridge.wasm`);
      assert.equal(wasmRes.status, 200);
      assert.match(wasmRes.headers.get('content-type') || '', /^application\/wasm\b/i);
      const servedWasm = Buffer.from(await wasmRes.arrayBuffer());
      assert.equal(Buffer.compare(servedWasm, webWasm), 0);

      // Instantiate served WASM with minimal WASI preview1 shim in Node v24.
      const compiledWasm = await WebAssembly.compile(servedWasm);
      const encoder = new TextEncoder();
      const decoder = new TextDecoder('utf-8', { fatal: true });
      const callWasm = (op, payload) => {
        const reqBytes = encoder.encode(JSON.stringify({ ...payload, wasm_abi: 'v1', op }));
        let offset = 0;
        const stdout = [];
        const stderr = [];
        let memory = null;
        class Exit extends Error {
          constructor(code) {
            super(`exit ${code}`);
            this.code = code >>> 0;
          }
        }
        const wasi = {
          fd_read(fd, iovsPtr, iovsLen, nreadPtr) {
            if (fd !== 0) return 8;
            const dv = new DataView(memory.buffer);
            const u8 = new Uint8Array(memory.buffer);
            let total = 0;
            for (let i = 0; i < iovsLen; i += 1) {
              const ptr = dv.getUint32((iovsPtr >>> 0) + i * 8, true);
              const len = dv.getUint32((iovsPtr >>> 0) + i * 8 + 4, true);
              const n = Math.min(len, reqBytes.length - offset);
              if (n > 0) {
                u8.set(reqBytes.subarray(offset, offset + n), ptr);
                offset += n;
                total += n;
              }
              if (n < len) break;
            }
            dv.setUint32(nreadPtr >>> 0, total, true);
            return 0;
          },
          fd_write(fd, iovsPtr, iovsLen, nwrittenPtr) {
            if (fd !== 1 && fd !== 2) return 8;
            const dv = new DataView(memory.buffer);
            const u8 = new Uint8Array(memory.buffer);
            const target = fd === 1 ? stdout : stderr;
            let total = 0;
            for (let i = 0; i < iovsLen; i += 1) {
              const ptr = dv.getUint32((iovsPtr >>> 0) + i * 8, true);
              const len = dv.getUint32((iovsPtr >>> 0) + i * 8 + 4, true);
              if (len > 0) {
                target.push(u8.slice(ptr, ptr + len));
                total += len;
              }
            }
            dv.setUint32(nwrittenPtr >>> 0, total, true);
            return 0;
          },
          fd_fdstat_get(fd, bufPtr) {
            if (fd < 0 || fd > 2) return 8;
            const u8 = new Uint8Array(memory.buffer);
            u8.fill(0, bufPtr >>> 0, (bufPtr >>> 0) + 24);
            u8[bufPtr >>> 0] = 2;
            return 0;
          },
          environ_sizes_get(c, s) {
            const dv = new DataView(memory.buffer);
            dv.setUint32(c >>> 0, 0, true);
            dv.setUint32(s >>> 0, 0, true);
            return 0;
          },
          environ_get() { return 0; },
          args_sizes_get(c, s) {
            const dv = new DataView(memory.buffer);
            dv.setUint32(c >>> 0, 0, true);
            dv.setUint32(s >>> 0, 0, true);
            return 0;
          },
          args_get() { return 0; },
          proc_exit(code) { throw new Exit(code); },
          fd_prestat_get() { return 8; },
          fd_prestat_dir_name() { return 8; },
          fd_close() { return 8; },
          fd_seek() { return 8; },
          fd_fdstat_set_flags() { return 8; },
          path_open() { return 8; },
          clock_time_get(_id, _p, outPtr) {
            new DataView(memory.buffer).setBigUint64(outPtr >>> 0, 0n, true);
            return 0;
          },
          random_get(bufPtr, bufLen) {
            new Uint8Array(memory.buffer).subarray(bufPtr >>> 0, (bufPtr >>> 0) + (bufLen >>> 0)).fill(0);
            return 0;
          },
          sched_yield() { return 0; },
        };
        const inst = new WebAssembly.Instance(compiledWasm, { wasi_snapshot_preview1: wasi });
        memory = inst.exports.memory;
        let code = 0;
        try {
          inst.exports._start();
        } catch (err) {
          if (err instanceof Exit) code = err.code;
          else throw err;
        }
        assert.equal(code, 0, `wasm stderr: ${Buffer.concat(stderr).toString('utf8')}`);
        return JSON.parse(decoder.decode(Buffer.concat(stdout)));
      };

      // 2. strict_server path: session.resume without capabilities forces strict_server & zero pre-close leaks.
      const strictSession = 'd19-strict-s1';
      const strictResume = await sidecar.rpc('session.resume', { session_id: strictSession });
      assert.equal(strictResume.status, 200);
      assert.equal(strictResume.json.result.client_grading, 'strict_server');

      const strictNext = await sidecar.rpc('session.next', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: strictSession,
      });
      assert.equal(strictNext.status, 200);
      assertPreCloseClean(
        strictNext.json.result,
        ['CANARY_D19_ITEM_01', 'lp:CANARY_D19_01', 'CANARY_D19_HINT_01', 'sym:CANARY_D19_LAT_01', 'あいう'],
        'strict_server session.next'
      );

      // 3. wasm_batch path: negotiate wasm_batch -> prefetch_batch -> local WASM grade -> flush -> SIGKILL -> idempotent replay!
      const wasmSession = 'd19-wasm-s1';
      const wasmResume = await sidecar.rpc('session.resume', {
        session_id: wasmSession,
        client_capabilities: {
          client_grading: 'wasm_batch',
          wasm_abi: 'v1',
          max_batch_size: 5,
        },
      });
      assert.equal(wasmResume.status, 200);
      assert.equal(wasmResume.json.result.client_grading, 'wasm_batch');
      assert.equal(wasmResume.json.result.wasm_abi, 'v1');
      assert.equal(wasmResume.json.result.batch_capable, true);

      const prefetch = await sidecar.rpc('session.prefetch_batch', {
        request_id: randomUUID(),
        session_rev: wasmResume.json.result.session_rev,
        session_id: wasmSession,
        count: 3,
      });
      assert.equal(prefetch.status, 200);
      const batchId = prefetch.json.result.batch_id;
      const cards = prefetch.json.result.cards;
      assert.equal(cards.length, 3);
      let rev = prefetch.json.result.session_rev;

      // Grade cards[0] and cards[1] locally with real WASM bridge (0 server RPCs!).
      const answerForCard = (card) => {
        const idx = Number(card.prompt_id.slice(-1));
        return ['あいう', 'かきく', 'さしす', 'たちつ'][idx - 1];
      };
      for (const idx of [0, 1]) {
        const card = cards[idx];
        const graded = callWasm('grade_card', {
          lattice: card.lattice,
          slot_host_partials: card.slot_host_partials || [],
          sentence_alternatives: card.sentence_alternatives || [],
          near_miss_hints: card.near_miss_hints || {},
          deal_mode: card.deal_mode || 'practice',
          srs_update_eligible: card.srs_update_eligible !== false,
          history: [],
          action: { kind: 'submit', input: answerForCard(card) },
        });
        assert.equal(graded.ok, true);
        assert.equal(graded.completed, true);
        assert.equal(graded.feedback_code, 'ATTEMPT_COMPLETED');
      }

      // Exercise WASM vocab grading codes VOCAB_CONFUSABLE_NEAR_MISS and VOCAB_ASSISTED_COMPLETE.
      const vocabSpec = {
        quiz_kind: 'meaning_to_surface',
        accepted_surfaces: ['水', 'みず'],
        accepted_readings: ['みず'],
        confusables: [{ sibling_lp_id: 'lp:CANARY_D19_VOCAB_CONF', accepted_surfaces: ['お茶', 'おちゃ'] }],
      };
      const vocabConf = callWasm('grade_vocab', {
        vocab_spec: vocabSpec,
        raw_input: 'おちゃ',
        had_error: false,
        hints_used: 0,
      });
      assert.equal(vocabConf.feedback_code, 'VOCAB_CONFUSABLE_NEAR_MISS');
      const vocabAssisted = callWasm('grade_vocab', {
        vocab_spec: vocabSpec,
        raw_input: 'mizu',
        had_error: true,
        hints_used: 0,
      });
      assert.equal(vocabAssisted.feedback_code, 'VOCAB_ASSISTED_COMPLETE');
      assert.equal(vocabAssisted.completed, true);

      // Flush [a0, a1] in one transaction.
      const a0 = {
        action_request_id: randomUUID(),
        batch_id: batchId,
        card_idx: 0,
        prompt_id: cards[0].prompt_id,
        method: 'attempt.submit',
        input: answerForCard(cards[0]),
      };
      const a1 = {
        action_request_id: randomUUID(),
        batch_id: batchId,
        card_idx: 1,
        prompt_id: cards[1].prompt_id,
        method: 'attempt.submit',
        input: answerForCard(cards[1]),
      };
      const a2 = {
        action_request_id: randomUUID(),
        batch_id: batchId,
        card_idx: 2,
        prompt_id: cards[2].prompt_id,
        method: 'attempt.submit',
        input: answerForCard(cards[2]),
      };

      const flush1 = await sidecar.rpc('session.flush_batch', {
        request_id: randomUUID(),
        session_rev: rev,
        session_id: wasmSession,
        actions: [a0, a1],
      });
      assert.equal(flush1.status, 200);
      assert.equal(flush1.json.result.session_rev, rev + 1);
      const scoreAfter2 = flush1.json.result.score;
      assert.ok(scoreAfter2 > 0);
      rev = flush1.json.result.session_rev;

      // SIGKILL live kg rpc child mid-session (simulating crash before client ack/persist).
      const pids = sidecar.kgChildPids();
      assert.equal(pids.length, 1);
      process.kill(pids[0], 'SIGKILL');

      // Reconnect via session.resume; verify recent_action_request_ids includes a0 & a1.
      let postKillResume = await sidecar.rpc('session.resume', {
        session_id: wasmSession,
        client_capabilities: {
          client_grading: 'wasm_batch',
          wasm_abi: 'v1',
          max_batch_size: 5,
        },
      });
      if (postKillResume.status === 502) {
        postKillResume = await sidecar.rpc('session.resume', {
          session_id: wasmSession,
          client_capabilities: {
            client_grading: 'wasm_batch',
            wasm_abi: 'v1',
            max_batch_size: 5,
          },
        });
      }
      assert.equal(postKillResume.status, 200);
      assert.equal(postKillResume.json.result.session_rev, rev);
      assert.deepEqual(postKillResume.json.result.recent_action_request_ids, [
        a0.action_request_id,
        a1.action_request_id,
      ]);

      // Replay full outbox [a0, a1, a2] with a new outer request_id -> 0 double credit for a0/a1!
      const flush2 = await sidecar.rpc('session.flush_batch', {
        request_id: randomUUID(),
        session_rev: rev,
        session_id: wasmSession,
        actions: [a0, a1, a2],
      });
      assert.equal(flush2.status, 200);
      const res2 = flush2.json.result.action_results;
      assert.equal(res2[0].skipped_duplicate, true);
      assert.equal(res2[0].status, 'already_committed');
      assert.equal(res2[1].skipped_duplicate, true);
      assert.equal(res2[1].status, 'already_committed');
      assert.equal(res2[2].skipped_duplicate, false);
      assert.equal(res2[2].completed, true);
      assert.equal(flush2.json.result.score, scoreAfter2 + res2[2].score_delta);

      const summary = await sidecar.rpc('profile.summary', {});
      assert.equal(summary.status, 200);
      assert.equal(summary.json.result.total_prompts_completed, 3);
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0);
      assert.deepEqual(sidecar.kgChildPids(), []);
    }
  });

  function createMockKgPlayHarness() {
    const src = readFileSync(WEB_KG_PLAY_JS, 'utf8')
      .replace(/^export /gm, '')
      .concat('\n;({ KgPlay, BatchOutboxController });');

    const registered = new Map();
    const matchesSelector = (node, sel) => {
      if (!node || !node.tagName) return false;
      if (sel.startsWith('.')) {
        return Boolean(node.className && node.className.split(/\s+/).includes(sel.slice(1)));
      }
      if (sel.startsWith('#')) {
        return node.id === sel.slice(1) || node.attrs?.get('id') === sel.slice(1);
      }
      return node.tagName === sel.toUpperCase();
    };
    class MockEl {
      constructor(tag) {
        this.tagName = String(tag).toUpperCase();
        this.children = [];
        this.attrs = new Map();
        this.listeners = new Map();
        this.dataset = {};
        this.hidden = false;
        this.disabled = false;
        this.value = '';
        this._text = '';
        this.className = '';
        this.id = '';
        this.tabIndex = 0;
        this.max = 0;
        this.isConnected = false;
        this.shadowRoot = null;
        this.classList = {
          toggle: () => {},
          add: () => {},
          remove: () => {},
          contains: () => false,
        };
      }
      get textContent() {
        return this.children.length > 0
          ? this.children.map((c) => c.textContent ?? '').join('')
          : this._text;
      }
      set textContent(v) {
        this._text = String(v ?? '');
        this.children = [];
      }
      attachShadow() {
        this.shadowRoot = new MockEl('#shadow');
        return this.shadowRoot;
      }
      setAttribute(k, v) {
        this.attrs.set(k, String(v));
      }
      getAttribute(k) {
        return this.attrs.has(k) ? this.attrs.get(k) : null;
      }
      removeAttribute(k) {
        this.attrs.delete(k);
      }
      toggleAttribute(k, force) {
        if (force === undefined) {
          if (this.attrs.has(k)) this.attrs.delete(k);
          else this.attrs.set(k, '');
        } else if (force) {
          this.attrs.set(k, '');
        } else {
          this.attrs.delete(k);
        }
      }
      addEventListener(type, fn) {
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(fn);
      }
      removeEventListener() {}
      dispatchEvent() {
        return true;
      }
      append(...kids) {
        for (const k of kids) {
          if (typeof k === 'string') {
            this.children.push({ textContent: k });
          } else if (k) {
            if (k.parentNode && k.parentNode !== this) k.remove?.();
            k.parentNode = this;
            this.children.push(k);
          }
        }
      }
      insertBefore(node, ref) {
        if (node.parentNode) {
          const prev = node.parentNode.children;
          const oldIdx = prev.indexOf(node);
          if (oldIdx !== -1) prev.splice(oldIdx, 1);
        }
        node.parentNode = this;
        if (!ref) {
          this.children.push(node);
          return node;
        }
        const idx = this.children.indexOf(ref);
        if (idx === -1) this.children.push(node);
        else this.children.splice(idx, 0, node);
        return node;
      }
      remove() {
        if (!this.parentNode) return;
        const idx = this.parentNode.children.indexOf(this);
        if (idx !== -1) this.parentNode.children.splice(idx, 1);
        this.parentNode = null;
      }
      replaceChildren(...kids) {
        this._text = '';
        for (const c of this.children) {
          if (c && typeof c === 'object') c.parentNode = null;
        }
        this.children = [];
        this.append(...kids);
      }
      focus() {}
      matches() {
        return false;
      }
      contains() {
        return false;
      }
      getBoundingClientRect() {
        return { top: 0, left: 0, right: 100, bottom: 20, width: 100, height: 20 };
      }
      querySelector(sel) {
        const find = (node) => {
          for (const ch of node.children || []) {
            if (matchesSelector(ch, sel)) return ch;
            const nested = find(ch);
            if (nested) return nested;
          }
          return null;
        };
        return find(this);
      }
      querySelectorAll(sel) {
        const out = [];
        const walk = (node) => {
          for (const ch of node.children || []) {
            if (matchesSelector(ch, sel)) out.push(ch);
            walk(ch);
          }
        };
        walk(this);
        return out;
      }
      getContext() {
        return {
          set fillStyle(_) {},
          get fillStyle() {
            return '#ffffff';
          },
          fillRect() {},
          getImageData() {
            return { data: [255, 255, 255, 255] };
          },
        };
      }
    }

    const docEl = new MockEl('html');
    const mockDoc = {
      documentElement: docEl,
      body: new MockEl('body'),
      activeElement: null,
      createElement: (tag) => new MockEl(tag),
      createTextNode: (t) => ({ textContent: String(t) }),
      addEventListener: () => {},
      removeEventListener: () => {},
      querySelectorAll: () => [],
    };
    const sandbox = {
      HTMLElement: MockEl,
      CSSStyleSheet: class {
        replaceSync() {}
      },
      MutationObserver: class {
        observe() {}
        disconnect() {}
        takeRecords() {
          return [];
        }
      },
      CustomEvent: class {
        constructor(type, init) {
          this.type = type;
          this.detail = init?.detail;
        }
      },
      customElements: {
        get: (n) => registered.get(n),
        define: (n, c) => registered.set(n, c),
      },
      document: mockDoc,
      window: {
        addEventListener: () => {},
        removeEventListener: () => {},
        innerHeight: 800,
      },
      getComputedStyle: () => ({
        getPropertyValue: () => '',
        color: '#000000',
        backgroundColor: '#ffffff',
      }),
      crypto,
      setTimeout,
      clearTimeout,
      console,
      Object,
      Array,
      Map,
      Set,
      Promise,
      JSON,
      Number,
      String,
      Boolean,
      Error,
      TypeError,
      Math,
      RegExp,
      Intl,
    };
    const { KgPlay, BatchOutboxController } = vm.runInNewContext(src, sandbox);
    const waitTicks = async (ms = 20) => new Promise((r) => setTimeout(r, ms));
    const submitText = async (kg, text) => {
      const inputEl = kg.shadowRoot.querySelector('input');
      inputEl.value = text;
      for (const fn of inputEl.listeners.get('input') || []) fn({ target: inputEl });
      for (const fn of inputEl.listeners.get('keydown') || []) {
        fn({ key: 'Enter', isComposing: false, preventDefault() {} });
      }
      await waitTicks(20);
    };
    return { KgPlay, BatchOutboxController, waitTicks, submitText };
  }

  test('Bug #1 & Bug #2: KgPlay awaits #prefetchPromise, keeps client_capabilities on conflict, and retries #scheduleFlush after #activeFlushPromise clears', async () => {
    const { KgPlay, waitTicks } = createMockKgPlayHarness();

    const makeCard = (idx, pid) => ({
      card_idx: idx,
      prompt_id: pid,
      activity_channel: 'sentence_production',
      deal_mode: 'practice',
      srs_update_eligible: true,
      prompt: `Prompt ${pid}`,
      support: [],
      hints: [],
      lattice: { lattice_id: `lat:${pid}` },
      slot_host_partials: [],
      sentence_alternatives: [],
      slot_ruby: {},
      near_miss_hints: {},
      accepted_answer: 'あいう。',
      answer_ruby: [{ text: 'あいう。' }],
      answer_glosses: [],
      vocab_spec: null,
    });

    // Part A (Bug #1): No duplicate concurrent session.prefetch_batch when finishing card N-1
    // while card N-2's background #prefetchNextBatch is still in flight.
    const kg1 = new KgPlay();
    let kg2 = null;
    try {
    kg1.isConnected = true;
    kg1.wasmBridge = {
      abi: 'v1',
      inputApply: ({ raw }) => ({ ok: true, typed: raw }),
      gradeCard: ({ action }) => ({
        ok: true,
        accepted: action.input === 'あいう',
        completed: action.input === 'あいう',
        given_up: false,
        feedback_code: action.input === 'あいう' ? 'ATTEMPT_COMPLETED' : 'ATTEMPT_NO_MATCH',
        placed_fragments: action.input === 'あいう' ? ['あいう'] : [],
        collapsed_partial: action.input === 'あいう' ? 'あいう' : '___',
        completed_sentence: action.input === 'あいう' ? 'あいう。' : null,
        more_needed: action.input !== 'あいう',
        ready_to_submit: false,
        score_delta: 10,
        evidence_summary: [],
      }),
      gradeVocab: () => ({ ok: true }),
      diffAttempts: () => ({ ok: true, diffs: [] }),
    };

    let releasePrefetch2;
    const prefetch2Gate = new Promise((res) => {
      releasePrefetch2 = res;
    });
    const rpcLog = [];
    let prefetchCount = 0;
    let rev = 0;
    kg1.transport = async (req) => {
      rpcLog.push(req);
      if (req.method === 'session.resume') {
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev,
            client_grading: 'wasm_batch',
            wasm_abi: 'v1',
            batch_capable: true,
            score: 0,
            active_prompt: null,
            recent_action_request_ids: [],
          },
        };
      }
      if (req.method === 'session.prefetch_batch') {
        prefetchCount += 1;
        if (prefetchCount === 1) {
          rev += 1;
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: rev,
              batch_id: 'batch_0001',
              cards: [makeCard(0, 'p0'), makeCard(1, 'p1')],
            },
          };
        }
        await prefetch2Gate;
        rev += 1;
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev,
            batch_id: 'batch_0002',
            cards: [makeCard(0, 'p2'), makeCard(1, 'p3')],
          },
        };
      }
      if (req.method === 'session.flush_batch') {
        rev += 1;
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev,
            score: 20,
            action_results: req.params.actions.map((a) => ({
              action_request_id: a.action_request_id,
              skipped_duplicate: false,
              accepted: true,
              completed: true,
            })),
          },
        };
      }
      throw new Error(`unexpected RPC ${req.method}`);
    };

    const waitTicks = async (ms = 20) => new Promise((r) => setTimeout(r, ms));
    await waitTicks(40);
    const inputEl = kg1.shadowRoot.querySelector('input');
    const submitAnswer = async () => {
      inputEl.value = 'あいう';
      for (const fn of inputEl.listeners.get('input') || []) fn({ target: inputEl });
      for (const fn of inputEl.listeners.get('keydown') || []) {
        fn({ key: 'Enter', isComposing: false, preventDefault() {} });
      }
      await waitTicks(20);
    };

    // Complete card 0 -> opens card 1 (remaining=1) -> starts background prefetch_batch #2 (held on gate).
    await submitAnswer();
    await waitTicks(800);
    assert.equal(prefetchCount, 2, 'background prefetch #2 must be in flight');

    // Complete card 1 while prefetch_batch #2 is still in flight, then advance past card 1.
    await submitAnswer();
    await waitTicks(750);
    assert.equal(
      prefetchCount,
      2,
      'Bug #1: #handleNext must await #prefetchPromise instead of issuing duplicate prefetch_batch'
    );
    releasePrefetch2();
    await waitTicks(40);
    assert.equal(prefetchCount, 2, 'still only 2 total prefetch_batch calls');

    // Part A2 (Bug #1): -32001 conflict recovery in #handleRpcError preserves client_capabilities.
    let failConflictOnce = true;
    kg1.transport = async (req) => {
      rpcLog.push(req);
      if (req.method === 'session.resume') {
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev,
            client_grading: 'wasm_batch',
            wasm_abi: 'v1',
            batch_capable: true,
            score: 20,
            active_prompt: null,
            recent_action_request_ids: [],
          },
        };
      }
      if (req.method === 'session.prefetch_batch') {
        if (failConflictOnce) {
          failConflictOnce = false;
          return {
            jsonrpc: '2.0',
            id: req.id,
            error: { code: -32001, message: 'conflict' },
          };
        }
        rev += 1;
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev,
            batch_id: 'batch_0003',
            cards: [makeCard(0, 'p4')],
          },
        };
      }
      if (req.method === 'session.flush_batch') {
        rev += 1;
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev,
            score: 30,
            action_results: req.params.actions.map((a) => ({
              action_request_id: a.action_request_id,
              skipped_duplicate: false,
              accepted: true,
              completed: true,
            })),
          },
        };
      }
      throw new Error(`unexpected RPC ${req.method}`);
    };
    await waitTicks(40);
    // Complete p2 and p3 to trigger a new session.prefetch_batch that hits -32001.
    await submitAnswer();
    await waitTicks(800);
    const conflictResumes = rpcLog.filter(
      (r) =>
        r.method === 'session.resume' &&
        r.params?.client_capabilities?.client_grading === 'wasm_batch'
    );
    assert.ok(conflictResumes.length >= 2, 'conflict recovery must send wasm_batch client_capabilities');
    assert.equal(kg1.gradingMode, 'wasm_batch');

    // Part B (Bug #2): Offline flush error schedules exponential backoff AFTER #activeFlushPromise clears
    // and auto-drains from data-sync="offline" to "synced" once transport recovers.
    kg2 = new KgPlay();
    kg2.isConnected = true;
    kg2.wasmBridge = kg1.wasmBridge;
    let flushShouldFail = true;
    let rev2 = 0;
    kg2.transport = async (req) => {
      if (req.method === 'session.resume') {
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev2,
            client_grading: 'wasm_batch',
            wasm_abi: 'v1',
            batch_capable: true,
            score: 0,
            active_prompt: null,
            recent_action_request_ids: [],
          },
        };
      }
      if (req.method === 'session.prefetch_batch') {
        rev2 += 1;
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev2,
            batch_id: 'batch_b1',
            cards: [makeCard(0, 'pb0'), makeCard(1, 'pb1')],
          },
        };
      }
      if (req.method === 'session.flush_batch') {
        if (flushShouldFail) {
          throw new Error('502 Bad Gateway');
        }
        rev2 += 1;
        return {
          jsonrpc: '2.0',
          id: req.id,
          result: {
            session_rev: rev2,
            score: 10,
            action_results: req.params.actions.map((a) => ({
              action_request_id: a.action_request_id,
              skipped_duplicate: false,
              accepted: true,
              completed: true,
            })),
          },
        };
      }
      throw new Error(`unexpected RPC ${req.method}`);
    };
    await waitTicks(40);
    const in2 = kg2.shadowRoot.querySelector('input');
    in2.value = 'あいう';
    for (const fn of in2.listeners.get('input') || []) fn({ target: in2 });
    for (const fn of in2.listeners.get('keydown') || []) {
      fn({ key: 'Enter', isComposing: false, preventDefault() {} });
    }
    await waitTicks(50);
    const syncEl = kg2.shadowRoot.querySelector('.sync-status');
    const syncSr = syncEl.querySelector('.sr');
    assert.equal(syncEl.dataset.sync, 'offline', 'failed flush must enter offline sync state');
    assert.equal(
      syncSr.textContent,
      'Your answers are kept here while this page stays open. They will be saved when the connection returns.'
    );

    // Recover transport without reload/interaction; the scheduled 500ms backoff retry must flush it!
    flushShouldFail = false;
    await waitTicks(750);
    assert.equal(
      syncEl.dataset.sync,
      'synced',
      'Bug #2: backoff retry timer must auto-drain outbox back to synced'
    );
    assert.equal(
      syncSr.textContent,
      'Your answers are saved.',
      'Bug #5: reconnect drain must preserve "Your answers are saved." on syncSr'
    );
    } finally {
      kg1?.disconnectedCallback?.();
      kg2?.disconnectedCallback?.();
    }
  });

  test('#301 NB-3: KgPlay keeps partway item active on profile.boost_daily_new without calling session.next', async () => {
    const { KgPlay, waitTicks, submitText } = createMockKgPlayHarness();
    const kg = new KgPlay();
    try {
      kg.isConnected = true;
      const rpcLog = [];
      let rev = 0;
      kg.transport = async (req) => {
        rpcLog.push(req);
        if (req.method === 'session.resume') {
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: rev,
              client_grading: 'strict_server',
              score: 100,
              pacing: {
                early_consolidation: true,
                daily_new_cap_reached: true,
                new_introduced_today: 15,
                daily_new_cap: 15,
                placement_active: false,
              },
              active_prompt: {
                prompt_id: 'p_partway',
                prompt: 'My friend calls.',
                mode: 'practice',
                deal_mode: 'practice',
                placed_fragments: [],
              },
            },
          };
        }
        if (req.method === 'attempt.submit') {
          rev += 1;
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: rev,
              accepted: true,
              completed: false,
              feedback_code: 'SLOT_FILLED',
              placed_fragments: ['ともだちは'],
              collapsed_partial: 'ともだちは___',
              more_needed: true,
              ready_to_submit: false,
            },
          };
        }
        if (req.method === 'profile.boost_daily_new') {
          rev += 1;
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              ok: true,
              session_rev: rev,
              daily_new_boost_today: 5,
              daily_new_cap: 20,
              pacing: {
                early_consolidation: false,
                daily_new_cap_reached: false,
                new_introduced_today: 15,
                daily_new_cap: 20,
                placement_active: false,
              },
            },
          };
        }
        throw new Error(`unexpected RPC ${req.method}`);
      };

      await waitTicks(40);
      const boostBtn = kg.shadowRoot.querySelector('.pacing').querySelector('button');
      const fbEl = kg.shadowRoot.querySelector('.fb');
      const promptEl = kg.shadowRoot.querySelector('#prompt');
      const entryEl = kg.shadowRoot.querySelector('.entry');
      const sofarEl = kg.shadowRoot.querySelector('.sofar');

      assert.equal(kg.shadowRoot.querySelector('.pacing').hidden, false);
      await submitText(kg, 'ともだちは');
      assert.equal(sofarEl.textContent, 'ともだちは___');
      assert.equal(fbEl.textContent, 'Placed.');

      for (const fn of boostBtn.listeners.get('click') || []) fn();
      await waitTicks(40);

      assert.deepEqual(
        rpcLog.map((r) => r.method),
        ['session.resume', 'attempt.submit', 'profile.boost_daily_new']
      );
      assert.equal(promptEl.textContent, 'My friend calls.');
      assert.equal(entryEl.hidden, false);
      assert.equal(sofarEl.textContent, 'ともだちは___');
      assert.equal(fbEl.textContent, '5 more new items are ready. They start after this one.');
    } finally {
      kg.disconnectedCallback?.();
    }
  });

  test('#337 Part 3: KgPlay renders near_miss_hint_ruby in n.fb for strict_server and wasm_batch and falls back to textContent when absent', async () => {
    const { KgPlay, waitTicks, submitText } = createMockKgPlayHarness();
    const hintText = 'Use 友達 for friend.';
    const hintRuby = [
      { text: 'Use ' },
      { text: '友達', reading: 'ともだち' },
      { text: ' for friend.' },
    ];

    const kgStrict = new KgPlay();
    const kgBatch = new KgPlay();
    try {
      // Part A: strict_server direct RPC result.near_miss_hint_ruby + missing/mismatched fallback.
      kgStrict.isConnected = true;
      let strictStep = 0;
      let strictRev = 0;
      kgStrict.transport = async (req) => {
        if (req.method === 'session.resume') {
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: strictRev,
              client_grading: 'strict_server',
              score: 0,
              active_prompt: {
                prompt_id: 'p_nm_strict',
                prompt: 'Call your friend.',
                mode: 'practice',
                deal_mode: 'practice',
              },
            },
          };
        }
        if (req.method === 'attempt.submit') {
          strictStep += 1;
          strictRev += 1;
          const base = {
            session_rev: strictRev,
            accepted: false,
            completed: false,
            feedback_code: 'REJECT_CONTRAST_NEAR_MISS',
            near_miss_hint: hintText,
          };
          if (strictStep === 1) {
            base.near_miss_hint_ruby = hintRuby;
          } else if (strictStep === 3) {
            base.near_miss_hint_ruby = [
              { text: 'Use ' },
              { text: '別', reading: 'べつ' },
              { text: ' for friend.' },
            ];
          }
          return { jsonrpc: '2.0', id: req.id, result: base };
        }
        throw new Error(`unexpected strict RPC ${req.method}`);
      };

      await waitTicks(40);
      const strictFb = kgStrict.shadowRoot.querySelector('.fb');

      await submitText(kgStrict, 'しる');
      assert.equal(strictFb.dataset.tone, 'note');
      assert.equal(strictFb.querySelectorAll('ruby').length, 1);
      assert.equal(strictFb.querySelectorAll('rt').length, 1);
      assert.equal(strictFb.querySelectorAll('rt')[0].textContent, 'ともだち');
      assert.equal(strictFb.textContent, 'Use 友達ともだち for friend.');

      await submitText(kgStrict, 'しる2');
      assert.equal(strictFb.dataset.tone, 'note');
      assert.equal(strictFb.querySelectorAll('ruby').length, 0);
      assert.equal(strictFb.textContent, hintText);

      await submitText(kgStrict, 'しる3');
      assert.equal(strictFb.dataset.tone, 'note');
      assert.equal(strictFb.querySelectorAll('ruby').length, 0);
      assert.equal(strictFb.textContent, hintText);

      // Part B: wasm_batch prefetched card.near_miss_hints_ruby lookup + fallback when absent.
      kgBatch.isConnected = true;
      kgBatch.wasmBridge = {
        abi: 'v1',
        inputApply: ({ raw }) => ({ ok: true, typed: raw }),
        gradeCard: ({ near_miss_hints, action }) => {
          if (action.input === 'あいう') {
            return {
              ok: true,
              accepted: true,
              completed: true,
              given_up: false,
              feedback_code: 'ATTEMPT_COMPLETED',
              placed_fragments: ['あいう'],
              collapsed_partial: 'あいう',
              completed_sentence: 'あいう。',
              more_needed: false,
              ready_to_submit: false,
              score_delta: 10,
              evidence_summary: [],
            };
          }
          const matchedHint = near_miss_hints?.s0?.[action.input] || null;
          return {
            ok: true,
            accepted: false,
            completed: false,
            given_up: false,
            feedback_code: matchedHint ? 'REJECT_CONTRAST_NEAR_MISS' : 'REJECT_UNMATCHED_TOKEN',
            near_miss_hint: matchedHint,
            placed_fragments: [],
            collapsed_partial: '___',
            more_needed: true,
            ready_to_submit: false,
            score_delta: 0,
            evidence_summary: [],
          };
        },
        gradeVocab: () => ({ ok: true }),
        diffAttempts: () => ({ ok: true, diffs: [] }),
      };

      let batchRev = 0;
      let batchPrefetchCount = 0;
      const batchCard0 = {
        card_idx: 0,
        prompt_id: 'p_nm_0',
        activity_channel: 'sentence_production',
        deal_mode: 'practice',
        srs_update_eligible: true,
        prompt: 'Call your friend.',
        support: [],
        hints: [],
        lattice: { lattice_id: 'lat:p_nm_0' },
        slot_host_partials: [],
        sentence_alternatives: [],
        slot_ruby: {},
        near_miss_hints: { s0: { 'とも': hintText } },
        near_miss_hints_ruby: { s0: { 'とも': hintRuby } },
        accepted_answer: 'あいう。',
        answer_ruby: [{ text: 'あいう。' }],
        answer_glosses: [],
        vocab_spec: null,
      };
      const batchCard1 = {
        card_idx: 0,
        prompt_id: 'p_nm_1',
        activity_channel: 'sentence_production',
        deal_mode: 'practice',
        srs_update_eligible: true,
        prompt: 'Second card.',
        support: [],
        hints: [],
        lattice: { lattice_id: 'lat:p_nm_1' },
        slot_host_partials: [],
        sentence_alternatives: [],
        slot_ruby: {},
        near_miss_hints: { s0: { 'とも': 'Use plain text fallback.' } },
        accepted_answer: 'あいう。',
        answer_ruby: [{ text: 'あいう。' }],
        answer_glosses: [],
        vocab_spec: null,
      };
      kgBatch.transport = async (req) => {
        if (req.method === 'session.resume') {
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: batchRev,
              client_grading: 'wasm_batch',
              wasm_abi: 'v1',
              batch_capable: true,
              score: 0,
              active_prompt: null,
              recent_action_request_ids: [],
            },
          };
        }
        if (req.method === 'session.prefetch_batch') {
          batchPrefetchCount += 1;
          batchRev += 1;
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: batchRev,
              batch_id: `batch_nm_${batchPrefetchCount}`,
              cards: [batchPrefetchCount === 1 ? batchCard0 : batchCard1],
            },
          };
        }
        if (req.method === 'session.flush_batch') {
          batchRev += 1;
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: batchRev,
              score: 10,
              action_results: req.params.actions.map((a) => ({
                action_request_id: a.action_request_id,
                skipped_duplicate: false,
                accepted: a.input === 'あいう',
                completed: a.input === 'あいう',
              })),
            },
          };
        }
        throw new Error(`unexpected batch RPC ${req.method}`);
      };

      await waitTicks(40);
      const batchFb = kgBatch.shadowRoot.querySelector('.fb');

      await submitText(kgBatch, 'とも');
      assert.equal(batchFb.dataset.tone, 'note');
      assert.equal(batchFb.querySelectorAll('ruby').length, 1);
      assert.equal(batchFb.querySelectorAll('rt').length, 1);
      assert.equal(batchFb.querySelectorAll('rt')[0].textContent, 'ともだち');
      assert.equal(batchFb.textContent, 'Use 友達ともだち for friend.');

      await submitText(kgBatch, 'あいう');
      await waitTicks(750);

      await submitText(kgBatch, 'とも');
      assert.equal(batchFb.dataset.tone, 'note');
      assert.equal(batchFb.querySelectorAll('ruby').length, 0);
      assert.equal(batchFb.textContent, 'Use plain text fallback.');
    } finally {
      kgStrict.disconnectedCallback?.();
      kgBatch.disconnectedCallback?.();
    }
  });

  test('D24 credit indicator + #1215 header CSS fix across wasm_batch, strict_server, resume, and placement', async () => {
    const jsSrc = readFileSync(WEB_KG_PLAY_JS, 'utf8');
    assert.ok(
      jsSrc.includes('.sync-status::after { content: "·" / "";'),
      '#1215: .sync-status::after CSS rule must be present'
    );
    assert.ok(
      !jsSrc.includes('.sync-status:not([hidden]) + .delta:not([hidden])::before'),
      '#1215: old multi-selector ::before rule must be removed'
    );

    const { KgPlay, waitTicks, submitText } = createMockKgPlayHarness();

    const makeSentenceCard = (idx) => ({
      card_idx: idx,
      prompt_id: `p_d24_${idx}`,
      activity_channel: 'sentence_production',
      deal_mode: 'practice',
      srs_update_eligible: true,
      prompt: 'I drank water.',
      support: [],
      hints: [{ text: 'drink: nomu' }],
      lattice: { lattice_id: `lat:d24_${idx}`, is_symbolic_fixture: false },
      slot_host_partials: [],
      sentence_alternatives: [],
      slot_ruby: {},
      near_miss_hints: {},
      accepted_answer: '水を飲みました。',
      answer_ruby: [{ text: '水を飲みました。' }],
      answer_glosses: [],
      vocab_spec: null,
    });

    const vocabSpec = {
      quiz_kind: 'meaning_to_surface',
      accepted_surfaces: ['みず', '水'],
      accepted_readings: ['みず'],
      confusables: [],
    };
    const makeVocabCard = (idx) => ({
      card_idx: idx,
      prompt_id: `v_d24_${idx}`,
      activity_channel: 'vocab_standalone',
      vocab_quiz_kind: 'meaning_to_surface',
      deal_mode: 'practice',
      srs_update_eligible: true,
      prompt_token: 'water',
      hints: ['mi...'],
      vocab_spec: vocabSpec,
      accepted_answer: '水',
      answer_ruby: [{ text: '水' }],
      answer_glosses: [],
      canonical_reading: 'みず',
    });

    const mockGradeSentence = (input, state) => {
      if (input === 'mizuk') {
        return {
          ok: true,
          accepted: false,
          completed: false,
          given_up: false,
          feedback_code: 'unfinished',
          typed: input,
          placed_fragments: state.placed,
          collapsed_partial: state.placed.length ? 'みずを ＿＿' : '＿＿',
          more_needed: true,
          ready_to_submit: false,
          score_delta: 0,
          evidence_summary: [],
        };
      }
      if (input === '。') {
        return {
          ok: true,
          accepted: false,
          completed: false,
          given_up: false,
          feedback_code: 'NOOP_EMPTY_INPUT',
          placed_fragments: state.placed,
          collapsed_partial: state.placed.length ? 'みずを ＿＿' : '＿＿',
          more_needed: true,
          ready_to_submit: false,
          score_delta: 0,
          evidence_summary: [],
        };
      }
      if (input === 'を') {
        state.turns += 1;
        return {
          ok: true,
          accepted: false,
          completed: false,
          given_up: false,
          feedback_code: 'REJECT_LONE_FRAGMENT',
          placed_fragments: state.placed,
          collapsed_partial: state.placed.length ? 'みずを ＿＿' : '＿＿',
          more_needed: true,
          ready_to_submit: false,
          score_delta: 0,
          evidence_summary: [],
        };
      }
      if (input === 'ねこ') {
        state.turns += 1;
        state.hadError = true;
        return {
          ok: true,
          accepted: false,
          completed: false,
          given_up: false,
          feedback_code: 'REJECT_UNMATCHED_TOKEN',
          placed_fragments: state.placed,
          collapsed_partial: state.placed.length ? 'みずを ＿＿' : '＿＿',
          more_needed: true,
          ready_to_submit: false,
          score_delta: 0,
          evidence_summary: [],
        };
      }
      if (input === 'みずを') {
        if (state.placed.includes('みずを')) {
          state.turns += 1;
          return {
            ok: true,
            accepted: false,
            duplicate_noop: true,
            completed: false,
            given_up: false,
            feedback_code: 'NOOP_ALREADY_FILLED',
            placed_fragments: state.placed,
            collapsed_partial: 'みずを ＿＿',
            more_needed: true,
            ready_to_submit: false,
            score_delta: 0,
            evidence_summary: [],
          };
        }
        state.turns += 1;
        state.partialTurns += 1;
        state.placed = ['みずを'];
        return {
          ok: true,
          accepted: true,
          completed: false,
          given_up: false,
          feedback_code: 'SLOT_FILLED',
          placed_fragments: ['みずを'],
          collapsed_partial: 'みずを ＿＿',
          more_needed: true,
          ready_to_submit: false,
          score_delta: 0,
          evidence_summary: [],
        };
      }
      if (input === 'のみました' || input === 'みずをのみました') {
        state.turns += 1;
        state.placed = ['みずを', 'のみました'];
        const bps =
          state.hadError || state.hadHint
            ? 5000
            : state.partialTurns === 0 && state.turns === 1
              ? 10000
              : 7000;
        const delta = Math.floor((20 * bps) / 10000);
        return {
          ok: true,
          accepted: true,
          completed: true,
          given_up: false,
          feedback_code: 'ATTEMPT_COMPLETED',
          placed_fragments: state.placed,
          collapsed_partial: 'みずをのみました',
          completed_sentence: '水を飲みました。',
          more_needed: false,
          ready_to_submit: false,
          score_delta: delta,
          credit_bps: bps,
          evidence_summary: [],
        };
      }
      throw new Error(`unexpected sentence input ${input}`);
    };

    const mockGradeVocab = (input, state) => {
      if (input === 'を') {
        return {
          ok: true,
          accepted: false,
          completed: false,
          feedback_code: 'REJECT_LONE_FRAGMENT',
          score_delta: 0,
        };
      }
      if (input === 'ねこ') {
        state.hadError = true;
        return {
          ok: true,
          accepted: false,
          completed: false,
          feedback_code: 'VOCAB_RECALL_ERROR',
          score_delta: 0,
        };
      }
      if (input === 'みず') {
        const assisted = state.hadError || state.hadHint;
        return {
          ok: true,
          accepted: true,
          completed: true,
          feedback_code: assisted ? 'VOCAB_ASSISTED_COMPLETE' : 'VOCAB_RECALL_CORRECT',
          score_delta: assisted ? 5 : 10,
        };
      }
      throw new Error(`unexpected vocab input ${input}`);
    };

    const mountCase = async (mode, kind, resumed = null) => {
      const kg = new KgPlay();
      kg.isConnected = true;
      const state = { placed: [], turns: 0, partialTurns: 0, hadError: false, hadHint: false };
      let rev = 1;
      if (mode === 'wasm_batch') {
        kg.wasmBridge = {
          abi: 'v1',
          inputApply: ({ raw }) => ({ ok: true, typed: raw }),
          gradeCard: ({ action }) => {
            if (action.kind === 'hint') {
              state.hadHint = true;
              return { ok: true, accepted: true, completed: false, feedback_code: 'HINT_APPLIED' };
            }
            if (action.kind === 'give_up') {
              return {
                ok: true,
                accepted: false,
                completed: true,
                given_up: true,
                feedback_code: 'GIVEN_UP',
                accepted_answer: '水を飲みました。',
              };
            }
            return mockGradeSentence(action.input, state);
          },
          gradeVocab: ({ raw_input, had_error, hints_used }) => {
            const st = { hadError: had_error, hadHint: hints_used > 0 };
            return mockGradeVocab(raw_input, st);
          },
          diffAttempts: () => ({ ok: true, diffs: [] }),
        };
      }
      kg.transport = async (req) => {
        rev += 1;
        const ok = (result) => ({ jsonrpc: '2.0', id: req.id, result: { session_rev: rev, ...result } });
        if (req.method === 'session.resume') {
          return ok({
            score: 100,
            active_prompt: resumed,
            recent_action_request_ids: [],
            ...(mode === 'wasm_batch'
              ? { client_grading: 'wasm_batch', wasm_abi: 'v1', batch_capable: true }
              : { client_grading: 'strict_server' }),
          });
        }
        if (req.method === 'session.prefetch_batch') {
          return ok({
            batch_id: `b_${rev}`,
            cards: [0, 1, 2, 3].map(kind === 'vocab' ? makeVocabCard : makeSentenceCard),
          });
        }
        if (req.method === 'session.flush_batch') {
          return ok({
            score: 100,
            action_results: req.params.actions.map((a) => ({
              action_request_id: a.action_request_id,
              skipped_duplicate: false,
              accepted: true,
              completed: true,
            })),
          });
        }
        if (req.method === 'session.next') {
          state.placed = [];
          state.turns = 0;
          state.partialTurns = 0;
          state.hadError = false;
          state.hadHint = false;
          const prompt =
            kind === 'vocab'
              ? {
                  turn_id: `tv_${rev}`,
                  cue_code: 'water',
                  activity_channel: 'vocab_standalone',
                  vocab_quiz_kind: 'meaning_to_surface',
                  status: 'in_progress',
                  placed_fragments: [],
                  collapsed_partial: '___',
                  hints_used: 0,
                }
              : {
                  turn_id: `ts_${rev}`,
                  prompt: 'I drank water.',
                  cue_code: 'I drank water.',
                  activity_channel: 'sentence_production',
                  status: 'in_progress',
                  stage: kind === 'placement' ? 'placement' : 'practice',
                  deal_mode: kind === 'placement' ? 'placement' : 'practice',
                  placed_fragments: [],
                  collapsed_partial: '___',
                  hints_used: 0,
                };
          return ok({ score: 100, prompt, deal_mode: prompt.deal_mode });
        }
        if (req.method === 'attempt.submit') {
          if (kind === 'vocab') {
            return ok(mockGradeVocab(req.params.input, state));
          }
          return ok(mockGradeSentence(req.params.input, state));
        }
        if (req.method === 'session.hint') {
          state.hadHint = true;
          return ok({
            hint_applied: true,
            cue_code: 'HINT_1',
            hint_cues: [kind === 'vocab' ? 'mi...' : 'drink: nomu'],
            hints_exhausted: true,
            status: 'in_progress',
          });
        }
        if (req.method === 'session.give_up') {
          return ok({
            given_up: true,
            completed: true,
            accepted_answer: '水を飲みました。',
            score_delta: 0,
          });
        }
        throw new Error(`unexpected RPC ${req.method}`);
      };
      await waitTicks(40);
      return kg;
    };

    const shown = (kg) => {
      const c = kg.shadowRoot.querySelector('.credit');
      return c && !c.hidden ? c.textContent : '';
    };
    const spoken = (kg) => kg.shadowRoot.querySelector('.credit-sr')?.textContent ?? '';
    const delta = (kg) => {
      const d = kg.shadowRoot.querySelector('.delta');
      return d && !d.hidden ? d.textContent : '';
    };
    const clickAction = async (kg, label) => {
      const actionsEl = kg.shadowRoot.querySelector('.actions');
      const btn = actionsEl.querySelectorAll('button').find((b) => b.textContent === label);
      assert.ok(btn, `expected action button ${label}`);
      for (const fn of btn.listeners.get('click') || []) fn();
      await waitTicks(20);
      const panel = kg.shadowRoot.querySelector('.panel');
      if (panel && !panel.hidden) {
        const msg = panel.querySelector('p')?.textContent ?? '';
        const confirmBtn = panel.querySelector('.main');
        if (confirmBtn) {
          for (const fn of confirmBtn.listeners.get('click') || []) fn();
          await waitTicks(20);
        }
        return msg;
      }
      return '';
    };

    const FULL = 'みずをのみました';
    const cases = [
      ['sentence', '1. whole answer first time', [[FULL, '', '+20']]],
      ['sentence', '2. part then rest', [['みずを', '70% credit'], ['のみました', '70% credit', '+14']]],
      ['sentence', '3. miss then answer', [['ねこ', '50% credit'], [FULL, '50% credit', '+10']]],
      [
        'sentence',
        '4. part, miss, rest',
        [['みずを', '70% credit'], ['ねこ', '50% credit'], ['のみました', '50% credit', '+10']],
      ],
      [
        'sentence',
        '5. miss, part, rest',
        [['ねこ', '50% credit'], ['みずを', '50% credit'], ['のみました', '50% credit', '+10']],
      ],
      [
        'sentence',
        '6. hint then answer',
        [
          [
            'HINT',
            '50% credit',
            '',
            'Using it marks the missing part as "with help". This question will then count for 50% credit.',
          ],
          [FULL, '50% credit', '+10'],
        ],
      ],
      [
        'sentence',
        '6b. miss then hint keeps 50% copy',
        [
          ['ねこ', '50% credit'],
          [
            'HINT',
            '50% credit',
            '',
            'Using it marks the missing part as "with help". This question stays at 50% credit.',
          ],
        ],
      ],
      ['sentence', '7. lone particle on sentence', [['を', '70% credit'], [FULL, '70% credit', '+14']]],
      ['vocab', '8. lone particle on vocab', [['を', ''], ['みず', '', '+10']]],
      ['vocab', '9a. vocab miss', [['ねこ', '50% credit'], ['みず', '50% credit', '+5']]],
      [
        'vocab',
        '9b. vocab hint',
        [
          [
            'HINT',
            '50% credit',
            '',
            'Using it marks the missing part as "with help". This question will then count for 50% credit.',
          ],
          ['みず', '50% credit', '+5'],
        ],
      ],
      ['sentence', '10. unfinished romaji & punctuation', [['mizuk', ''], ['。', ''], [FULL, '', '+20']]],
    ];

    for (const mode of ['wasm_batch', 'strict_server']) {
      for (const [kind, name, steps] of cases) {
        const kg = await mountCase(mode, kind);
        try {
          for (const [step, want, wantDelta = '', wantHintCopy] of steps) {
            if (step === 'HINT') {
              const copy = await clickAction(kg, 'Hint');
              if (wantHintCopy !== undefined) assert.equal(copy, wantHintCopy, `${mode} ${name}`);
            } else {
              await submitText(kg, step);
            }
            const wantSpoken = want ? `This question now counts for ${want}.` : '';
            assert.equal(shown(kg), want, `${mode} ${name} (${step}) visible`);
            assert.equal(spoken(kg), wantSpoken, `${mode} ${name} (${step}) spoken`);
            if (wantDelta) {
              assert.equal(delta(kg), wantDelta, `${mode} ${name} (${step}) delta`);
            }
          }
          if (steps[steps.length - 1][2]) {
            // Case 13: advancing to next question clears label and spoken text.
            await waitTicks(760);
            assert.equal(shown(kg), '', `${mode} ${name} next question clears visible`);
            assert.equal(spoken(kg), '', `${mode} ${name} next question clears spoken`);
          }
        } finally {
          kg.disconnectedCallback?.();
        }
      }
    }

    // Case 11: miss in placement (check) shows nothing.
    const kgPlace = await mountCase('strict_server', 'placement');
    try {
      await submitText(kgPlace, 'ねこ');
      assert.equal(shown(kgPlace), '');
      assert.equal(spoken(kgPlace), '');
    } finally {
      kgPlace.disconnectedCallback?.();
    }

    // Case 12: miss, then Show answer clears label.
    for (const mode of ['wasm_batch', 'strict_server']) {
      const kgGiveUp = await mountCase(mode, 'sentence');
      try {
        await submitText(kgGiveUp, 'ねこ');
        assert.equal(shown(kgGiveUp), '50% credit');
        await clickAction(kgGiveUp, 'Show answer');
        assert.equal(shown(kgGiveUp), '');
        assert.equal(spoken(kgGiveUp), '');
      } finally {
        kgGiveUp.disconnectedCallback?.();
      }
    }

    // Cases 14 & 15: resume with current_credit_bps and hints_used fallback.
    const baseResume = {
      turn_id: 't_res',
      prompt: 'I drank water.',
      activity_channel: 'sentence_production',
      status: 'in_progress',
      stage: 'practice',
      deal_mode: 'practice',
      placed_fragments: ['みずを'],
      collapsed_partial: 'みずを ＿＿',
      hints_used: 0,
    };
    const resumeExpectations = [
      [{ current_credit_bps: 7000 }, '70% credit'],
      [{ current_credit_bps: 5000 }, '50% credit'],
      [{ current_credit_bps: 10000 }, ''],
      [{ current_credit_bps: 1234 }, ''],
      [{}, ''],
      [{ hints_used: 1 }, '50% credit'],
    ];
    for (const [extra, want] of resumeExpectations) {
      const kgRes = await mountCase('strict_server', 'sentence', { ...baseResume, ...extra });
      try {
        assert.equal(shown(kgRes), want, `resume ${JSON.stringify(extra)}`);
      } finally {
        kgRes.disconnectedCallback?.();
      }
    }
  });

  test('#1614/#1619/#1610: partial+off-target pill shows full combined sentence, discarded queue omits after_batch_id, and empty batch avoids false no_content', async () => {
    const { KgPlay, waitTicks, submitText } = createMockKgPlayHarness();

    const gaCard = (idx, pid) => ({
      card_idx: idx,
      prompt_id: pid,
      activity_channel: 'sentence_production',
      deal_mode: 'practice',
      srs_update_eligible: true,
      prompt: `Water cold ${pid}`,
      support: [],
      hints: [],
      target_lp: 'lp:gram.ga.subject',
      slot_host_partials: [],
      sentence_alternatives: [],
      slot_ruby: {
        みずが: [{ text: '水', reading: 'みず' }, { text: 'が' }],
        みず: [{ text: '水', reading: 'みず' }],
        つめたい: [{ text: '冷', reading: 'つめ' }, { text: 'たい' }],
      },
      near_miss_hints: {},
      accepted_answer: '水が冷たい。',
      answer_ruby: [
        { text: '水', reading: 'みず' },
        { text: 'が' },
        { text: '冷', reading: 'つめ' },
        { text: 'たい。' },
      ],
      answer_glosses: [],
      vocab_spec: null,
      lattice: {
        lattice_id: `lat:${pid}`,
        slots: [
          {
            id: 's0',
            display_order: 0,
            realizations: [
              { id: 'r_c', canonical_display: 'みずが', is_alternate_only: false, is_contrast_near_miss: false, probed_lps: ['lp:gram.ga.subject'] },
              { id: 'r_a', canonical_display: 'みず', is_alternate_only: true, is_contrast_near_miss: false, probed_lps: [] },
            ],
          },
          {
            id: 's1',
            display_order: 1,
            realizations: [
              { id: 'r_p', canonical_display: 'つめたい', is_alternate_only: false, is_contrast_near_miss: false, probed_lps: [] },
            ],
          },
        ],
        lp_bindings: [],
      },
    });

    const kg = new KgPlay();
    try {
      kg.isConnected = true;
      kg.wasmBridge = {
        abi: 'v1',
        inputApply: ({ raw }) => ({ ok: true, typed: raw }),
        gradeCard: ({ history = [], action }) => {
          const steps = [...history.map((h) => h.input), action?.input].filter(Boolean);
          const hasPred = steps.includes('冷たい') || steps.includes('つめたい');
          const hasAlt = steps.includes('みず') || steps.includes('水');
          const hasCanon = steps.includes('みずが') || steps.includes('水が');
          if (action?.kind === 'give_up') {
            return { ok: true, accepted: false, completed: false, given_up: true, feedback_code: 'ATTEMPT_GIVEN_UP', placed_fragments: ['みずが', 'つめたい'], collapsed_partial: 'みずがつめたい。', completed_sentence: 'みずが つめたい。', more_needed: false, ready_to_submit: false, score_delta: 0, damped_evidence: {} };
          }
          if (hasPred && hasCanon) {
            return { ok: true, accepted: true, completed: true, given_up: false, feedback_code: 'ATTEMPT_COMPLETED', placed_fragments: ['みずが', 'つめたい'], collapsed_partial: 'みずがつめたい。', completed_sentence: 'みずが つめたい。', more_needed: false, ready_to_submit: true, score_delta: 20, damped_evidence: { 'lp:gram.ga.subject': 'unaided_correct' } };
          }
          if (hasPred && hasAlt) {
            return { ok: true, accepted: true, completed: true, given_up: false, feedback_code: 'ATTEMPT_COMPLETED', placed_fragments: ['みず', 'つめたい'], collapsed_partial: 'みずつめたい。', completed_sentence: 'みず つめたい。', more_needed: false, ready_to_submit: true, score_delta: 0, damped_evidence: { 'lp:gram.ga.subject': 'unobserved' } };
          }
          if (hasPred) {
            return { ok: true, accepted: true, completed: false, given_up: false, feedback_code: 'SLOT_FILLED', placed_fragments: ['つめたい'], collapsed_partial: '___つめたい', completed_sentence: null, more_needed: true, ready_to_submit: false, score_delta: 0, damped_evidence: {} };
          }
          return { ok: true, accepted: false, completed: false, given_up: false, feedback_code: 'REJECT_UNMATCHED_TOKEN', placed_fragments: [], collapsed_partial: '___', completed_sentence: null, more_needed: true, ready_to_submit: false, score_delta: 0, damped_evidence: {} };
        },
        gradeVocab: () => ({ ok: true }),
        diffAttempts: () => ({ ok: true, diffs: [] }),
      };

      const prefetchParamsLog = [];
      let rev = 0;
      let batchNum = 0;
      let nextMode = 'normal';
      kg.transport = async (req) => {
        if (req.method === 'session.resume') {
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: rev,
              client_grading: 'wasm_batch',
              wasm_abi: 'v1',
              batch_capable: true,
              score: 0,
              active_prompt: null,
              recent_action_request_ids: [],
            },
          };
        }
        if (req.method === 'session.prefetch_batch') {
          prefetchParamsLog.push(req.params);
          batchNum += 1;
          rev += 1;
          if (nextMode === 'empty_transient') {
            nextMode = 'normal';
            return {
              jsonrpc: '2.0',
              id: req.id,
              result: { session_rev: rev, batch_id: `batch_000${batchNum}`, cards: [] },
            };
          }
          if (nextMode === 'empty_zero') {
            return {
              jsonrpc: '2.0',
              id: req.id,
              result: {
                session_rev: rev,
                batch_id: `batch_000${batchNum}`,
                status: 'no_approved_content',
                cards: [],
              },
            };
          }
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: rev,
              batch_id: `batch_000${batchNum}`,
              cards: [gaCard(0, `p_${batchNum}_0`), gaCard(1, `p_${batchNum}_1`), gaCard(2, `p_${batchNum}_2`)],
            },
          };
        }
        if (req.method === 'session.flush_batch') {
          rev += 1;
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: rev,
              score: 0,
              action_results: req.params.actions.map((a) => ({
                action_request_id: a.action_request_id,
                skipped_duplicate: false,
                accepted: true,
                completed: a.method === 'session.give_up',
              })),
            },
          };
        }
        if (req.method === 'session.next') {
          rev += 1;
          return {
            jsonrpc: '2.0',
            id: req.id,
            result: {
              session_rev: rev,
              prompt: {
                turn_id: 't_fallback',
                prompt: 'Fallback item',
                activity_channel: 'sentence_production',
                status: 'in_progress',
                stage: 'practice',
                deal_mode: 'practice',
                placed_fragments: [],
                collapsed_partial: '___',
                hints_used: 0,
              },
            },
          };
        }
        throw new Error(`unexpected RPC ${req.method}`);
      };

      await waitTicks(40);
      assert.equal(prefetchParamsLog.length, 1);

      // #1614: place partial (`冷たい`) then complete off-target (`みず`) -> pill must display `水冷たい`, not `みず`.
      await submitText(kg, '冷たい');
      await submitText(kg, 'みず');
      const alsoListEl = kg.shadowRoot.querySelector('.also')?.querySelector('ul');
      const alsoItems = (alsoListEl?.children || []).map((li) => li.textContent);
      assert.deepEqual(alsoItems, ['水冷たい'], `expected full combined off-target sentence, got ${JSON.stringify(alsoItems)}`);

      // #1619: discard remaining tail via Show answer -> Keep going omits `after_batch_id`.
      const showBtn = kg.shadowRoot.querySelectorAll('button').find((b) => b.textContent === 'Show answer');
      assert.ok(showBtn, 'Show answer button must exist');
      for (const fn of showBtn.listeners.get('click') || []) fn({ preventDefault() {} });
      await waitTicks(20);
      const nextBtn = kg.shadowRoot.querySelectorAll('button').find((b) => b.textContent === 'Keep going');
      assert.ok(nextBtn, 'Keep going button must exist');
      for (const fn of nextBtn.listeners.get('click') || []) fn({ preventDefault() {} });
      await waitTicks(40);
      assert.equal(prefetchParamsLog.length, 2);
      assert.equal(
        prefetchParamsLog[1].after_batch_id,
        undefined,
        'discarded local prefetch queue must omit after_batch_id'
      );

      // #1610: transient empty prefetch_batch must NOT show `This installation has no approved lessons yet.`.
      nextMode = 'empty_transient';
      const showBtn2 = kg.shadowRoot.querySelectorAll('button').find((b) => b.textContent === 'Show answer');
      for (const fn of showBtn2.listeners.get('click') || []) fn({ preventDefault() {} });
      await waitTicks(20);
      const nextBtn2 = kg.shadowRoot.querySelectorAll('button').find((b) => b.textContent === 'Keep going');
      for (const fn of nextBtn2.listeners.get('click') || []) fn({ preventDefault() {} });
      await waitTicks(40);
      const fbText = kg.shadowRoot.querySelector('[role="status"]')?.textContent || '';
      assert.ok(
        !fbText.includes('no approved lessons yet'),
        `transient empty prefetch must not show no_content prose, got ${fbText}`
      );
    } finally {
      kg.disconnectedCallback?.();
    }
  });

  test('D36 unified contextual guidance: 4-step ladder, button labels, refused-press credit, statusNodeCount === 1, unchanged list nodes, and ordering feedback in both modes', async () => {
    const { KgPlay, waitTicks, submitText } = createMockKgPlayHarness();

    const guidance = {
      lesson: { slots: ['s0'], unless_placed: null },
      slots: [
        {
          slot_id: 's0',
          cues: [
            { kind: 'gloss', text: 'Next part: The day before today + Topic.' },
            { kind: 'kana', text: 'Next part starts with き___.' },
            {
              kind: 'part',
              text: 'Type this next: 昨日は',
              ruby: [
                { text: 'Type this next: ' },
                { text: '昨日', reading: 'きのう' },
                { text: 'は' },
              ],
            },
          ],
        },
        {
          slot_id: 's1',
          cues: [
            { kind: 'gloss', text: 'Next part: Day off + And.' },
            { kind: 'kana', text: 'Next part starts with や___.' },
            {
              kind: 'part',
              text: 'Type this next: 休みで',
              ruby: [
                { text: 'Type this next: ' },
                { text: '休', reading: 'やす' },
                { text: 'みで' },
              ],
            },
          ],
        },
      ],
    };

    const runMode = async (mode) => {
      const kg = new KgPlay();
      kg.isConnected = true;
      const state = {
        filled: new Set(),
        shownLesson: false,
        shownCues: new Set(),
        hadHint: false,
        hadError: false,
      };
      const computeWalk = () => {
        const open = new Set(['s0', 's1'].filter((id) => !state.filled.has(id)));
        const live = [];
        let next = null;
        if (open.has('s0')) {
          if (state.shownLesson) live.push({ key: 'lesson', kind: 'lesson', text: 'Lesson hint.', ruby: null });
          else next = { key: 'lesson', kind: 'lesson', slot_id: null, text: 'Lesson hint.', ruby: null };
        }
        const focus = guidance.slots.find((s) => open.has(s.slot_id));
        if (focus) {
          const partShown = state.shownCues.has(`${focus.slot_id}:part`);
          for (const c of focus.cues) {
            const k = `${focus.slot_id}:${c.kind}`;
            if (state.shownCues.has(k)) {
              if (!partShown || c.kind === 'part') live.push({ ...c, key: k, slot_id: focus.slot_id });
            } else if (!next && !partShown) {
              next = { ...c, key: k, slot_id: focus.slot_id };
            }
          }
        }
        return { live, next };
      };
      const guidanceFields = () => {
        const w = computeWalk();
        const out = {
          hint_cues: w.live.map((c) => c.text),
          hints_exhausted: w.next === null,
        };
        if (w.live.some((c) => c.ruby)) {
          out.hint_cues_ruby = w.live.map((c) => c.ruby ?? null);
        }
        if (w.next?.kind === 'part') out.hint_next = 'part';
        return out;
      };
      const gradeAction = (action) => {
        const open = ['s0', 's1'].filter((id) => !state.filled.has(id));
        if (action.kind === 'challenge_unseen_alt') {
          return {
            ok: true,
            placed_fragments: Array.from(state.filled).map((id) => (id === 's0' ? 'きのうは' : 'やすみで')),
            adjudication_ticket: { open_slots: open },
          };
        }
        if (action.kind === 'hint') {
          state.hadHint = true;
          return { ok: true, accepted: true, completed: false };
        }
        const inp = (action.input || '').trim();
        if (inp === 'やすみできのうは') {
          state.hadError = true;
          return {
            ok: true,
            accepted: false,
            completed: false,
            feedback_code: 'REJECT_ORDERING_VIOLATION',
            placed_fragments: [],
            collapsed_partial: '___',
            more_needed: true,
          };
        }
        if (inp === 'やすみなで') {
          state.hadError = true;
          return {
            ok: true,
            accepted: false,
            completed: false,
            feedback_code: 'REJECT_CONTRAST_NEAR_MISS',
            near_miss_hint: 'Nothing comes between the noun and で: 休みで.',
            placed_fragments: [],
            collapsed_partial: '___',
            more_needed: true,
          };
        }
        if (inp === 'きのうは' || inp === '昨日は') state.filled.add('s0');
        else if (inp === 'やすみで' || inp === '休みで') state.filled.add('s1');
        const completed = state.filled.size === 2;
        return {
          ok: true,
          accepted: true,
          completed,
          feedback_code: completed ? 'ATTEMPT_COMPLETED' : 'SLOT_FILLED',
          placed_fragments: Array.from(state.filled).map((id) => (id === 's0' ? 'きのうは' : 'やすみで')),
          collapsed_partial: completed ? 'きのうはやすみで。' : state.filled.has('s0') ? 'きのうは___' : '___やすみで',
          more_needed: !completed,
          ready_to_submit: false,
          score_delta: completed ? 10 : 0,
        };
      };

      let rev = 1;
      if (mode === 'wasm_batch') {
        kg.wasmBridge = {
          abi: 'v1',
          inputApply: ({ raw }) => ({ ok: true, typed: raw }),
          gradeCard: ({ action }) => gradeAction(action),
          gradeVocab: () => ({ ok: true }),
          diffAttempts: () => ({ ok: true, diffs: [] }),
        };
      }
      kg.transport = async (req) => {
        rev += 1;
        const ok = (result) => ({ jsonrpc: '2.0', id: req.id, result: { session_rev: rev, ...result } });
        if (req.method === 'session.resume') {
          return ok({
            score: 0,
            active_prompt: null,
            recent_action_request_ids: [],
            ...(mode === 'wasm_batch'
              ? { client_grading: 'wasm_batch', wasm_abi: 'v1', batch_capable: true }
              : { client_grading: 'strict_server' }),
          });
        }
        if (req.method === 'session.prefetch_batch') {
          return ok({
            batch_id: 'b_d36',
            cards: [
              {
                card_idx: 0,
                prompt_id: 'st:d36/0',
                activity_channel: 'sentence_production',
                deal_mode: 'review',
                srs_update_eligible: true,
                prompt: 'Yesterday was a day off.',
                support: [],
                hints: [{ text: 'Lesson hint.', ruby: null }],
                guidance,
                lattice: { lattice_id: 'lat:d36', slots: [], lp_bindings: [] },
                slot_host_partials: [],
                sentence_alternatives: [],
                slot_ruby: {},
                near_miss_hints: {},
                accepted_answer: '昨日は休みで。',
                answer_ruby: [{ text: '昨日は休みで。' }],
                answer_glosses: [],
              },
            ],
          });
        }
        if (req.method === 'session.flush_batch') {
          return ok({
            score: 0,
            action_results: req.params.actions.map((a) => ({
              action_request_id: a.action_request_id,
              skipped_duplicate: false,
              accepted: true,
              completed: false,
            })),
          });
        }
        if (req.method === 'session.next') {
          return ok({
            score: 0,
            deal_mode: 'review',
            prompt: {
              turn_id: 't_d36',
              prompt: 'Yesterday was a day off.',
              activity_channel: 'sentence_production',
              status: 'in_progress',
              stage: 'practice',
              deal_mode: 'review',
              placed_fragments: [],
              collapsed_partial: '___',
              hints_used: 0,
              ...guidanceFields(),
            },
          });
        }
        if (req.method === 'session.hint') {
          const w = computeWalk();
          if (!w.next) {
            return ok({
              hint_applied: false,
              cue_code: 'NO_MORE_HINTS',
              ...guidanceFields(),
            });
          }
          state.hadHint = true;
          if (w.next.kind === 'lesson') state.shownLesson = true;
          else state.shownCues.add(w.next.key);
          return ok({
            hint_applied: true,
            cue_code: 'HINT_LEVEL_1',
            hint_text: w.next.text,
            hint_ruby: w.next.ruby ?? undefined,
            ...guidanceFields(),
          });
        }
        if (req.method === 'attempt.submit') {
          const res = gradeAction({ kind: 'submit', input: req.params.input });
          return ok({ ...res, ...(res.completed ? {} : guidanceFields()) });
        }
        throw new Error(`unexpected ${req.method}`);
      };

      try {
        await waitTicks(40);
        // Check WEB-11 single role="status" and n.also before n.hintLive.
        const statusNodes = kg.shadowRoot.querySelectorAll('[role="status"]').length > 0
          ? kg.shadowRoot.querySelectorAll('[role="status"]')
          : (() => {
              const out = [];
              const walkNodes = (node) => {
                if (node.attrs?.get('role') === 'status') out.push(node);
                for (const c of node.children || []) walkNodes(c);
              };
              walkNodes(kg.shadowRoot);
              return out;
            })();
        assert.equal(statusNodes.length, 1, `${mode}: statusNodeCount === 1`);
        const rootChildren = kg.shadowRoot.querySelector('.root').children;
        const alsoIdx = rootChildren.findIndex((c) => c.className === 'also');
        const hintLiveIdx = rootChildren.findIndex((c) => c.className === 'hint-live');
        assert.ok(alsoIdx !== -1 && hintLiveIdx !== -1 && alsoIdx < hintLiveIdx, `${mode}: n.also precedes n.hintLive`);

        const hintBtn = () =>
          kg.shadowRoot.querySelector('.actions').querySelectorAll('button').find((b) =>
            b.textContent === 'Hint' || b.textContent === 'Show next part'
          );
        const clickHint = async () => {
          const btn = hintBtn();
          for (const fn of btn.listeners.get('click') || []) fn();
          await waitTicks(20);
          const panel = kg.shadowRoot.querySelector('.panel');
          if (panel && !panel.hidden) {
            const confirmBtn = panel.querySelector('.main');
            assert.equal(confirmBtn.textContent, 'Show hint');
            for (const fn of confirmBtn.listeners.get('click') || []) fn();
            await waitTicks(20);
          }
        };

        // 0. Unrelated ordering miss + near-miss explanation preserved on Hint when input unchanged.
        await submitText(kg, 'やすみできのうは');
        const fbOrder = kg.shadowRoot.querySelector('.fb');
        assert.equal(fbOrder.dataset.tone, 'differs');
        assert.ok(fbOrder.textContent.includes('not in that order'));
        assert.equal(kg.shadowRoot.querySelector('input').value, 'やすみできのうは');

        // Refused press on a fresh-ish state? First test keeping near-miss explanation across Hint press:
        await submitText(kg, 'やすみなで');
        assert.ok(kg.shadowRoot.querySelector('.fb').textContent.includes('Nothing comes between'));
        await clickHint(); // Step 1: Lesson
        assert.ok(kg.shadowRoot.querySelector('.fb').textContent.includes('Nothing comes between'), `${mode}: near-miss explanation stays when input unchanged`);

        const hintsUl = kg.shadowRoot.querySelector('.hints');
        assert.equal(hintsUl.children.length, 1);
        const lessonLi = hintsUl.children[0];
        assert.equal(lessonLi.textContent, 'Lesson hint.');

        // Step 2: Meaning for s0 -> lessonLi DOM node must stay identical.
        await clickHint();
        assert.equal(hintsUl.children.length, 2);
        assert.equal(hintsUl.children[0], lessonLi, `${mode}: lesson <li> unchanged after append`);
        const glossLi = hintsUl.children[1];

        // Unrelated fill of s1 -> both lessonLi and glossLi DOM nodes must stay identical!
        await submitText(kg, 'やすみで');
        assert.equal(hintsUl.children.length, 2);
        assert.equal(hintsUl.children[0], lessonLi, `${mode}: lesson <li> unchanged after unrelated fill`);
        assert.equal(hintsUl.children[1], glossLi, `${mode}: gloss <li> unchanged after unrelated fill`);

        // Step 3: Kana for s0 -> button switches to `Show next part`, and `き` is in <span lang="ja">.
        await clickHint();
        assert.equal(hintsUl.children.length, 3);
        assert.equal(hintsUl.children[0], lessonLi);
        assert.equal(hintsUl.children[1], glossLi);
        const kanaLi = hintsUl.children[2];
        const kanaJa = kanaLi.children.find((c) => c.attrs?.get('lang') === 'ja');
        assert.equal(kanaJa?.textContent, 'き');
        assert.equal(hintBtn().textContent, 'Show next part');
        assert.equal(hintBtn().disabled, false);

        // Step 4: Part for s0 -> replaces s0 gloss & kana, keeps lessonLi, disables button.
        await clickHint();
        assert.equal(hintBtn().textContent, 'Show next part');
        assert.equal(hintBtn().disabled, true);
        assert.equal(hintsUl.children.length, 2);
        assert.equal(hintsUl.children[0], lessonLi);
        assert.ok(hintsUl.children[1].textContent.includes('Type this next:'));

        // Refused press on already-exhausted card must not alter credit.
        const creditBefore = kg.shadowRoot.querySelector('.credit').textContent;
        assert.equal(creditBefore, '50% credit');
        for (const fn of hintBtn().listeners.get('click') || []) fn();
        await waitTicks(20);
        assert.equal(kg.shadowRoot.querySelector('.credit').textContent, '50% credit');
      } finally {
        kg.disconnectedCallback?.();
      }
    };

    await runMode('wasm_batch');
    await runMode('strict_server');

    // Refused hint on exhausted item starting at 100% credit must keep 100% credit (pill hidden).
    for (const mode of ['wasm_batch', 'strict_server']) {
      const kg = new KgPlay();
      kg.isConnected = true;
      let rev = 1;
      if (mode === 'wasm_batch') {
        kg.wasmBridge = {
          abi: 'v1',
          inputApply: ({ raw }) => ({ ok: true, typed: raw }),
          gradeCard: () => ({ ok: true, accepted: true, completed: false }),
          gradeVocab: () => ({ ok: true, accepted: true, completed: false }),
          diffAttempts: () => ({ ok: true, diffs: [] }),
        };
      }
      kg.transport = async (req) => {
        rev += 1;
        const ok = (result) => ({ jsonrpc: '2.0', id: req.id, result: { session_rev: rev, ...result } });
        if (req.method === 'session.resume') {
          return ok({
            score: 0,
            active_prompt: null,
            recent_action_request_ids: [],
            ...(mode === 'wasm_batch'
              ? { client_grading: 'wasm_batch', wasm_abi: 'v1', batch_capable: true }
              : { client_grading: 'strict_server' }),
          });
        }
        if (req.method === 'session.prefetch_batch') {
          return ok({
            batch_id: 'b_refuse',
            cards: [
              {
                card_idx: 0,
                prompt_id: 'v_refuse',
                activity_channel: 'vocab_standalone',
                vocab_quiz_kind: 'meaning_to_surface',
                deal_mode: 'practice',
                srs_update_eligible: true,
                prompt_token: 'item',
                hints: [],
                vocab_spec: { quiz_kind: 'meaning_to_surface', accepted_surfaces: ['あ'], accepted_readings: ['あ'], confusables: [] },
                accepted_answer: 'あ',
                answer_ruby: [{ text: 'あ' }],
                answer_glosses: [],
              },
            ],
          });
        }
        if (req.method === 'session.next') {
          return ok({
            score: 0,
            deal_mode: 'practice',
            prompt: {
              turn_id: 't_refuse',
              cue_code: 'item',
              activity_channel: 'vocab_standalone',
              vocab_quiz_kind: 'meaning_to_surface',
              status: 'in_progress',
              placed_fragments: [],
              collapsed_partial: '___',
              hints_used: 0,
              hints_exhausted: true,
            },
          });
        }
        if (req.method === 'session.hint') {
          return ok({ hint_applied: false, cue_code: 'NO_MORE_HINTS', hints_exhausted: true });
        }
        throw new Error(`unexpected ${req.method}`);
      };
      try {
        await waitTicks(40);
        const creditEl = kg.shadowRoot.querySelector('.credit');
        assert.equal(creditEl.hidden, true, `${mode}: starts at full credit`);
        const btn = kg.shadowRoot.querySelector('.actions').querySelectorAll('button').find((b) => b.textContent === 'Hint');
        assert.equal(btn.disabled, true, `${mode}: exhausted vocab card disables Hint`);
        for (const fn of btn.listeners.get('click') || []) fn();
        await waitTicks(20);
        assert.equal(creditEl.hidden, true, `${mode}: refused press must not drop credit`);
      } finally {
        kg.disconnectedCallback?.();
      }
    }
  });

  test('D33: inspector API returns null/populated last_question, /api/rpc rejects admin.srs_inspector, and index.html renders diff + sync wait', async () => {
    const scratch = makeScratchDir('kg-d33-ui-');
    const dataDir = join(scratch, 'data');
    const token = `d33-${randomUUID()}`;
    const sidecar = await spawnSidecar({
      token,
      dataDir,
      profileId: 'd33-ui-user',
      adminReset: true,
    });

    try {
      // 1. /api/rpc must reject admin.srs_inspector even when admin is enabled.
      const rpcBlocked = await sidecar.rpc('admin.srs_inspector', { session_id: 'local-main' }, { id: 701 });
      assert.equal(rpcBlocked.status, 400);
      assert.equal(rpcBlocked.json.error.code, -32601);

      // 2. Before any settled turn, /api/admin/inspector returns last_question: null.
      const initInspRes = await fetch(`${sidecar.baseUrl}/api/admin/inspector`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ session_id: 'local-main' }),
      });
      assert.equal(initInspRes.status, 200);
      const initInsp = await initInspRes.json();
      assert.equal(initInsp.ok, true);
      assert.equal(initInsp.last_question, null);

      // 3. Complete a vocab turn and confirm /api/admin/inspector populates last_question.
      const modeRes = await sidecar.rpc('session.set_mode', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: 'local-main',
        activity_mode: 'vocab_standalone',
      });
      assert.equal(modeRes.status, 200);
      let rev = modeRes.json.result.session_rev;

      const nextRes = await sidecar.rpc('session.next', {
        request_id: randomUUID(),
        session_rev: rev,
        session_id: 'local-main',
      });
      assert.equal(nextRes.status, 200);
      rev = nextRes.json.result.session_rev;
      const cue = nextRes.json.result.prompt.cue_code;
      const ans =
        cue === '[SYM:VOCAB:N5:001]'
          ? 'sym_word_a'
          : cue === '[SYM:VOCAB:N5:002]'
            ? 'sym_reading_b'
            : 'sym_word_c';

      const subRes = await sidecar.rpc('attempt.submit', {
        request_id: randomUUID(),
        session_rev: rev,
        session_id: 'local-main',
        input: ans,
      });
      assert.equal(subRes.status, 200);
      assert.equal(subRes.json.result.completed, true);

      const postInspRes = await fetch(`${sidecar.baseUrl}/api/admin/inspector`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ session_id: 'local-main' }),
      });
      assert.equal(postInspRes.status, 200);
      const postInsp = await postInspRes.json();
      assert.equal(postInsp.ok, true);
      assert.ok(postInsp.last_question, 'last_question must be populated after settled turn');
      assert.equal(postInsp.last_question.activity_channel, 'vocab_standalone');
      assert.equal(postInsp.last_question.outcome, 'clean_one_shot');
      assert.equal(postInsp.last_question.affected_lps.length, 1);
      assert.equal(postInsp.last_question.affected_lps[0].direction, 'up');

      // 4. Exercise sidecar/sidecars/kotogram/index.html inspector rendering + outbox sync wait.
      const html = readFileSync(SIDECAR_INDEX_HTML, 'utf8');
      const scriptMatch = html.match(/<script type="module">\n([\s\S]*?)<\/script>\s*<\/body>/);
      assert.ok(scriptMatch, 'index.html inline module script must be present');

      class DomNode {
        constructor(tag, id = '') {
          this.tagName = String(tag).toUpperCase();
          this.id = id;
          this.children = [];
          this.attrs = new Map();
          this.listeners = new Map();
          this.dataset = {};
          this.hidden = false;
          this.open = false;
          this.disabled = false;
          this.className = '';
          this._text = '';
          this.shadowRoot = null;
        }
        get textContent() {
          return this.children.length > 0
            ? this.children.map((c) => c.textContent ?? '').join('')
            : this._text;
        }
        set textContent(v) {
          this._text = String(v ?? '');
          this.children = [];
        }
        setAttribute(k, v) {
          this.attrs.set(k, String(v));
        }
        getAttribute(k) {
          return this.attrs.has(k) ? this.attrs.get(k) : null;
        }
        addEventListener(type, fn) {
          if (!this.listeners.has(type)) this.listeners.set(type, []);
          this.listeners.get(type).push(fn);
        }
        append(...kids) {
          for (const k of kids) {
            this.children.push(typeof k === 'string' ? { textContent: k } : k);
          }
        }
        replaceChildren(...kids) {
          this._text = '';
          this.children = [];
          this.append(...kids);
        }
      }

      const nodesById = new Map([
        ['profile-bar', new DomNode('header', 'profile-bar')],
        ['profile-greeting', new DomNode('span', 'profile-greeting')],
        ['profile-select', new DomNode('select', 'profile-select')],
        ['kotogram-play', new DomNode('kg-play', 'kotogram-play')],
        ['check-entry-btn', new DomNode('button', 'check-entry-btn')],
        ['admin-bar', new DomNode('footer', 'admin-bar')],
        ['admin-rev', new DomNode('span', 'admin-rev')],
        ['admin-reset-btn', new DomNode('button', 'admin-reset-btn')],
        ['admin-confirm-btn', new DomNode('button', 'admin-confirm-btn')],
        ['admin-cancel-btn', new DomNode('button', 'admin-cancel-btn')],
        ['admin-status', new DomNode('span', 'admin-status')],
        ['admin-inspector', new DomNode('details', 'admin-inspector')],
        ['inspector-body', new DomNode('div', 'inspector-body')],
        ['inspector-status', new DomNode('span', 'inspector-status')],
        ['inspector-refresh-btn', new DomNode('button', 'inspector-refresh-btn')],
      ]);
      const kgNode = nodesById.get('kotogram-play');
      const syncStatusNode = new DomNode('span');
      syncStatusNode.className = 'sync-status';
      kgNode.shadowRoot = {
        querySelector: (sel) => (sel === '.sync-status' ? syncStatusNode : null),
      };

      const collectByTag = (root, tag, out = []) => {
        for (const ch of root.children || []) {
          if (ch.tagName === tag.toUpperCase()) out.push(ch);
          collectByTag(ch, tag, out);
        }
        return out;
      };
      const collectByClass = (root, cls, out = []) => {
        for (const ch of root.children || []) {
          if (typeof ch.className === 'string' && ch.className.split(/\s+/).includes(cls)) {
            out.push(ch);
          }
          collectByClass(ch, cls, out);
        }
        return out;
      };

      let currentPayload = initInsp;
      let inspectorFetches = 0;
      const docEl = new DomNode('html');
      const ctx = {
        document: {
          documentElement: docEl,
          getElementById: (id) => nodesById.get(id) ?? null,
          createElement: (tag) => new DomNode(tag),
        },
        window: {
          sidecar: {
            fetch: async (path) => {
              if (path === '/api/profiles') {
                return {
                  ok: true,
                  json: async () => ({ configured: false, active: null, profiles: [] }),
                };
              }
              if (path === '/api/admin/capabilities') {
                return {
                  ok: true,
                  json: async () => ({
                    adminResetEnabled: true,
                    adminInspectorEnabled: true,
                    buildRev: 'test-rev',
                  }),
                };
              }
              if (path === '/api/admin/inspector') {
                inspectorFetches += 1;
                return { ok: true, json: async () => currentPayload };
              }
              if (path === '/api/rpc') {
                return { ok: true, text: async () => JSON.stringify({ jsonrpc: '2.0', id: 1, result: {} }) };
              }
              throw new Error(`unexpected sidecar fetch ${path}`);
            },
          },
        },
        MutationObserver: class {
          observe() {}
          takeRecords() {
            return [];
          }
        },
        customElements: { whenDefined: async () => {} },
        getComputedStyle: () => ({ getPropertyValue: () => '' }),
        fetch: async () => ({ ok: false }),
        WebAssembly: {},
        origin: 'http://127.0.0.1',
        setTimeout,
        clearTimeout,
        AbortController,
        structuredClone,
        TextEncoder,
        TextDecoder,
        Date,
        Number,
        Array,
        Set,
        Object,
        String,
        Boolean,
        Math,
        JSON,
        Error,
        TypeError,
      };
      await vm.runInNewContext(`(async () => {\n${scriptMatch[1]}\n})()`, ctx);

      const inspectorEl = nodesById.get('admin-inspector');
      const inspectorBody = nodesById.get('inspector-body');
      const inspectorStatus = nodesById.get('inspector-status');
      const refreshBtn = nodesById.get('inspector-refresh-btn');
      assert.equal(inspectorEl.hidden, false);

      // Open inspector with null last_question -> renders "No settled question yet." inside 5 sections.
      inspectorEl.open = true;
      for (const fn of inspectorEl.listeners.get('toggle') || []) fn();
      await new Promise((r) => setTimeout(r, 90));
      assert.equal(inspectorFetches, 1);
      assert.equal(
        inspectorBody.children.filter((n) => n.tagName === 'SECTION').length,
        5,
        'inspector must preserve 5 top-level sections'
      );
      assert.ok(inspectorBody.textContent.includes('No settled question yet.'));

      // Populate multi-LP + direction up/down/flat payload and refresh.
      currentPayload = {
        ...postInsp,
        last_question: {
          prompt_id: 'st:d33.ui/1',
          prompt_en: 'Test UI diff prompt',
          activity_channel: 'sentence_production',
          outcome: 'assisted',
          score_delta: 5,
          credit_bps: 5000,
          srs_update_eligible: true,
          settled_at_ms: Date.now(),
          level_before: { level: 1, level_progress_bps: 200 },
          level_after: { level: 1, level_progress_bps: 450 },
          affected_lps: [
            {
              lp_id: 'lp:d33.a',
              label: 'あがる',
              role: 'target',
              track: 'production',
              evidence: 'unaided_correct',
              mastery_before: 'unseen',
              mastery_after: 'learning',
              stability_days_before: null,
              stability_days_after: 2.3,
              stability_delta_days: null,
              difficulty_before: null,
              difficulty_after: 5.1,
              due_at_ms_before: null,
              due_at_ms_after: Date.now() + 86_400_000,
              direction: 'up',
            },
            {
              lp_id: 'lp:d33.b',
              label: 'さがる',
              role: 'support',
              track: 'production',
              evidence: 'unaided_error',
              mastery_before: 'learning',
              mastery_after: 'learning',
              stability_days_before: 6.0,
              stability_days_after: 1.5,
              stability_delta_days: -4.5,
              difficulty_before: 5.0,
              difficulty_after: 6.2,
              due_at_ms_before: Date.now() - 3_600_000,
              due_at_ms_after: Date.now() + 600_000,
              direction: 'down',
            },
            {
              lp_id: 'lp:d33.c',
              label: 'そのまま',
              role: 'support',
              track: 'production',
              evidence: 'exposed_only',
              mastery_before: 'introduced',
              mastery_after: 'introduced',
              stability_days_before: null,
              stability_days_after: null,
              stability_delta_days: null,
              difficulty_before: null,
              difficulty_after: null,
              due_at_ms_before: null,
              due_at_ms_after: null,
              direction: 'flat',
            },
          ],
          side_effects: ['Daily new goal 8/15 -> 9/15'],
        },
      };

      // Simulate pending outbox sync while user clicks Refresh: must show sync wait message
      // without issuing a stale fetch, then auto-refresh once outbox drains.
      await kgNode.outboxStore.save('kotogram:outbox:v1:local-main', {
        outbox: [{ action_request_id: 'a1', batch_id: 'b1', card_idx: 0, prompt_id: 'p1', method: 'attempt.submit', input: 'x' }],
        lastKnownSessionRev: 1,
      });
      const fetchesBeforePendingRefresh = inspectorFetches;
      for (const fn of refreshBtn.listeners.get('click') || []) fn();
      await new Promise((r) => setTimeout(r, 80));
      assert.equal(inspectorFetches, fetchesBeforePendingRefresh, 'must not fetch stale inspector while outbox pending');
      assert.equal(inspectorStatus.textContent, 'Waiting for last answer to sync…');

      // Drain outbox -> auto-refresh kicks in, renders diff table & clears sync status!
      await kgNode.outboxStore.save('kotogram:outbox:v1:local-main', {
        outbox: [],
        lastKnownSessionRev: 2,
      });
      await new Promise((r) => setTimeout(r, 100));
      assert.equal(inspectorFetches, fetchesBeforePendingRefresh + 1);
      assert.equal(inspectorStatus.textContent, '');

      const bodyTxt = inspectorBody.textContent;
      assert.ok(bodyTxt.includes('Test UI diff prompt'));
      assert.ok(bodyTxt.includes('+5 pts'));
      assert.ok(bodyTxt.includes('Updates schedule'));
      assert.ok(bodyTxt.includes('Daily new goal 8/15 -> 9/15'));
      assert.equal(collectByClass(inspectorBody, 'insp-dir-up').length >= 1, true);
      assert.equal(collectByClass(inspectorBody, 'insp-dir-down').length, 1);
      assert.equal(collectByClass(inspectorBody, 'insp-dir-flat').length, 1);
      const regions = collectByTag(inspectorBody, 'div').filter(
        (d) => d.getAttribute('aria-label') === 'Last question LP diff'
      );
      assert.equal(regions.length, 1);
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0);
      assert.deepEqual(sidecar.kgChildPids(), []);
    }
  });

  test('D54 (1-3,5): absent profiles.json compat, POST /api/profiles zero-leak, profile switching isolates .redb + session_id, and resetStore wipes only active profile', async () => {
    const scratch = makeScratchDir('kg-d54-multi-');
    const unconfDir = join(scratch, 'unconfigured');
    const confDir = join(scratch, 'configured');
    const { mkdirSync } = await import('node:fs');
    mkdirSync(unconfDir, { recursive: true });
    mkdirSync(confDir, { recursive: true });

    // (1) Absent profiles.json -> configured: false, active: null, profiles: [], default local-main.
    const unconfToken = `d54-unconf-${randomUUID()}`;
    const unconfSidecar = await spawnSidecar({
      token: unconfToken,
      dataDir: unconfDir,
      profileId: 'local',
    });
    try {
      const noTok = await fetch(`${unconfSidecar.baseUrl}/api/profiles`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
      assert.equal(noTok.status, 401);
      const getMethod = await fetch(`${unconfSidecar.baseUrl}/api/profiles`);
      assert.equal(getMethod.status, 405);

      const profRes = await fetch(`${unconfSidecar.baseUrl}/api/profiles`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': unconfToken },
        body: '{}',
      });
      assert.equal(profRes.status, 200);
      assert.deepEqual(await profRes.json(), {
        configured: false,
        active: null,
        profiles: [],
      });

      const unconfSwitch = await fetch(`${unconfSidecar.baseUrl}/api/profiles/switch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': unconfToken },
        body: JSON.stringify({ id: 'local' }),
      });
      assert.equal(unconfSwitch.status, 400);

      const nextLocal = await unconfSidecar.rpc('session.next', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: 'local-main',
      });
      assert.equal(nextLocal.status, 200);
      assert.equal(existsSync(join(unconfDir, 'learner.redb')), true);
    } finally {
      const exitInfo = await unconfSidecar.stop();
      assert.equal(exitInfo?.code, 0);
    }

    // (2,3,5) Configured profiles.json with Alice (local) and Test (test).
    const profilesPath = join(confDir, 'profiles.json');
    writeFileSync(
      profilesPath,
      JSON.stringify(
        {
          active: 'local',
          profiles: [
            { id: 'local', name: 'Alice', db: 'learner.redb' },
            { id: 'test', name: 'Test', db: 'learner-test.redb' },
          ],
        },
        null,
        2
      ),
      'utf-8'
    );

    const token = `d54-conf-${randomUUID()}`;
    let sidecar = await spawnSidecar({
      token,
      dataDir: confDir,
      adminReset: true,
    });

    try {
      const profRes = await fetch(`${sidecar.baseUrl}/api/profiles`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: '{}',
      });
      assert.equal(profRes.status, 200);
      const profText = await profRes.text();
      assert.equal(profText.includes('.redb'), false, 'must never leak db filename');
      assert.equal(profText.includes(confDir), false, 'must never leak filesystem path');
      const profJson = JSON.parse(profText);
      assert.deepEqual(profJson, {
        configured: true,
        active: { id: 'local', name: 'Alice', session_id: 'local-main' },
        profiles: [
          { id: 'local', name: 'Alice', session_id: 'local-main' },
          { id: 'test', name: 'Test', session_id: 'test-main' },
        ],
      });

      // Play a real vocab turn on Alice (local-main).
      const aliceMode = await sidecar.rpc('session.set_mode', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: 'local-main',
        activity_mode: 'vocab_standalone',
      });
      assert.equal(aliceMode.status, 200);
      let aliceRev = aliceMode.json.result.session_rev;
      const aliceNext = await sidecar.rpc('session.next', {
        request_id: randomUUID(),
        session_rev: aliceRev,
        session_id: 'local-main',
      });
      assert.equal(aliceNext.status, 200);
      aliceRev = aliceNext.json.result.session_rev;
      const aliceCue = aliceNext.json.result.prompt.cue_code;
      const aliceAns =
        aliceCue === '[SYM:VOCAB:N5:001]'
          ? 'sym_word_a'
          : aliceCue === '[SYM:VOCAB:N5:002]'
            ? 'sym_reading_b'
            : 'sym_word_c';
      const aliceSub = await sidecar.rpc('attempt.submit', {
        request_id: randomUUID(),
        session_rev: aliceRev,
        session_id: 'local-main',
        input: aliceAns,
      });
      assert.equal(aliceSub.status, 200);
      assert.equal(aliceSub.json.result.completed, true);
      const aliceScore = aliceSub.json.result.score;
      assert.ok(aliceScore > 0);
      assert.equal(existsSync(join(confDir, 'learner.redb')), true);
      assert.equal(existsSync(join(confDir, 'learner-test.redb')), false);

      // Auth check on /api/profiles/switch.
      const unauthSwitch = await fetch(`${sidecar.baseUrl}/api/profiles/switch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: 'test' }),
      });
      assert.equal(unauthSwitch.status, 401);

      // Switch to Test -> fresh learner-test.redb, rev 0, score 0.
      const switchToTest = await fetch(`${sidecar.baseUrl}/api/profiles/switch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ id: 'test' }),
      });
      assert.equal(switchToTest.status, 200);
      const switchTestText = await switchToTest.text();
      assert.equal(switchTestText.includes('.redb'), false);
      assert.equal(switchTestText.includes(confDir), false);
      assert.deepEqual(JSON.parse(switchTestText), {
        ok: true,
        active: { id: 'test', name: 'Test', session_id: 'test-main' },
      });

      const testResume = await sidecar.rpc('session.resume', { session_id: 'test-main' });
      assert.equal(testResume.status, 200);
      assert.equal(testResume.json.result.session_rev, 0);
      assert.equal(testResume.json.result.score, 0);
      assert.equal(existsSync(join(confDir, 'learner-test.redb')), true);

      // Advance Test by 1 turn so learner-test.redb has non-zero rev.
      const testNext = await sidecar.rpc('session.next', {
        request_id: randomUUID(),
        session_rev: 0,
        session_id: 'test-main',
      });
      assert.equal(testNext.status, 200);
      assert.equal(testNext.json.result.session_rev, 1);

      // Verify profiles.json persisted active='test' atomically (no leftover .tmp files).
      const persisted = JSON.parse(readFileSync(profilesPath, 'utf-8'));
      assert.equal(persisted.active, 'test');
      assert.equal(
        readdirSync(confDir).some((n) => n.endsWith('.tmp')),
        false
      );

      // Restart sidecar and verify startup initializes with active='test' from profiles.json.
      const stop1 = await sidecar.stop();
      assert.equal(stop1?.code, 0);
      sidecar = await spawnSidecar({ token, dataDir: confDir, adminReset: true });

      const afterRestartProf = await fetch(`${sidecar.baseUrl}/api/profiles`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: '{}',
      });
      assert.equal(afterRestartProf.status, 200);
      assert.equal((await afterRestartProf.json()).active.id, 'test');

      const testInsp = await fetch(`${sidecar.baseUrl}/api/admin/inspector`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({}),
      });
      assert.equal(testInsp.status, 200);
      assert.equal((await testInsp.json()).ok, true);

      // (5) Admin reset while Test is active wipes ONLY learner-test.redb, leaving Alice's learner.redb intact!
      const aliceBytesBefore = readFileSync(join(confDir, 'learner.redb'));
      const resetTestRes = await fetch(`${sidecar.baseUrl}/api/admin/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ confirm: true }),
      });
      assert.equal(resetTestRes.status, 200);
      assert.equal(existsSync(join(confDir, 'learner-test.redb')), false);
      assert.equal(existsSync(join(confDir, 'learner.redb')), true);
      assert.equal(
        Buffer.compare(readFileSync(join(confDir, 'learner.redb')), aliceBytesBefore),
        0
      );

      // Test is back at rev 0.
      const testAfterReset = await sidecar.rpc('session.resume', { session_id: 'test-main' });
      assert.equal(testAfterReset.json.result.session_rev, 0);

      // Switch back to Alice -> Alice's score & prompt completion are completely intact!
      const switchBackAlice = await fetch(`${sidecar.baseUrl}/api/profiles/switch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ id: 'local' }),
      });
      assert.equal(switchBackAlice.status, 200);
      const aliceSummary = await sidecar.rpc('profile.summary', {});
      assert.equal(aliceSummary.status, 200);
      assert.equal(aliceSummary.json.result.vocab_standalone_completed_count, 1);
      assert.equal(aliceSummary.json.result.score, aliceScore);
      const aliceResume = await sidecar.rpc('session.resume', { session_id: 'local-main' });
      assert.equal(aliceResume.status, 200);
      assert.equal(aliceResume.json.result.session_rev, 3);
      assert.equal(aliceResume.json.result.score, aliceScore);
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0);
      assert.deepEqual(findDirectChildPids(process.pid), []);
    }
  });

  test('D54 (4): path-traversal / invalid id / invalid db / invalid name rejection and switchProfile in-flight drain', async () => {
    const scratch = makeScratchDir('kg-d54-security-');
    const dataDir = join(scratch, 'data');
    const { mkdirSync } = await import('node:fs');
    mkdirSync(dataDir, { recursive: true });

    // 1. Direct bridge & registry validation rejections.
    for (const badDb of [
      '../evil.redb',
      'learner-../evil.redb',
      '/tmp/learner.redb',
      'learner.sqlite',
      'other.redb',
      'learner-UPPER.redb',
      '',
    ]) {
      assert.throws(
        () => new KgRpcBridge({ binaryPath: KG_BIN, dataDir, profileId: 'local', dbFile: badDb }),
        /Invalid profile db|escapes/
      );
    }
    for (const badId of ['', '../etc', 'UPPER', '-leading', 'a'.repeat(33), 'bad/id']) {
      assert.throws(
        () => new KgRpcBridge({ binaryPath: KG_BIN, dataDir, profileId: badId }),
        /Invalid profile id/
      );
    }

    // Invalid profiles.json payloads rejected by loadProfilesRegistry and fail-closed on main.mjs startup.
    const profilesPath = join(dataDir, 'profiles.json');
    const invalidConfigs = [
      { active: 'local', profiles: [] },
      { active: 'missing', profiles: [{ id: 'local', name: 'Alice', db: 'learner.redb' }] },
      { active: 'local', profiles: [{ id: 'local', name: 'Alice', db: '../escape.redb' }] },
      { active: 'local', profiles: [{ id: 'BadId', name: 'Alice', db: 'learner.redb' }] },
      { active: 'local', profiles: [{ id: 'local', name: '   ', db: 'learner.redb' }] },
      { active: 'local', profiles: [{ id: 'local', name: 'A'.repeat(65), db: 'learner.redb' }] },
      {
        active: 'local',
        profiles: [
          { id: 'local', name: 'Alice', db: 'learner.redb' },
          { id: 'bob', name: 'Bob', db: 'learner.redb' },
        ],
      },
      {
        active: 'local',
        profiles: [
          { id: 'local', name: 'Alice', db: 'learner.redb' },
          { id: 'local', name: 'Alice 2', db: 'learner-two.redb' },
        ],
      },
    ];
    for (const cfg of invalidConfigs) {
      writeFileSync(profilesPath, JSON.stringify(cfg), 'utf-8');
      assert.throws(() => loadProfilesRegistry(dataDir));
    }

    // main.mjs refuses to start when profiles.json has path traversal.
    writeFileSync(
      profilesPath,
      JSON.stringify({
        active: 'local',
        profiles: [{ id: 'local', name: 'Alice', db: '../evil.redb' }],
      }),
      'utf-8'
    );
    const badBoot = await runMainExpectFailure({
      ANTIGRAVITY_SIDECAR_UI_TOKEN: 'd54-bad-boot',
      ANTIGRAVITY_EXECUTABLE_DATA_DIR: dataDir,
    });
    assert.equal(badBoot.code, 1);
    assert.match(badBoot.stderr, /Invalid profiles\.json/);

    // 2. HTTP 400 / 404 checks on POST /api/profiles/switch.
    writeFileSync(
      profilesPath,
      JSON.stringify({
        active: 'local',
        profiles: [
          { id: 'local', name: 'Alice', db: 'learner.redb' },
          { id: 'test', name: 'Test', db: 'learner-test.redb' },
        ],
      }),
      'utf-8'
    );
    const token = `d54-sec-${randomUUID()}`;
    const sidecar = await spawnSidecar({ token, dataDir });
    try {
      for (const badBody of [{}, { id: '' }, { id: '../etc' }, { id: 'UPPER' }, { id: 'a'.repeat(33) }]) {
        const res = await fetch(`${sidecar.baseUrl}/api/profiles/switch`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
          body: JSON.stringify(badBody),
        });
        assert.equal(res.status, 400, `expected 400 for ${JSON.stringify(badBody)}`);
      }
      const unknownRes = await fetch(`${sidecar.baseUrl}/api/profiles/switch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Sidecar-Token': token },
        body: JSON.stringify({ id: 'unknown-user' }),
      });
      assert.equal(unknownRes.status, 404);
    } finally {
      const exitInfo = await sidecar.stop();
      assert.equal(exitInfo?.code, 0);
    }

    // 3. Bridge switchProfile() drains in-flight/queued RPCs cleanly before closing child and switching.
    const stubBin = join(scratch, 'profile-delay-kg.mjs');
    writeFileSync(
      stubBin,
      `#!${process.execPath}
import { createInterface } from 'node:readline';
const rl = createInterface({ input: process.stdin });
const profile = process.env.KOTOGRAM_PROFILE_ID;
rl.on('line', (line) => {
  if (!line.trim()) return;
  const req = JSON.parse(line);
  setTimeout(() => {
    process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { profile, tag: req.params?.tag } }) + '\\n');
  }, Number(req.params?.delayMs || 0));
});
`
    );
    chmodSync(stubBin, 0o755);
    const bridgeDir = join(scratch, 'bridge-drain');
    const bridge = new KgRpcBridge({
      binaryPath: stubBin,
      dataDir: bridgeDir,
      profileId: 'local',
      dbFile: 'learner.redb',
      shutdownGraceMs: 100,
    });
    try {
      const p1 = bridge.call('profile.summary', { delayMs: 80, tag: 'old-1' });
      const p2 = bridge.call('profile.summary', { delayMs: 40, tag: 'old-2' });
      const sw = bridge.switchProfile({ profileId: 'test', dbFile: 'learner-test.redb' });
      const p3 = bridge.call('profile.summary', { delayMs: 10, tag: 'new-1' });

      const [r1, r2, , r3] = await Promise.all([p1, p2, sw, p3]);
      assert.equal(r1.result.profile, 'local');
      assert.equal(r1.result.tag, 'old-1');
      assert.equal(r2.result.profile, 'local');
      assert.equal(r2.result.tag, 'old-2');
      assert.equal(r3.result.profile, 'test');
      assert.equal(r3.result.tag, 'new-1');

      await assert.rejects(
        bridge.switchProfile({ profileId: 'bad', dbFile: '../evil.redb' }),
        /Invalid profile db/
      );

      // 4. Queued concurrent resetStore() + switchProfile() serialize cleanly without overlapping.
      const order = [];
      const rA = bridge.resetStore().then(() => order.push('reset-1'));
      const rB = bridge.resetStore().then(() => order.push('reset-2'));
      const swB = bridge
        .switchProfile({ profileId: 'local', dbFile: 'learner.redb' })
        .then(() => order.push('switch'));
      await Promise.all([rA, rB, swB]);
      assert.equal(order.length, 3);
      const afterConcurrent = await bridge.call('profile.summary', { delayMs: 5, tag: 'post' });
      assert.equal(afterConcurrent.result.profile, 'local');
      assert.equal(afterConcurrent.result.tag, 'post');
    } finally {
      await bridge.close();
    }

    // 5. Symlink rejection across profiles.json and learner-*.redb (existing, dangling, and atomic save).
    const symDir = join(scratch, 'symlink-checks');
    const outsideDir = join(scratch, 'outside');
    mkdirSync(symDir, { recursive: true });
    mkdirSync(outsideDir, { recursive: true });
    const outsideTarget = join(outsideDir, 'secret.redb');
    writeFileSync(outsideTarget, Buffer.from('outside-secret'));

    const outsideProfiles = join(outsideDir, 'profiles.json');
    writeFileSync(
      outsideProfiles,
      JSON.stringify({
        active: 'local',
        profiles: [{ id: 'local', name: 'Alice', db: 'learner.redb' }],
      }),
      'utf-8'
    );

    const symProfilesPath = join(symDir, 'profiles.json');
    symlinkSync(outsideProfiles, symProfilesPath);
    assert.throws(() => loadProfilesRegistry(symDir), /symbolic link/);
    assert.throws(
      () =>
        saveProfilesRegistryAtomic(symDir, {
          active: 'local',
          profiles: [{ id: 'local', name: 'Alice', db: 'learner.redb' }],
        }),
      /symbolic link/
    );
    const symBoot = await runMainExpectFailure({
      ANTIGRAVITY_SIDECAR_UI_TOKEN: 'd54-sym-boot',
      ANTIGRAVITY_EXECUTABLE_DATA_DIR: symDir,
    });
    assert.equal(symBoot.code, 1);
    assert.match(symBoot.stderr, /Invalid profiles\.json/);
    rmSync(symProfilesPath, { force: true });

    // Dangling symlink for profiles.json must also be rejected.
    symlinkSync(join(outsideDir, 'does-not-exist.json'), symProfilesPath);
    assert.throws(() => loadProfilesRegistry(symDir), /symbolic link/);
    rmSync(symProfilesPath, { force: true });

    // Symlinked learner-*.redb (pointing outside and dangling) rejected by validateDbFile, KgRpcBridge, switchProfile, and resetStore.
    const symDbPath = join(symDir, 'learner-sym.redb');
    symlinkSync(outsideTarget, symDbPath);
    assert.throws(() => validateDbFile(symDir, 'learner-sym.redb'), /symbolic link/);
    assert.throws(
      () => new KgRpcBridge({ binaryPath: KG_BIN, dataDir: symDir, profileId: 'sym', dbFile: 'learner-sym.redb' }),
      /symbolic link/
    );
    const symBridge = new KgRpcBridge({
      binaryPath: KG_BIN,
      dataDir: symDir,
      profileId: 'local',
      dbFile: 'learner.redb',
    });
    try {
      await assert.rejects(
        symBridge.switchProfile({ profileId: 'sym', dbFile: 'learner-sym.redb' }),
        /symbolic link/
      );
      rmSync(symDbPath, { force: true });
      symlinkSync(join(outsideDir, 'dangling.redb'), symDbPath);
      await assert.rejects(
        symBridge.switchProfile({ profileId: 'sym', dbFile: 'learner-sym.redb' }),
        /symbolic link/
      );
      rmSync(symDbPath, { force: true });

      // Planted symlink after startup is rejected on resetStore() and subsequent RPC spawn.
      symlinkSync(outsideTarget, join(symDir, 'learner.redb'));
      await assert.rejects(symBridge.resetStore(), /symbolic link/);
      await assert.rejects(symBridge.call('profile.summary', {}), /symbolic link/);
    } finally {
      await symBridge.close();
    }
  });

  test('D54 UI: greeting bar visibility, XSS-safe textContent, admin safety label, and profile switch reload', async () => {
    const html = readFileSync(SIDECAR_INDEX_HTML, 'utf8');
    const scriptMatch = html.match(/<script type="module">\n([\s\S]*?)<\/script>\s*<\/body>/);
    assert.ok(scriptMatch, 'index.html inline module script must be present');

    class UiNode {
      constructor(tag, id = '') {
        this.tagName = String(tag).toUpperCase();
        this.id = id;
        this.children = [];
        this.attrs = new Map();
        this.listeners = new Map();
        this.dataset = {};
        this.hidden = false;
        this.open = false;
        this.disabled = false;
        this.value = '';
        this.className = '';
        this._text = '';
        this.shadowRoot = null;
      }
      get textContent() {
        return this.children.length > 0
          ? this.children.map((c) => c.textContent ?? '').join('')
          : this._text;
      }
      set textContent(v) {
        this._text = String(v ?? '');
        this.children = [];
      }
      set innerHTML(_v) {
        throw new Error('innerHTML must never be assigned in profile UI');
      }
      setAttribute(k, v) {
        this.attrs.set(k, String(v));
      }
      getAttribute(k) {
        return this.attrs.has(k) ? this.attrs.get(k) : null;
      }
      addEventListener(type, fn) {
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(fn);
      }
      append(...kids) {
        for (const k of kids) {
          this.children.push(typeof k === 'string' ? { textContent: k } : k);
        }
      }
      replaceChildren(...kids) {
        this._text = '';
        this.children = [];
        this.append(...kids);
      }
    }

    async function bootUi({ profilesResponse, switchResponse = { ok: true, status: 200, body: { ok: true } }, flushSpy = null }) {
      const nodesById = new Map([
        ['profile-bar', new UiNode('header', 'profile-bar')],
        ['profile-greeting', new UiNode('span', 'profile-greeting')],
        ['profile-select', new UiNode('select', 'profile-select')],
        ['kotogram-play', new UiNode('kg-play', 'kotogram-play')],
        ['check-entry-btn', new UiNode('button', 'check-entry-btn')],
        ['admin-bar', new UiNode('footer', 'admin-bar')],
        ['admin-rev', new UiNode('span', 'admin-rev')],
        ['admin-reset-btn', new UiNode('button', 'admin-reset-btn')],
        ['admin-confirm-btn', new UiNode('button', 'admin-confirm-btn')],
        ['admin-cancel-btn', new UiNode('button', 'admin-cancel-btn')],
        ['admin-status', new UiNode('span', 'admin-status')],
        ['admin-inspector', new UiNode('details', 'admin-inspector')],
        ['inspector-body', new UiNode('div', 'inspector-body')],
        ['inspector-status', new UiNode('span', 'inspector-status')],
        ['inspector-refresh-btn', new UiNode('button', 'inspector-refresh-btn')],
      ]);
      // Reflect initial hidden attributes from index.html.
      nodesById.get('profile-bar').hidden = true;
      nodesById.get('profile-select').hidden = true;
      nodesById.get('admin-confirm-btn').textContent = 'Confirm reset';

      const kgNode = nodesById.get('kotogram-play');
      if (flushSpy) {
        kgNode.flushOutbox = flushSpy;
      }
      let reloaded = 0;
      const calls = [];
      const ctx = {
        document: {
          documentElement: new UiNode('html'),
          getElementById: (id) => nodesById.get(id) ?? null,
          createElement: (tag) => new UiNode(tag),
        },
        window: {
          location: {
            reload: () => {
              reloaded += 1;
            },
          },
          sidecar: {
            fetch: async (path, init = {}) => {
              const body = init.body ? JSON.parse(init.body) : {};
              calls.push({ path, body });
              if (path === '/api/profiles') {
                return { ok: true, json: async () => profilesResponse };
              }
              if (path === '/api/profiles/switch') {
                return {
                  ok: switchResponse.ok,
                  status: switchResponse.status,
                  json: async () => switchResponse.body,
                };
              }
              if (path === '/api/admin/capabilities') {
                return {
                  ok: true,
                  json: async () => ({
                    adminResetEnabled: true,
                    adminInspectorEnabled: true,
                    buildRev: 'rev-1',
                  }),
                };
              }
              if (path === '/api/admin/inspector') {
                return { ok: true, json: async () => ({ ok: true, last_question: null }) };
              }
              if (path === '/api/rpc') {
                return { ok: true, text: async () => JSON.stringify({ jsonrpc: '2.0', id: 1, result: {} }) };
              }
              throw new Error(`unexpected fetch ${path}`);
            },
          },
        },
        MutationObserver: class {
          observe() {}
          takeRecords() {
            return [];
          }
        },
        customElements: { whenDefined: async () => {} },
        getComputedStyle: () => ({ getPropertyValue: () => '' }),
        fetch: async () => ({ ok: false }),
        WebAssembly: {},
        origin: 'http://127.0.0.1',
        setTimeout,
        clearTimeout,
        AbortController,
        structuredClone,
        TextEncoder,
        TextDecoder,
        Date,
        Number,
        Array,
        Set,
        Object,
        String,
        Boolean,
        Math,
        JSON,
        Error,
        TypeError,
      };
      await vm.runInNewContext(`(async () => {\n${scriptMatch[1]}\n})()`, ctx);
      return { nodesById, calls, getReloaded: () => reloaded };
    }

    // 1. Unconfigured -> greeting bar stays hidden, session-id is local-main, default Confirm reset.
    const unconfUi = await bootUi({
      profilesResponse: { configured: false, active: null, profiles: [] },
    });
    assert.equal(unconfUi.nodesById.get('profile-bar').hidden, true);
    assert.equal(unconfUi.nodesById.get('kotogram-play').getAttribute('session-id'), 'local-main');
    assert.equal(unconfUi.nodesById.get('admin-confirm-btn').textContent, 'Confirm reset');

    // 2. Configured single profile -> greeting bar visible, <select> hidden.
    const singleUi = await bootUi({
      profilesResponse: {
        configured: true,
        active: { id: 'local', name: 'Alice', session_id: 'local-main' },
        profiles: [{ id: 'local', name: 'Alice', session_id: 'local-main' }],
      },
    });
    assert.equal(singleUi.nodesById.get('profile-bar').hidden, false);
    assert.equal(singleUi.nodesById.get('profile-greeting').textContent, 'Welcome back, Alice');
    assert.equal(singleUi.nodesById.get('profile-select').hidden, true);

    // 3. Configured two profiles -> greeting via textContent (XSS-safe), admin safety label, inspector uses active session_id, switch flushes + reloads.
    let flushCalls = 0;
    const multiUi = await bootUi({
      profilesResponse: {
        configured: true,
        active: { id: 'test', name: '<Test>', session_id: 'test-main' },
        profiles: [
          { id: 'local', name: 'Alice', session_id: 'local-main' },
          { id: 'test', name: '<Test>', session_id: 'test-main' },
        ],
      },
      flushSpy: async () => {
        flushCalls += 1;
      },
    });
    assert.equal(multiUi.nodesById.get('profile-bar').hidden, false);
    assert.equal(multiUi.nodesById.get('profile-greeting').textContent, 'Welcome back, <Test>');
    assert.equal(multiUi.nodesById.get('profile-select').hidden, false);
    assert.equal(multiUi.nodesById.get('profile-select').children.length, 2);
    assert.equal(multiUi.nodesById.get('profile-select').value, 'test');
    assert.equal(multiUi.nodesById.get('kotogram-play').getAttribute('session-id'), 'test-main');
    assert.equal(
      multiUi.nodesById.get('admin-confirm-btn').textContent,
      'Confirm reset (<Test>)'
    );

    // Click reset -> status names active profile.
    for (const fn of multiUi.nodesById.get('admin-reset-btn').listeners.get('click') || []) fn();
    assert.equal(multiUi.nodesById.get('admin-status').textContent, 'Reset progress for <Test>?');

    // Open inspector -> passes test-main instead of hardcoded local-main.
    const inspEl = multiUi.nodesById.get('admin-inspector');
    inspEl.open = true;
    for (const fn of inspEl.listeners.get('toggle') || []) fn();
    await new Promise((r) => setTimeout(r, 80));
    const inspCall = multiUi.calls.find((c) => c.path === '/api/admin/inspector');
    assert.deepEqual(inspCall?.body, { session_id: 'test-main' });

    // Switch to 'local' -> flushes outbox, calls /api/profiles/switch, reloads.
    const sel = multiUi.nodesById.get('profile-select');
    sel.value = 'local';
    for (const fn of sel.listeners.get('change') || []) await fn();
    assert.equal(flushCalls, 1);
    const swCall = multiUi.calls.find((c) => c.path === '/api/profiles/switch');
    assert.deepEqual(swCall?.body, { id: 'local' });
    assert.equal(multiUi.getReloaded(), 1);

    // 4. Failed switch re-enables <select> and restores active selection without reload.
    const failUi = await bootUi({
      profilesResponse: {
        configured: true,
        active: { id: 'local', name: 'Alice', session_id: 'local-main' },
        profiles: [
          { id: 'local', name: 'Alice', session_id: 'local-main' },
          { id: 'test', name: 'Test', session_id: 'test-main' },
        ],
      },
      switchResponse: { ok: false, status: 500, body: { ok: false } },
    });
    const failSel = failUi.nodesById.get('profile-select');
    failSel.value = 'test';
    for (const fn of failSel.listeners.get('change') || []) await fn();
    assert.equal(failSel.disabled, false);
    assert.equal(failSel.value, 'local');
    assert.equal(failUi.getReloaded(), 0);
  });
});
