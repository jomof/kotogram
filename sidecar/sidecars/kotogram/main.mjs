/**
 * @fileoverview Minimal Node.js Sidecar SDK bridge for Kotogram.
 *
 * Security & architecture invariants:
 * 1. Zero game logic in Node — all state, grading, and scheduling live in pure-Rust `kg rpc`.
 * 2. Fail-closed token check on startup: `sidecar_sdk`'s `SidecarApp.#validateToken` fails open
 *    when `ANTIGRAVITY_SIDECAR_UI_TOKEN` is unset, so we refuse to boot without a non-empty token.
 * 3. All private JSON-RPC calls (including read-only `profile.summary` and `session.resume`)
 *    traverse `POST /api/rpc` because Node `SidecarApp` skips token checks on `GET`.
 * 4. Learner state is persisted strictly under `ANTIGRAVITY_EXECUTABLE_DATA_DIR`, never in `$HOME`
 *    or any Git repository.
 *
 * Verification status: UNVERIFIED in a live Jetski/Antigravity host (see `sidecar/README.md`).
 */

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SidecarApp, Response } from 'sidecar_sdk';

import { ALLOWED_RPC_METHODS, KgRpcBridge } from './rpc_bridge.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));

// Fail closed: never allow SidecarApp to serve POST routes unauthenticated.
const uiToken = (process.env.ANTIGRAVITY_SIDECAR_UI_TOKEN || '').trim();
if (!uiToken) {
  console.error(
    '[kotogram-sidecar] Refusing to start: ANTIGRAVITY_SIDECAR_UI_TOKEN is unset or empty.'
  );
  process.exit(1);
}

const dataDir = (process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR || '').trim();
if (!dataDir) {
  console.error(
    '[kotogram-sidecar] Refusing to start: ANTIGRAVITY_EXECUTABLE_DATA_DIR is unset.'
  );
  process.exit(1);
}

// Read static frontend assets once at startup (required by Jetski reload/marketplace guidance).
const INDEX_HTML = readFileSync(join(__dirname, 'index.html'), 'utf-8');
const STYLES_CSS = readFileSync(join(__dirname, 'styles.css'), 'utf-8');

const bridge = new KgRpcBridge({
  binaryPath: process.env.KOTOGRAM_BIN || undefined,
  dataDir,
  profileId: process.env.KOTOGRAM_PROFILE_ID || 'local',
});

const app = new SidecarApp();

// Static AuxPane shell and stylesheet (non-sensitive assets).
app.page('/', () => INDEX_HTML);

app.api(
  '/styles.css',
  () => new Response(STYLES_CSS, { contentType: 'text/css; charset=utf-8' }),
  'GET'
);

// POST-only JSON-RPC 2.0 proxy: SidecarApp validates X-Sidecar-Token on every POST request.
app.api(
  '/api/rpc',
  async (data) => {
    const method = data?.method;
    const params = data?.params ?? {};

    if (typeof method !== 'string' || !ALLOWED_RPC_METHODS.has(method)) {
      return new Response(
        JSON.stringify({
          jsonrpc: '2.0',
          id: null,
          error: {
            code: -32601,
            message: `Method not allowlisted by sidecar bridge: ${String(method)}`,
          },
        }),
        { contentType: 'application/json; charset=utf-8', status: 400 }
      );
    }

    try {
      const rpcResponse = await bridge.call(method, params);
      return rpcResponse;
    } catch (err) {
      return new Response(
        JSON.stringify({
          jsonrpc: '2.0',
          id: null,
          error: {
            code: -32005,
            message: `Bridge transport error: ${err.message}`,
          },
        }),
        { contentType: 'application/json; charset=utf-8', status: 502 }
      );
    }
  },
  'POST'
);

// POST-only non-sensitive bridge readiness status (never returns private learner data).
app.api('/api/bridge-status', () => bridge.status(), 'POST');

async function shutdown(signal) {
  console.log(`[kotogram-sidecar] Received ${signal}, closing bridge and HTTP server...`);
  bridge.close();
  await app.close();
  process.exit(0);
}

process.on('SIGINT', () => void shutdown('SIGINT'));
process.on('SIGTERM', () => void shutdown('SIGTERM'));

await app.run();
