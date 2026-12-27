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
const KG_PLAY_JS = readFileSync(join(__dirname, 'kg-play.js'), 'utf-8');

const bridge = new KgRpcBridge({
  binaryPath: process.env.KOTOGRAM_BIN || undefined,
  dataDir,
  profileId: process.env.KOTOGRAM_PROFILE_ID || 'local',
  packPath: (process.env.KOTOGRAM_PACK || '').trim() || undefined,
});

const app = new SidecarApp();

// Static AuxPane shell and stylesheet (non-sensitive assets).
app.page('/', () => INDEX_HTML);

app.api(
  '/styles.css',
  () => new Response(STYLES_CSS, { contentType: 'text/css; charset=utf-8' }),
  'GET'
);

app.api(
  '/kg-play.js',
  () => new Response(KG_PLAY_JS, { contentType: 'application/javascript; charset=utf-8' }),
  'GET'
);

function isPlainObject(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function isValidRpcId(value) {
  return (
    value === null ||
    typeof value === 'string' ||
    (typeof value === 'number' && Number.isFinite(value))
  );
}

function jsonRpcErrorResponse(id, code, message, status) {
  return new Response(
    JSON.stringify({
      jsonrpc: '2.0',
      id,
      error: { code, message },
    }),
    { contentType: 'application/json; charset=utf-8', status }
  );
}

// POST-only JSON-RPC 2.0 proxy: SidecarApp validates X-Sidecar-Token on every POST request.
app.api(
  '/api/rpc',
  async (data) => {
    if (!isPlainObject(data)) {
      return jsonRpcErrorResponse(null, -32600, 'Invalid Request: expected JSON object', 400);
    }

    const hasId = Object.prototype.hasOwnProperty.call(data, 'id');
    if (hasId && !isValidRpcId(data.id)) {
      return jsonRpcErrorResponse(
        null,
        -32600,
        'Invalid Request: JSON-RPC id must be a string, number, or null',
        400
      );
    }
    const responseId = hasId ? data.id : null;

    if (data.jsonrpc !== '2.0') {
      return jsonRpcErrorResponse(
        responseId,
        -32600,
        "Invalid Request: jsonrpc must be '2.0'",
        400
      );
    }

    const method = data.method;
    if (typeof method !== 'string') {
      return jsonRpcErrorResponse(
        responseId,
        -32600,
        'Invalid Request: method must be a string',
        400
      );
    }

    if (!ALLOWED_RPC_METHODS.has(method)) {
      return jsonRpcErrorResponse(
        responseId,
        -32601,
        `Method not allowlisted by sidecar bridge: ${method}`,
        400
      );
    }

    const hasParams = Object.prototype.hasOwnProperty.call(data, 'params');
    if (hasParams && data.params !== undefined && !isPlainObject(data.params)) {
      return jsonRpcErrorResponse(
        responseId,
        -32602,
        'Invalid params: expected a plain JSON object',
        400
      );
    }
    const params = hasParams && data.params !== undefined ? data.params : {};

    try {
      const rpcResponse = await bridge.call(method, params);
      if (!isPlainObject(rpcResponse)) {
        return jsonRpcErrorResponse(
          responseId,
          -32005,
          'Bridge transport error: invalid JSON-RPC response from child',
          502
        );
      }
      return {
        ...rpcResponse,
        jsonrpc: '2.0',
        id: responseId,
      };
    } catch (err) {
      if (err && err.code === -32602) {
        return jsonRpcErrorResponse(responseId, -32602, err.message, 400);
      }
      return jsonRpcErrorResponse(
        responseId,
        -32005,
        `Bridge transport error: ${err?.message || 'unknown error'}`,
        502
      );
    }
  },
  'POST'
);

// POST-only non-sensitive bridge readiness status (never returns private learner data).
app.api('/api/bridge-status', () => bridge.status(), 'POST');

let shutdownPromise = null;

function shutdown(signal) {
  if (shutdownPromise) return shutdownPromise;
  console.log(`[kotogram-sidecar] Received ${signal}, closing bridge and HTTP server...`);
  shutdownPromise = Promise.allSettled([bridge.close(), app.close()]).then(() => {
    process.exit(0);
  });
  return shutdownPromise;
}

process.on('SIGINT', () => void shutdown('SIGINT'));
process.on('SIGTERM', () => void shutdown('SIGTERM'));

await app.run();
