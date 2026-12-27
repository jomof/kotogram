/**
 * @fileoverview Zero-game-logic stdio JSON-RPC 2.0 bridge to the packaged `kg rpc` child.
 *
 * Verification status: UNVERIFIED in a live Jetski/Antigravity host runtime.
 * Child-process spawning, `sidecar_sdk` integration, and sandbox denials MUST be
 * exercised end-to-end once the packaged `kg` binary and host Node runtime are available.
 */

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));

/** Strict allowlist matching Kotogram's frozen JSON-RPC 2.0 surface (`kg-rpc`). */
export const ALLOWED_RPC_METHODS = new Set([
  'session.next',
  'attempt.apply',
  'attempt.submit',
  'session.hint',
  'session.give_up',
  'session.resume',
  'feedback.submit',
  'profile.summary',
]);

const DEFAULT_TIMEOUT_MS = 10_000;
const MAX_PENDING_REQUESTS = 32;

export class KgRpcBridge {
  #binaryPath;
  #dbPath;
  #profileId;
  #timeoutMs;
  #child = null;
  #readline = null;
  #nextId = 1;
  #pending = new Map();
  #closing = false;
  #lastError = null;
  #spawnCount = 0;

  constructor({
    binaryPath,
    dataDir,
    profileId = 'local',
    timeoutMs = DEFAULT_TIMEOUT_MS,
  }) {
    if (!dataDir || !String(dataDir).trim()) {
      throw new Error(
        'dataDir (ANTIGRAVITY_EXECUTABLE_DATA_DIR) is required; refusing to store private learner state outside sidecar data dir'
      );
    }
    // Default packaged binary path inside `${PLUGIN_ROOT}/bin/kg` (readable in default sandbox).
    const pluginRoot = resolve(__dirname, '..', '..');
    this.#binaryPath = binaryPath || join(pluginRoot, 'bin', 'kg');
    this.#dbPath = join(resolve(dataDir), 'learner.redb');
    this.#profileId = String(profileId);
    this.#timeoutMs = timeoutMs;
  }

  status() {
    return {
      childRunning: Boolean(this.#child && this.#child.exitCode === null && !this.#child.killed),
      binaryPath: this.#binaryPath,
      binaryPresent: existsSync(this.#binaryPath),
      dbPath: this.#dbPath,
      pendingRequests: this.#pending.size,
      spawnCount: this.#spawnCount,
      lastError: this.#lastError,
      hostSpawnRoundTrip: 'UNVERIFIED',
    };
  }

  /**
   * Forward one allowlisted JSON-RPC 2.0 call to the `kg rpc` child process.
   * Performs zero game logic, zero grading, and injects no client-supplied clock/grade fields.
   */
  call(method, params = {}) {
    if (typeof method !== 'string' || !ALLOWED_RPC_METHODS.has(method)) {
      return Promise.reject(new Error(`RPC method not allowlisted: ${String(method)}`));
    }
    if (params !== null && (typeof params !== 'object' || Array.isArray(params))) {
      return Promise.reject(new Error('JSON-RPC params must be a JSON object'));
    }
    if (this.#pending.size >= MAX_PENDING_REQUESTS) {
      return Promise.reject(new Error('Too many in-flight JSON-RPC requests'));
    }

    try {
      this.#ensureStarted();
    } catch (err) {
      return Promise.reject(err);
    }

    const id = this.#nextId++;
    const envelope = {
      jsonrpc: '2.0',
      id,
      method,
      params: params || {},
    };

    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.#pending.delete(id);
        rejectPromise(new Error(`kg rpc timeout after ${this.#timeoutMs}ms for ${method}`));
      }, this.#timeoutMs);

      this.#pending.set(id, {
        resolve: resolvePromise,
        reject: rejectPromise,
        timer,
      });

      const line = `${JSON.stringify(envelope)}\n`;
      this.#child.stdin.write(line, 'utf-8', (writeErr) => {
        if (writeErr) {
          const entry = this.#pending.get(id);
          if (entry) {
            clearTimeout(entry.timer);
            this.#pending.delete(id);
            entry.reject(new Error(`Failed writing to kg rpc stdin: ${writeErr.message}`));
          }
        }
      });
    });
  }

  close() {
    this.#closing = true;
    this.#failAllPending(new Error('kg rpc bridge shutting down'));
    if (this.#readline) {
      this.#readline.close();
      this.#readline = null;
    }
    if (this.#child && this.#child.exitCode === null) {
      this.#child.kill('SIGTERM');
    }
    this.#child = null;
  }

  #ensureStarted() {
    if (this.#child && this.#child.exitCode === null && !this.#child.killed) {
      return;
    }
    if (!existsSync(this.#binaryPath)) {
      const msg = `Packaged kg binary not found at ${this.#binaryPath}`;
      this.#lastError = msg;
      throw new Error(msg);
    }

    // Minimal child environment: do not forward ANTIGRAVITY_SIDECAR_UI_TOKEN or host secrets.
    const childEnv = {
      PATH: process.env.PATH || '',
      LANG: process.env.LANG || 'C.UTF-8',
      KOTOGRAM_PROFILE_ID: this.#profileId,
    };

    const child = spawn(
      this.#binaryPath,
      ['rpc', '--db', this.#dbPath, '--profile', this.#profileId],
      {
        stdio: ['pipe', 'pipe', 'pipe'],
        shell: false,
        env: childEnv,
      }
    );

    this.#child = child;
    this.#spawnCount += 1;
    this.#lastError = null;

    const rl = createInterface({
      input: child.stdout,
      crlfDelay: Infinity,
    });
    this.#readline = rl;

    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let parsed;
      try {
        parsed = JSON.parse(trimmed);
      } catch (err) {
        this.#lastError = `Invalid JSON line from kg rpc stdout: ${err.message}`;
        return;
      }
      const entry = this.#pending.get(parsed.id);
      if (!entry) return;
      clearTimeout(entry.timer);
      this.#pending.delete(parsed.id);
      entry.resolve(parsed);
    });

    child.stderr.on('data', (chunk) => {
      const text = chunk.toString('utf-8').trim();
      if (text) {
        console.error(`[kotogram-sidecar][kg-rpc stderr] ${text}`);
      }
    });

    child.on('error', (err) => {
      this.#lastError = `Failed to spawn kg rpc: ${err.message}`;
      this.#child = null;
      this.#failAllPending(new Error(this.#lastError));
    });

    child.on('exit', (code, signal) => {
      this.#child = null;
      if (this.#readline) {
        this.#readline.close();
        this.#readline = null;
      }
      if (!this.#closing) {
        this.#lastError = `kg rpc exited unexpectedly (code=${code}, signal=${signal})`;
        this.#failAllPending(new Error(this.#lastError));
      }
    });
  }

  #failAllPending(err) {
    for (const [id, entry] of this.#pending.entries()) {
      clearTimeout(entry.timer);
      this.#pending.delete(id);
      entry.reject(err);
    }
  }
}
