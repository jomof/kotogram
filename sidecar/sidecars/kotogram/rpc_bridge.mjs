/**
 * @fileoverview Zero-game-logic stdio JSON-RPC 2.0 bridge to the packaged `kg rpc` child.
 *
 * Verification status: UNVERIFIED in a live Jetski/Antigravity host runtime.
 * Child-process spawning, `sidecar_sdk` integration, and sandbox denials MUST be
 * exercised end-to-end once the packaged `kg` binary and host Node runtime are available.
 */

import { spawn } from 'node:child_process';
import {
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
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
  'session.set_mode',
  'feedback.submit',
  'profile.summary',
  'profile.boost_daily_new',
  'placement.start',
  'placement.dismiss_offer',
  'placement.exit',
  'session.prefetch_batch',
  'session.flush_batch',
]);

const DEFAULT_TIMEOUT_MS = 10_000;
const DEFAULT_STARTUP_TIMEOUT_MS = 25_000;
const DEFAULT_SHUTDOWN_GRACE_MS = 1_500;
const SIGTERM_WAIT_MS = 500;
const SIGKILL_WAIT_MS = 1_000;
const MAX_PENDING_REQUESTS = 32;

/** Maximum single NDJSON stdout line accepted from `kg rpc` (1 MiB, matches `kg-rpc`). */
export const MAX_STDIO_LINE_BYTES = 1_048_576;

const BROKEN_PIPE_CODES = new Set([
  'EPIPE',
  'ERR_STREAM_DESTROYED',
  'ERR_STREAM_WRITE_AFTER_END',
]);

function isPlainObject(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * Escalate to SIGKILL if `child` is still alive, then wait for `'exit'`/`'error'`
 * (bounded by `SIGKILL_WAIT_MS`) so callers never observe a live child PID after resolve.
 */
function escalateSigkillAndWait(child, finish) {
  if (child.exitCode !== null || child.signalCode !== null) {
    finish();
    return null;
  }
  try {
    child.kill('SIGKILL');
  } catch {
    if (child.exitCode !== null || child.signalCode !== null) {
      finish();
      return null;
    }
  }
  const killTimer = setTimeout(finish, SIGKILL_WAIT_MS);
  killTimer.unref?.();
  return killTimer;
}

export const PROFILE_ID_REGEX = /^[a-z0-9][a-z0-9-]{0,31}$/;
export const DB_FILE_REGEX = /^learner(?:-[a-z0-9][a-z0-9-]{0,31})?\.redb$/;
const MAX_PROFILE_NAME_LENGTH = 64;
let registryTmpSeq = 0;

function assertNotSymlink(targetPath, label) {
  const st = lstatSync(targetPath, { throwIfNoEntry: false });
  if (st && st.isSymbolicLink()) {
    throw new Error(`${label} must not be a symbolic link`);
  }
}

export function validateProfileId(profileId) {
  if (typeof profileId !== 'string' || !PROFILE_ID_REGEX.test(profileId)) {
    throw new Error('Invalid profile id');
  }
  return profileId;
}

export function validateDbFile(dataDir, dbFile) {
  if (typeof dbFile !== 'string' || !DB_FILE_REGEX.test(dbFile)) {
    throw new Error('Invalid profile db filename');
  }
  const baseDir = resolve(dataDir);
  assertNotSymlink(baseDir, 'dataDir');
  const resolvedPath = resolve(baseDir, dbFile);
  if (dirname(resolvedPath) !== baseDir || basename(resolvedPath) !== dbFile) {
    throw new Error('Profile db path escapes data directory');
  }
  assertNotSymlink(resolvedPath, 'Profile db');
  if (existsSync(baseDir) && existsSync(resolvedPath)) {
    if (dirname(realpathSync(resolvedPath)) !== realpathSync(baseDir)) {
      throw new Error('Profile db path escapes data directory');
    }
  }
  return dbFile;
}

export function validateProfileName(name) {
  if (typeof name !== 'string') {
    throw new Error('Invalid profile name');
  }
  const trimmed = name.trim();
  if (
    trimmed.length === 0 ||
    trimmed.length > MAX_PROFILE_NAME_LENGTH ||
    /[\u0000-\u001f\u007f]/.test(trimmed)
  ) {
    throw new Error('Invalid profile name');
  }
  return trimmed;
}

export function sessionIdForProfile(profileId) {
  const id = validateProfileId(profileId);
  return id === 'local' ? 'local-main' : `${id}-main`;
}

export function loadProfilesRegistry(dataDir) {
  const baseDir = resolve(dataDir);
  assertNotSymlink(baseDir, 'dataDir');
  const profilesPath = join(baseDir, 'profiles.json');
  assertNotSymlink(profilesPath, 'profiles.json');
  if (!existsSync(profilesPath)) {
    return null;
  }
  if (dirname(realpathSync(profilesPath)) !== realpathSync(baseDir)) {
    throw new Error('profiles.json path escapes data directory');
  }
  const rawText = readFileSync(profilesPath, 'utf-8');
  const parsed = JSON.parse(rawText);
  if (!isPlainObject(parsed)) {
    throw new Error('profiles.json must be a JSON object');
  }
  if (!Array.isArray(parsed.profiles) || parsed.profiles.length === 0) {
    throw new Error('profiles.json must define a non-empty profiles array');
  }
  const seenIds = new Set();
  const seenDbs = new Set();
  const profiles = [];
  for (const entry of parsed.profiles) {
    if (!isPlainObject(entry)) {
      throw new Error('Each profile entry must be a JSON object');
    }
    const id = validateProfileId(entry.id);
    if (seenIds.has(id)) {
      throw new Error(`Duplicate profile id: ${id}`);
    }
    seenIds.add(id);
    const db = validateDbFile(baseDir, entry.db);
    if (seenDbs.has(db)) {
      throw new Error(`Duplicate profile db: ${db}`);
    }
    seenDbs.add(db);
    const name = validateProfileName(entry.name);
    profiles.push({ id, name, db });
  }
  const active = validateProfileId(parsed.active);
  if (!seenIds.has(active)) {
    throw new Error(`Active profile not found in profiles list: ${active}`);
  }
  return { active, profiles };
}

export function saveProfilesRegistryAtomic(dataDir, registry) {
  const baseDir = resolve(dataDir);
  assertNotSymlink(baseDir, 'dataDir');
  mkdirSync(baseDir, { recursive: true });
  assertNotSymlink(baseDir, 'dataDir');
  const targetPath = join(baseDir, 'profiles.json');
  assertNotSymlink(targetPath, 'profiles.json');
  registryTmpSeq += 1;
  const tmpPath = join(baseDir, `profiles.json.${process.pid}.${registryTmpSeq}.tmp`);
  assertNotSymlink(tmpPath, 'profiles.json tmp');
  try {
    writeFileSync(tmpPath, `${JSON.stringify(registry, null, 2)}\n`, 'utf-8');
    renameSync(tmpPath, targetPath);
  } catch (err) {
    rmSync(tmpPath, { force: true });
    throw err;
  }
}

export class KgRpcBridge {
  #binaryPath;
  #dataDir;
  #dbFile;
  #dbPath;
  #profileId;
  #packPath;
  #adminInspectorEnabled;
  #timeoutMs;
  #startupTimeoutMs;
  #shutdownGraceMs;
  #child = null;
  #reapingChild = null;
  #nextId = 1;
  #pending = new Map();
  #queue = [];
  #activeRequest = false;
  #needsStartupGrace = true;
  #resettingPromise = null;
  #switchingPromise = null;
  #idleWaiters = [];
  #closing = false;
  #closePromise = null;
  #lastError = null;
  #lastStderr = '';
  #schemaHealedOnce = false;
  #spawnCount = 0;

  constructor({
    binaryPath,
    dataDir,
    profileId = 'local',
    dbFile = 'learner.redb',
    packPath,
    adminInspectorEnabled = false,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    startupTimeoutMs,
    shutdownGraceMs = DEFAULT_SHUTDOWN_GRACE_MS,
  }) {
    if (!dataDir || !String(dataDir).trim()) {
      throw new Error(
        'dataDir (ANTIGRAVITY_EXECUTABLE_DATA_DIR) is required; refusing to store private learner state outside sidecar data dir'
      );
    }
    // Default packaged binary path inside `${PLUGIN_ROOT}/bin/kg` (readable in default sandbox).
    const pluginRoot = resolve(__dirname, '..', '..');
    const defaultPackPath = join(pluginRoot, 'data', 'pack.json');
    this.#binaryPath = binaryPath || join(pluginRoot, 'bin', 'kg');
    this.#dataDir = resolve(dataDir);
    this.#dbFile = validateDbFile(this.#dataDir, dbFile);
    this.#dbPath =
      this.#dbFile === 'learner.redb'
        ? join(resolve(dataDir), 'learner.redb')
        : join(this.#dataDir, this.#dbFile);
    this.#profileId = validateProfileId(String(profileId));
    const explicitPack = packPath ? String(packPath).trim() || null : null;
    this.#packPath = explicitPack || (existsSync(defaultPackPath) ? defaultPackPath : null);
    this.#adminInspectorEnabled = adminInspectorEnabled === true;
    this.#timeoutMs = timeoutMs;
    this.#startupTimeoutMs =
      startupTimeoutMs !== undefined
        ? startupTimeoutMs
        : Math.max(timeoutMs, DEFAULT_STARTUP_TIMEOUT_MS);
    this.#shutdownGraceMs = shutdownGraceMs;
  }

  hasPack() {
    return Boolean(this.#packPath);
  }

  status() {
    const isRunning = Boolean(
      this.#child &&
        this.#child.exitCode === null &&
        this.#child.signalCode === null &&
        !this.#child.killed
    );
    return {
      childRunning: isRunning,
      binaryPresent: existsSync(this.#binaryPath),
      pendingRequests: this.#queue.length + (this.#activeRequest ? 1 : 0),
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
    if (params !== undefined && !isPlainObject(params)) {
      const err = new Error('Invalid params: expected a plain JSON object');
      err.code = -32602;
      return Promise.reject(err);
    }
    return this.#enqueueCall(method, params);
  }

  /**
   * Forward an internal admin-only JSON-RPC call when admin inspector mode is enabled.
   * Never exposed on `/api/rpc`.
   */
  callAdmin(method, params = {}) {
    if (!this.#adminInspectorEnabled) {
      return Promise.reject(new Error('Admin inspector disabled'));
    }
    if (method !== 'admin.srs_inspector') {
      return Promise.reject(new Error(`Admin RPC method not allowed: ${String(method)}`));
    }
    if (params !== undefined && !isPlainObject(params)) {
      const err = new Error('Invalid params: expected a plain JSON object');
      err.code = -32602;
      return Promise.reject(err);
    }
    return this.#enqueueCall(method, params);
  }

  #enqueueCall(method, params) {
    if (this.#closing) {
      return Promise.reject(new Error('kg rpc bridge shutting down'));
    }
    if (this.#switchingPromise) {
      return this.#switchingPromise.then(
        () => this.#enqueueCall(method, params),
        () => this.#enqueueCall(method, params)
      );
    }
    if (this.#queue.length + (this.#activeRequest ? 1 : 0) >= MAX_PENDING_REQUESTS) {
      return Promise.reject(new Error('Too many in-flight JSON-RPC requests'));
    }
    return new Promise((resolvePromise, rejectPromise) => {
      this.#queue.push({
        method,
        params,
        resolve: resolvePromise,
        reject: rejectPromise,
      });
      void this.#drainQueue();
    });
  }

  #notifyIdleIfNeeded() {
    if (!this.#activeRequest && this.#queue.length === 0 && this.#idleWaiters.length > 0) {
      const waiters = this.#idleWaiters.splice(0, this.#idleWaiters.length);
      for (const resolveIdle of waiters) {
        resolveIdle();
      }
    }
  }

  #waitUntilIdle() {
    if (!this.#activeRequest && this.#queue.length === 0) {
      return Promise.resolve();
    }
    return new Promise((resolveIdle) => {
      this.#idleWaiters.push(resolveIdle);
    });
  }

  async #drainQueue() {
    if (this.#activeRequest) return;
    try {
      while (this.#queue.length > 0) {
        const item = this.#queue.shift();
        if (this.#closing) {
          item.reject(new Error('kg rpc bridge shutting down'));
          continue;
        }
        this.#activeRequest = true;
        try {
          const result = await this.#callWithRestart(item.method, item.params, true);
          item.resolve(result);
        } catch (err) {
          item.reject(err);
        } finally {
          this.#activeRequest = false;
        }
      }
    } finally {
      this.#notifyIdleIfNeeded();
    }
  }

  async #callWithRestart(method, params, allowRestart) {
    if (this.#resettingPromise) {
      await this.#resettingPromise;
    }
    if (this.#reapingChild) {
      await this.#reapingChild;
    }
    if (this.#closing) {
      throw new Error('kg rpc bridge shutting down');
    }

    this.#ensureStarted();

    const child = this.#child;
    if (!child || !child.stdin || child.stdin.destroyed || !child.stdin.writable) {
      if (allowRestart && child && !this.#closing) {
        await this.#waitForChildExit(child);
        return this.#callWithRestart(method, params, false);
      }
      throw new Error('kg rpc stdin is not writable');
    }

    try {
      return await this.#sendOnChild(child, method, params);
    } catch (err) {
      if (allowRestart && !this.#closing) {
        if (err?.isBrokenPipe === true) {
          await this.#waitForChildExit(child);
          return this.#callWithRestart(method, params, false);
        }
        if (!this.#resettingPromise && this.#shouldHealStore()) {
          this.#backupAndClearStore();
          return this.#callWithRestart(method, params, false);
        }
      }
      throw err;
    }
  }

  #shouldHealStore() {
    return (
      !this.#schemaHealedOnce &&
      this.#lastStderr.includes('failed to open state store') &&
      existsSync(this.#dbPath)
    );
  }

  #backupAndClearStore() {
    this.#schemaHealedOnce = true;
    const backupPath = `${this.#dbPath}.bak`;
    try {
      renameSync(this.#dbPath, backupPath);
    } catch {
      rmSync(this.#dbPath, { force: true });
    }
    console.warn(
      '[kotogram-sidecar] Backed up unreadable learner store and restarted from a clean store.'
    );
  }

  #sendOnChild(child, method, params) {
    const id = this.#nextId++;
    const envelope = {
      jsonrpc: '2.0',
      id,
      method,
      params: params ?? {},
    };
    const requestTimeoutMs = this.#needsStartupGrace ? this.#startupTimeoutMs : this.#timeoutMs;
    this.#needsStartupGrace = false;

    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.#pending.delete(id);
        rejectPromise(new Error(`kg rpc timeout after ${requestTimeoutMs}ms for ${method}`));
      }, requestTimeoutMs);

      this.#pending.set(id, {
        resolve: resolvePromise,
        reject: rejectPromise,
        timer,
        written: false,
      });

      const rejectPending = (writeErr) => {
        const entry = this.#pending.get(id);
        if (entry) {
          clearTimeout(entry.timer);
          this.#pending.delete(id);
          const err = new Error(`Failed writing to kg rpc stdin (${writeErr?.code || 'error'})`);
          if (!entry.written && BROKEN_PIPE_CODES.has(writeErr?.code)) {
            err.isBrokenPipe = true;
          }
          entry.reject(err);
        }
      };

      const line = `${JSON.stringify(envelope)}\n`;
      try {
        child.stdin.write(line, 'utf-8', (writeErr) => {
          if (writeErr) {
            rejectPending(writeErr);
          } else {
            const entry = this.#pending.get(id);
            if (entry) {
              entry.written = true;
            }
          }
        });
      } catch (writeErr) {
        rejectPending(writeErr);
      }
    });
  }

  #waitForChildExit(child) {
    if (!child || child.exitCode !== null || child.signalCode !== null) {
      if (this.#child === child) {
        this.#child = null;
      }
      return Promise.resolve();
    }
    if (this.#reapingChild) {
      return this.#reapingChild;
    }

    const waitPromise = new Promise((resolveWait) => {
      let settled = false;
      let timer = null;
      let killTimer = null;

      const finish = () => {
        if (settled) return;
        settled = true;
        if (timer) clearTimeout(timer);
        if (killTimer) clearTimeout(killTimer);
        child.off('exit', finish);
        child.off('error', finish);
        if (this.#child === child) {
          this.#child = null;
        }
        if (this.#reapingChild === waitPromise) {
          this.#reapingChild = null;
        }
        resolveWait();
      };

      child.once('exit', finish);
      child.once('error', finish);

      timer = setTimeout(() => {
        killTimer = escalateSigkillAndWait(child, finish);
      }, SIGTERM_WAIT_MS);
      timer.unref?.();
    });

    this.#reapingChild = waitPromise;
    return waitPromise;
  }

  async switchProfile({ profileId, dbFile }) {
    const validProfileId = validateProfileId(profileId);
    const validDbFile = validateDbFile(this.#dataDir, dbFile);

    while (this.#switchingPromise || this.#resettingPromise) {
      if (this.#switchingPromise) {
        await this.#switchingPromise;
      }
      if (this.#resettingPromise) {
        await this.#resettingPromise;
      }
    }
    if (this.#closing) {
      throw new Error('kg rpc bridge shutting down');
    }

    let releaseSwitch;
    const switchPromise = new Promise((resolveSwitch) => {
      releaseSwitch = resolveSwitch;
    });
    this.#switchingPromise = switchPromise;
    try {
      await this.#waitUntilIdle();
      await this.#stopChildOnly();
      if (this.#closing) {
        throw new Error('kg rpc bridge shutting down');
      }
      this.#profileId = validProfileId;
      this.#dbFile = validDbFile;
      this.#dbPath = join(this.#dataDir, validDbFile);
      this.#schemaHealedOnce = false;
      this.#lastError = null;
      this.#lastStderr = '';
      this.#needsStartupGrace = true;
    } finally {
      if (this.#switchingPromise === switchPromise) {
        this.#switchingPromise = null;
      }
      releaseSwitch();
    }
  }

  async resetStore() {
    while (this.#switchingPromise || this.#resettingPromise) {
      if (this.#switchingPromise) {
        await this.#switchingPromise;
      }
      if (this.#resettingPromise) {
        await this.#resettingPromise;
      }
    }
    let releaseReset;
    const resetPromise = new Promise((resolveReset) => {
      releaseReset = resolveReset;
    });
    this.#resettingPromise = resetPromise;
    try {
      this.#failQueued(new Error('kg rpc bridge restarting'));
      await this.#stopChildOnly();
      validateDbFile(this.#dataDir, this.#dbFile);
      this.#archiveStore();
      const bakPath = `${this.#dbPath}.bak`;
      assertNotSymlink(bakPath, 'Profile db backup');
      rmSync(bakPath, { force: true });
      this.#schemaHealedOnce = false;
      this.#lastError = null;
      this.#lastStderr = '';
    } finally {
      if (this.#resettingPromise === resetPromise) {
        this.#resettingPromise = null;
      }
      releaseReset();
    }
  }

  #archiveStore() {
    assertNotSymlink(this.#dbPath, 'Profile db');
    if (!existsSync(this.#dbPath)) {
      return;
    }
    const archiveDir = join(dirname(this.#dbPath), 'archive');
    assertNotSymlink(archiveDir, 'Archive directory');
    mkdirSync(archiveDir, { recursive: true });
    assertNotSymlink(archiveDir, 'Archive directory');
    const prefix = basename(this.#dbFile, '.redb');
    const now = new Date();
    const stamp = now.toISOString().replace(/\.\d{3}Z$/, 'Z').replace(/:/g, '-');
    let candidate = join(archiveDir, `${prefix}-${stamp}.redb`);
    if (existsSync(candidate)) {
      const ms = String(now.getUTCMilliseconds()).padStart(3, '0');
      candidate = join(archiveDir, `${prefix}-${stamp}-${ms}.redb`);
      let seq = 1;
      while (existsSync(candidate)) {
        candidate = join(archiveDir, `${prefix}-${stamp}-${ms}-${seq}.redb`);
        seq += 1;
      }
    }
    renameSync(this.#dbPath, candidate);
  }

  #stopChildOnly() {
    this.#failAllPending(new Error('kg rpc bridge restarting'));
    const child = this.#child;
    if (!child || child.exitCode !== null || child.signalCode !== null) {
      this.#child = null;
      return Promise.resolve();
    }

    return new Promise((resolveStop) => {
      let settled = false;
      let graceTimer = null;
      let termTimer = null;
      let killTimer = null;

      const finish = () => {
        if (settled) return;
        settled = true;
        if (graceTimer) clearTimeout(graceTimer);
        if (termTimer) clearTimeout(termTimer);
        if (killTimer) clearTimeout(killTimer);
        child.off('exit', finish);
        child.off('error', finish);
        if (this.#child === child) {
          this.#child = null;
        }
        resolveStop();
      };

      child.once('exit', finish);
      child.once('error', finish);

      // Signal EOF first so `kg rpc` exits cleanly before resorting to SIGTERM.
      if (child.stdin && !child.stdin.destroyed && child.stdin.writable) {
        try {
          child.stdin.end();
        } catch {
          // Exit handler or grace timer finishes teardown.
        }
      }

      graceTimer = setTimeout(() => {
        if (child.exitCode === null && child.signalCode === null) {
          try {
            child.kill('SIGTERM');
          } catch {
            // Child already exited between check and kill.
          }
          termTimer = setTimeout(() => {
            killTimer = escalateSigkillAndWait(child, finish);
          }, SIGTERM_WAIT_MS);
          termTimer.unref?.();
        } else {
          finish();
        }
      }, this.#shutdownGraceMs);
      graceTimer.unref?.();
    });
  }

  close() {
    if (this.#closePromise) {
      return this.#closePromise;
    }
    this.#closing = true;
    this.#failQueued(new Error('kg rpc bridge shutting down'));
    this.#failAllPending(new Error('kg rpc bridge shutting down'));
    this.#closePromise = this.#stopChildOnly();
    return this.#closePromise;
  }

  #ensureStarted() {
    if (this.#closing) {
      throw new Error('kg rpc bridge shutting down');
    }
    if (
      this.#child &&
      this.#child.exitCode === null &&
      this.#child.signalCode === null &&
      !this.#child.killed
    ) {
      return;
    }
    if (!existsSync(this.#binaryPath)) {
      const msg = 'Packaged kg binary not found';
      this.#lastError = msg;
      throw new Error(msg);
    }
    validateDbFile(this.#dataDir, this.#dbFile);

    // Minimal child environment: do not forward ANTIGRAVITY_SIDECAR_UI_TOKEN or host secrets.
    const childEnv = {
      PATH: process.env.PATH || '',
      LANG: process.env.LANG || 'C.UTF-8',
      KOTOGRAM_PROFILE_ID: this.#profileId,
    };

    const args = ['rpc', '--db', this.#dbPath, '--profile', this.#profileId];
    if (this.#packPath) {
      args.push('--engine', 'core', '--pack', this.#packPath);
    }
    if (this.#adminInspectorEnabled) {
      args.push('--enable-admin-inspector');
    }

    const child = spawn(this.#binaryPath, args, {
      stdio: ['pipe', 'pipe', 'pipe'],
      shell: false,
      env: childEnv,
    });

    this.#child = child;
    this.#spawnCount += 1;
    this.#lastError = null;
    this.#lastStderr = '';
    this.#needsStartupGrace = true;

    child.stdin.on('error', (err) => {
      if (this.#child !== child || this.#closing) return;
      this.#lastError = `kg rpc stdin error (${err?.code || 'error'})`;
      const isPipe = BROKEN_PIPE_CODES.has(err?.code);
      for (const [pendingId, entry] of this.#pending.entries()) {
        clearTimeout(entry.timer);
        this.#pending.delete(pendingId);
        const pipeErr = new Error(this.#lastError);
        if (!entry.written && isPipe) {
          pipeErr.isBrokenPipe = true;
        }
        entry.reject(pipeErr);
      }
    });

    this.#attachStdoutReader(child);

    child.stderr.on('data', (chunk) => {
      const text = chunk.toString('utf-8').trim();
      if (text) {
        this.#lastStderr = `${this.#lastStderr}\n${text}`.slice(-512);
        console.error(`[kotogram-sidecar][kg-rpc stderr] ${text}`);
      }
    });

    child.on('error', (err) => {
      if (this.#child !== child) return;
      this.#lastError = `Failed to spawn kg rpc (${err?.code || 'error'})`;
      this.#child = null;
      this.#failAllPending(new Error(this.#lastError));
    });

    child.on('exit', (code, signal) => {
      if (this.#child !== child) return;
      this.#child = null;
      if (!this.#closing) {
        this.#lastError = `kg rpc exited unexpectedly (code=${code}, signal=${signal})`;
        this.#failAllPending(new Error(this.#lastError));
      }
    });
  }

  #attachStdoutReader(child) {
    let lineChunks = [];
    let lineBytes = 0;
    let discardingOversized = false;

    const resetLine = () => {
      lineChunks = [];
      lineBytes = 0;
    };

    child.stdout.on('data', (chunk) => {
      if (this.#child !== child) return;
      let offset = 0;
      while (offset < chunk.length) {
        const nl = chunk.indexOf(0x0a, offset);
        if (nl === -1) {
          if (!discardingOversized) {
            const slice = offset === 0 ? chunk : chunk.subarray(offset);
            if (lineBytes + slice.length > MAX_STDIO_LINE_BYTES) {
              discardingOversized = true;
              resetLine();
              this.#handleOversizedStdoutLine();
            } else {
              lineChunks.push(slice);
              lineBytes += slice.length;
            }
          }
          break;
        }

        const slice = chunk.subarray(offset, nl);
        offset = nl + 1;

        if (discardingOversized) {
          discardingOversized = false;
          resetLine();
          continue;
        }

        if (lineBytes + slice.length > MAX_STDIO_LINE_BYTES) {
          resetLine();
          this.#handleOversizedStdoutLine();
          continue;
        }

        if (slice.length > 0) {
          lineChunks.push(slice);
          lineBytes += slice.length;
        }

        if (lineBytes > 0) {
          const lineBuf =
            lineChunks.length === 1 ? lineChunks[0] : Buffer.concat(lineChunks, lineBytes);
          resetLine();
          this.#handleStdoutLine(lineBuf);
        }
      }
    });

    child.stdout.on('end', () => {
      if (this.#child !== child) return;
      if (!discardingOversized && lineBytes > 0) {
        const lineBuf =
          lineChunks.length === 1 ? lineChunks[0] : Buffer.concat(lineChunks, lineBytes);
        this.#handleStdoutLine(lineBuf);
      }
      resetLine();
      discardingOversized = false;
    });

    child.stdout.on('error', (err) => {
      if (this.#child !== child || this.#closing) return;
      this.#lastError = `kg rpc stdout error (${err?.code || 'error'})`;
      this.#failAllPending(new Error(this.#lastError));
    });
  }

  #handleOversizedStdoutLine() {
    const msg = `kg rpc stdout line exceeded ${MAX_STDIO_LINE_BYTES} byte limit`;
    this.#lastError = msg;
    const oldest = this.#pending.entries().next();
    if (!oldest.done) {
      const [pendingId, entry] = oldest.value;
      clearTimeout(entry.timer);
      this.#pending.delete(pendingId);
      entry.reject(new Error(msg));
    }
  }

  #handleStdoutLine(lineBuf) {
    const trimmed = lineBuf.toString('utf-8').trim();
    if (!trimmed) return;
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      this.#lastError = 'Invalid JSON line from kg rpc stdout';
      return;
    }
    if (!isPlainObject(parsed)) {
      this.#lastError = 'Non-object JSON line from kg rpc stdout';
      return;
    }
    if (parsed.id === null) {
      // `kg rpc` processes stdio frames strictly in FIFO order; route id:null errors
      // (such as -32700 parse errors or -32600 oversized-request errors) to the oldest caller.
      const oldest = this.#pending.entries().next();
      if (!oldest.done) {
        const [pendingId, entry] = oldest.value;
        clearTimeout(entry.timer);
        this.#pending.delete(pendingId);
        entry.resolve(parsed);
      } else {
        this.#lastError = 'Unexpected id:null JSON-RPC message from kg rpc';
      }
      return;
    }
    const entry = this.#pending.get(parsed.id);
    if (!entry) return;
    clearTimeout(entry.timer);
    this.#pending.delete(parsed.id);
    entry.resolve(parsed);
  }

  #failQueued(err) {
    while (this.#queue.length > 0) {
      const item = this.#queue.shift();
      item.reject(err);
    }
  }

  #failAllPending(err) {
    for (const [id, entry] of this.#pending.entries()) {
      clearTimeout(entry.timer);
      this.#pending.delete(id);
      entry.reject(err);
    }
  }
}
