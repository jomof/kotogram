# Kotogram Minimal Node Sidecar SDK Bridge

> **Verification Status: `UNVERIFIED`**
> Neither Node runtime execution nor a live Jetski/Antigravity host `kg rpc` child-spawn
> round-trip has been tested yet (`node` is unavailable in the build environment and
> `sidecar_sdk` is injected by the Jetski/Antigravity host). Do **not** credit Scorecard
> Row 9 (`sidecar_roundtrip_checks`) until verified under a live sandboxed host.

## Architecture (Zero Game Logic in Node)

This directory is intentionally isolated from the pure-Rust `kg` workspace:

- **`plugin.json`**: Jetski/Antigravity plugin bundle manifest.
- **`sidecars/kotogram/sidecar.json`**: Sidecar manifest declaring `SIDECAR_UI_ENTRYPOINT_AUX_PANE`
  and the narrowest possible `sandbox` block.
- **`sidecars/kotogram/main.mjs`**: Minimal `SidecarApp` wrapper serving the AuxPane shell and
  forwarding `POST /api/rpc` calls to `rpc_bridge.mjs`.
- **`sidecars/kotogram/rpc_bridge.mjs`**: Spawns the packaged pure-Rust `kg rpc` binary via
  stdio (`shell: false`), enforces the 8-method allowlist, correlates NDJSON frames by `id`,
  and handles clean shutdown.
- **`sidecars/kotogram/index.html` & `styles.css`**: Minimal AuxPane shell with `/preload.js`,
  modern host theme CSS tokens (`--background`, `--foreground`, `--card`, etc. — no legacy
  `--vscode-*` tokens), and `#kotogram-root` reserved for mounting the standalone embeddable
  Web Component.

## Security & Sandbox Design

1. **Fail-Closed Token Auth:** Node's `SidecarApp.#validateToken` fails open when
   `ANTIGRAVITY_SIDECAR_UI_TOKEN` is unset and skips token validation on `GET` requests.
   Therefore:
   - `main.mjs` refuses to start if `ANTIGRAVITY_SIDECAR_UI_TOKEN` is missing or empty.
   - Every JSON-RPC method — including read-only `profile.summary` and `session.resume` — is
     served exclusively over `POST /api/rpc` via `window.sidecar.fetch(...)`, which injects
     `X-Sidecar-Token`.
2. **Narrowest Sandbox Manifest (`sidecar.json`):**
   - `"allowed_http_hosts": []` — zero outbound HTTP/HTTPS access needed.
   - `"allowed_rpcs": []` — zero Stubby RPC access needed.
   - `"read_only_paths": []` and `"read_write_paths": []` — zero extra host filesystem mounts.
   - No `allow_unrestricted_network`, no `allow_unrestricted_rpcs`, and no `disable_sandbox`.
   - **Packaging requirement:** Place the compiled `kg` binary at `${PLUGIN_ROOT}/bin/kg`
     (which is already readable inside the default sandbox) and store private `redb` learner
     state strictly inside `ANTIGRAVITY_EXECUTABLE_DATA_DIR/learner.redb` (already writable
     inside the default sandbox, never inside `$HOME` or any Git repository).
3. **Environment Isolation:** `rpc_bridge.mjs` passes a minimal environment to the `kg rpc`
   child process and never leaks `ANTIGRAVITY_SIDECAR_UI_TOKEN` into the child.

## Host Verification Checklist (Still Required Before Sign-Off)

1. Build `kg` (once `kg-cli` wires `kg rpc` to `kg-rpc::serve_stdio`) and place the binary at
   `~/.gemini/config/plugins/kotogram/bin/kg`.
2. Copy `sidecar/plugin.json` and `sidecar/sidecars/kotogram/*` into
   `~/.gemini/config/plugins/kotogram/`.
3. Enable `kotogram` in Jetski with the `sidecar-sandbox` flag active and verify
   `=== sidecar "kotogram/kotogram" runs sandboxed ===` in
   `<appDataDir>/sidecar_data/kotogram/kotogram/logs/sidecar.log`.
4. Exercise `POST /api/bridge-status` and all 8 methods via `POST /api/rpc` from the AuxPane UI.
5. Restart/disable the plugin and confirm `sidecar.log` reports zero sandbox denials.
