#!/usr/bin/env bash
# Build and install the durable Kotogram Jetski UI sidecar plugin bundle.
# Preserves learner state (ANTIGRAVITY_EXECUTABLE_DATA_DIR/learner.redb) across updates
# and stamps sidecar.json last to trigger Jetski hot-reload restart.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${HOME}/.gemini/config/plugins/kotogram"
ADMIN_RESET=0
SKIP_BUILD=0
QUIET=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --admin-reset)
      ADMIN_RESET=1
      shift
      ;;
    --dest)
      TARGET_DIR="$2"
      shift 2
      ;;
    --repo)
      REPO_DIR="$(cd "$2" && pwd)"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --quiet)
      QUIET=1
      shift
      ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--admin-reset] [--dest <dir>] [--repo <dir>] [--skip-build] [--quiet]"
      exit 0
      ;;
    *)
      echo "Error: Unknown argument $1" >&2
      exit 1
      ;;
  esac
done

log() {
  if [[ "$QUIET" -eq 0 ]]; then
    echo "$@"
  fi
}

if ! command -v jq >/dev/null 2>&1; then
  echo "Error: jq is required by install.sh" >&2
  exit 1
fi

SIDECAR_SRC="${REPO_DIR}/sidecar"
KG_TARGET_DIR="${CARGO_TARGET_DIR:-${HOME}/.cache/kotogram-sidecar-release}"
KG_BIN="${KG_TARGET_DIR}/release/kg"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  log "Building release kg binary (CARGO_TARGET_DIR=${KG_TARGET_DIR})..."
  CARGO_TARGET_DIR="$KG_TARGET_DIR" cargo build \
    --manifest-path "${REPO_DIR}/Cargo.toml" \
    --offline --locked --release -p kg-cli --bin kg
fi

if [[ ! -x "$KG_BIN" ]]; then
  echo "Error: kg binary not found or not executable at ${KG_BIN}" >&2
  exit 1
fi

if [[ -L "$TARGET_DIR" ]]; then
  rm -f "$TARGET_DIR"
fi

mkdir -p "${TARGET_DIR}/bin" "${TARGET_DIR}/data" "${TARGET_DIR}/sidecars/kotogram"

# Compile the latest staged pack atomically before swapping installed artifacts.
TMP_PACK="${TARGET_DIR}/data/.pack.json.tmp.$$"
trap 'rm -f "$TMP_PACK"' EXIT
log "Compiling staged pack from ${REPO_DIR}/data/staged..."
"$KG_BIN" corpus build-pack \
  --staged-dir "${REPO_DIR}/data/staged" \
  --allow-unratified \
  --out "$TMP_PACK" >/dev/null

# Determine build revision string for the admin bar & sidecar.json stamp.
BRANCH_NAME="$(git -C "$REPO_DIR" symbolic-ref --short HEAD 2>/dev/null || echo detached)"
SHORT_SHA="$(git -C "$REPO_DIR" rev-parse --short=7 HEAD 2>/dev/null || echo unknown)"
BUILD_REV="${BRANCH_NAME} ${SHORT_SHA}"
UTC_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

install_atomic() {
  local src="$1"
  local dst="$2"
  local mode="$3"
  local tmp="${dst}.tmp.$$"
  cp -f "$src" "$tmp"
  chmod "$mode" "$tmp"
  mv -f "$tmp" "$dst"
}

install_atomic "${SIDECAR_SRC}/plugin.json" "${TARGET_DIR}/plugin.json" 0644
install_atomic "${SIDECAR_SRC}/README.md" "${TARGET_DIR}/README.md" 0644
install_atomic "$KG_BIN" "${TARGET_DIR}/bin/kg" 0755
mv -f "$TMP_PACK" "${TARGET_DIR}/data/pack.json"
chmod 0644 "${TARGET_DIR}/data/pack.json"

TMP_REV="${TARGET_DIR}/data/.build-rev.txt.tmp.$$"
printf '%s\n' "$BUILD_REV" > "$TMP_REV"
chmod 0644 "$TMP_REV"
mv -f "$TMP_REV" "${TARGET_DIR}/data/build-rev.txt"

if [[ "$ADMIN_RESET" -eq 1 || -f "${TARGET_DIR}/.admin-reset-enabled" ]]; then
  : > "${TARGET_DIR}/.admin-reset-enabled"
  chmod 0644 "${TARGET_DIR}/.admin-reset-enabled"
fi

for f in main.mjs rpc_bridge.mjs kg-play.js kg-wasm-bridge.wasm index.html styles.css package.json; do
  install_atomic "${SIDECAR_SRC}/sidecars/kotogram/${f}" "${TARGET_DIR}/sidecars/kotogram/${f}" 0644
done

# Stamp sidecar.json last so Jetski hot-reloads only after every binary and asset is in place.
TMP_SC="${TARGET_DIR}/sidecars/kotogram/.sidecar.json.tmp.$$"
jq --arg desc "Kotogram sidecar (${BUILD_REV} ${UTC_STAMP})" \
  '.description = $desc' \
  "${SIDECAR_SRC}/sidecars/kotogram/sidecar.json" > "$TMP_SC"
chmod 0644 "$TMP_SC"
mv -f "$TMP_SC" "${TARGET_DIR}/sidecars/kotogram/sidecar.json"

log "Installed Kotogram sidecar (${BUILD_REV}) -> ${TARGET_DIR}"
