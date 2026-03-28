#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONFIG="${CONFIG:-config.toml}"
MIDI_INPUT="${MIDI_INPUT:-}"
MIDI_OUTPUT="${MIDI_OUTPUT:-}"

# ── Build ──────────────────────────────────────────────────────────────────────
echo "[run.sh] Building Rust binary..."
cargo build --release 2>&1 | grep -v "^$" >&2

# ── Construct midi_capture args ────────────────────────────────────────────────
CAPTURE_ARGS=()
if [[ -n "$MIDI_INPUT" ]]; then
    CAPTURE_ARGS+=(--input "$MIDI_INPUT")
fi
if [[ -n "$MIDI_OUTPUT" ]]; then
    CAPTURE_ARGS+=(--output "$MIDI_OUTPUT")
fi

# ── Cleanup on exit ────────────────────────────────────────────────────────────
cleanup() {
    echo ""
    echo "[run.sh] Shutting down..."
    # Kill the pipeline's process group
    kill -- -$$ 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# ── Launch ─────────────────────────────────────────────────────────────────────
echo "[run.sh] Starting pipeline..."
echo "[run.sh]   Input:  ${MIDI_INPUT:-<auto: port 0>}"
echo "[run.sh]   Output: ${MIDI_OUTPUT:-<auto: port 0>}"
echo "[run.sh]   Config: $CONFIG"

./target/release/midi_capture "${CAPTURE_ARGS[@]}" \
    | python groove_agent.py --config "$CONFIG"
