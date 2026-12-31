#!/usr/bin/env bash
# Build KUH and start the local web UI + API.
# Usage: ./scripts/run.sh [port] [model]
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${1:-8080}"
MODEL="${2:-}"

if ! command -v cargo >/dev/null 2>&1; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
if ! command -v cargo >/dev/null 2>&1; then
  echo "Rust is not installed. Install it from https://rustup.rs and run this script again." >&2
  exit 1
fi

cargo build --release -p kuh-cli

if [ -z "$MODEL" ]; then
  for c in models/kuh-tiny.kuh models/kuh-tiny-q8_0.kuh models/kuh-tiny-q4_0.kuh; do
    if [ -f "$c" ]; then MODEL="$c"; break; fi
  done
fi
if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
  echo "No model file found. Train one with ./scripts/train.sh or pass a path: ./scripts/run.sh 8080 models/kuh-tiny.kuh" >&2
  exit 1
fi

echo "Starting KUH on http://127.0.0.1:${PORT} with ${MODEL}"
exec ./target/release/kuh serve --model "$MODEL" --host 127.0.0.1 --port "$PORT"
