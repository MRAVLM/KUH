#!/usr/bin/env bash
# Rebuild the KUH seed corpus, train the model and write a quantized release.
# Usage: ./scripts/train.sh [output.kuh]
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${1:-models/kuh-tiny.kuh}"
PY="${PYTHON:-python3}"

if [ ! -d train/.venv ]; then
  "$PY" -m venv train/.venv
  train/.venv/bin/pip install --quiet -r train/requirements.txt
fi
PYBIN=train/.venv/bin/python

"$PYBIN" train/make_seed.py --out data/seed.jsonl
"$PYBIN" train/build_kb.py --out knowledge/kuh-facts.jsonl
"$PYBIN" train/train.py --corpus data/seed.jsonl --out "$OUT" \
  --merges 1500 --steps 1500 --batch 8 --seq 128 --lr 3e-3 --eval-every 250
"$PYBIN" train/train.py --corpus data/seed.jsonl --out "$OUT" \
  --init-from "$OUT" --tokenizer-from "$OUT" --steps 1200 --batch 8 --seq 128 --lr 1.5e-3 --eval-every 200
# Same recipe as the release continuation (run 4): learn the wider corpus, then settle.
"$PYBIN" train/train.py --corpus data/seed.jsonl --out "$OUT" \
  --init-from "$OUT" --tokenizer-from "$OUT" --steps 2000 --batch 8 --seq 128 --lr 1.3e-3 --eval-every 200 --val-rows 64
"$PYBIN" train/train.py --corpus data/seed.jsonl --out "$OUT" \
  --init-from "$OUT" --tokenizer-from "$OUT" --steps 1200 --batch 8 --seq 128 --lr 4e-4 --eval-every 200 --val-rows 64

cargo build --release -p kuh-cli
./target/release/kuh quantize --in "$OUT" --out "${OUT%.kuh}-q8_0.kuh" --dtype q8_0
./target/release/kuh quantize --in "$OUT" --out "${OUT%.kuh}-q4_0.kuh" --dtype q4_0
echo "done: $OUT"
