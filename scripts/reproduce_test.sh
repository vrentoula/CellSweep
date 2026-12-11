#!/usr/bin/env bash
# Run CellSweep with the released weights on the test stacks and evaluate it.
#   scripts/reproduce_test.sh DATA OUT [DEVICE]
# 1. CellSweep on the 8 test stacks and its scores (pooled and per stack) -> OUT/cellsweep/evaluation/
# 2. AIS 2.5 alone on the middle plane of each test stack (segmentation only) -> OUT/ais25/evaluation/
set -euo pipefail
DATA="${1:?usage: scripts/reproduce_test.sh DATA OUT [DEVICE]}"
OUT="${2:?usage: scripts/reproduce_test.sh DATA OUT [DEVICE]}"
DEVICE="${3:-cuda}"
cd "$(dirname "$0")/.."
python run_cellsweep.py --data_root "$DATA" --stack test --out "$OUT/cellsweep" --device "$DEVICE"
python evaluate.py --data_root "$DATA" --stack test --out "$OUT/cellsweep"
python infer.py --data_root "$DATA" --stack test --out "$OUT/ais25" --device "$DEVICE"
python evaluate.py --data_root "$DATA" --stack test --out "$OUT/ais25" --ais_middle_plane
