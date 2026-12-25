#!/usr/bin/env bash
# R3 architecture table (Table VII): CAT on five more backbones, main setting
# (no sequence expansion). The plain Transformer row is runs_r3/r28/cat.
# Claim-carrying benchmarks only, as in the table. Resumable.
#
#   bash run_arch_r3.sh
#   ONLY="dnn" SEEDS="1" EPOCHS=1 OUT=runs_r3/arch_test bash run_arch_r3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
SEEDS="${SEEDS:-1 7 13 21 42}"
EPOCHS="${EPOCHS:-20}"
DATASETS="${DATASETS:-CICIoMT TONIoT}"
DIR="${DIR:-balanced_data_ss100k}"
OUT="${OUT:-runs_r3/arch}"
ONLY="${ONLY:-}"
FAILED=()
for BB in aam_trans aam_trans_no_gates dnn lstm rdt; do
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $BB "* ]]; then continue; fi
  echo "=== [$BB] cat | $(date +%T) ==="
  python cat/run_paper3_exp1.py \
    --balanced --balanced-dir "$DIR" --split-safe --sel-size 0.15 \
    --datasets $DATASETS --seeds $SEEDS --epochs "$EPOCHS" \
    --backbones "$BB" --variant cat --seq-len 1 --seq-noise 0 \
    --run-dir "$OUT/$BB" || FAILED+=("$BB")
done
echo
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED: ${FAILED[*]} (re-run to resume)"; exit 1; fi
echo "Architecture grid complete -> $OUT"
