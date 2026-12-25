#!/usr/bin/env bash
# R3 grid for Reviewer 2, comment 8: no sequence expansion. Each flow is one
# token (--seq-len 1 --seq-noise 0); everything else as in P0/P1. Covers the
# configs that carry the paper's claims. Resumable.
#
#   bash run_r28_r3.sh
#   ONLY="cat_adv" DATASETS="CICIoMT" SEEDS="1" OUT=runs_r3/r28_test bash run_r28_r3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
SEEDS="${SEEDS:-1 7 13 21 42}"
EPOCHS="${EPOCHS:-20}"
DATASETS="${DATASETS:-CICIoMT TONIoT CICIoT}"
DIR="${DIR:-balanced_data_ss100k}"
OUT="${OUT:-runs_r3/r28}"
ONLY="${ONLY:-}"
FAILED=()

CONFIGS=(
  "seqat    transformer    noCL"
  "replay   transformer_cl replay"
  "cat      transformer_cl cat"
  "cat_adv  transformer_cl robustcat"
  "rbc      transformer_cl bic       --bias-correct --robust-bc --bc-adv-w 4"
  "derpp    transformer_cl derpp"
  "erace    transformer_cl erace"
  "joint    transformer    joint"
)

for LINE in "${CONFIGS[@]}"; do
  set -- $LINE
  NAME="$1"; BB="$2"; VAR="$3"; shift 3
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $NAME "* ]]; then continue; fi
  echo "=== [$NAME] $BB / $VAR $* | $(date +%T) ==="
  python cat/run_paper3_exp1.py \
    --balanced --balanced-dir "$DIR" --split-safe --sel-size 0.15 \
    --datasets $DATASETS --seeds $SEEDS --epochs "$EPOCHS" \
    --backbones "$BB" --variant "$VAR" --seq-len 1 --seq-noise 0 "$@" \
    --run-dir "$OUT/$NAME" || FAILED+=("$NAME")
done
echo
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED: ${FAILED[*]} (re-run to resume)"; exit 1; fi
echo "R2-8 grid complete -> $OUT"
