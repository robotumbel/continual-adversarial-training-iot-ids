#!/usr/bin/env bash
# R3 P1 grid (IoT-75664-2026 revision): external comparators, joint upper
# bound, CAT-adv without EWC, and replay with pure distillation. Class-weight fix cb_batch is the
# default in run_paper3_exp1.py. Each config writes its own run dir, so a
# re-run resumes and skips finished (dataset, seed) cells.
#
#   bash run_p1_r3.sh                 # everything
#   ONLY="bic rbc" bash run_p1_r3.sh
#   DATASETS="CICIoMT" SEEDS="1 7" bash run_p1_r3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
SEEDS="${SEEDS:-1 7 13 21 42}"
EPOCHS="${EPOCHS:-20}"
DATASETS="${DATASETS:-CICIoMT TONIoT CICIoT}"
SEL="${SEL:-0.15}"
DIR="${DIR:-balanced_data_ss100k}"
OUT="${OUT:-runs_r3/p1}"
ONLY="${ONLY:-}"
FAILED=()

# name | backbone | variant | extra args
CONFIGS=(
  "rrep_kd    transformer_cl rrep_kd"
  "bic        transformer_cl bic        --bias-correct"
  "rbc        transformer_cl bic        --bias-correct --robust-bc --bc-adv-w 4"
  "derpp      transformer_cl derpp"
  "erace      transformer_cl erace"
  "joint      transformer    joint"
  "replay_kdpure transformer_cl replay_kd --kd-alpha 0"
)

for LINE in "${CONFIGS[@]}"; do
  set -- $LINE
  NAME="$1"; BB="$2"; VAR="$3"; shift 3
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $NAME "* ]]; then continue; fi
  echo "=== [$NAME] $BB / $VAR $* | $(date +%T) ==="
  python cat/run_paper3_exp1.py \
    --balanced --balanced-dir "$DIR" --split-safe --sel-size "$SEL" \
    --datasets $DATASETS --seeds $SEEDS --epochs "$EPOCHS" \
    --backbones "$BB" --variant "$VAR" "$@" \
    --run-dir "$OUT/$NAME" || FAILED+=("$NAME")
done

echo
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]} (re-run to resume)"; exit 1
fi
echo "P1 grid complete -> $OUT"
