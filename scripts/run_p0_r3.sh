#!/usr/bin/env bash
# R3 P0 grid (IoT-75664-2026 revision). Class-weight fix cb_batch is the
# default in run_paper3_exp1.py. Each config writes its own run dir, so a
# re-run resumes and skips finished (dataset, seed) cells.
#
#   bash run_p0_r3.sh                 # everything
#   ONLY="seqat cat" bash run_p0_r3.sh
#   DATASETS="CICIoMT" SEEDS="1 7" bash run_p0_r3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
SEEDS="${SEEDS:-1 7 13 21 42}"
EPOCHS="${EPOCHS:-20}"
DATASETS="${DATASETS:-CICIoMT TONIoT CICIoT}"
SEL="${SEL:-0.15}"
DIR="${DIR:-balanced_data_ss100k}"
OUT="${OUT:-runs_r3/p0}"
ONLY="${ONLY:-}"
FAILED=()

# name | backbone | variant | extra args
CONFIGS=(
  "seqft      transformer    noCL       --beta 0"
  "seqat      transformer    noCL"
  "seqat_ce   transformer    noCL       --class-weight ce"
  "ewc        transformer_cl ewc"
  "kd         transformer_cl kd"
  "replay     transformer_cl replay"
  "ewckd      transformer_cl ewckd"
  "replay_ewc transformer_cl replay_ewc"
  "replay_kd  transformer_cl replay_kd"
  "cat        transformer_cl cat"
  "cat_adv    transformer_cl robustcat"
  "cat_ce     transformer_cl cat        --class-weight ce"
  "cat_beta0  transformer_cl cat        --beta 0"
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
echo "P0 grid complete -> $OUT"
