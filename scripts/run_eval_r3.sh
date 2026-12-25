#!/usr/bin/env bash
# Re-evaluate every saved checkpoint with the R3 protocol (model in eval
# mode, PGD-CE/CW 50 steps, eps sweep, per-sample worst case, feasibility
# set = per-feature training range + integer rounding). Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
E="python cat/eval_r3_robust.py --proj data"
# main setting (no sequence expansion)
$E --runs "runs_r3/r28/{cfg}" --seq-len 1 --seq-noise 0 \
   --configs seqat replay cat cat_adv rbc derpp erace joint \
   --out runs_r3/eval_r28_robust_v2.csv
# architecture comparison
$E --datasets CICIoMT TONIoT --runs "runs_r3/arch/{cfg}" --seq-len 1 --seq-noise 0 \
   --configs aam_trans aam_trans_no_gates dnn lstm rdt \
   --out runs_r3/eval_arch_robust_v2.csv
# runs with the sequence expansion (R2-8 comparison and ablation)
$E --configs seqat replay cat cat_adv rbc derpp erace joint seqft ewckd rrep_kd \
   bic seqat_ce ewc kd replay_ewc replay_kd cat_ce cat_beta0 replay_kdpure \
   --out runs_r3/eval_r3_robust_v2.csv
