# Continual Adversarial Training for Attack-Incremental IoT Intrusion Detection

Code, audit tooling and per-run results for the paper (resubmission of
IEEE IoT Journal manuscript IoT-75664-2026). Every table and every
number in the manuscript is generated from the CSVs in `results/r3/` by
the scripts in `analysis/`, so the paper and the data cannot drift apart.

## What changed in this version

The results of the previous version are withdrawn and kept in
`withdrawn_r2/` for reference only. Four defects were found and fixed,
and every configuration was retrained and re-evaluated:

1. **Class-balanced weights.** The weights were computed over all
   classes of a task with absent classes floored at a count of one, so
   after normalization the classes present in a batch received about
   1e-4 and the supervised term was effectively switched off. They are
   now computed per batch over the classes present
   (`cat/losses.py`, `ClassBalancedFocalLoss(per_batch=True)`). The
   weights actually used are summarized in
   `results/r3/cb_weights_summary_r3.csv` (`audit/cb_weights_r3.py`).
2. **Attacks in training mode.** Evaluation attacks are now crafted with
   the model in evaluation mode (`cat/eval_r3_robust.py`).
3. **Feasibility projection.** The old projection clipped features to
   Tukey fences and rounded non-integer "protocol" columns, which moved
   15-67% of clean held-out rows. The projection used now is the
   per-feature training range with rounding of integer-valued columns
   (`cat/attacks/constraints.py`, `bounds="data"`); projection alone
   leaves every clean row unchanged.
4. **Numerical faults.** The distillation divergence takes the student
   distribution in log space (`cat/incremental.py`), and the spectral
   normalization of the RDT backbone floors the norm at 1e-6
   (`cat/models/robust_transformer.py`). Both are numerically equivalent
   rewrites that remove the non-finite values which had made some runs
   fail.

The sequence expansion (each flow repeated as 50 noisy time steps) is no
longer used in the main setting; it is kept only for the comparison of
Section VI-G and for the ablation.

## What is here

```
cat/           the method, training (run_paper3_exp1.py) and evaluation (eval_r3_robust.py)
audit/         evaluation-integrity tooling: duplicates and diversity, class weights, cost
analysis/      tables, statistics and figures, generated from results/r3/
scripts/       data preparation and the experiment runners
results/r3/    every run of this version: training records and evaluation records
withdrawn_r2/  code and results of the previous version (do not use)
```

### `results/r3/`

| path | contents |
|---|---|
| `r28/<config>/` | main setting (one token per flow), 8 methods x 3 datasets x 5 seeds: training record (`paper3_exp1_master.csv`), task-accuracy matrices, per-run robustness files |
| `arch/<backbone>/` | CAT on five further backbones, CICIoMT2024 and TON_IoT |
| `p0_<dataset>/`, `p1_<dataset>/` | runs with the sequence expansion: ablation and comparison (Tables VII and VIII) |
| `eval_r28_robust_v2.csv` | evaluation of the main setting (Tables III, V, VI) |
| `eval_arch_robust_v2.csv` | evaluation of the architecture runs (Table IX) |
| `eval_r3_robust_v2.csv` | evaluation of the expansion runs (Tables VII, VIII) |
| `eval_*_robust.csv` (no `_v2`) | the same checkpoints under the withdrawn projection, for comparison only |
| `cost_r3.csv`, `train_time_r3.csv` | Table IV |
| `audit_r3.txt` | record diversity and held-out overlap (Table II) |
| `cb_weights_summary_r3.csv` | class weights per dataset, seed, task and row role |

Model checkpoints (about 635 MB) are not stored in the repository.

## Reproducing the paper's tables from the shipped results

```bash
pip install -r requirements.txt
python analysis/make_tables_r3.py      # LaTeX tables + numbers.tex -> tables_r3/
python analysis/make_figures_r3.py     # Figs. 2 and 3 -> figs/
python analysis/analyze_arch_r3.py     # architecture statistics
```

`make_tables_r3.py` reads `results/r3/` by default (`R3_RUNS` selects
another directory) and writes every in-text number as a LaTeX macro.
All p-values are exact two-sided sign-flip permutation tests on
seed-paired differences (n = 10: CICIoMT2024 and TON_IoT x 5 seeds),
with Holm correction within each family and percentile-bootstrap
intervals. `R3_PROJ=legacy` rebuilds the tables from the withdrawn
projection.

## Reproducing the experiments

All commands run from the repository root. The subsets are built from
the published datasets rather than shipped:

```bash
python scripts/preprocess_toniot.py   # TON_IoT only; expects train_test_network.csv next to the script
python scripts/make_balanced_subset.py --total 100000 --no-oversample \
       --out balanced_data_ss100k
bash scripts/run_r28_r3.sh            # main setting  -> runs_r3/r28
bash scripts/run_arch_r3.sh           # architectures -> runs_r3/arch
for DS in CICIoMT TONIoT CICIoT; do   # runs with the sequence expansion
  DATASETS=$DS OUT=runs_r3/p0_$DS bash scripts/run_p0_r3.sh
  DATASETS=$DS OUT=runs_r3/p1_$DS bash scripts/run_p1_r3.sh
done
bash scripts/run_eval_r3.sh           # evaluation of every checkpoint
R3_RUNS=runs_r3 python analysis/make_tables_r3.py
```

Runners and the evaluation are resumable. The paper's runs used one
NVIDIA RTX 4050 laptop GPU with TF32 disabled.

Audit and cost:

```bash
python audit/audit_r3.py        # distinct records and held-out overlap on model features
python audit/cb_weights_r3.py   # class weights on the actual training batches
python audit/benchmark_r3.py    # Table IV, one device
```

## Record diversity and held-out overlap

Measured on the features the model receives (`audit/audit_r3.py`), five
seeds:

| dataset | distinct records | held-out rows equal to a training row |
|---|---|---|
| CICIoT2023 | 96.2% | 4.6% |
| CICIoMT2024 | 88.3% | 14.3% |
| TON_IoT | 90.8% | 26.6% |
| **CICIoV2024** | **0.3%** | **99.9%** |

CICIoV2024 in the flat CAN-frame representation cannot support a
held-out claim and is excluded. The paper reports the robust results
also on the deduplicated held-out rows. `audit/audit_leakage.py` is the
earlier audit, which compared all CSV columns including identifiers and
therefore reported lower overlaps.

## Caveats

- Robustness is measured against a **feature-constrained** white-box
  adversary (PGD with cross-entropy and margin losses, 50 steps,
  per-sample worst case). The projection does not model dependencies
  between features, no perturbed vector is shown to be sendable traffic,
  and AutoAttack was not run.
- Claims rest on **two** benchmarks, CICIoMT2024 and TON_IoT. CICIoT2023
  is reported without a claim.
- The ablation exists only with the sequence expansion.
- The standardization statistics are computed on the whole subset
  before the split.
