"""Table VII (architecture) for R3, main setting (seq-len 1), new R2-7 protocol.

CAT on six backbones. The plain Transformer row is runs_r3/r28/cat (same
settings), read from eval_r28_robust.csv. Pooled over CICIoMT + TONIoT x 5
seeds (n = 10). Omnibus: Friedman. Pairwise vs Transformer: exact sign-flip
permutation test, Holm-corrected within each metric.
"""
import itertools
import numpy as np
import os
import pandas as pd
from scipy.stats import friedmanchisquare
R3 = os.environ.get("R3_RUNS", "results/r3")   # or runs_r3 after rerunning

DS = ["CICIoMT", "TONIoT"]
BB = ["transformer", "dnn", "lstm", "rdt", "aam_trans", "aam_trans_no_gates"]
METRICS = ["clean", "pgdce_0.1", "worst_0.1", "clean_dedup", "worst_0.1_dedup"]


def flip_p(x):
    s = np.array(list(itertools.product([1, -1], repeat=len(x))), dtype=np.int8)
    t = np.abs(s @ x) / len(x)
    return float((t >= abs(x.mean()) - 1e-12).mean())


def holm(p):
    p = np.asarray(p); o = np.argsort(p); out = np.empty(len(p)); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(p) - k) * p[i])); out[i] = run
    return out


a = pd.read_csv(R3 + "/eval_arch_robust_v2.csv")
t = pd.read_csv(R3 + "/eval_r28_robust_v2.csv")
t = t[t.config == "cat"].assign(config="transformer")
d = pd.concat([a, t])
d = d[d.dataset.isin(DS)]
cnt = d.groupby("config").size()
assert all(cnt.get(b, 0) == 10 for b in BB), cnt

piv = {m: d.pivot_table(index=["dataset", "seed"], columns="config", values=m)[BB] for m in METRICS}

print("Mean (n=10) per backbone")
print(pd.DataFrame({m: piv[m].mean() for m in METRICS}).round(3).to_string())
for ds in DS:
    print(f"\n{ds} mean (n=5)")
    print(pd.DataFrame({m: piv[m].xs(ds).mean() for m in ["clean", "worst_0.1"]}).round(3).T.to_string())

print("\nFriedman + spread")
for m in METRICS:
    X = piv[m].values
    chi, p = friedmanchisquare(*X.T)
    mu = piv[m].mean()
    print(f"{m:16s} chi2={chi:5.2f} p={p:.3f}  spread={mu.max()-mu.min():.3f}")

print("\nPairwise vs Transformer (diff = backbone - transformer), Holm within metric")
for m in METRICS:
    rows = []
    for b in BB[1:]:
        x = (piv[m][b] - piv[m]["transformer"]).values
        rows.append((b, x.mean(), flip_p(x)))
    ph = holm([r[2] for r in rows])
    for (b, dm, p), q in zip(rows, ph):
        print(f"{m:16s} {b:20s} {dm:+.3f} p={p:.3f} holm={q:.3f}")

# Gate ablation quoted in Section VI-I: AAT against AAT without gates,
# seed-paired over the two claim benchmarks (n = 10), sign-flip test.
print("\nAAT gates: aam_trans - aam_trans_no_gates (n=10)")
for m in ["clean", "worst_0.1"]:
    x = (piv[m]["aam_trans"] - piv[m]["aam_trans_no_gates"]).values
    print(f"{m:10s} {x.mean():+.3f} p={flip_p(x):.3f}")
