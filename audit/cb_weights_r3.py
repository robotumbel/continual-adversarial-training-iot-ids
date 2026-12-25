"""R2-1: report the class weights actually used by the corrected (cb_batch)
class-balanced focal loss, main setting (seq-len 1, split-safe, sel 0.15).

Rebuilds each task stream with the training code's own loader, task
splitter and ClassBalancedReservoir, draws the same batches as CAT
(512 current rows + 256 replayed rows), and applies the weight formula of
losses.ClassBalancedFocalLoss in per-batch mode. Also reports the legacy
per-task weights for comparison. Output: runs_r3/cb_weights_r3.csv.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'cat'))

import os
import numpy as np
import pandas as pd
from config import LABEL_COLUMN, BENIGN_LABELS, TEST_SIZE
from data_loader import load_dataset
from task_splitter import split_into_attack_tasks
from imbalance import ClassBalancedReservoir

ETA, B, RHO, NB = 0.9999, 512, 0.5, 200
DIR = "balanced_data_ss100k"


def w_batch(y):
    cls, n = np.unique(y, return_counts=True)
    w = (1 - ETA) / (1 - ETA ** n.astype(float))
    return dict(zip(cls, w / w.mean()))


def w_task(y, K):
    n = np.maximum(np.bincount(y, minlength=K).astype(float), 1.0)
    w = (1 - ETA) / (1 - ETA ** n)
    return w / w.sum() * K


rows = []
for ds in ["CICIoMT", "TONIoT", "CICIoT"]:
    for seed in [1, 7, 13, 21, 42]:
        rng = np.random.default_rng(seed)
        data = load_dataset(csv_path=os.path.join(DIR, f"balanced_{ds}.csv"),
                            dataset_name=ds, label_column=LABEL_COLUMN,
                            mode="multiclass", sample_frac=1.0, test_size=TEST_SIZE,
                            seq_len=1, seq_noise=0.0, random_seed=seed,
                            benign_label=BENIGN_LABELS.get(ds), force_frac=True,
                            balance_train_only=True, sel_size=0.15)
        tasks, _ = split_into_attack_tasks(data, ds)
        K = int(max(t["y_train"].max() for t in tasks)) + 1
        mem = ClassBalancedReservoir(100, random_seed=seed)
        for ti, t in enumerate(tasks):
            y = t["y_train"].astype(np.int64)
            wt = w_task(y, K)
            present = np.unique(y)
            for _ in range(NB):
                yb = rng.choice(y, B, replace=False)
                if mem.size > 0:
                    _, yr = mem.sample(int(round(RHO * B)))
                    yb = np.concatenate([yb, np.asarray(yr, dtype=np.int64)])
                for c, w in w_batch(yb).items():
                    rows.append(dict(dataset=ds, seed=seed, task=ti + 1, cls=int(c),
                                     role="benign" if c == 0 else
                                     ("current" if c in present else "replayed"),
                                     n=int((yb == c).sum()), w=w,
                                     w_legacy=wt[c]))
            mem.add_task_data(t["X_train"], y)
d = pd.DataFrame(rows)
os.makedirs("runs_r3", exist_ok=True)
d.to_csv("runs_r3/cb_weights_r3.csv", index=False)
d.groupby(["dataset", "seed", "task", "role"]).w.describe().round(4).to_csv("runs_r3/cb_weights_summary_r3.csv")
g = d[d.task > 1].groupby(["dataset", "role"]).agg(
    n_med=("n", "median"), w_med=("w", "median"), w_min=("w", "min"),
    w_max=("w", "max"), legacy_med=("w_legacy", "median"))
print(g.round(4).to_string())
t1 = d[d.task == 1].groupby(["dataset", "role"]).agg(
    w_min=("w", "min"), w_max=("w", "max"), legacy_med=("w_legacy", "median"))
print("task 1\n", t1.round(5).to_string())
print("overall corrected range", round(d.w.min(), 3), round(d.w.max(), 3))
