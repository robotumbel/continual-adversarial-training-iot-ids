"""R3 integrity audit on the MODEL'S input features (Table II).

The previous audit (audit_leakage.py) compared every CSV column, including
identifier fields that the pipeline drops before training, so it understated
the overlap the model actually sees. Here, for each dataset and seed, with the
exact split of the main runs:
  distinct : share of unique feature vectors in the whole subset
  overlap  : share of held-out rows whose feature vector equals a training row
Vectors are the model's input features before standardization, rounded to
1e-6 (same key as eval_r3_robust.py).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'cat'))

import numpy as np
import pandas as pd
from config import LABEL_COLUMN, BENIGN_LABELS, TEST_SIZE
from data_loader import load_dataset

SEEDS = [1, 7, 13, 21, 42]


def keys(a):
    return [r.tobytes() for r in np.round(a.astype(np.float64), 6)]


for ds in ["CICIoMT", "TONIoT", "CICIoT", "CICIoV"]:
    dis, ov = [], []
    for s in SEEDS:
        d = load_dataset(csv_path=f"balanced_data_ss100k/balanced_{ds}.csv", dataset_name=ds,
                         label_column=LABEL_COLUMN, mode="multiclass", sample_frac=1.0,
                         test_size=TEST_SIZE, seq_len=1, seq_noise=0.0, random_seed=s,
                         benign_label=BENIGN_LABELS.get(ds), force_frac=True,
                         balance_train_only=True, sel_size=0.15)
        ktr, kva = keys(d["X_train_raw"]), keys(d["X_val_raw"])
        tr = set(ktr)
        ov.append(np.mean([k in tr for k in kva]))
        if s == SEEDS[0]:
            df = pd.read_csv(f"balanced_data_ss100k/balanced_{ds}.csv")
            X = df[list(d["feature_names"])].apply(pd.to_numeric, errors="coerce").fillna(0)
            dis = 100 * len(set(keys(X.to_numpy()))) / len(X)
    print(f"{ds}: distinct {dis:.1f}% of {len(X)} | overlap {100*np.mean(ov):.1f}% (min {100*min(ov):.1f}, max {100*max(ov):.1f})", flush=True)
