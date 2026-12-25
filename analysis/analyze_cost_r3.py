"""Table IV, training cost per method from the real R3 run logs (seq-len 1).

Training time of a run = from its "-- Task 1/T" line to its "CL metrics" line:
all T tasks of continual training, including per-task Fisher/teacher updates
and the seen-task accuracy check, excluding the final attack suite. All runs
in these logs ran one at a time on the same RTX 4050 laptop GPU, TF32 off,
nothing else on the GPU (log time ranges do not overlap).
"""
import re
from datetime import datetime
import os
import pandas as pd
R3 = os.environ.get("R3_RUNS", "results/r3")   # or runs_r3 after rerunning

LOGS = [R3 + "/r28.log", R3 + "/arch.log", R3 + "/arch2.log"]
TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})")
rows = []
for f in LOGS:
    tag = start = None
    for line in open(f, encoding="utf-8", errors="ignore"):
        m = re.match(r"^(\S+)_s(\d+)_(CICIoMT|TONIoT|CICIoT)\s*$", line.strip())
        if m:
            tag, start = m.groups(), None; continue
        t = TS.match(line)
        if not (t and tag):
            continue
        ts = datetime.strptime(t[1], "%Y-%m-%d %H:%M:%S,%f")
        if "-- Task 1/" in line:
            start = ts
        elif "CL metrics" in line and start:
            rows.append(dict(log=f, method=tag[0], seed=int(tag[1]), ds=tag[2],
                             train_min=(ts - start).total_seconds() / 60))
            tag = start = None
d = pd.DataFrame(rows)
d = d[d.ds.isin(["CICIoMT", "TONIoT"])]
g = d.groupby(["method", "ds"]).train_min.agg(["count", "mean", "std"]).unstack("ds")
ref = d[d.method == "transformer_noCL"].groupby("ds").train_min.mean()
rel = d.groupby(["method", "ds"]).train_min.mean().unstack("ds") / ref
print(g.round(2).to_string())
print("\nRelative to SeqAT (transformer_noCL)")
print(rel.round(2).to_string())
d.to_csv(R3 + "/train_time_r3.csv", index=False)
