"""Table IV cost per backbone for R3 (reviewer R1-2b), main setting seq-len 1.

Replaces benchmark_complexity.py, whose numbers came from a 2048-row
synthetic "epoch" at seq-len 50 with plain CE-PGD. Here:
  * one epoch = 68,000 rows (the balanced per-task training set) in batches
    of 512, the training batch size;
  * adversarial epoch = the TRADES objective actually used (K = 7, eps 0.10,
    alpha 0.02, beta 6) plus the Adam step; clean epoch = CE plus Adam step;
  * 1 warm-up epoch, then the median of 3 timed epochs;
  * TF32 off, as in all R3 runs;
  * latency: GPU at batch 1 and batch 512, CPU (1 thread) at batch 1,
    median of 200 calls after 20 warm-up calls.
Training time of a full continual run per method comes from the run logs,
not from here (see analyze_cost_r3.py).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'cat'))

import argparse, csv, statistics, time
import torch
import torch.nn.functional as F

from run_paper3_exp1 import build_model
from adversarial_training import trades_loss

BACKBONES = ["dnn", "lstm", "transformer", "rdt", "aam_trans_no_gates", "aam_trans"]


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def epoch(model, x, y, dev, adv, batch=512):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    model.train(); sync(dev); t0 = time.perf_counter()
    for i in range(0, len(x), batch):
        xb, yb = x[i:i + batch], y[i:i + batch]
        loss = (trades_loss(model, xb, yb, 0.10, 0.02, 7, beta=6.0) if adv
                else F.cross_entropy(model(xb)["logits"], yb))
        opt.zero_grad(); loss.backward(); opt.step()
    sync(dev)
    return time.perf_counter() - t0


@torch.no_grad()
def latency_ms(model, xb, dev, n=200, warm=20):
    model.eval(); ts = []
    for k in range(warm + n):
        sync(dev); t0 = time.perf_counter(); model(xb); sync(dev)
        if k >= warm:
            ts.append(time.perf_counter() - t0)
    return 1000 * statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-features", type=int, default=39)
    ap.add_argument("--n-classes", type=int, default=10)
    ap.add_argument("--rows", type=int, default=68000)
    ap.add_argument("--out", default="runs_r3/cost_r3.csv")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    torch.manual_seed(0)
    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    x = torch.randn(a.rows, 1, a.n_features, device=dev)
    y = torch.randint(0, a.n_classes, (a.rows,), device=dev)
    rows = []
    for bb in BACKBONES:
        torch.backends.cudnn.enabled = bb != "lstm"   # as in training
        m = build_model(bb, a.n_features, a.n_classes, 1).to(dev)
        n_par = sum(p.numel() for p in m.parameters())
        epoch(m, x, y, dev, True)                      # warm-up
        t_adv = statistics.median(epoch(m, x, y, dev, True) for _ in range(3))
        t_cln = statistics.median(epoch(m, x, y, dev, False) for _ in range(3))
        g1 = latency_ms(m, x[:1], dev)
        g512 = latency_ms(m, x[:512], dev)
        mc = m.to("cpu")
        c1 = latency_ms(mc, x[:1].cpu(), torch.device("cpu"))
        r = dict(backbone=bb, params=n_par,
                 cat_state_MB=round(2 * n_par * 4 / 2**20, 2),
                 epoch_s_trades=round(t_adv, 2), epoch_s_clean=round(t_cln, 2),
                 trades_x=round(t_adv / t_cln, 1),
                 gpu_ms_b1=round(g1, 3), gpu_ms_per_sample_b512=round(g512 / 512, 4),
                 cpu_ms_b1=round(c1, 3), device=name)
        rows.append(r); print(r, flush=True)
        del m, mc; torch.cuda.empty_cache()
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
