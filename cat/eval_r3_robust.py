"""R3 checkpoint re-evaluation for Reviewer 2 (comments 7 and m1).

Re-attacks the saved final models; no retraining. Differences from the
in-training evaluation (evaluation.evaluate_robustness):
  * attacks are crafted in eval() mode (the original crafted them in train()
    mode, with dropout active, which weakens gradient attacks);
  * a projection-only control (zero perturbation, then the feature-constraint
    projection) separates the effect of the projection from the attack;
  * a stronger white-box attack: 50-step PGD with random start, CE and
    Carlini-Wagner margin losses, projection after the attack or at every step;
  * an epsilon sweep, and a per-sample worst case over all valid attacks;
  * clean and robust MCC recomputed on test rows that do not duplicate a
    training row (Reviewer 2, minor comment 1).
Uses the same stratified 3000-sample attack subset as the original run, so
the Clean column reproduces the master CSV (checked and reported).

    python eval_r3_robust.py                    # everything, resumable
    python eval_r3_robust.py --configs cat --datasets CICIoMT --seeds 1
    # R2-8 checkpoints (no sequence expansion):
    python eval_r3_robust.py --runs "runs_r3/r28/{cfg}" --seq-len 1 --seq-noise 0 \
        --configs seqat replay cat cat_adv rbc derpp erace joint --out runs_r3/eval_r28_robust.csv
"""
import argparse, csv, glob, json, os, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef

from config import LABEL_COLUMN, BENIGN_LABELS, SEQ_LEN, SEQ_NOISE_STD, TEST_SIZE
from data_loader import load_dataset
from task_splitter import split_into_attack_tasks, build_family_mapping
from attacks.constraints import FeatureConstraintClassifier
from continual_adversarial import BiasCorrection, BiCWrapped
from run_paper3_exp1 import build_model

CONFIGS = ["seqft", "seqat", "replay", "ewckd", "cat", "cat_adv", "rrep_kd",
           "bic", "rbc", "derpp", "erace", "joint"]
EPS_SWEEP = [0.05, 0.10, 0.15, 0.20]
EPS = 0.10
STEPS = 50
OUT = "runs_r3/eval_r3_robust.csv"
RUNS = "runs_r3/p[01]_{ds}/{cfg}"


def subset_idx(y, max_atk=3000):
    """Identical to evaluation.evaluate_robustness (seeded stratified)."""
    if len(y) <= max_atk:
        return np.arange(len(y))
    rng = np.random.default_rng(42)
    keep, per = [], max(1, max_atk // max(1, len(np.unique(y))))
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        keep.extend(rng.choice(ci, size=min(len(ci), per), replace=False).tolist())
    if len(keep) < max_atk:
        rest = np.setdiff1d(np.arange(len(y)), np.array(keep))
        keep.extend(rng.choice(rest, size=min(len(rest), max_atk - len(keep)),
                               replace=False).tolist())
    return np.array(sorted(keep))


@torch.no_grad()
def predict(model, x, dev, bs=1024):
    model.eval()
    return torch.cat([model(x[i:i + bs].to(dev))["logits"].argmax(1).cpu()
                      for i in range(0, len(x), bs)]).numpy()


def margin_loss(logits, y):
    """Carlini-Wagner margin: best wrong logit minus true logit."""
    true = logits.gather(1, y[:, None]).squeeze(1)
    other = logits.clone()
    other.scatter_(1, y[:, None], -1e9)
    return (other.max(1).values - true).mean()


def pgd(model, x, y, dev, eps, loss="ce", proj=None, every_step=False,
        steps=STEPS, bs=500, seed=0):
    """L-inf PGD in standardised units, eval mode, random start.
    proj: callable(tensor)->tensor, the feature-constraint projection."""
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    alpha = 2.5 * eps / steps
    out = []
    for i in range(0, len(x), bs):
        x0 = x[i:i + bs].to(dev); yb = y[i:i + bs].to(dev)
        d = (torch.rand(x0.shape, generator=g) * 2 - 1).to(dev) * eps
        xa = (x0 + d).detach()
        for _ in range(steps):
            xa.requires_grad_(True)
            lg = model(xa)["logits"]
            l = F.cross_entropy(lg, yb) if loss == "ce" else margin_loss(lg, yb)
            gr, = torch.autograd.grad(l, xa)
            with torch.no_grad():
                xa = x0 + torch.clamp(xa + alpha * gr.sign() - x0, -eps, eps)
                if every_step and proj is not None:
                    xa = proj(xa)
            xa = xa.detach()
        if proj is not None and not every_step:
            xa = proj(xa)
        out.append(xa.cpu())
    return torch.cat(out)


def mcc(y, p):
    return float(matthews_corrcoef(y, p))


def worst_pred(y, preds):
    """Per sample: the first wrong prediction across attacks, else correct."""
    w = y.copy()
    for p in preds:
        hit = (w == y) & (p != y)
        w[hit] = p[hit]
    return w


def row_keys(a):
    return [r.tobytes() for r in np.round(a.astype(np.float64), 6)]


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    done = set()
    OUT = a.out
    if os.path.exists(OUT):
        with open(OUT, newline="") as fh:
            done = {(r["dataset"], r["config"], int(r["seed"])) for r in csv.DictReader(fh)}
    fh = open(OUT, "a", newline="")
    w = None
    for ds in a.datasets:
        for seed in a.seeds:
            todo = [c for c in a.configs if (ds, c, seed) not in done]
            if not todo:
                continue
            data = load_dataset(
                csv_path=f"balanced_data_ss100k/balanced_{ds}.csv", dataset_name=ds,
                label_column=LABEL_COLUMN, mode="multiclass", sample_frac=1.0,
                test_size=TEST_SIZE, seq_len=a.seq_len, seq_noise=a.seq_noise,
                random_seed=seed, benign_label=BENIGN_LABELS.get(ds),
                force_frac=True, balance_train_only=True, sel_size=0.15)
            tasks, fams = split_into_attack_tasks(data, ds)
            c2f, _ = build_family_mapping(data["class_names"], ds)
            yv = c2f[data["y_val"]].astype(np.int64)
            sub = subset_idx(yv)
            xs = torch.tensor(data["X_val_seq"][sub], dtype=torch.float32)
            ys = torch.tensor(yv[sub])
            ysn = yv[sub]
            # test rows identical to a training row (R2-m1)
            tr = set(row_keys(data["X_train_raw"]))
            dup = np.array([k in tr for k in row_keys(data["X_val_raw"])])
            fcc = FeatureConstraintClassifier(bounds=a.proj)
            fcc.fit(data["X_train_unscaled"], data["feature_names"])
            proj = lambda t: fcc.project_tensor(t, data["scaler"])
            xv_all = torch.tensor(data["X_val_seq"], dtype=torch.float32)
            for cfg in todo:
                t0 = time.time()
                mf = glob.glob(os.path.join(a.runs.format(ds=ds, cfg=cfg), "paper3_exp1_master.csv"))
                assert len(mf) == 1, (ds, cfg, mf)
                rows = [r for r in csv.DictReader(open(mf[0], newline=""))
                        if int(r["seed"]) == seed and r["dataset"] == ds and r["status"] == "ok"]
                assert len(rows) == 1, (ds, cfg, seed)
                r0 = rows[0]
                tag = f"{r0['backbone']}_{r0['variant']}_s{seed}_{ds}"
                d0 = os.path.dirname(mf[0])
                # cuDNN RNN refuses backward in eval() mode; the native kernel computes
                # the same function, so cuDNN is disabled for the LSTM only.
                torch.backends.cudnn.enabled = (r0["backbone"] != "lstm")
                model = build_model(r0["backbone"], data["n_features"], len(fams), a.seq_len)
                model.load_state_dict(torch.load(os.path.join(d0, f"model_{tag}.pth"),
                                                 map_location="cpu"))
                model = model.to(dev).eval()
                bj = os.path.join(d0, f"bias_{tag}.json")
                if os.path.exists(bj):
                    bc = BiasCorrection()
                    for idx, al, be in json.load(open(bj)):
                        bc.add_stage(idx, al, be)
                    model = BiCWrapped(model, bc).to(dev).eval()
                res = {"dataset": ds, "config": cfg, "seed": seed,
                       "dup_frac": round(float(dup.mean()), 4)}
                p_all = predict(model, xv_all, dev)
                res["clean_full"] = mcc(yv, p_all)
                res["clean_full_dedup"] = mcc(yv[~dup], p_all[~dup])
                P = {"clean": predict(model, xs, dev)}
                res["clean_csv"] = float(r0["clean_mcc"])
                P["proj_only"] = predict(model, proj(xs.to(dev)).cpu(), dev)
                for e in EPS_SWEEP:
                    P[f"pgdce_{e}"] = predict(model, pgd(model, xs, ys, dev, e, "ce", proj, seed=seed), dev)
                P["pgdcw_0.1"] = predict(model, pgd(model, xs, ys, dev, EPS, "cw", proj, seed=seed), dev)
                P["pgdce_step_0.1"] = predict(model, pgd(model, xs, ys, dev, EPS, "ce", proj, True, seed=seed), dev)
                P["pgdce_noproj_0.1"] = predict(model, pgd(model, xs, ys, dev, EPS, "ce", None, seed=seed), dev)
                P["worst_0.1"] = worst_pred(ysn, [P[k] for k in
                                ("proj_only", "pgdce_0.1", "pgdcw_0.1", "pgdce_step_0.1")])
                nd = ~dup[sub]
                for k, p in P.items():
                    res[k] = mcc(ysn, p)
                for k in ("clean", "pgdce_0.1", "worst_0.1"):
                    res[k + "_dedup"] = mcc(ysn[nd], P[k][nd])
                res["minutes"] = round((time.time() - t0) / 60, 2)
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(res))
                    if fh.tell() == 0:
                        w.writeheader()
                w.writerow(res); fh.flush()
                print(f"{ds} s{seed} {cfg:8s} clean {res['clean']:.3f} (csv {res['clean_csv']:.3f}) "
                      f"proj {res['proj_only']:.3f} pgd {res['pgdce_0.1']:.3f} "
                      f"worst {res['worst_0.1']:.3f} | {res['minutes']} min", flush=True)
                del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["CICIoMT", "TONIoT", "CICIoT"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 7, 13, 21, 42])
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--runs", default=RUNS,
                    help="Run-dir template with {ds} and {cfg}; R2-8: runs_r3/r28/{cfg}")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--seq-noise", type=float, default=SEQ_NOISE_STD)
    ap.add_argument("--proj", default="legacy", choices=["legacy", "data"],
                    help="feasibility set: 'legacy' (Tukey fences + protocol rounding, "
                         "excludes many clean rows) or 'data' (train min/max, rounding "
                         "only for integer-valued columns; R3).")
    ap.add_argument("--out", default=OUT)
    main(ap.parse_args())
