"""R3 result figures from the main-setting runs (seq-len 1, runs_r3/r28).

  fig_taskmatrix.pdf   mean task-accuracy matrices on CICIoMT2024:
                       Seq-AT, Replay, CAT, CAT-adv
  fig_forget_curve.pdf mean accuracy over the families seen so far, TON_IoT

R[i, j] (row i, column j) is the accuracy on task i after training through
task j, averaged over the five seeds.
"""
import glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R3 = os.environ.get("R3_RUNS", "results/r3")   # or runs_r3 after rerunning

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(R3, "r28")
FIGS = os.environ.get("R3_FIGS", "figs")
os.makedirs(FIGS, exist_ok=True)
CFG = [("seqat", "transformer_noCL", "Seq-AT", "#7f7f7f"),
       ("replay", "transformer_cl_replay", "Replay", "#e69f00"),
       ("rbc", "transformer_cl_bic", "RBC", "#009e73"),
       ("cat", "transformer_cl_cat", "CAT", "#56b4e9"),
       ("cat_adv", "transformer_cl_robustcat", "CAT-adv", "#0072b2")]


def taskmat(cfg, tag, ds):
    fs = sorted(glob.glob(os.path.join(RUNS, cfg, f"taskmat_{tag}_s*_{ds}.csv")))
    assert len(fs) == 5, (cfg, ds, len(fs))
    mats = [pd.read_csv(f) for f in fs]
    return np.mean([m.values for m in mats], axis=0), list(mats[0].columns)


def fig_taskmatrix(ds="CICIoMT"):
    panels = [c for c in CFG if c[0] in ("seqat", "replay", "cat", "cat_adv")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2))
    for ax, (cfg, tag, title, _) in zip(axes, panels):
        M, cols = taskmat(cfg, tag, ds)
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=5.5)
        ax.set_yticks(range(len(cols)))
        ax.set_yticklabels(cols if ax is axes[0] else [], fontsize=5.5)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("after training through", fontsize=5.8)
        if ax is axes[0]:
            ax.set_ylabel("accuracy on task", fontsize=5.8)
        for i in range(M.shape[0]):
            for j in range(i, M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4.6,
                        color="white" if M[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.02).ax.tick_params(labelsize=5.5)
    out = os.path.join(FIGS, "fig_taskmatrix.pdf")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("written", out)


def fig_forget(ds="TONIoT"):
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for cfg, tag, label, col in CFG:
        M, _ = taskmat(cfg, tag, ds)
        curve = [M[:j + 1, j].mean() for j in range(M.shape[1])]
        ax.plot(range(1, len(curve) + 1), curve, marker="o", ms=2.8, lw=1.2,
                color=col, label=label)
    ax.set_xlabel("attack families seen", fontsize=7)
    ax.set_ylabel("mean accuracy on families seen", fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.tick_params(labelsize=6.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(lw=0.4, alpha=0.35)
    ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    out = os.path.join(FIGS, "fig_forget_curve.pdf")
    fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=150)
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    fig_taskmatrix()
    fig_forget()
