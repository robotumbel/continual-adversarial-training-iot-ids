"""Generate every R3 results table and in-text number from the run CSVs.

Main setting (Section 13 of the roadmap): no sequence expansion, seq-len 1,
runs_r3/r28 + runs_r3/eval_r28_robust.csv. Expansion runs (seq-len 50,
runs_r3/p0_*, p1_*) feed only the R2-8 comparison and the ablation table.

Metrics. cMCC: clean MCC on the stratified 3000-row evaluation subset
(equal to clean_mcc of the training record). rMCC: per-sample
worst case over {projection only, PGD-CE-50, PGD-CW-50, PGD-CE-50 with
per-step projection} at eps 0.10, on the stratified 3000-row subset, model in
eval mode (eval_r3_robust.py). "dedup": the same, after removing test rows
whose feature vector equals a training row.

Statistics. n = 10 (CICIoMT + TON_IoT x 5 seeds), seed-paired differences,
exact two-sided sign-flip permutation test, Holm within each family,
percentile bootstrap CI of the mean difference (10,000 resamples, seed 0).
CICIoT2023 is reported but carries no claim.

Writes tables_r3/*.tex and tables_r3/numbers.tex (\newcommand macros).
Usage: python make_tables_r3.py
"""
import glob, itertools, os
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
R3 = os.environ.get("R3_RUNS", "results/r3")   # or runs_r3 after rerunning

OUT = os.environ.get("R3_TABLES", "tables_r3")
# Corrected feasibility set (--proj data, roadmap section 16). Set R3_PROJ=legacy
# to rebuild the tables from the withdrawn projection.
PROJ = os.environ.get("R3_PROJ", "data")


def fpp(p):
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def EV(path):
    return path.replace(".csv", "_v2.csv") if PROJ == "data" else path

CLAIM = ["CICIoMT", "TONIoT"]
DSNAME = {"CICIoMT": "CICIoMT2024", "TONIoT": "TON\\_IoT", "CICIoT": "CICIoT2023"}
MAIN = ["seqat", "replay", "cat", "cat_adv", "rbc", "derpp", "erace", "joint"]
NAME = {"seqft": "Seq-FT (no AT, no CL)", "seqat": "Seq-AT", "seqat_ce": "Seq-AT, plain CE",
        "ewc": "Seq-AT + EWC", "kd": "Seq-AT + KD", "ewckd": "Seq-AT + EWC + KD",
        "replay": "Replay", "replay_ewc": "Replay + EWC", "replay_kd": "Replay + KD",
        "replay_kdpure": "Replay + KD, pure distillation", "cat": "CAT",
        "cat_ce": "CAT, plain CE", "cat_beta0": "CAT, $\\beta=0$",
        "rrep_kd": "CAT-adv without EWC", "cat_adv": "CAT-adv",
        "bic": "BiC", "rbc": "RBC", "derpp": "DER++", "erace": "ER-ACE",
        "joint": "Joint (upper bound)"}
R, W = "clean", "worst_0.1"


# ---------------------------------------------------------------- loading
def masters(pattern):
    rows = []
    for f in glob.glob(pattern):
        d = pd.read_csv(f)
        d["config"] = os.path.basename(os.path.dirname(f))
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    return d[d.status == "ok"]


def load_main():
    m = masters(R3 + "/r28/*/paper3_exp1_master.csv")
    e = pd.read_csv(EV(R3 + "/eval_r28_robust.csv"))
    d = m.merge(e, on=["dataset", "config", "seed"], suffixes=("_m", ""))
    assert len(d) == 120 and (d.clean - d.clean_csv).abs().max() < 1e-9
    return d


def load_seq50():
    m = masters(R3 + "/p[01]_*/*/paper3_exp1_master.csv")
    e = pd.read_csv(EV(R3 + "/eval_r3_robust.csv"))
    return m.merge(e, on=["dataset", "config", "seed"], suffixes=("_m", ""))


# ---------------------------------------------------------------- stats
def flip_p(x):
    s = np.array(list(itertools.product([1, -1], repeat=len(x))), dtype=np.int8)
    return float((np.abs(s @ x) / len(x) >= abs(x.mean()) - 1e-12).mean())


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i])); out[i] = run
    return out


def boot_ci(x, seed=0):
    b = np.random.default_rng(seed).choice(x, (10000, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def paired(d, a, b, metric, dss):
    piv = d[d.dataset.isin(dss)].pivot_table(index=["dataset", "seed"],
                                             columns="config", values=metric)
    return (piv[a] - piv[b]).dropna().to_numpy()


# ---------------------------------------------------------------- format
def f3(x):
    return f"${x:.3f}$".replace("$-", "$-")


def fd(x):
    return f"${x:+.3f}$"


def fp(p):
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def ms(v):
    return f"${v.mean():.3f}${{\\tiny$\\pm{v.std(ddof=1):.3f}$}}"


def write(name, s):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(s)


NUM = {}


def num(key, val, fmt="{:.3f}"):
    NUM[key] = fmt.format(val) if not isinstance(val, str) else val


# ---------------------------------------------------------------- tables
def table_main(d):
    lines = []
    for c in MAIN:
        r = [NAME[c] if c not in ("cat", "cat_adv") else f"\\textbf{{{NAME[c]}}}"]
        for ds in CLAIM:
            g = d[(d.config == c) & (d.dataset == ds)]
            r += [ms(g.AA), ms(g.BWT) if c != "joint" else "--", ms(g[R]), ms(g[W])]
        g = d[(d.config == c) & (d.dataset == "CICIoT")]
        r += [ms(g[R]), ms(g[W])]
        lines.append(" & ".join(r) + " \\\\")
        if c == "cat_adv":
            lines.append("\\midrule")
    body = "\n".join(lines)
    write("tab_main.tex", f"""\\begin{{table*}}[!t]
\\caption{{Main results without sequence expansion, Transformer backbone. Mean $\\pm$ SD over five seeds. AA: average accuracy over tasks; BWT: backward transfer; cMCC: clean MCC; rMCC: per-sample worst-case MCC at $\\epsilon=0.10$ (Section~\\ref{{sec:exp-attacks}}). CICIoT2023 is reported but carries no claim (Section~\\ref{{sec:exp-data}}). Joint trains on all tasks at once, so BWT is undefined.}}\\label{{tab:main}}
\\centering\\scriptsize
\\setlength{{\\tabcolsep}}{{2.2pt}}
\\begin{{tabular}}{{@{{}}lcccccccccc@{{}}}}
\\toprule
& \\multicolumn{{4}}{{c}}{{CICIoMT2024}} & \\multicolumn{{4}}{{c}}{{TON\\_IoT}} & \\multicolumn{{2}}{{c}}{{CICIoT2023}} \\\\
\\cmidrule(lr){{2-5}}\\cmidrule(lr){{6-9}}\\cmidrule(lr){{10-11}}
Method & AA & BWT & cMCC & rMCC & AA & BWT & cMCC & rMCC & cMCC & rMCC \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
""")


CONFIRM = [("H1", "cat", "seqat", R), ("H1", "cat", "seqat", W),
           ("H2", "cat", "replay", R), ("H2", "cat", "replay", W),
           ("H3", "cat_adv", "cat", W), ("H3", "cat_adv", "cat", R)]
COMPAR = [("C", "cat_adv", "rbc", W), ("C", "cat_adv", "rbc", R),
          ("C", "cat_adv", "derpp", W), ("C", "cat_adv", "derpp", R),
          ("C", "cat_adv", "erace", W), ("C", "cat_adv", "erace", R),
          ("C", "joint", "cat_adv", W), ("C", "joint", "cat_adv", R)]
MNAME = {R: "cMCC", W: "rMCC", "worst_0.1_dedup": "rMCC dedup"}


def stats_rows(d, fam):
    rows = []
    for h, a, b, m in fam:
        x = paired(d, a, b, m, CLAIM)
        lo, hi = boot_ci(x)
        rows.append(dict(h=h, a=a, b=b, m=m, d=x.mean(), lo=lo, hi=hi, p=flip_p(x),
                         d1=paired(d, a, b, m, ["CICIoMT"]).mean(),
                         d2=paired(d, a, b, m, ["TONIoT"]).mean(),
                         d3=paired(d, a, b, m, ["CICIoT"]).mean(),
                         dd=paired(d, a, b, "worst_0.1_dedup" if m == W else "clean_dedup",
                                   CLAIM).mean()))
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r["q"] = q
    return rows


def table_stats(d):
    out, allrows = [], []
    for title, fam in (("Confirmatory (Holm over six tests)", CONFIRM),
                       ("Comparators (Holm over eight tests)", COMPAR)):
        rows = stats_rows(d, fam); allrows += rows
        out.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for r in rows:
            lab = f"{r['h']}: " if r["h"] != "C" else ""
            star = "$^{*}$" if r["q"] < 0.05 else ""
            out.append(" & ".join([
                f"{lab}{NAME[r['a']].replace(' (upper bound)', '')} $-$ {NAME[r['b']].replace(' (upper bound)', '')}",
                MNAME[r["m"]], fd(r["d"]) + star,
                f"$[{r['lo']:+.3f}, {r['hi']:+.3f}]$", fp(r["p"]), fp(r["q"]),
                fd(r["d1"]), fd(r["d2"]), fd(r["dd"])]) + " \\\\")
    body = "\n".join(out)
    write("tab_stats.tex", f"""\\begin{{table*}}[!t]
\\caption{{Statistical tests, main setting. $\\Delta$: mean seed-paired difference over CICIoMT2024 and TON\\_IoT ($n=10$), with percentile-bootstrap 95\\% CI; $p$: exact two-sided sign-flip permutation test; $p_{{\\mathrm{{Holm}}}}$: Holm-adjusted within each block. With $n=10$ the smallest attainable $p$ is $2/1024\\approx0.002$. Per-dataset columns are descriptive. ``Dedup'' repeats $\\Delta$ after removing test rows that duplicate a training row. $^{{*}}$: $p_{{\\mathrm{{Holm}}}}<0.05$.}}\\label{{tab:stats}}
\\centering\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}llccccccc@{{}}}}
\\toprule
Contrast & Metric & $\\Delta$ ($n=10$) & 95\\% CI & $p$ & $p_{{\\mathrm{{Holm}}}}$ & $\\Delta$ CICIoMT & $\\Delta$ TON & $\\Delta$ dedup \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
""")
    for r in allrows:
        k = f"{r['a']}{r['b']}{MNAME[r['m']]}".replace("_", "").replace(" ", "").replace("+", "p")
        k = "".join(ch for ch in k if ch.isalpha())
        num("d" + k, r["d"], "{:+.3f}"); num("p" + k, r["p"]); num("q" + k, r["q"])
        num("lo" + k, r["lo"], "{:+.3f}"); num("hi" + k, r["hi"], "{:+.3f}")
    return allrows


ATTACKS = [("clean", "Clean (subset)"), ("proj_only", "Projection only"),
           ("pgdce_0.05", "PGD-CE, $\\epsilon=0.05$"), ("pgdce_0.1", "PGD-CE, $\\epsilon=0.10$"),
           ("pgdce_0.15", "PGD-CE, $\\epsilon=0.15$"), ("pgdce_0.2", "PGD-CE, $\\epsilon=0.20$"),
           ("pgdcw_0.1", "PGD-CW, $\\epsilon=0.10$"),
           ("pgdce_step_0.1", "PGD-CE, per-step proj., $\\epsilon=0.10$"),
           ("pgdce_noproj_0.1", "PGD-CE, no projection, $\\epsilon=0.10$"),
           ("worst_0.1", "Per-sample worst case, $\\epsilon=0.10$"),
           ("clean_dedup", "Clean, deduplicated"),
           ("worst_0.1_dedup", "Worst case, deduplicated")]
ATT_CFG = ["seqat", "replay", "cat", "cat_adv", "rbc", "joint"]


def table_attacks(d):
    head = " & ".join(NAME[c].replace(" (upper bound)", "") for c in ATT_CFG)
    lines = []
    for ds in CLAIM:
        lines.append(f"\\multicolumn{{{len(ATT_CFG)+1}}}{{@{{}}l}}{{\\emph{{{DSNAME[ds]}}}}} \\\\")
        for col, lab in ATTACKS:
            vals = [d[(d.config == c) & (d.dataset == ds)][col].mean() for c in ATT_CFG]
            lines.append(lab + " & " + " & ".join(f3(v) for v in vals) + " \\\\")
    body = "\n".join(lines)
    write("tab_attacks.tex", f"""\\begin{{table}}[!t]
\\caption{{MCC under each attack, main setting, mean over five seeds, on the stratified 3000-row evaluation subset. All attacks run with the model in evaluation mode, 50 steps, random start, step $2.5\\epsilon/50$; except where stated the perturbation is projected onto the feasibility set once, after the last step. The worst case is taken per sample over projection only, PGD-CE, PGD-CW and per-step projection at $\\epsilon=0.10$. ``Deduplicated'': the subset without the held-out rows whose model features equal a training row (Section~\\ref{{sec:exp-integrity}}).}}\\label{{tab:attacks}}
\\centering\\scriptsize
\\setlength{{\\tabcolsep}}{{2.5pt}}
\\begin{{tabular}}{{@{{}}l{'c'*len(ATT_CFG)}@{{}}}}
\\toprule
Attack & {head} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")
    tag = {"clean": "Clean", "proj_only": "Proj", "pgdce_0.2": "PgdTwenty",
           "pgdcw_0.1": "Cw", "pgdce_0.1": "Pgd", "pgdce_noproj_0.1": "Noproj",
           "worst_0.1": "Worst", "pgdce_0.05": "PgdFive", "pgdce_0.15": "PgdFifteen",
           "pgdce_step_0.1": "Step"}
    for ds in CLAIM:
        for c in ATT_CFG:
            g = d[(d.config == c) & (d.dataset == ds)]
            for col, t in tag.items():
                num("a" + c.replace("_", "") + ds + t, g[col].mean())


def table_seq(d1, d50):
    lines = []
    for c in MAIN:
        r = [NAME[c].replace(" (upper bound)", "")]
        for m in (R, W):
            a = d50[(d50.config == c) & d50.dataset.isin(CLAIM)].sort_values(["dataset", "seed"])
            b = d1[(d1.config == c) & d1.dataset.isin(CLAIM)].sort_values(["dataset", "seed"])
            x = b[m].to_numpy() - a[m].to_numpy()
            r += [f3(a[m].mean()), f3(b[m].mean()), fd(x.mean()), fp(flip_p(x))]
        for dd in (d50, d1):
            r.append(f3(dd[(dd.config == c) & (dd.dataset == "CICIoT")][W].mean()))
        lines.append(" & ".join(r) + " \\\\")
    body = "\n".join(lines)
    write("tab_seq.tex", f"""\\begin{{table*}}[!t]
\\caption{{Effect of the sequence expansion (Reviewer question R2-8). ``Exp.'': each flow repeated as 50 time steps with Gaussian jitter $\\mathcal{{N}}(0,0.01^2)$, the setting of the previous version; ``None'': one token per flow, the main setting of this version. Pooled over CICIoMT2024 and TON\\_IoT ($n=10$); $\\Delta$ = None $-$ Exp., $p$ from the sign-flip test. Same evaluation protocol in both columns.}}\\label{{tab:seq}}
\\centering\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}lcccccccccc@{{}}}}
\\toprule
& \\multicolumn{{4}}{{c}}{{cMCC}} & \\multicolumn{{4}}{{c}}{{rMCC}} & \\multicolumn{{2}}{{c}}{{CICIoT2023 rMCC}} \\\\
\\cmidrule(lr){{2-5}}\\cmidrule(lr){{6-9}}\\cmidrule(lr){{10-11}}
Method & Exp. & None & $\\Delta$ & $p$ & Exp. & None & $\\Delta$ & $p$ & Exp. & None \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
""")


ABL = ["seqft", "seqat", "seqat_ce", "ewc", "kd", "ewckd", "replay", "replay_ewc",
       "replay_kd", "replay_kdpure", "cat", "cat_ce", "cat_beta0", "rrep_kd", "cat_adv"]
ABL_PAIRS = [("seqat", "seqft"), ("ewc", "seqat"), ("kd", "seqat"), ("ewckd", "seqat"),
             ("replay_ewc", "replay"), ("replay_kd", "replay"), ("replay_kdpure", "replay"),
             ("replay_kd", "replay_kdpure"), ("cat", "replay_kd"), ("cat", "cat_ce"),
             ("cat", "cat_beta0"), ("cat_adv", "rrep_kd")]


def table_ablation(d):
    have = set(d.config)
    lines = []
    for c in ABL:
        if c not in have:
            lines.append(f"{NAME[c]} & \\multicolumn{{4}}{{c}}{{(pending)}} \\\\"); continue
        r = [NAME[c]]
        for m in (R, W):
            for ds in CLAIM:
                r.append(f3(d[(d.config == c) & (d.dataset == ds)][m].mean()))
        lines.append(" & ".join(r) + " \\\\")
    pairs = [(a, b) for a, b in ABL_PAIRS if {a, b} <= have]
    st = {}
    for m in (R, W):
        xs = [paired(d, a, b, m, CLAIM) for a, b in pairs]
        st[m] = ([x.mean() for x in xs], holm([flip_p(x) for x in xs]))
    pl = []
    for i, (a, b) in enumerate(pairs):
        r = [f"{NAME[a]} $-$ {NAME[b]}"]
        for m in (R, W):
            r += [fd(st[m][0][i]), fp(st[m][1][i])]
        pl.append(" & ".join(r) + " \\\\")
    write("tab_ablation.tex", f"""\\begin{{table}}[!t]
\\caption{{Ablation of the continual mechanisms, \\emph{{with}} the sequence expansion of the previous version (these runs exist only in that setting). Top: mean over five seeds. Bottom: seed-paired differences pooled over the two benchmarks ($n=10$), $p_{{\\mathrm{{H}}}}$: sign-flip test, Holm-adjusted over the contrasts within each metric. The ablation is exploratory and outside the confirmatory family.}}\\label{{tab:ablation}}
\\centering\\scriptsize
\\setlength{{\\tabcolsep}}{{2pt}}
\\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\\toprule
& \\multicolumn{{2}}{{c}}{{cMCC}} & \\multicolumn{{2}}{{c}}{{rMCC}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
Training & CICIoMT & TON & CICIoMT & TON \\\\
\\midrule
{chr(10).join(lines)}
\\midrule
Contrast & $\\Delta$ cMCC & $p_{{\\mathrm{{H}}}}$ & $\\Delta$ rMCC & $p_{{\\mathrm{{H}}}}$ \\\\
\\midrule
{chr(10).join(pl)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


BB = ["transformer", "dnn", "lstm", "rdt", "aam_trans_no_gates", "aam_trans"]
BBNAME = {"transformer": "Transformer", "dnn": "MLP", "lstm": "LSTM", "rdt": "RDT",
          "aam_trans_no_gates": "AAT$^{-g}$", "aam_trans": "AAT"}


def table_arch():
    a = pd.read_csv(EV(R3 + "/eval_arch_robust.csv"))
    t = pd.read_csv(EV(R3 + "/eval_r28_robust.csv"))
    t = t[t.config == "cat"].assign(config="transformer")
    d = pd.concat([a, t]); d = d[d.dataset.isin(CLAIM)]
    assert d.groupby("config").size().reindex(BB).eq(10).all()
    piv = {m: d.pivot_table(index=["dataset", "seed"], columns="config", values=m)[BB]
           for m in (R, W)}
    q = {}
    for m in (R, W):
        ps = [flip_p((piv[m][b] - piv[m]["transformer"]).to_numpy()) for b in BB[1:]]
        q[m] = dict(zip(BB[1:], holm(ps)))
    lines = []
    for b in BB:
        r = [BBNAME[b]]
        for m in (R, W):
            r.append(ms(piv[m][b]))
            if b == "transformer":
                r += ["--", "--"]
            else:
                r += [fd((piv[m][b] - piv[m]["transformer"]).mean()), fp(q[m][b])]
        lines.append(" & ".join(r) + " \\\\")
    fr = {m: friedmanchisquare(*piv[m].to_numpy().T) for m in (R, W)}
    for m, tag in ((R, "Clean"), (W, "Rob")):
        num(f"friedman{tag}Chi", fr[m][0], "{:.2f}"); num(f"friedman{tag}P", fr[m][1])
        mu = piv[m].mean(); num(f"spread{tag}", mu.max() - mu.min())
    write("tab_arch.tex", f"""\\begin{{table}}[!t]
\\caption{{CAT on six backbones, main setting, pooled over CICIoMT2024 and TON\\_IoT ($n=10$). $\\Delta$: difference from the Transformer; $p_{{\\mathrm{{H}}}}$: sign-flip test, Holm-adjusted over the five comparisons within each metric. Friedman test over the six backbones: cMCC $\\chi^2={fr[R][0]:.2f}$, {fpp(fr[R][1])}; rMCC $\\chi^2={fr[W][0]:.2f}$, {fpp(fr[W][1])}.}}\\label{{tab:arch}}
\\centering\\scriptsize
\\setlength{{\\tabcolsep}}{{2.5pt}}
\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
& \\multicolumn{{3}}{{c}}{{cMCC}} & \\multicolumn{{3}}{{c}}{{rMCC}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}
Backbone & mean & $\\Delta$ & $p_{{\\mathrm{{H}}}}$ & mean & $\\Delta$ & $p_{{\\mathrm{{H}}}}$ \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def table_cost():
    c = pd.read_csv(R3 + "/cost_r3.csv").set_index("backbone")
    t = pd.read_csv(R3 + "/train_time_r3.csv")
    t = t[t.ds.isin(CLAIM)]
    lines = []
    for b in BB:
        r = c.loc[b]
        lines.append(" & ".join([BBNAME[b], f"${int(r.params):,}$".replace(",", "{,}"),
                                 f"${r.cat_state_MB:.2f}$", f"${r.epoch_s_trades:.2f}$",
                                 f"${r.epoch_s_clean:.2f}$", f"${r.trades_x:.1f}\\times$",
                                 f"${r.cpu_ms_b1:.2f}$"]) + " \\\\")
    meth = [("transformer_noCL", "seqat"), ("transformer_cl_replay", "replay"),
            ("transformer_cl_bic", "rbc"), ("transformer_cl_cat", "cat"),
            ("transformer_cl_robustcat", "cat_adv"), ("transformer_cl_derpp", "derpp"),
            ("transformer_cl_erace", "erace")]
    ref = t[t.method == "transformer_noCL"].groupby("ds").train_min.mean()
    ml = []
    for key, c2 in meth:
        g = t[t.method == key].groupby("ds").train_min.mean()
        mc = "\\multicolumn{2}{r}{%s}"
        ml.append(" & ".join([NAME[c2], mc % f"${g['CICIoMT']:.1f}$", mc % f"${g['TONIoT']:.1f}$",
                              mc % f"${(g / ref).mean():.2f}\\times$"]) + " \\\\")
        num(f"cost{c2.replace('_', '')}".replace("catadv", "catadv"), (g / ref).mean(), "{:.2f}")
    write("tab_cost.tex", f"""\\begin{{table}}[!t]
\\caption{{Measured cost on one NVIDIA RTX~4050 Laptop GPU, TF32 disabled, one token of $39$ features. Top: per backbone. One epoch is one pass over $68{{,}}000$ rows (the size of a balanced task) in batches of $512$, the training batch size; ``TRADES'' includes the $K=7$ inner loop, ``clean'' is cross-entropy alone; median of three epochs after one warm-up. ``CAT state'' is the frozen teacher plus the diagonal Fisher. Latency: CPU, one thread, batch $1$, median of $200$ calls. Bottom: training time of a complete continual run (all tasks, excluding the final evaluation), Transformer, mean of five seeds; the ratio is to Seq-AT.}}\\label{{tab:complexity}}
\\centering\\scriptsize
\\setlength{{\\tabcolsep}}{{2.5pt}}
\\begin{{tabular}}{{@{{}}lrrrrrr@{{}}}}
\\toprule
Backbone & Params & State (MB) & TRADES (s) & Clean (s) & Ratio & CPU (ms) \\\\
\\midrule
{chr(10).join(lines)}
\\midrule
Method & \\multicolumn{{2}}{{r}}{{CICIoMT (min)}} & \\multicolumn{{2}}{{r}}{{TON (min)}} & \\multicolumn{{2}}{{r}}{{vs Seq-AT}} \\\\
\\midrule
{chr(10).join(ml)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def numbers_main(d):
    for ds in ["CICIoMT", "TONIoT", "CICIoT"]:
        for c in MAIN:
            g = d[(d.config == c) & (d.dataset == ds)]
            k = "".join(ch for ch in f"{c}{ds}" if ch.isalpha())
            num(f"c{k}", g[R].mean()); num(f"r{k}", g[W].mean())
            num(f"aa{k}", g.AA.mean()); num(f"bwt{k}", g.BWT.mean(), "{:+.3f}")
    dup = pd.read_csv(EV(R3 + "/eval_r28_robust.csv")).groupby("dataset").dup_frac.mean()
    for ds, v in dup.items():
        num(f"dup{ds}", 100 * v, "{:.1f}")


def main():
    d1 = load_main()
    table_main(d1); table_stats(d1); table_attacks(d1); table_cost(); numbers_main(d1)
    fe = EV(R3 + "/eval_r3_robust.csv")
    if os.path.exists(fe) and len(pd.read_csv(fe)) >= 300:
        d50 = load_seq50(); table_seq(d1, d50); table_ablation(d50)
    else:
        print("skip seq/ablation: expansion re-evaluation not finished")
    fa = EV(R3 + "/eval_arch_robust.csv")
    if os.path.exists(fa) and len(pd.read_csv(fa)) >= 50:
        table_arch()
    else:
        print("skip arch: architecture re-evaluation not finished")
    with open(os.path.join(OUT, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write("% generated by make_tables_r3.py; do not edit\n")
        assert all(k.isalpha() for k in NUM), [k for k in NUM if not k.isalpha()]
        for k, v in sorted(NUM.items()):
            f.write(f"\\newcommand{{\\N{k}}}{{{v}}}\n")
    print(f"wrote {len(os.listdir(OUT))} files to {OUT}, {len(NUM)} macros")


if __name__ == "__main__":
    main()
