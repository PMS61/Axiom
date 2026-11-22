"""Build every data figure of the black book (Chapter 6) from the real result files.

Writes vector PDFs and figures/data/SOURCES.md into blackbook/figures/data/.
Result files live in the main Axiom checkout. From a git worktree, set AXIOM_ROOT to that checkout:
    AXIOM_ROOT=/home/amal/fyp/Axiom /home/amal/fyp/Axiom/.venv/bin/python scripts/make_figures.py
Nothing is invented: numbers come from result files; the few values that exist
only in FACTS.md section 4.7 (timings) are hard-coded and cross-checked against
run_info.json where that file holds them. Spot checks against FACTS sections 3-4
run at the end and abort the script if a value drifts.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
BLACKBOOK = HERE.parent
# Result files live in the main Axiom checkout; a worktree may not hold them, so AXIOM_ROOT can point there.
AXIOM = Path(os.environ.get("AXIOM_ROOT", BLACKBOOK.parent))
RES = AXIOM / "results" / "full_u100_c1000"
LONG = AXIOM / "results" / "full_u100_c1000_long"
EXP1 = AXIOM / "AnkiFirstRun" / "anki_second_run.txt"
OUT = BLACKBOOK / "figures" / "data"

# ---- Style: model colours from docs/PLAN.md, readable 9 pt text at 15 cm width ----
C = {
    "fsrs_opt": "#1f4e79", "fsrs_default": "#5b9bd5", "hlr": "#c00000",
    "ours": "#2e7d32", "ours_kappa": "#f9a825", "laglogit": "#7f7f7f",
}
LABEL = {
    "fsrs_opt": "FSRS-6 (opt.)", "fsrs_default": "FSRS-6 (default)", "ours": "Ours",
    "ours_kappa": "Ours (+$\\kappa$)", "hlr": "HLR", "laglogit": "LagLogit+$\\Delta t$",
}
ORDER = ["fsrs_opt", "fsrs_default", "ours", "ours_kappa", "hlr"]
GAPS = ["1d", "2–3d", "4–14d", "15–60d", "61d+"]           # metrics.csv bin keys (hyphen)
GAP_KEYS = ["1d", "2-3d", "4-14d", "15-60d", "61d+"]
EXP1_BINS = ["0–1d", "1–3d", "3–14d", "14–60d", "60d+"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
    "figure.dpi": 100, "savefig.bbox": "tight",
})
W = 5.9  # inches, approx. 15 cm text width

SOURCES: list[tuple[str, str, str]] = []  # (figure, source, what it shows)


def save(fig, name, source, shows):
    fig.savefig(OUT / name)
    plt.close(fig)
    SOURCES.append((name, source, shows))


def sfmt(x, nd=3):
    """Signed number with nd decimals; never prints -0.000."""
    v = round(float(x), nd)
    if v == 0:
        v = 0.0
    return f"{v:+.{nd}f}"


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------------- benchmark (Experiment 2) ----------------
metrics = pd.read_csv(RES / "metrics.csv")
overall = metrics[metrics.scope == "overall"].set_index("model")
gapm = metrics[metrics.scope == "gap"]
preds = pd.read_parquet(RES / "predictions.parquet")
paired = pd.read_csv(RES / "paired.csv")
wins = pd.read_csv(RES / "user_wins.csv")
diag_ours = json.loads((RES / "diagnostics_ours.json").read_text())
diag_kappa = json.loads((RES / "diagnostics_ours_kappa.json").read_text())
run_info = json.loads((RES / "run_info.json").read_text())


def gap_series(model, col):
    s = gapm[gapm.model == model].set_index("bin")
    return [float(s.loc[g, col]) for g in GAP_KEYS]


def fig_overall_bars():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (col, title) in zip(axes, [("log_loss", "Log loss (lower better)"),
                                       ("auc", "AUC (higher better)"),
                                       ("ece", "ECE (lower better)")]):
        vals = [overall.loc[m, col] for m in ORDER]
        ax.barh(y, vals, color=[C[m] for m in ORDER], edgecolor="#333333",
                linewidth=0.4, height=0.65)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.3f}", va="center", ha="left", fontsize=7)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[m] for m in ORDER])
    save(fig, "fig_overall_bars.pdf", "results/full_u100_c1000/metrics.csv (scope=overall)",
         "Overall log loss, AUC and ECE for the five benchmark models, 95,400 scored events.")


def _gap_lines(col, ylabel, fname, ylim=None, hline=None, note=""):
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.9))
    x = np.arange(len(GAPS))
    for m in ORDER:
        if m == "ours":   # drawn last and hollow so it stays visible under Ours (+kappa)
            ax.plot(x, gap_series(m, col), marker="o", ms=5, lw=1.8, color=C[m],
                    mfc="white", mew=1.2, zorder=5, label=LABEL[m])
        elif m == "ours_kappa":
            ax.plot(x, gap_series(m, col), marker="s", ms=3.5, lw=1.4, ls="--",
                    color=C[m], zorder=4, label=LABEL[m])
        else:
            ax.plot(x, gap_series(m, col), marker="o", ms=4, lw=1.5,
                    color=C[m], label=LABEL[m])
    if hline is not None:
        ax.axhline(hline, color="#444444", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(GAPS)
    ax.set_xlabel("Gap between reviews")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False, ncol=2, loc="best")
    return fig, ax


def fig_gap_logloss():
    fig, ax = _gap_lines("log_loss", "Log loss", "x", ylim=(0.3, 1.0))
    save(fig, "fig_gap_logloss.pdf", "results/full_u100_c1000/metrics.csv (scope=gap, log_loss)",
         "Log loss by gap bin for the five benchmark models.")


def fig_gap_auc():
    fig, ax = _gap_lines("auc", "AUC", "x", ylim=(0.5, 0.9), hline=0.5)
    save(fig, "fig_gap_auc.pdf", "results/full_u100_c1000/metrics.csv (scope=gap, auc)",
         "AUC by gap bin for the five benchmark models (dashed line: chance, 0.5).")


def fig_gap_bias():
    fig, ax = _gap_lines("mean_bias", "Mean bias (predicted minus observed)", "x",
                         hline=0.0)
    ax.set_ylim(-0.3, 0.3)
    save(fig, "fig_gap_bias.pdf", "results/full_u100_c1000/metrics.csv (scope=gap, mean_bias)",
         "Per-gap mean bias (mean predicted recall minus observed recall); zero line dashed.")


def fig_reliability():
    edges = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(W * 0.62, W * 0.62))
    ax.plot([0, 1], [0, 1], color="#444444", lw=0.8, ls="--", label="Perfect calibration")
    for m in ORDER:
        p = preds[m].values
        idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
        dfb = pd.DataFrame({"p": p, "y": preds.y.values, "b": idx}).groupby("b")
        mp, my, n = dfb.p.mean(), dfb.y.mean(), dfb.size()
        keep = n[n >= 20].index
        ax.plot(mp[keep], my[keep], marker="o", ms=3.5, lw=1.2, color=C[m], label=LABEL[m])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted recall probability (bin)")
    ax.set_ylabel("Observed recall rate (bin)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    save(fig, "fig_reliability.pdf",
         "results/full_u100_c1000/predictions.parquet (10 equal-width bins; bins with n >= 20)",
         "Reliability diagram for the five benchmark models with the diagonal.")


def fig_pred_hist():
    fig, axes = plt.subplots(1, 1, figsize=(W * 0.8, 2.8))
    bins = np.linspace(0, 1, 41)
    for m in ORDER:
        axes.hist(preds[m].values, bins=bins, density=True, histtype="step", lw=1.3,
                  color=C[m], label=LABEL[m])
    axes.set_yscale("log")
    axes.set_xlabel("Predicted probability of recall")
    axes.set_ylabel("Density (log scale)")
    axes.legend(frameon=False, ncol=2, fontsize=7, loc="upper left")
    save(fig, "fig_pred_hist.pdf", "results/full_u100_c1000/predictions.parquet",
         "Histogram (density, 40 bins) of predicted recall probability per model.")


def _ours_minus(ref: str, metric: str):
    """Return (diff, lo, hi) for ours - ref, from paired.csv (its diffs are second minus first)."""
    r = paired[(paired.reference == ref) & (paired.model == "ours") & (paired.metric == metric)]
    if len(r):
        r = r.iloc[0]
        return r["diff"], r["lo"], r["hi"]
    r = paired[(paired.reference == "ours") & (paired.model == ref) & (paired.metric == metric)].iloc[0]
    return -r["diff"], -r["hi"], -r["lo"]


def fig_paired_forest():
    refs = [("fsrs_opt", "FSRS-6 (opt.)"), ("fsrs_default", "FSRS-6 (default)"),
            ("hlr", "HLR"), ("ours_kappa", "Ours (+κ)")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
    for ax, metric, title in [(axes[0], "log_loss", "Log loss: ours minus baseline"),
                              (axes[1], "auc", "AUC: ours minus baseline")]:
        for i, (ref, lab) in enumerate(refs):
            d, lo, hi = _ours_minus(ref, metric)
            y = len(refs) - 1 - i
            col = C[ref]
            ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=col,
                        ms=4, capsize=2.5, lw=1.2)
            ax.text(d, y + 0.22, f"{sfmt(d)} [{sfmt(lo)}, {sfmt(hi)}]", ha="center",
                    fontsize=6.5)
        ax.axvline(0, color="#444444", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_yticks(range(len(refs)))
        ax.set_yticklabels([lab for _, lab in refs][::-1])
        ax.set_ylim(-0.6, len(refs) - 0.2)
        ax.grid(axis="y", visible=False)
    # Limits cover every point, CI and value label (HLR CI reaches -0.314 and +0.203).
    for ax, metric in [(axes[0], "log_loss"), (axes[1], "auc")]:
        vals = [_ours_minus(r, metric) for r, _ in refs]
        lo_all = min(v[1] for v in vals)
        hi_all = max(v[2] for v in vals)
        ax.set_xlim(lo_all - 0.22, hi_all + 0.22)
    save(fig, "fig_paired_forest.pdf", "results/full_u100_c1000/paired.csv (user-clustered bootstrap, 1000 resamples)",
         "Paired differences (ours minus each baseline) with 95% bootstrap CIs, log loss and AUC.")


def user_mean_ll():
    return {m: pd.Series(logloss(preds.y.values, preds[m].values)).groupby(preds.user_id.values).mean()
            for m in ORDER}


def fig_user_wins():
    U = user_mean_ll()
    comps = [("fsrs_opt", "ours", "FSRS-6 (opt.) beats Ours"),
             ("fsrs_default", "ours", "FSRS-6 (default) beats Ours"),
             ("ours", "hlr", "Ours beats HLR"),
             ("ours_kappa", "ours", "Ours (+κ) beats Ours")]
    # A win = the user's mean log loss is lower for the first model than for the second.
    counts = [int((U[a] < U[b]).sum()) for a, b, _ in comps]
    # Cross-check against wins.csv (rows: reference, model, count where *model* is lower).
    csv_ref = {("fsrs_opt", "ours"): ("ours", "fsrs_opt", False),
               ("fsrs_default", "ours"): ("ours", "fsrs_default", False),
               ("ours", "hlr"): ("ours", "hlr", True),
               ("ours_kappa", "ours"): ("ours", "ours_kappa", False)}
    for (a, b), (r, m, complement) in csv_ref.items():
        row = int(wins[(wins.reference == r) & (wins.model == m)].users_lower_log_loss.iloc[0])
        assert (100 - row if complement else row) == int((U[a] < U[b]).sum()), (a, b)
    fig, ax = plt.subplots(figsize=(W * 0.8, 1.9))
    y = np.arange(len(comps))[::-1]
    colors = [C[a] for a, _, _ in comps]
    ax.barh(y, counts, color=colors, edgecolor="#333333", linewidth=0.4)
    for yi, c in zip(y, counts):
        ax.text(c + 1, yi, f"{c}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, _, lab in comps])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Users with lower mean log loss (out of 100)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_user_wins.pdf", "results/full_u100_c1000/predictions.parquet (per-user mean log loss; checked against user_wins.csv)",
         "Number of the 100 users on which one model has lower log loss than another.")
    return counts


def fig_user_scatter():
    U = user_mean_ll()
    fig, ax = plt.subplots(figsize=(W * 0.62, W * 0.62))
    ax.scatter(U["fsrs_opt"], U["ours"], s=12, color=C["ours"], alpha=0.7,
               edgecolor="none")
    lim = [min(U["fsrs_opt"].min(), U["ours"].min()) - 0.02,
           max(U["fsrs_opt"].max(), U["ours"].max()) + 0.02]
    ax.plot(lim, lim, color="#444444", lw=0.8, ls="--", label="y = x")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Per-user log loss, FSRS-6 (opt.)")
    ax.set_ylabel("Per-user log loss, Ours")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_user_scatter.pdf", "results/full_u100_c1000/predictions.parquet (per-user mean log loss)",
         "Each point is one user; points above the diagonal are users FSRS-6 (opt.) predicts better.")


# ---- MCMC diagnostics and long run ----
PARAMS = [("lam", "λ"), ("sigma2", "σ²"), ("b0", "b0"), ("g0", "g0"),
          ("tau2_alpha", "τ²α"), ("tau2_beta", "τ²β"), ("tau2_gamma", "τ²γ")]


def fig_mcmc():
    names = [p[1] for p in PARAMS] + ["κ"]
    ess_o = [diag_ours[k]["ess"] for k, _ in PARAMS]
    rh_o = [diag_ours[k]["rhat"] for k, _ in PARAMS]
    ess_k = [diag_kappa[k]["ess"] for k, _ in PARAMS] + [diag_kappa["kappa"]["ess"]]
    rh_k = [diag_kappa[k]["rhat"] for k, _ in PARAMS] + [diag_kappa["kappa"]["rhat"]]
    ess_o.append(np.nan)
    rh_o.append(np.nan)
    x = np.arange(len(names))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
    ax = axes[0]
    ax.bar(x - w / 2, ess_o, w, color=C["ours"], label="Ours", edgecolor="#333333", linewidth=0.3)
    ax.bar(x + w / 2, ess_k, w, color=C["ours_kappa"], label="Ours (+κ)", edgecolor="#333333", linewidth=0.3)
    ax.set_yscale("log")
    ax.axhline(400, color="#c00000", lw=0.9, ls="--", label="gate: ESS 400")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylabel("Effective sample size (log scale)")
    ax.set_title("ESS (250 kept draws)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ax.bar(x - w / 2, rh_o, w, color=C["ours"], edgecolor="#333333", linewidth=0.3)
    ax.bar(x + w / 2, rh_k, w, color=C["ours_kappa"], edgecolor="#333333", linewidth=0.3)
    ax.axhline(1.01, color="#c00000", lw=0.9, ls="--", label="gate: $\\hat{R}$ 1.01")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylabel("Split $\\hat{R}$")
    ax.set_title("$\\hat{R}$ (one chain)")
    ax.set_ylim(0.9, max(rh_o[:-1] + rh_k) * 1.1)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_mcmc_ess_rhat.pdf",
         "results/full_u100_c1000/diagnostics_ours.json and diagnostics_ours_kappa.json",
         "ESS (log scale, gate 400) and split R-hat (gate 1.01) per parameter, Ours and Ours (+κ).")


LAM_RE = re.compile(r"sweep (\d+)/(\d+).*?lam=([0-9.]+)")


def fig_long_run():
    pts = []
    for line in (LONG / "run.log").read_text().splitlines():
        m = LAM_RE.search(line)
        if m:
            pts.append((int(m.group(1)), float(m.group(3))))
    sweeps = np.array([p[0] for p in pts])
    lam = np.array([p[1] for p in pts])
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.4))
    ax.plot(sweeps, lam, marker="o", ms=3.5, lw=1.3, color=C["ours"],
            label="Aborted 8000-sweep run")
    bm = diag_ours["lam"]["mean"]
    ax.axhline(bm, color="#444444", lw=0.8, ls="--",
               label=f"2000-sweep benchmark posterior mean ({bm:.3f})")
    ax.set_xlabel("Gibbs sweep")
    ax.set_ylabel("λ (current value)")
    ax.set_xlim(0, 1500)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "fig_long_run_lambda.pdf", "results/full_u100_c1000_long/run.log (lines 'sweep N/8000 ... lam=')",
         f"Trace of the lambda value in the aborted long run ({len(pts)} logged sweeps, stopped at sweep {sweeps[-1]}/8000).")
    return sweeps, lam


def fig_timings():
    # Fit/predict seconds: FACTS section 4.7. Ours and Ours+kappa are cross-checked with run_info.json.
    fit = {"fsrs_default": 0, "fsrs_opt": 653, "hlr": 45, "ours": 27530, "ours_kappa": 26130}
    pred = {"fsrs_default": 99, "fsrs_opt": 99, "hlr": 0.3, "ours": 1266, "ours_kappa": 1340}
    assert abs(run_info["models"]["ours"]["fit_seconds"] - fit["ours"]) < 1
    assert abs(run_info["models"]["ours_kappa"]["fit_seconds"] - fit["ours_kappa"]) < 1
    order = ["fsrs_default", "fsrs_opt", "hlr", "ours", "ours_kappa"]
    x = np.arange(len(order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.6))
    fv = [max(fit[m], 0.1) for m in order]
    pv = [max(pred[m], 0.1) for m in order]
    ax.bar(x - w / 2, fv, w, color=[C[m] for m in order], edgecolor="#333333", linewidth=0.3,
           label="Fit")
    ax.bar(x + w / 2, pv, w, color=[C[m] for m in order], alpha=0.45, edgecolor="#333333",
           linewidth=0.3, hatch="//", label="Predict")
    for xi, m in zip(x, order):
        ax.text(xi - w / 2, max(fit[m], 0.1) * 1.15, f"{fit[m]:,}" if fit[m] else "0",
                ha="center", fontsize=6.5)
        ax.text(xi + w / 2, max(pred[m], 0.1) * 1.15, f"{pred[m]:,}", ha="center", fontsize=6.5)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 1e5)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[m].replace("$\\kappa$", "κ") for m in order],
                       rotation=25, ha="right")
    ax.set_ylabel("Wall-clock seconds (log scale)")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_timings.pdf", "FACTS.md section 4.7 (cross-checked with results/full_u100_c1000/run_info.json)",
         "Fit and predict wall-clock time per model (log scale). FSRS-6 (default) fit is 0 s and is not drawn.")


# ---------------- Experiment 1 (anki_second_run.txt) ----------------
EXP1_MODELS = ["laglogit", "hlr", "dyn", "dyn0", "dyn5", "dynk"]
EXP1_LABEL = {"laglogit": "LagLogit+$\\Delta t$", "hlr": "HLR", "dyn": "Dyn learned-$\\lambda$",
              "dyn0": "Dyn $\\lambda\\approx0$", "dyn5": "Dyn $\\lambda=5$", "dyn_k": "Dyn +$\\kappa$",
              "dynk": "Dyn +$\\kappa$"}
# One colour per variant, used by every Exp 1 figure. lambda=0 and lambda=5 are not in PLAN.md.
EXP1_COLOR = {"laglogit": C["laglogit"], "hlr": C["hlr"], "dyn": C["ours"],
              "dyn0": "#8d6e63", "dyn5": "#6a1b9a", "dynk": C["ours_kappa"]}
EXP1_STYLE = {"laglogit": "-", "hlr": "-", "dyn": "-", "dyn0": "-", "dyn5": "-", "dynk": "-"}


def parse_exp1():
    text = EXP1.read_text(encoding="utf-8").splitlines()
    gap = {}
    row_re = re.compile(r"^(\S+)\s+(\d+)\s+([0-9.]+)\s+(.*)$")
    cell_re = re.compile(r"LL\s*([0-9.]+)\s*b\s*([+-]?[0-9.]+)\s*A\s*([0-9.]+)")
    in_gap = False
    for line in text:
        if line.startswith("=== GAP BINS"):
            in_gap = True
            continue
        if in_gap and line.startswith("==="):
            break
        if in_gap:
            m = row_re.match(line.strip())
            binname = m.group(1).replace("-", "–") if m else None
            if m and binname in EXP1_BINS:
                cells = cell_re.findall(m.group(4))
                assert len(cells) == 6, line
                for key, (ll, b, a) in zip(EXP1_MODELS, cells):
                    gap.setdefault(key, {})[binname] = (float(ll), float(b), float(a))
    paired_e1 = {}
    sec = None
    pr = re.compile(r"^\s+(\S+)\s+dLogLoss\s+([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\](\*?)\s+dAUC\s+([+-][0-9.]+)")
    names = {"Dyn learned-lambda": "dyn", "Dyn lambda~0 (no decay)": "dyn0",
             "Dyn lambda large (no memory)": "dyn5", "Dyn +kappa (decay slows)": "dynk"}
    in_p = False
    for line in text:
        if line.startswith("=== PAIRED DIFFERENCE"):
            in_p = True
            continue
        if in_p and line.startswith("==="):
            break
        if in_p:
            if line.startswith("-- "):
                sec = names.get(line[3:].strip())
                continue
            m = pr.match(line)
            if m and sec:
                paired_e1.setdefault(sec, {})[m.group(1).replace("-", "–")] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return gap, paired_e1


def fig_exp1_gap_logloss(gap):
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.9))
    x = np.arange(len(EXP1_BINS))
    for key in EXP1_MODELS:
        y = [gap[key][b][0] for b in EXP1_BINS]
        ax.plot(x, np.minimum(y, 0.78), marker="o", ms=4, lw=1.4, ls=EXP1_STYLE[key],
                color=EXP1_COLOR[key], label=EXP1_LABEL[key])
    hlr01 = gap["hlr"]["0–1d"][0]
    ax.annotate(f"HLR {hlr01:.3f} (off scale)", xy=(0, 0.78), xytext=(0.35, 0.73),
                fontsize=7, color=C["hlr"], arrowprops=dict(arrowstyle="->", color=C["hlr"], lw=0.7))
    ax.set_ylim(0.2, 0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(EXP1_BINS)
    ax.set_xlabel("Gap between reviews")
    ax.set_ylabel("Log loss")
    ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_exp1_gap_logloss.pdf", "AnkiFirstRun/anki_second_run.txt (GAP BINS table, parsed)",
         "Experiment 1 log loss by gap bin for LagLogit+dt, HLR and four dynamic variants (HLR 0-1d value is off scale and labelled).")


def fig_exp1_gap_bias(gap):
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.9))
    x = np.arange(len(EXP1_BINS))
    for key in EXP1_MODELS:
        y = [gap[key][b][1] for b in EXP1_BINS]
        ax.plot(x, y, marker="o", ms=4, lw=1.4, ls=EXP1_STYLE[key],
                color=EXP1_COLOR[key], label=EXP1_LABEL[key])
    ax.axhline(0, color="#444444", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(EXP1_BINS)
    ax.set_xlabel("Gap between reviews")
    ax.set_ylabel("Mean bias (predicted minus observed)")
    ax.set_ylim(-0.3, 0.3)
    ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_exp1_gap_bias.pdf", "AnkiFirstRun/anki_second_run.txt (GAP BINS table, parsed)",
         "Experiment 1 per-gap calibration bias for the six Experiment 1 models.")


def fig_exp1_paired_forest(paired_e1):
    variants = [("dyn", "Dyn learned-$\\lambda$"), ("dyn0", "Dyn $\\lambda\\approx0$"),
                ("dyn5", "Dyn $\\lambda=5$"), ("dynk", "Dyn +$\\kappa$")]
    styles = EXP1_COLOR
    fig, ax = plt.subplots(figsize=(W * 0.8, 3.2))
    n = len(variants)
    for i, (key, lab) in enumerate(variants):
        for j, b in enumerate(EXP1_BINS):
            d, lo, hi = paired_e1[key][b]
            y = (len(EXP1_BINS) - 1 - j) + (i - (n - 1) / 2) * 0.16
            ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", ms=3.5, color=styles[key],
                        capsize=1.5, lw=1.0, label=lab if j == 0 else None)
    ax.axvline(0, color="#444444", lw=0.8, ls="--")
    ax.set_yticks(range(len(EXP1_BINS)))
    ax.set_yticklabels(EXP1_BINS[::-1])
    ax.set_xlabel("Paired difference in log loss, variant minus LagLogit+$\\Delta t$ (negative = variant better)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_exp1_paired_forest.pdf", "AnkiFirstRun/anki_second_run.txt (PAIRED DIFFERENCE section, parsed)",
         "Experiment 1 paired log-loss differences vs LagLogit+dt per gap bin with 95% CIs, four dynamic variants.")


# ---------------- Experiment 3: full Duolingo (results/duolingo_full, FACTS section 11) ----------------
DUO = AXIOM / "results" / "duolingo_full"
DUO_ORDER = ["fsrs_opt", "fsrs_default", "ours_gpu", "hlr", "laglogit"]
DUO_LABEL = {"fsrs_opt": "FSRS-6 (opt.)", "fsrs_default": "FSRS-6 (default)", "ours_gpu": "Ours",
             "hlr": "HLR", "laglogit": LABEL["laglogit"]}
DUO_COLOR = {"fsrs_opt": C["fsrs_opt"], "fsrs_default": C["fsrs_default"], "ours_gpu": C["ours"],
             "hlr": C["hlr"], "laglogit": C["laglogit"]}
DUO_GAPS = ["1d", "2-3d", "4-14d"]          # the only bins with scored events (FACTS 11)
DUO_GAP_TEXT = {"1d": "1 day", "2-3d": "2–3 days", "4-14d": "4–14 days"}

# Values hard-coded from FACTS (checked against FACTS.md text in spot_checks).
# Ours minus LagLogit+dt: not in paired.csv, computed by the orchestrator (FACTS 11).
DUO_OURS_VS_LAGLOGIT = {"log_loss": (-0.023, -0.025, -0.021), "auc": (0.003, 0.001, 0.004)}
# Warm and cold cards (FACTS 10): (log loss, AUC) per model, for 53,931 warm and 41,469 cold events.
WARM_COLD = {"fsrs_opt": ((0.385, 0.774), (0.372, 0.781)),
             "fsrs_default": ((0.402, 0.739), (0.388, 0.754)),
             "ours": ((0.426, 0.699), (0.417, 0.684)),
             "hlr": ((0.663, 0.561), (0.703, 0.553))}
WARM_N, COLD_N = 53931, 41469
# Task 3 gate outcomes (FACTS 5): (fits passing, fits run).
TASK3_SYNTH_DEFAULT = (0, 40)      # default sampler, all variants
TASK3_REMEDY_FULL = (0, 12)        # full model, four kernels x three datasets
TASK3_REMEDY_ALL = (6, 20)         # all remedy fits, all passing ones are static
TASK3_ANKI_FULL = (0, 2)           # real Anki cohorts, full model
TASK3_ANKI_STATIC = (2, 2)         # real Anki cohorts, static model, coefficient blocking
# Minimum bulk ESS on the two real Anki static cohorts (FACTS 5): (reference, coefficient blocking).
TASK3_ANKI_MIN_ESS = {"Cohort 1": (49, 2285), "Cohort 2": (271, 1452)}

duo_metrics = pd.read_csv(DUO / "metrics.csv")
duo_overall = duo_metrics[duo_metrics.scope == "overall"].set_index("model")
duo_gap = duo_metrics[duo_metrics.scope == "gap"]
duo_paired = pd.read_csv(DUO / "paired.csv")
duo_wins = pd.read_csv(DUO / "user_wins.csv")
duo_preds = pd.read_parquet(DUO / "predictions.parquet")


def duo_gap_value(model, bin_, col):
    row = duo_gap[(duo_gap.model == model) & (duo_gap.bin == bin_)]
    return float(row[col].iloc[0])


def fig_exp3_overall_bars():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
    y = np.arange(len(DUO_ORDER))[::-1]
    for ax, (col, title) in zip(axes, [("log_loss", "Log loss (lower better)"),
                                       ("auc", "AUC (higher better)"),
                                       ("ece", "ECE (lower better)")]):
        vals = [duo_overall.loc[m, col] for m in DUO_ORDER]
        bars = ax.barh(y, vals, color=[DUO_COLOR[m] for m in DUO_ORDER],
                       edgecolor="#333333", linewidth=0.4, height=0.65)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.3f}", va="center", ha="left", fontsize=7)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([DUO_LABEL[m] for m in DUO_ORDER])
    save(fig, "fig_exp3_overall_bars.pdf", "results/duolingo_full/metrics.csv (scope=overall)",
         "Overall log loss, AUC and ECE for the five models on full Duolingo, 1,189,355 scored events.")


def fig_exp3_gap_logloss():
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.9))
    x = np.arange(len(DUO_GAPS))
    for m in DUO_ORDER:
        ys = [duo_gap_value(m, g, "log_loss") for g in DUO_GAPS]
        if m == "ours_gpu":
            ax.plot(x, ys, marker="o", ms=5, lw=1.8, color=DUO_COLOR[m], mfc="white", mew=1.2,
                    zorder=5, label=DUO_LABEL[m])
        else:
            ax.plot(x, ys, marker="o", ms=4, lw=1.5, color=DUO_COLOR[m], label=DUO_LABEL[m])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{DUO_GAP_TEXT[g]}\n(n = {int(duo_gap_value('fsrs_opt', g, 'n')):,})"
                        for g in DUO_GAPS])
    ax.set_xlabel("Gap between reviews")
    ax.set_ylabel("Log loss")
    ax.set_ylim(0.2, 0.5)
    ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper right")
    save(fig, "fig_exp3_gap_logloss.pdf", "results/duolingo_full/metrics.csv (scope=gap, log_loss)",
         "Log loss by gap bin on Duolingo. Only 1 day, 2–3 days and 4–14 days have scored events.")


def fig_exp3_reliability():
    edges = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(W * 0.62, W * 0.62))
    ax.plot([0, 1], [0, 1], color="#444444", lw=0.8, ls="--", label="Perfect calibration")
    for m in DUO_ORDER:
        p = duo_preds[m].values
        idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
        dfb = pd.DataFrame({"p": p, "y": duo_preds.y.values, "b": idx}).groupby("b")
        mp, my, n = dfb.p.mean(), dfb.y.mean(), dfb.size()
        keep = n[n >= 20].index
        ax.plot(mp[keep], my[keep], marker="o", ms=3.5, lw=1.2, color=DUO_COLOR[m],
                label=DUO_LABEL[m])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted recall probability (bin)")
    ax.set_ylabel("Observed recall rate (bin)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig_exp3_reliability.pdf",
         "results/duolingo_full/predictions.parquet (10 equal-width bins; bins with n >= 20)",
         "Reliability diagram for the five models on full Duolingo with the diagonal.")


def _duo_ours_minus_fsrs(metric):
    r = duo_paired[(duo_paired.reference == "fsrs_opt") & (duo_paired.model == "ours_gpu")
                   & (duo_paired.metric == metric)].iloc[0]
    return float(r["diff"]), float(r["lo"]), float(r["hi"])


def fig_exp3_paired_forest():
    rows = [("fsrs_opt", "FSRS-6 (opt.)"), ("laglogit", "LagLogit+$\\Delta t$")]

    def diff(ref, metric):
        return _duo_ours_minus_fsrs(metric) if ref == "fsrs_opt" else DUO_OURS_VS_LAGLOGIT[metric]

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
    for ax, metric, title in [(axes[0], "log_loss", "Log loss: Ours minus baseline"),
                              (axes[1], "auc", "AUC: Ours minus baseline")]:
        vals = [diff(ref, metric) for ref, _ in rows]
        lo_all = min(v[1] for v in vals)
        hi_all = max(v[2] for v in vals)
        left, right = lo_all - 0.22, hi_all + 0.22
        ax.set_xlim(left, right)
        for i, (ref, lab) in enumerate(rows):
            d, lo, hi = diff(ref, metric)
            y = len(rows) - 1 - i
            ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=C[ref], ms=4,
                        capsize=2.5, lw=1.2)
            label = f"{sfmt(d)} [{sfmt(lo)}, {sfmt(hi)}]"
            # Labels sit above each row at the outer edge, so they never touch the zero line or markers.
            if metric == "log_loss":
                ax.text(left + 0.005, y + 0.27, label, ha="left", va="center", fontsize=6.5)
            else:
                ax.text(right - 0.005, y + 0.27, label, ha="right", va="center", fontsize=6.5)
        ax.axvline(0, color="#444444", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([lab for _, lab in rows][::-1])
        ax.set_ylim(-0.6, len(rows) - 0.1)
        ax.grid(axis="y", visible=False)
    save(fig, "fig_exp3_paired_forest.pdf",
         "results/duolingo_full/paired.csv (FSRS-6 opt. row); LagLogit row computed from predictions.parquet with the same bootstrap function (not in the run report)",
         "Paired differences, Ours minus FSRS-6 (opt.) and minus LagLogit+dt, with 95% bootstrap CIs.")


def fig_exp3_user_wins():
    preds = duo_preds
    yv = preds.y.values
    eps = 1e-6

    def per_user(m):
        p = np.clip(preds[m].values, eps, 1 - eps)
        ll = -(yv * np.log(p) + (1 - yv) * np.log(1 - p))
        return pd.Series(ll).groupby(preds.user_id.values).mean()

    U = {m: per_user(m) for m in ["fsrs_opt", "ours_gpu", "laglogit", "hlr"]}
    n_users = len(U["ours_gpu"])
    assert n_users == 41223, n_users
    comps = [("ours_gpu", "fsrs_opt", "Ours beats FSRS-6 (opt.)"),
             ("laglogit", "fsrs_opt", "LagLogit+$\\Delta t$ beats FSRS-6 (opt.)"),
             ("hlr", "fsrs_opt", "HLR beats FSRS-6 (opt.)"),
             ("ours_gpu", "laglogit", "Ours beats LagLogit+$\\Delta t$")]
    counts = [int((U[a] < U[b]).sum()) for a, b, _ in comps]
    # Cross-check with user_wins.csv (rows: reference, model; count where model is lower).
    for (a, b), c in zip([(a, b) for a, b, _ in comps[:3]], counts[:3]):
        row = int(duo_wins[(duo_wins.reference == b) & (duo_wins.model == a)]
                  .users_lower_log_loss.iloc[0])
        assert row == c, (a, b, row, c)
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.0))
    y = np.arange(len(comps))[::-1]
    ax.barh(y, counts, color=[DUO_COLOR[a] for a, _, _ in comps], edgecolor="#333333", linewidth=0.4)
    for yi, c in zip(y, counts):
        ax.text(c + 400, yi, f"{c:,} ({c / n_users:.1%})", va="center", fontsize=7)
    ax.axvline(n_users / 2, color="#444444", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, _, lab in comps])
    ax.set_xlim(0, n_users * 1.12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_xlabel(f"Users with lower mean log loss (out of {n_users:,}); dashed line = half")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_exp3_user_wins.pdf",
         "results/duolingo_full/predictions.parquet (per-user mean log loss; FSRS-6 rows checked against user_wins.csv)",
         "Number of users (of 41,223) on whom one model has lower log loss than another, full Duolingo.")
    return counts


def fig_cross_dataset():
    anki = {"fsrs_opt": overall.loc["fsrs_opt", "log_loss"],
            "fsrs_default": overall.loc["fsrs_default", "log_loss"],
            "ours": overall.loc["ours", "log_loss"],
            "hlr": overall.loc["hlr", "log_loss"]}
    duo = {"fsrs_opt": duo_overall.loc["fsrs_opt", "log_loss"],
           "fsrs_default": duo_overall.loc["fsrs_default", "log_loss"],
           "ours": duo_overall.loc["ours_gpu", "log_loss"],
           "hlr": duo_overall.loc["hlr", "log_loss"],
           "laglogit": duo_overall.loc["laglogit", "log_loss"]}
    key_color = {"fsrs_opt": C["fsrs_opt"], "fsrs_default": C["fsrs_default"], "ours": C["ours"],
                 "hlr": C["hlr"], "laglogit": C["laglogit"]}
    key_label = {"fsrs_opt": "FSRS-6 (opt.)", "fsrs_default": "FSRS-6 (default)", "ours": "Ours",
                 "hlr": "HLR", "laglogit": "LagLogit+$\\Delta t$"}

    def spread(vals, gap=0.03):
        order = np.argsort(vals)
        pos = np.array(vals, dtype=float)[order]
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                pos[i] = pos[i - 1] + gap
        out = np.empty_like(pos)
        out[order] = pos
        return out

    fig, ax = plt.subplots(figsize=(W * 0.8, 3.3))
    keys = list(key_label)
    for k in keys:
        xs, ys = [], []
        if k in anki:
            xs.append(0)
            ys.append(anki[k])
        xs.append(1)
        ys.append(duo[k])
        ax.plot(xs, ys, color=key_color[k], lw=1.6, marker="o", ms=5,
                ls="-" if len(xs) == 2 else "none")
    left = [k for k in keys if k in anki]
    ly = spread([anki[k] for k in left])
    for k, yy in zip(left, ly):
        ax.text(-0.06, yy, f"{key_label[k]}  {anki[k]:.3f}", ha="right", va="center",
                fontsize=7, color=key_color[k])
    ry = spread([duo[k] for k in keys])
    for k, yy in zip(keys, ry):
        ax.text(1.06, yy, f"{duo[k]:.3f}  {key_label[k]}", ha="left", va="center",
                fontsize=7, color=key_color[k])
    ax.text(1.06, 0.215, "LagLogit+Δt has no Anki run", fontsize=6.5, color="#555555", va="center")
    ax.set_xlim(-1.15, 1.75)
    ax.set_ylim(0.2, 0.75)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Experiment 2\nAnki (100 users)", "Experiment 3\nDuolingo (115,222 users)"])
    ax.set_ylabel("Overall log loss (lower better)")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_cross_dataset.pdf",
         "results/full_u100_c1000/metrics.csv and results/duolingo_full/metrics.csv (overall rows)",
         "Overall log loss per model on Anki and on Duolingo; the order of FSRS-6 and Ours reverses.")


def fig_task3_passfail():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    rows = [("Synthetic, default sampler,\nall variants", TASK3_SYNTH_DEFAULT),
            ("Synthetic, remedies,\nfull model", TASK3_REMEDY_FULL),
            ("Synthetic, remedies,\nall variants", TASK3_REMEDY_ALL),
            ("Real Anki, full model,\nboth cohorts", TASK3_ANKI_FULL),
            ("Real Anki, static model,\nboth cohorts, blocked", TASK3_ANKI_STATIC)]
    y = np.arange(len(rows))[::-1]
    fracs = [k / n for _, (k, n) in rows]
    ax.barh(y, fracs, color="#4d4d4d", edgecolor="#333333", linewidth=0.4, height=0.6)
    for yi, (_, (k, n)) in zip(y, rows):
        ax.text(max(0.02, k / n) + 0.03, yi, f"{k} / {n}", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Share of fits passing the gate\n($\\hat{R}$ < 1.01, ESS ≥ 400)", fontsize=8)
    ax.set_title("(a) Fits passing the gate")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    names = list(TASK3_ANKI_MIN_ESS)
    x = np.arange(len(names))
    w = 0.38
    ref = [TASK3_ANKI_MIN_ESS[n][0] for n in names]
    blk = [TASK3_ANKI_MIN_ESS[n][1] for n in names]
    ax.bar(x - w / 2, ref, w, color="#d0d0d0", edgecolor="#333333", linewidth=0.4, label="Reference")
    ax.bar(x + w / 2, blk, w, color="#4d4d4d", edgecolor="#333333", linewidth=0.4,
           label="Coefficient blocking")
    for xi, v in zip(x - w / 2, ref):
        ax.text(xi, v * 1.12, f"{v:,}", ha="center", fontsize=6.5)
    for xi, v in zip(x + w / 2, blk):
        ax.text(xi, v * 1.12, f"{v:,}", ha="center", fontsize=6.5)
    ax.axhline(400, color="#c00000", lw=0.9, ls="--", label="Gate: ESS 400")
    ax.set_yscale("log")
    ax.set_ylim(10, 1e4)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Min. bulk ESS (log scale)")
    ax.set_title("(b) Static model, real Anki")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_task3_passfail.pdf",
         "FACTS.md section 5 (Task 3 gate outcomes and minimum bulk ESS, hard-coded)",
         "Task 3 sampler study: share of fits passing the convergence gate, and minimum bulk ESS "
         "of the two real Anki static cohorts before and after coefficient blocking.")


def fig_warm_cold():
    models = ["fsrs_opt", "fsrs_default", "ours", "hlr"]
    names = {"fsrs_opt": "FSRS-6 (opt.)", "fsrs_default": "FSRS-6 (default)", "ours": "Ours",
             "hlr": "HLR"}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, idx, title, xlab in [(axes[0], 0, "(a) Log loss", "Log loss (lower better)"),
                                 (axes[1], 1, "(b) AUC", "AUC (higher better)")]:
        for yi, m in zip(y, models):
            warm = WARM_COLD[m][0][idx]
            cold = WARM_COLD[m][1][idx]
            ax.plot([warm, cold], [yi, yi], color="#bdbdbd", lw=1.2, zorder=1)
            ax.scatter([warm], [yi], s=34, color=C[m], zorder=3, edgecolor="#333333", linewidth=0.4)
            ax.scatter([cold], [yi], s=34, facecolor="white", color=C[m], linewidth=1.2, zorder=3)
            ax.text(warm, yi + 0.2, f"{warm:.3f}", ha="center", fontsize=6.5)
            ax.text(cold, yi - 0.36, f"{cold:.3f}", ha="center", fontsize=6.5)
        ax.set_title(title)
        ax.set_xlabel(xlab)
        ax.set_ylim(-0.7, len(models) - 0.3)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([names[m] for m in models])
    h1 = axes[1].scatter([], [], s=34, color="#333333", label=f"warm: seen in training ({WARM_N:,} events)")
    h2 = axes[1].scatter([], [], s=34, facecolor="white", color="#333333", linewidth=1.2,
                         label=f"cold: no training reviews ({COLD_N:,} events)")
    fig.legend(handles=[h1, h2], frameon=False, fontsize=7, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.1))
    save(fig, "fig_warm_cold.pdf", "FACTS.md section 10 (warm and cold events, hard-coded)",
         "Log loss and AUC on warm cards (seen in training) and cold cards (no training reviews), "
         "Anki benchmark, per model.")



# ---------------- Experiment 4 (v2, v3, GBDT; FACTS section 12) ----------------
RES4A = AXIOM / "results" / "full_u100_c1000_final"
RES4D = AXIOM / "results" / "duolingo_final"
C4 = {"ours_v2": "#00838f", "ours_v3": "#ad1457", "gbdt": "#e65100"}
E4_LABEL = {"fsrs_default": "FSRS-6 (default)", "fsrs_opt": "FSRS-6 (opt.)", "hlr": "HLR",
            "ours": "Ours (v1, MCMC)", "ours_gpu": "Ours (v1, MCMC)", "laglogit": "LagLogit+$\\Delta t$",
            "ours_v2": "Ours v2 (MAP)", "ours_v3": "Ours v3 (MAP)", "gbdt": "GBDT"}
E4_COL = {**C, "ours_gpu": C["ours"], **C4}
E4_ANKI = ["fsrs_default", "fsrs_opt", "hlr", "ours", "ours_v2", "ours_v3", "gbdt"]
E4_DUO = ["fsrs_default", "fsrs_opt", "hlr", "ours_gpu", "laglogit", "ours_v2", "ours_v3", "gbdt"]
# FACTS section 12 overfitting checks (hard-coded; not in the result files)
OVERFIT_VAL_TEST = {"Anki": (0.3614, 0.3584), "Duolingo": (0.2578, 0.2588)}
OVERFIT_TRAIN_TEST = (0.3467, 0.3584)
OVERFIT_UNSEEN = [("GBDT", 0.2329, "gbdt"), ("Ours v3 (MAP)", 0.2604, "ours_v3"),
                  ("Ours (v1, MCMC)", 0.2647, "ours"), ("FSRS-6 (opt.)", 0.2748, "fsrs_opt")]
e4_anki = pd.read_csv(RES4A / "metrics.csv")
e4_anki = e4_anki[e4_anki.scope == "overall"].set_index("model")
e4_duo = pd.read_csv(RES4D / "metrics.csv")
e4_duo = e4_duo[e4_duo.scope == "overall"].set_index("model")
e4_paired = {"Anki": pd.read_csv(RES4A / "paired.csv"), "Duolingo": pd.read_csv(RES4D / "paired.csv")}


def fig_exp4_overall_bars():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.1))
    for ax, tab, models, title in [(axes[0], e4_anki, E4_ANKI, "(a) Anki, 95,400 scored events"),
                                   (axes[1], e4_duo, E4_DUO, "(b) Duolingo, 1,189,355 scored events")]:
        y = np.arange(len(models))[::-1]
        vals = [tab.loc[m, "log_loss"] for m in models]
        ax.barh(y, vals, color=[E4_COL[m] for m in models], edgecolor="#333333", linewidth=0.4, height=0.65)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.3f}", va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels([E4_LABEL[m] for m in models], fontsize=7)
        ax.set_xlim(0, max(vals) * 1.2)
        ax.set_xlabel("Log loss (lower is better)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    save(fig, "fig_exp4_overall_bars.pdf",
         "results/full_u100_c1000_final/metrics.csv and results/duolingo_final/metrics.csv (scope=overall)",
         "Experiment 4: overall log loss of every model on Anki (100 users) and on full Duolingo.")


def fig_exp4_paired_forest():
    models = ["ours", "ours_v2", "ours_v3", "gbdt"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
    for ax, name in zip(axes, ["Anki", "Duolingo"]):
        t = e4_paired[name]
        t = t[(t.reference == "fsrs_opt") & (t.metric == "log_loss")].set_index("model")
        for i, m in enumerate(models):
            key = "ours_gpu" if (name == "Duolingo" and m == "ours") else m
            d, lo, hi = (float(t.loc[key, c]) for c in ("diff", "lo", "hi"))
            y = len(models) - 1 - i
            ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=E4_COL[m], ms=4, capsize=2.5, lw=1.2)
            sg = lambda x: f"{x:+.3f}"  # keeps the sign of tiny negatives, as in the table ("-0.000")
            ax.text(d, y + 0.3, f"{sg(d)} [{sg(lo)}, {sg(hi)}]", ha="center", fontsize=6.5, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
        vals = [t.loc["ours_gpu" if (name == "Duolingo" and m == "ours") else m, ["lo", "hi"]] for m in models]
        ax.set_xlim(min(v["lo"] for v in vals) - 0.03, max(v["hi"] for v in vals) + 0.03)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=7)
        ax.axvline(0, color="#444444", lw=0.8, ls="--")
        ax.set_title(f"({'a' if name == 'Anki' else 'b'}) {name}")
        ax.set_xlabel("Log loss: model minus FSRS-6 (opt.)")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([E4_LABEL[m] for m in models][::-1], fontsize=7)
        ax.set_ylim(-0.6, len(models) - 0.2)
        ax.grid(axis="y", visible=False)
    save(fig, "fig_exp4_paired_forest.pdf",
         "results/full_u100_c1000_final/paired.csv and results/duolingo_final/paired.csv (reference fsrs_opt, log_loss; user-clustered bootstrap, 1000 resamples)",
         "Experiment 4: paired log-loss difference of each Bayesian model and the GBDT against FSRS-6 (opt.), 95% CIs, both datasets (negative favours the model).")


def fig_exp4_overfit():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1.7, 0.8, 1.3]})
    ax = axes[0]
    names = list(OVERFIT_VAL_TEST)
    x = np.arange(len(names)); w = 0.4
    va = [OVERFIT_VAL_TEST[n][0] for n in names]; te = [OVERFIT_VAL_TEST[n][1] for n in names]
    ax.bar(x - w / 2, va, w, color="#d0d0d0", edgecolor="#333333", linewidth=0.4, label="Validation")
    ax.bar(x + w / 2, te, w, color=C4["gbdt"], edgecolor="#333333", linewidth=0.4, label="Test")
    for xi, v in zip(list(x - w / 2) + list(x + w / 2), va + te):
        ax.text(xi, 0.01, f"{v:.4f}", ha="center", va="bottom", rotation=90, fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(["Anki", "Duolingo\n(validation: 5,000-user dev sample)"], fontsize=6.5); ax.set_ylim(0, 0.45)
    ax.set_ylabel("GBDT log loss")
    ax.set_title("(a) Validation vs test"); ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ax.bar([0, 1], OVERFIT_TRAIN_TEST, 0.6, color=["#d0d0d0", C4["gbdt"]], edgecolor="#333333", linewidth=0.4)
    for xi, v in zip([0, 1], OVERFIT_TRAIN_TEST):
        ax.text(xi, 0.01, f"{v:.4f}", ha="center", va="bottom", rotation=90, fontsize=6.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Train", "Test"]); ax.set_ylim(0, 0.45)
    ax.set_title("(b) Anki train vs test"); ax.grid(axis="x", visible=False)
    ax = axes[2]
    y = np.arange(len(OVERFIT_UNSEEN))[::-1]
    vals = [v for _, v, _ in OVERFIT_UNSEEN]
    ax.barh(y, vals, color=[E4_COL[k] for _, _, k in OVERFIT_UNSEEN], edgecolor="#333333", linewidth=0.4, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.4f}", va="center", fontsize=6.5)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _, _ in OVERFIT_UNSEEN], fontsize=7)
    ax.set_xlim(0, 0.34)
    ax.set_title("(c) Duolingo, users with\nno training rows", fontsize=8)
    ax.set_xlabel("Log loss"); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_exp4_overfit.pdf", "FACTS.md section 12 (overfitting checks, hard-coded)",
         "Experiment 4 overfitting checks: GBDT validation vs test log loss on both datasets, Anki train vs test, and the 2,004 scored Duolingo users with no training rows (15,918 scored events).")


# ---------------- Experiment 5 (constant floors; paper FACTS section "Anki" and "Duolingo") ----------------
RES5A = AXIOM / "results" / "paper_anki"
RES5D = AXIOM / "results" / "paper_duolingo"
E5_FLOORS = [("const_global", "global", "--"),
             ("const_user", "per user", ":"),
             ("const_user_smooth", "smoothed, m = 10", "-.")]
E5_SHORT = {"fsrs_default": "FSRS-6\ndefault", "fsrs_opt": "FSRS-6\nopt.", "hlr": "HLR",
            "ours": "Ours v1\n(MCMC)", "ours_gpu": "Ours v1\n(MCMC)", "ours_kappa": "Ours v1\n(+$\\kappa$)",
            "ours_v2": "Ours v2\n(MAP)", "ours_v3": "Ours v3\n(MAP)", "gbdt": "GBDT",
            "laglogit": "LagLogit\n+$\\Delta t$"}
E5_COL = {**E4_COL, "ours_kappa": C["ours_kappa"]}


def _e5_overall(path):
    t = pd.read_csv(path)
    return t[t.scope == "overall"].set_index("model")


e5_anki = _e5_overall(RES5A / "metrics.csv")
e5_duo = _e5_overall(RES5D / "metrics.csv")


def fig_exp5_floors():
    panels = [(e5_anki, ["fsrs_default", "fsrs_opt", "hlr", "ours", "ours_kappa", "ours_v2", "ours_v3", "gbdt"],
               "(a) Anki, 95,400 scored events", 0.80),
              (e5_duo, ["fsrs_default", "fsrs_opt", "hlr", "ours_gpu", "laglogit", "ours_v2", "ours_v3", "gbdt"],
               "(b) Duolingo, 1,189,355 scored events", 0.50)]
    fig, axes = plt.subplots(2, 1, figsize=(W, 5.0))
    for ax, (tab, models, title, ytop) in zip(axes, panels):
        x = np.arange(len(models))
        vals = [float(tab.loc[m, "log_loss"]) for m in models]
        ax.bar(x, vals, width=0.65, color=[E5_COL[m] for m in models], edgecolor="#333333", linewidth=0.4, zorder=2)
        for xi, m, v in zip(x, models, vals):  # values sit inside the bar base, clear of the floor lines
            ax.text(xi, 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5, zorder=4, rotation=90,
                    color="#111111" if m == "ours_kappa" else "white")
        # floors: dashed lines with labels in the right margin, leader lines, spread so labels do not collide
        trans = ax.get_yaxis_transform()
        spans = sorted(((float(tab.loc[key, "log_loss"]), name, ls) for key, name, ls in E5_FLOORS), key=lambda t: t[0])
        gap = 0.075 * ytop  # one-line labels, about 0.11 in tall
        ypos = []
        for v, _, _ in spans:
            ypos.append(v if not ypos else max(v, ypos[-1] + gap))
        for (v, name, ls), yl in zip(spans, ypos):
            ax.axhline(v, color="#222222", lw=0.9, ls=ls, zorder=3)
            ax.annotate(f"{name}  {v:.4f}", xy=(1.0, v), xycoords=trans, xytext=(1.03, yl), textcoords=trans,
                        fontsize=7.5, va="center", ha="left", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#444444", shrinkA=0, shrinkB=0))
        ax.set_xticks(x)
        ax.set_xticklabels([E5_SHORT[m] for m in models], fontsize=7)
        ax.set_ylim(0, ytop)
        ax.set_ylabel("Log loss (lower is better)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.subplots_adjust(right=0.74, hspace=0.45)
    save(fig, "fig_exp5_floors.pdf",
         "results/paper_anki/metrics.csv and results/paper_duolingo/metrics.csv (scope=overall; the three constant rows are the floors)",
         "Experiment 5: overall log loss of every model on Anki and on Duolingo, with the three constant floors as dashed reference lines.")


# ---------------- Experiment 6 gap analysis (validation users only; FACTS section 15) ----------------
def fig_exp6_gap():
    t = pd.read_csv(OUT / "srsb_gap.csv")          # copy of paper/data/srsb_gap.csv
    labels = ["Base (78 features)", "+ top-200 keyed statistics",
              "+ sibling and clock (410 columns)", "+ online layer"]
    vals = [float(v) for v in t["LogLoss_weighted_87users"].iloc[:4]]
    rwkv = float(t.loc[t["model"] == "RWKV-Instant", "LogLoss_weighted_87users"].iloc[0])
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.6))
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=C["ours"], edgecolor="#333333", linewidth=0.4, height=0.6, zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.4f}", va="center", ha="left", fontsize=7)
    ax.axvline(rwkv, color="#444444", lw=0.9, ls="--", zorder=3)
    ax.text(rwkv + 0.0008, y[0] + 0.55, f"RWKV-Instant {rwkv:.4f}", ha="left", va="center", fontsize=7,
            color="#444444", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.22, 0.26)  # does not start at 0: the differences would be invisible
    ax.text(1.0, 1.0, "Axis starts at 0.22, not 0", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5, color="#555555")
    ax.set_ylim(-0.6, y[0] + 1.1)
    ax.set_xlabel("Weighted log loss (87 validation users)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_exp6_gap.pdf",
         "figures/data/srsb_gap.csv (copy of paper/data/srsb_gap.csv; column LogLoss_weighted_87users; FACTS section 15)",
         "Experiment 6 validation gap: weighted log loss on the 87 aligned validation users for the base model, "
         "the keyed statistics and the online layer, with RWKV-Instant as a dashed reference line.")


def spot_checks_exp6():
    """Experiment 6 gap table: srsb_gap.csv against the FACTS section 15 values."""
    t = pd.read_csv(OUT / "srsb_gap.csv").set_index("model")
    want = {"Base (the 78 features of model A)": (0.2504, 0.3119),
            "+ top-200 keyed statistics": (0.2437, 0.3064),
            "+ sibling and clock statistics (410 columns)": (0.2420, 0.3045),
            "+ online layer": (0.2410, 0.3035),
            "RWKV-Instant": (0.2334, None)}
    for name, (ll87, ll100) in want.items():
        assert abs(float(t.loc[name, "LogLoss_weighted_87users"]) - ll87) < 5e-5, name
        if ll100 is not None:
            assert abs(float(t.loc[name, "LogLoss_weighted_100users"]) - ll100) < 5e-5, name
    for tok in ("0.2504", "0.2437", "0.2420", "0.2410", "0.2334", "0.3119", "0.3064", "0.3045", "0.3035"):
        facts_has(tok)


# ---------------- spot checks against FACTS sections 3-4 and 5, 10, 11 ----------------
FACTS_TEXT = (BLACKBOOK / "docs" / "FACTS.md").read_text(encoding="utf-8")


def facts_has(token):
    """FACTS.md must contain the token; FACTS tables also write 0.261 as .261."""
    variants = {token}
    if token.startswith("0."):
        variants.add(token[1:])
    assert any(v in FACTS_TEXT for v in variants), f"FACTS.md does not contain {token!r}"


def spot_checks(gap, paired_e1, user_counts, duo_counts):
    def near(a, b, tol):
        assert abs(a - b) <= tol, f"spot check failed: {a} vs {b}"
    ov = overall
    near(ov.loc["fsrs_opt", "log_loss"], 0.3794, 5e-4)
    near(ov.loc["ours", "log_loss"], 0.4221, 5e-4)
    near(ov.loc["ours_kappa", "auc"], 0.6931, 5e-4)
    near(ov.loc["hlr", "auc"], 0.5554, 5e-4)
    near(ov.loc["ours", "ece"], 0.0252, 5e-4)
    near(gap_series("hlr", "mean_bias")[4], -0.249, 5e-4)
    near(gap_series("ours", "mean_bias")[4], 0.090, 5e-4)
    near(gap["dyn"]["14–60d"][0], 0.273, 5e-4)
    near(gap["hlr"]["0–1d"][0], 2.241, 5e-4)
    near(gap["dyn"]["60d+"][1], 0.075, 5e-4)
    near(paired_e1["dyn"]["14–60d"][0], -0.0735, 5e-4)
    near(diag_ours["lam"]["rhat"], 2.44, 0.01)
    assert user_counts == [78, 68, 86, 52], user_counts

    # Experiment 3 (FACTS 11): result files against FACTS values.
    d = duo_overall
    near(d.loc["ours_gpu", "log_loss"], 0.268, 5e-4)
    near(d.loc["fsrs_opt", "log_loss"], 0.300, 5e-4)
    near(d.loc["laglogit", "auc"], 0.653, 5e-4)
    near(d.loc["ours_gpu", "ece"], 0.014, 5e-4)
    near(d.loc["hlr", "mean_bias"], 0.072, 5e-4)
    assert int(d.loc["ours_gpu", "n"]) == 1189355, d.loc["ours_gpu", "n"]
    near(duo_gap_value("ours_gpu", "1d", "log_loss"), 0.261, 5e-4)
    near(duo_gap_value("fsrs_opt", "4-14d", "log_loss"), 0.324, 5e-4)
    row = duo_paired[(duo_paired.reference == "fsrs_opt") & (duo_paired.model == "ours_gpu")
                     & (duo_paired.metric == "log_loss")].iloc[0]
    near(row["diff"], -0.032, 5e-4)
    near(row["lo"], -0.033, 5e-4)
    near(row["hi"], -0.031, 5e-4)
    for tok in ("1,189,355", "−0.032 [−0.033, −0.031]", "0.268", "0.300",
                "0.653", "0.014", "+0.072", "0.261", "0.324"):
        facts_has(tok)
    # Ours minus LagLogit: hard-coded from FACTS 11; the difference of the two
    # FSRS-relative paired diffs must agree with it to rounding.
    ll_ours_fsrs = _duo_ours_minus_fsrs("log_loss")[0]
    ll_lag_fsrs = float(duo_paired[(duo_paired.reference == "fsrs_opt")
                                   & (duo_paired.model == "laglogit")
                                   & (duo_paired.metric == "log_loss")]["diff"].iloc[0])
    near(ll_ours_fsrs - ll_lag_fsrs, DUO_OURS_VS_LAGLOGIT["log_loss"][0], 1.5e-3)
    auc_ours_fsrs = _duo_ours_minus_fsrs("auc")[0]
    auc_lag_fsrs = float(duo_paired[(duo_paired.reference == "fsrs_opt")
                                    & (duo_paired.model == "laglogit")
                                    & (duo_paired.metric == "auc")]["diff"].iloc[0])
    near(auc_ours_fsrs - auc_lag_fsrs, DUO_OURS_VS_LAGLOGIT["auc"][0], 1.5e-3)
    facts_has("−0.023 [−0.025, −0.021]")
    facts_has("+0.003 [+0.001, +0.004]")
    assert duo_counts == [30511, 29525, 23766, 17721], duo_counts
    for tok in ("30,511", "29,525", "23,766", "17,721", "41,223"):
        facts_has(tok)

    # Warm and cold (FACTS 10): shares sum to the 95,400 scored events, and the
    # share-weighted means reproduce the overall Anki values (FACTS 4.2) to rounding.
    assert WARM_N + COLD_N == 95400, WARM_N + COLD_N
    facts_has("53,931")
    facts_has("41,469")
    for m, (warm, cold) in WARM_COLD.items():
        for pair in (warm, cold):
            facts_has(f"{pair[0]:.3f}/{pair[1]:.3f}")
    w_ll = {m: (WARM_N * v[0][0] + COLD_N * v[1][0]) / 95400 for m, v in WARM_COLD.items()}
    near(w_ll["fsrs_opt"], overall.loc["fsrs_opt", "log_loss"], 1.5e-3)
    near(w_ll["hlr"], overall.loc["hlr", "log_loss"], 1.5e-3)
    near(w_ll["ours"], overall.loc["ours", "log_loss"], 1.5e-3)
    near(w_ll["fsrs_default"], overall.loc["fsrs_default", "log_loss"], 1.5e-3)

    # Task 3 (FACTS 5) and cross-dataset values.
    for tok in ("0/40", "0/12", "6/20", "2,285", "1,452", "49 and 271"):
        facts_has(tok)
    facts_has("0.3794")
    facts_has("0.6805")
    near(overall.loc["fsrs_default", "log_loss"], 0.3960, 5e-4)
    near(overall.loc["hlr", "log_loss"], 0.6805, 5e-4)


def spot_checks_exp5():
    """Experiment 5 floors and Duolingo gap: result files against the paper FACTS values (copied to FACTS 13)."""
    def near(a, b, tol):
        assert abs(a - b) <= tol, f"spot check failed: {a} vs {b}"
    near(e5_anki.loc["const_global", "log_loss"], 0.4544, 5e-5)
    near(e5_anki.loc["const_user", "log_loss"], 0.4308, 5e-5)
    near(e5_anki.loc["const_user_smooth", "log_loss"], 0.4307, 5e-5)
    near(e5_duo.loc["const_global", "log_loss"], 0.2792, 5e-5)
    near(e5_duo.loc["const_user", "log_loss"], 0.3725, 5e-5)
    near(e5_duo.loc["const_user_smooth", "log_loss"], 0.2723, 5e-5)
    near(e5_duo.loc["fsrs_opt", "log_loss"], 0.3003, 5e-5)
    near(e5_duo.loc["gbdt", "log_loss"], 0.2588, 5e-5)
    for tok in ("0.4544", "0.4308", "0.4307", "0.2792", "0.3725", "0.2723"):
        facts_has(tok)


def write_sources():
    lines = ["# Figure sources (Chapter 6 data figures)", "",
             "Generated by `blackbook/scripts/make_figures.py` from the result files below. "
             "Do not edit by hand; rerun the script.", "",
             "| Figure file | Source file(s) | What it shows |", "|---|---|---|"]
    for name, src, shows in SOURCES:
        lines.append(f"| `{name}` | `{src}` | {shows} |")
    lines += ["", "Notes:",
              "- Experiment 1 values are parsed from `AnkiFirstRun/anki_second_run.txt`; the spot checks in the script compare them with FACTS section 3.",
              "- Timings are hard-coded from FACTS section 4.7; the Ours and Ours (+kappa) fit times are asserted equal to `run_info.json`.",
              "- Ours (+kappa) in Experiment 2 is the model named `ours_kappa`; in Experiment 1 it is the 'Dyn +kappa' variant.",
              "- Experiment 1 uses one colour per variant in every Exp 1 figure: learned lambda green, lambda=0 brown (#8d6e63), lambda=5 purple (#6a1b9a), +kappa yellow, LagLogit grey, HLR red. Brown and purple are not in the PLAN palette.",
              "- Reliability bins with fewer than 20 events are not drawn. Per-user log loss is the unweighted mean over a user's events.",
              "- Experiment 3 (Duolingo) files are read from `results/duolingo_full/`. Its `ours_gpu` column is the GPU port of the model and is labelled 'Ours' in every figure.",
              "- Experiment 3 has no scored events at 15–60 days or 61+ days, so `fig_exp3_gap_logloss` shows three bins only.",
              "- Hard-coded from FACTS and checked against FACTS.md text: the Ours minus LagLogit+dt interval (FACTS 11), the warm and cold values (FACTS 10), the Task 3 gate counts and minimum bulk ESS (FACTS 5). The LagLogit row of `fig_exp3_paired_forest` is not in `paired.csv`.",
              "- Ours minus FSRS-6 (default) is not shown on Duolingo: `paired.csv` has no such row.",
              "- Warm/cold and Task 3 values are not in the result files; they come from FACTS sections 10 and 5 and are not re-derived here.",
              "- Experiment 4 figures read `results/full_u100_c1000_final/` and `results/duolingo_final/` (the final runs; HLR, FSRS and v1 rows equal the earlier runs). `ours_gpu` on Duolingo is labelled Ours (v1, MCMC). `fig_exp4_overfit` values are hard-coded from FACTS section 12.",
              "- Experiment 5 floors (`fig_exp5_floors`) read `results/paper_anki/metrics.csv` and `results/paper_duolingo/metrics.csv`. The constant rows are the floors: global, per user, and per user smoothed toward the global rate with m = 10. Ours v1 on Duolingo is `ours_gpu`. Ours v1 (+kappa) appears on Anki only.",
              ""]
    (OUT / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_overall_bars()
    fig_gap_logloss()
    fig_gap_auc()
    fig_gap_bias()
    fig_reliability()
    fig_pred_hist()
    fig_paired_forest()
    user_counts = fig_user_wins()
    fig_user_scatter()
    fig_mcmc()
    fig_long_run()
    fig_timings()
    gap, paired_e1 = parse_exp1()
    fig_exp1_gap_logloss(gap)
    fig_exp1_gap_bias(gap)
    fig_exp1_paired_forest(paired_e1)
    fig_exp3_overall_bars()
    fig_exp3_gap_logloss()
    fig_exp3_reliability()
    fig_exp3_paired_forest()
    duo_counts = fig_exp3_user_wins()
    fig_cross_dataset()
    fig_task3_passfail()
    fig_warm_cold()
    fig_exp4_overall_bars()
    fig_exp4_paired_forest()
    fig_exp4_overfit()
    fig_exp5_floors()
    fig_exp6_gap()
    spot_checks_exp5()
    spot_checks_exp6()
    spot_checks(gap, paired_e1, user_counts, duo_counts)
    write_sources()
    print(f"wrote {len(SOURCES)} figures to {OUT}")


if __name__ == "__main__":
    main()
