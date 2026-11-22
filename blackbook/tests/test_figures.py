"""Data figures (Tasks 1.2 and 5.1): the script runs, 26 PDFs exist, and plotted numbers match FACTS 3-4.

The numbers are checked through the script's own loading functions (imported by path;
importing runs only the data loading, not main()). The script is run once in place.
Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests -q
"""
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
AXIOM = ROOT.parent
SCRIPT = ROOT / "scripts" / "make_figures.py"
OUT = ROOT / "figures" / "data"
FACTS = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
PY = sys.executable  # the interpreter that runs pytest (the Axiom venv)

EXPECTED_PDFS = [
    "fig_overall_bars.pdf", "fig_gap_logloss.pdf", "fig_gap_auc.pdf", "fig_gap_bias.pdf",
    "fig_reliability.pdf", "fig_pred_hist.pdf", "fig_paired_forest.pdf", "fig_user_wins.pdf",
    "fig_user_scatter.pdf", "fig_mcmc_ess_rhat.pdf", "fig_long_run_lambda.pdf",
    "fig_timings.pdf", "fig_exp1_gap_logloss.pdf", "fig_exp1_gap_bias.pdf",
    "fig_exp1_paired_forest.pdf",
    "fig_exp3_overall_bars.pdf", "fig_exp3_gap_logloss.pdf", "fig_exp3_reliability.pdf",
    "fig_exp3_paired_forest.pdf", "fig_exp3_user_wins.pdf", "fig_cross_dataset.pdf",
    "fig_task3_passfail.pdf", "fig_warm_cold.pdf",
    "fig_exp4_overall_bars.pdf", "fig_exp4_paired_forest.pdf", "fig_exp4_overfit.pdf",
    "fig_exp5_floors.pdf", "fig_exp6_gap.pdf",
]


@pytest.fixture(scope="session")
def run_result():
    res = subprocess.run([PY, str(SCRIPT)], capture_output=True, text=True, timeout=600)
    return res


@pytest.fixture(scope="session")
def mf(run_result):
    """The script module, loaded by path (data loading runs; main() does not)."""
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------- run and files

def test_script_runs_and_reports_28_figures(run_result):
    assert run_result.returncode == 0, run_result.stderr[-2000:]
    assert "wrote 28 figures" in run_result.stdout, run_result.stdout


@pytest.mark.parametrize("name", EXPECTED_PDFS)
def test_pdf_exists_nonempty_and_valid(run_result, name):
    path = OUT / name
    assert path.is_file(), f"{name} missing"
    data = path.read_bytes()
    assert len(data) > 5000, f"{name} is only {len(data)} bytes"
    assert data[:5] == b"%PDF-", f"{name} is not a PDF"


def test_exactly_28_pdfs_in_output(run_result):
    pdfs = sorted(p.name for p in OUT.glob("*.pdf"))
    assert pdfs == sorted(EXPECTED_PDFS), pdfs


def test_sources_md_lists_every_figure(run_result):
    text = (OUT / "SOURCES.md").read_text(encoding="utf-8")
    for name in EXPECTED_PDFS:
        assert f"`{name}`" in text, f"{name} not in SOURCES.md"


def test_model_colours_match_plan():
    """PLAN.md fixed colours (Fixed decisions)."""
    text = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8").lower()
    for hexval in ("#1f4e79", "#5b9bd5", "#c00000", "#2e7d32", "#f9a825", "#7f7f7f"):
        assert hexval in text, f"colour {hexval} not in make_figures.py"


# ----------------------------------------------- FACTS 4.2 overall metrics

FACTS_42 = {  # model: (log loss, AUC, ECE) at 4 decimals
    "fsrs_opt": (0.3794, 0.7766, 0.0091),
    "fsrs_default": (0.3960, 0.7449, 0.0117),
    "hlr": (0.6805, 0.5554, 0.1464),
    "ours": (0.4221, 0.6921, 0.0252),
    "ours_kappa": (0.4219, 0.6931, 0.0255),
}


@pytest.mark.parametrize("model", list(FACTS_42))
def test_overall_metrics_match_facts_42(mf, model):
    ll, auc, ece = FACTS_42[model]
    row = mf.overall.loc[model]
    assert abs(row["log_loss"] - ll) < 6e-5, (model, row["log_loss"], ll)
    assert abs(row["auc"] - auc) < 6e-5, (model, row["auc"], auc)
    assert abs(row["ece"] - ece) < 6e-5, (model, row["ece"], ece)


# ------------------------------------------------- FACTS 4.3 per-gap table

FACTS_43_LL_AUC = {  # model: [(LL, AUC) for 1d, 2-3d, 4-14d, 15-60d, 61d+]
    "fsrs_default": [(.409, .748), (.402, .730), (.369, .737), (.401, .725), (.418, .771)],
    "fsrs_opt": [(.396, .769), (.389, .755), (.361, .760), (.374, .781), (.389, .817)],
    "hlr": [(.942, .658), (.734, .637), (.555, .616), (.473, .599), (.771, .628)],
    "ours": [(.423, .708), (.426, .676), (.398, .680), (.419, .703), (.460, .763)],
    "ours_kappa": [(.423, .708), (.426, .677), (.398, .681), (.419, .705), (.460, .764)],
}


@pytest.mark.parametrize("model", list(FACTS_43_LL_AUC))
def test_per_gap_ll_and_auc_match_facts_43(mf, model):
    for i, (ll, auc) in enumerate(FACTS_43_LL_AUC[model]):
        got_ll = mf.gap_series(model, "log_loss")[i]
        got_auc = mf.gap_series(model, "auc")[i]
        assert abs(got_ll - ll) < 6e-4, (model, i, got_ll, ll)
        assert abs(got_auc - auc) < 6e-4, (model, i, got_auc, auc)


def test_per_gap_bias_matches_facts_43(mf):
    """FACTS 4.3: HLR +0.170 at 1d, -0.249 at 61d+; ours -0.006 at 1d, +0.090 at 61d+."""
    assert abs(mf.gap_series("hlr", "mean_bias")[0] - 0.170) < 6e-4
    assert abs(mf.gap_series("hlr", "mean_bias")[4] + 0.249) < 6e-4
    assert abs(mf.gap_series("ours", "mean_bias")[0] + 0.006) < 6e-4
    assert abs(mf.gap_series("ours", "mean_bias")[4] - 0.090) < 6e-4


def test_gap_ordering_fsrs_opt_gt_def_gt_ours_gt_hlr(mf):
    """FACTS 4.3: model order is the same in every bin: FSRS opt > FSRS def > ours > HLR."""
    for i in range(5):
        ll = {m: mf.gap_series(m, "log_loss")[i] for m in ("fsrs_opt", "fsrs_default", "ours", "hlr")}
        assert ll["fsrs_opt"] < ll["fsrs_default"] < ll["ours"] < ll["hlr"], (i, ll)


# -------------------------------------- FACTS 3 Experiment 1 (parsed table)

FACTS_3_LL = {  # model: LL for 0-1d, 1-3d, 3-14d, 14-60d, 60d+
    "laglogit": [.371, .345, .350, .346, .472],
    "hlr": [2.241, .492, .368, .266, .696],
    "dyn": [.405, .329, .337, .273, .420],
    "dyn0": [.441, .397, .338, .283, .401],
    "dyn5": [.398, .325, .332, .285, .440],
    "dynk": [.402, .328, .335, .272, .421],
}
FACTS_3_BIAS = {
    "laglogit": [-.027, -.110, -.108, -.155, -.174],
    "hlr": [.243, .104, .068, -.001, -.232],
    "dyn": [-.040, -.089, -.058, -.051, .075],
    "dyn0": [-.080, -.149, -.072, -.064, .008],
    "dyn5": [-.016, -.082, -.065, -.067, .055],
    "dynk": [-.038, -.087, -.057, -.049, .075],
}


def test_exp1_ll_matches_facts_3(mf):
    gap, _ = mf.parse_exp1()
    for model, vals in FACTS_3_LL.items():
        for b, want in zip(mf.EXP1_BINS, vals):
            got = gap[model][b][0]
            assert abs(got - want) < 6e-4, (model, b, got, want)


def test_exp1_bias_matches_facts_3(mf):
    gap, _ = mf.parse_exp1()
    for model, vals in FACTS_3_BIAS.items():
        for b, want in zip(mf.EXP1_BINS, vals):
            got = gap[model][b][1]
            assert abs(got - want) < 6e-4, (model, b, got, want)


def test_exp1_paired_matches_facts_3(mf):
    """FACTS 3: Dyn learned-lambda minus LagLogit+dt, 95% CIs."""
    _, pe = mf.parse_exp1()
    want = {"0–1d": (0.0333, 0.0107, 0.1115), "1–3d": (-0.0162, -0.0332, 0.0123),
            "3–14d": (-0.0129, -0.0654, 0.0132), "14–60d": (-0.0735, -0.1032, -0.0573),
            "60d+": (-0.0525, -0.1390, 0.0270)}
    for b, (d, lo, hi) in want.items():
        got = pe["dyn"][b]
        assert abs(got[0] - d) < 6e-4 and abs(got[1] - lo) < 6e-4 and abs(got[2] - hi) < 6e-4, (b, got)


def test_exp1_spot_values_match_facts_3(mf):
    gap, pe = mf.parse_exp1()
    assert abs(gap["dyn"]["14–60d"][0] - 0.273) < 6e-4
    assert abs(gap["hlr"]["0–1d"][0] - 2.241) < 6e-4


# ----------------------------------------------- FACTS 4.5 user wins

def test_user_wins_match_facts_45(mf):
    """FACTS 4.5: FSRS opt beats ours on 78; FSRS def on 68; ours beats HLR on 86; ours+kappa beats ours on 52."""
    U = mf.user_mean_ll()
    got = [int((U["fsrs_opt"] < U["ours"]).sum()), int((U["fsrs_default"] < U["ours"]).sum()),
           int((U["ours"] < U["hlr"]).sum()), int((U["ours_kappa"] < U["ours"]).sum())]
    assert got == [78, 68, 86, 52], got


def test_user_wins_csv_convention_matches_plot(mf):
    """user_wins.csv: users_lower_log_loss counts users where `model` is lower than `reference`."""
    w = mf.wins
    row = lambda r, m: int(w[(w.reference == r) & (w.model == m)].users_lower_log_loss.iloc[0])
    assert row("ours", "fsrs_opt") == 78
    assert row("ours", "fsrs_default") == 68
    assert row("ours", "ours_kappa") == 52
    assert 100 - row("ours", "hlr") == 86


# ----------------------------------------------- FACTS 4.5 paired bootstrap

@pytest.mark.parametrize("ref,metric,diff,lo,hi", [
    ("fsrs_opt", "log_loss", 0.043, 0.033, 0.055),
    ("fsrs_opt", "auc", -0.084, -0.110, -0.064),
    ("fsrs_default", "log_loss", 0.026, 0.013, 0.042),
    ("fsrs_default", "auc", -0.053, -0.087, -0.023),
    ("hlr", "log_loss", -0.258, -0.314, -0.204),
    ("hlr", "auc", 0.137, 0.075, 0.203),
    # FACTS 4.5: ours+kappa minus ours = -0.0002 [-0.0008, +0.0004], so ours minus ours+kappa = +0.0002.
    ("ours_kappa", "log_loss", 0.0002, -0.0004, 0.0008),
])
def test_forest_values_match_facts_45(mf, ref, metric, diff, lo, hi):
    d, l, h = mf._ours_minus(ref, metric)
    assert abs(d - diff) < 6e-4 and abs(l - lo) < 6e-4 and abs(h - hi) < 6e-4, (ref, metric, d, l, h)


def test_forest_panels_draw_every_ci(mf, monkeypatch):
    """Every CI (including HLR log loss, -0.258 [-0.314, -0.204]) must lie inside the
    axis limits the figure function actually sets. The figure is captured, not re-derived."""
    captured = []
    monkeypatch.setattr(mf, "save", lambda fig, name, *a: captured.append(fig))
    mf.fig_paired_forest()
    fig = captured[0]
    refs = ["fsrs_opt", "fsrs_default", "hlr", "ours_kappa"]
    for ax, metric in [(fig.axes[0], "log_loss"), (fig.axes[1], "auc")]:
        x0, x1 = ax.get_xlim()
        for ref in refs:
            d, lo, hi = mf._ours_minus(ref, metric)
            assert x0 <= lo and hi <= x1, (
                f"{metric} vs {ref}: CI [{lo:.3f}, {hi:.3f}] outside drawn xlim ({x0:.3f}, {x1:.3f})")


# ---------------------------------------------- FACTS 4.4 reliability

def test_reliability_bin_05_06_matches_facts_44(mf):
    """FACTS 4.4: ours 0.5-0.6 bin predicts 0.555, observed 0.629."""
    p = mf.preds["ours"].values
    edges = np.linspace(0, 1, 11)
    b = np.clip(np.digitize(p, edges) - 1, 0, 9)
    sel = b == 5
    assert abs(p[sel].mean() - 0.555) < 6e-4, p[sel].mean()
    assert abs(mf.preds.y.values[sel].mean() - 0.629) < 6e-4, mf.preds.y.values[sel].mean()


# ------------------------------------------- FACTS 4.6 MCMC and 4.7 timings

def test_mcmc_values_match_facts_46(mf):
    assert abs(mf.diag_ours["lam"]["ess"] - 3.0) < 0.05
    assert abs(mf.diag_ours["lam"]["rhat"] - 2.44) < 0.01
    assert abs(mf.diag_kappa["kappa"]["rhat"] - 1.94) < 0.01
    assert abs(mf.diag_kappa["kappa"]["ess"] - 3.5) < 0.05
    assert abs(mf.diag_ours["tau2_gamma"]["ess"] - 143) < 1


def test_timings_are_the_facts_47_values():
    for token in ("27,530", "26,130", "1,266", "1,340", "653 s", "45 s", "0.3 s"):
        assert token in FACTS, f"{token} not in FACTS 4.7"
    text = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")
    for n in ("27530", "26130", "1266", "1340", "653", "45"):
        assert re.search(rf"\b{n}\b", text), n


def test_long_run_trace_matches_run_log(mf):
    pts = []
    for line in (mf.LONG / "run.log").read_text().splitlines():
        m = mf.LAM_RE.search(line)
        if m:
            pts.append((int(m.group(1)), float(m.group(3))))
    assert len(pts) == 14, len(pts)
    assert pts[-1][0] == 1400
    assert abs(pts[0][1] - 0.3422) < 1e-4
    assert abs(pts[-1][1] - 1.70) < 0.01


# ------------------------------------- Task 5.1: Experiment 3 and cross-dataset figures

FACTS_11_OVERALL = {  # model (csv name): (log loss, AUC, ECE) at 3 decimals, FACTS 11
    "fsrs_default": (0.302, 0.566, 0.051),
    "fsrs_opt": (0.300, 0.570, 0.050),
    "hlr": (0.418, 0.521, 0.072),
    "ours_gpu": (0.268, 0.656, 0.014),
    "laglogit": (0.291, 0.653, 0.020),
}


def test_exp3_overall_matches_facts_11(mf):
    for model, (ll, auc, ece) in FACTS_11_OVERALL.items():
        row = mf.duo_overall.loc[model]
        assert abs(row["log_loss"] - ll) < 6e-4, (model, row["log_loss"], ll)
        assert abs(row["auc"] - auc) < 6e-4, (model, row["auc"], auc)
        assert abs(row["ece"] - ece) < 6e-4, (model, row["ece"], ece)


FACTS_11_GAP = {  # gap bin: {model: (LL, AUC)} and the scored n, FACTS 11
    "1d": ({"fsrs_default": (.290, .580), "fsrs_opt": (.288, .584), "hlr": (.481, .543),
            "ours_gpu": (.261, .660), "laglogit": (.290, .652)}, 444662),
    "2-3d": ({"fsrs_default": (.293, .564), "fsrs_opt": (.292, .567), "hlr": (.407, .530),
              "ours_gpu": (.270, .652), "laglogit": (.291, .650)}, 376692),
    "4-14d": ({"fsrs_default": (.325, .554), "fsrs_opt": (.324, .556), "hlr": (.353, .522),
               "ours_gpu": (.275, .655), "laglogit": (.292, .658)}, 368001),
}


def test_exp3_gap_values_and_counts_match_facts_11(mf):
    for gap, (vals, n) in FACTS_11_GAP.items():
        assert int(mf.duo_gap_value("fsrs_opt", gap, "n")) == n, gap
        for model, (ll, auc) in vals.items():
            assert abs(mf.duo_gap_value(model, gap, "log_loss") - ll) < 6e-4, (gap, model)
            assert abs(mf.duo_gap_value(model, gap, "auc") - auc) < 6e-4, (gap, model)


def test_exp3_gap_figure_has_only_the_three_scored_bins(mf):
    """FACTS 11: no scored events at 15-60d or 61d+, so the figure must not plot those bins."""
    assert mf.DUO_GAPS == ["1d", "2-3d", "4-14d"]
    assert int(mf.duo_gap[mf.duo_gap.bin.isin(["15-60d", "61d+"])].n.sum()) == 0


def test_exp3_paired_matches_paired_csv_and_facts_11(mf):
    d, lo, hi = mf._duo_ours_minus_fsrs("log_loss")
    assert abs(d + 0.032) < 6e-4 and abs(lo + 0.033) < 6e-4 and abs(hi + 0.031) < 6e-4, (d, lo, hi)
    d, lo, hi = mf._duo_ours_minus_fsrs("auc")
    assert abs(d - 0.087) < 6e-4 and abs(lo - 0.083) < 6e-4 and abs(hi - 0.091) < 6e-4, (d, lo, hi)
    # Ours minus LagLogit+dt: not in paired.csv, hard-coded from FACTS 11.
    assert mf.DUO_OURS_VS_LAGLOGIT["log_loss"] == (-0.023, -0.025, -0.021)
    assert mf.DUO_OURS_VS_LAGLOGIT["auc"] == (0.003, 0.001, 0.004)


def test_exp3_ci_inside_forest_axes(mf, monkeypatch):
    captured = []
    monkeypatch.setattr(mf, "save", lambda fig, name, *a: captured.append(fig))
    mf.fig_exp3_paired_forest()
    fig = captured[0]
    checks = [(fig.axes[0], mf._duo_ours_minus_fsrs("log_loss")),
              (fig.axes[1], mf._duo_ours_minus_fsrs("auc")),
              (fig.axes[0], mf.DUO_OURS_VS_LAGLOGIT["log_loss"]),
              (fig.axes[1], mf.DUO_OURS_VS_LAGLOGIT["auc"])]
    for ax, (d, lo, hi) in checks:
        x0, x1 = ax.get_xlim()
        assert x0 <= lo and hi <= x1, (d, lo, hi, x0, x1)


def test_exp3_user_wins_match_facts_11(mf, monkeypatch):
    captured = []
    monkeypatch.setattr(mf, "save", lambda fig, name, *a: captured.append(fig))
    counts = mf.fig_exp3_user_wins()
    assert counts == [30511, 29525, 23766, 17721], counts
    shares = [round(c / 41223 * 100, 1) for c in counts]
    assert shares == [74.0, 71.6, 57.7, 43.0], shares
    # FSRS-6 rows agree with user_wins.csv (the function asserts this; check the csv directly too).
    w = mf.duo_wins
    assert int(w[(w.reference == "fsrs_opt") & (w.model == "ours_gpu")].users_lower_log_loss.iloc[0]) == 30511


def test_exp3_task3_counts_match_facts_5(mf):
    """FACTS 5 gate outcomes and minimum bulk ESS, as hard-coded in make_figures.py."""
    assert FACTS.count("0/40 fits pass") == 1
    assert "0/12 across four kernels" in FACTS and "6/20 passing fits overall" in FACTS
    assert "does not pass" in FACTS and "both chains fail" in FACTS
    assert "both static cohorts pass" in FACTS
    assert mf.TASK3_SYNTH_DEFAULT == (0, 40)
    assert mf.TASK3_REMEDY_FULL == (0, 12)
    assert mf.TASK3_REMEDY_ALL == (6, 20)
    assert mf.TASK3_ANKI_FULL == (0, 2)
    assert mf.TASK3_ANKI_STATIC == (2, 2)
    assert mf.TASK3_ANKI_MIN_ESS == {"Cohort 1": (49, 2285), "Cohort 2": (271, 1452)}
    assert "2,285 and 1,452 vs 49 and 271" in FACTS


def test_exp3_warm_cold_match_facts_10(mf):
    text = {
        "fsrs_opt": ("0.385/0.774", "0.372/0.781"),
        "fsrs_default": ("0.402/0.739", "0.388/0.754"),
        "ours": ("0.426/0.699", "0.417/0.684"),
        "hlr": ("0.663/0.561", "0.703/0.553"),
    }
    for m, (warm, cold) in text.items():
        assert warm in FACTS and cold in FACTS, m
        (wl, wa), (cl, ca) = mf.WARM_COLD[m]
        assert f"{wl:.3f}/{wa:.3f}" == warm and f"{cl:.3f}/{ca:.3f}" == cold, m
    assert mf.WARM_N == 53931 and mf.COLD_N == 41469
    assert mf.WARM_N + mf.COLD_N == 95400
    assert round(mf.COLD_N / 95400 * 100, 1) == 43.5


def test_exp3_cross_dataset_values_match_facts(mf):
    """Anki LL from FACTS 4.2 and Duolingo LL from FACTS 11; the order of FSRS-6 and Ours reverses."""
    anki = {"fsrs_opt": 0.3794, "ours": 0.4221}
    for m, v in anki.items():
        assert abs(mf.overall.loc[m, "log_loss"] - v) < 6e-5, m
    assert mf.overall.loc["fsrs_opt", "log_loss"] < mf.overall.loc["ours", "log_loss"]  # Anki: FSRS better
    assert mf.duo_overall.loc["ours_gpu", "log_loss"] < mf.duo_overall.loc["fsrs_opt", "log_loss"]  # Duolingo: Ours better
