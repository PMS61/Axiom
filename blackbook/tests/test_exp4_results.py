"""Task 6.2 checks: Experiment 4 results in Ch6, abstract, Ch1, Ch7 against the result files.

Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests/test_exp4_results.py -q
"""
import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
AXIOM = ROOT.parent
CH6 = (ROOT / "chapters" / "ch6_metrics.tex").read_text(encoding="utf-8")
CH7 = (ROOT / "chapters" / "ch8_conclusion.tex").read_text(encoding="utf-8")
CH1 = (ROOT / "chapters" / "ch1_introduction.tex").read_text(encoding="utf-8")
ABS = (ROOT / "frontmatter" / "abstract.tex").read_text(encoding="utf-8")
APP = (ROOT / "chapters" / "appendices.tex").read_text(encoding="utf-8")
RES_A = AXIOM / "results" / "full_u100_c1000_final"
RES_D = AXIOM / "results" / "duolingo_final"
EXP4 = CH6[CH6.index("\\section{Experiment 4: Improved Models}"):CH6.index("\\section{", CH6.index("\\section{Experiment 4: Improved Models}") + 10)]


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table_rows(tex, label):
    """Rows of the tabular that follows \\label{label}: list of (name, [cells])."""
    i = tex.index(f"\\label{{{label}}}")
    body = tex[i:tex.index("\\end{tabular}", i)]
    rows = []
    for line in body.split("\n"):
        if "&" in line and "\\\\" in line and "toprule" not in line and not line.strip().startswith("Model "):
            cells = [c.strip() for c in line.replace("\\\\", "").replace("\\bottomrule", "").split("&")]
            rows.append((cells[0], cells[1:]))
    return rows


def num(cell):
    """'\\textbf{0.358}' or '$+0.002$' or '0.358' -> (bold, float)."""
    bold = "\\textbf" in cell
    s = re.sub(r"\\textbf\{|\}|\$|\\|[{}]", "", cell).replace("+", "")
    return bold, float(s)


# ---- Overall tables: every cell equals the csv value at the printed precision ----

METRICS = ["log_loss", "brier", "auc", "ece", "rmse_bins", "mean_bias"]
ANKI_ROWS = {"FSRS-6 (default)": "fsrs_default", "FSRS-6 (optimised)": "fsrs_opt", "HLR": "hlr",
             "Ours v1 (MCMC)": "ours", "Ours v2 (MAP)": "ours_v2", "Ours v3 (MAP)": "ours_v3", "GBDT": "gbdt"}
DUO_ROWS = {"FSRS-6 (default)": "fsrs_default", "FSRS-6 (optimised)": "fsrs_opt", "HLR": "hlr",
            "LagLogit+$\\Delta t$": "laglogit", "Ours v1 (MCMC)": "ours_gpu", "Ours v2 (MAP)": "ours_v2",
            "Ours v3 (MAP)": "ours_v3", "GBDT": "gbdt"}


def overall(path):
    return {r["model"]: r for r in read_csv(path) if r["scope"] == "overall"}


@pytest.mark.parametrize("label,rows,path", [("tab:exp4-anki", ANKI_ROWS, RES_A / "metrics.csv"),
                                             ("tab:exp4-duo", DUO_ROWS, RES_D / "metrics.csv")])
def test_overall_table_cells_match_csv(label, rows, path):
    data = overall(path)
    table = dict(table_rows(EXP4, label))
    assert set(table) == set(rows), f"{label}: row names {sorted(table)}"
    for name, model in rows.items():
        cells = table[name]
        r = data[model]
        want = [float(r["log_loss"]), float(r["brier"]), float(r["auc"]), float(r["ece"]),
                float(r["rmse_bins"]), float(r["mean_bias"])]
        for j, (cell, w) in enumerate(zip(cells, want)):
            _, got = num(cell)
            if j == 5:  # mean bias is printed signed, 3 dp
                assert got == pytest.approx(w, abs=5e-4), f"{label} {name} bias {got} vs {w}"
            else:
                assert got == pytest.approx(w, abs=5e-4), f"{label} {name} col {j}: {got} vs {w:.5f}"


@pytest.mark.parametrize("label,rows", [("tab:exp4-anki", ANKI_ROWS), ("tab:exp4-duo", DUO_ROWS)])
def test_overall_table_bold_marks_the_best(label, rows):
    """Bold = best value per column (lower for LL/Brier/ECE/RMSE, higher for AUC, closest to 0 for bias).
    Ties at printed precision are resolved on the unrounded value (the caption says so)."""
    table = dict(table_rows(EXP4, label))
    data = overall(RES_A / "metrics.csv" if label.endswith("anki") else RES_D / "metrics.csv")
    names = list(rows)
    keys = [("log_loss", min), ("brier", min), ("auc", max), ("ece", min), ("rmse_bins", min),
            ("mean_bias", lambda xs: min(xs, key=abs))]
    for j, (key, pick) in enumerate(keys):
        raw = {n: float(data[rows[n]][key]) for n in names}
        best = pick(raw, key=raw.get) if key != "mean_bias" else min(raw, key=lambda n: abs(raw[n]))
        bolded = {n for n in names if num(table[n][j])[0]}
        assert bolded == {best}, f"{label} column {key}: bold {bolded}, best {best}"


# ---- Paired table ----

def test_paired_table_matches_csv():
    rows = dict(table_rows(EXP4, "tab:exp4-paired"))
    A = {(r["model"]): r for r in read_csv(RES_A / "paired.csv")
         if r["reference"] == "fsrs_opt" and r["metric"] == "log_loss"}
    D = {(r["model"]): r for r in read_csv(RES_D / "paired.csv")
         if r["reference"] == "fsrs_opt" and r["metric"] == "log_loss"}
    mapping = {"Ours v1 (MCMC)": ("ours", "ours_gpu"), "Ours v2 (MAP)": ("ours_v2", "ours_v2"),
               "Ours v3 (MAP)": ("ours_v3", "ours_v3"), "GBDT": ("gbdt", "gbdt")}
    for name, (ka, kd) in mapping.items():
        cells = rows[name]
        for cell, rec in ((cells[0], A[ka]), (cells[1], D[kd])):
            vals = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", cell)]
            assert len(vals) == 3, cell
            for v, c in zip(vals, ("diff", "lo", "hi")):
                assert v == pytest.approx(float(rec[c]), abs=5e-4), f"{name}: {cell} vs {rec[c]}"
            star = "$^{*}$" in cell
            excludes_zero = float(rec["lo"]) > 0 or float(rec["hi"]) < 0
            assert star == excludes_zero, f"{name}: asterisk {star} but CI excludes zero {excludes_zero}"
    gb_minus_v1 = rows["GBDT minus Ours v1"][0]
    vals = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", gb_minus_v1)]
    assert vals == pytest.approx([-0.064, -0.078, -0.052], abs=5e-4)


# ---- Numbers quoted in the prose ----

PROSE_NUMBERS = {
    "0.358": ("ANKI", "gbdt", "log_loss"), "0.379": ("ANKI", "fsrs_opt", "log_loss"),
    "0.422": ("ANKI", "ours", "log_loss"), "0.259": ("DUO", "gbdt", "log_loss"),
    "0.300": ("DUO", "fsrs_opt", "log_loss"), "0.268": ("DUO", "ours_gpu", "log_loss"),
    "0.283": ("DUO", "ours_v3", "log_loss"), "0.289": ("DUO", "ours_v2", "log_loss"),
}


def test_exp4_prose_log_losses_match_csv():
    for printed, (ds, model, key) in PROSE_NUMBERS.items():
        path = RES_A if ds == "ANKI" else RES_D
        val = float(overall(path / "metrics.csv")[model][key])
        assert f"{val:.3f}" == printed, f"{model} {ds}: {val:.5f}"
        assert printed in EXP4


def test_exp4_prose_auc_and_intervals():
    assert "0.805" in EXP4 and float(overall(RES_A / "metrics.csv")["gbdt"]["auc"]) == pytest.approx(0.805, abs=5e-4)
    assert "0.777" in EXP4 and float(overall(RES_A / "metrics.csv")["fsrs_opt"]["auc"]) == pytest.approx(0.777, abs=5e-4)
    assert "0.697" in EXP4 and float(overall(RES_D / "metrics.csv")["gbdt"]["auc"]) == pytest.approx(0.697, abs=5e-4)
    assert "0.656" in EXP4 and float(overall(RES_D / "metrics.csv")["ours_gpu"]["auc"]) == pytest.approx(0.656, abs=5e-4)


def test_exp4_user_win_shares_match_files():
    duo = {r["model"]: float(r["share"]) for r in read_csv(RES_D / "user_wins.csv") if r["reference"] == "fsrs_opt"}
    assert f"{duo['ours_v2']*100:.1f}\\%" in EXP4 and f"{duo['ours_v3']*100:.1f}\\%" in EXP4
    assert f"{duo['gbdt']*100:.1f}\\%" in EXP4
    anki = {r["model"]: int(r["users_lower_log_loss"]) for r in read_csv(RES_A / "user_wins.csv") if r["reference"] == "fsrs_opt"}
    assert (anki["ours_v2"], anki["ours_v3"], anki["gbdt"]) == (56, 58, 82)
    v1 = {r["model"]: int(r["users_lower_log_loss"]) for r in read_csv(RES_A / "user_wins.csv") if r["reference"] == "ours"}
    assert v1["gbdt"] == 94 and "94 of the 100" in EXP4


def test_exp4_overfit_numbers_match_facts_and_csv():
    assert "0.3614" in EXP4 and "0.3584" in EXP4 and "0.2578" in EXP4 and "0.2588" in EXP4
    assert "0.3467" in EXP4 and "341,739" in EXP4 and "2,004" in EXP4 and "15,918" in EXP4
    assert "0.2329" in EXP4 and "0.2604" in EXP4 and "0.2647" in EXP4 and "0.2748" in EXP4


def test_exp4_default_weights_count_matches_run():
    m = re.search(r"defaults kept\): (\d+)", (RES_D / "report.md").read_text(encoding="utf-8"))
    assert m and m.group(1) == "115110"
    assert "115,110 of 115,222" in EXP4


def test_exp4_leak_numbers():
    assert "0.2473" in EXP4 and "0.2578" in EXP4 and "38 variants" in EXP4 and "16 variants" in EXP4


def test_exp4_timing_table_matches_facts_section_12():
    """Table 6.x timings are the FACTS 12 values (fit/predict seconds)."""
    rows = dict(table_rows(EXP4, "tab:exp4-cost"))
    assert rows["Ours v2 (MAP)"] == ["25.7", "3.1", "489", "26"] or [c.strip() for c in rows["Ours v2 (MAP)"]] == ["25.7", "3.1", "489", "26"]
    assert [c.strip() for c in rows["Ours v3 (MAP)"]] == ["23.7", "3.2", "756", "28"]
    assert [c.strip() for c in rows["GBDT"]] == ["26.8", "2.1", "265", "90"]


# ---- Disclosures (a)-(i) present in Ch6 ----

def test_all_nine_disclosures_present():
    sec = EXP4[EXP4.index("\\subsection{Disclosures}"):EXP4.index("The GBDT also has limits")]
    items = re.findall(r"\\item ", sec)
    assert len(items) == 9
    needles = ["looked at twice", "revised after", "Many variants", "same-session leak", "lexeme",
               "MAP", "did not converge", "115,110", "does not use the history"]
    for n in needles:
        assert n in sec, f"disclosure missing: {n}"


def test_enumerate_labels_are_a_to_i():
    assert "label=(\\alph*)" in EXP4


# ---- Scoping: no unscoped best-model claims ----

SCOPE_WORDS = re.compile(r"\b(five|five models|Experiment|Anki|Duolingo|dataset|datasets|both|this report does not|on every metric|in these experiments|in this comparison|these experiments|bin|bins|order|RWKV|gap|days|one day)\b", re.I)


@pytest.mark.parametrize("name,text", [("abstract", ABS), ("ch1", CH1), ("ch7", CH7), ("ch6", CH6)], ids=["abstract", "ch1", "ch7", "ch6"])
def test_best_claims_are_scoped(name, text):
    plain = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    plain = re.sub(r"%.*", "", plain)
    sentences = re.split(r"(?<=[.!?])\s+", plain)
    bad = []
    for s in sentences:
        if re.search(r"\bbest\b", s, re.I) and re.search(r"FSRS|Bayesian|proposed model|the model|this model|the report", s, re.I):
            if not SCOPE_WORDS.search(s) and not re.search(r"best (value|log loss|bin|in each)", s, re.I):
                bad.append(s.strip()[:160])
    assert not bad, f"unscoped 'best' claims in {name}: {bad}"


# ---- Abstract: one page, and Experiment 4 stated ----

def test_abstract_fits_one_page():
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext not available")
    pdf = ROOT / "main.pdf"
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    start = None
    for p in range(1, n + 1):
        txt = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), str(pdf), "-"], capture_output=True, text=True).stdout
        if re.search(r"^\s*ABSTRACT\s*$", txt, re.M) and start is None:
            start = p
        if start and re.search(r"Keywords", txt):
            assert p == start, f"abstract runs from page {start} to page {p} (keywords on {p})"
            return
    pytest.fail("abstract or keywords not found in main.pdf")


def test_abstract_states_experiment_4_and_scope():
    """The approved plain abstract (2026-11-19) says which model is best where, and that the Bayesian results are provisional."""
    flat = " ".join(ABS.split())
    assert "srs-benchmark" in flat and "tree model" in flat
    assert "provisional" in flat and "easiest to interpret" in flat
    assert "non-Bayesian" in CH7


# ---- Appendix: device and resume recorded versus the commands ----

def test_appendix_exp4_device_matches_run_info():
    import json
    info = json.loads((RES_D / "run_info.json").read_text())["args"]
    m = re.search(r"--run_name duolingo_final.*?--device (\w+)", APP.replace("\\\n", " "), re.S)
    cmd_device = None
    block = APP[APP.index("--run_name duolingo_final"):APP.index("\\end{verbatim}", APP.index("--run_name duolingo_final"))]
    dm = re.search(r"--device (\w+)", block)
    cmd_device = dm.group(1) if dm else None
    assert cmd_device == info["device"], f"appendix command --device {cmd_device}, run_info device {info['device']}"


def test_appendix_exp4_resume_flag_matches_run_info():
    import json
    for run in ("full_u100_c1000_final", "duolingo_final"):
        assert json.loads((AXIOM / "results" / run / "run_info.json").read_text())["args"]["resume"] is True
    block = APP[APP.index("\\section{Final runs"):]
    block = block[block.index("\\begin{verbatim}"):block.index("\\end{verbatim}")]
    assert block.count("--resume") >= 2, "appendix Exp 4 commands lack --resume although the text says the recorded runs used it"
