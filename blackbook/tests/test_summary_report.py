"""Task 6.3 checks: docs/report/summary_report.tex (standalone summary) against the result files.

Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests/test_summary_report.py -q
"""
import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
AXIOM = ROOT.parent
REPORT_DIR = AXIOM / "docs" / "report"
TEX = (REPORT_DIR / "summary_report.tex").read_text(encoding="utf-8")
RES_A = AXIOM / "results" / "full_u100_c1000_final"
RES_D = AXIOM / "results" / "duolingo_final"
TITLEPAGE = (ROOT / "config.tex").read_text(encoding="utf-8")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def overall(path):
    return {r["model"]: r for r in read_csv(path) if r["scope"] == "overall"}


def table_rows(label):
    """Rows of the tabular after \\label{label}: dict name -> list of raw cell strings."""
    i = TEX.index(f"\\label{{{label}}}")
    body = TEX[i:TEX.index("\\end{tabular}", i)]
    rows = {}
    for line in body.split("\n"):
        if "&" in line and "\\\\" in line and "toprule" not in line and "Model" not in line.split("&")[0]:
            cells = [c.strip() for c in line.replace("\\\\", "").split("&")]
            rows[cells[0]] = cells[1:]
    return rows


def value(cell):
    bold = "\\textbf" in cell
    s = re.sub(r"\\textbf\{|\}|\$|\\|[{}]", "", cell)
    s = s.replace("−", "-").replace("+", "").strip()
    return bold, float(s)


ANKI = {"HLR": "hlr", "FSRS-6 (default)": "fsrs_default", "FSRS-6 (optimised)": "fsrs_opt",
        "v1 (Bayesian MCMC)": "ours", "GBDT": "gbdt"}
DUO = {"HLR": "hlr", "FSRS-6 (default)": "fsrs_default", "FSRS-6 (optimised)": "fsrs_opt",
       "v1 (Bayesian MCMC)": "ours_gpu", "GBDT": "gbdt"}
COLS = ["log_loss", "brier", "auc", "ece", "rmse_bins", "mean_bias"]


@pytest.mark.parametrize("label,names,path", [("tab:anki", ANKI, RES_A / "metrics.csv"),
                                              ("tab:duo", DUO, RES_D / "metrics.csv")])
def test_table_values_match_csv(label, names, path):
    data = overall(path)
    rows = table_rows(label)
    assert set(rows) == set(names), sorted(rows)
    for name, model in names.items():
        for cell, col in zip(rows[name], COLS):
            _, got = value(cell)
            want = float(data[model][col])
            tol = 5e-4
            assert got == pytest.approx(want, abs=tol), f"{label} {name} {col}: {got} vs {want}"


@pytest.mark.parametrize("label,names,path", [("tab:anki", ANKI, RES_A / "metrics.csv"),
                                              ("tab:duo", DUO, RES_D / "metrics.csv")])
def test_bold_marks_only_the_best_per_column(label, names, path):
    data = overall(path)
    rows = table_rows(label)
    for j, col in enumerate(COLS):
        raw = {n: float(data[m][col]) for n, m in names.items()}
        if col == "mean_bias":
            best = min(raw, key=lambda n: abs(raw[n]))
        elif col == "auc":
            best = max(raw, key=raw.get)
        else:
            best = min(raw, key=raw.get)
        bolded = {n for n in names if value(rows[n][j])[0]}
        assert bolded == {best}, f"{label} {col}: bold {bolded}, best {best}"


def test_arrows_in_headers():
    for label in ("tab:anki", "tab:duo"):
        i = TEX.index(f"\\label{{{label}}}")
        header = TEX[i:TEX.index("\\midrule", i)]
        for head, arrow in (("Log loss", "\\downarrow"), ("Brier", "\\downarrow"), ("AUC", "\\uparrow"),
                            ("ECE", "\\downarrow"), ("RMSE", "\\downarrow"), ("Mean bias", "\\to 0")):
            assert re.search(re.escape(head) + r"[^&]*" + re.escape(arrow), header), f"{label}: {head} lacks {arrow}"


def test_paired_table_matches_csv_and_asterisks():
    rows = table_rows("tab:paired")
    A = {r["model"]: r for r in read_csv(RES_A / "paired.csv") if r["reference"] == "fsrs_opt" and r["metric"] == "log_loss"}
    D = {r["model"]: r for r in read_csv(RES_D / "paired.csv") if r["reference"] == "fsrs_opt" and r["metric"] == "log_loss"}
    mapping = {"HLR": ("hlr", "hlr"), "FSRS-6 (default)": ("fsrs_default", "fsrs_default"),
               "v1 (Bayesian MCMC)": ("ours", "ours_gpu"), "GBDT": ("gbdt", "gbdt")}
    for name, (ka, kd) in mapping.items():
        for cell, rec in ((rows[name][0], A[ka]), (rows[name][1], D[kd])):
            nums = [float(x) for x in re.findall(r"[+\-−]\d+\.\d+", cell.replace("−", "-"))]
            assert len(nums) == 3, cell
            for v, c in zip(nums, ("diff", "lo", "hi")):
                assert v == pytest.approx(float(rec[c]), abs=5e-4), f"{name}: {cell} vs {rec[c]}"
            star = "^{*}" in cell
            excl = float(rec["lo"]) > 0 or float(rec["hi"]) < 0
            assert star == excl, f"{name} asterisk {star}, CI excludes zero {excl}"
    gb = rows["GBDT minus v1"][0]
    nums = [float(x) for x in re.findall(r"[+\-−]\d+\.\d+", gb.replace("−", "-"))]
    assert nums == pytest.approx([-0.064, -0.078, -0.052], abs=5e-4)
    assert "^{*}" in gb


def test_user_win_numbers_match_files():
    anki = {r["model"]: int(r["users_lower_log_loss"]) for r in read_csv(RES_A / "user_wins.csv") if r["reference"] == "fsrs_opt"}
    v1 = {r["model"]: int(r["users_lower_log_loss"]) for r in read_csv(RES_A / "user_wins.csv") if r["reference"] == "ours"}
    duo = {r["model"]: float(r["share"]) for r in read_csv(RES_D / "user_wins.csv") if r["reference"] == "fsrs_opt"}
    assert anki["gbdt"] == 82 and "82 of the 100 Anki users" in TEX
    assert f"{duo['gbdt'] * 100:.1f}\\%" in TEX and "41,223" in TEX
    assert v1["gbdt"] == 94 and "94 of the 100 Anki users" in TEX


def test_prose_numbers_match_csv():
    a, d = overall(RES_A / "metrics.csv"), overall(RES_D / "metrics.csv")
    for s in ("0.358", "0.379", "0.422"):
        assert s in TEX
    assert f"{float(a['gbdt']['log_loss']):.3f}" == "0.358"
    assert f"{float(d['gbdt']['log_loss']):.3f}" == "0.259"
    assert f"{float(d['ours_gpu']['log_loss']):.3f}" == "0.268" and "0.268" in TEX
    assert f"{float(d['fsrs_opt']['log_loss']):.3f}" == "0.300" and "0.300" in TEX


def test_overfit_and_data_numbers_match_facts():
    for s in ("0.3614", "0.3584", "0.2578", "0.2588", "0.3467", "341,739", "2,004", "15,918",
              "0.2329", "0.2647", "0.2748", "0.363", "0.377", "0.2473", "115,110 of 115,222",
              "99,074", "768,658", "606,364", "162,294", "6,468,512", "6,385,714",
              "115,222", "5,861,629", "12,854,226", "95,400", "1,189,355", "0.831", "0.920"):
        assert s in TEX, f"missing {s}"


def test_disclosures_present():
    for needle in ("same-session leak", "looked at twice", "did not converge", "115,110",
                   "Lexeme pooling", "Scope."):
        assert needle in TEX, f"disclosure missing: {needle}"
    assert "0.2473" in TEX and "0.2578" in TEX


def test_no_student_names_or_roll_numbers():
    names = re.findall(r"\\newcommand\{\\Student[A-D](?:Name|Roll)\}\{([^}]+)\}", TITLEPAGE)
    assert len(names) == 8
    for n in names:
        assert n not in TEX, f"student name or roll number {n} appears in the summary"
    assert not re.search(r"\b2310\d{5}\b", TEX), "roll-number-like digits in the summary"


def test_no_v2_v3_or_laglogit_in_body():
    body = TEX[TEX.index("\\begin{document}"):]
    body = re.sub(r"\\footnote\{[^}]*\}", "", body)
    for word in ("v2", "v3", "LagLogit", "ours_v2", "ours_v3"):
        assert word not in body, f"{word} appears outside the footnote"


def test_tex_has_one_figure_from_the_script():
    assert TEX.count("\\includegraphics") == 1 and "summary_log_loss.pdf" in TEX
    assert (REPORT_DIR / "summary_log_loss.pdf").exists()


def test_pdf_is_four_to_six_pages():
    pdf = REPORT_DIR / "Summary_Report.pdf"
    if not shutil.which("pdfinfo"):
        pytest.skip("pdfinfo not available")
    assert pdf.exists()
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", out).group(1))
    assert 4 <= pages <= 6, pages


def test_no_build_aux_left_in_report_dir():
    leftovers = [p.name for p in REPORT_DIR.iterdir() if p.suffix in (".aux", ".log", ".out", ".fls", ".fdb_latexmk", ".synctex.gz")]
    assert not leftovers, leftovers
