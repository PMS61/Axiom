"""Tests for paper/scripts/make_tables.py: run it on paper/data and check cells against the CSVs.

The tables are written to a temporary folder, so the committed paper/tables/ is not touched.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "paper" / "data"
sys.path.insert(0, str(REPO / "paper" / "scripts"))

import make_tables  # noqa: E402


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    out = tmp_path_factory.mktemp("tables")
    make_tables.write_all(DATA, out)
    return {name: (out / name).read_text()
            for name in ("overall.tex", "paired.tex", "seeds.tex", "srsb.tex", "srsb_gap.tex")}


def _cells(text, label):
    """Cells of the table row whose first cell starts with label. Bold markup is removed."""
    line = next(ln for ln in text.splitlines() if ln.startswith(label + " &"))
    body = line.split("\\\\")[0]
    cells = [c.strip() for c in body.split("&")]
    return [re.sub(r"^\\textbf\{(.*)\}$", r"\1", c) for c in cells]


def _csv_value(name, model, column):
    df = pd.read_csv(DATA / name).set_index("model")
    return float(df.loc[model, column])


def test_overall_cells_match_csv(tables):
    # Const. global, Anki log loss: round to 3 dp.
    cells = _cells(tables["overall.tex"], "Const. global (floor)")
    assert cells[1] == f"{round(_csv_value('anki_overall.csv', 'const_global', 'log_loss'), 3):.3f}"
    # FSRS-6 opt., Duolingo ECE.
    cells = _cells(tables["overall.tex"], "FSRS-6 opt.")
    assert cells[8] == f"{round(_csv_value('duolingo_overall.csv', 'fsrs_opt', 'ece'), 3):.3f}"
    # GBDT, Duolingo log loss: the best non-constant value, so it is bold.
    cells = _cells(tables["overall.tex"], "GBDT")
    assert cells[5] == f"{round(_csv_value('duolingo_overall.csv', 'gbdt', 'log_loss'), 3):.3f}"
    assert "\\textbf{" + cells[5] + "}" in tables["overall.tex"]


def test_paired_cell_matches_csv(tables):
    # GBDT minus FSRS-6 opt. on Anki, log loss: the point estimate in the first diff column.
    cells = _cells(tables["paired.tex"], "GBDT")
    pt = pd.read_csv(DATA / "anki_paired.csv")
    row = pt[(pt["model"] == "gbdt") & (pt["reference"] == "fsrs_opt") & (pt["metric"] == "log_loss")].iloc[0]
    diff = round(float(row["diff"]), 3)
    assert diff < 0
    assert cells[1].startswith(f"$-$" + f"{abs(diff):.3f} [")


def test_duolingo_paired_cells_use_4_decimals(tables):
    # v1 vs smoothed constant on Duolingo: CI is [-0.0045, -0.0035], not a degenerate [-0.004, -0.004].
    cells = _cells(tables["paired.tex"], "v1 (MCMC)")
    assert cells[5] == "$-$0.0040 [$-$0.0045, $-$0.0035]"


def test_seed_cell_matches_csv(tables):
    # FSRS-6 opt., seed 1 log loss.
    cells = _cells(tables["seeds.tex"], "FSRS-6 opt.")
    assert cells[2] == f"{round(_csv_value('anki_seeds.csv', 'fsrs_opt', 'log_loss_seed1'), 3):.3f}"


def test_srsb_cells_match_csv(tables):
    # RWKV-Instant unweighted log loss (4 dp), and the size-weighted GBDT - GRU diff with its 99% CI.
    cells = _cells(tables["srsb.tex"], "RWKV-Instant")
    assert cells[1] == f"{round(_csv_value('srsb.csv', 'RWKV-Instant', 'LogLoss_unweighted'), 4):.4f}"
    cells = _cells(tables["srsb.tex"], "GRU")
    pdiff = pd.read_csv(DATA / "srsb_paired.csv").set_index("comparison").loc["GBDT - GRU"]
    assert float(pdiff["diff_logloss"]) < 0
    assert cells[4] == "$-$0.0123 [$-$0.0174, $-$0.0067]"


def test_srsb_prereg_rows_match_test_csv(tables):
    # Pre-registered test rows: unweighted LL, weighted LL, AUC unweighted from srsb_test.csv; dash last.
    cells = _cells(tables["srsb.tex"], "+ online layer (ours, pre-registered)")
    assert cells[1:4] == ["0.3049", "0.2999", "0.8013"]
    assert cells[4] == "--"
    cells = _cells(tables["srsb.tex"], "Benchmark-tuned GBDT (ours, pre-registered)")
    assert cells[1:4] == ["0.3088", "0.3051", "0.7996"]
    srsb = tables["srsb.tex"]
    assert "\\midrule" in srsb[srsb.index("Benchmark-tuned GBDT (ours, pre-registered)"):srsb.index("GBDT (ours, pooled)")]
    # the published rows are still there
    assert _cells(tables["srsb.tex"], "Paper GBDT (ours, pooled)")[1] == "0.3211"


def test_srsb_gap_table_cells_match_csv(tables):
    text = tables["srsb_gap.tex"]
    # table* (full width): the single-column version overflowed the EDM column by about 30pt
    assert "\\begin{table*}[t]" in text and "\\end{table*}" in text
    assert "\\label{tab:srsb_gap}" in text and "validation users 8001--8100 only" in text
    # Each model is two rows: the value row, then its 99% CI row directly underneath.
    lines = text.splitlines()

    def rows(label):
        i = next(k for k, ln in enumerate(lines) if ln.startswith(label + " &"))
        return lines[i], lines[i + 1]

    base, base_ci = rows("Base")
    assert base == "Base & 0.3119 & -- & 0.2504 & $-$0.0169 \\\\"
    assert "$-$0.0219," in base_ci and "$-$0.0125]" in base_ci
    top, top_ci = rows("+ top-200")
    assert top == "+ top-200 & 0.3064 & $-$0.0056 & 0.2437 & $-$0.0102 \\\\"
    assert "$-$0.0083," in top_ci and "$-$0.0038]" in top_ci and "$-$0.0129," in top_ci
    onl, onl_ci = rows("+ online")
    assert onl == "+ online & 0.3035 & $-$0.0084 & 0.2410 & $-$0.0075 \\\\"
    assert "$-$0.0113," in onl_ci and "$-$0.0063]" in onl_ci and "$-$0.0091," in onl_ci and "$-$0.0061]" in onl_ci
    rwkv, _ = rows("RWKV-Instant")
    assert rwkv == "RWKV-Instant & -- & -- & 0.2334 & -- \\\\"
