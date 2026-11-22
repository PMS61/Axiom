"""Phase 10 Task 10.1: Experiment 6 gap analysis (validation users only).

Checks the new figure file, the copied CSV values against FACTS section 15, and that FACTS section 15
is a verbatim copy of the paper FACTS lines. Run:
    cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest -q tests/test_phase10_gap.py
"""
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "figures" / "data"
FACTS_PATH = ROOT / "docs" / "FACTS.md"
PAPER_FACTS = Path("/home/amal/fyp/Axiom/paper/FACTS.md")
PAPER_CSV = Path("/home/amal/fyp/Axiom/paper/data/srsb_gap.csv")

FACTS = FACTS_PATH.read_text(encoding="utf-8")
SEC15 = FACTS[FACTS.index("## 15. Experiment 6 gap analysis"):]
GAP = pd.read_csv(DATA / "srsb_gap.csv", dtype=str)
BASE, TOP200, SIB, ONLINE, RWKV = (
    "Base (the 78 features of model A)", "+ top-200 keyed statistics",
    "+ sibling and clock statistics (410 columns)", "+ online layer", "RWKV-Instant")


def row(name):
    return GAP.loc[GAP["model"] == name].iloc[0]


def test_figure_pdf_exists_and_is_pdf():
    path = DATA / "fig_exp6_gap.pdf"
    assert path.is_file(), "fig_exp6_gap.pdf missing; run scripts/make_figures.py"
    data = path.read_bytes()
    assert len(data) > 5000 and data[:5] == b"%PDF-"


def test_figure_csvs_copied():
    assert (DATA / "srsb_gap.csv").is_file()
    assert (DATA / "srsb_ablation.csv").is_file()


@pytest.mark.skipif(not PAPER_CSV.is_file(), reason="paper checkout not present")
def test_csv_identical_to_paper_copy():
    assert (DATA / "srsb_gap.csv").read_bytes() == PAPER_CSV.read_bytes()


# ---- values: CSV equals the FACTS section 15 numbers (87 users unless stated) ----

@pytest.mark.parametrize("name, ll87, ll100", [
    (BASE, "0.2504", "0.3119"), (TOP200, "0.2437", "0.3064"),
    (SIB, "0.2420", "0.3045"), (ONLINE, "0.2410", "0.3035"), (RWKV, "0.2334", None)])
def test_87_user_log_loss_matches_facts(name, ll87, ll100):
    assert f"{float(row(name)['LogLoss_weighted_87users']):.4f}" == ll87
    assert re.search(rf"{re.escape(name)}(?: \(100 users\))?[^\n]*?weighted log loss {ll87}", SEC15), name
    if ll100 is not None:
        assert f"{float(row(name)['LogLoss_weighted_100users']):.4f}" == ll100


@pytest.mark.parametrize("name, diff", [(TOP200, "-0.0056"), (SIB, "-0.0074"), (ONLINE, "-0.0084")])
def test_100_user_minus_base_matches_facts(name, diff):
    assert f"{float(row(name)['minus_base_diff']):.4f}" == diff
    assert f"minus base {diff}" in SEC15


@pytest.mark.parametrize("name, diff", [(BASE, "-0.0169"), (TOP200, "-0.0102"),
                                        (SIB, "-0.0086"), (ONLINE, "-0.0075")])
def test_rwkv_minus_ours_matches_facts(name, diff):
    assert f"{float(row(name)['rwkv_minus_ours_diff']):.4f}" == diff
    assert f"RWKV-Instant minus ours {diff}" in SEC15


def test_gap_closed_share_is_55_percent():
    closed = 1 - 0.00754 / 0.01694
    assert f"{closed:.4f}" == "0.5549"
    assert "Share of the RWKV-Instant gap closed by the keyed statistics and the online layer, 87 users: 0.5549" in SEC15


def test_keyed_only_numbers_in_section_15():
    # keyed statistics alone: 0.0169 -> 0.0086 (the 55% note in the brief)
    assert "keyed statistics alone 0.0169 -> 0.0086" in SEC15


# ---- section 15 is a verbatim copy of the paper FACTS srsb_gap block ----

def _paper_block(name):
    paper = PAPER_FACTS.read_text(encoding="utf-8")
    m = re.search(rf"<!-- facts:{name}:start -->(.*?)<!-- facts:{name}:end -->", paper, re.S)
    assert m, name
    return [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]


@pytest.mark.skipif(not PAPER_FACTS.is_file(), reason="paper checkout not present")
def test_section_15_blocks_copied_verbatim_as_contiguous_runs():
    """Each paper block (srsb_test, then srsb_gap) appears in §15 as one contiguous run of identical non-empty lines."""
    got = [ln.strip() for ln in SEC15.splitlines() if ln.strip()]
    for name in ("srsb_test", "srsb_gap"):
        want = _paper_block(name)
        assert want[0] in got, name
        i = got.index(want[0])
        assert got[i: i + len(want)] == want, name


# ---- Task 10.2: chapter 5 and chapter 6 tables and text match the CSVs and FACTS section 15 ----

CH6 = (ROOT / "chapters" / "ch6_metrics.tex").read_text(encoding="utf-8")
CH5 = (ROOT / "chapters" / "ch5_algorithms.tex").read_text(encoding="utf-8")
ABL = pd.read_csv(DATA / "srsb_ablation.csv", dtype=str)


def table_block(label):
    m = re.search(r"\\begin\{table\}((?!\\end\{table\}).)*?\\label\{" + re.escape(label)
                  + r"\}((?!\\end\{table\}).)*\\end\{table\}", CH6, flags=re.S)
    assert m, label
    return m.group(0)


def test_ablation_table_matches_csv_and_facts():
    block = table_block("tab:exp6-ablation")
    assert len(ABL) == 8
    for _, r in ABL.iterrows():
        cells = f"${r['diff']}$ & $[{r['lo']}, {r['hi']}]$ & {int(r['ablated_better_users'])} of 34"
        assert cells in block, (r["ablation"], cells)
        assert f"diff {r['diff']}, 99% CI [{r['lo']}, {r['hi']}]" in SEC15, r["ablation"]
    assert "0.2189" in block


def test_ablation_facts_lines_present():
    # the eight FACTS lines (ablation names as they appear in the paper FACTS)
    for diff, lo, hi in [("+0.0150", "+0.0088", "+0.0248"), ("+0.0084", "+0.0044", "+0.0133"),
                         ("+0.0056", "+0.0024", "+0.0100"), ("+0.0040", "+0.0018", "+0.0070"),
                         ("+0.0038", "+0.0013", "+0.0073"), ("+0.0038", "+0.0018", "+0.0064"),
                         ("+0.0008", "+0.0004", "+0.0013"), ("+0.0000", "+0.0000", "+0.0000")]:
        assert f"diff {diff}, 99% CI [{lo}, {hi}]" in SEC15, (diff, lo, hi)


def test_gap_table_matches_csv_and_facts():
    block = table_block("tab:exp6-gap")
    for name, ll100, ll87 in [(BASE, "0.3119", "0.2504"), (TOP200, "0.3064", "0.2437"),
                              (SIB, "0.3045", "0.2420"), (ONLINE, "0.3035", "0.2410")]:
        r = row(name)
        assert f"{float(r['LogLoss_weighted_100users']):.4f}" == ll100
        assert f"{float(r['LogLoss_weighted_87users']):.4f}" == ll87
        assert ll100 in block and ll87 in block, name
        if name != BASE:
            d, lo, hi = r["minus_base_diff"], r["minus_base_lo"], r["minus_base_hi"]
            assert f"${d}\\,[{lo},\\,{hi}]$" in block, name
            assert f"minus base {d}, 99% CI [{lo}, {hi}]" in SEC15, name
    assert "0.2334" in block


def test_gap_rwkv_column_matches_csv_and_facts():
    block = table_block("tab:exp6-gap")
    for name in (BASE, TOP200, SIB, ONLINE):
        r = row(name)
        d, lo, hi = r["rwkv_minus_ours_diff"], r["rwkv_minus_ours_lo"], r["rwkv_minus_ours_hi"]
        assert f"${d}\\,[{lo},\\,{hi}]$" in block, name
        assert f"RWKV-Instant minus ours {d}, 99% CI [{lo}, {hi}]" in SEC15, name


def test_small_model_and_share_numbers_in_facts():
    for s in ("weighted log loss 0.3102 against its own base 0.3145", "with the online layer 0.3086",
              "0.5549 (55%", "keyed statistics alone 0.0169 -> 0.0086"):
        assert s in FACTS, s
    assert "0.3102" in CH6 and "0.3145" in CH6 and "0.3086" in CH6


def test_ch5_keyed_subsection_counts_and_equation():
    assert "\\subsection{Keyed Recall Statistics}" in CH5
    assert "\\label{eq:keyed-ewm}" in CH5
    for s in ("1,036", "210", "410 columns", "top 200"):
        assert s in CH5, s


def test_summary_item_numbers():
    body = CH6.split("\\section{Summary of Findings}", 1)[1]
    assert "from 0.0169 to 0.0075" in body and "alone close it to 0.0086" in body
