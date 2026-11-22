"""Experiment 4 content (Task 6.1): figures, Ch4 and Ch5 sections, bib keys, checked against
FACTS section 12, the result files and the real code.

Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests/test_exp4_content.py -q
Code is read with ast/regex only (no model is imported or run).
"""
import ast
import csv
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
AXIOM = ROOT.parent
CH4 = (ROOT / "chapters" / "ch5_algorithms.tex").read_text(encoding="utf-8")
CH5 = (ROOT / "chapters" / "ch7_axiom.tex").read_text(encoding="utf-8")
BIB = (ROOT / "references.bib").read_text(encoding="utf-8")
FACTS = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
MAKE_FIG = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")
SOURCES = (ROOT / "figures" / "data" / "SOURCES.md").read_text(encoding="utf-8")
MODELS = AXIOM / "fsrs_benchmark" / "models"
RES_A = AXIOM / "results" / "full_u100_c1000_final"
RES_D = AXIOM / "results" / "duolingo_final"


def section_text(tex, start, end):
    """Text from the line containing `start` up to the line containing `end` (exclusive)."""
    i = tex.index(start)
    j = tex.index(end, i)
    return tex[i:j]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def overall(path, model):
    rows = [r for r in read_csv(path) if r["scope"] == "overall" and r["model"] == model]
    assert len(rows) == 1, f"{model} overall row missing in {path}"
    return float(rows[0]["log_loss"])


def paired(path, model):
    rows = [r for r in read_csv(path) if r["reference"] == "fsrs_opt"
            and r["metric"] == "log_loss" and r["model"] == model]
    assert len(rows) == 1, f"{model} paired row missing in {path}"
    r = rows[0]
    return float(r["diff"]), float(r["lo"]), float(r["hi"])


# ---------- figures: values come from the result files and match FACTS 12 ----------

FACTS_OVERALL = {  # FACTS 12, overall test log loss (3 dp)
    ("A", "fsrs_opt"): 0.379, ("A", "ours_v2"): 0.379, ("A", "ours_v3"): 0.378, ("A", "gbdt"): 0.358,
    ("D", "fsrs_opt"): 0.300, ("D", "ours_v2"): 0.289, ("D", "ours_v3"): 0.283, ("D", "gbdt"): 0.259,
    ("D", "ours_gpu"): 0.268, ("D", "laglogit"): 0.291,
}


@pytest.mark.parametrize("key,value", list(FACTS_OVERALL.items()))
def test_exp4_overall_log_loss_matches_facts(key, value):
    ds, model = key
    path = RES_A if ds == "A" else RES_D
    got = overall(path / "metrics.csv", model)
    assert round(got, 3) == pytest.approx(value, abs=1e-9), f"{ds} {model}: csv {got:.5f} vs FACTS {value}"


FACTS_PAIRED = {  # FACTS 12 paired bootstrap, model minus FSRS-6 opt, 3 dp
    ("A", "ours_v2"): (-0.000, -0.003, 0.003), ("A", "ours_v3"): (-0.001, -0.004, 0.002),
    ("A", "gbdt"): (-0.021, -0.028, -0.014),
    ("D", "ours_v2"): (-0.011, -0.012, -0.010), ("D", "ours_v3"): (-0.017, -0.018, -0.016),
    ("D", "gbdt"): (-0.041, -0.042, -0.041),
}


@pytest.mark.parametrize("key,value", list(FACTS_PAIRED.items()))
def test_exp4_paired_ci_matches_facts(key, value):
    ds, model = key
    path = RES_A if ds == "A" else RES_D
    got = paired(path / "paired.csv", model)
    for g, v in zip(got, value):
        assert round(g, 3) == pytest.approx(v, abs=1e-9), f"{ds} {model}: csv {got} vs FACTS {value}"


def test_exp4_anki_gbdt_minus_v1_matches_facts():
    # FACTS 12: Anki GBDT - v1 = -0.064 [-0.078, -0.052]; the v1 row is "ours" in paired.csv
    rows = [r for r in read_csv(RES_A / "paired.csv") if r["reference"] == "ours"
            and r["metric"] == "log_loss" and r["model"] == "gbdt"]
    assert len(rows) == 1
    got = [float(rows[0][c]) for c in ("diff", "lo", "hi")]
    for g, v in zip(got, (-0.064, -0.078, -0.052)):
        assert round(g, 3) == pytest.approx(v, abs=1e-9)


def test_fig_overfit_constants_match_facts():
    """make_figures.py hard-codes the overfit checks; each value must appear in FACTS 12."""
    m = re.search(r'OVERFIT_VAL_TEST = \{"Anki": \((\S+), (\S+)\), "Duolingo": \((\S+), (\S+)\)\}', MAKE_FIG)
    assert m, "OVERFIT_VAL_TEST not found"
    for v in m.groups():
        assert v in FACTS, f"{v} not in FACTS 12"
    m = re.search(r"OVERFIT_TRAIN_TEST = \((\S+), (\S+)\)", MAKE_FIG)
    assert m and all(v in FACTS for v in m.groups())
    block = re.search(r"OVERFIT_UNSEEN = \[(.*?)\]\n", MAKE_FIG, re.S).group(1)
    pairs = re.findall(r'\("([^"]+)", (\d\.\d+),', block)
    assert len(pairs) == 4, pairs
    for name, val in pairs:
        assert val in FACTS, f"{name} {val} not in FACTS 12"
    assert "2,004 users" in FACTS and "15,918" in FACTS  # caption of fig_exp4_overfit


def test_fig_exp4_overall_counts_match_result_files():
    """Scored-event counts in the panel titles equal the metrics.csv `n` column."""
    n_a = {r["n"] for r in read_csv(RES_A / "metrics.csv") if r["scope"] == "overall"}
    n_d = {r["n"] for r in read_csv(RES_D / "metrics.csv") if r["scope"] == "overall"}
    assert n_a == {"95400"} and "95,400" in MAKE_FIG
    assert n_d == {"1189355"} and "1,189,355" in MAKE_FIG


def test_fig_exp4_sources_rows_present_and_inputs_exist():
    for fig in ("fig_exp4_overall_bars.pdf", "fig_exp4_paired_forest.pdf", "fig_exp4_overfit.pdf"):
        assert fig in SOURCES, f"{fig} missing from SOURCES.md"
    assert "results/full_u100_c1000_final/metrics.csv" in SOURCES
    assert "results/duolingo_final/paired.csv" in SOURCES
    for p in (RES_A / "metrics.csv", RES_A / "paired.csv", RES_D / "metrics.csv", RES_D / "paired.csv"):
        assert p.exists(), p


@pytest.mark.parametrize("pdf", ["fig_exp4_overall_bars.pdf", "fig_exp4_paired_forest.pdf", "fig_exp4_overfit.pdf"])
def test_fig_exp4_pdf_exists(pdf):
    p = ROOT / "figures" / "data" / pdf
    assert p.exists() and p.stat().st_size > 5000, p


# ---------- Ch4 section: content against FACTS 12 and the code ----------

CH4_SEC = section_text(CH4, "\\section{Improved Models", "\\section{Summary}")


def test_ch4_section_present():
    assert "\\label{sec:method-improved}" in CH4
    for sub in ("Model v2", "Model v3", "GBDT:"):
        assert sub in CH4_SEC, f"Ch4 section lacks '{sub}'"


def _effects_code():
    tree = ast.parse((MODELS / "ours_v2.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "EFFECTS_ALL" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("EFFECTS_ALL not found")


def test_ch4_v2_effect_count_is_six():
    """FACTS 12 and ours_v2.EFFECTS_ALL: six user effects (s0, growth, decay, fail, bias, d0)."""
    effects = _effects_code()
    assert len(effects) == 6, effects
    m = re.search(r"has a vector of (\w+) random effects", CH4_SEC)
    assert m, "effect count sentence not found in Ch4"
    assert m.group(1) == "six", f"Ch4 says '{m.group(1)}' user effects; code has {len(effects)}"


def test_ch4_v2_effect_list_includes_initial_difficulty():
    assert "initial difficulty" in CH4_SEC, "Ch4 effect list omits d0 (initial difficulty)"


def test_ch4_v2_weight_count_matches_code():
    src = (MODELS / "ours_v2.py").read_text(encoding="utf-8")
    assert "torch.zeros(21" in src
    assert re.search(r"\$?21\$? global weights", CH4_SEC), "Ch4 does not state 21 global weights"


def test_ch4_v3_and_gbdt_frozen_values_match_code():
    """Numbers in Ch4 (penalty weight, card scale, epochs, leaves, rate, smoothing) match FROZEN_KWARGS."""
    def frozen(path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "FROZEN_KWARGS" for t in node.targets):
                out = {}
                for kw in node.value.keywords:
                    try:
                        out[kw.arg] = ast.literal_eval(kw.value)
                    except ValueError:
                        out[kw.arg] = None  # non-literal (gbdt groups)
                return out
        raise AssertionError(f"FROZEN_KWARGS missing in {path}")
    v3 = frozen(MODELS / "ours_v3.py")
    gb = frozen(MODELS / "gbdt.py")
    assert v3["tau_pen"] == 300.0 and "$300$" in CH4_SEC
    assert v3["card_tau"] == 0.2 and "$0.2$" in CH4_SEC
    assert v3["epochs"] == 20 and "$20$" in CH4_SEC
    assert gb["num_leaves"] == 15 and "$15$" in CH4_SEC
    assert gb["learning_rate"] == 0.02 and "$0.02$" in CH4_SEC
    assert gb["m_lex"] == 3.0 and "$3$" in CH4_SEC
    assert gb["train_rows"] == "nonfirst" and "all non-first reviews" in CH4_SEC


def test_ch4_gbdt_feature_table_covers_frozen_groups():
    """The frozen GBDT uses groups gap, dt, card, fsrs, user, lexeme (userprior excluded).
    The Ch4 table must describe every one of them; the raw dt_days input is in group 'dt'."""
    src = (MODELS / "gbdt.py").read_text(encoding="utf-8")
    assert 'GROUP_FEATURES = {' in src and '"dt": ["dt_days"]' in src
    table = section_text(CH4_SEC, "\\begin{table}", "\\end{table}")
    for word in ("Gap", "Card history", "FSRS-6 state", "Running user", "Lexeme"):
        assert word in table, f"feature group '{word}' missing from Ch4 table"
    assert "dt_days" in table or "raw elapsed" in table.lower(), \
        "Ch4 feature table omits the raw elapsed-days input (group 'dt', feature dt_days) used by the frozen GBDT"


def test_ch4_says_gbdt_is_final_and_best_numbers_stay_in_results():
    assert "GBDT alone is the final model" in CH4_SEC
    # the early-stopping value quoted in Ch4 must be the one in FACTS 12
    assert "975" in CH4_SEC and "975" in FACTS


# ---------- Ch5 section: real names and verbatim listings ----------

CH5_SEC = section_text(CH5, "\\section{Improved Models", "\\section{Metrics Module}")


@pytest.mark.parametrize("name", ["OursV2", "OursV3", "GBDT", "_card_kernel", "_user_kernel", "Aggregates"])
def test_ch5_named_symbols_exist_in_code(name):
    assert name in CH5_SEC.replace("\\_", "_"), f"{name} not named in Ch5 section"
    src = "".join((MODELS / f).read_text(encoding="utf-8") for f in ("ours_v2.py", "ours_v3.py", "gbdt.py"))
    assert re.search(rf"(class|def)\s+{name}\b", src), f"{name} not defined in the three modules"


@pytest.mark.parametrize("module", ["ours_v2.py", "ours_v3.py", "gbdt.py"])
def test_ch5_listing_matches_frozen_kwargs_in_code(module):
    src = (MODELS / module).read_text(encoding="utf-8")
    i = src.index("FROZEN_KWARGS = dict(")
    j = i + len("FROZEN_KWARGS = dict(")
    depth, k = 1, j
    while depth:
        depth += {"(": 1, ")": -1}.get(src[k], 0)
        k += 1
    code = re.sub(r"\s+", "", src[i:k])
    block = re.search(r"\\begin\{verbatim\}(.*?)\\end\{verbatim\}", CH5_SEC, re.S).group(1)
    block = re.sub(r"#[^\n]*", "", block)  # drop the comment lines
    assert code in re.sub(r"\s+", "", block), f"{module}: Ch5 listing differs from the code's FROZEN_KWARGS"


def test_ch5_v2_has_six_effects_or_no_count_claim():
    # Ch5 must not give a different effect count than the code (six)
    assert "five" not in CH5_SEC.lower()


def test_ch5_v3_flags_off_equals_v2_has_a_test():
    assert "def test_flags_off_matches_v2" in (AXIOM / "fsrs_benchmark" / "tests" / "test_ours_v3.py").read_text(encoding="utf-8")


# ---------- bib: the eight new keys exist, are cited in Ch4/Ch5, and no cite is dangling ----------

NEW_KEYS = ["ke2017lightgbm", "friedman2001greedy", "lindsey2014improving", "choffin2019das3h",
            "settles2018slam", "osika2018slam", "shu2024karl", "srsbenchmark"]


@pytest.mark.parametrize("key", NEW_KEYS)
def test_new_bib_key_exists_and_is_cited(key):
    assert re.search(rf"@\w+\{{{key},", BIB), f"{key} missing from references.bib"
    cited_in = [p for p in (ROOT / "chapters").glob("*.tex") if key in p.read_text(encoding="utf-8")]
    assert cited_in, f"{key} is not cited in any chapter"


def test_no_dangling_citations_in_ch4_ch5():
    bib_keys = set(re.findall(r"@\w+\{(\w+),", BIB))
    for tex in (CH4, CH5):
        for group in re.findall(r"\\cite\w*\{([^}]*)\}", tex):
            for k in group.split(","):
                assert k.strip() in bib_keys, f"citation {k.strip()} has no bib entry"
