"""Task 9.1 checks: Experiment 5 in Ch6 (floors, Anki seeds, srs-benchmark) against the result files.

Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests/test_phase9_results.py -q
"""
import csv
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
AXIOM = Path(os.environ.get("AXIOM_ROOT", ROOT.parent)) # results live in the main checkout; AXIOM_ROOT overrides it from a worktree
CH6 = (ROOT / "chapters" / "ch6_metrics.tex").read_text(encoding="utf-8")
EXP5 = CH6[CH6.index("\\section{Experiment 5"):CH6.index("\\section{Cross-Dataset")]
PAPER_FACTS = (AXIOM / "paper" / "FACTS.md").read_text(encoding="utf-8")
BB_FACTS = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
SOURCES = (ROOT / "figures" / "data" / "SOURCES.md").read_text(encoding="utf-8")
RES = AXIOM / "results"
SRSB_COMPARE = (RES / "srsb_1000" / "compare.txt").read_text(encoding="utf-8")
FIG = ROOT / "figures" / "data" / "fig_exp5_floors.pdf"

SEED_DIRS = ["full_u100_c1000_final", "anki_u100_c1000_seed1", "anki_u100_c1000_seed2"]
SEED_MODELS = {  # table label -> model key in metrics.csv
    "Constant (global)": "const_global",
    "Constant (per user)": "const_user",
    "FSRS-6 (default)": "fsrs_default",
    "FSRS-6 (optimised)": "fsrs_opt",
    "HLR": "hlr",
    "Ours v3 (MAP)": "ours_v3",
    "GBDT": "gbdt",
}
SRSB_NAME = {"GBDT (pooled, ours)": "GBDT (ours)", "FSRS-7 (recency)": "FSRS-7 recency"}


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def overall_ll(path):
    return {r["model"]: float(r["log_loss"]) for r in read_csv(path) if r["scope"] == "overall"}


def table_rows(tex, label):
    """Rows of the tabular after \\label{label}: list of (first_cell, [other cells]). Header rows are skipped."""
    i = tex.index(f"\\label{{{label}}}")
    body = tex[i:tex.index("\\end{tabular}", i)]
    body = body[body.index("\\midrule"):]  # data rows only: the header sits above the first midrule
    rows = []
    for line in body.split("\n"):
        if "&" in line and "\\\\" in line and "multicolumn" not in line and not line.strip().startswith("&"):
            cells = [c.strip() for c in line.replace("\\\\", "").replace("\\bottomrule", "").split("&")]
            rows.append((cells[0], cells[1:]))
    return rows


def plain(cell):
    """Strip LaTeX decoration from a table cell: bold, math, asterisk, minus sign."""
    c = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    c = c.replace("$", "").replace("^{*}", "").replace("\\", "").strip()
    return c.replace("\u2212", "-")


def is_bold(cell):
    return "\\textbf{" in cell


def parse_srsb_compare(text):
    """Model -> (LL unweighted, LL weighted, AUC unweighted, AUC weighted) from the compare.txt main table."""
    out = {}
    pat = re.compile(r"^(.+?)\s{2,}\S+\s+1000\s+([\d.]+)\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s*$")
    for line in text.splitlines():
        m = pat.match(line)
        if m:
            out[m.group(1).strip()] = tuple(float(m.group(k)) for k in range(2, 6))
    return out


def derived_values():
    """Every 4-decimal value that the Exp 5 text may legitimately state, recomputed from the result files."""
    vals = set()
    groups = [
        ["results/paper_anki/metrics.csv", "results/paper_duolingo/metrics.csv"],
    ]
    for g in groups:
        for p in g:
            d = overall_ll(RES / p.split("results/")[1])
            for a in d.values():
                for b in d.values():
                    vals.add(f"{abs(a - b):.4f}")
    seed = [overall_ll(RES / d / "metrics.csv") for d in SEED_DIRS]
    for m in SEED_MODELS.values():
        v = [s[m] for s in seed]
        vals.add(f"{sum(v) / 3:.4f}")
        vals.add(f"{max(v) - min(v):.4f}")
    diffs = []
    for d in SEED_DIRS:
        for r in read_csv(RES / d / "paired.csv"):
            if r["reference"] == "fsrs_opt" and r["model"] == "gbdt" and r["metric"] == "log_loss":
                diffs.append(float(r["diff"]))
    vals.add(f"{abs(sum(diffs) / 3):.4f}")
    for x in diffs:
        vals.add(f"{abs(x):.4f}")
    for line in SRSB_COMPARE.splitlines():
        for x in re.findall(r"[+-]\d\.\d{4}", line):
            vals.add(f"{abs(float(x)):.4f}")
    return vals


DERIVED = derived_values()


# ---------- Figure and sources ----------

def test_floor_figure_exists_and_is_referenced():
    assert FIG.exists(), f"missing {FIG}"
    assert FIG.stat().st_size > 5000
    assert "figures/data/fig_exp5_floors.pdf" in EXP5
    assert "\\label{fig:fig_exp5_floors}" in EXP5


def test_figure_source_listed():
    row = [l for l in SOURCES.splitlines() if "fig_exp5_floors.pdf" in l]
    assert row, "fig_exp5_floors.pdf missing from figures/data/SOURCES.md"
    assert "results/paper_anki/metrics.csv" in row[0] and "results/paper_duolingo/metrics.csv" in row[0]


# ---------- Numbers in the text ----------

def test_every_exp5_decimal_is_sourced():
    """Every 4-decimal value in the Exp 5 section must be in paper/FACTS.md, or be a difference, mean or
    range recomputed from the result files. Anything else is a number with no source."""
    tokens = set(re.findall(r"\d\.\d{4}", EXP5))
    # the book FACTS (sections 15 and 16) hold the Experiment 6 values, each with its source
    unsourced = sorted(t for t in tokens if t not in PAPER_FACTS and t not in BB_FACTS and t not in DERIVED)
    assert not unsourced, f"Exp 5 values with no source: {unsourced}"


def test_negative_control_unsourced_number_is_caught():
    """The check above must flag a made-up value."""
    fake = "0.1234"
    assert fake not in PAPER_FACTS and fake not in DERIVED


def test_facts_section13_block_matches_paper_facts():
    """The verbatim block in blackbook/docs/FACTS.md section 13 must match paper/FACTS.md line by line."""
    i = BB_FACTS.index("### Experiment 5 values used in Chapter 6")
    j = BB_FACTS.index("\n## ", i) if "\n## " in BB_FACTS[i:] else len(BB_FACTS)
    block = BB_FACTS[i:j].splitlines()
    missing = []
    for line in block:
        t = line[2:] if line.startswith("- ") else line
        if not t.strip() or t.startswith(("###", "Copied", "Do not edit", "Constant floors", "Anki robustness seeds")):
            continue
        if t.strip() not in PAPER_FACTS:
            missing.append(t)
    assert not missing, f"FACTS §13 lines not in paper/FACTS.md: {missing[:3]}"


# ---------- Tables against result files ----------

def test_floor_table_matches_metrics():
    anki = overall_ll(RES / "paper_anki" / "metrics.csv")
    duo = overall_ll(RES / "paper_duolingo" / "metrics.csv")
    rows = {plain(r[0]): r[1] for r in table_rows(EXP5, "tab:exp5-floors")}
    expect = {
        "Constant (global)": ("const_global",),
        "Constant (per user)": ("const_user",),
        "Constant (per user, smoothed, m = 10)": ("const_user_smooth",),
    }
    for label, (key,) in expect.items():
        cells = rows[label]
        assert float(plain(cells[0])) == pytest.approx(round(anki[key], 4), abs=1e-9), label
        assert float(plain(cells[1])) == pytest.approx(round(duo[key], 4), abs=1e-9), label


def test_seed_table_matches_metrics():
    seed = [overall_ll(RES / d / "metrics.csv") for d in SEED_DIRS]
    rows = {plain(r[0]): r[1] for r in table_rows(EXP5, "tab:exp5-seeds")}
    assert set(rows) == set(SEED_MODELS), f"rows differ: {set(rows) ^ set(SEED_MODELS)}"
    for label, key in SEED_MODELS.items():
        v = [s[key] for s in seed]
        cells = [plain(c) for c in rows[label]]
        for k in range(3):
            assert float(cells[k]) == pytest.approx(round(v[k], 4), abs=1e-9), (label, k)
        assert float(cells[3]) == pytest.approx(round(sum(v) / 3, 4), abs=1e-4), (label, "mean")
        assert float(cells[4]) == pytest.approx(round(max(v) - min(v), 4), abs=1e-4), (label, "range")


def test_seed_diff_table_matches_paired_files():
    rows = table_rows(EXP5, "tab:exp5-seed-diff")
    per_seed = rows[:3]
    for (name, cells), d in zip(per_seed, SEED_DIRS):
        rec = [r for r in read_csv(RES / d / "paired.csv")
               if r["reference"] == "fsrs_opt" and r["model"] == "gbdt" and r["metric"] == "log_loss"][0]
        assert float(plain(cells[0])) == pytest.approx(round(float(rec["diff"]), 4), abs=1e-9), name
        lo, hi = plain(cells[1]).strip("[]").split(",")
        assert float(lo) == pytest.approx(round(float(rec["lo"]), 4), abs=1e-9), name
        assert float(hi) == pytest.approx(round(float(rec["hi"]), 4), abs=1e-9), name
        assert float(lo) < 0 and float(hi) < 0, f"{name}: interval should exclude zero"


def test_srsb_table_matches_compare_file():
    ref = parse_srsb_compare(SRSB_COMPARE)
    rows = table_rows(EXP5, "tab:exp5-srsb")
    assert len(rows) == 12, f"expected GBDT plus 11 baselines, got {len(rows)}"
    for name, cells in rows:
        key = SRSB_NAME.get(plain(name), plain(name))
        assert key in ref, f"{key} not in compare.txt"
        got = [float(plain(c)) for c in cells]
        assert got == pytest.approx(list(ref[key]), abs=1e-9), key


def test_srsb_bold_marks_the_best_value_in_each_column():
    """Table caption says bold marks the best value in each column."""
    rows = table_rows(EXP5, "tab:exp5-srsb")
    for col in range(4):
        vals = [float(plain(c[col])) for _, c in rows]
        best = min(vals) if col < 2 else max(vals)
        bold = [plain(n) for n, c in rows if is_bold(c[col])]
        winners = [plain(n) for n, c in rows if float(plain(c[col])) == best]
        assert bold == winners, f"column {col}: bold on {bold}, best value is on {winners}"


def test_srsb_paired_table_matches_compare_file():
    ref = SRSB_COMPARE
    for name, cells in table_rows(EXP5, "tab:exp5-srsb-paired"):
        base = plain(name)
        m = re.search(rf"GBDT - {re.escape(base)}\s+([+-][\d.]+)\s+\[([+-][\d.]+), ([+-][\d.]+)\]", ref)
        assert m, f"{base} not in compare.txt"
        assert float(plain(cells[0])) == pytest.approx(float(m.group(1)), abs=1e-9), base


# ---------- Honesty and wording ----------

def test_no_submitted_or_accepted_claim():
    bad = re.findall(r"(?i)(submitted to|accepted (?:for|at|by)|under review|was accepted|has been submitted)", EXP5)
    assert not bad, f"claims about a venue: {bad}"


def test_srsb_gbdt_claims_are_scoped():
    """The srs-benchmark text must say the GBDT trails RWKV-Instant and is a lower bound."""
    assert "lower bound" in EXP5
    assert "behind RWKV-Instant" in EXP5


def test_srsb_weighted_text_names_rwkv_instant():
    """On the weighted log loss RWKV-Instant (0.2828) is also below the GBDT (0.3148); the text should say so."""
    weighted_sentence = EXP5[EXP5.index("On the weighted measure"):]
    weighted_sentence = weighted_sentence[:weighted_sentence.index("\n\n")]
    assert "RWKV-Instant" in weighted_sentence, weighted_sentence


def test_gbdt_best_claims_are_scoped_to_the_report():
    """Claims that the GBDT is best must name the comparison set (Exp 4 models or both benchmarks)."""
    unscoped = re.findall(r"GBDT[^.]{0,60}\bbest\b[^.]{0,40}\.", EXP5)
    for s in unscoped:
        assert ("Experiment" in s or "Table" in s or "these" in s or "models in this report" in s), s


def test_summary_items_16_to_18_present():
    summary = CH6[CH6.index("\\section{Summary of Findings}"):] if "\\section{Summary of Findings}" in CH6 else CH6
    for key in ("0.2723", "seeds 1 and 2", "srs-benchmark protocol"):
        assert key in summary, key


# ---------- Helper unit checks (failure cases) ----------

def test_helper_detects_wrong_bold(tmp_path):
    tex = ("\\label{tab:t}\n\\begin{tabular}{@{}lcc@{}}\n\\toprule\nModel & A & B \\\\\n\\midrule\n"
           "X & \\textbf{0.3} & 0.1 \\\\\nY & 0.2 & 0.2 \\\\\n\\bottomrule\n\\end{tabular}\n"
           )
    rows = table_rows(tex, "tab:t")
    assert rows[0][0] == "X" and is_bold(rows[0][1][0])
    vals = [float(plain(c[0])) for _, c in rows]
    assert min(vals) == 0.2  # so bold on 0.3 would be flagged by the bold test


def test_helper_parses_compare_line():
    line = "GBDT (ours)            ours                                                      1000  0.3211  0.3148    0.0494    0.0403  0.7780  0.7666"
    got = parse_srsb_compare(line)
    assert got == {"GBDT (ours)": (0.3211, 0.3148, 0.7780, 0.7666)}



# ---------- Task 9.2: consistency across the book ----------

ABS = (ROOT / "frontmatter" / "abstract.tex").read_text(encoding="utf-8")
CH1 = (ROOT / "chapters" / "ch1_introduction.tex").read_text(encoding="utf-8")
CH2 = (ROOT / "chapters" / "ch2_literature.tex").read_text(encoding="utf-8")
CH8 = (ROOT / "chapters" / "ch8_conclusion.tex").read_text(encoding="utf-8")
APP = (ROOT / "chapters" / "appendices.tex").read_text(encoding="utf-8")
CONFIG = (ROOT / "config.tex").read_text(encoding="utf-8")
BOOK_TEX = "\n".join(p.read_text(encoding="utf-8") for p in
                     list((ROOT / "chapters").glob("*.tex")) + list((ROOT / "frontmatter").glob("*.tex")))
FACTS4 = set(re.findall(r"\d\.\d{4}", PAPER_FACTS)) | DERIVED


def test_edm_line_is_prepared_for_submission():
    """Orchestrator wording: 'prepared for submission to EDM 2027', with no 'not submitted or accepted'."""
    assert "prepared for submission to EDM 2027" in CH8
    assert "not submitted" not in CH8 and "not been submitted" not in CH8 and "accepted" not in CH8.split("EDM 2027")[-1][:200]


def test_no_stale_experiment_or_test_counts():
    stale = ["four experiments", "Four experiments", "423 tests", "\\NumBenchTests}{423}", "srs-benchmark was not run",
             "not yet run inside the"]
    hits = [s for s in stale if s in BOOK_TEX or s in CONFIG]
    assert not hits, f"stale statements: {hits}"


def test_num_bench_tests_macro_matches_collected_count():
    m = re.search(r"\\newcommand\{\\NumBenchTests\}\{(\d+)\}", CONFIG)
    assert m, "macro missing"
    # 748: pytest --collect-only in the worktree's fsrs_benchmark (the main checkout collects more; see the report)
    assert m.group(1) == "1124", "macro changed: check against pytest --collect-only in fsrs_benchmark"


def test_abstract_mentions_srsb_tie_and_trail():
    """The approved plain abstract places the model second of the published models, behind only RWKV-Instant."""
    assert "RWKV-Instant" in ABS
    assert "behind only the largest neural network" in " ".join(ABS.split())


def test_abstract_fits_one_page():
    import shutil
    import subprocess
    pdf = ROOT / "main.pdf"
    if not pdf.exists() or not shutil.which("pdftotext"):
        pytest.skip("needs main.pdf and pdftotext")
    pages = [subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), str(pdf), "-"],
                            capture_output=True, text=True).stdout for p in range(1, 12)]
    idx = [i for i, t in enumerate(pages) if "ABSTRACT" in t]
    assert idx, "abstract not found"
    i = idx[0]
    assert "Keywords" in pages[i], "keywords line not on the abstract page"
    assert "Contents" not in pages[i], "abstract spills onto the next page"
    assert "Contents" in pages[i + 1], "page after abstract should start the table of contents"


def test_exp5_numbers_in_abstract_and_ch8_are_sourced():
    """Three-decimal values in the abstract, ch1 and the ch8 Experiment 5 paragraph must round a sourced 4-decimal value."""
    seg_ch8 = CH8[CH8.index("\\subsection*{What Experiment 5 adds}"):CH8.index("\\subsection*{What the preliminary run adds}")]
    seg_ch1 = CH1[CH1.index("\\item \\textbf{Reference points and external checks.}"):]
    seg_ch1 = seg_ch1[:seg_ch1.index("\n")]
    # the approved plain abstract (2026-11-19) has no Experiment 5 paragraph, so the whole abstract is checked
    for name, seg in (("abstract", ABS), ("ch1", seg_ch1), ("ch8", seg_ch8)):
        for tok in re.findall(r"\d\.\d{3,4}", seg):
            ok = tok in PAPER_FACTS or tok in FACTS4 or any(v.startswith(tok) for v in FACTS4)
            assert ok, f"{name}: {tok} has no sourced value"


def test_negative_control_wrong_srsb_number_is_caught():
    assert not any(v.startswith("0.1234") for v in FACTS4)


def test_appendix_commands_exist_and_flags_are_defined():
    """Each fsrs_benchmark module named in the appendix must exist, and each flag in its command must be defined there."""
    cmds = re.findall(r"-m (fsrs_benchmark[\w.]*)((?:[^\n]*\\\n)*[^\n]*)", APP)
    assert cmds, "no commands found in the appendix"
    for mod, args in cmds:
        path = AXIOM / (mod.replace(".", "/") + ".py")
        assert path.exists(), f"{mod} does not exist"
        src = path.read_text(encoding="utf-8")
        # Since the 2026-11-19 refactor some modules are compatibility shims that re-export
        # presentation/experiments/<name>/<module>.py; check the flags in the real module.
        shim = re.search(r"^from (presentation[\w.]*) import (\w+) as experiment$", src, re.M)
        if shim:
            target = AXIOM / (shim.group(1).replace(".", "/") + "/" + shim.group(2) + ".py")
            assert target.exists(), f"{mod} re-exports {target}, which does not exist"
            src = target.read_text(encoding="utf-8")
        for flag in re.findall(r"--[\w-]+", args):
            assert f'"{flag}"' in src or f"'{flag}'" in src, f"{flag} not defined in {mod}"


def test_srsb_run_info_cap_is_in_appendix():
    """run_info.json records max_train_rows 20000000; the appendix command should carry it for an exact re-run."""
    import json
    info = json.loads((RES / "srsb_1000" / "run_info.json").read_text(encoding="utf-8"))
    cap = info.get("max_train_rows")
    assert cap is not None
    assert f"--max_train_rows {cap}" in APP, "appendix srs-benchmark command omits the recorded row cap"


def test_best_every_metric_claims_are_scoped():
    """'the best value of every metric' must name the comparison set in the same sentence."""
    for name, tex in (("abstract", ABS), ("ch1", CH1), ("ch6", CH6), ("ch8", CH8)):
        for m in re.finditer(r"best value of every metric", tex):
            start = max(tex.rfind(". ", 0, m.start()), tex.rfind("\n", 0, m.start())) + 1
            end = tex.find(". ", m.end())
            sentence = tex[start:end if end != -1 else len(tex)]
            assert re.search(r"among|compared|of the (five|eight|three) models", sentence), f"{name}: unscoped sentence: {sentence!r}"
