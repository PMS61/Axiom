"""Phase 8 verifier checks: chapter split, reorder and moved content (task 8.1).

Checks:
  - the eight chapter files exist in the PLAN order; the five pre-restructure files are gone
  - main.tex inputs the chapters in the PLAN order and the \\chapter titles match PLAN
  - the moved sections (Data Pipeline, Leakage-Free Split, Exp 3 setup table) live in Chapter 3
  - no literal "Chapter N" / "Section N" numbers in the text (cross-references use \\ref)
  - the Organisation paragraph in Chapter 1 lists the chapters in order
  - label, figure, table, equation and citation counts match the pre-restructure book
  - the Datasets Used numbers agree with docs/FACTS.md sections 2, 11 and 13
  - the LaTeX log has no overfull boxes

Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests -q
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CH = ROOT / "chapters"
FACTS = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")

ORDER = [
    ("ch1_introduction.tex", "Introduction", "ch:introduction"),
    ("ch2_literature.tex", "Literature Survey", "ch:literature"),
    ("ch3_dataset.tex", "Details of the Datasets", "ch:dataset"),
    ("ch4_system.tex", "Proposed System", "ch:design"),
    ("ch5_algorithms.tex", "Algorithms and Mathematics", "ch:methodology"),
    ("ch6_metrics.tex", "Metrics and Comparison", "ch:results"),
    ("ch7_axiom.tex", "Entire Architecture of Axiom", "ch:implementation"),
    ("ch8_conclusion.tex", "Conclusion", "ch:conclusion"),
]
OLD_FILES = ["ch3_design.tex", "ch4_methodology.tex", "ch5_implementation.tex",
             "ch6_results.tex", "ch7_conclusion.tex"]

# Counts taken from the pre-restructure chapters (Phase 8 baseline).
BASELINE_FIGURES = 52 + 1      # + tk_axiom_architecture (Phase 8.3, Chapter 7)
BASELINE_TABLES = 34 + 1       # + tab:axiom-tools (Phase 8.3)
BASELINE_EQUATIONS = 43
POST_PHASE9_LABELS = 32         # labels added after Phase 9.1: Experiment 6 chapter text (2026-11-19) and Phase 10 (2026-11-22)  # +4 on 2026-11-27: sec:results-exp6-test2, tab:exp6-test2, tab:exp6-speed, sec:results-exp6-final-attempts
BASELINE_LABELS = 231          # the 231 labels of the old chapters, plus ch:dataset and sec:dataset-used
BASELINE_CITE_COMMANDS = 94
# Phase 9.1 additions to Chapter 6 (Experiment 5: constant floors, seeds, srs-benchmark).
PHASE91_LABELS = [
    "sec:results-exp5", "sec:results-exp5-floors", "tab:exp5-floors", "fig:fig_exp5_floors",
    "sec:results-exp5-seeds", "tab:exp5-seeds", "tab:exp5-seed-diff",
    "sec:results-exp5-srsb", "tab:exp5-srsb", "tab:exp5-srsb-paired", "sec:results-exp5-leak",
]
PHASE91_FIGURES = 1
PHASE91_TABLES = 5
# Phase 8.2 additions to Chapter 1 (Mathematical Background, Technical Keywords).
PHASE82_LABELS = [
    "sec:intro-math", "sec:intro-math-logit", "sec:intro-math-bayes", "sec:intro-math-ou",
    "sec:intro-math-gibbs", "sec:intro-keywords",
    "eq:intro-logit", "eq:intro-logloss", "eq:intro-brier", "eq:intro-bayes",
    "eq:intro-predictive", "eq:intro-ou-exact", "eq:intro-ar1", "eq:intro-phi-q",
    "eq:intro-gibbs", "eq:intro-pg",
]
PHASE82_EQUATIONS = 10
# Phase 8.3 additions to Chapter 7 (Overview ... Where the Bayesian Retention Model Fits).
PHASE83_LABELS = [
    "sec:axiom-overview", "sec:axiom-tools", "sec:axiom-architecture", "sec:axiom-trends",
    "sec:axiom-agents", "sec:axiom-scheduler", "sec:axiom-bayes", "fig:tk_axiom_architecture",
    "tab:axiom-tools", "eq:axiom-trend", "eq:axiom-cost", "eq:axiom-score", "eq:axiom-feedback",
]
PHASE83_EQUATIONS = 4


def load(name):
    return (CH / name).read_text(encoding="utf-8")


def strip_comments(text):
    return re.sub(r"(?<!\\)%.*", "", text)


def all_chapters_text():
    """Chapters plus appendices, the full body the baseline counts were taken from."""
    return "\n".join(strip_comments(load(f)) for f in [o[0] for o in ORDER] + ["appendices.tex"])


# ---------- file layout and order ----------

def test_eight_chapter_files_exist():
    for fname, _, _ in ORDER:
        assert (CH / fname).is_file(), f"missing chapter file {fname}"


@pytest.mark.parametrize("fname", OLD_FILES)
def test_old_chapter_files_removed(fname):
    assert not (CH / fname).exists(), f"{fname} should have been deleted after the split"


def test_main_inputs_chapters_in_plan_order():
    main = strip_comments((ROOT / "main.tex").read_text(encoding="utf-8"))
    inputs = re.findall(r"\\input\{chapters/(ch\d_\w+)\}", main)
    expected = [f[:-4] for f, _, _ in ORDER]
    assert inputs == expected, f"main.tex chapter order is {inputs}"


@pytest.mark.parametrize("fname,title,_label", ORDER)
def test_chapter_title_matches_plan(fname, title, _label):
    m = re.search(r"\\chapter\{([^}]*)\}", strip_comments(load(fname)))
    assert m, f"{fname} has no \\chapter"
    assert m.group(1) == title, f"{fname} title is {m.group(1)!r}, PLAN says {title!r}"


@pytest.mark.parametrize("fname,_title,label", ORDER)
def test_chapter_label_present_once(fname, _title, label):
    count = strip_comments(load(fname)).count("\\label{" + label + "}")
    assert count == 1, f"\\label{{{label}}} appears {count} times in {fname}"


# ---------- moved content lands in the right chapter ----------

def test_pipeline_and_split_sections_moved_to_chapter3():
    ch3 = strip_comments(load("ch3_dataset.tex"))
    ch4 = strip_comments(load("ch4_system.tex"))
    for heading in ("Data Pipeline and Event Definition",
                    "Leakage-Free Split and One-Step-Ahead Protocol"):
        assert f"\\section{{{heading}}}" in ch3, f"{heading} not in ch3_dataset.tex"
        assert f"\\section{{{heading}}}" not in ch4, f"{heading} still in ch4_system.tex"


def test_requirements_and_uml_stay_in_proposed_system():
    ch4 = strip_comments(load("ch4_system.tex"))
    for heading in ("Requirements", "System Architecture", "Data-Flow Diagrams",
                    "Unified Modelling Language Models"):
        assert f"\\section{{{heading}}}" in ch4, f"{heading} missing from ch4_system.tex"


def test_exp3_setup_table_moved_to_chapter3_and_referenced():
    assert "\\label{tab:exp3-setup}" in strip_comments(load("ch3_dataset.tex"))
    assert "\\label{tab:exp3-setup}" not in strip_comments(load("ch6_metrics.tex"))
    # Failure case: the table must be referenced from Experiment 3 with a valid label.
    assert "\\ref{tab:exp3-setup}" in strip_comments(load("ch6_metrics.tex"))


def test_no_literal_chapter_or_section_numbers():
    for fname, _, _ in ORDER:
        text = strip_comments(load(fname))
        bad = re.findall(r"[Cc]hapters?~?\s?\d", text)
        assert not bad, f"{fname} has literal chapter numbers {bad}; use \\ref"
        bad = re.findall(r"[Ss]ections?~?\s?\d", text)
        assert not bad, f"{fname} has literal section numbers {bad}; use \\ref"


def test_organisation_paragraph_lists_chapters_in_order():
    text = strip_comments(load("ch1_introduction.tex"))
    m = re.search(r"organised as follows(.*?)(?:\n\s*\n|\Z)", text, re.S)
    assert m, "Organisation paragraph not found in ch1"
    refs = re.findall(r"\\ref\{(ch:\w+)\}", m.group(1))
    expected = [label for _, _, label in ORDER[1:]]
    assert refs == expected, f"Organisation lists {refs}, expected {expected}"


# ---------- nothing lost ----------

def test_label_count_matches_baseline_plus_two_new():
    labels = re.findall(r"\\label\{([^}]+)\}", all_chapters_text())
    expected = BASELINE_LABELS + 2 + len(PHASE82_LABELS) + len(PHASE83_LABELS) + len(PHASE91_LABELS) + POST_PHASE9_LABELS
    assert len(labels) == expected, f"{len(labels)} labels, expected {expected}"
    assert len(set(labels)) == len(labels), "duplicate labels"
    assert "ch:dataset" in labels and "sec:dataset-used" in labels
    missing = [l for l in PHASE82_LABELS + PHASE83_LABELS + PHASE91_LABELS if l not in labels]
    assert not missing, f"Phase 8.2 labels missing: {missing}"


def test_figure_table_equation_counts_unchanged():  # Phase 9.1 counts included
    text = all_chapters_text()
    # + 1: fig_exp6_gap, added in Phase 10 (2026-11-22)
    assert len(re.findall(r"\\begin\{figure\}", text)) == BASELINE_FIGURES + PHASE91_FIGURES + 1
    # + 8: tables added after Phase 9.1 (Experiment 6 chapter text of 2026-11-19 and Phase 10 of 2026-11-22)
    assert len(re.findall(r"\\begin\{table\}", text)) == BASELINE_TABLES + PHASE91_TABLES + 10  # +2 on 2026-11-27: tab:exp6-test2, tab:exp6-speed
    # + 4: equations added after Phase 9.1 (Experiment 6 chapter text of 2026-11-19 and Phase 10 of 2026-11-22)
    assert len(re.findall(r"\\begin\{equation\}", text)) == BASELINE_EQUATIONS + PHASE82_EQUATIONS + PHASE83_EQUATIONS + 4


def test_citation_count_not_reduced():
    text = all_chapters_text()
    assert len(re.findall(r"\\cite[a-z]*\{", text)) >= BASELINE_CITE_COMMANDS


def test_every_ref_has_a_label():
    text = all_chapters_text()
    labels = set(re.findall(r"\\label\{([^}]+)\}", text))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text))
    missing = sorted(refs - labels)
    assert not missing, f"refs without labels: {missing}"


# ---------- numbers in the new Datasets section ----------

DATASET_NUMBERS = [
    "99,074", "768,658", "606,364", "162,294", "95,400", "0.831",
    "115,222", "5,861,629", "12,854,226", "6,468,512", "6,385,714",
    "1,189,355", "0.920", "64,254", "115,110", "9,999", "177,986", "2,348,660",
]


@pytest.mark.parametrize("number", DATASET_NUMBERS)
def test_dataset_numbers_in_facts(number):
    assert number in FACTS, f"{number} not found in docs/FACTS.md"


def test_dataset_chapter_uses_the_facts_numbers():
    ch3 = strip_comments(load("ch3_dataset.tex"))
    for number in DATASET_NUMBERS:
        if number == "9,999":
            continue
        assert number in ch3, f"{number} from FACTS missing in ch3_dataset.tex"


def test_no_number_in_chapter3_missing_from_facts():
    ch3 = strip_comments(load("ch3_dataset.tex"))
    found = set(re.findall(r"\b\d{1,3}(?:,\d{3})+\b|\b0\.\d+\b", ch3))
    unknown = sorted(n for n in found if n not in FACTS and n not in {"0.5", "0.8"})
    assert not unknown, f"numbers in ch3 not in FACTS: {unknown}"


def test_dataset_chapter_says_how_many_collections():
    # Failure case for a claim found in review: srs-benchmark is a project over the same
    # anki-revlogs-10k collection as Experiment 2, so the chapter has two collections, not three.
    ch3 = strip_comments(load("ch3_dataset.tex"))
    assert "three public collections" not in ch3, \
        "ch3_dataset.tex says 'three public collections'; srs-benchmark reuses anki-revlogs-10k"


# ---------- build log ----------

def test_latex_log_has_no_visible_overfull_boxes():
    """Boxes up to 5 pt too wide are LOW (backlog); anything wider blocks."""
    log = ROOT / "main.log"
    if not log.exists():
        pytest.skip("main.log not present; run build.sh first")
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    wide = []
    for l in lines:
        m = re.match(r"Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide\)", l)
        if m and float(m.group(1)) > 5.0:
            wide.append(l)
    assert not wide, f"{len(wide)} overfull boxes wider than 5 pt: {wide[:3]}"


# ---------- Task 8.2: Chapter 1 additions ----------

import importlib.util

import numpy as np
from scipy import integrate

CH1_SECTIONS = [
    "Overview", "Motivation", "Problem Statement", "Objectives", "Mathematical Background",
    "Technical Keywords", "Scope and Assumptions", "Contributions", "Organisation of the Report",
]
PHASE82_FORWARD_TARGETS = {"sec:method-ou", "sec:method-pg", "sec:method-ffbs",
                           "sec:method-prediction", "sec:method-diagnostics", "tab:priors"}


def ch1_section_block(title):
    """Text of one \\section in ch1, up to the next \\section."""
    text = strip_comments(load("ch1_introduction.tex"))
    parts = re.split(r"(?=\\section\{)", text)
    for part in parts:
        if part.startswith("\\section{" + title + "}"):
            return part
    raise AssertionError(f"\\section{{{title}}} not found in ch1")


def test_ch1_section_order_matches_plan():
    text = strip_comments(load("ch1_introduction.tex"))
    found = re.findall(r"\\section\{([^}]*)\}", text)
    assert found == CH1_SECTIONS, f"ch1 sections are {found}"


def test_ch1_has_no_background_section():
    text = strip_comments(load("ch1_introduction.tex"))
    assert "\\section{Background}" not in text, "Background must be renamed Overview"


def test_problem_statement_opens_with_one_bold_sentence():
    block = ch1_section_block("Problem Statement")
    m = re.search(r"\\section\{Problem Statement\}\s*\\label\{[^}]*\}\s*\\textbf\{([^}]*)\}", block)
    assert m, "Problem Statement must start with a bold sentence"
    sentence = m.group(1)
    assert sentence.count(".") <= 1 and sentence.endswith("."), "bold part must be one sentence"
    assert "predict" in sentence and "recall" in sentence


def test_math_background_has_four_subsections_and_ten_equations():
    block = ch1_section_block("Mathematical Background")
    subs = re.findall(r"\\subsection\{([^}]*)\}", block)
    assert len(subs) == 4, f"expected 4 subsections, found {subs}"
    eqs = re.findall(r"\\begin\{equation\}", block)
    assert len(eqs) == PHASE82_EQUATIONS, f"expected {PHASE82_EQUATIONS} equations, found {len(eqs)}"


def test_math_background_forward_refs_land_in_chapter5():
    block = ch1_section_block("Mathematical Background")
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", block))
    ch5_labels = set(re.findall(r"\\label\{([^}]+)\}", strip_comments(load("ch5_algorithms.tex"))))
    ch1_refs_to_ch5 = refs & {l for l in refs if l.startswith(("sec:method", "tab:priors"))}
    assert ch1_refs_to_ch5 == PHASE82_FORWARD_TARGETS, \
        f"forward refs are {sorted(ch1_refs_to_ch5)}"
    missing = sorted(ch1_refs_to_ch5 - ch5_labels)
    assert not missing, f"forward refs not defined in ch5: {missing}"


def test_keywords_are_one_paragraph():
    block = ch1_section_block("Technical Keywords")
    body = block.split("\n", 2)[2].strip()
    assert "\n\n" not in body, "keywords must be one paragraph"
    items = [k.strip() for k in body.replace("\\textbf{Technical keywords:}", "").split(";") if k.strip()]
    assert len(items) >= 5, f"too few keywords: {items}"


def test_organisation_names_match_chapter_titles():
    text = strip_comments(load("ch1_introduction.tex"))
    for _, title, _ in ORDER[1:]:
        assert f"({title})" in text, f"Organisation paragraph does not name '{title}'"


# Numerical checks of the Chapter 1 equations against the closed forms and the code.

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@pytest.mark.parametrize("p", [0.01, 0.3, 0.5, 0.9, 0.999])
def test_logit_link_inverts(p):
    psi = np.log(p / (1 - p))
    assert _sigmoid(psi) == pytest.approx(p, rel=1e-12)


@pytest.mark.parametrize("lam,dt", [(0.05, 1.0), (0.4, 3.0), (1.9, 0.5), (0.2, 30.0)])
def test_ou_variance_closed_form_matches_ito_integral(lam, dt):
    sigma2 = 0.7
    numeric, _ = integrate.quad(lambda s: sigma2 * np.exp(-2 * lam * (dt - s)), 0, dt)
    closed = sigma2 * (1 - np.exp(-2 * lam * dt)) / (2 * lam)
    assert closed == pytest.approx(numeric, rel=1e-9)


@pytest.mark.parametrize("y", [0, 1])
@pytest.mark.parametrize("psi", [-3.0, -0.5, 0.0, 1.2, 4.0])
def test_polya_gamma_identity_with_laplace_transform(y, psi):
    # Laplace transform of PG(1,0): E[exp(-w t)] = 1/cosh(sqrt(2t)/2); at t = psi^2/2 it is 1/cosh(psi/2).
    k = y - 0.5
    lhs = 0.5 * np.exp(k * psi) / np.cosh(psi / 2.0)
    p = _sigmoid(psi)
    rhs = p if y == 1 else 1 - p
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_polya_gamma_mean_formula_limit():
    c = 1e-6
    assert np.tanh(c / 2) / (2 * c) == pytest.approx(0.25, rel=1e-6)


def _load_metrics():
    path = ROOT.parent / "fsrs_benchmark" / "metrics.py"
    spec = importlib.util.spec_from_file_location("fsrs_metrics_for_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_log_loss_and_brier_match_the_code_and_the_equations():
    metrics = _load_metrics()
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.uniform(0.02, 0.98, 500)
    ll_eq = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    bs_eq = np.mean((p - y) ** 2)
    assert metrics.log_loss(y, p) == pytest.approx(ll_eq, rel=1e-12)
    assert metrics.brier(y, p) == pytest.approx(bs_eq, rel=1e-12)


def test_loss_equations_fail_on_wrong_formula():
    # Failure case: a sum instead of a mean must not agree with the code.
    metrics = _load_metrics()
    y = np.array([1, 0, 1])
    p = np.array([0.8, 0.2, 0.6])
    wrong = -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert metrics.log_loss(y, p) != pytest.approx(wrong)


# ---------- Task 8.3: Chapter 7 Entire Architecture of Axiom ----------

CLIENT = ROOT.parent / "client"
CLIENT_SRC = CLIENT / "src"
CH7_SECTIONS = [
    "Overview of Axiom", "Technology Stack", "Whole-System Architecture", "Trend Engine",
    "Content Agents", "Cognitive-Load Scheduler", "Where the Bayesian Retention Model Fits",
]


def src_text(rel):
    return (CLIENT_SRC / rel).read_text(encoding="utf-8")


def const(rel, pattern):
    m = re.search(pattern, src_text(rel))
    assert m, f"{pattern} not found in client/src/{rel}"
    return m.group(1)


def test_ch7_opens_with_the_seven_planned_sections():
    text = strip_comments(load("ch7_axiom.tex"))
    found = re.findall(r"\\section\{([^}]*)\}", text)
    assert found[:len(CH7_SECTIONS)] == CH7_SECTIONS, f"ch7 sections start {found[:7]}"


def test_ch7_table_and_figure_are_labelled_and_referenced():
    text = strip_comments(load("ch7_axiom.tex"))
    assert text.count("\\label{tab:axiom-tools}") == 1
    assert "\\ref{tab:axiom-tools}" in text
    assert text.count("\\label{fig:tk_axiom_architecture}") == 1
    assert "\\ref{fig:tk_axiom_architecture}" in text
    assert (CH / "../figures/tikz/tk_axiom_architecture.tex").exists() or \
        (ROOT / "figures" / "tikz" / "tk_axiom_architecture.tex").exists()


def test_architecture_figure_is_in_the_gallery():
    gallery = (ROOT / "figures" / "tikz" / "gallery.tex").read_text(encoding="utf-8")
    assert "tk_axiom_architecture" in gallery


def test_table_versions_match_package_json():
    pkg = json.loads((CLIENT / "package.json").read_text(encoding="utf-8"))
    deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    table = strip_comments(load("ch7_axiom.tex"))
    exact = {"next": "16.2.2", "react": "19.2.4"}
    for name, version in exact.items():
        assert pkg["dependencies"][name] == version, f"{name} is {pkg['dependencies'][name]}"
        assert version in table
    for name, fragment in {"@google/genai": "1.49", "@vercel/postgres": "0.10", "bcrypt": "6",
                           "jsonwebtoken": "9", "zod": "4", "typescript": "5", "tailwindcss": "4"}.items():
        assert fragment in deps[name], f"{name} declared as {deps[name]}"
        assert fragment in table, f"table does not show {name} {fragment}"


def test_gemini_model_id_matches_source():
    assert "gemma-4-31b-it" in src_text("lib/gemini.ts")
    assert "\\texttt{gemma-4-31b-it}" in strip_comments(load("ch7_axiom.tex"))


def test_constants_stated_in_ch7_exist_in_code():
    """Every numeric constant the chapter states is found in the client source."""
    text = strip_comments(load("ch7_axiom.tex"))
    checks = {
        "lib/energyModel.ts": [r"BASE_AXIOMS = (\d+)", r"FEEDBACK_ALPHA = (0\.\d+)"],
        "lib/trend-engine/scoring.ts": [r"WEIGHT_FREQUENCY\s*=\s*(0\.\d)", r"WEIGHT_ENGAGEMENT\s*=\s*(0\.\d)",
                           r"WEIGHT_RECENCY\s*=\s*(0\.\d)"],
        "lib/schedule.ts": [r"MAX_DAYS = (\d+)"],
        "lib/constraints.ts": [r"ANTI_STARVATION_STREAK = (\d+)", r"HIGH_PRIORITY_THRESHOLD = (\d+)"],
        "lib/gemini.ts": [r"MAX_CALLS_PER_MINUTE = (\d+)"],
    }
    for rel, patterns in checks.items():
        for pat in patterns:
            value = const(rel, pat)
            assert value in text or value.rstrip("0") in text, f"{value} from {rel} not in ch7"
    assert "RECENCY_HALF_LIFE_MS = 24" in src_text("lib/trend-engine/scoring.ts")
    assert "24\\,\\mathrm{h}" in text


def test_direction_rule_matches_code():
    """Failure case found in review: the chapter says the last seven signals are compared with the
    seven before them; inferDirection splits all signals into older and newer halves and uses
    engagement ratios above 1.2 (rising) or below 0.8 (declining)."""
    text = strip_comments(load("ch7_axiom.tex"))
    code = src_text("lib/trend-engine/scoring.ts")
    assert "Math.floor(sorted.length / 2)" in code and "ratio > 1.2" in code
    assert "last seven" not in text and "previous seven" not in text, \
        "ch7 direction sentence does not match inferDirection"


def test_multiplier_calibration_is_described_as_it_is():
    """Failure case found in review: calibration uses completion-rate thresholds (x0.9 at >= 0.8,
    x1.2 below 0.5, at least 3 scheduled tasks), not the feedback rule with alpha 0.2."""
    text = strip_comments(load("ch7_axiom.tex"))
    assert "computeCalibratedMultipliers" in src_text("lib/engine.ts")
    assert "in the same way" not in text, "ch7 says calibration works in the same way as feedback"


def test_cheat_sheet_output_is_not_called_markdown():
    """Failure case found in review: cheatsheet-agent asks for ONLY valid JSON sections."""
    assert "Return ONLY valid JSON" in src_text("lib/cheatsheet-agent.ts")
    assert "Markdown sheet" not in strip_comments(load("ch7_axiom.tex"))


def test_reddit_oauth_is_described_as_optional():
    """Failure case found in review: fetchReddit uses public JSON and OAuth only when
    REDDIT_CLIENT_ID and REDDIT_SECRET are set."""
    assert "REDDIT_CLIENT_ID" in src_text("lib/trend-engine/fetchReddit.ts")
    text = strip_comments(load("ch7_axiom.tex"))
    m = re.search(r"Reddit contributes[^.]*\.", text)
    assert m and ("optional" in m.group(0) or "when" in m.group(0)), \
        f"Reddit sentence states OAuth as certain: {m.group(0) if m else None}"


def test_hacker_news_uses_top_50_as_in_code():
    code_n = int(const("lib/trend-engine/fetchHackerNews.ts", r"ids\.slice\(0, (\d+)\)"))
    facts = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
    m = re.search(r"top (\d+) IDs", facts)
    assert m and int(m.group(1)) == code_n, f"FACTS says top {m.group(1) if m else None}, code slices {code_n}"


def test_bridge_event_limit_in_facts_matches_code():
    code_max = int(const("lib/bayesian/run-server.ts", r"events: z\.number\(\)\.int\(\)\.min\(8\)\.max\((\d+)\)"))
    facts = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
    m = re.search(r"(\d+)–(\d+) events per pair", facts)
    assert m and int(m.group(2)) == code_max, f"FACTS event range {m.group(0) if m else None}, code max {code_max}"


TEXTWIDTH_CM = 14.65  # A4, left 1.5 in and right 1 in (preamble.tex geometry)


def test_postgres_node_is_drawn_at_normal_size():
    """Figure 7.1 defect (orchestrator, page 113): a cylinder-style database node covered the
    agent, trend and scheduler boxes. Requirement: the database node is an ordinary box (no
    cylinder or store style, no 90-degree rotated border), and every explicitly placed node of the
    figure, with its minimum width, fits inside the text width."""
    fig = (ROOT / "figures" / "tikz" / "tk_axiom_architecture.tex").read_text(encoding="utf-8")
    line = next(l for l in fig.splitlines() if "(pg)" in l and "\\node" in l)
    assert "cylinder" not in line and "store" not in line, "database node uses a cylinder style"
    assert "rotate=90" not in line, "database node border is rotated"
    xs = []
    for m in re.finditer(r"minimum width=(\d+(?:\.\d+)?)cm[^(]*\(\w+\)\s*at \((-?\d+(?:\.\d+)?),", fig):
        w, x = float(m.group(1)), float(m.group(2))
        xs.append((x - w / 2, x + w / 2))
    assert xs, "no explicitly placed nodes found"
    width = max(r for _, r in xs) - min(l for l, _ in xs)
    assert width <= TEXTWIDTH_CM, f"figure is {width:.2f} cm wide, text width is {TEXTWIDTH_CM} cm"
