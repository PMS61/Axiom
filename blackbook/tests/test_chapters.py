"""Chapter checks for the black book (Phase 3 verifier: Chapters 1-3).

Parametrised by chapter file. Only chapters whose entry is in CHAPTERS are checked;
add a chapter here when the orchestrator says it is ready for verification.

Checks per chapter:
  - no TODO left; every OUTLINE section heading present
  - every OUTLINE figure included, labelled and \\ref'd in the text
  - every \\cite key exists in references.bib; every \\label defined once
  - forbidden-claim scan (FACTS section 1 "FALSE" list)
  - number fact-check: every decimal / thousands-grouped number appears in FACTS.md
  - the build has 0 errors and 0 undefined refs/cites

Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests -q
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_DIR = ROOT / "chapters"
FACTS = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
OUTLINE = (ROOT / "docs" / "OUTLINE.md").read_text(encoding="utf-8")
BIB = (ROOT / "references.bib").read_text(encoding="utf-8")
BIB_KEYS = set(re.findall(r"@\w+\{([^,\s]+),", BIB))

# Chapter registry. Keys are chapter file names under chapters/.
CHAPTERS = {
    "ch1_introduction.tex": {
        "sections": [
            "Overview", "Motivation", "Problem Statement", "Objectives",
            "Mathematical Background", "Technical Keywords",
            "Scope and Assumptions", "Contributions", "Organisation of the Report",
        ],
        "figures": ["tk_forgetting_curve", "tk_spaced_vs_massed", "tk_concept_overview"],
        "tables": [],
        # Decimal strings that look like numbers but are not facts (chapter numbering).
        "number_whitelist": {"1.1"},
        "captions": {},
    },
    "ch2_literature.tex": {
        "sections": [
            "Introduction", "Classical Schedulers", "Trainable Models",
            "Continuous-Time Memory Models", "Bayesian State-Space Inference",
            "Cognitive-Science Evidence", "Comparative Summary", "Research Gap",
        ],
        "figures": ["tk_lit_timeline", "tk_leitner", "tk_taxonomy"],
        "tables": ["lit_summary", "feature_comparison"],
        "number_whitelist": set(),
        # caption text that must appear in the figure environment of the named figure
        "captions": {"tk_leitner": ["illustrative"]},
    },
    "ch3_dataset.tex": {
        "sections": [
            "Datasets Used", "Data Pipeline and Event Definition",
            "Leakage-Free Split and One-Step-Ahead Protocol",
        ],
        "figures": ["tk_event_pipeline", "tk_split_timeline"],
        "tables": ["exp3-setup", "events"],
        # 0.8 is the cutoff quantile in Eq. (cutoff)
        "number_whitelist": {"0.8"},
        "captions": {},
    },
    "ch4_system.tex": {
        "sections": [
            "Requirements", "System Architecture", "Data-Flow Diagrams",
            "Unified Modelling Language Models",
        ],
        "figures": ["tk_architecture", "tk_dfd0", "tk_dfd1", "tk_usecase", "tk_class",
                    "tk_sequence", "tk_activity_sweep"],
        "tables": ["functional", "nonfunctional"],
        # 2.0, 4.0, 5.0 are process numbers in Fig. DFD1
        "number_whitelist": {"2.0", "4.0", "5.0"},
        "captions": {},
        "requires_cites": False,
    },
    "ch5_algorithms.tex": {
        "sections": [
            "Overview", "Ornstein--Uhlenbeck State Dynamics", "Practice-Dependent Rate",
            "Hierarchical Equilibrium Mean", "Observation Model", "P\\'olya--Gamma Augmentation",
            "Forward Filtering Backward Sampling", "Metropolis-within-Gibbs Sweep",
            "One-Step-Ahead Prediction", "Convergence Diagnostics", "Why This Inference Scheme",
            "Complexity", "Improved Models: v2, v3 and GBDT", "Summary",
        ],
        # OUTLINE wording for headings that are named differently there
        "outline_names": {
            "Ornstein--Uhlenbeck State Dynamics": "OU SDE",
            "P\\'olya--Gamma Augmentation": "Pólya-Gamma augmentation",
            "Forward Filtering Backward Sampling": "FFBS",
            "Metropolis-within-Gibbs Sweep": "Metropolis-within-Gibbs sweep",
        },
        "figures": ["tk_graphical_model", "tk_ou_paths", "tk_phi_q", "tk_kappa_rate",
                    "tk_pg_logistic", "tk_ffbs", "tk_gibbs_flow"],
        "tables": ["priors", "complexity", "gbdt-features"],
        # Decimals that are illustrative plot parameters from DIAGRAMS.md, not facts
        "number_whitelist": {"0.05", "0.4", "1.9", "2.3", "0.2"},
        "captions": {"tk_ou_paths": ["illustrative"], "tk_phi_q": ["illustrative"],
                     "tk_kappa_rate": ["illustrative"]},
    },
    "ch6_metrics.tex": {
        # Tasks 5.1-5.2: all of 6.1-6.9 written.
        "sections": ["Evaluation Metrics", "Experiment 1: Preliminary Anki Run",
                     "Experiment 2: FSRS Benchmark", "Experiment 3: Full Duolingo",
                     "Experiment 4: Improved Models", "Cross-Dataset Comparison", "MCMC Diagnostics", "Task 3 Sampler Study",
                     "Computational Cost", "Summary of Findings"],
        "figures": [],          # data figures are \includegraphics, not tikz inputs
        "tables": ["exp1-gap", "exp1-paired", "exp1-ablation", "exp2-overall", "exp2-gap",
                   "exp3-overall", "exp3-gap", "exp4-anki", "exp4-duo", "exp4-paired",
                   "exp4-cost", "cross", "mcmc", "task3-synth",
                   "task3-long", "task3-anki", "cost"],
        "number_whitelist": set(),
        "captions": {},
        "pending_todo": 0,
    },
    "ch7_axiom.tex": {
        "sections": [
            "Overview of Axiom", "Technology Stack", "Whole-System Architecture",
            "Trend Engine", "Content Agents", "Cognitive-Load Scheduler",
            "Where the Bayesian Retention Model Fits",
            "Environment and Tools", "Project Structure", "Data and Split Modules",
            "Model Module: Numba FFBS Kernel", "Baselines: FSRS Adapter and HLR Port",
            "Improved Models: ours\\_v2, ours\\_v3 and gbdt", "Metrics Module", "Run Orchestration, Resume and Reports", "Testing Strategy",
            "Reproducibility Commands",
        ],
        "outline_names": {
            "Data and Split Modules": "Data module, split module",
            "Baselines: FSRS Adapter and HLR Port": "Baselines: FSRS adapter, HLR port",
            "Run Orchestration, Resume and Reports": "Run orchestration, resume, report generation",
            "Improved Models: ours\\_v2, ours\\_v3 and gbdt": "Improved models: ours_v2, ours_v3, gbdt",
        },
        "figures": ["tk_axiom_architecture", "tk_dir_tree", "tk_module_deps", "tk_run_pipeline", "tk_test_pyramid"],
        "tables": ["axiom-tools", "tools", "modules", "tests"],
        # 0.75: hand-computed AUC test value; 30,000: size of the bootstrap timing test
        "number_whitelist": {"0.75", "30,000", "300.0"},   # 300.0: tau_pen in the verbatim FROZEN_KWARGS (FACTS 12)
        "captions": {"tk_run_pipeline": ["caching"]},
    },
    "ch8_conclusion.tex": {
        "sections": ["Discussion", "Limitations", "Conclusion", "Future Scope"],
        "figures": ["tk_fsrs_vs_ours", "tk_roadmap"],
        "tables": [],
        "number_whitelist": set(),
        "captions": {},
        "requires_cites": False,
    },
}
FSRS_BENCH = ROOT.parent / "fsrs_benchmark"
VENV_PY = sys.executable  # the interpreter running pytest (any venv); no worktree-specific path
COGNITIVE_KEYS = ["fordyce2025individual", "delima2024retrieval", "evans2024cognitive",
                  "endres2025developing", "serra2025retrieval", "kukushkin2024massed",
                  "guttesen2026memory", "lee2025memory", "guttesen2025cognition",
                  "yang2025commbio", "zou2025cell"]

# FALSE-claim patterns from FACTS section 1. (name, regex, flags)
FORBIDDEN = [
    ("Inverse-Wishart", r"Inverse[- ]Wishart", re.I),
    ("Joseph form", r"Joseph", 0),
    ("Devroye", r"Devroye", re.I),
    ("exact Gibbs", r"exact\s+Gibbs", re.I),
    ("eliminates Metropolis", r"eliminat\w*\s+(the\s+)?Metropolis", re.I),
    ("no tuning", r"no\s+tuning", re.I),
    ("Mumba typo", r"Mumba", 0),
    ("Bursett typo", r"Bursett", 0),
    ("Mongoose MH", r"Mongoose", re.I),
    ("passive passive", r"passive\s+passive", re.I),
    ("260 tests", r"\b260\b", 0),
    ("production-grade", r"production[- ]grade", re.I),
    ("C-speed", r"C-speed", re.I),
    ("revolutionise/-ize", r"revolution(i|is)", re.I),
    ("undeniable", r"undeniable", re.I),
    ("Kalman smoothing", r"Kalman\s+smooth", re.I),
    ("log-marginal comparison", r"log[- ]marginal[- ]likelihood", re.I),
    ("orthonormal", r"orthonormal", re.I),
    ("SVD guard / eps 1e-8", r"SVD|1e-8|1e\s*\u2212\s*8|10\^\{-8\}", 0),
    ("guaranteed exact asymptotics", r"guarantee\w*\s+exact", re.I),
    ("state-of-the-art advance", r"state[- ]of[- ]the[- ]art\s+advance", re.I),
    ("practice slows decay validated", r"practice[^.]{0,40}slow\w*\s+decay", re.I),
    ("resolves long-gap miscalibration", r"resolv\w*\s+long[- ]gap", re.I),
    ("0.9923 as independent runs", r"0\.9923", 0),
    ("draft-only wrong table values", r"0\.842|0\.415|0\.112", 0),
    ("Van Loan as our method", r"Van\s+Loan", 0),  # refined below
]

# Paragraph-level attribution rules: a phrase is allowed only if its paragraph contains one of
# the given markers (each marker must appear in the same paragraph).
ATTRIBUTED = [
    # "cuts ECE in half (0.050 vs 0.105)" and "67% bias reduction" come from Experiment 1 only.
    (r"in half|ECE[^.]{0,40}half", r"Experiment 1|interim|preliminary", "ECE halving"),
    (r"67\s*\\?%", r"Experiment 1|interim|preliminary", "67% bias reduction"),
]

NUM_DECIMAL = re.compile(r"(?<![\w.])[+\-\u2212]?\d+\.\d+(?![\d])")
NUM_GROUPED = re.compile(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?![\d])")


FRONT_DIR = ROOT / "frontmatter"
AXIOM = ROOT.parent


def load(name):
    path = CHAPTERS_DIR / name
    if not path.exists():
        path = FRONT_DIR / name
    return path.read_text(encoding="utf-8")


def label_defs(tex):
    """\\label{...} plus the label= option of \\lstinputlisting (listing labels)."""
    return re.findall(r"\\label\{([^}]+)\}", tex) + re.findall(r"label=\{([^}]+)\}", tex)


def strip_comments(tex):
    """Remove LaTeX comments (unescaped % to end of line)."""
    return re.sub(r"(?<!\\)%.*", "", tex)


def paragraphs(tex):
    return [p for p in re.split(r"\n\s*\n", tex) if p.strip()]


def outline_chapter_block(num):
    m = re.search(
        rf"^## Chapter {num} .*?(?=^## |\Z)", OUTLINE, flags=re.M | re.S
    )
    assert m, f"chapter {num} block not found in OUTLINE.md"
    return m.group(0)


CHAPTER_NUM = {name: i + 1 for i, name in enumerate(CHAPTERS)}


@pytest.fixture(scope="session")
def build():
    return subprocess.run(
        ["./build.sh"], cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=900
    )


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_no_todo(name):
    raw = load(name)
    pending = CHAPTERS[name].get("pending_todo", 0)
    assert raw.count("TODO") == pending, \
        f"{name}: {raw.count('TODO')} TODO markers, expected {pending}"


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_outline_sections_present(name):
    tex = strip_comments(load(name))
    headings = re.findall(r"\\section\{(.+?)\}", tex)
    block = outline_chapter_block(CHAPTER_NUM[name]).lower()
    for sec in CHAPTERS[name]["sections"]:
        assert sec in headings, f"{name}: section '{sec}' missing"
        alias = sec.startswith("Unified Modelling") and "uml" in block
        term = CHAPTERS[name].get("outline_names", {}).get(sec, sec)
        assert term.lower() in block or alias, f"'{sec}' is not an OUTLINE section for chapter"


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_outline_figures_included_labelled_and_referenced(name):
    tex = strip_comments(load(name))
    lines = tex.splitlines()
    spec = CHAPTERS[name]
    for fig in spec["figures"]:
        assert f"figures/tikz/{fig}}}" in tex or f"figures/tikz/{fig}" in tex, \
            f"{name}: figure {fig} not \\input"
        assert f"\\label{{fig:{fig}}}" in tex, f"{name}: \\label{{fig:{fig}}} missing"
        refs = [i for i, l in enumerate(lines) if f"\\ref{{fig:{fig}}}" in l]
        assert refs, f"{name}: fig:{fig} never \\ref'd in text"
        label_line = next(i for i, l in enumerate(lines) if f"\\label{{fig:{fig}}}" in l)
        input_line = next(i for i, l in enumerate(lines) if f"figures/tikz/{fig}" in l)
        # figure should sit close to its first reference: within 30 source lines (the ch2
        # taxonomy figure follows a table, and the render places it on the next page)
        assert input_line - refs[0] <= 30, \
            f"{name}: fig:{fig} is {input_line - refs[0]} lines after its first \\ref"
        assert label_line >= input_line, f"{name}: label before input for {fig}"
        for needle in spec.get("captions", {}).get(fig, []):
            env = re.search(
                r"\\begin\{figure\}((?!\\end\{figure\}).)*?figures/tikz/" + re.escape(fig)
                + r"((?!\\end\{figure\}).)*\\end\{figure\}",
                tex, flags=re.S)
            assert env and needle.lower() in env.group(0).lower(), \
                f"{name}: caption of {fig} must say '{needle}'"
    for tab in spec["tables"]:
        assert f"\\label{{tab:{tab}}}" in tex, f"{name}: tab:{tab} missing"
        assert f"\\ref{{tab:{tab}}}" in tex, f"{name}: tab:{tab} never \\ref'd"


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_cite_keys_exist(name):
    tex = strip_comments(load(name))
    keys = []
    for group in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex):
        keys += [k.strip() for k in group.split(",") if k.strip()]
    if CHAPTERS[name].get("requires_cites", True) is False:
        return
    assert keys, f"{name}: no citations found (chapter should cite sources)"
    missing = sorted(set(k for k in keys if k not in BIB_KEYS))
    assert not missing, f"{name}: cite keys not in references.bib: {missing}"


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_labels_unique_and_ref_targets_defined(name):
    tex = strip_comments(load(name))
    labels = label_defs(tex)
    assert len(labels) == len(set(labels)), f"{name}: duplicate labels"
    everywhere = set()
    for f in CHAPTERS_DIR.glob("*.tex"):
        everywhere |= set(label_defs(strip_comments(f.read_text(encoding="utf-8"))))
    refs = set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", tex))
    for r in refs:
        assert r in everywhere, f"{name}: \\ref{{{r}}} has no label in any chapter"


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_forbidden_claims(name):
    raw = strip_comments(load(name))
    hits = []
    for label, pattern, flags in FORBIDDEN:
        for m in re.finditer(pattern, raw, flags):
            line = raw[: m.start()].count("\n") + 1
            ctx = raw[max(0, m.start() - 60): m.end() + 60].replace("\n", " ")
            if label == "Van Loan as our method":
                # allowed only as the general d > 1 method, explicitly not needed for d = 1
                wide = raw[max(0, m.start() - 250): m.end() + 150]
                if re.search(r"not needed|d\s*>\s*1|greater than one", wide):
                    continue
            before = raw[max(0, m.start() - 12): m.start()]
            if re.search(r"\b(not|No|no|never)\s+(an?\s+)?$", before):
                continue
            # negated within the same sentence, e.g. "this study does not claim that practice slows decay"
            sent_start = max(raw.rfind(". ", 0, m.start()), 0)
            if re.search(r"\b(not|No|no|never|nor|neither)\b", raw[sent_start: m.start()]):
                continue
            hits.append(f"line {line} [{label}]: ...{ctx}...")
    assert not hits, f"{name} forbidden claims:\n" + "\n".join(hits)


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_attributed_claims(name):
    raw = strip_comments(load(name))
    problems = []
    for para in paragraphs(raw):
        for trigger, marker, label in ATTRIBUTED:
            if re.search(trigger, para, re.I) and not re.search(marker, para, re.I):
                problems.append(f"{label}: {para.strip()[:120]}...")
    assert not problems, f"{name}: unattributed claim(s):\n" + "\n".join(problems)


def facts_has(number):
    """True if the number appears in FACTS, also in the leading-zero-free table form (.266)."""
    variants = {number}
    if number.startswith("0."):
        variants.add(number[1:])
    return any(
        re.search(rf"(?<![\d.]){re.escape(v)}(?!\d)", FACTS) for v in variants
    )


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_numbers_match_facts(name):
    raw = strip_comments(load(name))
    raw = re.sub(r"\d+(?:\.\d+)?\s*(?:cm|mm|pt|in|em)\b", "", raw)  # column widths, rules
    whitelist = CHAPTERS[name]["number_whitelist"]
    found = set()
    for m in NUM_DECIMAL.finditer(raw):
        found.add(m.group(0).lstrip("+\u2212-"))
    for m in NUM_GROUPED.finditer(raw):
        found.add(m.group(0))
    bad = sorted(n for n in found if n not in whitelist and not facts_has(n))
    assert not bad, f"{name}: numbers not found in FACTS.md: {bad}"


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_chapter_specific_claims(name):
    """Rules that need paragraph context (HOUM, HLR loss, validation language, verify notes)."""
    raw = strip_comments(load(name))
    problems = []
    for para in paragraphs(raw):
        flat = para.replace("\n", " ")
        for line in para.splitlines():
            if re.search(r"HOUM|Zhou", line) and re.search(
                    r"variational|mean-field|Gibbs|MCMC|Kalman|posterior|sampl", line, re.I):
                problems.append("HOUM line names an inference method: " + line.strip()[:100])
        if re.search(r"Settles and Meeder|Settles \\& Meeder", flat) and re.search(
                r"logistic loss", flat, re.I):
            problems.append("HLR loss misstated as logistic (paper: L2 squared loss, AdaGrad): "
                            + flat[:100])
        for m in re.finditer(r"validat(?!ion)\w*", flat, re.I):
            ctx = flat[max(0, m.start() - 90): m.end() + 40]
            if not re.search(r"\bnot\b|\bnone\b|\bneither\b|\bno\b", ctx, re.I):
                problems.append("'validate' without negation: ..." + ctx + "...")
        for m in re.finditer(r"marked for verif\w*|must verify|for verification", flat):
            problems.append("verification note in PDF text (FACTS BIB POLICY): ..."
                            + flat[max(0, m.start() - 60): m.end() + 30] + "...")
    assert not problems, f"{name}:\n" + "\n".join(problems)


def table_block(tex, label):
    m = re.search(r"\\begin\{table\}((?!\\end\{table\}).)*?\\label\{" + re.escape(label)
                  + r"\}((?!\\end\{table\}).)*\\end\{table\}", tex, flags=re.S)
    assert m, f"table {label} not found"
    return m.group(0)


def test_ch3_event_table_matches_code():
    """Table tab:events must list exactly the columns make_split returns (split.py)."""
    tex = strip_comments(load("ch3_dataset.tex"))
    code = (FSRS_BENCH / "split.py").read_text(encoding="utf-8")
    cols_src = re.search(r"columns = \[(.*?)\]", code, flags=re.S).group(1)
    code_cols = re.findall(r'"(\w+)"', cols_src)
    block = table_block(tex, "tab:events")
    doc_cols = re.findall(r"^\s*\\texttt\{(\w+)\}", block.replace("\\_", "_"), flags=re.M)
    assert len(code_cols) == 14, code_cols
    assert sorted(doc_cols) == sorted(code_cols), \
        f"event table columns differ from split.py: doc={sorted(set(doc_cols)^set(code_cols))}"


def test_ch3_functions_named_in_requirements_exist():
    tex = strip_comments(load("ch4_system.tex"))
    block = table_block(tex, "tab:functional")
    names = set(re.findall(r"\\texttt\{(\w+)\((?:[^)]*)\)\}", block))
    src = "\n".join(p.read_text(encoding="utf-8") for p in FSRS_BENCH.glob("*.py"))
    src += "\n".join(p.read_text(encoding="utf-8") for p in (FSRS_BENCH / "models").glob("*.py"))
    missing = sorted(n for n in names if not re.search(rf"def {n}\(", src))
    assert names, "no function names found in FR table"
    assert not missing, f"functions named in Table 3.1 but not defined: {missing}"


def test_ch3_no_unreleased_model_variant():
    """Chapters 3 and 4 and the TikZ figures describe the reported pipeline only and do not name the v2 module (it is described in Chapters 5 to 6)."""
    texts = [load("ch3_dataset.tex"), load("ch4_system.tex")] + [p.read_text(encoding="utf-8")
                                        for p in (ROOT / "figures" / "tikz").glob("tk_*.tex")]
    for t in texts:
        assert not re.search(r"OursV2|ours_v2|ours-v2", t, re.I)


def test_ch3_layer4_inputs_consistent():
    """Layer 4 reads the predictions and the event table (text), so the DFD text cannot say
    the predictions are the only input to evaluation."""
    tex = strip_comments(load("ch4_system.tex"))
    flat = re.sub(r"\s+", " ", tex)
    assert not ("reads the predictions together with the event table" in flat
                and "the only input to process 5.0" in flat), \
        "Layer 4 is described as reading the event table (Sec. 3.2) and as taking only predictions (Sec. 3.3)"


def test_ch3_test_counts_match_code():
    """NFR2 and Ch1 use the macro \\NumBenchTests; its value must equal the pipeline tests
    pytest collects in fsrs_benchmark/tests, (Phase 6: v2, v3 and the GBDT are now reported, so their tests count)."""
    config = (ROOT / "config.tex").read_text(encoding="utf-8")
    macro = re.search(r"\\newcommand\{\\NumBenchTests\}\{(\d+)\}", config)
    assert macro, "\\NumBenchTests not defined in config.tex"
    n_macro = int(macro.group(1))
    for name in ("ch1_introduction.tex", "ch4_system.tex"):
        assert "\\NumBenchTests" in load(name), f"{name} must use the macro, not a literal count"
    out = subprocess.run(
        [str(VENV_PY), "-m", "pytest", "--collect-only", "-q", "tests"],
        cwd=FSRS_BENCH, capture_output=True, text=True, timeout=600)
    collected = re.search(r"(\d+) tests? collected", out.stdout + out.stderr)
    assert collected, "could not collect fsrs_benchmark tests"
    n_all = int(collected.group(1))
    assert n_macro == n_all, f"\\NumBenchTests is {n_macro}; pytest collects {n_all} pipeline tests"


def test_ch3_diagnostics_test_count_matches_code():
    tex = strip_comments(load("ch4_system.tex"))
    m = re.search(r"model\\_diagnostics\}? package has (\d+) test functions", tex)
    assert m, "model_diagnostics test count not found in NFR2"
    n_defs = sum(len(re.findall(r"^\s*def test_", p.read_text(encoding="utf-8"), flags=re.M))
                 for p in (ROOT.parent / "model_diagnostics").glob("test_*.py"))
    assert int(m.group(1)) == n_defs, f"NFR2 says {m.group(1)}; model_diagnostics defines {n_defs}"


@pytest.mark.parametrize("name", list(CHAPTERS))
def test_cognitive_papers_all_cited(name):
    if name != "ch2_literature.tex":
        pytest.skip("cognitive section only in chapter 2")
    raw = strip_comments(load(name))
    sec = raw[raw.index("\\section{Cognitive-Science Evidence}"):
              raw.index("\\section{Comparative Summary}")]
    for key in COGNITIVE_KEYS:
        assert f"{{{key}}}" in sec, f"{key} not cited in the cognitive-science section"


def test_build_clean(build):
    assert build.returncode == 0, build.stdout[-3000:] + build.stderr[-1000:]
    log = (ROOT / "main.log").read_text(encoding="utf-8", errors="replace")
    errors = re.findall(r"^! .*$", log, flags=re.M)
    assert not errors, f"LaTeX errors: {errors[:5]}"
    undefined = re.findall(r"(Reference|Citation) `[^']*' on page \d+ undefined", log)
    undefined += re.findall(r"LaTeX Warning: (?:Reference|Citation) .* undefined", log)
    assert not undefined, f"undefined refs/cites: {undefined[:5]}"
    assert "Label(s) may have changed" not in log, "rerun needed (labels changed)"


# ---------------------------------------------------------------- Chapter 4 (Phase 4 verifier)

def ch4_tex():
    return strip_comments(load("ch5_algorithms.tex"))


def ch4_flat():
    return re.sub(r"\s+", " ", ch4_tex())


def test_ch4_equation_labels_present():
    tex = ch4_tex()
    needed = ["ou-sde", "ou-var", "ou-recursion", "phi", "q", "C", "rate", "mu", "hier",
              "logistic", "obs", "pg-identity", "pseudo", "pg-series", "pg-mean",
              "ffbs-a", "ffbs-R", "ffbs-K", "ffbs-m", "ffbs-J", "ffbs-H", "resid", "resid-reg",
              "prec", "tau", "S", "lam-target", "sigma2", "probit", "pred-update", "pred-avg",
              "rhat", "ess"]
    missing = [e for e in needed if f"\\label{{eq:{e}}}" not in tex]
    assert not missing, f"ch4 equations without labels: {missing}"


def test_ch4_constants_match_code():
    """Numeric settings stated in the chapter must equal the defaults in the real code."""
    dyn = (ROOT.parent / "AnkiFirstRun" / "dynamic_retention_dt.py").read_text(encoding="utf-8")
    pg = (ROOT.parent / "pg_sampler.py").read_text(encoding="utf-8")
    tex = ch4_tex()
    flat = ch4_flat()
    pairs = [
        ("n_terms=200" in pg, "L = 200" in tex, "PG series length 200"),
        ("sigma2_prior=(2.0, 0.5)" in dyn, "IG}(2, 0.5)" in tex, "sigma^2 prior IG(2, 0.5)"),
        ("tau2_prior=(2.0, 1.0)" in dyn, "IG}(2, 1)" in tex, "tau^2 prior IG(2, 1)"),
        ("loglam_prior=(np.log(0.05), 1.5)" in dyn, "1.5^2" in tex, "log-lambda prior sd 1.5"),
        ("lam_bounds=(1e-4, 20.0)" in dyn, "(10^{-4}, 20)" in tex, "lambda bounds"),
        ("dt_bounds=(1e-2, 365.0)" in dyn, "[0.01, 365]" in flat, "gap clip [0.01, 365]"),
        ("n_mh=5" in dyn, "five" in flat.lower() or "Five" in flat, "five MH proposals"),
        ("kappa_prior_sd=1.0" in dyn, "\\mathcal N(0,1)" in tex, "kappa prior N(0,1)"),
        ("init_state_var=1.0" in dyn, "q_{n,1}=1" in tex.replace(" ", "")
         or "q_{n,1} = 1" in tex, "first-review variance 1"),
        ("max_draws=100" in dyn, re.search(r"[GS] \\le 100", tex) is not None, "at most 100 draws"),
        ("1e-12" in dyn, "10^{-12}" in tex, "variance floor 1e-12"),
        ("- 0.3)" in dyn, "30\\%" in tex, "30 percent acceptance target"),
    ]
    bad = [label for code_ok, chap_ok, label in pairs if not (code_ok and chap_ok)]
    assert not bad, f"ch4 constants differ from code or are not stated: {bad}"


def test_ch4_sweep_order_matches_code_and_algorithm():
    dyn = (ROOT.parent / "AnkiFirstRun" / "dynamic_retention_dt.py").read_text(encoding="utf-8")
    run = dyn[dyn.index("    def run("):dyn.index("    def fit(")]
    code_pos = [run.index(s) for s in ["_dyn()", "sample_pg1(", "self._ffbs(",
                                       "self._update_effects(", "self._update_lam_sigma2("]]
    assert code_pos == sorted(code_pos), "run() does not follow PG, FFBS, effects, lambda/sigma2"
    tex = ch4_tex()
    box = tex[tex.index("\\begin{algobox}{Metropolis-within-Gibbs sweep}"):
              tex.index("\\end{algobox}", tex.index("\\begin{algobox}{Metropolis-within-Gibbs sweep}"))]
    markers = [r"Draw \$\\omega", r"by FFBS", r"Draw \$b_0\$", r"inverse-gamma",
               r"Update \$\\log\\lambda\$", r"\$\\kappa\$ update|coefficient \$\\kappa\$ update|If the \$\\kappa\$ variant",
               r"Draw \$\\sigma\^2"]
    pos = []
    for m in markers:
        hit = re.search(m, box)
        assert hit, f"algobox step not found: {m}"
        pos.append(hit.start())
    assert pos == sorted(pos), "algobox steps are not in the code's sweep order"


def test_ch4_mu_does_not_depend_on_lambda():
    """mu (Eq. mu) has no lambda in it; only phi and the variance depend on lambda."""
    assert "and $\\mu$ depend on $\\lambda$" not in ch4_flat(), \
        "Sec. 4.8 says mu depends on lambda; only phi (Eq. phi) does"


def test_ch4_N_has_one_meaning():
    flat = ch4_flat()
    defines_events = "total number of review events in the training data is $N$" in flat
    defines_transitions = re.search(r"\$N\$ is the number of transition terms", flat) is not None
    assert not (defines_events and defines_transitions), \
        "N is defined as all review events and also as the transition terms (first reviews excluded)"


def test_ch4_K_symbol_not_reused():
    tex = ch4_tex()
    assert not ("K_{n,t}" in tex and "K = 200" in tex), \
        "K is the Kalman gain K_{n,t} and also the PG series length K = 200"


def test_ch4_warm_and_cold_start_documented():
    """Code: a warm card starts from psi_last with variance P = 0; a cold card is prior-only at every review."""
    text = ch4_flat()
    assert re.search(r"zero variance|variance zero|P\s*=\s*0|point mass", text), \
        "the warm-start variance (P = 0 at psi_last) is not stated"
    assert re.search(r"every review|each review", text), \
        "the cold-start prior-only rule is not stated as applying at every test review"


def test_ch4_complexity_seconds_match_facts():
    m = re.search(r"takes about (\d+) seconds", ch4_flat())
    assert m, "per-sweep time not found in Sec. Complexity"
    assert 13.5 <= int(m.group(1)) <= 15.5, \
        f"per-sweep time is {m.group(1)} s; FACTS 4.7 gives about 14-15 s (13.8 s in the benchmark fit)"


# ---------------------------------------------------------------- Chapter 5 (Phase 5 verifier)

BENCH = ROOT.parent / "fsrs_benchmark"
SAMPLER_SRC = ROOT.parent / "AnkiFirstRun" / "dynamic_retention_dt.py"
PG_SRC = ROOT.parent / "pg_sampler.py"


def ch5_tex():
    return strip_comments(load("ch7_axiom.tex"))


def ch5_listings():
    """(file path, firstline, lastline, firstnumber, caption-claimed range, linerange) per \\lstinputlisting.

    `linerange={a-b,c-d}` (if present) selects the printed lines; firstline/lastline bound the listing.
    Paths are relative to the blackbook directory."""
    out = []
    for m in re.finditer(r"\\lstinputlisting\[(?P<opts>.*?)\]\{(?P<path>[^}]+)\}", ch5_tex(), flags=re.S):
        opts = m.group("opts")
        first = int(re.search(r"firstline=(\d+)", opts).group(1))
        last = int(re.search(r"lastline=(\d+)", opts).group(1))
        firstnum = int(re.search(r"firstnumber=(\d+)", opts).group(1))
        cap = re.search(r"lines (\d+) to (\d+)", opts)
        lr = re.search(r"linerange=\{([^}]*)\}", opts)
        ranges = [tuple(int(x) for x in r.split("-")) for r in lr.group(1).split(",")] if lr else [(first, last)]
        out.append((m.group("path"), first, last, firstnum, cap, ranges))
    return out


def ch5_listing_chunks():
    """Each listing: the \\ListingCaption line and the \\lstinputlisting blocks after it, up to the next listing or section."""
    tex = ch5_tex()
    chunks = re.split(r"(?=\\ListingCaption\{)", tex)[1:]
    return [re.split(r"\\section\{", c)[0] for c in chunks]


def test_ch5_listing_ranges_are_exact():
    """Each listing is a \\ListingCaption line followed by one or more \\lstinputlisting blocks. For each listing:
    the caption names the whole source range; every block's firstnumber equals its firstline; the first
    block starts at a def or decorator and the last ends at a return; the gap between two blocks is exactly
    the docstring (lines 19-22) and is marked in the chapter; the caption carries a label for \\ref."""
    chunks = ch5_listing_chunks()
    assert len(chunks) == 3, f"expected 3 listings (ListingCaption), found {len(chunks)}"
    got = set()
    for ch in chunks:
        blocks = [(m.group(4), int(m.group(1)), int(m.group(2)), int(m.group(3))) for m in re.finditer(
            r"\\lstinputlisting\[firstline=(\d+), lastline=(\d+), firstnumber=(\d+)\]\{([^}]+)\}", ch)]
        assert blocks, "listing caption without a \\lstinputlisting block"
        for path, a, b, n in blocks:
            assert n == a, f"firstnumber {n} != firstline {a} in {path}"
        cap = re.search(r"copied verbatim(?: from \\texttt\{([^}]+)\})? \(lines (\d+) (?:to|\u2013|--|-) (\d+)\)", ch)
        assert cap, "listing caption does not state its line range"
        assert re.search(r"\\label\{lst:\w+\}", ch), "listing caption has no label for \\ref"
        cap_range = (int(cap.group(2)), int(cap.group(3)))
        first_all, last_all = blocks[0][1], blocks[-1][2]
        assert cap_range == (first_all, last_all), f"caption says {cap_range}, listing uses {(first_all, last_all)}"
        src_path = (ROOT / blocks[0][0]).resolve()
        fname = src_path.name
        if cap.group(1):  # the caption may name the file; if it does, it must be the file the listing includes
            assert Path(cap.group(1).replace("\\allowbreak", "").replace("\\_", "_").replace(" ", "")).name == fname, \
                f"caption names {cap.group(1)}, listing includes {fname}"
        src_lines = src_path.read_text(encoding="utf-8").splitlines()
        if len(blocks) == 2:
            b1, a2 = blocks[0][2], blocks[1][1]
            gap = list(range(b1 + 1, a2))
            assert gap == [19, 20, 21, 22], f"omitted lines {gap} are not the docstring 19-22"
            assert src_lines[18].strip().startswith('"""') and src_lines[21].strip() == '"""', \
                "lines 19-22 are not the docstring"
            assert "docstring omitted (lines 19--22)" in ch, "chapter does not mark the omitted docstring"
        head, tail = src_lines[first_all - 1], src_lines[last_all - 1]
        assert re.match(r"^\s*(@|def )", head), f"{fname}:{first_all} is not a def or decorator: {head!r}"
        assert re.match(r"^\s*return\b", tail), f"{fname}:{last_all} is not a return: {tail!r}"
        got.add((fname, tuple((a, b) for _, a, b, _ in blocks)))
    expect = {
        ("dynamic_retention_dt.py", ((17, 18), (23, 89))),   # FFBS kernel
        ("dynamic_retention_dt.py", ((185, 192),)),          # _dyn
        ("pg_sampler.py", ((45, 67),)),                      # sample_pg1
    }
    assert got == expect, f"listings differ from the expected set: {sorted(got)}"


def test_ch5_listing_text_is_not_retyped():
    """Listings are included with \\lstinputlisting, so the kernel and sampler bodies must not be typed out again."""
    tex = ch5_tex()
    for needle in ["def _ffbs_step_numba", "def sample_pg1", "def _dyn(self)"]:
        assert needle not in tex, f"{needle} is typed out in the chapter instead of included"


def test_ch5_module_names_and_functions_exist():
    """Every module path and function named in the modules table exists in the code."""
    block = table_block(ch5_tex(), "tab:modules")
    flat = block.replace("\\allowbreak", "")
    paths = re.findall(r"\\texttt\{((?:AnkiFirstRun/)?(?:fsrs\\_benchmark/|models/)?[\w\\/]+\.py)\}", flat)
    paths = [p.replace("\\_", "_") for p in paths]
    assert paths, "no module paths found in tab:modules"
    code = "\n".join(p.read_text(encoding="utf-8") for p in
                     list(BENCH.rglob("*.py")) + list(ROOT.parent.glob("AnkiFirstRun/*.py")) + [PG_SRC])
    for path in paths:
        leaf = path.split("/")[-1]
        cands = list(BENCH.rglob(leaf)) + list(ROOT.parent.glob(f"**/{leaf}"))
        assert any(c.is_file() for c in cands), f"module {path} not found in the repository"
    names = set()
    for row in re.findall(r"^\s*\\texttt\{[^\n]*\n?[^\n]*$", block, flags=re.M):
        names |= set(re.findall(r"\\texttt\{(\w+)\}", row))
    names -= {"fsrs_benchmark", "AnkiFirstRun"}
    missing = sorted(n for n in names if not re.search(rf"(def|class) {n}\b", code))
    assert not missing, f"functions named in tab:modules but not defined: {missing}"


def test_ch5_uses_macro_and_no_stale_counts():
    tex = ch5_tex()
    assert "\\NumBenchTests{}" in tex, "test count must come from \\NumBenchTests"
    for bad in ["276", "260", "367", "349 tests"]:
        assert not re.search(rf"(?<![\d.]){bad}(?!\d)", tex), f"stale or literal test count {bad} in Chapter 5"


def test_ch5_no_unreleased_model():
    tex = ch5_tex()
    # Phase 6: v2 and v3 are reported; only the unreleased research variants must stay out.
    assert not re.search(r"ours_v4|OursV4|stack", tex), "unreleased variant in Chapter 5"


def test_ch5_named_test_files_exist():
    """Every test file named in the text exists, in fsrs_benchmark/tests or model_diagnostics."""
    tex = ch5_tex().replace("\\allowbreak", "").replace("\\_", "_")
    named = set(re.findall(r"texttt\{(test_[\w]+\.py)\}", tex))
    named |= set(re.findall(r"\b(test_[a-z0-9_]+\.py)\b", tex))
    existing = {p.name for p in (BENCH / "tests").glob("test_*.py")}
    existing |= {p.name for p in (ROOT.parent / "model_diagnostics").glob("test_*.py")}
    missing = sorted(n for n in named if n not in existing)
    assert named, "no test files named in Chapter 5"
    assert not missing, f"test files named in Chapter 5 but not in the repository: {missing}"


def test_ch5_named_tests_exist_in_their_files():
    """The functions the text names must exist in the files it names."""
    checks = {
        "test_fit_does_not_see_test_labels": BENCH / "tests" / "test_run_verify.py",
        "test_parallel_predict_matches_serial": BENCH / "tests" / "test_fsrs_parallel.py",
        "test_paired_bootstrap_speed_30k_events": BENCH / "tests" / "test_metrics.py",
        "test_sampler_receives_only_train_rows": BENCH / "tests" / "test_ours_verify.py",
        "test_own_and_later_outcomes_do_not_move_p": BENCH / "tests" / "test_ours_verify.py",
    }
    for fn, path in checks.items():
        assert re.search(rf"def {fn}\(", path.read_text(encoding="utf-8")), f"{fn} not in {path.name}"


def test_ch5_diagnostic_test_count_matches_code():
    tex = ch5_tex()
    m = re.search(r"contain (\d+) test functions", tex)
    assert m, "model_diagnostics test-function count not stated in Testing Strategy"
    n = sum(len(re.findall(r"^\s*def test_", p.read_text(encoding="utf-8"), flags=re.M))
            for p in (ROOT.parent / "model_diagnostics").glob("test_*.py"))
    assert int(m.group(1)) == n, f"chapter says {m.group(1)}; model_diagnostics defines {n}"

def test_ch5_listed_source_has_no_forbidden_claims():
    """The listings are printed in the report, so every printed source line must pass the FALSE-claim scan."""
    hits = []
    for path, first, last, _, _, ranges in ch5_listings():
        file = (ROOT / path).resolve()
        lines = file.read_text(encoding="utf-8").splitlines()
        for a, b in ranges:
            for ln_no in range(a, b + 1):
                line = lines[ln_no - 1]
                for label, pattern, flags in FORBIDDEN:
                    if re.search(pattern, line, flags):
                        hits.append(f"{file.name}:{ln_no} [{label}] {line.strip()[:80]}")
    assert not hits, "forbidden claims inside listed source (printed in the report):\n" + "\n".join(hits)


def test_ch5_listings_printed_in_full():
    """The rendered PDF must show every printed line of the FFBS listing (the last line, return psi, included)."""
    res = subprocess.run(["pdftotext", str(ROOT / "main.pdf"), "-"], capture_output=True,
                         text=True, errors="replace", timeout=120)
    assert res.returncode == 0
    text = res.stdout
    assert "return psi" in text, "FFBS listing is cut off in the PDF: 'return psi' (line 89) is not printed"
    assert "return omega" in text and "return phi, q" in text


def test_no_text_beyond_right_margin():
    """Every word on every page ends inside the right margin (1 in = 523 pt right edge, small tolerance)."""
    res = subprocess.run(["pdftotext", "-bbox", str(ROOT / "main.pdf"), "-"], capture_output=True,
                         text=True, errors="replace", timeout=300)
    page, offenders = 0, []
    for line in res.stdout.splitlines():
        if line.lstrip().startswith("<page "):
            page += 1
        m = re.search(r'xMax="([\d.]+)".*>([^<]*)</word>', line)
        if m and float(m.group(1)) > 530:
            offenders.append(f"p{page}: {m.group(2)} ({float(m.group(1)):.0f} pt)")
    assert not offenders, "text beyond the right margin:\n" + "\n".join(offenders[:10])


# ------------------------------------------- Chapter 6 (6.1-6.3): tables and claims

def ch6_tex():
    return strip_comments(load("ch6_metrics.tex"))


def _cell_num(cell):
    c = cell.replace("\\textbf{", "").replace("}", "").replace("$", "").replace("\\,", "")
    c = c.replace("+", "").replace("−", "-").strip()
    return float(c)


def ch6_numeric_rows(label):
    """Rows of a table whose cells after the first are numbers (header rows are skipped)."""
    block = table_block(ch6_tex(), label)
    out = []
    for line in block.splitlines():
        s = line.strip()
        if "&" not in s or not s.endswith("\\\\"):
            continue
        cells = [c.strip() for c in s[:-2].split("&")]
        try:
            vals = [_cell_num(c) for c in cells[1:]]
        except ValueError:
            continue
        out.append((cells[0], cells[1:], vals))
    return out


@pytest.mark.parametrize("label,cols", [
    ("tab:exp1-gap", ["min"] * 5),
    ("tab:exp2-gap", ["min"] * 5),
    ("tab:exp2-overall", ["min", "min", "max", "min", "min", "absmin"]),
])
def test_ch6_best_in_column_is_bold_and_only_it(label, cols):
    """Bold cells are exactly the best value in each column (lowest, highest, or closest to zero for bias)."""
    rows = ch6_numeric_rows(label)
    assert rows, f"no numeric rows in {label}"
    for j, rule in enumerate(cols):
        vals = [v[j] for _, _, v in rows]
        best = {"min": min(vals), "max": max(vals), "absmin": min(vals, key=abs)}[rule]
        for name, cells, v in rows:
            bold = "\\textbf" in cells[j]
            is_best = round(v[j], 6) == round(best, 6) if rule != "absmin" else \
                round(abs(v[j]), 6) == round(abs(best), 6)
            assert bold == is_best, f"{label} col {j} row '{name}': bold={bold}, best={best}"


def ch6_interval(cell):
    s = cell.replace("\\ ", "").replace("$", "").replace("^{*}", "").replace("−", "-")
    m = re.search(r"\[\s*([+\-]?\d+\.\d+)\s*,\s*([+\-]?\d+\.\d+)\s*\]", s)
    assert m, f"no interval in {cell!r}"
    return float(m.group(1)), float(m.group(2)), "*" in cell


@pytest.mark.parametrize("label", ["tab:exp1-paired", "tab:exp1-ablation"])
def test_ch6_asterisk_iff_interval_excludes_zero(label):
    block = table_block(ch6_tex(), label)
    checked = 0
    for line in block.splitlines():
        if "&" not in line or not re.search(r"\[\s*[+\-\u2212]?\d", line):
            continue
        cells = [c.strip() for c in line.strip()[:-2].split("&")]
        lo, hi, star = ch6_interval(cells[-1])
        excludes = lo > 0 or hi < 0
        assert star == excludes, f"{label}: '{cells[0]}' asterisk={star}, interval [{lo}, {hi}]"
        checked += 1
    assert checked >= 3, label


def test_ch6_paired_table_bold_is_most_favourable():
    block = table_block(ch6_tex(), "tab:exp1-paired")
    rows = []
    for line in block.splitlines():
        if "&" in line and line.strip().endswith("\\\\") and "[" in line:
            cells = [c.strip() for c in line.strip()[:-2].split("&")]
            rows.append((cells[0], _cell_num(cells[1])))
    assert len(rows) == 5, rows
    best = min(rows, key=lambda r: r[1])[0]
    bold_rows = [line.strip().split("&")[0].strip() for line in block.splitlines()
                 if "\\textbf" in line and "&" in line]
    assert bold_rows == [best], (bold_rows, best)


def test_ch6_significant_only_with_ci_excluding_zero():
    """Every positive use of 'significant' in 6.1-6.3 sits in a paragraph that states an interval excluding zero."""
    for para in paragraphs(ch6_tex()):
        flat = " ".join(para.split())
        for m in re.finditer(r"\bsignificant", flat):
            if re.search(r"\bnot\s+$", flat[max(0, m.start() - 6): m.start()]):
                continue
            assert re.search(r"exclud|entirely|interval", flat), \
                "'significant' without an interval statement: " + flat[:160]


def test_ch6_exp2_fsrs_optimised_is_best_and_ours_third_on_log_loss_text():
    """The text says FSRS-6 (optimised) is best on every metric, and ours ranks third on log loss."""
    tex = " ".join(ch6_tex().split())
    assert "best model on every metric in the table" in tex
    assert "ranks third on log loss (0.422)" in tex


# text width: A4 (210 mm) minus left 1.5 in and right 1 in (preamble.tex geometry) = 146.5 mm
TEXTWIDTH_CM = 14.65
ALLOWED_WIDTHS = {"\\textwidth", "0.8\\textwidth"}


def test_ch6_image_widths_fit_text_block():
    """Every figure width in ch6 is \\textwidth, 0.8\\textwidth, or an absolute width in cm that fits the text block."""
    tex = ch6_tex()
    widths = re.findall(r"\\includegraphics\[width=([^\]]+)\]", tex)
    assert widths, "no figures found in ch6"
    bad = []
    for w in widths:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)cm", w)
        if w in ALLOWED_WIDTHS:
            continue
        if m and float(m.group(1)) <= TEXTWIDTH_CM:
            continue
        bad.append(w)
    assert not bad, f"figure widths not allowed or overflowing the text block: {bad}"


# Claims the evidence does not support (checked against the per-user quartile analysis of
# results/duolingo_full/predictions.parquet: per-event gain over LagLogit is largest for the lightest users).
CH6_FORBIDDEN_PHRASES = [r"concentrated in heavy users", r"comes from users with many reviews",
                         r"aggregate gain comes from", r"gain.{0,30}users with many"]


def test_ch6_no_unsupported_heavy_user_claim():
    flat = " ".join(ch6_tex().split())
    for pat in CH6_FORBIDDEN_PHRASES:
        assert not re.search(pat, flat, re.I), f"unsupported claim matches /{pat}/"


# ------------------------------------------- Task 5.3: abstract, appendices, bibliography

def abstract_tex():
    return strip_comments(load("abstract.tex"))


def test_abstract_numbers_match_facts():
    """The approved plain abstract (teammate format, 2026-11-22) quotes no decimal figure except those in FACTS."""
    tex = abstract_tex()
    for num in re.findall(r"(?<![\w.])\d+\.\d+(?![\d])", tex):
        assert facts_has(num), f"abstract number {num} not in FACTS"
    assert "FACTS" not in tex


def test_abstract_forbidden_and_hedged():
    raw = abstract_tex()
    for label, pattern, flags in FORBIDDEN:
        assert not re.search(pattern, raw, flags), f"abstract forbidden claim: {label}"
    flat = " ".join(raw.split())
    # wording of the approved plain abstract: the Bayesian results are provisional because the sampler did not fully converge
    assert "provisional" in flat and "did not fully converge" in flat


def test_abstract_fits_one_page():
    """The abstract is on one page: the page holding its title also holds its keywords, and contents follow."""
    pages = []
    res = subprocess.run(["pdftotext", "-layout", str(ROOT / "main.pdf"), "-"],
                         capture_output=True, text=True, errors="replace", timeout=300)
    pages = res.stdout.split("\f")
    hit = [i for i, t in enumerate(pages) if "ABSTRACT" in t and "Keywords" in t]
    assert len(hit) == 1, f"abstract found on {len(hit)} pages"
    assert "Keywords" in pages[hit[0]], "keywords spill onto another page"
    assert "Contents" in pages[hit[0] + 1], "abstract page is not followed by the contents"


def appendix_tex():
    return strip_comments(load("appendices.tex"))


def _verbatim(label_text):
    m = re.search(r"\\begin\{verbatim\}(.*?)\\end\{verbatim\}", appendix_tex(), re.S)
    blocks = re.findall(r"\\begin\{verbatim\}(.*?)\\end\{verbatim\}", appendix_tex(), re.S)
    return [b for b in blocks if label_text in b]


def _parse_args(block):
    flat = block.replace("\\\n", " ")
    out = {}
    toks = flat.split()
    for i, t in enumerate(toks):
        if t.startswith("--"):
            key = t[2:]
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            out[key] = None if nxt.startswith("--") or nxt == "" else nxt
    return out


def test_appendix_a_duolingo_command_matches_run_info():
    (block,) = _verbatim("--run_name duolingo_full\n")  # Exp 3 block; Exp 4 block has run_name duolingo_final
    got = _parse_args(block)
    info = json.loads((AXIOM / "results" / "duolingo_full" / "run_info.json").read_text())["args"]
    expect = {"n_users": "0", "max_cards": "1000000000", "min_user_rows": "1", "iters": "2000",
              "burn": "1000", "thin": "10", "device": "auto", "seed": "0", "workers": "1",
              "run_name": "duolingo_full", "dataset": "duolingo",
              "duolingo_path": "data/duolingo/settles.acl16.learning_traces.13m.csv.gz"}
    for k, v in expect.items():
        assert got.get(k) == v, (k, got.get(k), v)
        assert str(info.get(k)) == v, (k, info.get(k), v)
    assert got["models"].split(",") == info["models"][:] or set(got["models"].split(",")) == set(info["models"])


def test_appendix_a_anki_command_matches_run_info():
    (block,) = _verbatim("--run_name full_u100_c1000\n")   # Exp 2 block (Exp 4 block ends _final)
    got = _parse_args(block)
    info = json.loads((AXIOM / "results" / "full_u100_c1000" / "run_info.json").read_text())["args"]
    for k in ("n_users", "max_cards", "seed", "iters", "burn", "workers", "run_name"):
        assert str(info[k]) == got[k], (k, info[k], got[k])


def test_appendix_c_defaults_match_code():
    src = (AXIOM / "fsrs_benchmark" / "models" / "dynamic_retention_gpu.py").read_text(encoding="utf-8")
    for pat in [r"sigma2_prior=\(2\.0, 0\.5\)", r"tau2_prior=\(2\.0, 1\.0\)",
                r"loglam_prior=\(np\.log\(0\.05\), 1\.5\)", r"lam_bounds=\(1e-4, 20\.0\)",
                r"kappa_prior_sd=1\.0", r"dt_bounds=\(1e-2, 365\.0\)", r"n_mh=5",
                r"max_draws=100"]:
        assert re.search(pat, src), f"code default not found: {pat}"
    tex = appendix_tex()
    for token in ["IG$(2, 0.5)$", "IG$(2, 1)$", "[0.01, 365]", "$\\lvert\\kappa\\rvert < 3$",
                  "$10^{-12}$", "200 terms", "$\\mathcal N(0, 100)$"]:
        assert token in tex, f"Appendix C lacks {token}"


def test_appendix_b_matches_metrics_csv():
    """Every value in Appendix B (both tables) equals metrics.csv to the printed precision."""
    A = pd.read_csv(AXIOM / "results" / "full_u100_c1000" / "metrics.csv")
    D = pd.read_csv(AXIOM / "results" / "duolingo_full" / "metrics.csv")
    MODEL = {"FSRS-6 (default)": "fsrs_default", "FSRS-6 (optimised)": "fsrs_opt", "HLR": "hlr",
             "Ours": "ours", "Ours (+$\\kappa$)": "ours_kappa", "Ours (GPU)": "ours_gpu",
             "LagLogit+$\\Delta t$": "laglogit"}
    GAP = {"overall": "overall", "1 d": "1d", "2--3 d": "2-3d", "4--14 d": "4-14d",
           "15--60 d": "15-60d", "61 d+": "61d+"}

    def num(s):
        return float(s.replace("$", "").replace("\\textbf{", "").replace("}", "")
                     .replace("\u2212", "-").replace("+", "").replace(",", "").strip())

    checked = 0
    for label, df in [("tab:appB-anki", A), ("tab:appB-duo", D)]:
        block = table_block(appendix_tex(), label)
        for line in block.splitlines():
            if "&" not in line or not line.strip().endswith("\\\\"):
                continue
            c = [x.strip() for x in line.strip()[:-2].split("&")]
            if len(c) < 9 or c[0] == "Model":
                continue
            model, gap = MODEL[c[0]], GAP[c[1]]
            if gap == "overall":
                sub = df[(df.model == model) & (df.scope == "overall")]
            else:
                sub = df[(df.model == model) & (df.scope == "gap") & (df.bin == gap)]
            r = sub.iloc[0]
            assert abs(num(c[2]) - float(r.n)) < 0.5, (label, c[0], c[1], "n")
            if c[2].replace(",", "") == "0":
                checked += 1
                continue
            for shown, true in [(c[3], r.log_loss), (c[4], r.brier), (c[5], r.auc),
                                (c[6], r.ece), (c[7], r.rmse_bins), (c[8], r.mean_bias)]:
                assert abs(num(shown) - float(true)) <= 5e-4 + 1e-9, (label, c[0], c[1], shown, true)
            checked += 1
    assert checked == 60, checked


def test_bibliography_every_entry_cited_and_no_nocite_star():
    bib = (ROOT / "references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited = set()
    for path in list(CHAPTERS_DIR.glob("*.tex")) + list(FRONT_DIR.glob("*.tex")) + [ROOT / "main.tex"]:
        t = strip_comments(path.read_text(encoding="utf-8"))
        assert "\\nocite{*}" not in t.replace(" ", ""), f"{path.name} still uses \\nocite{{*}}"
        for group in re.findall(r"\\(?:nocite|cite[a-zA-Z]*\*?)(?:\[[^\]]*\])*\{([^}]*)\}", t):
            cited |= {k.strip() for k in group.split(",") if k.strip()}
    assert len(keys) == 41, len(keys)   # 31 + 8 entries of FACTS 12 (Phase 6) + 2 later cited entries
    assert keys - cited == set(), f"uncited bib entries: {sorted(keys - cited)}"
    assert cited - keys == set(), f"cited but not in bib: {sorted(cited - keys)}"


FSRS_LOSS_PHRASE = re.compile(r"worse than (both )?(the )?(optimised |optimized )?FSRS-6|"
                              r"not favourable to the model against FSRS-6|does not predict better than",
                              re.I)


def test_fsrs_loss_statements_name_their_dataset():
    """A sentence that says the model loses to FSRS-6 must say on which benchmark (Anki or Duolingo)."""
    problems = []
    for name in ["ch1_introduction.tex", "ch2_literature.tex", "ch8_conclusion.tex"]:
        for para in paragraphs(strip_comments(load(name))):
            flat = " ".join(para.split())
            if FSRS_LOSS_PHRASE.search(flat) and not re.search(r"Anki|Duolingo|Experiment~?2|Experiment~?3", flat):
                problems.append(f"{name}: " + flat[:140])
    assert not problems, "FSRS-6 loss stated without a dataset:\n" + "\n".join(problems)


def test_appendix_exp4_commands_match_final_run_info():
    """Phase 6: the Experiment 4 commands match the recorded arguments of the two final runs."""
    (block,) = _verbatim("--run_name full_u100_c1000_final")
    flat = block.replace("\\\n", " ")
    for run, marker in (("full_u100_c1000_final", "--n_users 100"), ("duolingo_final", "--dataset duolingo")):
        info = json.loads((AXIOM / "results" / run / "run_info.json").read_text())["args"]
        cmd = [c for c in flat.split(".venv/bin/python -m fsrs_benchmark.run") if marker in c and f"--run_name {run}" in c]
        assert len(cmd) == 1, run
        got = _parse_args(cmd[0])
        for k in ("n_users", "max_cards", "seed", "iters", "burn", "run_name"):
            assert str(info[k]) == got[k], (run, k, info[k], got[k])
        assert set(got["models"].split(",")) == set(info["models"]), run
