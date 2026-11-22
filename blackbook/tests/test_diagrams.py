"""TikZ diagrams, Task 2.1 (DIAGRAMS.md items 1-9): files, labels, order, sizes, gallery build.

Visual checks (overlaps, arrows through text) are done by reading rendered PNGs, not here.
Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests/test_diagrams.py -q
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TIKZ = ROOT / "figures" / "tikz"
FACTS = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
PREAMBLE = (ROOT / "preamble.tex").read_text(encoding="utf-8")

TASK21 = [
    "tk_architecture", "tk_dfd0", "tk_dfd1", "tk_usecase", "tk_class",
    "tk_sequence", "tk_activity_sweep", "tk_event_pipeline", "tk_split_timeline",
]
TASK22 = [
    "tk_forgetting_curve", "tk_spaced_vs_massed", "tk_concept_overview", "tk_lit_timeline",
    "tk_leitner", "tk_taxonomy", "tk_dir_tree", "tk_module_deps", "tk_run_pipeline",
    "tk_test_pyramid", "tk_fsrs_vs_ours", "tk_roadmap",
]
TASK23 = [
    "tk_graphical_model", "tk_ou_paths", "tk_phi_q", "tk_kappa_rate", "tk_pg_logistic",
    "tk_ffbs", "tk_gibbs_flow",
]
TASK24 = ["tk_axiom_architecture"]   # Phase 8.3, Chapter 7 whole-system architecture
ALL = TASK21 + TASK22 + TASK23 + TASK24
MAX_H_PT = 18 * 72.27 / 2.54  # 18 cm in TeX points (1 pt = 1/72.27 in)


def plain(src: str) -> str:
    """Rough plain text of LaTeX source: keeps words, drops commands and braces.

    Greek letters and math are dropped, so use plain-text labels when matching.
    """
    s = re.sub(r"%.*", "", src)
    s = re.sub(r"\\allowbreak ?", "", s)     # line-break hints
    s = re.sub(r"\\ ", " ", s)               # control space
    s = re.sub(r"\\\\", " ", s)                 # line breaks
    s = re.sub(r"\\([&%_])", r"\1", s)          # escaped specials
    s = re.sub(r"\\[A-Za-z]+", "", s)           # commands (texttt, guillemotleft, mathrm ...)
    s = re.sub(r"[{}$~]", "", s)
    return re.sub(r"\s+", " ", s)


def src(name: str) -> str:
    return (TIKZ / f"{name}.tex").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def gallery_run():
    res = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "gallery.tex"],
        cwd=TIKZ, capture_output=True, text=True, timeout=900,
    )
    return res


# ---------- files ----------

@pytest.mark.parametrize("name", ALL)
def test_file_exists_and_is_bare_picture(name):
    text = src(name)
    assert any(t in text for t in ("\\begin{tikzpicture}", "\\begin{sequencediagram}",
                                   "\\begin{forest}")), name
    # one diagram per file, no float or caption wrapper (chapters add those)
    assert "\\begin{figure" not in text, name
    assert "\\caption" not in text, name


def test_styles_file_defines_shared_styles():
    text = (TIKZ / "styles.tex").read_text(encoding="utf-8")
    for key in ["box", "modelbox", "store", "decision", "actor", "arrow", "dashedarrow",
                "uml", "realize", "composition", "process", "entity", "dstore", "event",
                "hollowevent", "modulebox", "extlib", "lane"]:
        assert re.search(r"\b" + key + r"/\.(style|code)", text), key
    assert "{-{Stealth" in text or "-{Stealth" in text


def test_preamble_inputs_styles_once():
    assert PREAMBLE.count("figures/tikz/styles.tex") >= 1
    assert PREAMBLE.count("\\input{figures/tikz/styles.tex}") == 1


def test_model_colours_used_are_defined():
    names = set()
    for name in ALL:
        names |= set(re.findall(r"modelbox=(\w+)", src(name)))
        names |= set(re.findall(r"\b(fsrsopt|fsrsdef|hlr|ours|ourskappa|laglogit)!", src(name)))
    assert names, "expected at least one model colour in the diagrams"
    for c in names:
        assert re.search(r"\\definecolor\{" + c + r"\}", PREAMBLE), c


@pytest.mark.parametrize("name", ALL)
def test_min_font_not_smaller_than_footnotesize(name):
    text = src(name)
    assert not re.search(r"\\(scriptsize|tiny|fontsize)", text), name


# ---------- content (labels and numbers) ----------

LABELS = {
    "tk_architecture": [
        "1. Data ingestion", "2. Split and protocol", "3. Models", "4. Evaluation",
        "download_users", "load_user", "Event rules", "Per-user 80th-pct cutoff",
        "Card cap", "Scored-event filter", "One-step-ahead protocol",
        "FSRS-6 default", "FSRS-6 optimised", "HLR", "Ours (learned", "Ours (+",
        "Metrics", "Paired bootstrap", "Report", "metrics.csv",
        "anki-revlogs-10k (HF)", "events.parquet", "pred_*.parquet",
    ],
    "tk_dfd0": [
        "0. Retention Benchmark System", "Researcher", "Hugging Face dataset",
        "Spaced-repetition app (future)", "config / CLI args", "revlogs",
        "predictions & report", "recall probabilities",
    ],
    "tk_dfd1": [
        "1.0 Download & clean", "D1 raw revlogs", "2.0 Split", "D2 events.parquet",
        "3.0 Fit models (train)", "D3 fitted params / posterior draws",
        "4.0 Predict scored events", "D4 pred_*.parquet", "5.0 Evaluate & report",
        "report.md, metrics.csv", "Researcher", "Hugging Face dataset",
    ],
    "tk_usecase": [
        "Benchmark & Retention Model", "Researcher", "Dataset Provider",
        "Learner App (future)", "Download data", "Build event table & split",
        "Fit model", "Run MCMC diagnostics", "Evaluate & compare models",
        "Generate report", "Resume interrupted run", "Predict recall probability",
        "extend",
    ],
    "tk_class": [
        "interface", "Model", "fit(events)", "predict(events)",
        "FSRSModel", "optimize", "n_workers",
        "HLRModel", "lrate", "l2wt",
        "OursModel", "use_kappa", "iters", "burn", "thin", "seed", "max_draws",
        "LagLogitModel", "use_dt",
        "DynamicRetentionModelDT", "lam, sigma2, kappa, b0, alpha, beta, gamma, tau2",
        "run()", "_ffbs()", "_update_effects()", "_update_lam_sigma2()", "predict()",
        "sample_pg1", "pg_sampler", "_ffbs_step_numba", "uses",
    ],
    "tk_sequence": [
        "Researcher", "run.py", "data/split", "Model", "metrics/report",
        "run(args)", "load events", "make split", "for each model key",
        "make model", "fit(train)", "predict(scored)", "save pred_<key>.parquet",
        "build report", "metrics.csv, paired.csv, report.md", "--resume",
    ],
    "tk_activity_sweep": [
        "_dyn", "Draw", "PG(1,", "FFBS: draw", "Gaussian draws", "Inverse-Gamma draws",
        "Metropolis--Hastings on", "use", "MH on", "Inverse-Gamma draw",
        "burn-in and on thin step?", "Store draw", "more iterations?",
    ],
    "tk_event_pipeline": [
        "Raw revlog rows", "Drop rating 0", "manual reschedules", "Keep state 4",
        "filtered-deck reviews", "Drop cards whose first kept review is not new",
        "Recompute gaps", "elapsed_days", "dt_days", "Label y = 1[rating > 1]",
        "Card cap", "1000 per user", "Event table",
        "768,658 events", "99,074 cards", "100 users",
    ],
    "tk_split_timeline": [
        "TRAIN", "TEST", "cutoff = 80th percentile of day_offset",
        "predict k using all events <k", "train review",
        "history only (same day or first review)", "scored event", "day_offset",
        "train 606,364", "test 162,294", "scored 95,400",
    ],
    "tk_forgetting_curve": ["days", "retention R(t)", "review", "no reviews"],
    "tk_spaced_vs_massed": ["Massed", "Spaced", "5 reviews on days 0--1",
                            "reviews on days 0, 1, 3, 8, 20", "days"],
    "tk_concept_overview": ["Review logs", "outcome y, gap", "Bayesian", "state-space model",
                            "latent", "memory", "P(recall at t)", "with uncertainty",
                            "Scheduler", "choose next review", "future work", "next review"],
    "tk_lit_timeline": [
        "Ebbinghaus", "1885", "Pimsleur", "1967", "Leitner", "1972", "SM-2 (Wozniak)", "1990",
        "Carter & Kohn;", "Schnatter (FFBS), 1994", "Polson et al.", "Gamma, 2013",
        "Settles & Meeder", "HLR, 2016", "Walsh et al.", "PPE, 2018", "Ye et al.",
        "FSRS, 2022", "Zhou et al.", "HOUM, 2023", "FSRS-6; anki-revlogs-10k", "2024--26",
        "This work", "2026",
    ],
    "tk_leitner": ["Box", "review every", "correct", "next box", "wrong", "from every box"],
    "tk_taxonomy": [
        "Memory / recall models", "Heuristic schedulers", "Pimsleur (1967)", "Leitner (1972)",
        "SM-2 (1990)", "Trainable regression", "HLR", "PPE (Walsh et al. 2018)", "LagLogit +",
        "State-based models", "FSRS-6 (deterministic 2-D state)",
        "HOUM (continuous-time OU)", "Ours (Bayesian OU state-space)",
        "Neural sequence models", "RNN / LSTM, Transformers", "mentioned only",
    ],
    "tk_dir_tree": [
        "repo", "AnkiFirstRun", "dynamic_retention_dt.py", "train_data.parquet",
        "test_data.parquet", "pg_sampler.py", "fsrs_benchmark", "data.py", "split.py",
        "metrics.py", "run.py", "report.py", "supplementary.py", "models", "fsrs_model.py",
        "hlr.py", "ours.py", "laglogit.py", "dynamic_retention_gpu.py", "tests",
        "model_diagnostics", "experiments", "results", "full_u100_c1000", "docs",
    ],
    "tk_module_deps": [
        "run.py", "report.py", "metrics.py", "data.py", "split.py", "models/",
        "fsrs_model.py", "hlr.py", "laglogit.py", "ours.py", "dynamic_retention_gpu.py",
        "dynamic_retention_dt.py", "pg_sampler.py", "py-fsrs / torch", "pandas", "numpy",
        "matplotlib", "numba",
    ],
    "tk_run_pipeline": [
        "load and split events", "for each model key", "pred_<key>.parquet exists",
        "--resume", "load cached predictions", "fit(train)", "predict(scored)",
        "save pred_<key>.parquet", "next model key", "more keys?", "build_report()",
    ],
    "tk_test_pyramid": [
        "Unit tests", "metrics known answers", "data rules", "split invariants",
        "Model tests", "FSRS adapter", "HLR port vs Duolingo code", "ours fit and predict",
        "End-to-end and leakage", "label-flip invariance", "run and resume", "report",
        "tests (pytest)",
    ],
    "tk_fsrs_vs_ours": [
        "FSRS-6 (py-fsrs)", "Ours (Bayesian)", "four grades", "binary outcome y",
        "2-D state S, D; deterministic", "1-D latent", "stochastic", "21 per user",
        "pooled", "hierarchical", "none (point estimate)", "posterior draws (250 kept)",
        "11 min (653 s) for 100 users", "7.6 h for 100 users",
    ],
    "tk_roadmap": [
        "Short term", "Medium term", "Long term",
        "Multi-chain long runs and convergence", "gate: R<1.01, ESS 400",
        "Per-user", "informative priors", "reparameterisation",
        "Evaluate the interweaving kernel", "Gamma for four grades",
        "Two-dimensional state", "Scheduling by optimal control", "Application integration",
    ],
}


@pytest.mark.parametrize("name", list(LABELS))
def test_required_labels_present(name):
    text = plain(src(name))
    missing = [lab for lab in LABELS[name] if lab not in text]
    assert not missing, f"{name}: missing labels {missing}"


@pytest.mark.parametrize("name,steps", [
    # FACTS.md section 1, sweep order (step labels in source order)
    ("tk_activity_sweep", [
        "Compute", "Draw", "FFBS", "Gaussian draws", "Inverse-Gamma draws",
        "Metropolis--Hastings on", "use", "MH on", "Inverse-Gamma draw",
        "burn-in", "Store draw", "more iterations",
    ]),
    ("tk_event_pipeline", [
        "Raw revlog rows", "Drop rating 0", "Keep state 4", "Drop cards whose",
        "Recompute gaps", "Label y", "Card cap", "Event table",
    ]),
    ("tk_sequence", [
        "run(args)", "load events", "make split", "for each model key",
        "make model", "fit(train)", "predict(scored)", "save pred_<key>.parquet",
        "build report",
    ]),
])
def test_order_of_steps(name, steps):
    text = plain(src(name))
    pos = 0
    for step in steps:
        idx = text.find(step, pos)
        assert idx >= 0, f"{name}: step {step!r} not found after position {pos}"
        pos = idx + len(step)


@pytest.mark.parametrize("number", ["768,658", "99,074", "100", "606,364", "162,294",
                                    "95,400"])
def test_counts_match_facts(number):
    assert number in FACTS
    names = ["tk_event_pipeline", "tk_split_timeline"]
    assert any(number in plain(src(n)) for n in names)


def test_split_timeline_counts_label_scope():
    # The timeline shows one user; its totals box must say it is dataset-wide.
    text = plain(src("tk_split_timeline"))
    assert "Dataset totals (100 users)" in text
    assert "All 100 users" not in text


def test_usecase_dashed_learner_app_and_extend_direction():
    text = src("tk_usecase")
    # <<extend>> arrow points from the extending use case (uc4, resume) to the extended one (uc3)
    assert re.search(r"\(uc4\.east\)\s*--.*\(uc3\.east\)", text, re.S)
    assert "Triangle[open" in text


def test_class_realisation_and_composition_arrows():
    text = src("tk_class")
    assert text.count("\\draw[realize]") == 4
    assert "\\draw[composition] (ours.south)" in text


def test_dfd_stores_are_open_ended():
    text = src("tk_dfd1")
    assert "dstore" in text
    assert "north west) -- (\\s.north east)" in text


# ---------- sizes ----------

@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    out = tmp_path_factory.mktemp("measure")
    body = "\n".join(f"\\Measure{{{n}}}" for n in ALL)
    doc = (
        "\\documentclass[12pt,a4paper]{report}\n"
        "\\input{config}\n\\input{preamble}\n"
        "\\newsavebox{\\measurebox}\n"
        "\\newcommand{\\Measure}[1]{%\n"
        "  \\sbox{\\measurebox}{\\input{figures/tikz/#1}}%\n"
        "  \\typeout{MEASURE #1 W=\\the\\wd\\measurebox\\space"
        " H=\\the\\dimexpr\\ht\\measurebox+\\dp\\measurebox\\relax"
        " TW=\\the\\textwidth}%\n}\n"
        "\\begin{document}\n\\noindent measured\n" + body + "\n\\end{document}\n"
    )
    tex = out / "measure.tex"
    tex.write_text(doc, encoding="utf-8")
    res = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", f"-outdir={out}", str(tex)],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )
    log = (out / "measure.log").read_text(encoding="utf-8", errors="replace")
    rows = {}
    for m in re.finditer(r"MEASURE (\S+) W=([\d.]+)pt\s*H=([\d.]+)pt\s*TW=([\d.]+)pt", log):
        rows[m.group(1)] = tuple(float(m.group(i)) for i in (2, 3, 4))
    return res, rows


@pytest.mark.parametrize("name", ALL)
def test_fits_text_width_and_height(measured, name):
    res, rows = measured
    assert res.returncode == 0, res.stdout[-2000:]
    assert name in rows, f"{name} not measured"
    w, h, tw = rows[name]
    assert w <= tw + 0.5, f"{name}: width {w:.1f}pt > textwidth {tw:.1f}pt"
    assert h <= MAX_H_PT, f"{name}: height {h:.1f}pt > 18 cm"


# ---------- gallery and main build ----------

def test_gallery_compiles_with_exit_zero(gallery_run):
    assert gallery_run.returncode == 0, gallery_run.stdout[-3000:]
    log = (TIKZ / "gallery.log").read_text(encoding="utf-8", errors="replace")
    assert not re.search(r"^! ", log, re.M), "LaTeX error in gallery.log"


def test_gallery_lists_every_diagram(gallery_run):
    text = (TIKZ / "gallery.tex").read_text(encoding="utf-8")
    for name in ALL:
        assert re.search(r"\\GalleryItem\{" + name + r"\}", text), name


def test_gallery_pdf_has_one_page_per_diagram_plus_intro(gallery_run):
    res = subprocess.run(["pdfinfo", str(TIKZ / "gallery.pdf")], capture_output=True,
                         text=True)
    pages = int(re.search(r"Pages:\s+(\d+)", res.stdout).group(1))
    assert pages == len(ALL) + 1


def test_main_still_builds():
    res = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"],
                         cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=900)
    assert res.returncode == 0, res.stdout[-3000:]


# ---------- Task 2.2 specifics (DIAGRAMS.md items 10-21) ----------

def test_forgetting_curve_parameters_and_ticks():
    text = src("tk_forgetting_curve")
    # review days 0,1,3,8,20 with stability S 1,2.5,6,15,40: segment exp(-u*len/S)
    for seg in ["u*1/1", "u*2/2.5", "u*5/6", "u*12/15", "u*20/40"]:
        assert seg in text, seg
    assert "xtick={0,3,8,20,40}" in text or "xtick={0,1,3,8,20,40}" in text
    # one dashed review line per review (days 0, 1, 3, 8, 20), one "review" legend entry
    lines = re.findall(r"coordinates \{\((\d+),0\) \((\d+),1\.0\)\}", text)
    assert [int(a) for a, b in lines] == [0, 1, 3, 8, 20], lines
    assert all(a == b for a, b in lines)
    assert text.count("\\addlegendentry{review}") == 1
    assert "xmin=0, xmax=40" in text and "ymin=0" in text


def test_spaced_vs_massed_reviews_and_axis():
    text = src("tk_spaced_vs_massed")
    assert "{0,1,3,8,20}" in text
    assert "0,0.25,0.5,0.75,1" in text          # five massed reviews on days 0-1
    assert "{0,5,...,30}" in text               # day axis 0-30


def test_lit_timeline_years_in_order_and_positions_proportional():
    text = src("tk_lit_timeline")
    years = [1885, 1967, 1972, 1990, 1994, 2013, 2016, 2018, 2022, 2023, 2025, 2026]
    # leader lines: \draw ... (x,0) -- (x,...) for each milestone, in source order
    xs = [float(m) for m in re.findall(r"\\draw\[black!45, line width=0.4pt\] \(([\d.]+),0\)", text)]
    assert len(xs) == len(years), (len(xs), len(years))
    for x, y in zip(xs, years):
        assert abs(x - (y - 1885) * 13.0 / 141.0) <= 0.1, (y, x)
    # the label text carries the same years (2024--26 is the FSRS-6 / anki-revlogs-10k row)
    plain_text = plain(text)
    for label in ["1885", "1967", "1972", "1990", "1994", "2013", "2016", "2018", "2022",
                  "2023", "2024--26", "2026"]:
        assert label in plain_text, label


def test_leitner_intervals_and_colours():
    text = src("tk_leitner")
    assert "\\foreach \\i/\\d in {1/1,2/2,3/4,4/8,5/16}" in text   # 1, 2, 4, 8, 16 days
    assert "ours!85!black" in text and "hlr!85!black" in text       # correct green, wrong red


def test_taxonomy_families_present():
    text = src("tk_taxonomy")
    for family in ["Heuristic schedulers", "Trainable regression", "State-based models",
                   "Neural sequence models"]:
        assert family in text, family
    assert "\\begin{forest}" in text


def test_dir_tree_paths_exist_in_repo():
    axiom = ROOT.parent
    paths = [
        "AnkiFirstRun/dynamic_retention_dt.py", "AnkiFirstRun/train_data.parquet",
        "AnkiFirstRun/test_data.parquet", "pg_sampler.py",
        "fsrs_benchmark/data.py", "fsrs_benchmark/split.py", "fsrs_benchmark/metrics.py",
        "fsrs_benchmark/run.py", "fsrs_benchmark/report.py",
        "fsrs_benchmark/supplementary.py", "fsrs_benchmark/models/fsrs_model.py",
        "fsrs_benchmark/models/hlr.py", "fsrs_benchmark/models/ours.py",
        "fsrs_benchmark/models/laglogit.py", "fsrs_benchmark/models/dynamic_retention_gpu.py",
        "fsrs_benchmark/tests", "model_diagnostics", "experiments",
        "results/full_u100_c1000",
    ]
    missing = [p for p in paths if not (axiom / p).exists()]
    assert not missing, missing


def test_module_deps_edges_and_standalone_hlr():
    text = src("tk_module_deps")
    for edge in ["(ours.south) -- (dt.north)", "(dt.west) -- (pg.east)",
                 "(fsrs.west) -- (fsl.east)", "(rep.south) -- (met.north)"]:
        assert edge in text, edge
    # hlr.py is standalone: no arrow may start or end at its node
    for line in text.splitlines():
        if line.lstrip().startswith("\\draw") and re.search(r"\(hlr[.)]", line):
            pytest.fail(f"hlr.py should have no dependency arrow: {line.strip()}")


def test_run_pipeline_decision_and_report():
    text = plain(src("tk_run_pipeline"))
    assert "yes" in text and "no" in text
    assert text.index("for each model key") < text.index("pred_<key>.parquet exists")
    assert text.index("save pred_<key>.parquet") < text.index("build_report()")


def test_test_pyramid_three_layers_and_count():
    assert "349" in FACTS
    text = src("tk_test_pyramid")
    assert text.count("\\fill[") == 3
    assert r"\NumBenchTests{} tests (pytest)" in text


def test_fsrs_vs_ours_fit_costs_match_facts():
    # FACTS 4.7: FSRS-6 optimised fit 653 s (about 11 min); Ours fit 27,530 s (about 7.6 h)
    assert "FSRS opt fit 653 s" in FACTS and "Ours fit 27,530 s" in FACTS
    assert round(653 / 60) == 11
    assert round(27530 / 3600, 1) == 7.6
    text = src("tk_fsrs_vs_ours")
    assert "11 min" in text and "7.6 h" in text
    # rows are aligned: every row sits at the same two columns
    assert len(re.findall(r"\\foreach", text)) == 1


def test_roadmap_three_lanes():
    text = src("tk_roadmap")
    assert text.count("\\draw[lane") == 3


# ---------- Task 2.3: chapter 4 maths diagrams (DIAGRAMS.md items 22-28) ----------

import math

SIGMA2 = 0.2
MU, M0 = 2.3, 4.0


def pgf_exprs(name):
    """Expressions of the \\addplot lines in a file, in source order, as Python callables."""
    out = []
    for expr in re.findall(r"\\addplot\[[^\]]*\]\s*\{([^{}]*)\}", src(name)):
        py = expr.replace("exp(", "math.exp(").replace("sqrt(", "math.sqrt(")
        py = py.replace("ln(", "math.log(").replace("tanh(", "math.tanh(")
        py = py.replace("^", "**")
        out.append(eval("lambda x: " + py, {"math": math}))
    return out


def test_ou_band_and_mean_formulas_match_facts():
    f = pgf_exprs("tk_ou_paths")
    assert len(f) == 9, len(f)
    for k, lam in enumerate([0.05, 0.4, 1.9]):
        up, dn, mean = f[2 * k], f[2 * k + 1], f[6 + k]
        for t in [0, 0.5, 2, 5, 10, 20, 30]:
            m = MU + (M0 - MU) * math.exp(-lam * t)
            sd = math.sqrt(SIGMA2 * (1 - math.exp(-2 * lam * t)) / (2 * lam))
            assert abs(mean(t) - m) < 1e-9, (lam, t)
            assert abs(up(t) - (m + 2 * sd)) < 1e-9, (lam, t)
            assert abs(dn(t) - (m - 2 * sd)) < 1e-9, (lam, t)


def test_ou_band_fits_the_axis():
    # axis is xmin=0..30, ymin=0..5.2: every +-2 sd band point must lie inside it
    f = pgf_exprs("tk_ou_paths")
    ymin = float(re.search(r"ymin=(-?[\d.]+)", src("tk_ou_paths")).group(1))
    ymax = float(re.search(r"ymax=(-?[\d.]+)", src("tk_ou_paths")).group(1))
    ys = [f[i](t / 10) for i in range(6) for t in range(0, 301)]
    assert max(ys) <= ymax, f"band top {max(ys):.2f} above ymax {ymax} (clipped)"
    assert min(ys) >= ymin, f"band bottom {min(ys):.2f} below ymin {ymin} (clipped)"


def test_phi_q_formulas_and_asymptotes():
    f = pgf_exprs("tk_phi_q")
    assert len(f) == 9, len(f)     # phi x3, q x3, then the three asymptote lines (constants)
    for k, asym in enumerate([2.0, 0.25, 0.2 / 3.8]):
        assert abs(f[6 + k](0) - asym) < 1e-6, (k, f[6 + k](0))
    for k, lam in enumerate([0.05, 0.4, 1.9]):
        for t in [0, 1, 4, 10, 30]:
            assert abs(f[k](t) - math.exp(-lam * t)) < 1e-9, (lam, t)
            q = SIGMA2 * (1 - math.exp(-2 * lam * t)) / (2 * lam)
            assert abs(f[3 + k](t) - q) < 1e-9, (lam, t)
    text = src("tk_phi_q")
    for asym in ["2.0", "0.25", "0.0526316"]:    # sigma^2/(2 lambda) for 0.05, 0.4, 1.9
        assert asym in text, asym
    assert abs(SIGMA2 / (2 * 1.9) - 0.0526316) < 1e-6


def test_kappa_rate_formula_and_samples():
    f = pgf_exprs("tk_kappa_rate")
    assert len(f) == 3
    for k, kappa in zip(range(3), [-0.2, 0.0, 0.2]):
        for n in range(0, 31):
            expect = 1.5 * math.exp(-kappa * math.log(1 + n))
            assert abs(f[k](n) - expect) < 1e-9, (kappa, n)
    assert "samples=31" in src("tk_kappa_rate")


def test_pg_logistic_formulas_and_mean_weight():
    f = pgf_exprs("tk_pg_logistic")
    assert len(f) == 2
    for psi in [-5, -1, 1, 5]:
        assert abs(f[0](psi) - 1 / (1 + math.exp(-psi))) < 1e-9
        assert abs(f[1](psi) - math.tanh(psi / 2) / (2 * psi)) < 1e-9
    assert abs(f[1](1e-6) - 0.25) < 1e-6              # E[omega] = 1/4 at psi = 0
    plain_text = plain(src("tk_pg_logistic"))
    assert "PG(1, psi" in plain_text or "PG(1, " in plain_text
    assert "precision of pseudo-obs z" in plain_text


def test_ffbs_labels_and_directions():
    text = plain(src("tk_ffbs"))
    for lab in ["forward: Kalman filter", "a_t, R_t, m_t, P_t", "backward: sample",
                "N(m_T, P_T)", "var 1/"]:
        assert lab in text, lab
    assert "-{Stealth" in src("tk_ffbs")
    assert src("tk_ffbs").count("\\foreach \\i in {1,2,3,4}") == 1   # forward pass
    assert src("tk_ffbs").count("\\foreach \\i in {4,3,2,1}") == 1   # backward pass


def test_gibbs_flow_order_and_mh_nodes():
    text = src("tk_gibbs_flow")
    order = ["om", "ps", "ef", "ta", "la", "ka", "s2"]
    edges = [f"({a}) -- ({b})" for a, b in zip(order, order[1:] + ["om"])]
    for e in edges:
        assert e in text, e
    # only lambda and kappa are Metropolis-Hastings nodes
    mh = re.findall(r"\\node\[mh\]\s+\((\w+)\)", text)
    assert sorted(mh) == ["ka", "la"], mh
    assert "conjugate draw" in text and "Metropolis--Hastings" in text


def test_graphical_model_plates_globals_and_links():
    text = src("tk_graphical_model")
    for plate in ["u=1..U", "i=1..I", "n=1..N"]:
        assert plate in text, plate
    for glob in ["b_0", "g_0", "\\lambda", "\\kappa", "\\sigma^2", "\\tau^2_\\alpha",
                 "\\tau^2_\\beta", "\\tau^2_\\gamma"]:
        assert glob in text, glob
    # X (observed lagged outcome) feeds mu, mu feeds psi; Delta t feeds the transitions
    assert "(x1) -- (m1)" in text and "(m1) -- (p1)" in text
    assert "(d2) -- (p2)" in text
    assert "(w1) -- (p1)" in text                  # omega attached to psi
    assert "auxnode" in text and "obsnode" in text  # dashed auxiliary, shaded observed
