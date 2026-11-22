# Black Book Plan

## Intent

Rebuild the user's B.Tech final-year project report ("black book") from the Word draft
`source/draft.pdf` (text in `source/draft.txt`) into a LaTeX → PDF report in the University
of Mumbai / VJTI format. Fix every factual error so the text matches the real code and results
(`docs/FACTS.md` is the only source of numbers and model facts). Improve formatting
(proper equations, numbered tables/figures, front matter) and add many diagrams (≥ 30
figures: TikZ diagrams + data plots generated from real result files). Structure is in
`docs/OUTLINE.md`.

## Fixed decisions (orchestrator; do not change)

- Project dir: `/home/amal/fyp/Axiom/blackbook/`. Main file `main.tex`; output `main.pdf`.
- Build: `cd blackbook && latexmk -pdf -interaction=nonstopmode main.tex` (pdflatex + bibtex,
  natbib). NO biblatex/biber, NO algorithm2e/algorithmicx/siunitx (not installed).
  Algorithms go in a `tcolorbox` environment named `algobox` defined in the preamble.
  Available: tikz, pgfplots, pgf-umlsd, forest, smartdiagram, tcolorbox, listings,
  booktabs, multirow, makecell, newtx, setspace, titlesec, tocloft, fancyhdr, hyperref,
  caption, subcaption, float, enumitem, geometry, amsmath, mathtools.
- Python for figures: `/home/amal/fyp/Axiom/.venv/bin/python` (numpy, pandas, matplotlib).
  Figures saved as PDF in `figures/data/`. Never invent data; read the result files.
- Tests: pytest files in `blackbook/tests/`, run with
  `cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests -q`.
- Names: from FACTS §0; guide/HOD/director/year are macros in `config.tex`.
- Do not modify anything outside `blackbook/`. Do not commit.
- Colours per model (use everywhere, plots and TikZ): FSRS-6 opt `#1f4e79`,
  FSRS-6 def `#5b9bd5`, HLR `#c00000`, Ours `#2e7d32`, Ours+κ `#f9a825`, LagLogit `#7f7f7f`.
- Tone: academic, honest, no hype. British or American spelling, but consistent (American).

## Phases

### Phase 1: Scaffold, build, data figures — DONE (report: docs/reports/phase-1.md)
**Task 1.1 LaTeX skeleton.** `main.tex`, `config.tex`, `preamble.tex`, all front-matter files
(title page, certificate, examiner approval, declaration, acknowledgement, abstract stub,
abbreviations, symbols), seven chapter files with every section heading from OUTLINE.md and
a one-line `% TODO` under each, appendix file, `references.bib` with every entry in FACTS §7,
`build.sh`. Done when: `build.sh` makes `main.pdf` with 0 LaTeX errors, TOC/LoF/LoT appear,
front matter matches the Mumbai format in OUTLINE.md, all four student names and roll numbers
appear on title page, certificate and declaration.
**Task 1.2 Data figures.** `scripts/make_figures.py` creates every data figure listed under
Chapter 6 in OUTLINE.md (≥ 15 PDFs) plus `figures/data/SOURCES.md` (figure → source file).
Done when: the script runs from scratch in < 5 min, all PDFs exist, numbers in plots match
FACTS §3–§4 (spot-check), fonts readable at report width, model colours as fixed above.

### Phase 2: TikZ diagrams — DONE (report: docs/reports/phase-2.md)
Spec for every diagram: `docs/DIAGRAMS.md`.
**Task 2.1 Chapter 3 design diagrams** (DIAGRAMS.md items 1–9) + shared `figures/tikz/styles.tex` + `figures/tikz/gallery.tex`.
**Task 2.2 Chapters 1, 2, 5, 7 diagrams** (items 10–21), added to the gallery.
**Task 2.3 Chapter 4 maths diagrams** (items 22–28), added to the gallery; curves computed by pgfplots from FACTS §1 formulas.
Done (each): gallery compiles with 0 errors; each diagram fits \textwidth; no overlapping labels;
content matches DIAGRAMS.md and FACTS.md; main.tex still builds.

### Phase 3: Chapters 1–3 — DONE (report: docs/reports/phase-3.md)
**Task 3.1 Chapter 1 Introduction.** **Task 3.2 Chapter 2 Literature Survey.**
**Task 3.3 Chapter 3 System Analysis and Design.**
Done (each): every OUTLINE section written, every listed figure/table included and referenced
in text with \ref, every claim consistent with FACTS (no item from the "FALSE" list),
citations resolve, builds with 0 errors and 0 undefined references.

### Phase 4: Chapters 4–5 — DONE (report: docs/reports/phase-4.md)
**Task 4.1 Chapter 4 Methodology** (all equations correct for d = 1, Algorithm box of the
real 7-step sweep, priors table). **Task 4.2 Chapter 5 Implementation** (verbatim code
listings via \lstinputlisting, real module names, 276 tests).
Same done criteria as Phase 3.

### Phase 5: Results, conclusion, front/back matter, polish — DONE (report: docs/reports/phase-5.md)
**Task 5.1 New figures + Ch 6 part A.** Add to scripts/make_figures.py the 8 new figures listed in OUTLINE Ch 6
(Exp 3 from results/duolingo_full/, cross-dataset, Task 3 pass/fail from FACTS §5, warm/cold from FACTS §10);
write ch6 §6.1–6.3.
**Task 5.2 Ch 6 part B.** §6.4–6.9 (Experiment 3, cross-dataset, MCMC, Task 3, cost, summary).
**Task 5.3 Ch 7 + abstract + appendices + consistency updates.** Write ch7, abstract (≈300 words, one page),
appendices A–D; update Ch1 (objectives, contributions, organisation: three experiments, Duolingo result), Ch3/Ch5
where they say the GPU port is unused or only one benchmark exists. Remove \nocite{*}.
**Task 5.4 Polish.** BACKLOG.md items; no overfull hbox > 10 pt; floats near references; consistent terminology;
no TODO; final page-by-page review.
Done: full suite passes; final PDF reviewed page by page by the verifier.

### Phase 6: Experiment 4 update (v2, v3, GBDT) + short summary report — DONE (report: docs/reports/phase-6.md)
Source of every new number: FACTS §12 (and the result files it names). The book's title and main model stay the Bayesian
model; Experiment 4 extends the study. Every disclosure (a)–(i) of FACTS §12 must appear in Ch 6.
**Task 6.1 Figures + Ch 4/5 additions + bib.** Add to scripts/make_figures.py: (i) `fig_exp4_overall_bars.pdf` (log loss,
all models, Anki and Duolingo side by side), (ii) `fig_exp4_paired_forest.pdf` (LL diff vs FSRS-opt with 95% CI, both
datasets), (iii) `fig_exp4_overfit.pdf` (validation vs test and train vs test, from FACTS §12); update figures/data/SOURCES.md.
Add to Ch 4 a section "Improved Models: v2, v3 and GBDT" (v2/v3 equations at the level of FACTS §12, GBDT feature list and
a TikZ or table of features, leakage rules incl. same-timestamp grouping). Add to Ch 5 a short section on
`ours_v2.py`, `ours_v3.py`, `gbdt.py` (real names; short listing allowed). Add §12 bib entries.
**Task 6.2 Ch 6 Experiment 4 + consistency.** New Ch 6 section "Experiment 4: Improved Models" (protocol, overall tables
for both datasets, paired CIs, user wins, overfitting checks, all disclosures, related work positioning); update Cross-Dataset
and Summary of Findings sections; update abstract, Ch 1 (objectives, contributions, organisation), Ch 2 (research gap /
related work: GBDT, DASH, DAS3H, KARL, SLAM, srs-benchmark), Ch 7 (discussion, limitations, conclusion, future scope),
appendices (reproduction commands for the final runs). No text may still claim FSRS is the best model overall.
**Task 6.3 Short summary report (separate).** `/home/amal/fyp/Axiom/docs/report/summary_report.tex` → `Summary_Report.pdf`,
4–6 pages, standalone, ONLY HLR, FSRS-6 (default and optimised), v1 (Bayesian MCMC) and GBDT: problem, data, protocol,
the four models (one paragraph each), one results table per dataset with all six metrics and arrows (↓/↑), paired CIs,
one figure, overfitting checks, key disclosures, conclusion. No student names or roll numbers in it.
Done (each): builds with 0 errors, 0 undefined refs/citations; numbers match FACTS; blackbook tests pass.


---

## Restructure to the VJTI reference format (started 2026-11-17)

Reference: `source/reference_format.pdf` (a 2024 VJTI B.Tech black book, "Fruit Detection Using Few Shot Learning";
82 pp). Copy its LOOK and ORDER, not its content. User decisions (2026-11-17): Times New Roman 12 pt; Axiom architecture
chapter goes before Conclusion; keep LoF, LoT, abbreviations, symbols and appendices (restyled); a short "Mathematical
Background" section at the end of Ch 1. Backup of the pre-restructure book: `../blackbook_backup_2026-11-17.tar.gz`.

Target chapter order (user's outline):
1 Introduction (Overview, Motivation, Problem Statement — one line in bold + short paragraph, Objectives, Mathematical
  Background, Technical Keywords, then the existing Scope / Contributions / Organisation)
2 Literature Survey  3 Details of the Datasets  4 Proposed System (system diagrams)  5 Algorithms and Mathematics
6 Metrics and Comparison (all experiments incl. new Exp 5)  7 Entire Architecture of Axiom (whole app + implementation)
8 Conclusion (discussion, limitations, conclusion, future scope)  → Bibliography → Appendices.

### Phase 7: Template and front/back matter — DONE (report: docs/reports/phase-7.md)
**Task 7.1 Global template.** In preamble.tex/main.tex: Times font (newtxtext/newtxmath — real Times New Roman TTF is not
installed; leave a commented XeLaTeX+fontspec block for it), 12 pt, 1.5 spacing, justified. Footer on EVERY page
(title page included) "Page N" at bottom right, arabic numbering continuous from the title page (=Page 1); no header text.
Chapter heading: centred, bold, ~16 pt, one line "Chapter N : Title" (no "Chapter N" on a separate line), small space
before. Section "N.M Title" bold 14 pt left; subsection bold 12 pt. Front-matter page titles (STATEMENT OF CANDIDATE,
CERTIFICATE, APPROVAL SHEET, ACKNOWLEDGEMENT, ABSTRACT) centred bold caps. TOC titled "Contents" left bold; chapter rows
bold "Chapter N : Title" with page; sections indented. Bibliography titled "Bibliography", numbered entries "1. ..."
(numeric citations [n] in text, unsrtnat order of first citation). Appendices headed "Appendix A : Title".
Done: builds with 0 errors / 0 undefined refs; page 1 footer shows "Page 1"; headings render as described (verifier
checks rendered PDF pages with pdftoppm); tests updated and pass.
**Task 7.2 Front matter pages.** Rewrite frontmatter/ to match the reference pages 1–6 in order and layout: Title page
(top-left "Final Year B.Tech Project REPORT"; title bold large centred; "Submitted / in partial fulfillment of / the
requirements of the degree of / \textbf{B.Tech in Computer Engineering} / \textbf{By}"; four students side by side, bold
names, "(roll)" under each; "Sem - VIII, B.Tech Computer Engineering"; guide "Prof. \GuideName" bold; VJTI logo; Department;
VJTI in bold caps; "(An Autonomous Institute Affiliated to Mumbai University)"; "(Central Technological Institute,
Maharashtra State)"; "Matunga, MUMBAI - 400019"; "A.Y. \AcademicYear"), Statement of Candidate (replaces declaration; text
as reference adapted; 2x2 signature grid name+(roll); Date:, Place: VJTI, Mumbai), Certificate (HOD left "Head of CE-IT
Department", guide right "Examiner"... follow reference: HOD + guide; "College Seal/Stamp"; Place/Date), Approval Sheet
(title + all four names with rolls; External Examiner left, guide "(Guide / Supervisor)" right; seal; place/date),
Acknowledgement (thanks to guide; Date/Place; names with rolls right-aligned; "Fourth Year B.Tech / Department of CE-IT /
Veermata Jijabai Technological Institute, Mumbai"), Abstract (one page). Then Contents, List of Figures, List of Tables,
Abbreviations, Symbols. New macros in config.tex: \SemesterLine, \DegreeShort ("B.Tech in Computer Engineering"); keep
\HODName placeholder. Title stays FACTS §0. Done: each page fits on one page; names/rolls correct everywhere; builds clean;
verifier compares rendered pages side by side with the reference pages 1–6.

### Phase 8: Chapter restructure — DONE (report: docs/reports/phase-8.md)
**Task 8.1 Split and reorder.** New files: ch3_dataset.tex (Details of the Datasets: from FACTS §2, §11, §13 and old
Ch 3 "Data Pipeline and Event Definition" + "Leakage-Free Split" + dataset descriptions/tables from old Ch 6; add the
srs-benchmark set), ch4_system.tex (Proposed System: old Ch 3 Requirements, System Architecture, DFDs, UML), ch5_algorithms
(old Ch 4, retitled "Algorithms and Mathematics"), ch6_metrics (old Ch 6, retitled "Metrics and Comparison"),
ch7_axiom (stub), ch8_conclusion (old Ch 7). Move text, do not rewrite it; fix every \ref/\label and "Chapter N" mention;
delete old files. Done: builds clean, 0 undefined refs, no text lost (verifier diffs word counts old vs new), tests pass.
**Task 8.2 Chapter 1 additions.** Rename Background→Overview; Problem Statement starts with one bold sentence; new
"Mathematical Background" (≈2 pages: logistic link and log loss, Bayes' rule/posterior, OU process and exact
discretisation result, MCMC/Gibbs idea — forward references to Ch 5); new "Technical Keywords" (one line); update
Organisation to the new 8 chapters. Done: as Phase 3 criteria.
**Task 8.3 Chapter 7 Entire Architecture of Axiom.** Sources: ../AXIOM_FINAL_BRIEF.md, ../readme.md, ../RESEARCH_WORKSPACE.md,
../BAYESIAN_DEMO.md, ../client/ (Next.js app), old Ch 5. Sections: Overview of Axiom (WHAT/HOW/WHEN loop), Technology
Stack, Whole-System Architecture (new TikZ diagram: client UI, server actions, agents, trend engine, cognitive scheduler,
Postgres, Python retention models / research workspace), Trend Engine, Content Agents, Cognitive-Load Scheduler, Where the
Bayesian Retention Model Fits (research workspace /bayesian-demo), then the old Ch 5 implementation sections (environment,
project structure, modules, testing, reproducibility). Only describe what exists in the code. Done: Phase 3 criteria + new
diagram fits \textwidth.

### Phase 9: New results (Experiment 5) and final polish — DONE (report: docs/reports/phase-9.md; final: docs/reports/FINAL-2026-11-17.md)
**Task 9.1 Figures + Ch 6 Experiment 5.** From FACTS §13: figure of floors vs models (log loss, both datasets, floors as
dashed lines), seeds table, srs-benchmark table. New Ch 6 section "Experiment 5: Constant Floors, Robustness and
srs-benchmark". Update Cross-Dataset and Summary of Findings. **Task 9.2 Consistency.** Abstract, Ch 1 objectives /
contributions, Ch 2 research gap, Ch 3 dataset (srs-benchmark), Ch 8 conclusion/limitations/future scope (paper prepared
for EDM 2027), appendices reproduction commands. **Task 9.3 Polish.** Overfull boxes > 10 pt, floats, page-by-page review
vs reference look, BACKLOG items. Done: full test suite passes; final PDF reviewed page by page.

### Phase 10: Experiment 6 gap analysis (validation only) — DONE 2026-11-22 (report: docs/reports/phase-10.md)
Repo worktree `/home/amal/fyp/Axiom-bb` (branch BayesianScheduler); book in `blackbook/`. Commit locally only, never
push; the orchestrator commits. Source of every new number: `/home/amal/fyp/Axiom/paper/FACTS.md` sections
`srsb_test` and `srsb_gap` (other worktree, branch exp/srsb-fx) and the claims in
`/home/amal/fyp/Axiom/paper/docs/SRSB_FINAL_BRIEF.md` (note: the 55% is keyed statistics AND the online layer together;
keyed statistics alone 0.0169 -> 0.0086). Existing Experiment 6 text (test result, development table, speed) stays.
**Task 10.1 Facts + figure.** New FACTS §15 "Experiment 6 gap analysis" copying the needed paper FACTS lines verbatim
(with their sources). Copy `paper/data/srsb_gap.csv` and `srsb_ablation.csv` into `blackbook/figures/data/`; add to
`scripts/make_figures.py` one bar figure: weighted log loss on the 87 aligned users for base / + top-200 / + sibling and
clock / + online layer, with RWKV-Instant as a dashed line (same style as the existing figures). Test in
`tests/test_phase10_gap.py` (figure file exists, CSV values equal FACTS §15). Done: figure builds, test passes.
**Task 10.2 Chapter 5 + Chapter 6 content.** Ch 5, inside the Experiment 6 section: subsection "Keyed Recall Statistics"
(definition with the EWM recurrence s_k <- (1-alpha) s_k + alpha y, read before update, O(1) per review, past-only;
the 1,036 + 210 candidate sets; condensation to 410 columns). Ch 6, Experiment 6: new subsection "After the freeze: where
the remaining gap lies (validation only)" after "Size and speed": RWKV-Instant ablation table (8 rows, 34 users, upper-bound
caveat), keyed statistics gap table (100-user and 87-user columns, as paper tab:srsb_gap), the figure, the 55% sentence with
correct attribution, the small model sentence, and one closing paragraph (negative result). Update "Summary of Findings".
Done: builds clean, numbers match FACTS §15, tests pass.
**Task 10.3 Consistency + polish.** Abstract (one sentence), Ch 1 summary paragraph, Ch 7 srs-benchmark modules (add
`fsrs_benchmark/srsb/mega.py`, `mega_eval.py`, `rwkv_re/align.py`, `rwkv_re/ablate_score.py` — describe only what exists),
Ch 8 conclusion / limitations (validation only; 87 of 100; 34-user ablation) / future scope (paper prepared for EDM 2027
submission), appendices reproduction commands, CHANGELOG.md entry dated 2026-11-22. Overfull boxes > 10 pt, float placement,
full blackbook test suite. Write docs/reports/phase-10.md. Done: full suite passes; changed pages reviewed rendered.
