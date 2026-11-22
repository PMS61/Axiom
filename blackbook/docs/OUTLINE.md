# OUTLINE.md — structure of the black book

Format: University of Mumbai / VJTI B.Tech black book. A4, 12 pt Times (newtxtext +
newtxmath), 1.5 line spacing, margins left 1.5 in (binding), right/top/bottom 1 in.
Chapter titles 16 pt bold, sections 14 pt bold, subsections 12 pt bold. Roman page numbers
for front matter, arabic from Chapter 1. Figures "Figure c.n", tables "Table c.n",
equations (c.n). Header: short title; footer: page number centred.

Every figure is either TikZ/pgfplots (in `figures/tikz/*.tex`, included with \input) or a
PDF plot made by `scripts/make_figures.py` from real result files (in `figures/data/`).
No ASCII-art diagrams, no screenshots of tables. Target: ≥ 30 figures total.

Prose source: `source/draft.txt` (the user's draft). Reuse its wording where it is correct,
but every fact must match `docs/FACTS.md`. Tone: clear, academic, honest; no hype words.

## Front matter (`frontmatter/`)
1. Title page (title, "A project report submitted in partial fulfilment of the requirements
   for the degree of \Degree", four students with roll numbers, "Under the guidance of
   \GuideName", department, VJTI, Mumbai, \AcademicYear; VJTI logo placeholder box).
2. Certificate (signed by guide, HOD, Director; blank signature lines).
3. Approval sheet for examiners.
4. Declaration (all four students, signature lines, date, place Mumbai).
5. Acknowledgement.
6. Abstract (≈ 300 words, one page) + keywords.
7. Table of contents, List of Figures, List of Tables.
8. List of Abbreviations (DLM, SDE, OU, PG, FFBS, MCMC, MH, ESS, R̂, HLR, FSRS, ECE, AUC,
   SRS, KF, IG, ...). 9. List of Symbols (ψ, φ, q, λ, κ, σ², μ, b0, α_u, β_i, γ_u, g0, τ², ω, z, C, X, Δt, y).

## Chapter 1 — Introduction (`chapters/ch1_introduction.tex`)
1.1 Overview: spaced repetition, forgetting curve, Anki/Duolingo.
1.2 Motivation: limits of static/heuristic schedulers; irregular gaps; need for uncertainty.
1.3 Problem statement (one bold sentence, then formal: data D, one-step-ahead p_t = P(y_t=1 | history)).
1.4 Objectives (numbered). 1.5 Mathematical background (logistic link, log loss, Bayes' rule, OU
discretisation, Gibbs and Pólya-Gamma; forward references to Chapter 5). 1.6 Technical keywords (one line).
1.7 Scope and assumptions. 1.8 Contributions (honest). 1.9 Organisation of the report.
Figures: F1.1 Ebbinghaus forgetting curve with review "resets" (pgfplots, schematic);
F1.2 spaced vs massed review timeline (TikZ); F1.3 conceptual overview: logs → model →
p(recall) → scheduler (TikZ block diagram).

## Chapter 2 — Literature Survey (`chapters/ch2_literature.tex`)
2.1 Introduction. 2.2 Classical schedulers: Pimsleur, Leitner, SM-2.
2.3 Trainable models: HLR (Settles & Meeder 2016), PPE (Walsh 2018), FSRS (Ye 2022; FSRS-6).
2.4 Continuous-time memory models: OU / HOUM (Zhou et al. 2023).
2.5 Bayesian state-space inference: DLMs (West & Harrison), FFBS (Carter & Kohn;
Frühwirth-Schnatter), Pólya-Gamma (Polson et al. 2013), convergence diagnostics (Gelman-Rubin,
Vehtari 2021), interweaving (Yu & Meng 2011).
2.6 Cognitive-science evidence (Evans 2024, Endres 2025, de Lima & Buratto 2024, Fordyce 2025,
Serra 2025, Guttesen 2025/2026, Kukushkin 2024, Zou 2025, Yang 2025, Lee & Jung 2025) — say
these MOTIVATE modelling choices; they do not "validate" our model.
2.7 Comparative summary table. 2.8 Research gap.
Figures: F2.1 timeline of spaced-repetition models 1885–2026 (TikZ); F2.2 Leitner box system
(TikZ); F2.3 taxonomy tree of approaches (heuristic / regression / state-space / neural) (forest
or TikZ tree).
Tables: T2.1 literature summary (paper, method, data, strength, limitation, relation to us);
T2.2 feature comparison of SM-2, HLR, FSRS-6, HOUM, Ours (latent state, continuous time,
uncertainty, per-user params, uses grades).

## Chapter 3 — Details of the Datasets (`chapters/ch3_dataset.tex`)
3.1 Datasets used: the Anki FSRS benchmark sample (anki-revlogs-10k, FACTS §2.1), the full Duolingo
benchmark (FACTS §11) and the srs-benchmark set (FACTS §13). Table with the Duolingo setup moved here from Chapter 6.
3.2 Data pipeline and event definition (diagram of filtering rules).
3.3 Leakage-free split and one-step-ahead protocol (timeline diagram).
Figures: event-filter pipeline; per-user split timeline. Tables: T3.1 Duolingo setup (moved from Chapter 6);
T3.2 event-table columns.

## Chapter 4 — Proposed System (`chapters/ch4_system.tex`)
4.1 Requirements: functional and non-functional (tables).
4.2 System architecture (four layers: ingestion → split → models → evaluation).
4.3 Data-flow diagrams: DFD level 0 and level 1.
4.4 UML: use-case diagram, class diagram, sequence diagram of `fsrs_benchmark.run`, activity diagram of one Gibbs sweep.
Figures (≥ 7): architecture; DFD0; DFD1; use case; class; sequence; activity. Tables: T4.1 functional reqs; T4.2 non-functional reqs.

## Chapter 5 — Algorithms and Mathematics (`chapters/ch5_algorithms.tex`)
5.1 Overview. 5.2 OU SDE and its exact scalar discretisation (derive φ and q; note Van Loan
generalises this to d > 1 but is not needed). 5.3 Practice-dependent rate (κ).
5.4 Hierarchical equilibrium mean (lagged outcome X). 5.5 Observation model.
5.6 Pólya-Gamma augmentation (identity, PG(1,c) series, truncation at 200 terms).
5.7 FFBS (scalar equations, forward & backward). 5.8 The Metropolis-within-Gibbs sweep
(Algorithm box, all 7 steps, priors table). 5.9 One-step-ahead prediction (probit
approximation, PG-mean update). 5.10 Convergence diagnostics (split R̂, ESS, gate).
5.11 Why this inference scheme (vs VI, pure MH, INLA, neural) — short, balanced.
5.12 Complexity. 5.13 Improved Models: v2, v3 and GBDT (added in Phase 6; v2/v3 MAP equations, GBDT features table, leakage rules). 5.14 Summary.
Figures (≥ 7): directed graphical model / plate diagram; OU sample paths for 3 λ values
(pgfplots, deterministic curves + shaded ±2 sd band, no randomness needed); φ(Δt) and q(Δt)
curves for several λ (pgfplots); λ_eff vs C for κ ∈ {−0.2, 0, 0.2}; logistic + PG weight
illustration; FFBS forward/backward pass diagram; Gibbs sweep flowchart.
Tables: T5.1 priors; T5.2 complexity per step. 5.15 The extended GBDT and the online layer (Experiment 6), with keyed recall statistics.

## Chapter 6 — Metrics and Comparison (`chapters/ch6_metrics.tex`)
6.1 Evaluation metrics (log loss, Brier, AUC, ECE, RMSE(bins), mean bias, reliability; user-clustered paired bootstrap; equations).
6.2 Experiment 1: preliminary Anki run (FACTS §2.2, §3): setup, gap-bin table, paired Δ table, λ/κ ablation, honest reading.
6.3 Experiment 2: FSRS benchmark on anki-revlogs-10k (FACTS §2.1, §4): setup table, overall table + bars, by-gap tables/lines,
    calibration/reliability, per-gap bias, paired forest, user wins, per-user scatter, warm vs cold cards (FACTS §10).
6.4 Experiment 3: full Duolingo (FACTS §11): setup (table moved to Chapter 3; binary outcomes, FSRS fallback for ~all users, GPU port),
    overall table + bars, by-gap table + lines, reliability, paired forest (vs FSRS-opt and vs LagLogit), user wins.
6.5 Experiment 4: improved models v2, v3, GBDT (added in Phase 6; FACTS §12): protocol, overall tables both datasets, paired CIs, user wins,
    overfitting checks, same-session leak, disclosures (a)-(i), related work, cost.
6.6 Experiment 5: constant floors (global, per user, smoothed m = 10; table and figure of every model against them, FACTS §13),
    Anki robustness over seeds 0, 1, 2 (seed table, GBDT minus FSRS-6 per seed with CIs, fallback counts), srs-benchmark comparison
    (protocol, table of all listed models, six paired differences with 99% CIs, boosting-cap caveat), leakage pitfall paragraph.
    Figure: fig_exp5_floors.
6.7 Cross-dataset comparison: why the ranking flips (grades, per-user optimisation, gap range, data size) — a table
    and a slope/dot chart of log loss per model on Anki vs Duolingo.
6.8 MCMC diagnostics (FACTS §4.6, §11; ESS/R̂ chart; aborted long run λ trace; identifiability: λ–σ² ridge,
    rank-deficient mean design (FACTS §5)).
6.9 Task 3 sampler study (FACTS §5) tables + pass/fail chart.
6.10 Computational cost (timings both datasets, log scale). 6.11 Summary of findings.
Data figures: all 15 from Phase 1, plus new Exp-3 ones from scripts/make_figures.py: fig_exp3_overall_bars,
fig_exp3_gap_logloss, fig_exp3_reliability, fig_exp3_paired_forest, fig_exp3_user_wins, fig_cross_dataset,
fig_task3_passfail, fig_warm_cold. 6.12 Experiment 6: srs-benchmark test, the one-time test, and the validation gap analysis (figure fig_exp6_gap).

## Chapter 7 — Entire Architecture of Axiom (`chapters/ch7_axiom.tex`)
7.1 Overview of Axiom: the WHAT / HOW / WHEN loop (trend discovery, roadmap and content generation, cognitive-load scheduling).
7.2 Technology stack (Next.js 16.2.2, React 19.2.4, Gemini model gemma-4-31b-it, Vercel Postgres, JWT, Python research side) (table T7.1).
7.3 Whole-system architecture: TikZ figure F7.1 (browser UI, server actions and route handlers, agents, trend engine, scheduler, Postgres, local Python research pipeline); one walk-through paragraph.
7.4 Trend engine: Hacker News, Reddit, NewsAPI; keyword topic mapper; score 0.4 frequency + 0.4 engagement + 0.2 recency (24 h decay); direction and momentum.
7.5 Content agents: roadmap, course, assessment, cheat-sheet, flashcard, short-bit, story; one shared Gemini client (30 calls per minute).
7.6 Cognitive-load scheduler: energy budget (E_task = 0.6 d² + 0.8 p), score, ultradian bandwidth curve, placement fitness, anti-starvation, diversity, burnout risk, feedback weights, reasoning chain.
7.7 Where the Bayesian retention model fits: research workspace at /bayesian-demo and the recall prototype at /bayesian-demo/recall; not connected to the scheduler.
Then the implementation sections (7.8 to 7.17), with the lead-in paragraph:
7.8 Environment and tools (table). 7.9 Project structure (directory tree figure).
7.10 Data module, split module. 7.11 Model module: Numba FFBS kernel — listing COPIED
VERBATIM from `AnkiFirstRun/dynamic_retention_dt.py` lines 17–90 via \lstinputlisting with
line ranges (do not retype). 7.12 Baselines: FSRS adapter, HLR port. 7.13 Improved models: ours_v2, ours_v3, gbdt (added in Phase 6). 7.14 Metrics module.
7.15 Run orchestration, resume, report generation. 7.16 Testing strategy (276 tests, leakage
label-flip test, known-answer metric tests). 7.17 Reproducibility commands.
Figures: directory tree; module dependency diagram; run pipeline with resume/caching;
testing pyramid. Tables: T7.8 tools; T7.9 modules; T7.10 test suites and what they check. 7.18 srs-benchmark modules (Experiment 6), including the gap-analysis modules.

## Chapter 8 — Conclusion (`chapters/ch8_conclusion.tex`)
8.1 Discussion (vs HLR, vs FSRS-6: grades, 2-D state, per-user λ). 8.2 Limitations
(non-convergence & identifiability, single seed/chain, binarised grades, intra-day order,
compute cost, Exp-1 provenance). 8.3 Conclusion. 8.4 Future scope (multi-grade ordinal PG,
per-user λ, 2-D state, informative priors / reparameterisation, interweaving kernel
evaluation, multi-chain long runs on Kaggle, optimal scheduling via control).
Figures: FSRS-6 vs ours structural comparison (TikZ side-by-side); future-work roadmap (TikZ).

## Back matter
References (natbib, `references.bib`, style `plainnat` or `ieeetr`; numeric).
Appendix A: Reproduction commands and environment. Appendix B: Full metric table per gap
(from metrics.csv). Appendix C: Hyper-parameter and prior defaults. Appendix D: Glossary.
