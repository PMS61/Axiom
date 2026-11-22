# Phase 8 report: chapter restructure (2026-11-17)

## Built
- New chapter order (main.tex): 1 Introduction, 2 Literature Survey, 3 Details of the Datasets (ch3_dataset.tex, new),
  4 Proposed System (ch4_system.tex, old ch3), 5 Algorithms and Mathematics (ch5_algorithms.tex, old ch4),
  6 Metrics and Comparison (ch6_metrics.tex, old ch6), 7 Entire Architecture of Axiom (ch7_axiom.tex, new sections +
  old ch5 implementation), 8 Conclusion (ch8_conclusion.tex, old ch7). Old files deleted. Text moved verbatim.
- Ch 3: "Datasets Used" (Anki sample, full Duolingo, srs-benchmark on anki-revlogs-10k) + moved pipeline/split sections.
- Ch 1: Overview (renamed), bold one-line problem statement, Mathematical Background (pp. 23–25, 10 equations, forward
  refs to Ch 5/6), Technical Keywords, Organisation for 8 chapters.
- Ch 7: Overview of Axiom, Technology Stack (Table 7.1), Whole-System Architecture (new Figure 7.1 tk_axiom_architecture),
  Trend Engine, Content Agents, Cognitive-Load Scheduler, Where the Bayesian Retention Model Fits. Every Axiom constant
  recorded with its source file in FACTS §14 (code wins over AXIOM_FINAL_BRIEF.md).

## Tested
tests/test_phase8_structure.py (loss guard: labels/figures/tables/equations; Ch 1 maths checked numerically; Ch 7 claims
checked against client/src). Full suite: 644 passed, 7 skipped, 1 failed (known test_ch3_test_counts_match_code).
Build: 152 pp, 0 errors, 0 undefined refs.

## Bugs found and fixed
"three collections" (two + srs-benchmark); log loss/Brier "reward ranking"; Figure 7.1 cylinder covering boxes; trend
direction rule, multiplier calibration, cheat-sheet output format, Reddit OAuth, HN top 50, bridge limits — all fixed
to match the code.

## Next phase must know
srs-benchmark paragraph in Ch 3 needs a forward ref to Experiment 5. \NumBenchTests still 423 (599 now).
