# Phase 9 report: Experiment 5 + consistency + polish (2026-11-17)

## Built
- Ch 6 new section "Experiment 5: Constant Floors, Robustness and srs-benchmark": floors table + fig_exp5_floors,
  three-seed Anki table + GBDT−FSRS-opt CIs, srs-benchmark table (12 models, weighted/unweighted LL and AUC) + paired
  99% CIs, leakage-pitfall paragraph; Cross-Dataset and Summary of Findings updated. Numbers from paper/FACTS.md (FACTS §13).
- Consistency: abstract (five experiments, still one page), Ch 1 RQ5/objective/contribution, Ch 2 srs-benchmark text,
  Ch 6 published-numbers context, Ch 8 (What Experiment 5 adds, limitations, conclusion, future scope, "prepared for
  submission to EDM 2027"), appendix Exp 5 commands (from run_info.json), \NumBenchTests 599, GRU/LSTM abbreviations.
- Polish: all overfull boxes fixed (0), floors figure relabelled, all 158 pages reviewed in contact sheets.

## Tested
tests/test_phase9_results.py (28). Full suite 674 passed, 7 skipped, 0 failed (orchestrator re-ran).

## Bugs found and fixed
srs table bold on wrong cell; weighted comparison omitted RWKV-Instant; unscoped "best" claims; EDM wording; abstract
omitted RWKV-Curve tie; appendix srs command missing --max_train_rows; seeds wording vs v1 exception.

## Known limits
Some floats sit 2–3 pages after first reference (BACKLOG). Anki per-user and smoothed floors nearly coincide in the figure.
