# Phase 6 report: Experiment 4 (v2, v3, GBDT) + short summary report (2026-11-06 to 2026-11-09)

## Built
- FACTS §12 (orchestrator): v2/v3/GBDT facts, final test numbers, paired CIs, user wins, overfitting checks,
  disclosures (a)–(i), related work, 8 bib entries, runtime notes.
- 3 figures (fig_exp4_overall_bars, fig_exp4_paired_forest, fig_exp4_overfit) in make_figures.py.
- Ch4 section "Improved Models: v2, v3 and GBDT" (equations, GBDT feature table, leakage rules); Ch5 section on
  ours_v2/ours_v3/gbdt with verbatim FROZEN_KWARGS.
- Ch6 section "Experiment 4: Improved Models" (tables, paired CIs, user wins, overfitting, same-session leak, all
  disclosures, related work, cost); Cross-Dataset + Summary of Findings updated; abstract, Ch1 (RQ4), Ch2, Ch7, appendix
  commands updated. Book: 142 pages.
- Separate 4-page summary report: /home/amal/fyp/Axiom/docs/report/Summary_Report.pdf (HLR, FSRS-6, v1, GBDT only).

## Tested
505 passed, 6 skipped (new: tests/test_exp4_content.py, test_exp4_results.py, test_summary_report.py). Build 0 errors,
0 undefined refs, 4 overfull boxes (the accepted Phase 5 ones).

## Bugs found and fixed
v2/v3 have SIX user effects, not five (also fixed in the repo docs); GBDT table missed dt_days; unreadable figure ticks
and touching labels; v3 penalty equation; abstract over one page; appendix commands vs run_info (--device auto,
--resume); unscoped "best" sentences; unsourced runtimes; 2,004 users wording; 7.5 vs 7.6 h; Anki mean-bias tie note.

## Known limits / user to-dos
[GUIDE NAME], [HOD NAME] placeholders in front matter; blackbook/ is not committed (personal data).
