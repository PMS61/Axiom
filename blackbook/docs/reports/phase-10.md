# Phase 10 report: Experiment 6 gap analysis (validation only), 2026-11-22

## Built
- FACTS §15 (Experiment 6 gap analysis, copied verbatim from the paper FACTS: srsb_test and srsb_gap blocks) and §16
  (sources of the Experiment 6 numbers the book already used; derived values show the arithmetic).
- Data: `figures/data/srsb_gap.csv`, `srsb_ablation.csv` (copies of paper/data); figure `fig_exp6_gap.pdf` from
  `scripts/make_figures.py` (`fig_exp6_gap`, axis from 0.22, RWKV-Instant as a dashed line). The script reads results from
  `AXIOM_ROOT` (needed from a worktree).
- Ch 5 "Keyed Recall Statistics": EWM equation, read-before-update, the 1,036 and 210 candidate sets, smoothing rates from
  mega.py `specs()`/`specs2()`, condensation to 410 columns.
- Ch 6 "After the Freeze: Where the Remaining Gap Lies (Validation Only)": RWKV-Instant ablation table (34 users), gap table
  (Table 6.24: one line per model, footnotesize; 100-user log loss, minus base with 99% CI, 87-user log loss, RWKV minus model with 99% CI), the figure, the 55% sentence, the
  small-model result, a negative-result paragraph; one Summary of Findings item.
- Ch 1 summary, abstract (one sentence), Ch 7 srs-benchmark modules (mega.py, mega_eval.py, rwkv_re/align.py,
  rwkv_re/ablate_score.py; leak-tested vs untested modules listed), Ch 8 limitations (validation only, 87 of 100 users, 34-user
  ablation, ids upper bound) and future scope ("prepared for submission to EDM 2027"), appendix commands, CHANGELOG 2026-11-22.

## Tested
Thirteen test files, each run alone (AXIOM_ROOT=/home/amal/fyp/Axiom):
test_bib 57, test_binhex 20, test_build 18, test_chapters 119 (7 skipped), test_diagrams 147, test_exp4_content 50,
test_exp4_results 22, test_figures 71, test_phase10_gap 25, test_phase7_format 32, test_phase8_structure 96,
test_phase9_results 28, test_summary_report 15. Total 700 passed, 7 skipped, 0 failed. Build: 0 undefined references,
0 overfull boxes over 10 pt, no text past the right margin.

## Bugs found and fixed
- Figure: axis started at 0 (differences invisible); RWKV label struck through by its line; usage note lacked AXIOM_ROOT.
- Ch 5/6 wording: an unsupported timing figure; a paper-source note left in the text; "0.0022" with no source; "0.37" for 0.369;
  "2,762,884" with no source (now "2.76 million"); "0.015" for a derived 0.0149; the alpha list omitted Hard/Easy singles.
- Table layout: my helper matched the first table in the file and altered the Experiment 1 paired table (reverted).
- Overflowing Ch 6 tables (pages 112 to 117): reduced, reflowed; the gap table is one line per model with no resizebox.
- references.bib: an uncited malformed entry (key `inproceedings`) removed; the Elo and RWKV references are kept and marked
  unverified in FACTS §7.
- Ch 7 and Ch 8 claims: "each module has leak tests" was false and is replaced by the list of modules that do and do not
  have leak tests; "selected on 100 validation users" corrected to users 8001 to 8050; RWKV-Instant training users corrected to
  101 to 4,999 (results/srsb_rwkv/RESULTS.md).

## Pre-existing failures fixed (11 failing on the branch before this phase)
- Numbers in the book that FACTS lacked: FACTS §16 added with sources (GBDT-EXPERIMENT-LOG section D and result files).
- ch3 test: interpreter from sys.executable instead of a worktree path.
- Abstract tests: the teammate's plain abstract (2026-11-19) replaces the old wording the tests required.
- Bibliography count and an uncited entry: count updated, entry removed.
- Certificate: the teammate removed the student table; names are checked on the title page and declaration.
- Front matter: Information Technology, Sem VII (teammate's change) reflected in the test.
- Outline and label/figure/table/equation baselines: updated, each with the reason in a comment.
- Margin overflow in Ch 6 tables.
- test_phase9 and test_figures read results from AXIOM_ROOT.

## Decisions (orchestrator to confirm)
- `\NumBenchTests` = 748, the count of `pytest --collect-only` in this branch's fsrs_benchmark. The main checkout collects
  1,098; the book count follows the branch the book is built from.
- Test expectations that encoded the old abstract or front matter were updated, not the teammate's text.
- Unverified references (Elo, RWKV) kept with an explicit "not verified" note in FACTS §7.

## Known limits
- Experiment 6 numbers are validation only; the 87-user comparison excludes the 13 largest users (memory).
- The keyed statistics were not run on test users; no claim for the test set.
- The RWKV parameter count is given as 2.76 million; no result file gives the exact count.
- The Kaggle cell named in the brief is not in the repository; appendix commands are the local mega_eval forms.
- Tracked artifacts main.pdf and figures/tikz/gallery.pdf change on each build.

## LOW backlog
- Some floats sit 2 to 3 pages after their first reference (Phase 9 backlog, unchanged).
- Table 6.24 is set in footnotesize to fit the text width; a wider text block would allow \small.
