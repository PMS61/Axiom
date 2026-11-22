# Phase 5 report: results, conclusion, front/back matter, polish

## Built
- 8 new data figures (Exp 3 Duolingo ×5, cross-dataset, Task 3 pass/fail, warm/cold); fig_overall_bars redrawn.
- ch6_results.tex (~28 pp): metrics; Exp 1; Exp 2 (Anki 100 users) incl. warm/cold; Exp 3 (full Duolingo) with
  caveats and a per-user quartile table; cross-dataset comparison (reasons framed as hypotheses); MCMC diagnostics and
  identifiability; Task 3 sampler study; cost; summary.
- ch7_conclusion.tex: discussion, limitations, conclusion (answers the RQs), future scope; Figures 7.1–7.2.
- Abstract (~340 words, one page), Appendices A (commands) B (full per-gap tables from metrics.csv) C (priors, run
  settings) D (glossary). Ch1/2/3/5 sentence-level updates for three experiments; \nocite{*} removed.
- Polish: overfull boxes ≤ 3.2 pt (four left, accepted), floats, terminology ("proposed model"), diagram label fixes,
  symbols extended, sentence-case captions, verbatim font leak fixed.

## Tested
414 pass, 6 skipped. New: ch6/ch7/abstract/appendix registry entries, bold-best and asterisk-iff-CI checks,
Exp 3 figure values vs result files, a heavy-user-claim guard, FSRS-loss statements must name their dataset,
appendix tables vs metrics.csv, Duolingo command vs run_info.json, all bib entries cited.
Final whole-PDF review at 50 dpi plus key pages at 200–300 dpi.

## Bugs found and fixed
Overlapping figure labels; a cold-path claim that overreached; a WRONG "gain concentrated in heavy users" claim
(it came from the orchestrator's FACTS; corrected by recomputation); missing caveats in the summary; the provenance of the
LagLogit bootstrap row; a "minority" overstatement; an R̂ claim false for Exp 1; undated "worse than FSRS" statements
in Ch1/Ch2; a verbatim font leak; DFD and sequence label collisions.
