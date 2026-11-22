# Phase 4 report: Chapters 4–5

## Built
- ch4_methodology.tex (~17 pp): OU SDE and its exact scalar discretisation (Van Loan mentioned only for d > 1),
  practice rate κ, hierarchical mean with the lagged outcome, logistic observation, PG augmentation (series truncated at
  L = 200), scalar FFBS, effects regression (d = 1 − φ, first reviews with q = 1), IG updates, MH for λ/κ with
  σ² integrated out (Q(λ), N_tr), Algorithm 4.1 (sweep) and 4.2 (prediction: warm/cold paths, FACTS §10),
  diagnostics (split R̂, Geyer ESS), balanced inference rationale, complexity O(N_seq·T_max), ≈14 s/sweep.
  7 diagrams, Tables 4.1 priors and 4.2 complexity. symbols.tex is now a longtable with the new symbols.
- ch5_implementation.tex (~14 pp): environment, directory tree, modules, verbatim listings (FFBS kernel 17–18 +
  23–89 with the docstring omitted; _dyn 185–192; sample_pg1 45–67), with captions from a custom counter (non-floating,
  breakable). Baselines, metrics, run/resume, testing (\NumBenchTests{}), reproducibility. Tables 5.1–5.3.
- Rewritten tk_run_pipeline and tk_test_pyramid (the builder had overwritten the Phase 2 versions; the new ones pass test_diagrams).

## Tested
test_chapters.py: ch4 equations and constants vs code, symbol-uniqueness checks, warm/cold documented,
timing vs FACTS; ch5 listing ranges exact, banned phrases in listed source (honours linerange), modules
and tests exist. New whole-PDF checks: listings printed in full, no text past the right margin.
Suite 360 pass, 4 skipped. PDF 86 pages.

## Bugs found and fixed
μ wrongly said to depend on λ; N used with two meanings; K symbol clash; undocumented cold-card path
(43.5% of scored events, FACTS §10); a wrong sweep time; padded complexity; symbols overflowing the page;
overwritten diagrams; "C-speed" printed from a docstring; listing numbers not matching the source; a silently
clipped listing; right-margin overflows; a wrong equation reference.

## Next phase must know
- A NEW Experiment 3 (full Duolingo) result exists (another session): see FACTS §11 when added. Ch6 must include it.
- Ch6 must define the metrics and discuss identifiability; Ch7 covers the interweaving pilot (no results), the cold path, and limitations.
- Rule: never rewrite existing figures/tikz files except to fix a specific finding.
