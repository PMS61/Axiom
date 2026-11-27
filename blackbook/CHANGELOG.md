# Black book change log

## 2026-11-27: After the freeze (second test set, final attempts, speed)

The final model and the first test results are unchanged. Backup before editing: /home/amal/fyp/backups/docs-2026-11-27/
and branch `backup/blackbook-2026-11-27`.

### Added
- Chapter 6: "Second test set" (users 1001 to 2000, same frozen model, scored once; table `tab:exp6-test2`).
- Chapter 6, Size and speed: "Compiled trees and FSRS-6" (one CPU thread, same machine; table `tab:exp6-speed`): lleaves gives
  identical predictions and 13x faster trees (about 19.4 us per review); FSRS-6 0.1 us compiled, 186 us with py-fsrs; tree
  truncation costs +0.00008 / +0.00017.
- Chapter 6: "Two Final Attempts on Sequence Information (Validation Only)": sibling windows (-0.0006) and a 107,073-parameter
  Transformer (alone 0.3136; blend -0.0009). Three new items in the Summary of Findings.
- Chapter 1 and Chapter 8: one sentence each on the second test set; Chapter 8 lists the two attempts and the speed-test scope.
- FACTS section 17 (verbatim copy of the paper's `srsb_after` block) and test `tests/test_phase11_after.py`.

## 2026-11-22: Experiment 6 gap analysis

Validation users only (8001 to 8100); the final model and the test results are unchanged.

### Added
- Chapter 5: "Keyed Recall Statistics" (EWM equation, the 1,036 and 210 candidate sets and their smoothing rates, condensation to 410 columns).
- Chapter 6: "After the Freeze: Where the Remaining Gap Lies (Validation Only)": RWKV-Instant input ablations (34 users), the
  gap table on 100 and 87 users, the figure `fig_exp6_gap`, the small-model result, and a negative-result paragraph. One item in the Summary of Findings.
- Figure: `fig_exp6_gap` (weighted log loss on the 87 validation users; axis starts at 0.22).
- Chapter 7: the four srs-benchmark modules of the gap analysis (`mega.py`, `mega_eval.py`, `rwkv_re/align.py`, `rwkv_re/ablate_score.py`).
- Chapter 8: validation-only limitations, the 87-of-100 and 34-user caveats, and the EDM 2027 paper as future scope.
- Abstract: one sentence on the validation gap analysis; Chapter 1 summary: one sentence pointing to it.
- Appendix: reproduction commands for the gap analysis and `paper_export --srsb_final`.
- FACTS sections 15 (Experiment 6 gap analysis, copied from the paper FACTS) and 16 (sources of the Experiment 6 numbers used in the book).

### Changed
- Experiment 6 gap table: the RWKV-Instant column is folded into `tab:exp6-gap`.
- Two numbers rewritten to match their sources: "0.37" is now 0.369; the RWKV-Instant parameter count is "2.76 million".
  The "0.0022" low-retention gain was removed because no result file gives it.

### Fixed
- Overflowing tables in Chapter 6 (Experiment 6) reduced in size or wrapped.
- `references.bib`: removed an uncited entry with a malformed key (`inproceedings`).

## 2026-11-19: Experiment 6 (extended GBDT on srs-benchmark)

Base: teammate's version `bb6ee05` (new title, IT degree, Sem VII, HOD and Director names, certificate table removed).
All of those front-matter changes are kept unchanged.

### Fixes
- **`references.bib` added to git.** It was never committed, so the book could not be built from the repository.
- **`figures/logo/vjti_logo.png` added to git.** Same reason (the title page needs it).
- `build.sh` added (`latexmk` wrapper).

### Front matter
- **Abstract rewritten** to Vedaang's brief: two paragraphs, plain language, no heavy keywords. It covers why the problem was
  chosen, which models are documented (FSRS, HLR, the Bayesian model and its MAP variants, the tree model, the published
  neural networks), and an honest view of where each is best. Keywords simplified.
- Abbreviations: added EWMA, RNN, RWKV.

### Chapter 1, Introduction
- Seventh objective: extend the tree model and test it once, after pre-registration, on srs-benchmark (Experiment 6).
- New contribution: "a near-leading, low-cost predictor".
- Summary paragraph: Experiment 6 result (weighted log loss 0.2999 vs 0.2828 for RWKV-Instant and 0.3383 for FSRS-6).

### Chapter 2, Literature
- New paragraph on sequence models and online learner ratings: RWKV and Elo in education.
- New references: `peng2023rwkv` (RWKV, EMNLP Findings 2023) and `pelanek2016elo` (Elo in adaptive educational systems,
  Computers & Education 2016).

### Chapter 3, Dataset
- New subsection **"The srs-benchmark protocol"**:
  - the anki-revlogs-10k collection (9,999 users, about 727M reviews);
  - the review fields and side tables;
  - how grades become binary outcomes, and which reviews are scored;
  - the time-ordered 5-fold split, the metrics and the published models;
  - **Instant vs Curve** models (our GBDT is an Instant model).

### Chapter 5, Algorithms
- New section **"The Extended GBDT and the Online Layer (Experiment 6)"**:
  - a table of the 78 feature groups, and the final model's settings and size (1,047 trees, about 196,000 stored numbers);
  - the online layer equations (6 weights per learner, an Elo-style update, η = 0.003, λ = 0.001);
  - the Elo rating equations used for analysis, and their cold-start limitation.

### Chapter 6, Results: new section "Experiment 6: Closing the Gap on srs-benchmark"
- **Protocol and honesty rules:** train on users 2001–2300, choose settings on 8001–8050, report on 8051–8100,
  pre-registration, one look at test users 1–1000.
- **Development table:** the gap to RWKV-Instant fell from +0.0218 to +0.0133 on validation.
- **Final test table** (log loss and AUC, weighted and unweighted, against all published models): the final model has
  0.2999 / 0.795 weighted and is 2nd of all published models.
- **Paired intervals:**
  - vs GBDT alone: −0.0052;
  - vs RWKV-Instant: +0.0171;
  - vs RWKV-Curve: −0.0143;
  - vs FSRS-6: −0.0384.
- **Where the gain comes from:** the FSRS ablation, feature importance, the Elo-band analysis (FSRS +9.2 / −5.7 points of
  bias), and where the remaining gap sits.
- **What did not help:** per-user boosting, Kalman filter, attention model, residual GRU, user-type experts, MoE gates,
  Elo features and Elo-band experts.
- **Size and speed:** about 196k numbers vs 2.76M parameters; 0.09 ms vs about 96 ms per prediction.
- The chapter introduction now says six experiments, and 4 new items were added to the Summary of Findings.

### Chapter 7, System
- New section "srs-benchmark Modules (Experiment 6)", covering the modules under `fsrs_benchmark/srsb/`, their guards and
  their leak tests.

### Chapter 8, Conclusion
- New subsection "What Experiment 6 adds".
- New paragraph "Limits of Experiment 6":
  - it is an Instant model;
  - the online settings were chosen on 100 users;
  - Elo cold start;
  - Anki-only data;
  - the speed-test scope.
- The conclusion and future scope were updated: a curve version, more users, and sequence models at scale.

### Appendix
- New section with the reproduction commands for Experiment 6 (scoring the frozen GBDT, the online layer, the speed test).

### Not included (still running when written)
- The GBDT-Curve (Curve-type version of the model) vs RWKV-Curve.
- The second test set (users 1001–2000).
