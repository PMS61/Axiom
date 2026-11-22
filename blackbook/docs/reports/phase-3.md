# Phase 3 report: Chapters 1–3

## Built
- ch1_introduction.tex (~7 pp): background, motivation, problem statement (OU + logistic, one-step-ahead),
  objectives, scope, honest contributions, organisation. Figures 1.1–1.3.
- ch2_literature.tex (~12 pp): classical schedulers, HLR (squared loss + AdaGrad, AUC 0.538 in paper),
  PPE (context only), FSRS, HOUM (title only), Bayesian state-space and PG, cognitive-science papers
  described from their own abstracts (motivate, never validate), Tables 2.1–2.2, Figures 2.1–2.3.
- ch3_design.tex (~13 pp): FR1–15, NFR1–8 with measured values, architecture, DFD 0/1, use case, class,
  sequence, activity, event pipeline, split timeline; Table 3.3 = 14 event columns checked against split.py.
- config.tex: \NumBenchTests = 349 (reported-pipeline tests; 367 collected minus 18 OursV2).

## Tested
tests/test_chapters.py: TODOs, sections, figure/table refs and proximity, cite keys, forbidden-claim
regexes, a number fact-check against FACTS, event columns vs split.py, FR functions exist in code,
OursV2 absent, test-count macro vs pytest collection. Suite: 323 pass, 2 skipped. Build: 56 pages, clean.

## Bugs found and fixed
Unsupported scale claim; HLR mis-described (linear feature, logistic loss); Fordyce misreported;
Leitner intervals not marked illustrative; uncited unverified refs; a verification note printed;
stale test count (276); Layer-4/DFD inconsistency; incomplete NFR7 list; architecture order.

## Next phases must know (promises made by Ch1–3)
- Ch4 must give the full model, the exact scalar OU discretisation, and the truncated PG series (200 terms).
- Ch6 must define log loss, Brier, AUC, ECE and mean bias; discuss identifiability (λ–σ² ridge, rank-deficient design).
- Ch7 must cover the interweaving pilot (no results) and limitations.
- Use \NumBenchTests{} for test counts. Never mention OursV2 (not reported).
- Terminology: "the proposed model" in prose, "Ours" in legends and tables (unify in Phase 5).
