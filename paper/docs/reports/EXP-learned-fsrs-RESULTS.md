# Results: GBDT with learned FSRS (2026-11-17, validation only)

Branch `exp/gbdt-learned-fsrs`. The validation split is EVALUATION 11.3. Each variant is compared with the frozen GBDT on the same validation rows, using a paired user bootstrap with a 95% CI. Negative differences favour the variant.
- Anki (100 users, 74,092 scored rows) ran locally.
- The Duolingo dev sample (26,084 scored rows) ran on Kaggle notebookbe7b428099 Version 2. That run used the 9e2b4ba code, applied as a patch inside the notebook.

| Variant | Anki LL | Δ vs GBDT [95% CI] | Duolingo LL | Δ vs GBDT [95% CI] |
|---|---|---|---|---|
| GBDT (frozen, baseline) | 0.3614 | — | 0.2578 | — |
| 5.A two-stage: per-user optimised FSRS state → GBDT | 0.3629 | +0.0016 [−0.0014, +0.0053] | 0.2578 | +0.0001 [−0.0002, +0.0003] |
| 5.B joint (shared w + GBDT, round 2, fixed in advance) | 0.3625 | +0.0011 [+0.0001, +0.0024] | 0.2601 | +0.0023 [+0.0010, +0.0037] |
| FSRS-6 opt. alone (per user) | 0.3851 | +0.0238 | 0.2894 | +0.0316 |
| FSRS with jointly refit shared w alone | 0.3973 | +0.0360 | 0.2844 | +0.0266 |

The baselines reproduce the known validation numbers: 0.3614 for Anki and 0.2578 for Duolingo.

**Conclusion:** learning the FSRS weights does not help GBDT. The two-stage variant ties the baseline on both datasets. The joint variant is slightly but significantly worse on both. Refitting the shared w does improve FSRS on its own (Duolingo 0.2898 → 0.2844), but GBDT already corrects FSRS through its other features. The first Duolingo joint run (Version 1) was invalid because same-day rows produced extreme logit offsets. That bug was fixed in 9e2b4ba. Nothing goes into the paper or into BayesianScheduler without the user's say. The test set was not used.
