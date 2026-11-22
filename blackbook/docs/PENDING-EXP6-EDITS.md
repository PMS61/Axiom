# Pending black book edits (Experiment 6), recorded 2026-11-19 ~02:10

Rule from the user: do NOT edit until the srs-benchmark final test (GBDT + online on users 1-1000) has finished.
Then make all edits in one pass with real numbers. No placeholders. Pending runs that are not done by then
(GBDT-Curve, second test set) are left out or added in a later pass, never as placeholders.

Planned changes (approved list):
1. Abstract.
2. Ch1: objective + contribution + summary paragraph.
3. Ch2: srs-benchmark Instant vs Curve; Elo in education (citation).
4. Ch5: extended GBDT (78 features), online layer equations, Elo definition + cold start, GBDT-Curve (if validated).
5. Ch6: Experiment 6 section (protocol, pre-registration, progression, final test table with log loss and AUC and paired CIs,
   FSRS ablation, Elo bands, negative results, size/speed, Instant vs Curve); update Computational Cost and Summary of Findings.
6. Ch7: new srsb modules.
7. Ch8: conclusions, RQ answers, limitations, future work.
8. Appendices: reproduction commands.
9. Abbreviations: Elo, EWMA, RWKV, AUC.
10. Optional figures: gap progression, Elo bands.
11. srs-benchmark content: make sure the book explains what srs-benchmark is (collection, 10k users, protocol,
    published models, leaderboard) if not already there (ch3 line ~34 and ch6 Exp 5 have some).

Teammate (Vedaang) instruction for the abstract:
- Two paragraphs only.
- No heavy technical keywords; keep it generic.
- Focus on: why the problem was chosen, which models the report documents, and an honest assessment of where each model is best.

Keep the teammate's front-matter changes (title, IT degree, Sem VII, HOD/Director names, certificate table removed).

2026-11-19 ~03:00, user: do NOT add the GBDT-Curve model (results or description) to the black book, slides or guide
without asking the user first, even after its validation run finishes.
