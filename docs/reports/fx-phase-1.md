# FX phase 1 report: harness (2026-11-20)

Built
- `fsrs_benchmark/srsb/features_x.py`: group registry (GROUPS / GROUP_COLUMNS), `user_group_table` (scored rows of
  one user, aligned to the base feature cache via the seq event cache), per-group cache
  `data/anki10k/fx_cache/<group>/<group_code_hash>/u<uid>.npz` (key = group source + helpers + review_stream source;
  meta stamps of revlog/cards/decks/seq-cache files), leak helper `assert_past_only`, first group `ratios`.
- `fsrs_benchmark/srsb/fx_eval.py`: base 78 vs base + groups on identical rows (grade_target sample, holdout, final
  LightGBM params), validation 8001-8100, compare tables, paired bootstrap (new - base), gain ranks; base reuse only
  when users/rows/params/max_rounds/patience/feature cache all match; user guard (train 2001-8000, eval 8001-8100).

Tested: 46 tests (builder + verifier) pass: formulas on hand-computed toy streams, past-only on real users 2001 and
8002 with planted-leak controls, alignment with the base cache, cache invalidation, reuse rules, user guard.

Bugs found and fixed: whole-file cache key (adding a group would invalidate all caches) -> per-group key with input
stamps; leak helper did not perturb is_first/dt_days; user ranges 1001-2000 and >= 9000 not guarded; base reuse
ignored params/max_rounds.

Backlog: shared `val_plus.check_users` still guards only 1-1000 (other modules use 1001-2000 ids as fixtures);
fx_eval itself guards its users.

Next (phase 2): groups carddepth, tod, interference, weekday, session, deckrecent, profile; each measured alone.
