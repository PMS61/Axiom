# Cheap sequence models, phase 1: data layer and shared trainer

Plan: docs/superpowers/plans/2026-11-19-cheap-sequence-models.md (Tasks 1-3). Spec: docs/superpowers/specs/2026-11-19-cheap-sequence-models-design.md.

## What was built

- `fsrs_benchmark/srsb/seq/events.py`: user guards (`check_user`), per-user event arrays (`events_from_raw`, `user_events`) with an npz cache.
  - Users 1-2000 are always refused. Users 9000-9999 need `final=True` and `paper/docs/PREREG-SEQ.md` committed in HEAD (checked with `git cat-file`, cached per process).
  - The cache is reused only when its meta (schema, max_seq_len, n_splits, resolved data dir) matches. Writes are atomic.
  - Pre features (9): log card gap, log user gap, is-first, is-same-day, state one-hot. Post features (7): rating one-hot, y, log duration (capped at 60 s), cap flag. All finite.
- `fsrs_benchmark/srsb/seq/train.py`: the model interface (`init_state`, `step`, `update` with the `active` padding mask), `run_chunk`, `train` (AdamW, clip 1.0, chunked truncated BPTT, length-sorted batches), `predict_user` / `predict_users`, `score_users` (srs-benchmark jsonl via `R.user_metrics`, atomic write), and `ConstModel`.
- Tests: `test_seq_events.py`, `test_seq_events_verify.py`, `test_seq_train.py`, `test_seq_train_verify.py`.

## Tests

`.venv/bin/python -m pytest fsrs_benchmark/tests/test_seq_events.py fsrs_benchmark/tests/test_seq_events_verify.py fsrs_benchmark/tests/test_seq_train.py fsrs_benchmark/tests/test_seq_train_verify.py -q` gives 66 passed, 0 skipped, 0 xfail, in about 95 s.

Covered: guards and boundaries; scored and test rows equal srs-benchmark's loader rows (users 2301, 2302, 8002); features past-only (rewriting future answers leaves earlier pre/post rows identical); edge values (duration 0, cap, negative elapsed); users without scored rows; the event cache and its stale check; the 128-review card cap against an independent oracle; chunked equals unchunked; padding leaves states unchanged; ConstModel learns the base rate; NaN logits are refused; score_users skips users with no test rows and writes nothing on refusal.

Phase-1 smoke (`test_real_users_smoke`): ConstModel trained one epoch on 2301-2303, scored on 8002 and 8052. A synthetic user with no scored rows is skipped.

## Known limits

- Speed: the time loop is pure Python, one step per review. ConstModel predicts 431,480 events (user 8001) in about 8 s, so about 19 us per review. A real model with several ops per step will cost more (the coordinator's estimate is about 120 us per review). The 1 ms CPU budget is for Task 6 to measure.
- Event build dominates test time: building 2301 or 8001 from raw takes roughly 20-30 s. User 8001 has 431k events. Tests therefore use small users, and 8001 is only used by the run CLI.
- `train` does one optimizer step per chunk per batch, so the number of steps depends on chunk size.
- The lowess RuntimeWarning in the metrics comes from constant predictions (all p equal). It is harmless.
- The cache key is the user id plus meta, not a hash of the raw file. A changed raw file in the same data dir would not invalidate the cache.
- LOW findings from verification are tracked in paper/docs/BACKLOG.md, as directed (not checked by the builder).

## Next

Phase 2 (Tasks 4-6): model A (`model_a.py`), model B (`model_b.py`), CLI and live speed. Both models implement the interface in `train.py`.

## Closing check (verifier)
- Full suite: 810 passed, 2 failed, 2 xfailed. Both failures are pre-existing and outside seq code (test_moe crossfit split; test_task52_54 resume config); logged in paper/docs/BACKLOG.md.
- End to end on real data (train 2301, score 8001/8002): finite, sane metrics; guards hold; no temp files left.
- Smoke test scores 8002 and 8052 (both validation range). Known limit: max_events=32768 per user per epoch.
