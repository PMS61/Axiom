# Backlog (LOW findings)

## Phase 1
- data.py:113,125 — NaN rating survives filter and is labelled y=0; validate rating ∈ {0..4}.
- data.py:60,78 — download_users only wraps HfHubHTTPError; network errors propagate unwrapped.
- data/anki10k/revlogs/user_id=1/ stray download (git-ignored).
- data.py:102 — relies on file order being chronological; no enforcement/check.
- split.py:25 — DEFAULT_EVENTS_PATH relative to cwd; resolve from repo root.
- split.py:53-55 — unreachable `if user.empty: continue`.
- Users with all reviews on one day get zero train events; runner should warn/skip.
- Cluster bootstrap CIs degenerate with very few users (2); document that CIs need many users.

## Phase 2
- fsrs_model.py fit(): MIN_INFORMATIVE_TRAIN pre-check ignores py-fsrs max_seq_len=64 per card; fallback still caught by equality check.
- Document in EVALUATION.md: py-fsrs optimizer trains only first 64 reviews/card and silently returns defaults under 512 informative reviews.
- hlr.py _loss: zero-train-row user gives "Mean of empty slice" warning + NaN loss_history_.
- hlr.py fit(): hitting max_epochs is silent (only epochs_ shows it).

## Phase 3
- .gitignore: results/**/*.json not ignored → git.dirty flips after a run (run_info also records dirty=true while fsrs_benchmark/ is uncommitted).
- data.py:_user_ids cache never refreshes; written non-atomically.
- Smoke runs with very few users may not exercise the parallel FSRS path (all users fall back).
- report.py legend sits far below the reliability panel (large blank gap); cosmetic.
- supplementary.json values come from a script not kept in the repo; commit it as e.g. fsrs_benchmark/supplementary.py or keep the inline note.
- test_hlr_verify.py::test_fit_on_empty_train_set_does_not_crash emits "Mean of empty slice" RuntimeWarning; silence it.
- Ours sampler gives no progress output (verbose=False in the adapter) and no checkpointing; a 9 h fit is lost on shutdown. Consider verbose logging every 100 sweeps.
- run_info.json loses earlier timings/fallbacks when the first invocation is interrupted; consider writing per-model info into the pred_<model>.json sidecar.
- ours.py progress: first line's ETA still includes numba warm-up, so it is overstated; later lines are accurate.

## Phase 5
- `--thin` is not part of the resume config check (`model_config` in run.py records iters/burn and backend, not thin), so a resumed run with a different `--thin` reuses old draws.
- The full pytest suite can hang when torch and numba test files run in one process; run them individually.
- FSRS-opt on Duolingo falls back for almost all users (115,110 of 115,222), so it is nearly FSRS-6 default there.

## Phases 6-7
- Anki chronological order is only documented (Phase 7 experiments doc, Task 7.3 notes), not enforced by a check in the loader.
- The Phase 7 task 7.1 ensemble (v1 + v2 weighted, on validation) was not completed: the v1 validation fits are too slow locally (3-9 h).
- A GRU sequence model (task 7.4) was not tried. It would need Kaggle GPU time.
- Constant-recall baselines are still pending (add to `report.py` after Phase 5).

## fx (feature-engineering push, 2026-11-20)
- LOW features_x.py: pd.factorize gives -1 for a null card_id; numba kernels would index out of range (not in data). Guard/assert.
- LOW features_x.py carddepth: max_success_gap sentinel -1 ignores a successful non-first review with elapsed_days -1 (not in data).
- LOW val_plus.check_users guards only 1-1000; fx_eval guards its own users.
