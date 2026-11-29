# Full feature-engineering push for the GBDT (srs-benchmark)

Branch `exp/srsb-fx` (cut from `exp/srsb-seq`). Repo `/home/amal/fyp/Axiom`. Python `.venv/bin/python`, run with
`PYTHONPATH=.` from the repo root. Tests: `PYTHONPATH=. .venv/bin/python -m pytest -q fsrs_benchmark/tests/<file>`.

## Intent

The final model (GBDT on 78 features + per-user online layer) is 0.017 weighted log loss behind RWKV-Instant on
validation. Measured (see `results/srsb_seq/validation_summary.md`): the gap is ranking, not calibration (oracle
recalibration recovers <= 0.003); the 78 features are informative but redundant; the missing piece is NEW
information. RWKV's code shows inputs we lack. This push adds feature groups that carry new information, measures
each group's validation gain with a paired confidence interval, and keeps only groups that help.

## Rules (all tasks)

- Past-only: the features of review t use only rows strictly before t, plus what is shown before the answer of t:
  its card_id, day_offset, elapsed_days, elapsed_seconds, state, and the card's note/deck/preset ids. Never the
  rating, y or duration of row t or later rows. Every group gets a leak test: changing rating/duration of rows >= t
  (and appending rows after t) must not change the features of rows <= t... precisely: features of rows < t are
  unchanged when any column of rows >= t changes, and features of row t are unchanged when rating/duration of
  rows >= t change.
- Users: train 2001-2300, validation 8001-8100 only. Never 1-2000 or >= 9000 (tests must not read them).
- At most one heavy local job (PC has 19 GB RAM). Feature computation for 400 users uses <= 4 worker processes.
- No new dependencies. numpy/pandas/numba are available. Keep each group in its own function.
- Commit as `git -c user.name=Amal-Verma -c user.email=abverma_b23@it.vjti.ac.in commit ...`, no Claude lines.
- Do not touch `blackbook/` or `paper/`.

## Data facts the builder needs

- Raw revlog per user: `data/anki10k/revlogs/user_id=<u>/data.parquet`, columns card_id, day_offset, rating (1-4),
  state, duration (ms), elapsed_days (-1 on a card's first review), elapsed_seconds (-1 on first review).
- `fsrs_benchmark.srsb.run_gbdt.review_stream(raw, max_card_reviews)` gives the user's stream in time order,
  indexed by review_th, with columns card_id, rating, elapsed_days, day_offset, state, duration, elapsed_seconds,
  y, is_first, dt_days. Use `max_card_reviews = 128` (= cfg.max_seq_len * 2, as everywhere else).
- Side tables: `data/anki10k/cards/user_id=<u>/data.parquet` (card_id, note_id, deck_id) and
  `data/anki10k/decks/user_id=<u>/data.parquet` (deck_id, parent_id, preset_id); may be missing -> NaN features.
- Scored rows and their order: the seq event cache `data/anki10k/seq_cache/u<u>.npz` (built for 2001-2300 and
  8001-8100) holds `review_th` (stream order) and boolean `scored`; the scored rows in stream order are exactly the
  rows of the base feature cache (`val_plus.cache_dir_for(Path("data/anki10k")) / f"u{u}.npz"`, keys X, y, test,
  meta_*), in the same order. `fsrs_benchmark/srsb/grade_target.py::load_user` shows how both are loaded and
  checked against each other.
- Base 78 features: names in `results/srsb_beat/final/gbdt_test1000.jsonl.run_info.json` ("features"), LightGBM
  params there too ("params").

## Phase 1: harness

### Task 1.1: `fsrs_benchmark/srsb/features_x.py` skeleton + group registry + cache

- `GROUPS: dict[str, Callable[[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None], pd.DataFrame]]` mapping
  group name -> function(stream, cards, decks) returning a DataFrame indexed like `stream` with that group's
  columns (float64; NaN allowed).
- `group_columns(name) -> list[str]`.
- `user_group_table(uid, group, data_dir=Path("data/anki10k"), cache_dir=Path("data/anki10k/fx_cache")) ->
  np.ndarray [n_scored, n_cols] float32`: reads raw + side tables, builds the stream, computes the group, selects
  the scored rows using the seq cache (`review_th[scored]`), caches to `<cache_dir>/<group>/<code_hash>/u<uid>.npz`
  where code_hash = sha256 of features_x.py source (first 16 hex). Raises if the scored review_th are missing from
  the stream.
- One trivial group `"ratios"` to exercise the harness (see Task 2.1 for its content; implement it here).
- Tests `fsrs_benchmark/tests/test_features_x.py`: registry, cache hit/miss on code change, alignment (n rows ==
  base cache rows for users 2001 and 8002; y from seq cache equals base y), leak test helper
  `assert_past_only(group_fn, stream)` that perturbs rows >= t for several t and checks the rules above.

### Task 1.2: `fsrs_benchmark/srsb/fx_eval.py` (evaluation CLI)

- `python -m fsrs_benchmark.srsb.fx_eval --groups ratios,carddepth --base all --max_train_rows 4000000
  --out results/srsb_fx/<name>` trains LightGBM (final params, early stopping on the fixed 10% holdout users
  `run_gbdt.holdout_users`, binary objective) on base 78 (+ the groups), and the BASE alone on the same rows
  (same seeded per-user row sample as grade_target.py), scores validation test rows, writes per-user jsonl for both,
  and prints: weighted log loss, AUC_w, and the paired user-bootstrap difference (new - base) with 99% CI
  (reuse `grade_target.paired_boot`) plus gain importance of the new columns.
- `--base_cache <dir>`: if the base model's jsonl already exists there with the same rows setting, reuse it.
- Group tables computed with a 4-process pool (spawn) in parallel per user.
- Test: tiny run (train 2001-2010, eval 8002, max_rounds 20) end to end on disk data.

## Phase 2: feature groups (one task each; each with docstring formulas + leak test + unit test on a toy stream)

Notation: stream rows in time order; for row t of card c: prev = the card's previous row; el = elapsed_days of t
(days since the card's previous review), es = elapsed_seconds of t.

- **2.1 ratios** (implemented in 1.1): `el_over_gap1` = el / max(prev gap, 1) where prev gap = el of prev
  (NaN if fewer than 2 earlier reviews), `el_over_maxgap` = el / max(max earlier el of the card, 1),
  `el_over_last_success_gap` = el / max(el of the card's most recent earlier SUCCESSFUL review, 1),
  `gap_ratio12` = el of prev / max(el of the review before prev, 1).
- **2.2 carddepth**: `streak` = number of consecutive successes of the card ending at prev (0 if prev failed),
  `since_lapse_reviews` = card reviews since its last failure (NaN if never failed), `since_lapse_days` = day_offset
  of t - day_offset of last failure, `lapses_last5` = failures among the card's last 5 reviews, `hard_last5`
  = rating-2 count among the last 5, `easy_last5` = rating-4 count, `max_success_gap` = max el over the card's
  earlier successful reviews, `card_dur_trend` = mean duration of the card's last 2 reviews / mean of all its
  earlier reviews.
- **2.3 tod** (time of day, from elapsed_seconds, RWKV style): `tod_shift_sin`, `tod_shift_cos` = sin/cos of
  2*pi*(es mod 86400)/86400 (NaN on first review); `tod_cum_sin`, `tod_cum_cos` = same on the cumulative
  elapsed_seconds of the card up to and including t (time of day relative to the card's first review);
  `es_minus_days` = es/86400 - el (fractional-day part, signed).
- **2.4 interference**: `new_since_card` = number of first reviews (any card) between prev and t;
  `log_new_since_card` = log1p of it; `reviews_since_card_today` = reviews today before t of other cards;
  `new_today_before` = first reviews today before t.
- **2.5 weekday**: d = (day_offset - user's first day_offset) mod 7; `dow` = d; `dow_rate` = the user's recall rate
  on earlier scored-like rows (not first, elapsed_days >= 1) with the same d (smoothed: (sum y + 2*u_rate)/(n + 2)
  where u_rate is the user's earlier overall rate, 0.9 if none), `dow_n` = count.
- **2.6 session**: per day: `dur_today_min` = sum of durations (ms, capped at 60000 each) of earlier rows today /
  60000; `dur_last10_rel` = mean duration of the user's last 10 rows / the user's earlier mean duration;
  `fail_streak_user` = consecutive failures of the user ending at t-1; `succ_streak_user` = consecutive successes;
  `fails_last20` = failures among the user's last 20 rows.
- **2.7 deckrecent**: `deck_ewm20` = EWM (alpha 0.1) of y over earlier rows of the same deck (NaN if none),
  `deck_new_today` = first reviews today in this deck before t, `note_reviews_today` = earlier reviews today of
  cards of the same note (excluding this card), `deck_days_since` = days since the deck's previous review.

- **2.8 profile** (learner style; the user's clustering idea as features, past-only running values):
  `share_g1..share_g4` = the user's earlier share of each grade on non-first reviews; `hard_next_fail`,
  `good_next_fail`, `easy_next_fail` = among the user's earlier non-first reviews with that grade whose card was
  reviewed again, the share whose NEXT review of that card failed (only counting next reviews that happened before t;
  smoothed toward the user's fail rate with weight 5); `mean_log_el_user`, `sd_log_el_user` = running mean / sd of
  log1p(el) over earlier non-first reviews; `dur_cv_user` = running coefficient of variation of duration;
  `prof_k`, `prof_d0..prof_d{K-1}` = k-means (K=6, fitted ONCE on the training users' end-of-stream profile vectors
  [share_g1..4, hard_next_fail, mean_log_el_user, sd_log_el_user, dur_cv_user], standardized, centroids saved to
  `results/srsb_fx/profile_centroids.json`) label and distances of the CURRENT running profile vector.

After each group: the orchestrator runs fx_eval with that group alone on top of base, records the gain and CI in
`results/srsb_fx/RESULTS.md`.

## Phase 3: combine

- Task 3.0 (trainer bake-off, after the feature set is chosen): on identical rows and the chosen features, compare
  LightGBM final params vs (a) 255 leaves lr 0.02, (b) linear_tree=True, (c) DART, (d) 12M rows, (e) XGBoost hist,
  (f) CatBoost, (g) small MLP on standardized features (torch). Paired CI vs the LightGBM baseline. Expected
  gain small (63 vs 15 leaves gave 0.001; 1,500 users gave 0.002); kept only if the CI clearly favours it.

- Task 3.1: fx_eval with all groups whose single-group gain is < 0 (helps) with the CI upper end <= +0.0005; then
  greedy backward removal if any group hurts in the combination. Record.
- Task 3.2: online layer on top of the best GBDT (reuse `online_adapt` design/kernel; online layer needs features
  for all stream rows, computed the same way) on validation; record final validation number vs RWKV-Instant.
- Task 3.3: report `docs/reports/fx-phase-3.md`; update `results/srsb_fx/RESULTS.md`.

## Done means

Each group: tests pass (incl. leak test), validation gain measured with CI and recorded. Final: best feature set and
its validation result with and without the online layer, relative to RWKV-Instant and to the current final model.
