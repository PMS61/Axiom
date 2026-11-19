# Cheap Sequence Models (A: stream model, B: learned memory model) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. In this repo the user's CLAUDE.md workflow applies: one Haiku builder and one Haiku verifier per phase, verify after every task, fix loop until NO FINDINGS.

**Goal:** Two cheap models that read the raw review stream (A: user GRU + per-card memory, at most 300k parameters; B: learned FSRS-like memory, at most 40k parameters), trained on Kaggle on users 2301-5300, chosen on 8001-8100, pre-registered, then scored once on 9000-9999 against RWKV-Instant.

**Architecture:** One shared per-user event cache (`seq/events.py`) feeds one shared trainer/evaluator (`seq/train.py`) that runs any model with the `step` interface below, in chunks with carried state (truncated BPTT). Models A and B are two files implementing that interface. A CLI (`seq/run.py`) trains, scores the benchmark's test rows, writes srs-benchmark jsonl, and compares with published models through the existing `compare.py`.

**Tech Stack:** Python 3.12, PyTorch, numpy, pandas; srs-benchmark loader via `fsrs_benchmark.srsb.run_gbdt` (`R`); Kaggle GPU notebooks for training.

**Spec:** `docs/superpowers/specs/2026-11-19-cheap-sequence-models-design.md`

## Global Constraints

- Branch `exp/srsb-seq`. Commit each verified task locally as `Amal-Verma <abverma_b23@it.vjti.ac.in>`; no `Co-Authored-By: Claude` or `Claude-Session` lines; never push unless the user says.
- Users: train 2301-5300; validation (all choices) 8001-8100; development report 8101-8200 (read once per approach); final test 9000-9999 only with `--final` and a committed `paper/docs/PREREG-SEQ.md`. Users 1-2000 are always refused.
- Budget: A at most 300,000 parameters, B at most 40,000; under 1 ms per review end to end on one CPU thread.
- Scored rows: exactly srs-benchmark's (`loader.load_user_data(uid)` rows), metrics on their TimeSeriesSplit test rows via `R.test_row_mask`, metrics via `R.user_metrics`, output lines `{"user", "size", "metrics"}` like `results/srsb_beat/final/online_test1000.jsonl`.
- Inputs known before review t may use rows < t plus row t's pre-answer fields; rating, y and duration of row t are used only to update state after the prediction.
- At most one heavy local job; anything over ~20 users of training runs on Kaggle.
- HF token from `Axiom/.secrets/hf_token`, never printed; test the key with one tiny download before any remote run.
- Run tests with `.venv/bin/python -m pytest fsrs_benchmark/tests/<file> -q` from `/home/amal/fyp/Axiom`.

## Review Focus

- A user with a single card or only first reviews (no scored rows): must be skipped and listed in run_info, not crash. Test in Task 1 and Task 3.
- Very long streams (100k+ events) at eval: memory must stay bounded (chunked, card table sized to the user's card count). Test in Task 3 (chunked == unchunked on a 5,000-event synthetic user).
- Cards with more than `cfg.max_seq_len * 2` reviews: `R.review_stream` drops later reviews; the event cache must use the same stream so scored rows still match. Test in Task 1 (scored rows equal the loader's rows on a real local user).
- Duration of 0 or over the 60 s cap, and negative `elapsed_seconds` on first reviews: features must be finite. Test in Task 1.
- A requested user range that is not on disk (no `--download`): clear error naming the missing ids. Test in Task 5.

## File Structure

- Create `fsrs_benchmark/srsb/seq/__init__.py` (empty).
- Create `fsrs_benchmark/srsb/seq/events.py`: user guards, per-user event arrays, npz cache.
- Create `fsrs_benchmark/srsb/seq/train.py`: batching, chunked training loop, per-user prediction, metrics/jsonl.
- Create `fsrs_benchmark/srsb/seq/model_a.py`: `StreamModel` (approach A).
- Create `fsrs_benchmark/srsb/seq/model_b.py`: `MemoryModel` (approach B).
- Create `fsrs_benchmark/srsb/seq/run.py`: CLI.
- Create `fsrs_benchmark/srsb/seq/speed.py`: live CPU timing.
- Create `fsrs_benchmark/srsb/seq/kaggle_cell.py`: writes the notebook cell text for Kaggle runs.
- Tests: `fsrs_benchmark/tests/test_seq_events.py`, `test_seq_train.py`, `test_seq_model_a.py`, `test_seq_model_b.py`, `test_seq_run.py`, `test_seq_speed.py`.
- Docs: `paper/docs/PREREG-SEQ.md` (Task 8), `docs/reports/seq-phase-N.md` per phase, results under `results/srsb_seq/`.

## Phases

- Phase 1 (Tasks 1-3): data and the shared trainer, with a trivial model.
- Phase 2 (Tasks 4-6): models A and B, CLI, speed.
- Phase 3 (Tasks 7-9): Kaggle runs, choice, pre-registration, final test. Orchestrator-run (browser + Kaggle), not Haiku.

---

### Task 1: Event cache

**Files:**
- Create: `fsrs_benchmark/srsb/seq/__init__.py`, `fsrs_benchmark/srsb/seq/events.py`
- Test: `fsrs_benchmark/tests/test_seq_events.py`

**Interfaces:**
- Consumes: `R.review_stream(raw, max_card_reviews)`, `R.test_row_mask(n, n_splits)`, `R._init_worker(data_dir)` then `R._W["cfg"], R._W["loader"]`; `fsrs_benchmark.srsb.tam._read_opt`, `tam._map_attr`, `tam._int_ids` for deck/note ids.
- Produces:
  - `PRE_COLS = ["log_card_gap_days", "log_user_gap_days", "is_first", "same_day", "st0", "st1", "st2", "st3", "st4"]` (9)
  - `POST_COLS = ["r1", "r2", "r3", "r4", "y", "log_dur_s", "dur_capped"]` (7)
  - `check_user(uid: int, final: bool = False) -> None` raising `ValueError` for 1-2000 always, and for 9000-9999 unless `final` and `paper/docs/PREREG-SEQ.md` is tracked by git (`git ls-files --error-unmatch`).
  - `events_from_raw(raw, ds, cfg, cards=None, decks=None) -> dict` with keys `card` (int64, dense 0..n_cards-1), `note`, `deck` (dense int64), `pre` (n,9 float32), `post` (n,7 float32), `y` (int8), `scored`, `loss` (scored & not first), `test` (bool), `meta_gap`, `meta_i`, `meta_rmse` (float64), `review_th` (int64).
  - `user_events(uid, data_dir, cache_dir=None, final=False) -> dict` (same keys; reads/writes `<cache_dir>/u{uid}.npz`).

- [ ] **Step 1: Write the failing tests**

```python
# test_seq_events.py
def test_guard():
    for u in (1, 1000, 2000): pytest.raises(ValueError, E.check_user, u)
    pytest.raises(ValueError, E.check_user, 9500)            # no prereg file tracked
    E.check_user(2301); E.check_user(8150)

def test_shapes_and_finite():                                 # real local user 2301
    ev = E.user_events(2301, DATA)
    n = len(ev["y"]); assert ev["pre"].shape == (n, 9) and ev["post"].shape == (n, 7)
    assert np.isfinite(ev["pre"]).all() and np.isfinite(ev["post"]).all()
    assert ev["card"].min() == 0 and ev["card"].max() == len(np.unique(ev["card"])) - 1

def test_scored_rows_match_loader():                          # same rows and labels as srs-benchmark
    ev = E.user_events(2301, DATA); ds = loader.load_user_data(2301)
    assert ev["scored"].sum() == len(ds); assert ev["test"].sum() == R.test_row_mask(len(ds), cfg.n_splits).sum()
    assert np.array_equal(ev["y"][ev["scored"]], ds["y"].to_numpy())

def test_pre_is_past_only():
    # change rating and duration of row k of a real raw frame: pre[:k+1] unchanged, post[:k] unchanged
    ...
    assert np.array_equal(a["pre"][:k + 1], b["pre"][:k + 1]) and np.array_equal(a["post"][:k], b["post"][:k])

def test_edge_values():                                       # synthetic raw: duration 0 and 200000 ms, first review secs -1
    assert ev["post"][:, POST_COLS.index("dur_capped")].tolist() == [0, 1, ...]
    assert np.isfinite(ev["pre"]).all()

def test_user_without_scored_rows():                          # synthetic: one card, one review
    assert ev["scored"].sum() == 0
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest fsrs_benchmark/tests/test_seq_events.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `events.py`.** `log_card_gap_days = log1p(elapsed_seconds/86400)` (0 when first or negative); `log_user_gap_days = log1p(day_offset - previous row's day_offset)` (0 for row 0; the data has no time of day, so this is whole days); `same_day = (not first) and elapsed_days == 0`; `log_dur_s = log1p(min(duration, 60000)/1000)`, `dur_capped = duration >= 60000`. Scored/test/meta exactly as `tam.arrays_from_raw` does it (same `searchsorted` check and the two `RuntimeError`s).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `git add fsrs_benchmark/srsb/seq fsrs_benchmark/tests/test_seq_events.py && git commit -m "seq: per-user event cache with guards and leak test"`.

### Task 2: Shared trainer and evaluator

**Files:**
- Create: `fsrs_benchmark/srsb/seq/train.py`
- Test: `fsrs_benchmark/tests/test_seq_train.py`

**Interfaces:**
- Consumes: `user_events` dicts (Task 1); `R.user_metrics(y, p, meta)`.
- Produces the model interface every model implements (A and B):
  - `model.init_state(batch_size: int, n_cards: int, n_notes: int, n_decks: int, device) -> dict[str, Tensor]`
  - `model.step(state, pre_t: Tensor[B,9], card_t: LongTensor[B], note_t, deck_t) -> logit_t: Tensor[B]` (prediction, no state change)
  - `model.update(state, pre_t, post_t: Tensor[B,7], card_t, note_t, deck_t, active: BoolTensor[B]) -> state` (state after the answer; rows with `active=False` are padding and must leave their state unchanged)
- Produces functions:
  - `run_chunk(model, state, batch: dict, t0: int, t1: int) -> (logits: Tensor[B, t1-t0], state)`
  - `train(model, users: list[dict], epochs: int, lr: float, batch_users: int = 32, chunk: int = 2048, max_events: int = 32768, seed: int = 0, device="cpu", log=print) -> list[float]` (mean loss per epoch; loss = BCE on `loss` rows; states detached between chunks; users batched by length; streams longer than `max_events` cut to their first `max_events` events)
  - `predict_user(model, ev: dict, device="cpu", chunk: int = 4096) -> np.ndarray` (p for every row of the stream, full length, clipped to [1e-6, 1-1e-6])
  - `score_users(model, uids, data_dir, cache_dir, out: Path, device, final=False) -> dict` (writes one jsonl line per user with scored test rows, skips users with no test rows into the returned `skipped` list)
  - `class ConstModel` (one learned bias; used by the tests).

- [ ] **Step 1: Failing tests**

```python
def test_const_model_learns_base_rate():          # synthetic users with y ~ Bernoulli(0.8)
    losses = T.train(T.ConstModel(), users, epochs=30, lr=0.05)
    p = T.predict_user(T.ConstModel_trained, users[0]); assert abs(p.mean() - 0.8) < 0.02

def test_chunked_equals_unchunked():              # a stateful toy model; 5,000-event synthetic user
    assert np.allclose(T.predict_user(m, ev, chunk=97), T.predict_user(m, ev, chunk=5000), atol=1e-5)

def test_padding_does_not_change_state():         # batch of a short and a long user == each alone
    ...

def test_score_users_writes_benchmark_rows(tmp_path):   # 2 local users 2301, 2302, ConstModel
    lines = [json.loads(l) for l in open(out)]
    assert {"user", "size", "metrics"} <= set(lines[0]); assert lines[0]["size"] == ev["test"].sum()
```

- [ ] **Step 2: Run** `pytest fsrs_benchmark/tests/test_seq_train.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `train.py`.** Batches: pad to the longest stream in the batch; per-user card/note/deck tables sized to the batch maximum. Python loop over time steps inside `run_chunk` (one `step`, then one `update` per t). AdamW, gradient clip 1.0.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `"seq: shared chunked trainer and srs-benchmark scorer"`.

### Task 3: Phase-1 smoke check (verifier-run)

**Files:** none new; adds `test_seq_train.py::test_real_users_smoke`.

- [ ] **Step 1:** Add a test training `ConstModel` on users 2301-2303 for 1 epoch and scoring 8001-8002; assert finite metrics and that a user with no scored rows (synthetic) is skipped, not raised.
- [ ] **Step 2: Run** `pytest fsrs_benchmark/tests/test_seq_events.py fsrs_benchmark/tests/test_seq_train.py -q`. Expected: PASS.
- [ ] **Step 3:** Write `docs/reports/seq-phase-1.md` (what was built, tests, limits). Commit `"seq: phase 1 report"`.

### Task 4: Model A, `StreamModel`

**Files:**
- Create: `fsrs_benchmark/srsb/seq/model_a.py`
- Test: `fsrs_benchmark/tests/test_seq_model_a.py`

**Interfaces:**
- Consumes: the model interface (Task 2).
- Produces: `StreamModel(user_dim: int, card_dim: int, shared_dim: int = 0, mlp_dim: int = 64)`; `SIZES_A = {"S": (64, 16, 0, 64), "M": (128, 32, 16, 96), "L": (192, 48, 16, 128)}`; `def build_a(size: str) -> StreamModel`; `def n_params(model) -> int`.
- Design (from the spec): user GRUCell (input = pre ‖ post ‖ card memory of the reviewed card) updated on every review; card memory GRUCell (input = pre ‖ post ‖ user state) updated only for the reviewed card; optional shared slot per note (`shared_dim > 0`) updated on any review of that note. Prediction MLP on [user state, card memory, note slot, pre_t] -> logit. Final MLP layer initialised to give logit = log(0.9/0.1) bias and zero weights.

- **RWKV-inspired switches (added 2026-11-19 after reading srs-benchmark's RWKV code; each a constructor flag, default off, chosen on validation only):**
  - `grade_head: bool` — an extra 4-way head predicting the grade (Again/Hard/Good/Easy) of review t from the same pre-answer inputs; trained with cross-entropy added to the loss (weight `grade_w = 0.5`); the reported p stays the binary head. Requires `train()` to accept `aux_loss` from the model: add `model.aux_loss(logits_aux, post_t) -> Tensor` hook (returns 0 when off).
  - `deck_slot: bool` — a deck memory slot like the note slot (`shared_dim` wide), updated on any review in that deck.
  - `time_cycles: bool` — extra pre inputs computed in the model from `log_card_gap_days`: sin/cos of the card gap's time of day is NOT available (no clock time in the data), so use sin/cos of (card gap in days) over periods 1, 7, 30, 365.
  - `train_all_rows` is a `train()` flag, not a model flag: when True the loss uses all non-first rows (same-day and learning reviews too), not only `loss` rows. Scoring is unchanged.

- [ ] **Step 1: Failing tests**

```python
def test_switches_build_and_stay_in_budget():
    m = StreamModel(*SIZES_A["L"], grade_head=True, deck_slot=True, time_cycles=True); assert n_params(m) <= 300_000

def test_param_budget():
    assert n_params(build_a("S")) < 60_000; assert n_params(build_a("L")) <= 300_000

def test_no_leak_from_current_answer():            # changing post_t and all later rows leaves logit_t unchanged
    assert torch.allclose(l1[:, :t + 1], l2[:, :t + 1])

def test_card_memory_is_per_card():                # a review of card 1 does not change card 0's memory slot
    ...

def test_learns_synthetic_card_effect():           # synthetic: card 0 always forgotten, card 1 always recalled
    p = predict_user(m, ev); assert p[last_card0] < 0.3 and p[last_card1] > 0.7
```

- [ ] **Step 2: Run** `pytest fsrs_benchmark/tests/test_seq_model_a.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `model_a.py` to the interface; state dict keys `h` [B,user_dim], `c` [B,n_cards,card_dim], `s` [B,n_notes,shared_dim].
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `"seq: model A (user GRU + per-card memory)"`.

### Task 5: Model B, `MemoryModel`

**Files:**
- Create: `fsrs_benchmark/srsb/seq/model_b.py`
- Test: `fsrs_benchmark/tests/test_seq_model_b.py`

**Interfaces:**
- Produces: `MemoryModel(learner_dim: int, hidden: int)`; `SIZES_B = {"S": (8, 16), "M": (16, 48), "L": (32, 96)}`; `def build_b(size: str) -> MemoryModel`.
- Design (from the spec): card state (log S, D) per card, initialised from a learned 4-entry table by the first grade; after each review of the card, an MLP(hidden) maps [log S, D, grade one-hot, log card gap, R at review, learner state] to (Δlog S, ΔD). Recall R = (1 + factor·t/S)^(−decay) with t in days from `log_card_gap_days`, decay = softplus(learned) and factor = 0.9^(−1/decay) − 1 (so R(S) = 0.9). Logit = logit(R) + linear(learner state, pre_t). Learner state: GRUCell(learner_dim) over [y − p, grade one-hot, same_day], updated on every review. First reviews predict from the learner state only.

- [ ] **Step 1: Failing tests**

```python
def test_param_budget(): assert n_params(build_b("L")) <= 40_000
def test_recall_falls_with_time():     # fixed state, growing gap -> non-increasing R
def test_r_equals_0_9_at_t_equals_s():
def test_no_leak_from_current_answer(): # same as A
def test_learns_synthetic_spacing():    # synthetic data drawn from FSRS-6 with known S: model log loss within 0.01 of the generator's
```

- [ ] **Step 2-4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5: Commit** `"seq: model B (learned memory model)"`.

### Task 6: CLI and live speed

**Files:**
- Create: `fsrs_benchmark/srsb/seq/run.py`, `fsrs_benchmark/srsb/seq/speed.py`
- Test: `fsrs_benchmark/tests/test_seq_run.py`, `fsrs_benchmark/tests/test_seq_speed.py`

**Interfaces:**
- CLI: `python -m fsrs_benchmark.srsb.seq.run --model {a,b,avg} --size {S,M,L} --train_users 2301-5300 --eval_users 8001-8100 --data data/anki10k --cache_dir data/anki10k/seq_cache --out results/srsb_seq/<name>.jsonl --epochs N --lr X --device {cpu,cuda} [--download] [--final] [--load model.pt] [--avg_of a.jsonl.preds.npz b.jsonl.preds.npz]`
- Writes `<out>`, `<out>.model.pt`, `<out>.preds.npz` (per eval user p on test rows, for averaging), `<out>.run_info.json` (args, n_params, users used/skipped, epoch losses, comparison from `compare.compare(out)` incl. paired 99% CIs vs RWKV-P and vs `results/srsb_beat/final`-style GBDT+online when present).
- `--model avg` averages the two given preds files in logit space and scores them.
- Missing users without `--download`: `SystemExit` naming the first 10 missing ids.
- `speed.py`: `class LiveFeatures` (keeps per-card and per-user last-review info; `pre_row(raw_row) -> np.ndarray[9]`, `post_row(raw_row) -> np.ndarray[7]`) and `time_per_review(model, raw: pd.DataFrame, n_warm=200) -> float` (ms, median over rows, `torch.set_num_threads(1)`, each row timed as LiveFeatures.pre_row + model.step + LiveFeatures.post_row + model.update, batch size 1). CLI `python -m fsrs_benchmark.srsb.seq.speed --model_path X --users 8001-8010`.

- [ ] **Step 1: Failing tests**: guard refuses `--eval_users 1-10`; missing-user message; `--model a --size S --epochs 1` on train 2301-2302, eval 8001 writes the 4 files; `avg` of two preds files equals manual logit average; `LiveFeatures` rows equal `events_from_raw` rows on user 8001 (exact); speed returns a positive float.
- [ ] **Step 2-4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5:** Full suite `pytest fsrs_benchmark/tests -q` (expect all pass, 1 xfail as before). Write `docs/reports/seq-phase-2.md`. Commit `"seq: CLI, averaging and live speed"`.

### Task 7: Kaggle runs (orchestrator)

- [ ] **Step 1:** Test the HF key (whoami + one tiny download) on Kaggle first.
- [ ] **Step 2:** Package code as Kaggle dataset `axiom-srsb-seq-code-v1` (repo `fsrs_benchmark/` + `external/srs-benchmark` python files); generate the notebook cell with `kaggle_cell.py` (download 2301-5300 and 8001-8200 with `--download`, build cache, train, score 8001-8100).
- [ ] **Step 3:** Notebook A (GPU): sizes S, M, L at 1,000 train users (2301-3300), 4 epochs each; then the best size at 3,000 (2301-5300). Notebook B (GPU, same time): the same grid for B.
- [ ] **Step 4:** If 1,000 -> 3,000 improves validation weighted log loss by >= 0.003 for an approach, run it at 5,000 (2301-7300).
- [ ] **Step 5:** Copy outputs to `results/srsb_seq/`, write `results/srsb_seq/validation_summary.md` (table: model, size, params, train users, weighted/unweighted LL, AUC, paired gap vs RWKV-Instant with 99% CI), commit.

### Task 8: Choice, development report, pre-registration (orchestrator)

- [ ] **Step 1:** Score `avg` of best A and best B on 8001-8100. Choose the lowest validation weighted log loss among best A, best B, avg.
- [ ] **Step 2:** Score the chosen candidate once on 8101-8200; add to the summary.
- [ ] **Step 3:** Measure live speed (Task 6 CLI) for every size; re-time GBDT + online layer the same way.
- [ ] **Step 4:** Write `paper/docs/PREREG-SEQ.md` (candidate, sizes, settings, model file hash, commands, the claim to test: gap vs RWKV-Instant on 9000-9999 with 99% paired CI), commit.
- [ ] **Step 5 (stop rule):** if no candidate is within 0.005 of RWKV-Instant on validation, skip Task 9 and write the negative-result report.

### Task 9: Final test (orchestrator, once)

- [ ] **Step 1:** On Kaggle: download 9000-9999, `run.py --final --load <frozen model>` scoring only. In a second (CPU) notebook, score the frozen GBDT + online layer on 9000-9999 too (existing `val_plus` + `online_adapt` commands with `--final`; the user-range guard there must be extended to allow 9000-9999 with the same pre-registration check), so ours-old vs ours-new is on the same users.
- [ ] **Step 2:** Copy results to `results/srsb_seq/final/`, write `results/srsb_seq/FINAL.md` (table vs RWKV-Instant, RWKV-Curve, FSRS-6, GBDT + online if scored there; CIs; params; ms per review), commit, tell the user.
