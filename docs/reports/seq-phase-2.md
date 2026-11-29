# Cheap sequence models, phase 2: models A and B, CLI, live speed

Plan: docs/superpowers/plans/2026-11-19-cheap-sequence-models.md (Tasks 4-6). Phase 1 report: docs/reports/seq-phase-1.md.

## What was built

- **Task 4, model A** (`fsrs_benchmark/srsb/seq/model_a.py`, commit 7e36a88): `StreamModel` with a user GRU, per-card memory, and optional note and deck slots. RWKV-inspired switches, all off by default: `grade_head` (4-way grade head through the `aux_loss` hook), `deck_slot`, `time_cycles`. `train.py` gained the `aux_loss` hook (zero for models without it) and `train(..., train_all_rows=)`.
- **Task 5, model B** (`fsrs_benchmark/srsb/seq/model_b.py`, commits b6a7110 and 004b3d7): `MemoryModel`, a learned FSRS-6-form memory with per-card (log S, D), a learner GRU, and a first-review table. Sizes were resized to 2k / 10k / 37k parameters in 004b3d7.
- **Task 6, CLI and live speed** (commit ee83d05):
  - `seq/run.py`: trains A or B on a user range, scores the eval range on srs-benchmark test rows, and writes the jsonl, `.preds.npz` (for averaging), `.model.pt`, and `.run_info.json`. `--model avg --avg_of A.preds.npz B.preds.npz` averages in logit space. All model switches and trainer knobs are CLI flags and are recorded in `run_info.json`. The comparison with published models (`srsb.compare.compare`) is included under `compare`. A failed comparison is recorded as `{"error": ...}`, not raised.
  - `seq/speed.py`: `LiveFeatures` builds the same features as `events_from_raw`, one review at a time (see Known limits). `time_per_review` times the live loop on one thread at batch size 1. The CLI prints the parameter count and the median ms per review for a model file and a set of users.
  - Downloads use `fsrs_benchmark.data.download_revlogs` and `download_side_tables` (as `tam_train.py` does) and are always mocked in tests.

## Parameter counts

| Model | Size | Parameters |
|---|---|---|
| A | S | 29,345 |
| A | M | 111,169 |
| A | L | 230,785 |
| A | L, all switches (grade_head, deck_slot, time_cycles) | 245,221 |
| B | S | 2,053 |
| B | M | 10,007 |
| B | L | 37,601 |

Budgets: A at most 300,000, B at most 40,000. All are within budget.

## Speed (live loop, one CPU thread, batch 1)

Measured on user 8002, first 3,000 raw rows (the kept reviews after the stream filter are timed), 200 warm-up reviews not counted. Median ms per review:

| Model | ms/review |
|---|---|
| A S | 0.26 |
| A M | 0.36 |
| A L | 0.39 |
| A L, all switches | 0.59 |
| B S | 0.66 |
| B M | 0.66 |
| B L | 0.66 |

All sizes are under the 1 ms per review budget on this machine. Model B is slower than A at equal size: its step and update each recompute the forgetting curve and the prediction, which costs more small operations. These are one-machine numbers, not a benchmark.

## Tests

- `test_seq_model_a.py` and `test_seq_model_a_verify.py`, `test_seq_train.py` and `test_seq_train_verify.py`, `test_seq_events.py` and `test_seq_events_verify.py`: 89 passed (about 2 min).
- `test_seq_model_b.py` and `test_seq_model_b_verify.py`, `test_seq_run.py`, `test_seq_speed.py`: 31 passed (about 3 min).
- Total: 120 passed, 0 failed, 0 skipped. The real-data tests use local users 2301-2302 (training) and 8002 (eval) only. No test uses users 1-2000 or 9000-9999. No test downloads anything.

Covered for Task 6:
- ID guards run before any download (users 1-2000 refused, nothing downloaded).
- Missing users are named in the error; `--download` is called with all needed users (mocked).
- Model B refuses model-A switches.
- A small end-to-end model A run (train 2301-2302, eval 8002, one epoch, chunk 300, 2,000 events per user) writes all four files, and `run_info.json` records every flag and the comparison.
- The logit average of two preds files equals the manual average (1e-9).
- `LiveFeatures` matches `events_from_raw` on user 8002 for every kept review (within 1e-6). The stream filter (rating, card cap) and the first-review and duration rules are tested on synthetic rows.
- The speed CLI prints parameters and ms per review; it refuses users 1-2000.

## Known limits and risks

- **Chunk length (paper/docs/BACKLOG.md, Phase 3 RISK).** Model B's synthetic check needed full-stream backprop (chunk 300 = the whole stream). Truncated chunks of 75 and 150 failed the seed-5 check. On real data a card's reviews are spread over thousands of events, so chunked training cuts the gradient through card memory for both models. Phase 3 must compare chunk lengths on validation, using the largest chunk that fits in GPU memory.
- **Seed margin.** Model B's synthetic spacing gap is 0.0047, 0.0045 and 0.0096 for seeds 3, 4, 5 (threshold 0.01). Seed 5 is close to the threshold, and it failed under every other recipe tried.
- **Speed measurement.** `LiveFeatures` matches the batch features to float32 precision, not bit for bit. The timing loop fixes note and deck indices at 0, so it is slightly optimistic for models with the note or deck slot. Timing used a 3,000-row prefix, not a full stream, and one machine.
- **Compare on tiny runs.** `compare` runs on whatever users the run scored, so a 1-user run gives a 1-user comparison. Real comparisons need the eval range (8001-8100) and the training runs.
- **Model state is updated in place.** `update` writes into the state tensors (noted in BACKLOG). This is safe for the tests shown, but a future change must keep the per-step gather copies.
- **Not done in phase 2:** Kaggle runs, choice of size, pre-registration, final test (Tasks 7-9).

## Next

Phase 3 (Tasks 7-9, orchestrator-run): Kaggle runs on users 2301-5300 with validation on 8001-8100, the chunk-length comparison from the risk above, the choice, the pre-registration, and the final test on 9000-9999.
