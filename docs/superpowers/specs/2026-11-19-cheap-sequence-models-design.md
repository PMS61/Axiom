# Cheap sequence models for srs-benchmark: design

Date: 2026-11-19. Branch: new `exp/srsb-seq`, cut from `exp/srsb-beat` (all srs-benchmark tooling lives there).

## Intent and why

The team will publish a paper. The plan agreed with the user is "C": submit the current result now (GBDT + online
layer, 2nd of all published models at about 1/14 of RWKV's size), and in parallel try to close or beat the gap to
RWKV-Instant with models that are still much cheaper than RWKV, for a stronger or extended paper.

A data audit (`results/srsb_beat/audit/audit_summary.md`, `fsrs_benchmark/srsb/data_audit.py`) showed the gap is
NOT caused by noisy data: the dataset is structurally clean, and the gap is a uniform ~5-6% of RWKV's loss on 990 of
1,000 test users. Conclusion: RWKV extracts more information from the raw review sequence. Our GBDT summarises the
sequence into 78 hand-made features and has plateaued (ten add-ons after the freeze gave nothing). So both new
approaches read the raw sequence directly, and neither uses the GBDT.

The user asked for two approaches, run in parallel:

- **A. Small sequence model** reading the learner's full review stream (all cards, in time order).
- **B. Learned memory model ("neural FSRS")**: per-card memory state with learned update rules, plus a per-learner
  state.

## Goals

1. For each of A and B, a validation result: weighted log loss and AUC on the benchmark's test rows, with paired
   99% user-bootstrap CIs against RWKV-Instant and against our frozen GBDT + online layer.
2. A size/accuracy curve: each approach at 2-3 sizes (parameter counts), to show accuracy per parameter.
3. The best candidate (A, B, or a simple average of A and B) frozen, pre-registered (committed before scoring), and
   scored once on fresh users 9000-9999.
4. Live cost measured: parameters, ms per prediction on CPU one review at a time (same method as
   `fsrs_benchmark/srsb/speed_bench.py`).

Success, in order: (a) beat RWKV-Instant on the fresh test (gap < 0 with the CI excluding 0); (b) beat our current
GBDT + online layer at a similar or lower cost; (c) a clean negative result with the size curve, which still goes in
the paper/journal version.

## Non-goals

- More GBDT feature engineering, Elo or MoE variants (exhausted).
- Curve-type models (the paper's claim is about Instant).
- Duolingo.
- Updating the paper text (separate task, track B of plan C).

## Anti-goals (failure even if it "works")

- Any choice (architecture, size, epochs, threshold) made by looking at users 1-2000 or 9000-9999.
- Any input that uses information from the review being predicted or later reviews (leakage). Every model gets a
  leak test.
- A model as large as RWKV or larger. Budget: at most 300k parameters (about 9x fewer than RWKV's 2.76M) and under
  1 ms per live prediction on CPU.
- Reporting a gain without paired CIs, or on a different set of test rows than the published models.

## Constraints

- **Hardware.** The local PC has 19 GB RAM, no GPU, and crashes on heavy jobs: at most one heavy local job at a time.
  GPU training runs on Kaggle (T4/P100, 9 h sessions, about 30 GPU-hours per week). A and B may each run in their own
  Kaggle notebook at the same time; local work is development and small smoke runs only.
- **Data.** Only 1,692 users are on disk (`data/anki10k`, users 1-1000, 2001-2500 and scattered others). Training on
  thousands needs a download of more users from the Hugging Face dataset `open-spaced-repetition/anki-revlogs-10k`
  (token in `Axiom/.secrets/hf_token`, never printed; test the key first with a tiny download). On Kaggle, download
  inside the notebook.
- **User splits** (fixed now):
  - train: users 2301-5300 (3,000 users; more only if a size step clearly helps on validation);
  - validation (all choices): 8001-8100;
  - development report (read once per approach, after its choices are fixed): 8101-8200;
  - final test (once, after pre-registration): 9000-9999. Not downloaded or opened until then.
  - Never used: 1-2000 (already used as test sets).
  - RWKV's published scores are out-of-sample for every user (it was trained on one half, 1-4999 or 5000-10000, and
    scored on the other), so comparisons on any of these users are fair.
- **Scoring rows.** Exactly the rows our existing srs-benchmark evaluation scores (non-first, elapsed >= 1 day, the
  benchmark's TimeSeriesSplit test folds), so the results line up with the published jsonl files and with
  `fsrs_benchmark/srsb/compare.py`. Unlike the per-user published models, A and B are trained on other users only
  (like RWKV), so they need no per-user fitting; the same-user training folds are just history.
- **Commits.** Commit verified milestones locally; push only when the user says. No Claude attribution in commits.

## Shared input (both approaches)

One event per review row of a user's stream, in time order, all cards, including same-day and first reviews (they
are history; only scored rows get a loss). Known before the answer of review t:

- time since the user's previous review (seconds, log), time since this card's previous review (seconds, log; a flag
  if first review), day-of-week is not used;
- this card's previous grades and outcomes are carried by the card state, not re-fed;
- review state (new / learning / review / relearning), is-first, is-same-day;
- deck id and note id for sibling/deck sharing (A only, see below).

Known after the answer of review t, fed only to update states for later reviews: grade (1-4), y (Again = 0),
duration (log seconds, capped at 60 s with a "hit the cap" flag).

A shared, cached per-user event file (numpy, one file per user) is built once from the raw revlogs and used by both.

## Approaches considered

| Approach | What | Why chosen / not |
|---|---|---|
| A. Small sequence model over the whole stream | user-level recurrent state + per-card memory slots | chosen by the user: reads exactly the sequence information the GBDT summarises away |
| B. Learned memory model ("neural FSRS") | per-card (S, D)-like state with learned update networks + per-learner state | chosen by the user: very cheap, interpretable, closest to the published FSRS family |
| C. Sequence state fed into the GBDT | hybrid | not now: the user asked to move away from the GBDT; kept as a fallback |
| Distillation from RWKV | train a small model on RWKV's predictions | rejected: published files have per-user scores only, not per-review predictions |
| Shrinking srs-benchmark's own RWKV code | same architecture, smaller | rejected: its preprocessing needs ~400 GB of disk and a CUDA kernel; too heavy for Kaggle |

## Approach A: small sequence model

- **User state** h (a GRU, width 64-192) updated after every review of any card, from the event inputs and the
  answer.
- **Card memory**: a small vector c_card (width 16-48) per card, updated only when that card is reviewed, by a small
  GRU cell whose input includes the user state and the answer. Cards of the same note (siblings) or deck may share an
  extra slot that is updated on any of their reviews (builder may drop it if it does not help on validation).
- **Prediction for review t** (before its answer): small MLP on [h before t, c_card before t, time since the card's
  last review, time since the user's last review, state, is-same-day] -> logit.
- Sizes: S, M, L at about 30k, 100k, 300k parameters.
- Training: users batched; long streams cut into chunks of 1,024-4,096 events with the states carried over and
  detached between chunks; loss is log loss on scored-like rows (non-first, elapsed >= 1 day), optionally plus a
  down-weighted loss on all other non-first rows (builder may test this on validation). AdamW; fixed number of
  epochs chosen on validation.
- Live cost: one GRU step + one card-cell step + MLP per review; must meet the 1 ms CPU budget.

## Approach B: learned memory model

- **Card state** (S, D) like FSRS, but the update after each review is a small MLP (shared by all users) taking the
  old (S, D), the grade, the elapsed time, the retrievability at review time and the learner state, and returning the
  new (S, D). Initial (S, D) from the first grade via a small learned table.
- **Recall**: R = (1 + factor * t / S)^(-decay) (the FSRS-6 forgetting-curve form, decay learned), then a logit
  offset from the learner state, to allow same-day and learner effects.
- **Learner state**: a short vector updated after every review of any card (a tiny GRU, width 8-32, over outcomes and
  surprises). This makes B an Instant model like RWKV-Instant.
- Sizes: about 2k, 10k, 40k parameters.
- Training as in A (same data pipeline, same chunking and loss).

## Comparison and freezing

- On validation users 8001-8100: each approach at each size, plus the average of the best A and best B. Pick one
  candidate by weighted log loss on validation.
- Report it once on 8101-8200 (development report).
- Freeze: write the candidate, its settings and the commit hash into `paper/docs/PREREG-SEQ.md`, commit, then score
  9000-9999 once (download that range only then).
- Report the size/accuracy curve and live CPU speed for every size tried.

## Settled after the builder check

- **Are 8101-8200 and 9000-9999 clean?** The earlier phase (`paper/docs/SRSB_BEAT.md`) listed 8001-8300 as
  validation and 9001-9999 as part of the GBDT train pool. In practice the frozen GBDT was trained on 2001-2300 only,
  choices were made on 8001-8100, and no user at or above 9000 was ever scored. Only 7 users of 9000+ are on disk
  (from a side run). So 9000-9999 have never been used for any choice or score and stay the fresh test; 8101-8200 have
  never been scored. Rule: the final-test download and scoring script must refuse to run unless
  `paper/docs/PREREG-SEQ.md` exists and is committed. (Claude's call.)
- **What the 1 ms budget measures:** end to end, one review at a time, one CPU thread, including building that
  review's inputs from the raw stream and the state updates after the answer; median over the reviews of 10
  validation users, after a warm-up. The GBDT + online layer is re-timed the same way for the comparison (its
  published 0.09 ms was measured with per-user batched features, so it is not comparable). (Claude's call.)
- **When to scale beyond 3,000 training users:** train the chosen size of each approach at 1,000 and at 3,000 users.
  Go to 5,000 only if 1,000 -> 3,000 improves validation weighted log loss by at least 0.003. Compute cap: the free
  Kaggle quota (about 30 GPU-hours a week), with A and B sharing it roughly equally. Target: validation results for
  both approaches within about three weeks; if neither is within 0.005 of RWKV-Instant on validation by then, stop and
  write it up as a negative result. (Claude's call.)

## Decisions made by the user

- Track C: paper now, beat-RWKV attempts in parallel.
- Approaches A and B, both, in parallel; move away from the GBDT.
- Data noise was checked first (done: not the cause).

## Calls made by Claude (correct if wrong)

- Parameter budget 300k and 1 ms CPU per prediction.
- User splits above, including the fresh test 9000-9999 and the dev report on 8101-8200.
- 3,000 training users first.
- A and B share one event cache; trained in two Kaggle notebooks at the same time.
- The average of A and B counts as a candidate.

## Left to the builder

Exact widths within the ranges, chunk length, learning rate, batch construction, file formats, how the event cache is
laid out, and whether the sibling/deck slot in A and the extra loss on non-scored rows are kept (decided on
validation only).
