# Reverse-engineering RWKV-Instant (what information does it use that our GBDT lacks?)

Branch `exp/srsb-fx`. The published srs-benchmark repo ships the trained checkpoints
`external/srs-benchmark/pretrain/RWKV_trained_on_101_4999.pth` (out-of-sample for users 5000-10000, incl. our
validation 8001-8100) and `RWKV_trained_on_5000_10000.pth` (for users 1-4999).

## Why

The GBDT is 0.017 behind RWKV-Instant on validation; the gap is ranking (oracle recalibration recovers <= 0.003);
hand-made feature groups so far add ~0. Running RWKV itself gives per-review predictions, so we can (1) see exactly
where it beats the GBDT, (2) switch its inputs off one at a time to find which information carries its advantage,
(3) distil it into a cheap student.

## Status

- RNN mode works locally on CPU (`fsrs_benchmark/srsb/rwkv_re/predict.py`, srs-benchmark's own RNNProcess), but at
  ~19 reviews/s; validation users have 7.8M reviews (~108 h). Spot checks only. User 8052: our RNN run LL 0.00433
  vs published 0.00445 on the same 760 test rows (RNN mode is not bit-identical by design).
- Fast path: srs-benchmark's parallel pipeline on a Kaggle GPU (CUDA kernel compile, data_processing and
  find_equalize_test_reviews for a user range only, get_result with RAW=true for per-review predictions).

## Steps

R1. Kaggle GPU notebook: clone-free (use our copy of external/srs-benchmark from the code dataset), `pip install
    --no-build-isolation -e .` to compile the kernel; run find_equalize_test_reviews, data_processing (test config)
    and get_result (RAW=true, MODEL_PATH = RWKV_trained_on_101_4999.pth) for USER_START/END = 8001/8100.
    Check: per-user LogLoss reproduces result/RWKV-P.jsonl (size-weighted 0.2966 on the 100 users).
R2. Export per-review predictions keyed by (user, review_th); join with our test rows; per-row comparison with the
    GBDT (gap_slices-style: where does RWKV win, by our 78 features and by the new groups).
R3. Input ablations: rerun get_result with one input group neutralised (time encodings, durations, ratings history
    shape, deck/preset/note submodules, user submodule, ID encodings) -> LogLoss increase per group = the
    information RWKV gets from it. Only weights are frozen; no retraining.
R4. Distillation (optional): RWKV predictions on training users (2001-2300 with the 5000_10000 checkpoint, which
    did not train on them) as soft targets for the GBDT / sequence model A; student stays cheap.

Honesty: RWKV predictions are never inputs at evaluation; validation choices on 8001-8100 only; test users untouched.
