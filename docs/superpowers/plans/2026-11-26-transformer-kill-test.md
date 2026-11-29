# Small-transformer kill test (2026-11-26)

## Intent
One last, cheap test of whether a small sequence model can carry information our GBDT lacks, so that a GBDT +
transformer blend could close the 0.0075 gap to RWKV-Instant. Model C = a small Transformer (< 500k params) that,
for each review t, reads fixed windows of earlier reviews: the card's own last 16, the note's OTHER cards' last 8,
the deck's OTHER cards' last 16, the user's last 32 (any card), plus a query token for t itself.

Pre-set decision rule (validation users 8001-8100, benchmark test rows, size-weighted log loss):
- GO (worth a bigger build) only if BOTH: model C alone <= 0.310, AND the blend GBDT + C beats the GBDT partner by
  >= 0.002 on report users 8051-8100 (blend weights chosen on 8001-8050).
- Otherwise STOP and record a negative result.
GBDT partner: fx_eval model "78 + 12 groups + sibwin" (0.3077), predictions saved per row.

## Codebase
- Repo: /home/amal/fyp/Axiom, branch exp/srsb-fx. Python: .venv/bin/python. Run from the repo root.
- Tests: run each test file separately: `.venv/bin/python -m pytest -q fsrs_benchmark/tests/<file>.py`
  (torch + numba in one pytest process can hang).
- Local data: data/anki10k (revlogs, cards, decks, seq_cache) for users 2001-2300 (train) and 8001-8100 (validation).
- Rules: never read users 1-2000 or 9000-9999 (events.check_user enforces it). Past-only: features of row t use
  only rows < t, plus what is shown before t's answer (card/note/deck ids, elapsed_days, elapsed_seconds, state).
- One heavy local job at a time (19 GB RAM).

## Phase 1 (one phase, three tasks)

### Task 1: fsrs_benchmark/srsb/seq/windows.py + tests/test_seq_windows.py
- `user_windows(uid, data_dir, seq_cache) -> dict` loads ev = events.user_events(uid, data_dir, seq_cache), and the
  review stream st = run_gbdt.review_stream(revlog, features_x.MAX_CARD_REVIEWS); assert st.index == ev["review_th"].
- Clock: copy features_x._sibwin_clock_loop (numba): clk[i] seconds.
- Windows (numba, ring buffers like features_x._sibwin_window_loop), for every event position i, positions of
  earlier events j < i, most recent first, -1 = padding:
  card: same ev["card"], last 16; note: same ev["note"] and different card, last 8; deck: same ev["deck"] and
  different card, last 16; user: any card, last 32. Concatenate -> idx [n_events, 72] int32 in the order
  card(16), note(8), deck(16), user(32). SEGMENT = constant int array [72] with 0,1,2,3 for those blocks.
  If the user has no cards table (only one distinct note), note and deck windows are all -1.
- Return dict(idx=idx, clk=clk (float64), day=st day_offset (float64), es=st elapsed_seconds (float64),
  pre=ev["pre"], post=ev["post"], card=ev["card"], y=ev["y"], loss=ev["loss"], test=ev["test"], plus ev's
  meta_gap/meta_i/meta_rmse/review_th/scored).
- Tests: toy check of each window by hand on a small handmade ev/stream (call the numba kernels directly);
  past-only: every idx[i] entry < i; note/deck windows never contain the card of i; real user 8002 shapes match ev.
- Done: tests pass; user_windows(8002) runs in < 10 s.

### Task 2: fsrs_benchmark/srsb/seq/model_c.py + seq/run_c.py + tests/test_seq_model_c.py
- Token features for past event j seen from query t (computed in torch at batch time by gathering):
  post[j] (7) + pre[j] (9) + log1p(max(clk[t]-clk[j],0)/60) + log1p(max(day[t]-day[j],0)) + (card[j]==card[t])
  = 19 floats; padding tokens are zeros and masked. Plus nn.Embedding(4, d) of SEGMENT.
- Query token: pre[t] (9) + (log1p(es[t]/60) if es[t] >= 0 and not first else 0) = 10 floats, + its own learned vector.
- Model: Linear(19->d) for tokens, Linear(10->d) for the query; nn.TransformerEncoder(d_model=64, nhead=4,
  dim_feedforward=128, dropout=0.1, batch_first=True, norm_first=True), 3 layers, key padding mask (query never
  masked); head = LayerNorm + Linear(d,64) + GELU + Linear(64,1) on the query output -> logit. Assert params < 500k.
- run_c.py CLI: --train_users 2001-2300 --eval_users 8001-8100 --out <path>.jsonl --epochs 2 --batch 2048 --lr 2e-3
  --max_train_rows 4000000 --device auto --threads 8 --seed 0.
  Train rows = ev["loss"] rows of train users, sampled per user with the same quota rule as grade_target.quotas;
  10% holdout users = run_gbdt.holdout_users(train ids); AdamW (wd 0.01), cosine schedule, BCE-with-logits;
  keep the epoch with the best holdout loss. Concatenate all users' tables into one global table (offset idx).
  Score: for each eval user, p on ev["test"] rows (event order); write <out> jsonl lines with
  run.user_test_metrics(uid, ev, p); <out>.preds.npz {str(uid): p} (same format as seq/run.py, so seq/blend.py
  can read it); <out>.run_info.json (args, n_params, per-epoch train/holdout loss, minutes, rows/s).
  Print progress every 200 steps (step, loss, rows/s).
- Tests: forward shape; padding-only windows give finite output; changing post/y of event t or later never changes
  the prediction of t (leak test on a real user, e.g. 8002, a few rows); params < 500k; smoke CLI run on
  --train_users 2001-2002 --eval_users 8002-8003 --epochs 1 --max_train_rows 20000 writes all three files.
- Done: tests pass; smoke run's rows/s printed (the orchestrator uses it to choose local CPU vs Kaggle GPU).

### Task 3: GBDT partner predictions + blend
- fx_eval.py: add --save_preds: also write <out>/new.preds.npz {str(uid): p on test rows} for the NEW model (the
  test rows in the order fx_eval already scores them).
- seq/blend.py: add --gbdt_preds <npz> as an alternative to --gbdt (exactly one of the two); when given, use those
  probabilities as the GBDT column (check length == test rows for each user).
- Tests: small unit tests for both options (fx_eval on 2 train + 1 eval user with --save_preds writes the npz with
  the right lengths; blend argument validation).
- Done: tests pass.

## After the phase (orchestrator)
1. Local: fx_eval --groups sibwin --base_groups <12 groups> --save_preds -> GBDT partner preds.
2. Train model C (local CPU if rows/s allows ~2 epochs in < 2 h, else Kaggle GPU, 6.6 h quota left until
   2026-11-28 00:00 UTC), score 8001-8100.
3. blend.py --gbdt_preds ... --seq c=... ; apply the decision rule; write the result in results/srsb_seq/ and
   results/srsb_fx/RESULTS.md.

## Status
- Phase 1: DONE 2026-11-27. Result: STOP (C alone 0.3136; blend gain -0.0009 on 8051-8100). See results/srsb_fx/RESULTS.md, last section.
