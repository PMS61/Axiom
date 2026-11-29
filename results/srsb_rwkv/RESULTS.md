# RWKV-Instant reverse engineering: validation 8001-8100

Published checkpoint `RWKV_trained_on_101_4999.pth` (did not train on these users), srs-benchmark's own pipeline,
run locally on CPU (`fsrs_benchmark/srsb/rwkv_re/batch.py --per_user --mem_gb 9 --max_rows 250000`).

## Coverage
- 73 of 100 validation users done (1,201,215 test rows). 20 users with 130k-250k revlog rows were stopped at the
  9 GB memory cap; 7 users > 250k rows were skipped. Those 27 need a bigger machine (Kaggle/Colab).
- Test rows: identical to ours on every done user (same review_th set, same labels).
- Reproduces published per-user LogLoss (8052: 0.004446 vs 0.00445; 8086: 0.2951 vs 0.2951).

## RWKV vs our GBDT (results/srsb_grade/binary.model.txt, 78 features), same 73 users, same rows
| | LogLoss_w |
|---|---|
| GBDT | 0.2567 |
| RWKV-Instant | 0.2394 |
| RWKV - GBDT [99% CI] | -0.0173 [-0.0222, -0.0123]; RWKV better on 71 of 73 users |

(`align.py`, summary in `rwkv_val.preds.npz.summary.json`.)

## Where RWKV wins (`gap_slices/summary.md`)
- It wins in every quantile bin of every feature (no bin where the GBDT is better) -> a broad ranking advantage,
  not one missing situation.
- Gain is largest where the learner's recent success rate is low (ewm50 Q1 +0.036/row vs Q5 +0.004), and where the
  FSRS retrievability is low / elapsed over stability is high (f_R Q1 +0.030).
- By the scored review's grade: Again +0.100/row, Hard +0.009, Good +0.004, Easy +0.022. RWKV mostly predicts the
  failures better (sharper low probabilities for reviews that will fail).
- Contrast with our sequence model A, which LOST on Again rows (-0.34/row) and on long card histories.

## Reading
RWKV's edge is spotting upcoming failures: in bad stretches for the learner and on overdue cards it predicts lower
recall than the GBDT. Our recent-rate features (ewm10..1000, u_recent) carry the same signal in a coarser form; RWKV
reads the raw recent sequence (grades, durations, timing, which cards) directly.

Next: input ablations (R3) to name which inputs carry this.

## Input ablations (2026-11-21, Kaggle CPU run 372077898)

Frozen RWKV_trained_on_101_4999 weights; one input group neutralised per run; 34 validation users
(`ablation_users.txt`); LogLoss_w of the ablated run minus the normal run (99% paired user bootstrap).
Full table: `ablations.md`.

| ablation | diff [99% CI] |
|---|---|
| ids (note/deck/preset ids := card id) | +0.0150 [+0.0088, +0.0248] |
| secs (elapsed-seconds encodings) | +0.0084 [+0.0044, +0.0133] |
| state | +0.0056 [+0.0024, +0.0100] |
| days (elapsed-days encodings) | +0.0040 [+0.0018, +0.0070] |
| grades4to2 (Hard/Easy shown as Good) | +0.0038 [+0.0013, +0.0073] |
| duration | +0.0037 [+0.0018, +0.0064] |
| workload | +0.0008 [+0.0004, +0.0013] |
| dow | +0.0000 |

Caveat: the model never saw note = card during training, so "ids" is an upper bound on the value of the sibling
structure (part may be distribution shift). The 27 missing users ran next; 14 finished before the time guard.

## RWKV vs GBDT, 87 users (73 + 14)

1,858,515 identical test rows: RWKV 0.2334, final GBDT 0.2521, RWKV - GBDT = -0.0187 [-0.0235, -0.0143];
RWKV better on 85 of 87 users. 13 users still missing (largest streams).
