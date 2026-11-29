# Validation results (users 8001-8100, benchmark test rows, size-weighted log loss)

Date 2026-11-20. Never-tested users only; RWKV numbers are its published out-of-sample scores on the same rows.

| Model | Train users | Params | LogLoss_w | AUC_w | minus RWKV-Instant [99% CI] |
|---|---|---|---|---|---|
| RWKV-Instant (published) | 5,000 (other half) | 2.76M | 0.2966 | 0.796 | 0 |
| GBDT + online layer (final model, phase-6 validation) | 300 | ~196k stored | ~0.309 | - | ~+0.013 |
| GBDT binary, 4M rows (grade_target.py) | 300 | 1,047-like trees | 0.3138 | 0.761 | +0.017 |
| GBDT 4-grade target (same rows) | 300 | | 0.3191 | | worse than binary by +0.0054 [+0.0023, +0.0091], 21/100 users better |
| Model A `a_M` (stream GRU + card memory, 4 epochs) | 1,000 | 111,169 | 0.3225 | 0.761 | +0.0259 [+0.0191, +0.0346] |
| Model B `b_M` (neural FSRS, 4 epochs) | 1,000 | 10,007 | 0.3258 | 0.723 | +0.0292 [+0.0243, +0.0345] |
| GRU (published) | | | 0.3269 | 0.715 | |
| FSRS-6 (published) | | | 0.3369 | 0.686 | |
| Blend 0.4 GBDT + 0.5 `a_M` (weights chosen on 8001-8050) | | | 0.3114 (all 100) | 0.768 | +0.0148 [+0.0119, +0.0185] |

Blend vs GBDT alone: report users 8051-8100 -0.0019 [-0.0047, +0.0005] (38/50 users better); all 100 -0.0024
[-0.0042, -0.0008]. So the sequence model carries a little information the GBDT features miss.

Notes
- a_M and b_M beat FSRS-6 and tie the published GRU/LSTM, but are far from RWKV-Instant. Stop rule (within 0.005
  of RWKV on validation) is far from met.
- 4-grade target: holdout recall log loss 0.2553 vs 0.2532 (binary). Multiclass trees spend capacity on
  Hard/Good/Easy splits that do not matter for p(recall). Negative result.
- GBDT 4-grade value 0.3191 = 0.3138 + 0.0054 (paired difference over the same users).
- Training cost: B 68 min/epoch, A ~120 min/epoch on one T4 (1,000 users); Kaggle GPU quota (30 h/week) used up
  on 2026-11-20, resets ~2026-11-21 05:00 IST.

## Information audit of the 78 GBDT features (`fsrs_benchmark/srsb/feature_info.py`, train users 2001-2300)

- H(y) = 0.4095 nats per scored review (859k sampled rows). Best single features: ewm50 (user's recent recall,
  18.2% of H(y)), u_recent 17.9%, ewm10 17.6%, ewm200 16.6%, rate_today 14.8%, FSRS R 14.7%.
- 53 redundancy clusters at normalized MI >= 0.5; near-duplicates: {f_R, f_logitR, f_el_over_S, f_R_secs},
  {el, log_el, el_frac, log_el_frac}, {u_recent, u_last5, ewm10}, {card_lapses, f_D, rc1}, sibling group, deck group.
- GBDT on the top-k mRMR features (max relevance, min redundancy), validation 8001-8100:

| k | 5 | 10 | 20 | 40 | 78 |
|---|---|---|---|---|---|
| LogLoss_w | 0.3290 | 0.3241 | 0.3202 | 0.3166 | 0.3141 |

Reading: the information is spread over many weak features; a decoupled small set loses accuracy, and removing
redundancy does not reveal hidden gain. The gap to RWKV (0.2966) is missing information, not redundancy, so new
features must carry NEW information (step 2: find where the sequence model beats the GBDT).

## Where a_M beats or loses to the GBDT (`seq/gap_slices.py`, per test row, validation)

- a_M is worse than the GBDT by 0.0087 nats per row on average; better on 44/100 users.
- The loss concentrates on long card histories: by card_n quintile the gain (GBDT LL - a_M LL) is
  +0.0010, +0.0001, -0.0033, -0.0123, -0.0291 (same pattern for card_lapses, rc1, rc3, f_D, since_first), and on
  low-recall contexts (low gap_bkt_rate / deck_rate / ewm: -0.02). On young cards a_M is about even.
- Likely cause: training reads only each user's FIRST 32,768 events (max_events), so cards with long histories
  are rare in training; and chunked BPTT (8,192) cuts the gradient through long card memories.
- Next for model A (GPU quota resets 2026-11-21): train on later parts of the stream too (larger max_events or
  random windows with a warm-up), before more architecture switches. No feature ideas for the GBDT yet: the
  sequence model is not better in any large slice.

## Is the gap calibration (confidence) or discrimination (ranking)? (`fsrs_benchmark/srsb/calib_oracle.py`)

Oracle recalibrations FITTED ON THE VALIDATION ANSWERS (upper bounds for any probability-adjusting layer):
GBDT 0.3138 -> global isotonic 0.3135 (+0.0003), per-user Platt 0.3116 (+0.0022), per-user isotonic 0.3105
(+0.0033). Gap to RWKV-Instant = 0.0172. So at most ~1/5 of the gap is calibration; the rest is ranking
(per-user AUC 0.761 vs RWKV 0.796). The GBDT is trained on log loss (objective binary). The online layer already
takes most of the calibration part.
