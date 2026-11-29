# Feature groups: validation gain over the base 78 features

Validation users 8001-8100 (benchmark test rows), GBDT final params, 4M training rows (users 2001-2300), base and
new fitted on identical rows. diff = new - base (size-weighted log loss; negative = better), 99% user bootstrap.
Base: LogLoss_w 0.3138, AUC_w 0.7605 (RWKV-Instant 0.2966).

| Group | Cols | New LogLoss_w | AUC_w | diff [99% CI] | users better | best gain rank |
|---|---|---|---|---|---|---|
| ratios | 4 | 0.3137 | 0.7611 | -0.0001 [-0.0005, +0.0004] | 57/100 | 13 of 82 (el_over_maxgap) |
| carddepth | 8 | 0.3136 | 0.7601 | -0.0002 [-0.0006, +0.0003] | 62/100 | 21 of 86 (since_lapse_days) |
| session | 5 | 0.3139 | 0.7596 | +0.0001 [-0.0005, +0.0009] | 65/100 | 16 of 83 (succ_streak_user) |
| interference | 4 | 0.3139 | 0.7611 | +0.0002 [-0.0003, +0.0008] | 54/100 | 49 of 82 (new_since_card) |
| tod | 5 | 0.3138 | 0.7607 | +0.0000 [-0.0004, +0.0006] | 54/100 | 66 of 83 (es_minus_days) |
| weekday | 3 | 0.3136 | 0.7613 | -0.0002 [-0.0005, +0.0002] | 56/100 | - |
| deckrecent | 4 | 0.3134 | 0.7619 | -0.0004 [-0.0008, +0.0000] | 64/100 | 11 of 82 (deck_ewm20) |
| profile | 17 | 0.3137 | 0.7611 | -0.0001 [-0.0010, +0.0011] | 52/100 | 27 of 95 (dur_cv_user) |
| siblings | 10 | 0.3135 | 0.7616 | -0.0003 [-0.0008, +0.0002] | 63/100 | 13 of 88 (deck_ewm_fast) |
| deckrecent + siblings | 14 | 0.3134 | 0.7613 | -0.0004 [-0.0009, +0.0001] | 69/100 | 13 of 92 (deck_ewm20) |
| all 9 groups above | 60 | 0.3133 | 0.7614 | -0.0005 [-0.0018, +0.0012] | 74/100 | 12 (el_over_maxgap) |
| **lags** | 49 | **0.3107** | **0.7665** | **-0.0031 [-0.0045, -0.0022]** | **80/100** | **1 of 127 (prevr_el_rate); prevr_rate 3** |
| **everything (all groups + lags)** | 109 | **0.3103** | **0.7684** | **-0.0035 [-0.0054, -0.0022]** | **87/100** | - |
| **condrates** | 9 | **0.3093** | **0.7695** | **-0.0045 [-0.0067, -0.0032]** | **89/100** | **1-3 (cr_pen, cr_ppe, cr_state)** |
| **everything + condrates** | 118 | **0.3088** | **0.7700** | **-0.0050 [-0.0075, -0.0034]** | **86/100** | - |
| condrates2 | 10 | 0.3092 | 0.7686 | -0.0046 [-0.0067, -0.0031] | 87/100 | - |
| **everything + condrates + condrates2** | 128 | **0.3083** | **0.7706** | **-0.0055 [-0.0081, -0.0038]** | **89/100** | - |

## Mega keyed EWMs, mega2 (sibling/clock), cheap sweep, final 1000 (Kaggle, 2026-11-21/22)
Validation 8001-8100 (100 users), LogLoss_w; online layer lr chosen on 8001-8050. Outputs in `kaggle_mega3m_v14/`,
`kaggle_final_v17/` (m2test, cheap; final1000 OOM after base/top200), `kaggle_final_v18/` (final1000 resumed).

| run | model | LogLoss_w | vs base [99% CI] |
|---|---|---|---|
| 300 users, 3M rows | base / groups / all 1,238 | 0.3138 / 0.3084 / 0.3074 | all: -0.0064 [-0.0093, -0.0045]; all - groups -0.0010 |
| 300 users, 4M rows | top200 / top200_m2 / top200_m2_ol0.003 | 0.3074 / 0.3055 / 0.3044 | -0.0094 [-0.0126, -0.0070], 97/100 |
| cheap (15 leaves, <=300 trees), base 0.3145 | top50 / top50_ol0.003 | 0.3102 / 0.3086 | -0.0059 [-0.0089, -0.0040] |
| 1000 users, 6M rows | base / top200 / top200_m2 | 0.3119 / 0.3064 / 0.3045 | m2 - top200 -0.0019 [-0.0028, -0.0009] |
| 1000 users, 6M rows | **top200_m2_ol0.003** | **0.3035** | -0.0084 [-0.0113, -0.0063], 94/100 |

RWKV-Instant on the same 87 aligned users (`kaggle_final_v18/final/vs_rwkv87.json`, identical test rows):
RWKV 0.2334; ours base 0.2504, top200 0.2437, top200_m2 0.2420, top200_m2_ol0.003 0.2410.
RWKV - best = -0.0075 [-0.0091, -0.0061], RWKV better on 86/87. Gap closed from 0.0169 to 0.0075 (55%); not beaten.


## Kill test for a sibling-sequence encoder (2026-11-26, local CPU)
Question: does the raw sibling sequence carry information our features miss? If yes, build a GBDT + small
sequence encoder (card/note/deck/user windows); if no, stop. Pre-set rule: gain < 0.001 -> stop, >= 0.002 -> go.
New group `sibwin` (features_x.py, 45 cols): last 5 earlier reviews of OTHER cards of the same note (rating, clock
seconds ago, duration, is_first, interval) and of the same deck (rating, seconds ago, duration, is_first).
Base = 78 + all 12 groups (202 cols); new = base + sibwin. Train 2001-2300 (4M rows), validation 8001-8100.
fx_eval gained `--base_groups`. Output `sibwin_kill/`, log `sibwin_kill.log`.

| model | LogLoss_w | AUC_w |
|---|---|---|
| base (202 cols) | 0.3083 | 0.7706 |
| base + sibwin (247 cols) | 0.3077 | 0.7734 |
| diff [99% CI] | **-0.0006 [-0.0013, -0.0001]**, 63/100 users better | |

Verdict: STOP. Real but tiny; even the CI edge (0.0013) is far from 0.002, and this base still lacks mega2's
note/clock columns, which overlap. Best new columns are the clock gaps (dw_ago1 rank 30, nw_ago1 rank 50); the
sibling ratings rank 175-221, so the grades of sibling reviews carry almost nothing beyond the existing features.
The RWKV "ids" ablation (+0.015) is not recoverable as sibling-sequence information for the GBDT; the encoder plan
is dropped. The 0.0075 gap to RWKV-Instant stands.


## Small-Transformer kill test (model C, 2026-11-26/27, Kaggle T4)
Plan: docs/superpowers/plans/2026-11-26-transformer-kill-test.md. Model C: 107,073 params, 3-layer Transformer
(d 64) over windows of earlier reviews (card 16, note's other cards 8, deck's other cards 16, user 32; grade,
duration, state, interval, minutes/days ago, same-card flag) + query token. Train 2001-2600 (6M rows, 3 epochs,
holdout 0.2416), Kaggle notebook52e4915672 v17, 27 min. Outputs: results/srsb_seq/c_kaggle_v17/, blend: results/srsb_seq/blend_c/.
Pre-set rule: GO only if C alone <= 0.310 AND blend beats the GBDT partner by >= 0.002 on 8051-8100.

| validation 8001-8100 | LogLoss_w | AUC_w |
|---|---|---|
| model C alone | 0.3136 | 0.758 |
| GBDT partner (78 + 12 groups + sibwin) | 0.3077 | 0.773 |
| blend 0.7 GBDT + 0.3 C (weights on 8001-8050) | 0.3068 | 0.775 |
| RWKV-Instant | 0.2966 | 0.796 |

Blend - GBDT: report users 8051-8100 -0.0009 [-0.0023, +0.0004] (36/50); all 100 -0.0009 [-0.0018, -0.0001].
Blend - RWKV-Instant: +0.0102 [+0.0086, +0.0124].
Verdict: STOP on both criteria. C alone is GBDT-level (0.3136 vs 0.3138 for the 78-feature GBDT), not RWKV-level,
and it carries < 0.001 of extra information over the GBDT. Reading the same windows RWKV reads, a small model does
not find RWKV's signal; that signal needs RWKV's scale (2.76M params, 5,000 users, full streams). Beating RWKV is closed.
