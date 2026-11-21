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
