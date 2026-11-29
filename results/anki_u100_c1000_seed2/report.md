# Results: anki_u100_c1000_seed2

## Data

- Users: 100, cards: 99396, events: 813877 (647828 train, 166049 test)
- Scored events: 108276, recall rate 0.845
- FSRS-6 optimised fallback users (defaults kept): 6
- Users with zero train rows: 0
- Git commit: None (dirty: None)
- Config: n_users=100, max_cards=1000, seed=2, iters=2000, burn=1000

Per-model timings (seconds):

| Model | Fit | Predict |
|---|---|---|
| FSRS-6 (default) | 0.042 | 51.289 |
| FSRS-6 (optimised) | 1447.604 | 51.273 |
| HLR (Settles & Meeder) | 101.589 | 0.329 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 31.820 | 0.927 |
| GBDT (LightGBM on history features) | 29.088 | 3.984 |

## Overall

| Model | n | Recall | Log loss | Brier | AUC | ECE | RMSE (bins) | Mean bias |
|---|---|---|---|---|---|---|---|---|
| Constant (global) | 108276 | 0.845 | 0.433 | 0.131 | 0.500 | 0.022 | 0.022 | 0.022 |
| Constant (per user) | 108276 | 0.845 | 0.406 | 0.122 | 0.699 | 0.026 | 0.044 | 0.021 |
| Constant (per user, smoothed) | 108276 | 0.845 | 0.406 | 0.122 | 0.699 | 0.026 | 0.044 | 0.021 |
| FSRS-6 (default) | 108276 | 0.845 | 0.364 | 0.111 | 0.771 | 0.012 | 0.022 | 0.012 |
| FSRS-6 (optimised) | 108276 | 0.845 | 0.352 | 0.108 | 0.796 | 0.017 | 0.020 | 0.015 |
| HLR (Settles & Meeder) | 108276 | 0.845 | 0.595 | 0.152 | 0.573 | 0.116 | 0.155 | 0.038 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 108276 | 0.845 | 0.351 | 0.107 | 0.797 | 0.015 | 0.019 | 0.015 |
| GBDT (LightGBM on history features) | 108276 | 0.845 | **0.331** | **0.103** | **0.825** | **0.008** | **0.012** | **0.003** |

Best value per column in bold. Mean bias is closest to zero.

Constants are floors and are not eligible for bold.

## Gap bins (days since the card's previous review)

### 1d (n = 16214)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.838 | 0.446 | 0.137 | 0.500 | 0.029 | 0.029 |
| Constant (per user) | 0.838 | 0.401 | 0.125 | 0.724 | 0.016 | 0.005 |
| Constant (per user, smoothed) | 0.838 | 0.401 | 0.125 | 0.724 | 0.017 | 0.005 |
| FSRS-6 (default) | 0.838 | 0.362 | 0.111 | 0.794 | 0.020 | 0.020 |
| FSRS-6 (optimised) | 0.838 | 0.361 | 0.109 | 0.807 | 0.025 | 0.025 |
| HLR (Settles & Meeder) | 0.838 | 0.894 | 0.160 | 0.656 | 0.158 | 0.158 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.838 | 0.350 | 0.107 | 0.817 | 0.020 | 0.018 |
| GBDT (LightGBM on history features) | 0.838 | **0.335** | **0.103** | **0.831** | **0.011** | **-0.008** |

### 2-3d (n = 15027)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.844 | 0.436 | 0.132 | 0.500 | 0.023 | 0.023 |
| Constant (per user) | 0.844 | 0.415 | 0.127 | 0.682 | 0.031 | -0.019 |
| Constant (per user, smoothed) | 0.844 | 0.415 | 0.127 | 0.684 | 0.031 | -0.019 |
| FSRS-6 (default) | 0.844 | 0.384 | 0.117 | 0.735 | 0.017 | 0.017 |
| FSRS-6 (optimised) | 0.844 | 0.372 | 0.114 | 0.765 | 0.018 | 0.010 |
| HLR (Settles & Meeder) | 0.844 | 0.707 | 0.152 | 0.667 | 0.146 | 0.146 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.844 | 0.378 | 0.114 | 0.760 | 0.021 | 0.010 |
| GBDT (LightGBM on history features) | 0.844 | **0.352** | **0.110** | **0.796** | **0.008** | **-0.005** |

### 4-14d (n = 30265)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.878 | 0.372 | 0.107 | 0.500 | 0.011 | -0.011 |
| Constant (per user) | 0.878 | 0.341 | 0.101 | 0.723 | 0.025 | -0.020 |
| Constant (per user, smoothed) | 0.878 | 0.341 | 0.101 | 0.724 | 0.025 | -0.020 |
| FSRS-6 (default) | 0.878 | 0.317 | 0.092 | 0.760 | 0.016 | -0.007 |
| FSRS-6 (optimised) | 0.878 | 0.298 | 0.089 | 0.805 | 0.006 | -0.004 |
| HLR (Settles & Meeder) | 0.878 | 0.461 | 0.115 | 0.620 | 0.097 | 0.096 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.878 | 0.302 | 0.089 | 0.799 | **0.005** | **-0.003** |
| GBDT (LightGBM on history features) | 0.878 | **0.291** | **0.087** | **0.819** | 0.008 | -0.004 |

### 15-60d (n = 25244)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.871 | 0.384 | 0.112 | 0.500 | 0.004 | -0.004 |
| Constant (per user) | 0.871 | 0.333 | 0.099 | 0.765 | 0.019 | 0.018 |
| Constant (per user, smoothed) | 0.871 | 0.333 | 0.099 | 0.765 | 0.019 | 0.018 |
| FSRS-6 (default) | 0.871 | 0.311 | 0.091 | 0.795 | 0.017 | **-0.002** |
| FSRS-6 (optimised) | 0.871 | 0.299 | 0.089 | 0.821 | **0.009** | 0.008 |
| HLR (Settles & Meeder) | 0.871 | 0.377 | 0.110 | 0.634 | 0.038 | 0.038 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.871 | 0.297 | 0.089 | 0.827 | 0.010 | 0.005 |
| GBDT (LightGBM on history features) | 0.871 | **0.287** | **0.086** | **0.840** | 0.010 | -0.006 |

### 61d+ (n = 21526)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.775 | 0.564 | 0.183 | 0.500 | 0.092 | 0.092 |
| Constant (per user) | 0.775 | 0.582 | 0.174 | 0.675 | 0.121 | 0.121 |
| Constant (per user, smoothed) | 0.775 | 0.581 | 0.174 | 0.675 | 0.121 | 0.121 |
| FSRS-6 (default) | 0.775 | 0.480 | 0.156 | 0.750 | 0.058 | 0.047 |
| FSRS-6 (optimised) | 0.775 | 0.469 | 0.152 | 0.763 | 0.066 | 0.046 |
| HLR (Settles & Meeder) | 0.775 | 0.738 | 0.246 | 0.623 | 0.212 | -0.212 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.775 | 0.466 | 0.150 | 0.769 | 0.059 | 0.053 |
| GBDT (LightGBM on history features) | 0.775 | **0.422** | **0.139** | **0.814** | **0.046** | **0.036** |

![Log loss by gap bin](gapbins_logloss.png)

## Paired differences (model minus reference), 95% user-cluster bootstrap

Bootstrap: 1000 user-cluster resamples with replacement, seed 0, 95% percentile CI, diff = model minus reference.

| Comparison | Metric | Diff | 95% CI |
|---|---|---|---|
| Constant (global) - FSRS-6 (optimised) | log_loss | 0.081 | [0.062, 0.102] * |
| Constant (global) - FSRS-6 (optimised) | brier | 0.023 | [0.017, 0.032] * |
| Constant (global) - FSRS-6 (optimised) | auc | -0.296 | [-0.328, -0.261] * |
| Constant (global) - FSRS-6 (optimised) | ece | 0.005 | [-0.019, 0.036] |
| Constant (per user) - FSRS-6 (optimised) | log_loss | 0.054 | [0.038, 0.076] * |
| Constant (per user) - FSRS-6 (optimised) | brier | 0.015 | [0.010, 0.019] * |
| Constant (per user) - FSRS-6 (optimised) | auc | -0.097 | [-0.139, -0.065] * |
| Constant (per user) - FSRS-6 (optimised) | ece | 0.008 | [0.000, 0.023] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | log_loss | 0.054 | [0.038, 0.075] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | brier | 0.015 | [0.010, 0.019] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | auc | -0.097 | [-0.139, -0.065] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | ece | 0.008 | [0.000, 0.023] * |
| FSRS-6 (default) - FSRS-6 (optimised) | log_loss | 0.012 | [0.001, 0.021] * |
| FSRS-6 (default) - FSRS-6 (optimised) | brier | 0.003 | [0.001, 0.005] * |
| FSRS-6 (default) - FSRS-6 (optimised) | auc | -0.025 | [-0.045, -0.005] * |
| FSRS-6 (default) - FSRS-6 (optimised) | ece | -0.005 | [-0.016, 0.010] |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | log_loss | 0.243 | [0.182, 0.321] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | brier | 0.044 | [0.031, 0.060] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | auc | -0.223 | [-0.294, -0.156] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | ece | 0.099 | [0.065, 0.134] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | log_loss | -0.001 | [-0.006, 0.006] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | brier | -0.001 | [-0.002, 0.000] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | auc | 0.001 | [-0.010, 0.009] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | ece | -0.002 | [-0.005, 0.002] |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | log_loss | -0.021 | [-0.032, -0.012] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | brier | -0.005 | [-0.008, -0.003] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | auc | 0.029 | [0.016, 0.046] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | ece | -0.010 | [-0.018, 0.002] |
| Constant (global) - Constant (per user, smoothed) | log_loss | 0.027 | [-0.001, 0.053] |
| Constant (global) - Constant (per user, smoothed) | brier | 0.009 | [0.004, 0.015] * |
| Constant (global) - Constant (per user, smoothed) | auc | -0.199 | [-0.250, -0.142] * |
| Constant (global) - Constant (per user, smoothed) | ece | -0.004 | [-0.030, 0.024] |
| Constant (per user) - Constant (per user, smoothed) | log_loss | 0.000 | [0.000, 0.001] * |
| Constant (per user) - Constant (per user, smoothed) | brier | 0.000 | [-0.000, 0.000] |
| Constant (per user) - Constant (per user, smoothed) | auc | -0.000 | [-0.001, 0.000] |
| Constant (per user) - Constant (per user, smoothed) | ece | 0.000 | [-0.000, 0.000] |
| FSRS-6 (default) - Constant (per user, smoothed) | log_loss | -0.042 | [-0.070, -0.022] * |
| FSRS-6 (default) - Constant (per user, smoothed) | brier | -0.011 | [-0.016, -0.007] * |
| FSRS-6 (default) - Constant (per user, smoothed) | auc | 0.072 | [0.036, 0.121] * |
| FSRS-6 (default) - Constant (per user, smoothed) | ece | -0.013 | [-0.028, 0.000] |
| FSRS-6 (optimised) - Constant (per user, smoothed) | log_loss | -0.054 | [-0.075, -0.038] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | brier | -0.015 | [-0.019, -0.010] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | auc | 0.097 | [0.065, 0.139] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | ece | -0.008 | [-0.023, -0.000] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | log_loss | 0.189 | [0.120, 0.269] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | brier | 0.030 | [0.017, 0.044] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | auc | -0.126 | [-0.217, -0.031] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | ece | 0.091 | [0.056, 0.121] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | log_loss | -0.055 | [-0.075, -0.040] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | brier | -0.015 | [-0.020, -0.011] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | auc | 0.098 | [0.068, 0.137] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | ece | -0.010 | [-0.025, -0.003] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | log_loss | -0.075 | [-0.106, -0.052] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | brier | -0.020 | [-0.026, -0.014] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | auc | 0.126 | [0.087, 0.178] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | ece | -0.018 | [-0.035, -0.007] * |

* CI excludes 0.

## Per-user wins on log loss

| Comparison | Users | Users with lower log loss | Share |
|---|---|---|---|
| Constant (global) vs FSRS-6 (optimised) | 100 | 17 | 0.170 |
| Constant (per user) vs FSRS-6 (optimised) | 100 | 22 | 0.220 |
| Constant (per user, smoothed) vs FSRS-6 (optimised) | 100 | 23 | 0.230 |
| FSRS-6 (default) vs FSRS-6 (optimised) | 100 | 28 | 0.280 |
| HLR (Settles & Meeder) vs FSRS-6 (optimised) | 100 | 11 | 0.110 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs FSRS-6 (optimised) | 100 | 62 | 0.620 |
| GBDT (LightGBM on history features) vs FSRS-6 (optimised) | 100 | 76 | 0.760 |
| Constant (global) vs Constant (per user, smoothed) | 100 | 37 | 0.370 |
| Constant (per user) vs Constant (per user, smoothed) | 100 | 51 | 0.510 |
| FSRS-6 (default) vs Constant (per user, smoothed) | 100 | 69 | 0.690 |
| FSRS-6 (optimised) vs Constant (per user, smoothed) | 100 | 77 | 0.770 |
| HLR (Settles & Meeder) vs Constant (per user, smoothed) | 100 | 12 | 0.120 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs Constant (per user, smoothed) | 100 | 79 | 0.790 |
| GBDT (LightGBM on history features) vs Constant (per user, smoothed) | 100 | 92 | 0.920 |

Share = users with lower log loss for the model / users with a finite log loss for both.

## Figures

![Reliability](reliability.png)
