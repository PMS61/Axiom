# Results: paper_duolingo (Duolingo dataset)

## Data

- Dataset: Duolingo learning traces (Settles & Meeder 2016), min_user_rows=1
- Users: 115222, cards: 5861629, events: 12854226 (6468512 train, 6385714 test)
- Scored events: 1189355, recall rate 0.920
- FSRS-6 optimised fallback users (defaults kept): 115110
- Users with zero train rows: 64254
- Git commit: ea51d426a5868824b78a38347732ada9bd8d562b (dirty: True)
- Config: n_users=0, max_cards=1000000000, seed=0, iters=2000, burn=1000

Per-model timings (seconds):

| Model | Fit | Predict |
|---|---|---|
| FSRS-6 (default) | 2.836 | 2528.601 |
| FSRS-6 (optimised) | 687.517 | 2520.613 |
| HLR (Settles & Meeder) | 234.849 | 8.949 |
| Ours (GPU port) | 2597.887 | 1943.899 |
| LagLogit + dt (baseline) | 894.094 | 149.087 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 489.410 | 26.306 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 756.047 | 28.479 |
| GBDT (LightGBM on history features) | 264.515 | 90.129 |

## Overall

| Model | n | Recall | Log loss | Brier | AUC | ECE | RMSE (bins) | Mean bias |
|---|---|---|---|---|---|---|---|---|
| Constant (global) | 1189355 | 0.920 | 0.279 | 0.074 | 0.500 | 0.003 | 0.003 | -0.003 |
| Constant (per user) | 1189355 | 0.920 | 0.372 | 0.075 | 0.610 | 0.021 | 0.048 | -0.002 |
| Constant (per user, smoothed) | 1189355 | 0.920 | 0.272 | 0.072 | 0.615 | 0.008 | 0.016 | -0.004 |
| FSRS-6 (default) | 1189355 | 0.920 | 0.302 | 0.078 | 0.566 | 0.051 | 0.070 | -0.025 |
| FSRS-6 (optimised) | 1189355 | 0.920 | 0.300 | 0.078 | 0.570 | 0.050 | 0.070 | -0.026 |
| HLR (Settles & Meeder) | 1189355 | 0.920 | 0.418 | 0.079 | 0.521 | 0.072 | 0.072 | 0.072 |
| Ours (GPU port) | 1189355 | 0.920 | 0.268 | 0.071 | 0.656 | 0.014 | 0.017 | 0.004 |
| LagLogit + dt (baseline) | 1189355 | 0.920 | 0.291 | 0.076 | 0.653 | 0.020 | 0.068 | -0.001 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 1189355 | 0.920 | 0.289 | 0.075 | 0.609 | 0.035 | 0.048 | -0.007 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 1189355 | 0.920 | 0.283 | 0.074 | 0.613 | 0.032 | 0.044 | -0.010 |
| GBDT (LightGBM on history features) | 1189355 | 0.920 | **0.259** | **0.070** | **0.697** | **0.001** | **0.003** | **0.000** |

Best value per column in bold. Mean bias is closest to zero.

Constants are floors and are not eligible for bold.

## Gap bins (days since the card's previous review)

### 1d (n = 444662)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.922 | 0.274 | 0.072 | 0.500 | 0.005 | -0.005 |
| Constant (per user) | 0.922 | 0.352 | 0.072 | 0.609 | 0.018 | -0.005 |
| Constant (per user, smoothed) | 0.922 | 0.266 | 0.070 | 0.613 | 0.006 | -0.006 |
| FSRS-6 (default) | 0.922 | 0.290 | 0.072 | 0.580 | 0.031 | 0.021 |
| FSRS-6 (optimised) | 0.922 | 0.288 | 0.072 | 0.584 | 0.031 | 0.020 |
| HLR (Settles & Meeder) | 0.922 | 0.481 | 0.077 | 0.543 | 0.075 | 0.075 |
| Ours (GPU port) | 0.922 | 0.261 | 0.069 | 0.660 | 0.013 | 0.002 |
| LagLogit + dt (baseline) | 0.922 | 0.290 | 0.075 | 0.652 | 0.021 | 0.001 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 0.922 | 0.287 | 0.071 | 0.616 | 0.033 | 0.025 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.922 | 0.278 | 0.071 | 0.619 | 0.028 | 0.022 |
| GBDT (LightGBM on history features) | 0.922 | **0.253** | **0.068** | **0.698** | **0.001** | **0.001** |

### 2-3d (n = 376692)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.919 | 0.280 | 0.074 | 0.500 | 0.002 | -0.002 |
| Constant (per user) | 0.919 | 0.378 | 0.075 | 0.610 | 0.022 | -0.002 |
| Constant (per user, smoothed) | 0.919 | 0.273 | 0.073 | 0.614 | 0.008 | -0.003 |
| FSRS-6 (default) | 0.919 | 0.293 | 0.076 | 0.564 | 0.032 | -0.018 |
| FSRS-6 (optimised) | 0.919 | 0.292 | 0.076 | 0.567 | 0.031 | -0.019 |
| HLR (Settles & Meeder) | 0.919 | 0.407 | 0.079 | 0.530 | 0.074 | 0.074 |
| Ours (GPU port) | 0.919 | 0.270 | 0.072 | 0.652 | 0.014 | 0.004 |
| LagLogit + dt (baseline) | 0.919 | 0.291 | 0.076 | 0.650 | 0.019 | -0.000 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 0.919 | 0.285 | 0.074 | 0.616 | 0.027 | -0.006 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.919 | 0.279 | 0.074 | 0.621 | 0.024 | -0.011 |
| GBDT (LightGBM on history features) | 0.919 | **0.260** | **0.070** | **0.695** | **0.001** | **-0.000** |

### 4-14d (n = 368001)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.917 | 0.285 | 0.076 | 0.500 | 0.000 | -0.000 |
| Constant (per user) | 0.917 | 0.393 | 0.077 | 0.612 | 0.024 | 0.001 |
| Constant (per user, smoothed) | 0.917 | 0.279 | 0.074 | 0.619 | 0.010 | -0.001 |
| FSRS-6 (default) | 0.917 | 0.325 | 0.087 | 0.554 | 0.095 | -0.088 |
| FSRS-6 (optimised) | 0.917 | 0.324 | 0.087 | 0.556 | 0.094 | -0.088 |
| HLR (Settles & Meeder) | 0.917 | 0.353 | 0.080 | 0.522 | 0.065 | 0.065 |
| Ours (GPU port) | 0.917 | 0.275 | 0.074 | 0.655 | 0.016 | 0.006 |
| LagLogit + dt (baseline) | 0.917 | 0.292 | 0.077 | 0.658 | 0.020 | -0.005 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 0.917 | 0.297 | 0.079 | 0.616 | 0.048 | -0.045 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.917 | 0.293 | 0.079 | 0.622 | 0.049 | -0.049 |
| GBDT (LightGBM on history features) | 0.917 | **0.265** | **0.072** | **0.696** | **0.001** | **0.000** |

### 15-60d

No scored events in this bin.

### 61d+

No scored events in this bin.

![Log loss by gap bin](gapbins_logloss.png)

## Paired differences (model minus reference), 95% user-cluster bootstrap

Bootstrap: 1000 user-cluster resamples with replacement, seed 0, 95% percentile CI, diff = model minus reference.

| Comparison | Metric | Diff | 95% CI |
|---|---|---|---|
| Constant (global) - FSRS-6 (optimised) | log_loss | -0.021 | [-0.023, -0.019] * |
| Constant (global) - FSRS-6 (optimised) | brier | -0.004 | [-0.005, -0.004] * |
| Constant (global) - FSRS-6 (optimised) | auc | -0.070 | [-0.076, -0.063] * |
| Constant (global) - FSRS-6 (optimised) | ece | -0.048 | [-0.049, -0.046] * |
| Constant (per user) - FSRS-6 (optimised) | log_loss | 0.072 | [0.067, 0.078] * |
| Constant (per user) - FSRS-6 (optimised) | brier | -0.003 | [-0.004, -0.003] * |
| Constant (per user) - FSRS-6 (optimised) | auc | 0.041 | [0.036, 0.045] * |
| Constant (per user) - FSRS-6 (optimised) | ece | -0.029 | [-0.030, -0.028] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | log_loss | -0.028 | [-0.029, -0.027] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | brier | -0.006 | [-0.006, -0.006] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | auc | 0.046 | [0.042, 0.051] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | ece | -0.043 | [-0.044, -0.041] * |
| FSRS-6 (default) - FSRS-6 (optimised) | log_loss | 0.002 | [0.001, 0.002] * |
| FSRS-6 (default) - FSRS-6 (optimised) | brier | 0.000 | [0.000, 0.000] * |
| FSRS-6 (default) - FSRS-6 (optimised) | auc | -0.003 | [-0.005, -0.002] * |
| FSRS-6 (default) - FSRS-6 (optimised) | ece | 0.000 | [0.000, 0.001] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | log_loss | 0.118 | [0.112, 0.124] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | brier | 0.001 | [0.000, 0.002] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | auc | -0.049 | [-0.055, -0.043] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | ece | 0.021 | [0.019, 0.023] * |
| Ours (GPU port) - FSRS-6 (optimised) | log_loss | -0.032 | [-0.033, -0.031] * |
| Ours (GPU port) - FSRS-6 (optimised) | brier | -0.006 | [-0.007, -0.006] * |
| Ours (GPU port) - FSRS-6 (optimised) | auc | 0.087 | [0.083, 0.091] * |
| Ours (GPU port) - FSRS-6 (optimised) | ece | -0.036 | [-0.037, -0.035] * |
| LagLogit + dt (baseline) - FSRS-6 (optimised) | log_loss | -0.009 | [-0.012, -0.007] * |
| LagLogit + dt (baseline) - FSRS-6 (optimised) | brier | -0.002 | [-0.002, -0.001] * |
| LagLogit + dt (baseline) - FSRS-6 (optimised) | auc | 0.084 | [0.080, 0.088] * |
| LagLogit + dt (baseline) - FSRS-6 (optimised) | ece | -0.030 | [-0.031, -0.029] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - FSRS-6 (optimised) | log_loss | -0.011 | [-0.012, -0.010] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - FSRS-6 (optimised) | brier | -0.003 | [-0.003, -0.003] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - FSRS-6 (optimised) | auc | 0.039 | [0.035, 0.043] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - FSRS-6 (optimised) | ece | -0.015 | [-0.016, -0.014] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | log_loss | -0.017 | [-0.018, -0.016] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | brier | -0.004 | [-0.004, -0.004] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | auc | 0.044 | [0.040, 0.048] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | ece | -0.019 | [-0.020, -0.018] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | log_loss | -0.041 | [-0.042, -0.041] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | brier | -0.008 | [-0.008, -0.008] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | auc | 0.127 | [0.124, 0.131] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | ece | -0.050 | [-0.051, -0.049] * |
| Constant (global) - Ours (GPU port) | log_loss | 0.011 | [0.009, 0.013] * |
| Constant (global) - Ours (GPU port) | brier | 0.002 | [0.002, 0.003] * |
| Constant (global) - Ours (GPU port) | auc | -0.156 | [-0.162, -0.149] * |
| Constant (global) - Ours (GPU port) | ece | -0.011 | [-0.013, -0.010] * |
| Constant (per user) - Ours (GPU port) | log_loss | 0.104 | [0.099, 0.110] * |
| Constant (per user) - Ours (GPU port) | brier | 0.003 | [0.003, 0.004] * |
| Constant (per user) - Ours (GPU port) | auc | -0.046 | [-0.049, -0.043] * |
| Constant (per user) - Ours (GPU port) | ece | 0.007 | [0.006, 0.008] * |
| Constant (per user, smoothed) - Ours (GPU port) | log_loss | 0.004 | [0.003, 0.005] * |
| Constant (per user, smoothed) - Ours (GPU port) | brier | 0.001 | [0.001, 0.001] * |
| Constant (per user, smoothed) - Ours (GPU port) | auc | -0.041 | [-0.044, -0.038] * |
| Constant (per user, smoothed) - Ours (GPU port) | ece | -0.006 | [-0.007, -0.005] * |
| FSRS-6 (default) - Ours (GPU port) | log_loss | 0.034 | [0.033, 0.035] * |
| FSRS-6 (default) - Ours (GPU port) | brier | 0.007 | [0.006, 0.007] * |
| FSRS-6 (default) - Ours (GPU port) | auc | -0.090 | [-0.094, -0.086] * |
| FSRS-6 (default) - Ours (GPU port) | ece | 0.037 | [0.036, 0.038] * |
| FSRS-6 (optimised) - Ours (GPU port) | log_loss | 0.032 | [0.031, 0.033] * |
| FSRS-6 (optimised) - Ours (GPU port) | brier | 0.006 | [0.006, 0.007] * |
| FSRS-6 (optimised) - Ours (GPU port) | auc | -0.087 | [-0.091, -0.083] * |
| FSRS-6 (optimised) - Ours (GPU port) | ece | 0.036 | [0.035, 0.037] * |
| HLR (Settles & Meeder) - Ours (GPU port) | log_loss | 0.150 | [0.144, 0.156] * |
| HLR (Settles & Meeder) - Ours (GPU port) | brier | 0.007 | [0.007, 0.008] * |
| HLR (Settles & Meeder) - Ours (GPU port) | auc | -0.135 | [-0.143, -0.128] * |
| HLR (Settles & Meeder) - Ours (GPU port) | ece | 0.057 | [0.056, 0.059] * |
| LagLogit + dt (baseline) - Ours (GPU port) | log_loss | 0.023 | [0.021, 0.025] * |
| LagLogit + dt (baseline) - Ours (GPU port) | brier | 0.005 | [0.004, 0.005] * |
| LagLogit + dt (baseline) - Ours (GPU port) | auc | -0.003 | [-0.004, -0.001] * |
| LagLogit + dt (baseline) - Ours (GPU port) | ece | 0.006 | [0.005, 0.007] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Ours (GPU port) | log_loss | 0.021 | [0.020, 0.022] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Ours (GPU port) | brier | 0.003 | [0.003, 0.003] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Ours (GPU port) | auc | -0.047 | [-0.051, -0.044] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Ours (GPU port) | ece | 0.021 | [0.020, 0.022] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Ours (GPU port) | log_loss | 0.015 | [0.014, 0.016] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Ours (GPU port) | brier | 0.003 | [0.002, 0.003] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Ours (GPU port) | auc | -0.043 | [-0.046, -0.040] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Ours (GPU port) | ece | 0.018 | [0.017, 0.019] * |
| GBDT (LightGBM on history features) - Ours (GPU port) | log_loss | -0.009 | [-0.010, -0.009] * |
| GBDT (LightGBM on history features) - Ours (GPU port) | brier | -0.001 | [-0.002, -0.001] * |
| GBDT (LightGBM on history features) - Ours (GPU port) | auc | 0.041 | [0.039, 0.043] * |
| GBDT (LightGBM on history features) - Ours (GPU port) | ece | -0.014 | [-0.014, -0.012] * |
| Constant (global) - Constant (per user, smoothed) | log_loss | 0.007 | [0.005, 0.009] * |
| Constant (global) - Constant (per user, smoothed) | brier | 0.002 | [0.001, 0.002] * |
| Constant (global) - Constant (per user, smoothed) | auc | -0.115 | [-0.123, -0.108] * |
| Constant (global) - Constant (per user, smoothed) | ece | -0.005 | [-0.007, -0.003] * |
| Constant (per user) - Constant (per user, smoothed) | log_loss | 0.100 | [0.095, 0.106] * |
| Constant (per user) - Constant (per user, smoothed) | brier | 0.002 | [0.002, 0.003] * |
| Constant (per user) - Constant (per user, smoothed) | auc | -0.005 | [-0.006, -0.004] * |
| Constant (per user) - Constant (per user, smoothed) | ece | 0.013 | [0.013, 0.014] * |
| FSRS-6 (default) - Constant (per user, smoothed) | log_loss | 0.030 | [0.028, 0.031] * |
| FSRS-6 (default) - Constant (per user, smoothed) | brier | 0.006 | [0.006, 0.006] * |
| FSRS-6 (default) - Constant (per user, smoothed) | auc | -0.049 | [-0.054, -0.044] * |
| FSRS-6 (default) - Constant (per user, smoothed) | ece | 0.043 | [0.042, 0.044] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | log_loss | 0.028 | [0.027, 0.029] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | brier | 0.006 | [0.006, 0.006] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | auc | -0.046 | [-0.051, -0.042] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | ece | 0.043 | [0.041, 0.044] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | log_loss | 0.146 | [0.140, 0.152] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | brier | 0.007 | [0.006, 0.007] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | auc | -0.095 | [-0.103, -0.087] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | ece | 0.064 | [0.062, 0.066] * |
| Ours (GPU port) - Constant (per user, smoothed) | log_loss | -0.004 | [-0.005, -0.003] * |
| Ours (GPU port) - Constant (per user, smoothed) | brier | -0.001 | [-0.001, -0.001] * |
| Ours (GPU port) - Constant (per user, smoothed) | auc | 0.041 | [0.038, 0.044] * |
| Ours (GPU port) - Constant (per user, smoothed) | ece | 0.006 | [0.005, 0.007] * |
| LagLogit + dt (baseline) - Constant (per user, smoothed) | log_loss | 0.019 | [0.017, 0.021] * |
| LagLogit + dt (baseline) - Constant (per user, smoothed) | brier | 0.004 | [0.004, 0.004] * |
| LagLogit + dt (baseline) - Constant (per user, smoothed) | auc | 0.038 | [0.035, 0.041] * |
| LagLogit + dt (baseline) - Constant (per user, smoothed) | ece | 0.012 | [0.011, 0.013] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Constant (per user, smoothed) | log_loss | 0.017 | [0.016, 0.018] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Constant (per user, smoothed) | brier | 0.003 | [0.002, 0.003] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Constant (per user, smoothed) | auc | -0.007 | [-0.009, -0.004] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Constant (per user, smoothed) | ece | 0.028 | [0.027, 0.029] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | log_loss | 0.011 | [0.010, 0.011] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | brier | 0.002 | [0.002, 0.002] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | auc | -0.002 | [-0.005, 0.000] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | ece | 0.024 | [0.023, 0.025] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | log_loss | -0.013 | [-0.014, -0.013] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | brier | -0.002 | [-0.002, -0.002] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | auc | 0.081 | [0.078, 0.085] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | ece | -0.007 | [-0.008, -0.006] * |

* CI excludes 0.

## Per-user wins on log loss

| Comparison | Users | Users with lower log loss | Share |
|---|---|---|---|
| Constant (global) vs FSRS-6 (optimised) | 41223 | 26550 | 0.644 |
| Constant (per user) vs FSRS-6 (optimised) | 41223 | 25496 | 0.618 |
| Constant (per user, smoothed) vs FSRS-6 (optimised) | 41223 | 27298 | 0.662 |
| FSRS-6 (default) vs FSRS-6 (optimised) | 41223 | 10 | 0.000 |
| HLR (Settles & Meeder) vs FSRS-6 (optimised) | 41223 | 23766 | 0.577 |
| Ours (GPU port) vs FSRS-6 (optimised) | 41223 | 30511 | 0.740 |
| LagLogit + dt (baseline) vs FSRS-6 (optimised) | 41223 | 29525 | 0.716 |
| Ours v2 (hierarchical Bayesian FSRS-style) vs FSRS-6 (optimised) | 41223 | 29013 | 0.704 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs FSRS-6 (optimised) | 41223 | 29473 | 0.715 |
| GBDT (LightGBM on history features) vs FSRS-6 (optimised) | 41223 | 32151 | 0.780 |
| Constant (global) vs Ours (GPU port) | 41223 | 14766 | 0.358 |
| Constant (per user) vs Ours (GPU port) | 41223 | 16033 | 0.389 |
| Constant (per user, smoothed) vs Ours (GPU port) | 41223 | 15104 | 0.366 |
| FSRS-6 (default) vs Ours (GPU port) | 41223 | 10706 | 0.260 |
| FSRS-6 (optimised) vs Ours (GPU port) | 41223 | 10712 | 0.260 |
| HLR (Settles & Meeder) vs Ours (GPU port) | 41223 | 21289 | 0.516 |
| LagLogit + dt (baseline) vs Ours (GPU port) | 41223 | 23502 | 0.570 |
| Ours v2 (hierarchical Bayesian FSRS-style) vs Ours (GPU port) | 41223 | 16480 | 0.400 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs Ours (GPU port) | 41223 | 16364 | 0.397 |
| GBDT (LightGBM on history features) vs Ours (GPU port) | 41223 | 21968 | 0.533 |
| Constant (global) vs Constant (per user, smoothed) | 41223 | 12888 | 0.313 |
| Constant (per user) vs Constant (per user, smoothed) | 41223 | 13543 | 0.329 |
| FSRS-6 (default) vs Constant (per user, smoothed) | 41223 | 13915 | 0.338 |
| FSRS-6 (optimised) vs Constant (per user, smoothed) | 41223 | 13925 | 0.338 |
| HLR (Settles & Meeder) vs Constant (per user, smoothed) | 41223 | 21908 | 0.531 |
| Ours (GPU port) vs Constant (per user, smoothed) | 41223 | 26119 | 0.634 |
| LagLogit + dt (baseline) vs Constant (per user, smoothed) | 41223 | 24737 | 0.600 |
| Ours v2 (hierarchical Bayesian FSRS-style) vs Constant (per user, smoothed) | 41223 | 21359 | 0.518 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs Constant (per user, smoothed) | 41223 | 20772 | 0.504 |
| GBDT (LightGBM on history features) vs Constant (per user, smoothed) | 41223 | 27712 | 0.672 |

Share = users with lower log loss for the model / users with a finite log loss for both.

## MCMC diagnostics

R-hat here is split-R-hat computed on a single chain (no between-chain comparison). ESS is the effective sample size of the kept draws.

### Ours (GPU port)

Kept draws: 100; lambda Metropolis-Hastings acceptance: mean after burn-in 0.152, mean over all sweeps 0.160. lambda acceptance: mean over all Gibbs sweeps (mh_acc_rate) and over sweeps after burn-in (mh_acc_rate_mean_postburn).

| Param | Mean | 95% interval | ESS | R-hat |
|---|---|---|---|---|
| lam | 1.034 | [0.956, 1.136] | 3 | 2.481 |
| sigma2 | 0.603 | [0.571, 0.648] | 3 | 2.449 |
| b0 | 3.673 | [3.649, 3.686] | 4 | 1.771 |
| g0 | -0.184 | [-0.206, -0.171] | 10 | 1.157 |
| tau2_alpha | 1.341 | [1.314, 1.363] | 20 | 1.012 |
| tau2_beta | 0.205 | [0.198, 0.218] | 3 | 2.151 |
| tau2_gamma | 0.340 | [0.302, 0.373] | 3 | 2.641 |

## Figures

![Reliability](reliability.png)
