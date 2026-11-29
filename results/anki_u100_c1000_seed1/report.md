# Results: anki_u100_c1000_seed1

## Data

- Users: 100, cards: 99497, events: 813933 (647118 train, 166815 test)
- Scored events: 103057, recall rate 0.867
- FSRS-6 optimised fallback users (defaults kept): 4
- Users with zero train rows: 0
- Git commit: None (dirty: None)
- Config: n_users=100, max_cards=1000, seed=1, iters=2000, burn=1000

Per-model timings (seconds):

| Model | Fit | Predict |
|---|---|---|
| FSRS-6 (default) | 0.042 | 51.237 |
| FSRS-6 (optimised) | 1461.649 | 50.804 |
| HLR (Settles & Meeder) | 100.446 | 0.325 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 30.823 | 3.149 |
| GBDT (LightGBM on history features) | 35.205 | 4.856 |

## Overall

| Model | n | Recall | Log loss | Brier | AUC | ECE | RMSE (bins) | Mean bias |
|---|---|---|---|---|---|---|---|---|
| Constant (global) | 103057 | 0.867 | 0.393 | 0.116 | 0.500 | 0.003 | 0.003 | 0.003 |
| Constant (per user) | 103057 | 0.867 | 0.361 | 0.108 | 0.709 | 0.017 | 0.031 | 0.001 |
| Constant (per user, smoothed) | 103057 | 0.867 | 0.361 | 0.108 | 0.709 | 0.017 | 0.031 | 0.001 |
| FSRS-6 (default) | 103057 | 0.867 | 0.325 | 0.097 | 0.786 | **0.006** | 0.017 | **-0.000** |
| FSRS-6 (optimised) | 103057 | 0.867 | 0.314 | 0.094 | 0.806 | 0.013 | 0.019 | -0.006 |
| HLR (Settles & Meeder) | 103057 | 0.867 | 0.555 | 0.135 | 0.522 | 0.108 | 0.142 | 0.042 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 103057 | 0.867 | 0.308 | 0.093 | 0.815 | 0.011 | 0.017 | -0.005 |
| GBDT (LightGBM on history features) | 103057 | 0.867 | **0.292** | **0.088** | **0.841** | 0.008 | **0.014** | 0.000 |

Best value per column in bold. Mean bias is closest to zero.

Constants are floors and are not eligible for bold.

## Gap bins (days since the card's previous review)

### 1d (n = 15544)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.818 | 0.485 | 0.152 | 0.500 | 0.052 | 0.052 |
| Constant (per user) | 0.818 | 0.467 | 0.146 | 0.645 | 0.045 | 0.033 |
| Constant (per user, smoothed) | 0.818 | 0.467 | 0.146 | 0.645 | 0.042 | 0.033 |
| FSRS-6 (default) | 0.818 | 0.399 | 0.123 | 0.775 | 0.033 | 0.033 |
| FSRS-6 (optimised) | 0.818 | 0.390 | 0.120 | 0.797 | 0.037 | 0.037 |
| HLR (Settles & Meeder) | 0.818 | 0.975 | 0.173 | 0.650 | 0.172 | 0.172 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.818 | 0.378 | 0.117 | 0.803 | 0.027 | 0.022 |
| GBDT (LightGBM on history features) | 0.818 | **0.358** | **0.112** | **0.822** | **0.018** | **0.004** |

### 2-3d (n = 13212)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.846 | 0.433 | 0.131 | 0.500 | 0.024 | 0.024 |
| Constant (per user) | 0.846 | 0.403 | 0.123 | 0.686 | 0.026 | -0.003 |
| Constant (per user, smoothed) | 0.846 | 0.403 | 0.123 | 0.686 | 0.026 | -0.003 |
| FSRS-6 (default) | 0.846 | 0.360 | 0.108 | 0.772 | 0.009 | **-0.002** |
| FSRS-6 (optimised) | 0.846 | 0.349 | 0.105 | 0.798 | **0.007** | -0.006 |
| HLR (Settles & Meeder) | 0.846 | 0.694 | 0.148 | 0.665 | 0.142 | 0.142 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.846 | 0.345 | 0.105 | 0.803 | 0.015 | -0.011 |
| GBDT (LightGBM on history features) | 0.846 | **0.329** | **0.101** | **0.826** | 0.015 | -0.009 |

### 4-14d (n = 34936)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.888 | 0.353 | 0.100 | 0.500 | 0.018 | -0.018 |
| Constant (per user) | 0.888 | 0.319 | 0.094 | 0.740 | 0.029 | -0.029 |
| Constant (per user, smoothed) | 0.888 | 0.319 | 0.094 | 0.740 | 0.029 | -0.029 |
| FSRS-6 (default) | 0.888 | 0.287 | 0.084 | 0.801 | 0.013 | -0.008 |
| FSRS-6 (optimised) | 0.888 | 0.274 | 0.081 | 0.825 | 0.017 | -0.016 |
| HLR (Settles & Meeder) | 0.888 | 0.421 | 0.105 | 0.651 | 0.087 | 0.087 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.888 | 0.272 | 0.080 | 0.830 | 0.015 | -0.015 |
| GBDT (LightGBM on history features) | 0.888 | **0.261** | **0.078** | **0.846** | **0.005** | **-0.002** |

### 15-60d (n = 24303)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.899 | 0.331 | 0.092 | 0.500 | 0.029 | -0.029 |
| Constant (per user) | 0.899 | 0.292 | 0.086 | 0.747 | 0.014 | -0.004 |
| Constant (per user, smoothed) | 0.899 | 0.292 | 0.086 | 0.747 | 0.014 | -0.004 |
| FSRS-6 (default) | 0.899 | 0.270 | 0.079 | 0.797 | **0.010** | -0.002 |
| FSRS-6 (optimised) | 0.899 | 0.259 | 0.076 | 0.824 | 0.015 | -0.013 |
| HLR (Settles & Meeder) | 0.899 | 0.328 | 0.090 | 0.596 | 0.016 | 0.011 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.899 | 0.257 | 0.076 | 0.825 | 0.010 | -0.007 |
| GBDT (LightGBM on history features) | 0.899 | **0.248** | **0.074** | **0.840** | 0.010 | **-0.001** |

### 61d+ (n = 15062)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.834 | 0.456 | 0.140 | 0.500 | 0.036 | 0.036 |
| Constant (per user) | 0.834 | 0.424 | 0.128 | 0.697 | 0.049 | 0.049 |
| Constant (per user, smoothed) | 0.834 | 0.424 | 0.128 | 0.697 | 0.049 | 0.049 |
| FSRS-6 (default) | 0.834 | 0.392 | 0.121 | 0.752 | 0.025 | -0.011 |
| FSRS-6 (optimised) | 0.834 | 0.387 | 0.118 | 0.762 | 0.038 | -0.012 |
| HLR (Settles & Meeder) | 0.834 | 0.680 | 0.225 | 0.564 | 0.233 | -0.233 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.834 | 0.370 | 0.113 | 0.781 | 0.022 | **0.001** |
| GBDT (LightGBM on history features) | 0.834 | **0.331** | **0.100** | **0.839** | **0.021** | 0.014 |

![Log loss by gap bin](gapbins_logloss.png)

## Paired differences (model minus reference), 95% user-cluster bootstrap

Bootstrap: 1000 user-cluster resamples with replacement, seed 0, 95% percentile CI, diff = model minus reference.

| Comparison | Metric | Diff | 95% CI |
|---|---|---|---|
| Constant (global) - FSRS-6 (optimised) | log_loss | 0.079 | [0.056, 0.105] * |
| Constant (global) - FSRS-6 (optimised) | brier | 0.021 | [0.015, 0.029] * |
| Constant (global) - FSRS-6 (optimised) | auc | -0.306 | [-0.351, -0.259] * |
| Constant (global) - FSRS-6 (optimised) | ece | -0.009 | [-0.016, 0.023] |
| Constant (per user) - FSRS-6 (optimised) | log_loss | 0.047 | [0.030, 0.068] * |
| Constant (per user) - FSRS-6 (optimised) | brier | 0.014 | [0.009, 0.020] * |
| Constant (per user) - FSRS-6 (optimised) | auc | -0.096 | [-0.139, -0.065] * |
| Constant (per user) - FSRS-6 (optimised) | ece | 0.005 | [-0.003, 0.020] |
| Constant (per user, smoothed) - FSRS-6 (optimised) | log_loss | 0.047 | [0.030, 0.068] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | brier | 0.014 | [0.009, 0.020] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | auc | -0.096 | [-0.139, -0.065] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | ece | 0.004 | [-0.003, 0.020] |
| FSRS-6 (default) - FSRS-6 (optimised) | log_loss | 0.010 | [0.004, 0.017] * |
| FSRS-6 (default) - FSRS-6 (optimised) | brier | 0.003 | [0.001, 0.005] * |
| FSRS-6 (default) - FSRS-6 (optimised) | auc | -0.020 | [-0.033, -0.007] * |
| FSRS-6 (default) - FSRS-6 (optimised) | ece | -0.007 | [-0.012, 0.006] |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | log_loss | 0.241 | [0.185, 0.318] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | brier | 0.041 | [0.031, 0.053] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | auc | -0.283 | [-0.340, -0.223] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | ece | 0.095 | [0.068, 0.127] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | log_loss | -0.006 | [-0.010, -0.003] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | brier | -0.002 | [-0.003, -0.000] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | auc | 0.009 | [0.004, 0.016] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | ece | -0.002 | [-0.006, 0.003] |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | log_loss | -0.023 | [-0.037, -0.014] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | brier | -0.006 | [-0.009, -0.004] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | auc | 0.035 | [0.019, 0.060] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | ece | -0.005 | [-0.012, 0.002] |
| Constant (global) - Constant (per user, smoothed) | log_loss | 0.032 | [0.014, 0.052] * |
| Constant (global) - Constant (per user, smoothed) | brier | 0.007 | [0.003, 0.013] * |
| Constant (global) - Constant (per user, smoothed) | auc | -0.209 | [-0.254, -0.153] * |
| Constant (global) - Constant (per user, smoothed) | ece | -0.014 | [-0.028, 0.017] |
| Constant (per user) - Constant (per user, smoothed) | log_loss | 0.000 | [0.000, 0.000] * |
| Constant (per user) - Constant (per user, smoothed) | brier | 0.000 | [0.000, 0.000] * |
| Constant (per user) - Constant (per user, smoothed) | auc | 0.000 | [-0.000, 0.000] |
| Constant (per user) - Constant (per user, smoothed) | ece | 0.000 | [-0.001, 0.002] |
| FSRS-6 (default) - Constant (per user, smoothed) | log_loss | -0.037 | [-0.059, -0.017] * |
| FSRS-6 (default) - Constant (per user, smoothed) | brier | -0.011 | [-0.017, -0.006] * |
| FSRS-6 (default) - Constant (per user, smoothed) | auc | 0.077 | [0.038, 0.125] * |
| FSRS-6 (default) - Constant (per user, smoothed) | ece | -0.011 | [-0.027, 0.003] |
| FSRS-6 (optimised) - Constant (per user, smoothed) | log_loss | -0.047 | [-0.068, -0.030] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | brier | -0.014 | [-0.020, -0.009] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | auc | 0.096 | [0.065, 0.139] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | ece | -0.004 | [-0.020, 0.003] |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | log_loss | 0.194 | [0.135, 0.273] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | brier | 0.026 | [0.016, 0.039] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | auc | -0.187 | [-0.249, -0.113] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | ece | 0.090 | [0.058, 0.120] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | log_loss | -0.053 | [-0.074, -0.036] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | brier | -0.016 | [-0.021, -0.011] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | auc | 0.106 | [0.077, 0.147] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | ece | -0.006 | [-0.020, 0.001] |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | log_loss | -0.070 | [-0.096, -0.048] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | brier | -0.020 | [-0.027, -0.014] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | auc | 0.132 | [0.096, 0.178] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | ece | -0.009 | [-0.027, -0.000] * |

* CI excludes 0.

## Per-user wins on log loss

| Comparison | Users | Users with lower log loss | Share |
|---|---|---|---|
| Constant (global) vs FSRS-6 (optimised) | 100 | 14 | 0.140 |
| Constant (per user) vs FSRS-6 (optimised) | 100 | 26 | 0.260 |
| Constant (per user, smoothed) vs FSRS-6 (optimised) | 100 | 26 | 0.260 |
| FSRS-6 (default) vs FSRS-6 (optimised) | 100 | 20 | 0.200 |
| HLR (Settles & Meeder) vs FSRS-6 (optimised) | 100 | 8 | 0.080 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs FSRS-6 (optimised) | 100 | 70 | 0.700 |
| GBDT (LightGBM on history features) vs FSRS-6 (optimised) | 100 | 75 | 0.750 |
| Constant (global) vs Constant (per user, smoothed) | 100 | 27 | 0.270 |
| Constant (per user) vs Constant (per user, smoothed) | 100 | 43 | 0.430 |
| FSRS-6 (default) vs Constant (per user, smoothed) | 100 | 66 | 0.660 |
| FSRS-6 (optimised) vs Constant (per user, smoothed) | 100 | 74 | 0.740 |
| HLR (Settles & Meeder) vs Constant (per user, smoothed) | 100 | 9 | 0.090 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs Constant (per user, smoothed) | 100 | 82 | 0.820 |
| GBDT (LightGBM on history features) vs Constant (per user, smoothed) | 100 | 90 | 0.900 |

Share = users with lower log loss for the model / users with a finite log loss for both.

## Figures

![Reliability](reliability.png)
