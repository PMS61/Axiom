# Results: paper_anki

## Data

- Users: 100, cards: 99074, events: 768658 (606364 train, 162294 test)
- Scored events: 95400, recall rate 0.831
- FSRS-6 optimised fallback users (defaults kept): n/a
- Users with zero train rows: 0
- Git commit: 16fe112a3976b16bbeb7e1800fad5ed46680a548 (dirty: True)
- Config: n_users=100, max_cards=1000, seed=0, iters=2000, burn=1000

Per-model timings (seconds):

| Model | Fit | Predict |
|---|---|---|
| FSRS-6 (default) | n/a | n/a |
| FSRS-6 (optimised) | n/a | n/a |
| HLR (Settles & Meeder) | n/a | n/a |
| Ours (dynamic, learned λ) | n/a | n/a |
| Ours (+κ) | n/a | n/a |
| Ours v2 (hierarchical Bayesian FSRS-style) | 25.675 | 3.098 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 23.668 | 3.192 |
| GBDT (LightGBM on history features) | 26.799 | 2.058 |

n/a: model reused from an interrupted earlier run via --resume; its timing was not recorded.

## Overall

| Model | n | Recall | Log loss | Brier | AUC | ECE | RMSE (bins) | Mean bias |
|---|---|---|---|---|---|---|---|---|
| Constant (global) | 95400 | 0.831 | 0.454 | 0.140 | 0.500 | 0.004 | 0.004 | 0.004 |
| Constant (per user) | 95400 | 0.831 | 0.431 | 0.135 | 0.669 | 0.031 | 0.051 | -0.003 |
| Constant (per user, smoothed) | 95400 | 0.831 | 0.431 | 0.135 | 0.669 | 0.031 | 0.050 | -0.003 |
| FSRS-6 (default) | 95400 | 0.831 | 0.396 | 0.121 | 0.745 | 0.012 | 0.017 | 0.011 |
| FSRS-6 (optimised) | 95400 | 0.831 | 0.379 | 0.117 | 0.777 | 0.009 | 0.014 | -0.002 |
| HLR (Settles & Meeder) | 95400 | 0.831 | 0.680 | 0.170 | 0.555 | 0.146 | 0.176 | 0.060 |
| Ours (dynamic, learned λ) | 95400 | 0.831 | 0.422 | 0.131 | 0.692 | 0.025 | 0.032 | 0.011 |
| Ours (+κ) | 95400 | 0.831 | 0.422 | 0.131 | 0.693 | 0.026 | 0.032 | 0.011 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 95400 | 0.831 | 0.379 | 0.117 | 0.778 | 0.013 | 0.020 | -0.009 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 95400 | 0.831 | 0.378 | 0.117 | 0.779 | 0.010 | 0.018 | -0.007 |
| GBDT (LightGBM on history features) | 95400 | 0.831 | **0.358** | **0.111** | **0.805** | **0.005** | **0.010** | **0.002** |

Best value per column in bold. Mean bias is closest to zero.

Constants are floors and are not eligible for bold.

## Gap bins (days since the card's previous review)

### 1d (n = 16983)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.825 | 0.465 | 0.145 | 0.500 | 0.010 | 0.010 |
| Constant (per user) | 0.825 | 0.434 | 0.138 | 0.683 | 0.027 | -0.011 |
| Constant (per user, smoothed) | 0.825 | 0.434 | 0.138 | 0.683 | 0.027 | -0.011 |
| FSRS-6 (default) | 0.825 | 0.409 | 0.126 | 0.748 | 0.020 | 0.017 |
| FSRS-6 (optimised) | 0.825 | 0.396 | 0.122 | 0.769 | 0.017 | 0.010 |
| HLR (Settles & Meeder) | 0.825 | 0.942 | 0.172 | 0.658 | 0.170 | 0.170 |
| Ours (dynamic, learned λ) | 0.825 | 0.423 | 0.133 | 0.708 | 0.024 | -0.006 |
| Ours (+κ) | 0.825 | 0.423 | 0.133 | 0.708 | 0.025 | -0.005 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 0.825 | 0.392 | 0.122 | 0.777 | 0.016 | **0.001** |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.825 | 0.390 | 0.122 | 0.780 | 0.019 | 0.002 |
| GBDT (LightGBM on history features) | 0.825 | **0.372** | **0.116** | **0.800** | **0.010** | -0.008 |

### 2-3d (n = 16080)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.835 | 0.449 | 0.138 | 0.500 | 0.000 | -0.000 |
| Constant (per user) | 0.835 | 0.434 | 0.136 | 0.654 | 0.034 | -0.033 |
| Constant (per user, smoothed) | 0.835 | 0.434 | 0.136 | 0.654 | 0.034 | -0.033 |
| FSRS-6 (default) | 0.835 | 0.402 | 0.124 | 0.730 | 0.021 | 0.016 |
| FSRS-6 (optimised) | 0.835 | 0.389 | 0.121 | 0.755 | 0.013 | **-0.006** |
| HLR (Settles & Meeder) | 0.835 | 0.734 | 0.160 | 0.637 | 0.153 | 0.153 |
| Ours (dynamic, learned λ) | 0.835 | 0.426 | 0.134 | 0.676 | 0.033 | -0.027 |
| Ours (+κ) | 0.835 | 0.426 | 0.134 | 0.677 | 0.035 | -0.027 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 0.835 | 0.388 | 0.121 | 0.759 | 0.014 | -0.013 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.835 | 0.387 | 0.121 | 0.758 | 0.014 | -0.011 |
| GBDT (LightGBM on history features) | 0.835 | **0.372** | **0.116** | **0.782** | **0.009** | -0.007 |

### 4-14d (n = 29204)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.849 | 0.424 | 0.128 | 0.500 | 0.015 | -0.015 |
| Constant (per user) | 0.849 | 0.413 | 0.127 | 0.649 | 0.039 | -0.037 |
| Constant (per user, smoothed) | 0.849 | 0.413 | 0.127 | 0.649 | 0.039 | -0.037 |
| FSRS-6 (default) | 0.849 | 0.369 | 0.110 | 0.737 | 0.017 | 0.006 |
| FSRS-6 (optimised) | 0.849 | 0.361 | 0.109 | 0.760 | 0.017 | -0.015 |
| HLR (Settles & Meeder) | 0.849 | 0.555 | 0.141 | 0.616 | 0.123 | 0.123 |
| Ours (dynamic, learned λ) | 0.849 | 0.398 | 0.121 | 0.680 | 0.020 | -0.020 |
| Ours (+κ) | 0.849 | 0.398 | 0.121 | 0.681 | 0.020 | -0.020 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 0.849 | 0.361 | 0.109 | 0.765 | 0.025 | -0.024 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.849 | 0.358 | 0.108 | 0.767 | 0.022 | -0.020 |
| GBDT (LightGBM on history features) | 0.849 | **0.344** | **0.104** | **0.789** | **0.007** | **-0.005** |

### 15-60d (n = 15626)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.832 | 0.453 | 0.140 | 0.500 | 0.003 | 0.003 |
| Constant (per user) | 0.832 | 0.430 | 0.133 | 0.671 | 0.049 | 0.017 |
| Constant (per user, smoothed) | 0.832 | 0.430 | 0.133 | 0.672 | 0.049 | 0.017 |
| FSRS-6 (default) | 0.832 | 0.401 | 0.121 | 0.725 | 0.026 | 0.021 |
| FSRS-6 (optimised) | 0.832 | 0.374 | 0.114 | 0.781 | 0.009 | 0.008 |
| HLR (Settles & Meeder) | 0.832 | 0.473 | 0.143 | 0.599 | 0.076 | 0.075 |
| Ours (dynamic, learned λ) | 0.832 | 0.419 | 0.130 | 0.703 | 0.040 | 0.036 |
| Ours (+κ) | 0.832 | 0.419 | 0.130 | 0.705 | 0.040 | 0.036 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 0.832 | 0.375 | 0.115 | 0.779 | 0.009 | **0.005** |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.832 | 0.375 | 0.115 | 0.779 | **0.008** | 0.008 |
| GBDT (LightGBM on history features) | 0.832 | **0.360** | **0.111** | **0.799** | 0.014 | 0.011 |

### 61d+ (n = 17507)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| Constant (global) | 0.802 | 0.501 | 0.160 | 0.500 | 0.032 | 0.032 |
| Constant (per user) | 0.802 | 0.456 | 0.145 | 0.738 | 0.068 | 0.068 |
| Constant (per user, smoothed) | 0.802 | 0.456 | 0.145 | 0.738 | 0.068 | 0.068 |
| FSRS-6 (default) | 0.802 | 0.418 | 0.130 | 0.771 | **0.011** | 0.002 |
| FSRS-6 (optimised) | 0.802 | 0.389 | 0.124 | 0.817 | 0.027 | 0.003 |
| HLR (Settles & Meeder) | 0.802 | 0.771 | 0.248 | 0.628 | 0.249 | -0.249 |
| Ours (dynamic, learned λ) | 0.802 | 0.460 | 0.145 | 0.763 | 0.090 | 0.090 |
| Ours (+κ) | 0.802 | 0.460 | 0.145 | 0.764 | 0.090 | 0.090 |
| Ours v2 (hierarchical Bayesian FSRS-style) | 0.802 | 0.392 | 0.124 | 0.812 | 0.027 | -0.004 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) | 0.802 | 0.393 | 0.124 | 0.810 | 0.022 | **-0.002** |
| GBDT (LightGBM on history features) | 0.802 | **0.355** | **0.112** | **0.851** | 0.022 | 0.022 |

![Log loss by gap bin](gapbins_logloss.png)

## Paired differences (model minus reference), 95% user-cluster bootstrap

Bootstrap: 1000 user-cluster resamples with replacement, seed 0, 95% percentile CI, diff = model minus reference.

| Comparison | Metric | Diff | 95% CI |
|---|---|---|---|
| Constant (global) - FSRS-6 (optimised) | log_loss | 0.075 | [0.059, 0.095] * |
| Constant (global) - FSRS-6 (optimised) | brier | 0.024 | [0.018, 0.032] * |
| Constant (global) - FSRS-6 (optimised) | auc | -0.277 | [-0.305, -0.250] * |
| Constant (global) - FSRS-6 (optimised) | ece | -0.006 | [-0.015, 0.022] |
| Constant (per user) - FSRS-6 (optimised) | log_loss | 0.051 | [0.039, 0.067] * |
| Constant (per user) - FSRS-6 (optimised) | brier | 0.018 | [0.013, 0.024] * |
| Constant (per user) - FSRS-6 (optimised) | auc | -0.108 | [-0.141, -0.082] * |
| Constant (per user) - FSRS-6 (optimised) | ece | 0.022 | [0.005, 0.038] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | log_loss | 0.051 | [0.039, 0.067] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | brier | 0.018 | [0.013, 0.024] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | auc | -0.107 | [-0.141, -0.082] * |
| Constant (per user, smoothed) - FSRS-6 (optimised) | ece | 0.022 | [0.005, 0.038] * |
| FSRS-6 (default) - FSRS-6 (optimised) | log_loss | 0.017 | [0.008, 0.025] * |
| FSRS-6 (default) - FSRS-6 (optimised) | brier | 0.004 | [0.002, 0.006] * |
| FSRS-6 (default) - FSRS-6 (optimised) | auc | -0.032 | [-0.047, -0.016] * |
| FSRS-6 (default) - FSRS-6 (optimised) | ece | 0.003 | [-0.010, 0.019] |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | log_loss | 0.301 | [0.246, 0.361] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | brier | 0.053 | [0.040, 0.067] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | auc | -0.221 | [-0.277, -0.173] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | ece | 0.137 | [0.113, 0.156] * |
| Ours (dynamic, learned λ) - FSRS-6 (optimised) | log_loss | 0.043 | [0.033, 0.055] * |
| Ours (dynamic, learned λ) - FSRS-6 (optimised) | brier | 0.014 | [0.011, 0.019] * |
| Ours (dynamic, learned λ) - FSRS-6 (optimised) | auc | -0.084 | [-0.110, -0.064] * |
| Ours (dynamic, learned λ) - FSRS-6 (optimised) | ece | 0.016 | [0.001, 0.027] * |
| Ours (+κ) - FSRS-6 (optimised) | log_loss | 0.043 | [0.033, 0.055] * |
| Ours (+κ) - FSRS-6 (optimised) | brier | 0.014 | [0.011, 0.019] * |
| Ours (+κ) - FSRS-6 (optimised) | auc | -0.084 | [-0.108, -0.064] * |
| Ours (+κ) - FSRS-6 (optimised) | ece | 0.016 | [0.002, 0.027] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - FSRS-6 (optimised) | log_loss | -0.000 | [-0.003, 0.003] |
| Ours v2 (hierarchical Bayesian FSRS-style) - FSRS-6 (optimised) | brier | 0.000 | [-0.001, 0.001] |
| Ours v2 (hierarchical Bayesian FSRS-style) - FSRS-6 (optimised) | auc | 0.002 | [-0.003, 0.007] |
| Ours v2 (hierarchical Bayesian FSRS-style) - FSRS-6 (optimised) | ece | 0.004 | [-0.004, 0.008] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | log_loss | -0.001 | [-0.004, 0.002] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | brier | -0.000 | [-0.001, 0.001] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | auc | 0.002 | [-0.002, 0.007] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - FSRS-6 (optimised) | ece | 0.001 | [-0.004, 0.005] |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | log_loss | -0.021 | [-0.028, -0.014] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | brier | -0.006 | [-0.008, -0.004] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | auc | 0.028 | [0.019, 0.040] * |
| GBDT (LightGBM on history features) - FSRS-6 (optimised) | ece | -0.004 | [-0.013, 0.001] |
| Constant (global) - Ours (dynamic, learned λ) | log_loss | 0.032 | [0.016, 0.050] * |
| Constant (global) - Ours (dynamic, learned λ) | brier | 0.009 | [0.005, 0.014] * |
| Constant (global) - Ours (dynamic, learned λ) | auc | -0.192 | [-0.232, -0.153] * |
| Constant (global) - Ours (dynamic, learned λ) | ece | -0.022 | [-0.031, 0.007] |
| Constant (per user) - Ours (dynamic, learned λ) | log_loss | 0.009 | [0.004, 0.014] * |
| Constant (per user) - Ours (dynamic, learned λ) | brier | 0.003 | [0.002, 0.005] * |
| Constant (per user) - Ours (dynamic, learned λ) | auc | -0.023 | [-0.036, -0.013] * |
| Constant (per user) - Ours (dynamic, learned λ) | ece | 0.006 | [-0.006, 0.017] |
| Constant (per user, smoothed) - Ours (dynamic, learned λ) | log_loss | 0.009 | [0.004, 0.014] * |
| Constant (per user, smoothed) - Ours (dynamic, learned λ) | brier | 0.003 | [0.002, 0.005] * |
| Constant (per user, smoothed) - Ours (dynamic, learned λ) | auc | -0.023 | [-0.036, -0.013] * |
| Constant (per user, smoothed) - Ours (dynamic, learned λ) | ece | 0.006 | [-0.006, 0.017] |
| FSRS-6 (default) - Ours (dynamic, learned λ) | log_loss | -0.026 | [-0.042, -0.013] * |
| FSRS-6 (default) - Ours (dynamic, learned λ) | brier | -0.011 | [-0.015, -0.007] * |
| FSRS-6 (default) - Ours (dynamic, learned λ) | auc | 0.053 | [0.023, 0.087] * |
| FSRS-6 (default) - Ours (dynamic, learned λ) | ece | -0.013 | [-0.025, 0.002] |
| FSRS-6 (optimised) - Ours (dynamic, learned λ) | log_loss | -0.043 | [-0.055, -0.033] * |
| FSRS-6 (optimised) - Ours (dynamic, learned λ) | brier | -0.014 | [-0.019, -0.011] * |
| FSRS-6 (optimised) - Ours (dynamic, learned λ) | auc | 0.084 | [0.064, 0.110] * |
| FSRS-6 (optimised) - Ours (dynamic, learned λ) | ece | -0.016 | [-0.027, -0.001] * |
| HLR (Settles & Meeder) - Ours (dynamic, learned λ) | log_loss | 0.258 | [0.204, 0.314] * |
| HLR (Settles & Meeder) - Ours (dynamic, learned λ) | brier | 0.038 | [0.026, 0.052] * |
| HLR (Settles & Meeder) - Ours (dynamic, learned λ) | auc | -0.137 | [-0.203, -0.075] * |
| HLR (Settles & Meeder) - Ours (dynamic, learned λ) | ece | 0.121 | [0.098, 0.142] * |
| Ours (+κ) - Ours (dynamic, learned λ) | log_loss | -0.000 | [-0.001, 0.000] |
| Ours (+κ) - Ours (dynamic, learned λ) | brier | -0.000 | [-0.000, 0.000] |
| Ours (+κ) - Ours (dynamic, learned λ) | auc | 0.001 | [-0.000, 0.002] |
| Ours (+κ) - Ours (dynamic, learned λ) | ece | 0.000 | [-0.001, 0.001] |
| Ours v2 (hierarchical Bayesian FSRS-style) - Ours (dynamic, learned λ) | log_loss | -0.043 | [-0.055, -0.034] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Ours (dynamic, learned λ) | brier | -0.014 | [-0.019, -0.011] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Ours (dynamic, learned λ) | auc | 0.086 | [0.068, 0.110] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Ours (dynamic, learned λ) | ece | -0.012 | [-0.028, 0.002] |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Ours (dynamic, learned λ) | log_loss | -0.044 | [-0.056, -0.035] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Ours (dynamic, learned λ) | brier | -0.015 | [-0.019, -0.011] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Ours (dynamic, learned λ) | auc | 0.087 | [0.068, 0.111] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Ours (dynamic, learned λ) | ece | -0.015 | [-0.029, 0.000] |
| GBDT (LightGBM on history features) - Ours (dynamic, learned λ) | log_loss | -0.064 | [-0.078, -0.052] * |
| GBDT (LightGBM on history features) - Ours (dynamic, learned λ) | brier | -0.020 | [-0.026, -0.016] * |
| GBDT (LightGBM on history features) - Ours (dynamic, learned λ) | auc | 0.113 | [0.090, 0.143] * |
| GBDT (LightGBM on history features) - Ours (dynamic, learned λ) | ece | -0.020 | [-0.033, -0.009] * |
| Constant (global) - Constant (per user, smoothed) | log_loss | 0.024 | [0.007, 0.042] * |
| Constant (global) - Constant (per user, smoothed) | brier | 0.006 | [0.001, 0.011] * |
| Constant (global) - Constant (per user, smoothed) | auc | -0.169 | [-0.211, -0.125] * |
| Constant (global) - Constant (per user, smoothed) | ece | -0.027 | [-0.040, 0.001] |
| Constant (per user) - Constant (per user, smoothed) | log_loss | 0.000 | [0.000, 0.000] * |
| Constant (per user) - Constant (per user, smoothed) | brier | 0.000 | [-0.000, 0.000] |
| Constant (per user) - Constant (per user, smoothed) | auc | -0.000 | [-0.001, 0.000] |
| Constant (per user) - Constant (per user, smoothed) | ece | 0.000 | [0.000, 0.000] * |
| FSRS-6 (default) - Constant (per user, smoothed) | log_loss | -0.035 | [-0.054, -0.019] * |
| FSRS-6 (default) - Constant (per user, smoothed) | brier | -0.014 | [-0.020, -0.009] * |
| FSRS-6 (default) - Constant (per user, smoothed) | auc | 0.076 | [0.040, 0.118] * |
| FSRS-6 (default) - Constant (per user, smoothed) | ece | -0.019 | [-0.034, -0.003] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | log_loss | -0.051 | [-0.067, -0.039] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | brier | -0.018 | [-0.024, -0.013] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | auc | 0.107 | [0.082, 0.141] * |
| FSRS-6 (optimised) - Constant (per user, smoothed) | ece | -0.022 | [-0.038, -0.005] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | log_loss | 0.250 | [0.194, 0.304] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | brier | 0.035 | [0.022, 0.049] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | auc | -0.114 | [-0.182, -0.049] * |
| HLR (Settles & Meeder) - Constant (per user, smoothed) | ece | 0.116 | [0.090, 0.136] * |
| Ours (dynamic, learned λ) - Constant (per user, smoothed) | log_loss | -0.009 | [-0.014, -0.004] * |
| Ours (dynamic, learned λ) - Constant (per user, smoothed) | brier | -0.003 | [-0.005, -0.002] * |
| Ours (dynamic, learned λ) - Constant (per user, smoothed) | auc | 0.023 | [0.013, 0.036] * |
| Ours (dynamic, learned λ) - Constant (per user, smoothed) | ece | -0.006 | [-0.017, 0.006] |
| Ours (+κ) - Constant (per user, smoothed) | log_loss | -0.009 | [-0.014, -0.004] * |
| Ours (+κ) - Constant (per user, smoothed) | brier | -0.003 | [-0.005, -0.002] * |
| Ours (+κ) - Constant (per user, smoothed) | auc | 0.024 | [0.014, 0.037] * |
| Ours (+κ) - Constant (per user, smoothed) | ece | -0.005 | [-0.017, 0.006] |
| Ours v2 (hierarchical Bayesian FSRS-style) - Constant (per user, smoothed) | log_loss | -0.052 | [-0.066, -0.040] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Constant (per user, smoothed) | brier | -0.018 | [-0.023, -0.013] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Constant (per user, smoothed) | auc | 0.109 | [0.086, 0.140] * |
| Ours v2 (hierarchical Bayesian FSRS-style) - Constant (per user, smoothed) | ece | -0.018 | [-0.036, -0.002] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | log_loss | -0.053 | [-0.067, -0.041] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | brier | -0.018 | [-0.024, -0.013] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | auc | 0.110 | [0.086, 0.141] * |
| Ours v3 (v2 + user-scale penalty, lag, card effect) - Constant (per user, smoothed) | ece | -0.021 | [-0.038, -0.004] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | log_loss | -0.072 | [-0.089, -0.058] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | brier | -0.024 | [-0.030, -0.018] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | auc | 0.136 | [0.107, 0.173] * |
| GBDT (LightGBM on history features) - Constant (per user, smoothed) | ece | -0.026 | [-0.042, -0.011] * |

* CI excludes 0.

## Per-user wins on log loss

| Comparison | Users | Users with lower log loss | Share |
|---|---|---|---|
| Constant (global) vs FSRS-6 (optimised) | 100 | 11 | 0.110 |
| Constant (per user) vs FSRS-6 (optimised) | 100 | 23 | 0.230 |
| Constant (per user, smoothed) vs FSRS-6 (optimised) | 100 | 23 | 0.230 |
| FSRS-6 (default) vs FSRS-6 (optimised) | 100 | 28 | 0.280 |
| HLR (Settles & Meeder) vs FSRS-6 (optimised) | 100 | 7 | 0.070 |
| Ours (dynamic, learned λ) vs FSRS-6 (optimised) | 100 | 22 | 0.220 |
| Ours (+κ) vs FSRS-6 (optimised) | 100 | 25 | 0.250 |
| Ours v2 (hierarchical Bayesian FSRS-style) vs FSRS-6 (optimised) | 100 | 56 | 0.560 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs FSRS-6 (optimised) | 100 | 58 | 0.580 |
| GBDT (LightGBM on history features) vs FSRS-6 (optimised) | 100 | 82 | 0.820 |
| Constant (global) vs Ours (dynamic, learned λ) | 100 | 32 | 0.320 |
| Constant (per user) vs Ours (dynamic, learned λ) | 100 | 46 | 0.460 |
| Constant (per user, smoothed) vs Ours (dynamic, learned λ) | 100 | 45 | 0.450 |
| FSRS-6 (default) vs Ours (dynamic, learned λ) | 100 | 68 | 0.680 |
| FSRS-6 (optimised) vs Ours (dynamic, learned λ) | 100 | 78 | 0.780 |
| HLR (Settles & Meeder) vs Ours (dynamic, learned λ) | 100 | 14 | 0.140 |
| Ours (+κ) vs Ours (dynamic, learned λ) | 100 | 52 | 0.520 |
| Ours v2 (hierarchical Bayesian FSRS-style) vs Ours (dynamic, learned λ) | 100 | 82 | 0.820 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs Ours (dynamic, learned λ) | 100 | 81 | 0.810 |
| GBDT (LightGBM on history features) vs Ours (dynamic, learned λ) | 100 | 94 | 0.940 |
| Constant (global) vs Constant (per user, smoothed) | 100 | 36 | 0.360 |
| Constant (per user) vs Constant (per user, smoothed) | 100 | 41 | 0.410 |
| FSRS-6 (default) vs Constant (per user, smoothed) | 100 | 71 | 0.710 |
| FSRS-6 (optimised) vs Constant (per user, smoothed) | 100 | 77 | 0.770 |
| HLR (Settles & Meeder) vs Constant (per user, smoothed) | 100 | 15 | 0.150 |
| Ours (dynamic, learned λ) vs Constant (per user, smoothed) | 100 | 55 | 0.550 |
| Ours (+κ) vs Constant (per user, smoothed) | 100 | 55 | 0.550 |
| Ours v2 (hierarchical Bayesian FSRS-style) vs Constant (per user, smoothed) | 100 | 82 | 0.820 |
| Ours v3 (v2 + user-scale penalty, lag, card effect) vs Constant (per user, smoothed) | 100 | 80 | 0.800 |
| GBDT (LightGBM on history features) vs Constant (per user, smoothed) | 100 | 95 | 0.950 |

Share = users with lower log loss for the model / users with a finite log loss for both.

## Figures

![Reliability](reliability.png)
