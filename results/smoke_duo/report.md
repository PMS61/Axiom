# Results: smoke_duo (Duolingo dataset)

## Data

- Dataset: Duolingo learning traces (Settles & Meeder 2016), min_user_rows=50
- Users: 5, cards: 556, events: 1321 (750 train, 571 test)
- Scored events: 116, recall rate 0.966
- FSRS-6 optimised fallback users (defaults kept): 5
- Users with zero train rows: 2
- Git commit: ea51d426a5868824b78a38347732ada9bd8d562b (dirty: True)
- Config: n_users=5, max_cards=300, seed=0, iters=60, burn=30

Per-model timings (seconds):

| Model | Fit | Predict |
|---|---|---|
| FSRS-6 (default) | 0.001 | 0.520 |
| FSRS-6 (optimised) | 0.005 | 0.499 |
| HLR (Settles & Meeder) | 0.255 | 0.005 |
| Ours (dynamic, learned λ) | 5.154 | 0.038 |
| Ours (GPU port) | 0.694 | 0.064 |
| LagLogit + dt (baseline) | 0.058 | 0.029 |

## Overall

| Model | n | Recall | Log loss | Brier | AUC | ECE | RMSE (bins) | Mean bias |
|---|---|---|---|---|---|---|---|---|
| FSRS-6 (default) | 116 | 0.966 | 0.207 | 0.041 | 0.507 | 0.065 | 0.106 | -0.060 |
| FSRS-6 (optimised) | 116 | 0.966 | 0.207 | 0.041 | 0.507 | 0.065 | 0.106 | -0.060 |
| HLR (Settles & Meeder) | 116 | 0.966 | **0.175** | **0.034** | **0.540** | 0.024 | **0.024** | 0.024 |
| Ours (dynamic, learned λ) | 116 | 0.966 | 0.185 | 0.040 | 0.393 | 0.054 | 0.083 | -0.054 |
| Ours (GPU port) | 116 | 0.966 | 0.219 | 0.047 | 0.277 | 0.085 | 0.118 | -0.085 |
| LagLogit + dt (baseline) | 116 | 0.966 | 0.220 | 0.037 | 0.390 | **0.014** | 0.068 | **-0.014** |

Best value per column in bold. Mean bias is closest to zero.

## Gap bins (days since the card's previous review)

### 1d (n = 53)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| FSRS-6 (default) | 0.962 | **0.169** | **0.032** | 0.539 | **0.035** | **-0.006** |
| FSRS-6 (optimised) | 0.962 | **0.169** | **0.032** | 0.539 | **0.035** | **-0.006** |
| HLR (Settles & Meeder) | 0.962 | 0.204 | 0.037 | **0.824** | 0.035 | 0.035 |
| Ours (dynamic, learned λ) | 0.962 | 0.201 | 0.043 | 0.147 | 0.048 | -0.048 |
| Ours (GPU port) | 0.962 | 0.264 | 0.058 | 0.186 | 0.146 | -0.104 |
| LagLogit + dt (baseline) | 0.962 | 0.278 | 0.039 | 0.333 | 0.036 | 0.018 |

### 2-3d (n = 41)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| FSRS-6 (default) | 0.976 | 0.222 | 0.041 | 0.000 | 0.084 | -0.084 |
| FSRS-6 (optimised) | 0.976 | 0.222 | 0.041 | 0.000 | 0.084 | -0.084 |
| HLR (Settles & Meeder) | 0.976 | **0.130** | **0.024** | 0.062 | **0.013** | **0.013** |
| Ours (dynamic, learned λ) | 0.976 | 0.159 | 0.034 | 0.575 | 0.064 | -0.064 |
| Ours (GPU port) | 0.976 | 0.149 | 0.029 | **0.800** | 0.073 | -0.073 |
| LagLogit + dt (baseline) | 0.976 | 0.161 | 0.032 | 0.075 | 0.047 | -0.047 |

### 4-14d (n = 22)

| Model | Recall | Log loss | Brier | AUC | ECE | Mean bias |
|---|---|---|---|---|---|---|
| FSRS-6 (default) | 0.955 | 0.273 | 0.064 | 0.524 | 0.142 | -0.142 |
| FSRS-6 (optimised) | 0.955 | 0.273 | 0.064 | 0.524 | 0.142 | -0.142 |
| HLR (Settles & Meeder) | 0.955 | **0.188** | **0.044** | 0.643 | **0.016** | **0.016** |
| Ours (dynamic, learned λ) | 0.955 | 0.194 | 0.045 | **0.810** | 0.053 | -0.053 |
| Ours (GPU port) | 0.955 | 0.238 | 0.053 | 0.048 | 0.062 | -0.062 |
| LagLogit + dt (baseline) | 0.955 | 0.192 | 0.044 | 0.643 | 0.031 | -0.031 |

### 15-60d

No scored events in this bin.

### 61d+

No scored events in this bin.

![Log loss by gap bin](gapbins_logloss.png)

## Paired differences (model minus reference), 95% user-cluster bootstrap

Bootstrap: 1000 user-cluster resamples with replacement, seed 0, 95% percentile CI, diff = model minus reference.

| Comparison | Metric | Diff | 95% CI |
|---|---|---|---|
| FSRS-6 (default) - FSRS-6 (optimised) | log_loss | 0.000 | [0.000, 0.000] |
| FSRS-6 (default) - FSRS-6 (optimised) | brier | 0.000 | [0.000, 0.000] |
| FSRS-6 (default) - FSRS-6 (optimised) | auc | 0.000 | [0.000, 0.000] |
| FSRS-6 (default) - FSRS-6 (optimised) | ece | 0.000 | [0.000, 0.000] |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | log_loss | -0.032 | [-0.050, 0.017] |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | brier | -0.007 | [-0.009, -0.003] * |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | auc | 0.033 | [-0.267, 0.167] |
| HLR (Settles & Meeder) - FSRS-6 (optimised) | ece | -0.042 | [-0.076, -0.034] * |
| Ours (dynamic, learned λ) - FSRS-6 (optimised) | log_loss | -0.023 | [-0.048, 0.048] |
| Ours (dynamic, learned λ) - FSRS-6 (optimised) | brier | -0.001 | [-0.005, 0.009] |
| Ours (dynamic, learned λ) - FSRS-6 (optimised) | auc | -0.114 | [-0.600, 0.069] |
| Ours (dynamic, learned λ) - FSRS-6 (optimised) | ece | -0.011 | [-0.036, -0.007] * |
| Ours (GPU port) - FSRS-6 (optimised) | log_loss | 0.011 | [-0.018, 0.092] |
| Ours (GPU port) - FSRS-6 (optimised) | brier | 0.006 | [0.002, 0.017] * |
| Ours (GPU port) - FSRS-6 (optimised) | auc | -0.230 | [-0.800, -0.016] * |
| Ours (GPU port) - FSRS-6 (optimised) | ece | 0.020 | [0.019, 0.029] * |
| LagLogit + dt (baseline) - FSRS-6 (optimised) | log_loss | 0.013 | [-0.056, 0.202] |
| LagLogit + dt (baseline) - FSRS-6 (optimised) | brier | -0.004 | [-0.008, 0.007] |
| LagLogit + dt (baseline) - FSRS-6 (optimised) | auc | -0.117 | [-0.800, 0.108] |
| LagLogit + dt (baseline) - FSRS-6 (optimised) | ece | -0.051 | [-0.052, -0.044] * |
| FSRS-6 (default) - Ours (dynamic, learned λ) | log_loss | 0.023 | [-0.048, 0.048] |
| FSRS-6 (default) - Ours (dynamic, learned λ) | brier | 0.001 | [-0.009, 0.005] |
| FSRS-6 (default) - Ours (dynamic, learned λ) | auc | 0.114 | [-0.069, 0.600] |
| FSRS-6 (default) - Ours (dynamic, learned λ) | ece | 0.011 | [0.007, 0.036] * |
| FSRS-6 (optimised) - Ours (dynamic, learned λ) | log_loss | 0.023 | [-0.048, 0.048] |
| FSRS-6 (optimised) - Ours (dynamic, learned λ) | brier | 0.001 | [-0.009, 0.005] |
| FSRS-6 (optimised) - Ours (dynamic, learned λ) | auc | 0.114 | [-0.069, 0.600] |
| FSRS-6 (optimised) - Ours (dynamic, learned λ) | ece | 0.011 | [0.007, 0.036] * |
| HLR (Settles & Meeder) - Ours (dynamic, learned λ) | log_loss | -0.010 | [-0.031, -0.002] * |
| HLR (Settles & Meeder) - Ours (dynamic, learned λ) | brier | -0.006 | [-0.012, -0.004] * |
| HLR (Settles & Meeder) - Ours (dynamic, learned λ) | auc | 0.147 | [0.098, 0.333] * |
| HLR (Settles & Meeder) - Ours (dynamic, learned λ) | ece | -0.031 | [-0.040, -0.027] * |
| Ours (GPU port) - Ours (dynamic, learned λ) | log_loss | 0.034 | [0.030, 0.044] * |
| Ours (GPU port) - Ours (dynamic, learned λ) | brier | 0.007 | [0.006, 0.008] * |
| Ours (GPU port) - Ours (dynamic, learned λ) | auc | -0.116 | [-0.200, -0.085] * |
| Ours (GPU port) - Ours (dynamic, learned λ) | ece | 0.031 | [0.026, 0.065] * |
| LagLogit + dt (baseline) - Ours (dynamic, learned λ) | log_loss | 0.035 | [-0.008, 0.154] |
| LagLogit + dt (baseline) - Ours (dynamic, learned λ) | brier | -0.003 | [-0.003, -0.003] * |
| LagLogit + dt (baseline) - Ours (dynamic, learned λ) | auc | -0.003 | [-0.200, 0.039] |
| LagLogit + dt (baseline) - Ours (dynamic, learned λ) | ece | -0.040 | [-0.040, -0.016] * |

* CI excludes 0.

## Per-user wins on log loss

| Comparison | Users | Users with lower log loss | Share |
|---|---|---|---|
| FSRS-6 (default) vs FSRS-6 (optimised) | 2 | 0 | 0.000 |
| HLR (Settles & Meeder) vs FSRS-6 (optimised) | 2 | 1 | 0.500 |
| Ours (dynamic, learned λ) vs FSRS-6 (optimised) | 2 | 1 | 0.500 |
| Ours (GPU port) vs FSRS-6 (optimised) | 2 | 1 | 0.500 |
| LagLogit + dt (baseline) vs FSRS-6 (optimised) | 2 | 1 | 0.500 |
| FSRS-6 (default) vs Ours (dynamic, learned λ) | 2 | 1 | 0.500 |
| FSRS-6 (optimised) vs Ours (dynamic, learned λ) | 2 | 1 | 0.500 |
| HLR (Settles & Meeder) vs Ours (dynamic, learned λ) | 2 | 2 | 1.000 |
| Ours (GPU port) vs Ours (dynamic, learned λ) | 2 | 0 | 0.000 |
| LagLogit + dt (baseline) vs Ours (dynamic, learned λ) | 2 | 1 | 0.500 |

Share = users with lower log loss for the model / users with a finite log loss for both.

## MCMC diagnostics

R-hat here is split-R-hat computed on a single chain (no between-chain comparison). ESS is the effective sample size of the kept draws.

### Ours (dynamic, learned λ)

Kept draws: 8; lambda Metropolis-Hastings acceptance: mean after burn-in 0.407, mean over all sweeps 0.397. lambda acceptance: mean over all Gibbs sweeps (mh_acc_rate) and over sweeps after burn-in (mh_acc_rate_mean_postburn).

| Param | Mean | 95% interval | ESS | R-hat |
|---|---|---|---|---|
| lam | 0.104 | [0.055, 0.179] | 5 | 1.422 |
| sigma2 | 0.278 | [0.177, 0.394] | 3 | 2.076 |
| b0 | 3.269 | [2.976, 3.528] | 3 | 2.363 |
| g0 | -0.164 | [-1.661, 2.219] | 3 | 2.031 |
| tau2_alpha | 0.395 | [0.148, 0.960] | 8 | 1.133 |
| tau2_beta | 1.815 | [1.247, 2.191] | 5 | 1.164 |
| tau2_gamma | 1.079 | [0.404, 2.270] | 8 | 1.246 |

### Ours (GPU port)

Kept draws: 8; lambda Metropolis-Hastings acceptance: mean after burn-in 0.347, mean over all sweeps 0.433. lambda acceptance: mean over all Gibbs sweeps (mh_acc_rate) and over sweeps after burn-in (mh_acc_rate_mean_postburn).

| Param | Mean | 95% interval | ESS | R-hat |
|---|---|---|---|---|
| lam | 0.013 | [0.002, 0.033] | 8 | 0.944 |
| sigma2 | 0.279 | [0.202, 0.324] | 4 | 1.673 |
| b0 | 2.908 | [2.689, 3.288] | 3 | 2.010 |
| g0 | -0.056 | [-2.975, 4.670] | 6 | 1.119 |
| tau2_alpha | 0.407 | [0.232, 0.794] | 8 | 0.921 |
| tau2_beta | 1.017 | [0.582, 1.419] | 7 | 0.924 |
| tau2_gamma | 2.310 | [0.237, 9.102] | 8 | 0.891 |

## Figures

![Reliability](reliability.png)
