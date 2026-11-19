# Second test set (users 1001-2000), frozen final model, Kaggle notebook3f6f101d42 v9 (332.5 min)

| Model | LogLoss unweighted | LogLoss weighted | AUC unweighted | AUC weighted |
|---|---|---|---|---|
| GBDT + online (ours, final) | 0.29899 | 0.29615 | 0.80101 | 0.79208 |
| GBDT (stage 1) | 0.30224 | 0.30134 | 0.79981 | 0.78757 |
| RWKV-Instant | 0.28150 | 0.28018 | 0.82880 | 0.82137 |
| RWKV-Curve | 0.32065 | 0.30828 | 0.76737 | 0.77237 |
| FSRS-6 | 0.34689 | 0.33238 | - | - |

Paired size-weighted 99% user bootstrap (1000 resamples, 1000 users), ours minus other (weighted log loss):
- vs GBDT stage 1: -0.0052 [-0.0070, -0.0036]
- vs RWKV-Instant: +0.0160 [+0.0143, +0.0177]
- vs RWKV-Curve: -0.0121 [-0.0175, -0.0078]
- vs FSRS-6: -0.0362 [-0.0432, -0.0307]

Test set 1 (users 1-1000) for comparison: 0.2999 weighted; -0.0052 / +0.0171 / -0.0143 / -0.0384.
