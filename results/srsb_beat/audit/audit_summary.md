# Data-noise audit, users 1-1000 (1000 users)

## Prevalence (share of users / rows)

- exact duplicate rows: row-weighted 0.0001; users with >5%: 0
- card reset to new after reviews: row-weighted 0.0000; users with >5%: 0
- duration 0: row-weighted 0.0006; users with >5%: 0
- duration under 1 s: row-weighted 0.0280; users with >5%: 91
- duration exactly 60 s (cap): row-weighted 0.0391; users with >5%: 426
- duration 60 s or more: row-weighted 0.0473; users with >5%: 486
- elapsed_days disagrees with day_offset by >1: row-weighted 0.0000; users with >5%: 0
- elapsed_seconds disagrees with elapsed_days by >1.5 d: row-weighted 0.0000; users with >5%: 0
- same-day repeat reviews: row-weighted 0.2815; users with >5%: 976
- first reviews: row-weighted 0.1325; users with >5%: 957
- users with Again rate < 2% on scored reviews: 63
- users with Again rate > 40%: 49
- users with Hard share > 30%: 216
- users with a break > 180 days: 527

## Where the gap (ours - RWKV-Instant, weighted log loss = +0.0171) sits

Users split into quintiles of each indicator; size-weighted gap per quintile (Q1 low ... Q5 high), and Q5's share of the total gap.

| Indicator | Q1 | Q2 | Q3 | Q4 | Q5 | Q5 share of gap |
|---|---|---|---|---|---|---|
| again_rate | +0.0081 | +0.0137 | +0.0196 | +0.0203 | +0.0290 | 25% |
| hard_share | +0.0167 | +0.0155 | +0.0177 | +0.0202 | +0.0164 | 23% |
| easy_share | +0.0162 | +0.0167 | +0.0164 | +0.0197 | +0.0174 | 13% |
| frac_same_day | +0.0111 | +0.0151 | +0.0173 | +0.0224 | +0.0307 | 18% |
| frac_reset | +0.0189 | +0.0135 | +0.0189 | +0.0170 | +0.0168 | 17% |
| frac_dup | +0.0151 | +0.0161 | +0.0161 | +0.0167 | +0.0207 | 27% |
| dur_fast | +0.0149 | +0.0178 | +0.0133 | +0.0196 | +0.0187 | 30% |
| scored_dur_fast | +0.0163 | +0.0161 | +0.0157 | +0.0170 | +0.0189 | 33% |
| dur_ge60 | +0.0169 | +0.0156 | +0.0182 | +0.0188 | +0.0176 | 9% |
| el_mismatch | +0.0189 | +0.0135 | +0.0189 | +0.0170 | +0.0168 | 17% |
| sec_mismatch | +0.0189 | +0.0135 | +0.0189 | +0.0170 | +0.0168 | 17% |
| max_break_days | +0.0153 | +0.0168 | +0.0181 | +0.0154 | +0.0200 | 29% |
| mean_reviews_per_day | +0.0145 | +0.0157 | +0.0176 | +0.0179 | +0.0173 | 47% |
| n_scored | +0.0214 | +0.0191 | +0.0173 | +0.0184 | +0.0166 | 67% |
| frac_first | +0.0196 | +0.0145 | +0.0144 | +0.0175 | +0.0169 | 5% |
| dur_median_s | +0.0187 | +0.0161 | +0.0152 | +0.0194 | +0.0156 | 7% |

Spearman correlation of per-user gap with indicators:
- again_rate: +0.694
- frac_same_day: +0.523
- frac_reset: +nan
- dur_fast: +0.094
- el_mismatch: +nan
- sec_mismatch: +nan
- hard_share: +0.129

Gap concentration: top 10 users carry 17%, top 50 carry 41%, top 100 carry 56% of the total gap; users where we beat RWKV: 10
