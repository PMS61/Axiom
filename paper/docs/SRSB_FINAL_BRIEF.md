# Brief: final srs-benchmark results for the paper and the black book (2026-11-22)

The user has stopped the "beat RWKV-Instant" work. Its results now go into the paper (`paper/`) and the black
book (`blackbook/`). This brief is the ONLY source of new claims. Every number below is copied from the result
file named next to it; check it there, and never round differently from what is written here.
If a value sits exactly on a rounding edge (e.g. 0.30485, -0.00555), the value that `paper_export.py` writes into
`paper/FACTS.md` wins; the text must then match FACTS.md, not this brief.

Repo: `/home/amal/fyp/Axiom`, Python `.venv/bin/python`. Lower log loss is better. "Weighted" means each user
is weighted by their number of test rows; "unweighted" is the per-user mean (the benchmark README's number).

## 1. What already exists (keep it)

The paper's section "Comparison on the srs-benchmark" reports the paper's own GBDT design (15 leaves, lr 0.02,
the paper's feature groups) run under the benchmark protocol (`results/srsb_1000`, FACTS section `srsb`,
Table `tab:srsb`). KEEP it unchanged, except for the last two sentences (see 3.3). It is the "paper GBDT" below.

## 2. New result A: the pre-registered benchmark model on the test users (one look)

Source: `results/srsb_beat/final/online_test1000.jsonl.comparison.json` (keys `table`, `bootstrap`, `n_users`,
`n_rows`, `setting`), model files `results/srsb_beat/final/gbdt_test1000.jsonl.model.txt` and
`results/srsb_beat/final/gbdt_test1000.jsonl.run_info.json`, ids `results/srsb_beat/final/train_ids.txt`
(300 ids) and `test_ids.txt` (1000 ids).

What the model is (a "benchmark-tuned GBDT"; describe it in 2-3 sentences):
- LightGBM, 63 leaves, learning rate 0.05, 78 past-only features (run_info `fingerprint.features`). Beyond the
  paper GBDT's groups it adds: exact elapsed seconds, today's activity, answer durations, rating counts, review
  state, sibling-card / deck / preset statistics and user/card recall memories (EWMAs of earlier outcomes).
- Trained on 300 other users (ids 2001-2300; 10,387,133 fit rows, run_info `fit_rows`); 1047 trees
  (count of `Tree=` lines in the model file).
- Plus a per-user online logistic layer: 6 weights per user (bias, the GBDT logit and 4 features), one SGD step
  after each review, learning rate 0.003 chosen on validation users 8001-8050 (`setting` = ["B", 0.003];
  selection in `results/srsb_beat/online_adapt_side.jsonl.report.json`). It only uses each user's earlier reviews.
- Settings were frozen and the test was pre-registered before it ran; the test users 1-1000 were scored once.

Test numbers (1,000 users, 32,668,830 test reviews):

| Model | LogLoss weighted | LogLoss unweighted | AUC weighted | AUC unweighted |
|---|---|---|---|---|
| RWKV-Instant | 0.2828 | 0.2860 | 0.8265 | 0.8319 |
| Benchmark-tuned GBDT + online layer (ours) | 0.2999 | 0.3049 | 0.7946 | 0.8013 |
| Benchmark-tuned GBDT alone (ours) | 0.3051 | 0.3088 | 0.7900 | 0.7996 |
| RWKV-Curve | 0.3143 | 0.3302 | 0.7712 | 0.7665 |
| FSRS-6 | 0.3383 | 0.3580 | -- | -- |

(Values are the file's numbers rounded to 4 decimals: e.g. weighted 0.29991 -> 0.2999, 0.30511 -> 0.3051,
auc_weighted 0.79464 -> 0.7946. The published models' values equal those already in FACTS `srsb`.)

Paired differences, weighted log loss, final (GBDT + online) minus model, 99% user bootstrap (1000 resamples):
- minus GBDT alone: -0.0052 [-0.0067, -0.0042]
- minus RWKV-Instant: +0.0171 [+0.0154, +0.0191]
- minus RWKV-Curve: -0.0143 [-0.0195, -0.0101]
- minus FSRS-6: -0.0384 [-0.0442, -0.0333]

Reading: of the published models in Table `tab:srsb`, only RWKV-Instant has a lower log loss than our final
model (weighted 0.2999 vs RWKV-Curve 0.3143, GRU 0.3271, LSTM 0.3271, FSRS-6 0.3383; all from FACTS `srsb`).
So it is second among them. RWKV-Instant is a 2.76M-parameter sequence model (state this only if it is in
`paper/references.bib` notes or the benchmark docs `paper/docs/SRS_BENCHMARK.md`; otherwise omit the count).

## 3. New result B: where the remaining gap lies (validation users only, NOT test)

All of this is on validation users 8001-8100. None of it was run on the test users. Say so in the text.

### 3.1 RWKV-Instant input ablations
Source: `results/srsb_rwkv/ablations.json` (table also in `ablations.md`). Frozen published RWKV-Instant
checkpoint (trained on users 101-4999, so it never saw these users), run with one input group neutralised at a
time, on 34 validation users (`results/srsb_rwkv/ablation_users.txt`). Weighted log loss of the ablated run minus
the normal run (normal run 0.2189), 99% paired user bootstrap:
- note/deck/preset ids replaced by the card id ("sibling structure"): +0.0150 [+0.0088, +0.0248]
- elapsed-seconds encodings: +0.0084 [+0.0044, +0.0133]
- review state: +0.0056 [+0.0024, +0.0100]
- elapsed-days encodings: +0.0040 [+0.0018, +0.0070]
- Hard/Easy shown as Good: +0.0038 [+0.0013, +0.0073]
- answer duration: +0.0038 [+0.0018, +0.0064]
- workload: +0.0008 [+0.0004, +0.0013]
- day of week: +0.0000 (no effect)
Caveat (must be stated): the network never saw note = card in training, so the ids number is an upper bound on
the value of the sibling structure (part of it may be distribution shift).

### 3.2 Keyed recall statistics guided by the ablations
What they are (define once, 2-3 sentences): a keyed recall statistic for review t is an exponentially weighted
mean of the outcomes (recalled or not) of the same user's EARLIER reviews that share a key with review t, where
the key is a tuple of attributes known before the answer (e.g. previous rating x elapsed-days bucket x state).
Each one costs one stored number per key and O(1) work per review, like FSRS's state update, and is past-only
(leak tests in `fsrs_benchmark/tests/test_mega.py`). Generated sets (source code `fsrs_benchmark/srsb/mega.py`):
1,036 statistics from 14 card/session attributes (singles, pairs, triples); then 210 more from what the
ablations pointed to: note (sibling), preset, exact-seconds bucket, previous-duration bucket, sibling reviewed
today, and a within-day clock reconstructed from seconds ("sibling and clock" set). Columns were ranked by gain
in a screening fit; the top 200 were kept, plus the 210 sibling/clock columns (410 columns).

Results, GBDT (63 leaves) trained on 1,000 users (ids 2001-3000, 6M sampled rows), validation users 8001-8100,
weighted log loss. Source: `results/srsb_fx/kaggle_final_v18/final/final1000/summary.json`.
| Model | LogLoss weighted | minus base [99% CI] | users better than base |
|---|---|---|---|
| Base (the same 78 features as the benchmark-tuned GBDT, refit on these 1,000 users) | 0.3119 | -- | -- |
| + top-200 keyed statistics | 0.3064 | -0.0056 [-0.0083, -0.0038] | 89/100 |
| + sibling and clock statistics (410 columns) | 0.3045 | -0.0074 [-0.0102, -0.0054] | 93/100 |
| + online layer (lr 0.003, chosen on 8001-8050) | 0.3035 | -0.0084 [-0.0113, -0.0063] | 94/100 |
(minus-base diffs in the file: -0.00555 [-0.00832, -0.0038]; -0.00741 [-0.01015, -0.00536];
-0.0084 [-0.01134, -0.00625]. Round to 4 decimals as above. The sibling/clock set over top-200 alone:
-0.0019 [-0.0028, -0.0009], 80/100 users, key `top200_m2.minus_top200`.)

Same rows as RWKV-Instant. Source: `results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json`. RWKV-Instant's
per-review predictions were reproduced with the published checkpoint for 87 of the 100 validation users
(1,858,515 test reviews, identical rows and labels; the 13 largest users did not fit in memory). Weighted log
loss on those 87 users:
- RWKV-Instant 0.2334
- base 0.2504 (RWKV minus ours -0.0169 [-0.0219, -0.0125])
- + top-200 0.2437 (-0.0102 [-0.0129, -0.0081])
- + sibling and clock 0.2420 (-0.0086 [-0.0108, -0.0067])
- + online layer 0.2410 (-0.0075 [-0.0091, -0.0061]; RWKV-Instant better on 86 of 87 users)
So the keyed statistics plus the online layer close 55% of the gap (0.0169 -> 0.0075) but do not close it (keyed statistics alone: 0.0169 -> 0.0086).

Smaller facts (one sentence each, optional):
- All 1,238 columns at once (3M rows, 300 users; `results/srsb_fx/kaggle_mega3m_v14/mega3m/summary.json`):
  0.3074, keyed statistics add -0.0010 [-0.0015, -0.0006] over the other feature groups (key `all.minus_groups`,
  -0.001 [-0.00152, -0.00055]).
- A small model (15 leaves, at most 300 trees, top 50 columns; `results/srsb_fx/kaggle_final_v17/final/cheap/summary.json`):
  0.3102 vs its own base 0.3145 (-0.0043 [-0.0073, -0.0018]); with the online layer 0.3086.

### 3.3 Change to the existing srsb text
The paragraph's last sentences say RWKV-Instant "uses extra features that our GBDT does not have ... so this is
not a like-for-like comparison". Keep the point for the paper GBDT, then lead into the new subsection: the
benchmark-tuned model adds those features (durations, siblings, decks) and shrinks the gap but keeps behind.

## 4. Claims that are NOT allowed
- No claim that we beat or tie RWKV-Instant.
- No speed / latency numbers (no results file holds them).
- No test-set claim for the keyed statistics (they were never run on test users).
- No number that is not in this brief or already in FACTS.md.

## 5. The story in one paragraph (for abstract / intro / conclusion)
Under the srs-benchmark protocol, a pre-registered tree model with a per-user online layer reaches weighted
log loss 0.2999 on 1,000 held-out users, second among the published models and ahead of RWKV-Curve, GRU and
FSRS-6, but 0.0171 [0.0154, 0.0191] behind RWKV-Instant. Ablating RWKV-Instant's inputs shows that sibling
structure and exact timing carry most of its advantage. Past-only keyed recall statistics built from those
signals, each O(1) per review, together with the online layer close 55% of the remaining gap on validation users but not all of it: a
negative result for cheap models matching a large sequence model.
