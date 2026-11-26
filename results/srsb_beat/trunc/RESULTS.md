# Faster / smaller final GBDT without changing the loss (2026-11-27, validation 8001-8100 only)

Model: the frozen final GBDT (results/srsb_beat/final/gbdt_test1000.jsonl.model.txt = sweep_a_l63_side, 1,047 trees,
63 leaves, 78 features). Timing: one CPU thread, 200k validation rows, batch predict; scripts in scripts/.
Compiler: lleaves 1.x with llvmlite 0.44.0 (separate venv; the main .venv's llvmlite is newer and lleaves needs
PassManagerBuilder), LightGBM 4.6.0.

Where the time goes (speed_bench, 1 thread, 3 users): features 6 us, LightGBM trees 157 us, online layer 0.1 us per review.

| version | trees | GBDT LogLoss_w | GBDT + online layer | tree time / review | speed-up |
|---|---|---|---|---|---|
| LightGBM (current) | 1047 | 0.31404 | 0.30985 | 163.6 us | 1x |
| lleaves compiled | 1047 | 0.31404 (identical, max dp 1.9e-15) | 0.30985 | 12.4 us | 13x |
| compiled, first 800 trees | 800 | 0.31396 | 0.30993 (+0.00008 [-0.00001, +0.00015]) | ~10.9 us* | ~15x |
| compiled, first 600 trees | 600 | 0.31389 | 0.31002 (+0.00017 [-0.00002, +0.00032]) | 9.6 us | 17x |

*measured while another job was running. Single-row calls: LightGBM 238 us, lleaves 80 us (Python call overhead).
Diffs are paired user bootstrap, 99% CI, vs the 1047-tree model with the same online layer (B, lr 0.003, chosen on
8001-8050 in every run). Compiled .so: 6.4 MB (1047), 5.0 MB (800), 3.7 MB (600).

Reading: compiling is exactly lossless and 13x faster. Dropping trees is not free once the online layer is on top
(+0.0001 at 800, +0.0002 at 600), tiny but consistent. Only the compiled 1047-tree model keeps the paper's
pre-registered test numbers valid as they are; a truncated model would need its own pre-registered test run.
