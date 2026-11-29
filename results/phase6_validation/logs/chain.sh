#!/bin/bash
cd /home/amal/fyp/Axiom
while [ ! -f results/phase6_validation/pred_v1_anki.parquet ] || [ ! -f results/phase6_validation/pred_v1_duolingo.parquet ]; do sleep 60; done
for d in anki duolingo; do .venv/bin/python -m fsrs_benchmark.experiments.run_ensemble --dataset $d; done
.venv/bin/python -m fsrs_benchmark.experiments.run_ensemble --finalize
echo CHAIN_DONE
