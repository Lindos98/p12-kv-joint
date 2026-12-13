#!/usr/bin/env bash
# One command to reproduce the main figure:   bash reproduce.sh
# QUICK=1 bash reproduce.sh   -> 5 examples per task (about 20-30 minutes on one GPU)
set -euo pipefail
cd "$(dirname "$0")"
N=${N_EVAL:-30}
if [ "${QUICK:-0}" = "1" ]; then N=5; fi

python -m pytest -q tests                                    # correctness tests first
python scripts/bench_dequant.py --tokens 6000 --out results/bench_dequant.csv
python scripts/run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --n-eval "$N" --n-calib 4 \
       --max-context 6000 --bits 8 4 2 --decompose --out results
python scripts/make_figures.py --results results
python scripts/roofline.py --results results                 # roofline before/after compression
echo "Done. Main figure: results/fig_quality_vs_bytes.png"
