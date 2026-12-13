#!/bin/bash
# Follow-up run: ONLY the fairer uniform baseline (uniform_fair), same settings as the full run.
# Needs the full run's results/ folder. Submit with:  sbatch slurm/run_fair.sbatch
#SBATCH --job-name=p12fair
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=teach0030

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
test -f results/results.csv || { echo "results/results.csv from the full run is missing"; exit 1; }

python -m pytest -q tests
python scripts/run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --n-eval 30 --n-calib 4 \
       --max-context 6000 --bits 8 4 2 --methods uniform_fair --out results_fair
python scripts/merge_results.py results results_fair results_merged
python scripts/make_figures.py --results results_merged
cp results/summary.csv results_merged/summary_original.csv 2>/dev/null || touch results_merged/summary_original.csv
tar czf p12_fair_results.tar.gz -C results_merged summary.csv summary_original.csv \
    fig_quality_vs_bytes.png $(cd results_merged && ls methods_fair_*.json)
echo "Done. Send back: p12_fair_results.tar.gz"
