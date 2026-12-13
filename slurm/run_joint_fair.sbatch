#!/bin/bash
# Follow-up run 2: the joint allocator with the same extra candidates as uniform_fair (joint_fair),
# plus paired bootstrap confidence intervals for all methods. Needs results_merged/ from
# slurm/run_fair.sbatch. Submit with:  sbatch slurm/run_joint_fair.sbatch
#SBATCH --job-name=p12jfair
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
test -f results_merged/results.csv || { echo "results_merged/results.csv (from run_fair.sbatch) is missing"; exit 1; }

python -m pytest -q tests
python scripts/run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --n-eval 30 --n-calib 4 \
       --max-context 6000 --bits 8 4 2 --methods joint_fair --out results_jfair
python scripts/merge_results.py results_merged results_jfair results_merged2
python scripts/make_figures.py --results results_merged2
python scripts/paired_ci.py --results results_merged2
python scripts/paper_figures.py --results results_merged2
tar czf p12_jfair_results.tar.gz -C results_merged2 summary.csv paired_ci.csv fig_quality_vs_bytes.png \
    fig_main_delta.png $(cd results_merged2 && ls fig_sensitivity_lines_*.png sensitivity_*.npy \
    methods_*_*.json calib_objective_*.json)
echo "Done. Send back: p12_jfair_results.tar.gz"
