#!/bin/bash
# Follow-up run 3: question-position calibration (controlled). Same candidates (grid + budget-filling),
# same allocator (with fallback), budgets and evaluation examples; ONLY the calibration proxy changes:
# attention-output error is measured at the calibration QUESTION positions instead of the last 64
# context queries. Runs joint_fair_q and uniform_fair_q. Needs results_merged2/ from run_joint_fair.sbatch.
# Submit with:  sbatch slurm/run_question_calib.sbatch
#SBATCH --job-name=p12qcal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=teach0030

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
test -f results_merged2/results.csv || { echo "results_merged2/results.csv (from run_joint_fair.sbatch) is missing"; exit 1; }

python -m pytest -q tests
python scripts/run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --n-eval 30 --n-calib 4 \
       --max-context 6000 --bits 8 4 2 --calib-target question \
       --methods joint_fair_q uniform_fair_q --out results_qcal
python scripts/merge_results.py results_merged2 results_qcal results_merged3
python scripts/make_figures.py --results results_merged3
python scripts/paired_ci.py --results results_merged3
cp results_qcal/sensitivity_q_*.npy results_merged3/
tar czf p12_qcal_results.tar.gz -C results_merged3 summary.csv paired_ci.csv \
    $(cd results_merged3 && ls sensitivity_q_*.npy calib_objective_qcal_*.json methods_qcal_*.json)
echo "Done. Send back: p12_qcal_results.tar.gz"
