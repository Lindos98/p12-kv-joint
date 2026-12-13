#!/bin/bash
# Submit with:  sbatch slurm/run_all.sbatch
# Edit the partition / account lines for your cluster (ask your admin or check `sinfo`).
#SBATCH --job-name=p12kv
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=gpu
##SBATCH --account=YOUR_ACCOUNT

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load cuda   # if your cluster uses environment modules
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}     # model + dataset cache inside the project
nvidia-smi > results_nvidia_smi.txt || true
bash reproduce.sh
