#!/bin/bash
# CPU job wrapper for scripts/run_sgm.py (OpenCV SGBM baseline); all arguments are passed through.
#
# Usage (from the repository root):
#   sbatch slurm/run_sgm.sbatch --dataset kitti2015 --save-pred
#   sbatch slurm/run_sgm.sbatch --dataset dsec --frames-file configs/subsets/dsec_cov300.txt --save-pred

#SBATCH --job-name=fs_sgm
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
conda activate "$ENV_PREFIX"
cd "$SLURM_SUBMIT_DIR"

echo "[run_sgm] host=$(hostname) job=${SLURM_JOB_ID} args: $*"
python -W ignore::UserWarning scripts/run_sgm.py "$@"
