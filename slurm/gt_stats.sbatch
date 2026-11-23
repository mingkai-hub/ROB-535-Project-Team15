#!/bin/bash
# Ground-truth statistics (CPU only). Arguments are passed to scripts/gt_stats.py.
#
# Usage (from the repository root):
#   sbatch slurm/gt_stats.sbatch --dataset argoverse --by split
#   sbatch slurm/gt_stats.sbatch --dataset dsec --by condition

#SBATCH --job-name=fs_gt_stats
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
conda activate "$ENV_PREFIX"
cd "$SLURM_SUBMIT_DIR"
python scripts/gt_stats.py "$@"
