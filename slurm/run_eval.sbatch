#!/bin/bash
# GPU job wrapper for scripts/run_eval.py; all arguments are passed through.
#
# Usage (from the repository root):
#   sbatch slurm/run_eval.sbatch --dataset kitti2015 --save-pred
#   sbatch --array=0-3 --time=05:00:00 slurm/run_eval.sbatch --dataset dsec   # 4 shards
#   sbatch --array=0-2 --time=04:00:00 slurm/run_eval.sbatch --dataset argoverse --stride 2
#
# Inside a job array, each task processes its own shard (SLURM_ARRAY_TASK_ID). To rerun a
# single shard as a plain job, pass --num-shards N --shard K explicitly.

#SBATCH --job-name=fs_eval
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%A_%a.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
conda activate "$ENV_PREFIX"
cd "$SLURM_SUBMIT_DIR"

echo "[run_eval] host=$(hostname) job=${SLURM_JOB_ID} array=${SLURM_ARRAY_TASK_ID:-none} args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore::UserWarning -W ignore::FutureWarning scripts/run_eval.py --workers 3 "$@"
