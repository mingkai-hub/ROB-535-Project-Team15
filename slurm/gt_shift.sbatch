#!/bin/bash
# Ground-truth shift check (CPU). Each "<run>:<prefix>" argument runs scripts/gt_shift.py on
# $OUTPUT_DIR/<run> (a --save-pred run) and writes $OUTPUT_DIR/summaries/<prefix>_*.csv.
#
# Usage (from the repository root):
#   sbatch slurm/gt_shift.sbatch argoverse_trainval/sgm_b5_nd256_argoverse_eff150:gtshift_argoverse_sgm

#SBATCH --job-name=fs_gtshift
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
conda activate "$ENV_PREFIX"
cd "$SLURM_SUBMIT_DIR"

for spec in "$@"; do
  run=${spec%%:*}; prefix=${spec#*:}
  python -W ignore scripts/gt_shift.py "$OUTPUT_DIR/$run" --shifts -30 30 --out "$OUTPUT_DIR/summaries/$prefix"
done
