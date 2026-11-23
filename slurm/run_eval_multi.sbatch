#!/bin/bash
# Run several scripts/run_eval.py configurations back to back in ONE GPU job.
# Saves queue time under the class limits (1 GPU, 2 running jobs per user) and keeps
# runtime comparisons on the same GPU. Each quoted argument is one configuration;
# a failing configuration (e.g. out of memory) is reported and the next one still runs.
#
# Usage (from the repository root):
#   sbatch slurm/run_eval_multi.sbatch \
#     "--dataset argoverse --limit 30" \
#     "--dataset argoverse --limit 30 --hiera 1" \
#     "--dataset argoverse --limit 30 --scale 0.5"

#SBATCH --job-name=fs_eval_multi
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -uo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
conda activate "$ENV_PREFIX"
cd "$SLURM_SUBMIT_DIR"

echo "[multi] host=$(hostname) job=${SLURM_JOB_ID} configs=$#"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
failed=0
for config in "$@"; do
  echo "[multi] === run_eval.py $config"
  # shellcheck disable=SC2086  # word splitting of the config string is intended
  if ! python -W ignore::UserWarning -W ignore::FutureWarning scripts/run_eval.py --workers 3 $config; then
    echo "[multi] FAILED: $config"
    failed=$((failed + 1))
  fi
done
echo "[multi] done, $failed of $# configurations failed"
exit $(( failed > 0 ))
