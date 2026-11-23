#!/bin/bash
# Smoke test: run the official demo on the bundled stereo pair with both checkpoints.
#
# Usage (from the repository root):
#   sbatch slurm/run_demo.sbatch
#
# --get_pc 0 is required on compute nodes: with point clouds enabled the official
# script opens an Open3D window, which hangs on a headless node.

#SBATCH --job-name=fs_demo
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
conda activate "$ENV_PREFIX"

echo "[demo] host=$(hostname) start=$(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

cd "$FS_REPO"
for ckpt_dir in "$WEIGHTS_DIR"/*/; do
  ckpt_name=$(basename "$ckpt_dir")
  ckpt_file=$(find "$ckpt_dir" -maxdepth 1 -name '*.pth' | head -n 1)
  out_dir="$OUTPUT_DIR/demo/$ckpt_name"
  echo "[demo] checkpoint $ckpt_name -> $out_dir"
  /usr/bin/time -f "[demo] wall time %e s, peak host RSS %M KB" \
    python scripts/run_demo.py \
      --left_file assets/left.png \
      --right_file assets/right.png \
      --ckpt_dir "$ckpt_file" \
      --out_dir "$out_dir" \
      --get_pc 0
  ls -lh "$out_dir"
done

echo "[demo] done $(date)"
