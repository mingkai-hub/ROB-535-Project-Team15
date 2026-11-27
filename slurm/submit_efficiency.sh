#!/bin/bash
# Submit the speed / accuracy grid on a fixed frame subset:
#   ViT-S (11-33-40) and ViT-L (23-51-11)  x  input scale {0.5, 0.75, 1}  x  GRU iterations {8, 16, 32}
# as ONE GPU job per dataset (slurm/run_eval_multi.sbatch), so that all runtimes of a
# dataset are measured on the same GPU. Order: ViT-S, then ViT-L, each by scale, then iterations.
#
# Usage (from the repository root; extra arguments go to sbatch):
#   bash slurm/submit_efficiency.sh dsec configs/subsets/dsec_eff200.txt --time=04:00:00
#   bash slurm/submit_efficiency.sh argoverse configs/subsets/argoverse_eff150.txt
#
# Results: $OUTPUT_DIR/<dataset>_<split>/<vit>_s<scale>_h0_it<iters>_<subset name>/
# Table:   python scripts/efficiency_table.py $OUTPUT_DIR/<dataset>_<split>/*_<subset name>

set -euo pipefail
if [ $# -lt 2 ]; then
  sed -n '2,13p' "$0"
  exit 1
fi
dataset=$1
frames_file=$2
shift 2
[ -f "$frames_file" ] || { echo "missing frames file: $frames_file" >&2; exit 1; }

configs=()
for ckpt in 11-33-40 23-51-11; do
  for scale in 0.5 0.75 1; do
    for iters in 8 16 32; do
      configs+=("--dataset $dataset --frames-file $frames_file --ckpt $ckpt --scale $scale --iters $iters")
    done
  done
done
sbatch --job-name="fs_eff_${dataset}" "$@" slurm/run_eval_multi.sbatch "${configs[@]}"
