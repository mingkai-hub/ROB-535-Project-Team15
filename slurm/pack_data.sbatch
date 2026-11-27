#!/bin/bash
# Pack the loose files produced by slurm/download_data.sbatch into uncompressed zips
# (one per Argoverse log in each of the two trees, images and disparity; one per DSEC
# sequence for disparity), verify them, and delete the loose copies, which keeps the
# file count low.
#
# Usage (from the repository root, after download_data has finished):
#   sbatch slurm/pack_data.sbatch
#
# Resulting layout under $DATA_DIR:
#   argoverse/rectified_stereo_images_v1.1/{train,val}/<log_id>.zip
#       members: stereo_front_{left,right}_rect/*.jpg, vehicle_calibration_stereo_info.json
#   argoverse/disparity_maps_v1.1/{train,val}/<log_id>.zip
#       members: stereo_front_left_rect[_objects]_disparity/*.png
#   dsec/train/<sequence>/disparity/image.zip      members: <frame>.png
#   dsec/train/<sequence>/disparity/timestamps.txt (kept loose)
#   dsec/train/<sequence>/calibration/*.yaml       (kept loose)

#SBATCH --job-name=fs_pack_data
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
PY=/sw/pkgs/arc/python3.10-anaconda/2023.03/bin/python3   # any Python 3, stdlib only (adapt the path)
PACK="${SLURM_SUBMIT_DIR}/tools/pack_dirs.py"

echo "[pack-data] host=$(hostname) start=$(date)"
echo "[pack-data] files before: $(find "$DATA_DIR" -xdev | wc -l)"

"$PY" -I "$PACK" "$DATA_DIR/argoverse" \
  'rectified_stereo_images_v1.1/*/*' 'disparity_maps_v1.1/*/*' --workers 4
"$PY" -I "$PACK" "$DATA_DIR/dsec/train" '*/disparity/image' --workers 4

echo "[pack-data] files after:  $(find "$DATA_DIR" -xdev | wc -l)"
du -sh "$DATA_DIR"/*
echo "[pack-data] done $(date)"
