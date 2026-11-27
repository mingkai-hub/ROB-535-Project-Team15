#!/bin/bash
# Download Argoverse 1.1 Stereo (train + val) and DSEC ground truth (disparity + calibration).
# DSEC images are fetched separately by slurm/download_dsec_images.sbatch.
#
# Usage (from the repository root):
#   sbatch slurm/download_data.sbatch
#
# Output layout under $DATA_DIR:
#   argoverse/rectified_stereo_images_v1.1/{train,val}/<log_id>/stereo_front_{left,right}_rect/*.jpg
#   argoverse/rectified_stereo_images_v1.1/{train,val}/<log_id>/vehicle_calibration_stereo_info.json
#   argoverse/disparity_maps_v1.1/{train,val}/<log_id>/stereo_front_left_rect[_objects]_disparity/*.png
#   dsec/train/<sequence>/disparity/{timestamps.txt,image/*.png}
#   dsec/train/<sequence>/calibration/{cam_to_cam,cam_to_lidar}.yaml
#
# Parts that are not evaluated are skipped to save space: the Argoverse test split
# (no ground truth) and the DSEC event-camera disparity maps.

#SBATCH --job-name=fs_download_data
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
# Any Python 3 with only the standard library runs tools/*.py (adapt the path).
PY=/sw/pkgs/arc/python3.10-anaconda/2023.03/bin/python3
REMOTE_ZIP="${SLURM_SUBMIT_DIR}/tools/remote_zip.py"

echo "[download] host=$(hostname) start=$(date)"

# --- Argoverse 1.1 Stereo: stream-extract, skipping the unlabeled test split -------------
ARGO_URL=https://s3.amazonaws.com/argoverse/datasets/av1.1/tars
ARGO_DIR="$DATA_DIR/argoverse"
mkdir -p "$ARGO_DIR"
for archive in disparity_maps_v1.1 rectified_stereo_images_v1.1; do
  if [[ -f "$ARGO_DIR/.${archive}.done" ]]; then
    echo "[download] argoverse $archive already extracted, skipping"
    continue
  fi
  echo "[download] argoverse $archive"
  curl -sSfL --retry 5 "$ARGO_URL/${archive}.tar.gz" \
    | tar -xzf - -C "$ARGO_DIR" --exclude="${archive}/test" --exclude="${archive}/test/*"
  touch "$ARGO_DIR/.${archive}.done"
done

# --- DSEC train ground truth: image-frame disparity + timestamps, and calibration ---------
DSEC_URL=https://download.ifi.uzh.ch/rpg/DSEC/train_coarse
DSEC_DIR="$DATA_DIR/dsec/train"
mkdir -p "$DSEC_DIR"
echo "[download] dsec disparity (image frame only)"
"$PY" -I "$REMOTE_ZIP" extract "$DSEC_URL/train_disparity.zip" "$DSEC_DIR" \
  --include '*/disparity/image/*.png' --include '*/disparity/timestamps.txt'
echo "[download] dsec calibration"
"$PY" -I "$REMOTE_ZIP" extract "$DSEC_URL/train_calibration.zip" "$DSEC_DIR"

# --- Summary -------------------------------------------------------------------------------
echo "[download] summary"
for d in "$ARGO_DIR"/*/; do
  for split in train val; do
    [[ -d "$d$split" ]] && echo "  $(basename "$d")/$split: $(ls "$d$split" | wc -l) logs, $(find "$d$split" -type f | wc -l) files"
  done
done
echo "  dsec sequences: $(ls "$DSEC_DIR" | wc -l), disparity maps: $(find "$DSEC_DIR" -path '*/disparity/image/*.png' | wc -l)"
du -sh "$ARGO_DIR" "$DATA_DIR/dsec"
echo "[download] done $(date)"
