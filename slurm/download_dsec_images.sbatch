#!/bin/bash
# Download rectified DSEC train images, but only for frames that have image-frame
# ground-truth disparity, optionally subsampled. Uses HTTP range requests, so the
# full 231 GB image archive is never downloaded, and writes the frames straight into
# one uncompressed zip per (sequence, side) to keep the file count low.
#
# Prerequisites: slurm/download_data.sbatch and slurm/pack_data.sbatch
# (the frame list comes from dsec/train/<sequence>/disparity/image.zip).
#
# Usage (from the repository root):
#   sbatch --export=ALL,STRIDE=2 slurm/download_dsec_images.sbatch
# STRIDE=1 keeps every ground-truth frame (10 Hz, 26,384 pairs, ~105 GB);
# STRIDE=2 keeps every 2nd one (5 Hz, ~13.2k pairs, ~53 GB), and so on.
#
# Output: dsec/train/<sequence>/images/{left,right}.zip  (members: <frame>.png)

#SBATCH --job-name=fs_download_dsec_images
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00   # rerun to resume if it times out (finished zips are skipped)
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
PY=/sw/pkgs/arc/python3.10-anaconda/2023.03/bin/python3   # any Python 3, stdlib only (adapt the path)
REMOTE_ZIP="${SLURM_SUBMIT_DIR}/tools/remote_zip.py"
STRIDE="${STRIDE:?set STRIDE, e.g. sbatch --export=ALL,STRIDE=2 ...}"
PARALLEL="${PARALLEL:-4}"   # concurrent (sequence, side) downloads

DSEC_URL=https://download.ifi.uzh.ch/rpg/DSEC/train
DSEC_DIR="$DATA_DIR/dsec/train"
LIST_DIR="$DSEC_DIR/.image_lists_stride${STRIDE}"
mkdir -p "$LIST_DIR"

echo "[dsec-images] host=$(hostname) stride=$STRIDE parallel=$PARALLEL start=$(date)"

# One member list per sequence: every STRIDE-th ground-truth frame. Image archives store
# frames at their root under the same file names as the disparity maps (e.g. 000002.png).
for seq_dir in "$DSEC_DIR"/*/; do
  seq=$(basename "$seq_dir")
  "$PY" -I -c 'import sys, zipfile; print("\n".join(sorted(zipfile.ZipFile(sys.argv[1]).namelist())))' \
    "$seq_dir/disparity/image.zip" | awk -v s="$STRIDE" 'NF && (NR - 1) % s == 0' > "$LIST_DIR/$seq.txt"
done
echo "[dsec-images] sequences: $(ls "$LIST_DIR"/*.txt | wc -l), frames selected: $(cat "$LIST_DIR"/*.txt | wc -l)"

# Each worker copies the selected frames of one (sequence, side) archive into a local zip.
fetch_one() {
  local seq=$1 side=$2
  "$PY" -I "$REMOTE_ZIP" extract \
    "$DSEC_URL/$seq/${seq}_images_rectified_${side}.zip" \
    "$DSEC_DIR/$seq/images/${side}.zip" --zip \
    --names-file "$LIST_DIR/$seq.txt" > "$LIST_DIR/${seq}_${side}.log" 2>&1 \
    && echo "[dsec-images] ok   $seq $side" \
    || { echo "[dsec-images] FAIL $seq $side (see $LIST_DIR/${seq}_${side}.log)"; return 1; }
}
export -f fetch_one
export PY REMOTE_ZIP DSEC_URL DSEC_DIR LIST_DIR

for seq_list in "$LIST_DIR"/*.txt; do
  seq=$(basename "$seq_list" .txt)
  printf '%s left\n%s right\n' "$seq" "$seq"
done | xargs -P "$PARALLEL" -L 1 bash -c 'fetch_one "$0" "$1"'

for side in left right; do
  n=$(for z in "$DSEC_DIR"/*/images/${side}.zip; do "$PY" -I -c 'import sys, zipfile; print(len(zipfile.ZipFile(sys.argv[1]).namelist()))' "$z"; done | awk '{s += $1} END {print s}')
  echo "[dsec-images] $side frames in zips: $n"
done
du -sh "$DSEC_DIR"
echo "[dsec-images] done $(date)"
