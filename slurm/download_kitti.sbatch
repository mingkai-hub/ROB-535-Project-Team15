#!/bin/bash
# Download the KITTI Stereo 2015 training split (frame _10 only) into two local zips,
# using HTTP range requests so the flow / second-frame / test data is never downloaded.
#
# KITTI requires registration: sign up at https://www.cvlibs.net/datasets/kitti/,
# log in, and copy the two download links from the "Stereo Evaluation 2015" page.
# They are passed in at submit time instead of being committed to the repository.
#
# Usage (from the repository root):
#   sbatch --export=ALL,KITTI_DATA_URL=<scene flow data set link>,KITTI_CALIB_URL=<calibration link> \
#     slurm/download_kitti.sbatch
#
# Output under $DATA_DIR/kitti2015:
#   stereo_train.zip  training/{image_2,image_3}/*_10.png   left/right images
#                     training/{disp_occ_0,disp_noc_0}/*.png ground truth (all / non-occluded)
#                     training/obj_map/*.png                 foreground mask (for D1-fg/bg)
#   calib_train.zip   training/calib_cam_to_cam/*.txt       rectified projection matrices

#SBATCH --job-name=fs_download_kitti
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
PY=/sw/pkgs/arc/python3.10-anaconda/2023.03/bin/python3   # any Python 3, stdlib only (adapt the path)
REMOTE_ZIP="${SLURM_SUBMIT_DIR}/tools/remote_zip.py"
: "${KITTI_DATA_URL:?pass KITTI_DATA_URL via --export (see header)}"
: "${KITTI_CALIB_URL:?pass KITTI_CALIB_URL via --export (see header)}"

OUT="$DATA_DIR/kitti2015"
mkdir -p "$OUT"
echo "[kitti] host=$(hostname) start=$(date)"

"$PY" -I "$REMOTE_ZIP" extract "$KITTI_DATA_URL" "$OUT/stereo_train.zip" --zip \
  --include 'training/image_2/*_10.png' --include 'training/image_3/*_10.png' \
  --include 'training/disp_occ_0/*.png' --include 'training/disp_noc_0/*.png' \
  --include 'training/obj_map/*.png'
"$PY" -I "$REMOTE_ZIP" extract "$KITTI_CALIB_URL" "$OUT/calib_train.zip" --zip \
  --include 'training/calib_cam_to_cam/*.txt'

# Sanity check: 200 training scenes in every group.
"$PY" -I - "$OUT/stereo_train.zip" "$OUT/calib_train.zip" <<'EOF'
import collections, sys, zipfile
for path in sys.argv[1:]:
    names = zipfile.ZipFile(path).namelist()
    groups = collections.Counter(n.rsplit("/", 1)[0] for n in names)
    print(f"[kitti] {path}")
    for group, count in sorted(groups.items()):
        print(f"[kitti]   {group}: {count}")
        assert count == 200, f"expected 200 files in {group}, found {count}"
EOF
ls -lh "$OUT"
echo "[kitti] done $(date)"
