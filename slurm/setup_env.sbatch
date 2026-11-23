#!/bin/bash
# Build the shared conda environment and download the pretrained weights.
# CPU-only job: no GPU is needed to install packages or download files.
#
# Usage (from the repository root):
#   sbatch slurm/setup_env.sbatch
#
# Note: the official README also installs `flash-attn`, but the model code only
# uses torch.nn.functional.scaled_dot_product_attention, so we skip it.

#SBATCH --job-name=fs_setup_env
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team/logs/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$WEIGHTS_DIR"

echo "[setup] host=$(hostname) start=$(date)"

# 1) Conda environment (python 3.11, torch 2.4.1 + CUDA 12.1 wheels, xformers 0.0.28.post1).
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  echo "[setup] creating conda env at $ENV_PREFIX"
  conda env create -p "$ENV_PREFIX" -f "$FS_REPO/environment.yml"
else
  echo "[setup] conda env already exists, skipping creation"
fi
conda activate "$ENV_PREFIX"
python - <<'EOF'
import torch, torchvision, xformers, cv2, open3d, timm, omegaconf, gdown
print(f"[setup] torch {torch.__version__} (CUDA build {torch.version.cuda}), "
      f"torchvision {torchvision.__version__}, xformers {xformers.__version__}")
EOF

# 2) Pretrained weights from the official Google Drive folder.
#    Each checkpoint folder holds a .pth file plus its cfg.yaml.
WEIGHTS_URL="https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf"
n_ckpt=$(find "$WEIGHTS_DIR" -mindepth 2 -maxdepth 2 -name cfg.yaml | wc -l)
if (( n_ckpt < 2 )); then
  echo "[setup] downloading pretrained weights"
  tmp="$WEIGHTS_DIR/.download"
  rm -rf "$tmp"
  gdown --folder "$WEIGHTS_URL" -O "$tmp"
  # Move every checkpoint folder (the one holding cfg.yaml) directly under WEIGHTS_DIR.
  while IFS= read -r cfg; do
    mv "$(dirname "$cfg")" "$WEIGHTS_DIR/"
  done < <(find "$tmp" -name cfg.yaml)
  rm -rf "$tmp"
else
  echo "[setup] weights already present, skipping download"
fi
# gdown writes files with mode 0600, which sets the ACL mask to --- and silently locks
# teammates out. Re-open the group bits (= ACL mask) so the named-user entries apply.
chmod -R g+rwX "$WEIGHTS_DIR"
find "$WEIGHTS_DIR" -mindepth 2 -maxdepth 2 -type f -exec ls -lh {} +

# 3) Drop the conda/pip caches: the env works without them, and they cost >10k inodes
#    of the class-wide scratch file quota.
rm -rf "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"
echo "[setup] env file count: $(find "$ENV_PREFIX" -xdev | wc -l)"

echo "[setup] done $(date)"
