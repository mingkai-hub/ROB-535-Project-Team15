# Shared paths and environment setup for every Slurm job in this project.
# Source it from a job script (do not execute it):
#   source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
# Jobs must therefore be submitted from the repository root.

# Team folder on Great Lakes scratch (shared via ACLs with the four team members).
# Override by exporting TEAM_DIR before sourcing this file (e.g. on another cluster).
export TEAM_DIR=${TEAM_DIR:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team}

export FS_REPO="$TEAM_DIR/third_party/FoundationStereo"   # official NVlabs code, kept unmodified
export ENV_PREFIX="$TEAM_DIR/envs/foundation_stereo"       # shared conda env
export WEIGHTS_DIR="$TEAM_DIR/pretrained_models"           # 23-51-11 (ViT-L), 11-33-40 (ViT-S)
export DATA_DIR="$TEAM_DIR/data"
export OUTPUT_DIR="$TEAM_DIR/outputs"

# Keep conda/pip caches on scratch so they do not fill the home quota.
export CONDA_PKGS_DIRS="$TEAM_DIR/.cache/conda_pkgs"
export PIP_CACHE_DIR="$TEAM_DIR/.cache/pip"

# Great Lakes system Anaconda (provides the `conda` shell function).
source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
