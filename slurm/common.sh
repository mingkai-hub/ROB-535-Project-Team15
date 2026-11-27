# Shared paths and environment setup for every Slurm job in this project.
# Source it from a job script (do not execute it):
#   source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
# Jobs must therefore be submitted from the repository root.

# Work folder for data, weights, environment and outputs. The default is the folder the
# project was run in; export TEAM_DIR before sourcing this file to use another one.
# Job logs go to each script's #SBATCH --output path, which does not follow TEAM_DIR.
export TEAM_DIR=${TEAM_DIR:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/mingkai/team}

export FS_REPO="$TEAM_DIR/third_party/FoundationStereo"   # official NVlabs code, kept unmodified
export ENV_PREFIX="$TEAM_DIR/envs/foundation_stereo"       # conda env built by slurm/setup_env.sbatch
export WEIGHTS_DIR="$TEAM_DIR/pretrained_models"           # checkpoints 23-51-11 (ViT-L), 11-33-40 (ViT-S)
export DATA_DIR="$TEAM_DIR/data"
export OUTPUT_DIR="$TEAM_DIR/outputs"

# Keep conda/pip caches in the work folder instead of the home directory.
export CONDA_PKGS_DIRS="$TEAM_DIR/.cache/conda_pkgs"
export PIP_CACHE_DIR="$TEAM_DIR/.cache/pip"

# System Anaconda installation that provides the `conda` shell function (adapt the path).
source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
