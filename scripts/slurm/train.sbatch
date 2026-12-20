#!/bin/bash
# Example Slurm job for train.py. Fill in the <...> placeholders for your cluster.
# Usage (from the repo root):
#   mkdir -p runs-dir/slurm && sbatch -J my_run scripts/slurm/train.sbatch configs/graspmf_train.yml [extra train.py args]
#SBATCH -A <account>
#SBATCH -p <gpu-partition>
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH -o runs-dir/slurm/%x-%j.out

set -euo pipefail
CFG=${1:?usage: sbatch scripts/slurm/train.sbatch CONFIG [train.py args]}
shift

# Activate your environment, e.g.:
#   module load conda && conda activate grasp-diffusion-jax
# or: source .venv/bin/activate

export XLA_PYTHON_CLIENT_PREALLOCATE=false
python train.py --cfg "$CFG" --desc "$(basename "$CFG" .yml)" "$@"
