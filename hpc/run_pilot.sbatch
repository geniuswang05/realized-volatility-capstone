#!/bin/bash
# TFT tuning pilot (baselines/tune_pilot.py) on a Torch L40S.
# Arguments are passed to tune_pilot.py, e.g.
#   sbatch -J pilotA1 hpc/run_pilot.sbatch --inputs A --runs default 1 2 5 7
# Rows go to /scratch/yw8003/TFT/results_hpc/baselines/yearly_expanding/tuning/.
#SBATCH --job-name=pilot
#SBATCH --account=torch_pr_1458_general
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/yw8003/TFT/logs/%x_%j.out

OVERLAY=/scratch/yw8003/capstone-tft/overlay-50G-10M.ext3
SIF=/scratch/yw8003/capstone-tft/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
export RESULTS_DIR=/scratch/yw8003/TFT/results_hpc

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

singularity exec --nv --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
  source /ext3/env.sh
  cd /scratch/yw8003/TFT
  python -u baselines/tune_pilot.py $*
"

echo "finished at $(date)"
