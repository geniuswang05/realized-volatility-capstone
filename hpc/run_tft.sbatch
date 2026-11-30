#!/bin/bash
# Run baselines/tft_run.py on a Torch L40S inside the capstone-tft singularity.
# Arguments after the script name are passed straight to tft_run.py:
#   sbatch -J CHAIN_B2 hpc/run_tft.sbatch --inputs B --chain
# Outputs go to /scratch/yw8003/TFT/results_hpc/ (RESULTS_DIR), never results/.
#SBATCH --job-name=tft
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
  python -u baselines/tft_run.py $*
"

status=$?
echo "finished at $(date), exit $status"
exit "$status"
