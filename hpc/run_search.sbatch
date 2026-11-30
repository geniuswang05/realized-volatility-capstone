#!/bin/bash
# Full TFT hyperparameter search (baselines/tune_search.py) on a Torch L40S.
# Arguments are passed to tune_search.py; normally submitted by submit_search.sh:
#   sbatch -J s_TFT_B3_0 hpc/run_search.sbatch --cell TFT_B3 --configs 0 6 12
# Seeds 0, 1, 2 run as three processes on the same GPU (one process alone
# left the GPU at ~46% utilization, below the cluster's 50% cancellation
# threshold). Each seed logs to logs/<job name>_<job id>_s<seed>.out.
# Rows go to /scratch/yw8003/TFT/results_hpc/baselines/yearly_expanding/tuning/.
#SBATCH --job-name=search
#SBATCH --account=torch_pr_1458_general
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/yw8003/TFT/logs/%x_%j.out

OVERLAY=/scratch/yw8003/capstone-tft/overlay-50G-10M.ext3
SIF=/scratch/yw8003/capstone-tft/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
LOGS=/scratch/yw8003/TFT/logs
export RESULTS_DIR=/scratch/yw8003/TFT/results_hpc
export OMP_NUM_THREADS=1          # 3 processes share 4 CPUs

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

singularity exec --nv --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
  source /ext3/env.sh
  cd /scratch/yw8003/TFT
  for s in 0 1 2; do
    python -u baselines/tune_search.py $* --seeds \$s \
      > $LOGS/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_s\$s.out 2>&1 &
  done
  fail=0
  for p in \$(jobs -p); do wait \$p || fail=1; done
  exit \$fail
"
status=$?

echo "finished at $(date), exit $status"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
exit $status
