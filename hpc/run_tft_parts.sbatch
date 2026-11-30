#!/bin/bash
# Part of a split tft_run.py test run: trains the given seeds as parallel
# processes on one L40S and stores per-(refit, seed) results (--parts save).
# First argument = the seeds (quoted), the rest goes to tft_run.py:
#   sbatch -J T_TFT_B3_r1_p0 hpc/run_tft_parts.sbatch "0 5" --inputs B --tuned 1
# The outputs are built afterwards by a merge job (submit_tuned.sh does both).
# Each seed logs to logs/<job name>_<job id>_s<seed>.out.
#SBATCH --job-name=tparts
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
export OMP_NUM_THREADS=1

SEEDS=$1; shift
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "seeds: $SEEDS  args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

singularity exec --nv --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
  source /ext3/env.sh
  cd /scratch/yw8003/TFT
  for s in $SEEDS; do
    python -u baselines/tft_run.py $* --parts save --seeds \$s \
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
