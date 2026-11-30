#!/bin/bash
# Submit the full TFT search: 4 cells x 6 jobs, 10 configs each (60 per cell).
# Configs are interleaved (job j gets j, j+6, ..., j+54) so every job has a mix
# of small and large models. Run from /scratch/yw8003/TFT on a login node:
#   bash hpc/submit_search.sh
# Resubmitting is safe: tune_search.py skips (config, seed) runs already saved.
# Each job runs seeds 0-2 as three parallel processes on its GPU.
set -e
cd /scratch/yw8003/TFT
if [ $# -eq 0 ]; then set -- TFT_A3 CHAIN_A2 TFT_B3 CHAIN_B2; fi
for cell in "$@"; do
  for j in 0 1 2 3 4 5; do
    sbatch -J "s_${cell}_${j}" hpc/run_search.sbatch --cell "$cell" --configs $(seq $j 6 59)
  done
done
