#!/bin/bash
# Submit the 12 test-set runs of the tuned TFTs (4 cells x ranks 1-3, seeds
# 0-9; ranks from tuning/selected.csv via tft_run.py --tuned). Each run =
# 5 GPU jobs with 2 seeds each (seeds p and p+5, run in parallel on the GPU,
# --parts save) + 1 merge job that starts when all 5 succeeded and writes
# forecasts/<cell>_tuned[_rK].parquet and tft/<cell>_tuned[_rK]_*.
# Run from /scratch/yw8003/TFT on a login node:
#   bash hpc/submit_tuned.sh            # all 12
#   bash hpc/submit_tuned.sh TFT_B3 2   # one cell and rank
# Resubmitting is safe: parts already saved are skipped.
set -e
cd /scratch/yw8003/TFT
args_of() {
  case $1 in
    TFT_A3) echo "--inputs A" ;;      CHAIN_A2) echo "--inputs A --chain" ;;
    TFT_B3) echo "--inputs B" ;;      CHAIN_B2) echo "--inputs B --chain" ;;
    TFT_C3) echo "--inputs C" ;;      CHAIN_C2) echo "--inputs C --chain" ;;
    *) echo "unknown cell $1" >&2; exit 1 ;;
  esac
}
if [ $# -eq 2 ]; then CELLS=$1; RANKS=$2; else CELLS="TFT_A3 CHAIN_A2 TFT_B3 CHAIN_B2"; RANKS="1 2 3"; fi
for cell in $CELLS; do
  for r in $RANKS; do
    ids=()
    for p in 0 1 2 3 4; do
      ids+=($(sbatch --parsable -J "T_${cell}_r${r}_p${p}" hpc/run_tft_parts.sbatch \
              "$p $((p + 5))" $(args_of $cell) --tuned $r))
    done
    dep=$(IFS=:; echo "${ids[*]}")
    m=$(sbatch --parsable -J "T_${cell}_r${r}_merge" --dependency=afterok:$dep \
          --time=01:00:00 hpc/run_tft.sbatch $(args_of $cell) --tuned $r \
          --parts merge --seeds 0 1 2 3 4 5 6 7 8 9)
    echo "$cell rank $r: parts ${ids[*]}, merge $m"
  done
done
