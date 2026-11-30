"""
tune_search.py
--------------
Full TFT hyperparameter search (protocol decided 11-20, see PROJECT_OUTLINE
decision log):
    cells     TFT_A3, CHAIN_A2, TFT_B3, CHAIN_B2, each searched on its own
    configs   the first 60 draws of tune_pilot.draw_configs (Lim et al. 2021
              space, draw seed 20261120; configs 0-15 are the pilot's), the
              same 60 for every cell
    seeds     0, 1, 2 per config; score = mean best val loss over the 3 seeds
    refit     first refit only (origin 2019-12-31: train through 2018, val
              2019); the chosen config is then fixed for all yearly refits.
              The test window is never predicted or read.
Selection (lowest mean val loss, top 3 kept) is done by select_config.py.

Resumable: every (config, seed) already present in any search_<cell>_*.csv is
skipped, so a job that hit the time limit is simply resubmitted.
--seeds runs only some of the seeds; hpc/run_search.sbatch starts one process
per seed on the same GPU (decided 11-20: one sequential process left the L40S
at ~46% utilization, below the cluster's 50% cancellation threshold). Each
process writes its own file, so they never append to the same CSV.

Usage
    python baselines/tune_search.py --cell TFT_B3 --configs 0 6 12 18
    python baselines/tune_search.py --cell CHAIN_A2 --configs 3 --seeds 1
Output: <OUT_DIR>/yearly_expanding/tuning/search_<cell>_<job>_s<seeds>.csv,
one row written as soon as each run finishes.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

import common as C
import tft_run as R
from tune_pilot import draw_configs, train_cfg

N_CONFIGS, SEEDS = 60, (0, 1, 2)
CELLS = {"TFT_A3": ("A", False), "CHAIN_A2": ("A", True),
         "TFT_B3": ("B", False), "CHAIN_B2": ("B", True)}
TUNING_DIR = os.path.join(C.OUT_DIR, "yearly_expanding", "tuning")


SEARCH_CELLS = {**CELLS, "TFT_C3": ("C", False), "CHAIN_C2": ("C", True)}


def search_files(cell):
    return sorted(glob.glob(os.path.join(TUNING_DIR, f"search_{cell}_*.csv")))


def done_runs(cell):
    """(config, seed) pairs already finished for this cell, in any job."""
    files = search_files(cell)
    if not files:
        return set()
    d = pd.concat([pd.read_csv(f) for f in files])
    return set(zip(d.config.astype(int), d.seed.astype(int)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(SEARCH_CELLS))
    ap.add_argument("--configs", type=int, nargs="+", required=True,
                    help=f"config indices 0..{N_CONFIGS - 1}")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--max-epochs", type=int, default=R.MAX_EPOCHS)
    args = ap.parse_args()
    assert all(0 <= c < N_CONFIGS for c in args.configs), "config out of range"
    assert set(args.seeds) <= set(SEEDS), f"seeds must be in {SEEDS}"

    inputs, chain = SEARCH_CELLS[args.cell]
    configs = draw_configs(N_CONFIGS)
    done = done_runs(args.cell)
    jobs = [(c, s) for c in args.configs for s in args.seeds
            if (c, s) not in done]
    n_all = len(args.configs) * len(args.seeds)
    print(f"{args.cell}: {len(args.configs)} configs x seeds {args.seeds}, "
          f"{len(jobs)} runs to do ({n_all - len(jobs)} already done)",
          flush=True)
    if not jobs:
        return

    rv, _ = C.load_panel()
    dates = rv.index
    W, names = R.make_all_windows(rv, inputs)
    n_obs, n_known = W[0].shape[-1], W[1].shape[-1]
    blk = C.refit_blocks(dates, C.origin_positions(dates), "yearly_expanding")[0]
    o = blk[0]
    har = R.har_fitted(np.log(rv.values), o) if chain else None
    ds, _ = R.refit_datasets(W, dates, o, blk, har)
    del ds["test"]                                  # never used in tuning
    dev = R.get_device()
    print(f"refit {dates[o].date()}, train {len(ds['train']['origin'])}, val "
          f"{len(ds['val']['origin'])} windows, inputs {names}, chain {chain}, "
          f"device {dev}", flush=True)

    os.makedirs(TUNING_DIR, exist_ok=True)
    tag = os.environ.get("SLURM_JOB_ID", "local")
    stag = "-".join(str(s) for s in args.seeds)
    path = os.path.join(TUNING_DIR, f"search_{args.cell}_{tag}_s{stag}.csv")
    for c, s in jobs:
        cfg = configs[c]
        print(f"\n[config {c}] seed {s} {cfg}", flush=True)
        res = train_cfg(ds, n_obs, n_known, len(rv.columns), cfg, s, dev,
                        args.max_epochs, R.PATIENCE)
        row = dict(cell=args.cell, config=c, seed=s, **cfg, **res)
        pd.DataFrame([row]).to_csv(path, mode="a", index=False,
                                   header=not os.path.exists(path))
        print(f"  -> best val {res['best_val_loss']:.4f} at epoch "
              f"{res['best_epoch']} ({res['secs']}s, {res['n_params']:,} params)",
              flush=True)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
