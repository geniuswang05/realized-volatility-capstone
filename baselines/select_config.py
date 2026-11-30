"""
select_config.py
----------------
Selection step of the TFT search (tune_search.py). For each cell, ranks the
60 configs by their mean best val loss over seeds 0-2 (lowest first; decided
11-20). Refuses to rank a cell until every (config, seed) run is present.

    ranking(cell)  -> DataFrame, one row per config, column `rank` (1 = best)
                      used by tft_run.py --tuned RANK

Usage
    python baselines/select_config.py               # check + write selected.csv
    python baselines/select_config.py --partial     # look at an unfinished search
Output: <OUT_DIR>/yearly_expanding/tuning/selected.csv (top 3 per cell)
"""

import argparse
import os

import pandas as pd

from tune_search import CELLS, N_CONFIGS, SEEDS, TUNING_DIR, search_files

HP = ["d", "dropout", "batch", "lr", "grad_norm", "heads"]
TOP = 3


def load(cell):
    files = search_files(cell)
    if not files:
        return None
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n = len(d)
    d = d.drop_duplicates(["config", "seed"], keep="first")
    if len(d) < n:
        print(f"  {cell}: {n - len(d)} duplicate (config, seed) rows dropped")
    return d


def missing(d):
    have = set(zip(d.config.astype(int), d.seed.astype(int)))
    return [(c, s) for c in range(N_CONFIGS) for s in SEEDS if (c, s) not in have]


def ranking(cell, partial=False):
    d = load(cell)
    if d is None:
        raise FileNotFoundError(f"no search_{cell}_*.csv in {TUNING_DIR}")
    miss = missing(d)
    if miss and not partial:
        raise RuntimeError(f"{cell}: {len(miss)} of {N_CONFIGS * len(SEEDS)} "
                           f"runs missing, e.g. {miss[:5]}")
    g = d.groupby("config")
    t = g[HP].first().join(pd.DataFrame({
        "mean_val": g.best_val_loss.mean(), "sd_val": g.best_val_loss.std(),
        "n_seeds": g.size(), "mean_epoch": g.best_epoch.mean(),
        "n_params": g.n_params.first(), "mins": g.secs.sum() / 60}))
    if partial:
        t = t[t.n_seeds == len(SEEDS)]
    t = t.sort_values("mean_val")
    t.insert(0, "rank", range(1, len(t) + 1))
    return t.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true",
                    help="rank the configs finished so far; write nothing")
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    sel = []
    for cell in CELLS:
        d = load(cell)
        if d is None:
            print(f"{cell}: no results yet")
            continue
        miss = missing(d)
        print(f"\n{cell}: {len(d)} of {N_CONFIGS * len(SEEDS)} runs done")
        if miss and not args.partial:
            print(f"  incomplete ({len(miss)} missing), not ranked")
            continue
        t = ranking(cell, partial=args.partial)
        print(t.head(10).round(4).to_string(index=False))
        sel.append(t.head(TOP).assign(cell=cell))
    if args.partial:
        return
    if len(sel) < len(CELLS):
        print("\nNot every cell is complete; selected.csv not written")
        return
    out = pd.concat(sel)[["cell", "rank", "config"] + HP +
                         ["mean_val", "sd_val", "mean_epoch", "n_params"]]
    path = os.path.join(TUNING_DIR, "selected.csv")
    out.to_csv(path, index=False)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
