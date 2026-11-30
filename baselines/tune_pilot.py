"""
tune_pilot.py
-------------
Small pilot for TFT hyperparameter tuning (decided 11-20). Trains on the FIRST
refit only (origin 2019-12-31: train through 2018, val = 2019) and records the
best validation loss. The test window is never predicted or read.

Search space = Lim et al. (2021, Sec. 6.2), unchanged:
    state size  10, 20, 40, 80, 160, 240, 320
    dropout     0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9
    minibatch   64, 128, 256
    lr          1e-4, 1e-3, 1e-2
    max grad    0.01, 1.0, 100.0
    heads       1, 4
Only exclusion: state 10 with 4 heads (our attention needs d % heads == 0);
such draws are redrawn. Encoder length (63), quantiles, max epochs (100) and
patience (10) stay fixed.

16 configs are drawn once with a fixed generator, so A and B see the same
configs (paired). Each config runs seed 0; the default tft_run.py config runs
seeds 0, 1, 2 as the seed-noise reference.

Usage
    python baselines/tune_pilot.py --inputs A                 # default + all 16
    python baselines/tune_pilot.py --inputs B --runs 0 1 2 3  # a subset
    python baselines/tune_pilot.py --list                     # print configs
Output: <OUT_DIR>/yearly_expanding/tuning/pilot_<inputs>_<job>.csv, one row
written as soon as each run finishes.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import common as C
import tft_run as R

SPACE = dict(d=[10, 20, 40, 80, 160, 240, 320],
             dropout=[0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9],
             batch=[64, 128, 256],
             lr=[1e-4, 1e-3, 1e-2],
             grad_norm=[0.01, 1.0, 100.0],
             heads=[1, 4])
N_CONFIGS, DRAW_SEED = 16, 20261120
DEFAULT = dict(d=R.D_MODEL, dropout=R.DROPOUT, batch=R.BATCH_SIZE, lr=R.LR,
               grad_norm=R.GRAD_CLIP, heads=R.N_HEADS)


def draw_configs(n=N_CONFIGS):
    """First n configs of the fixed draw (the first 16 do not depend on n)."""
    rng = np.random.default_rng(DRAW_SEED)
    out, seen = [], set()
    while len(out) < n:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        key = tuple(c.values())
        if c["d"] % c["heads"] or key in seen:
            continue
        seen.add(key)
        out.append({k: (float(v) if k in ("dropout", "lr", "grad_norm")
                        else int(v)) for k, v in c.items()})
    return out


def train_cfg(ds, n_obs, n_known, n_tk, cfg, seed, dev, max_epochs, patience):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = R.TFT(n_obs, n_known, n_tk, d=cfg["d"], n_heads=cfg["heads"],
                  dropout=cfg["dropout"]).to(dev)
    R.GRAD_CLIP = cfg["grad_norm"]               # read by R.run_epoch
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    tr = DataLoader(ds["train"]["tensors"], batch_size=cfg["batch"], shuffle=True)
    va = DataLoader(ds["val"]["tensors"], batch_size=2048)
    n_params = sum(p.numel() for p in model.parameters())
    best, best_ep, bad, ep, t0 = np.inf, 0, 0, 0, time.time()
    for ep in range(1, max_epochs + 1):
        l_tr = R.run_epoch(model, tr, dev, opt)
        l_va = R.run_epoch(model, va, dev)
        if not np.isfinite(l_va):
            print(f"    epoch {ep:3d} | val not finite, stop", flush=True)
            break
        if l_va < best - 1e-5:
            best, best_ep, bad = l_va, ep, 0
        else:
            bad += 1
        print(f"    epoch {ep:3d} | train {l_tr:.4f} | val {l_va:.4f}"
              f"{'  *' if bad == 0 else ''}", flush=True)
        if bad >= patience:
            break
    secs = time.time() - t0
    return dict(best_val_loss=best, best_epoch=best_ep, epochs_run=ep,
                secs=round(secs), secs_per_epoch=round(secs / max(ep, 1), 1),
                n_params=n_params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="A", choices=["A", "B"])
    ap.add_argument("--runs", nargs="+", default=None,
                    help="'default' and/or config indices 0..15 (default: all)")
    ap.add_argument("--max-epochs", type=int, default=R.MAX_EPOCHS)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    configs = draw_configs()
    if args.list:
        print(pd.DataFrame([DEFAULT] + configs,
                           index=["default"] + list(range(N_CONFIGS))).to_string())
        return
    runs = args.runs or ["default"] + [str(i) for i in range(N_CONFIGS)]
    jobs = []
    for r in runs:
        if r == "default":
            jobs += [("default", DEFAULT, s) for s in (0, 1, 2)]
        else:
            jobs.append((r, configs[int(r)], 0))

    rv, _ = C.load_panel()
    dates = rv.index
    W, names = R.make_all_windows(rv, args.inputs)
    n_obs, n_known = W[0].shape[-1], W[1].shape[-1]
    blk = C.refit_blocks(dates, C.origin_positions(dates), "yearly_expanding")[0]
    o = blk[0]
    ds, _ = R.refit_datasets(W, dates, o, blk, None)
    del ds["test"]                                  # never used in tuning
    dev = R.get_device()
    print(f"TFT_{args.inputs}3 pilot: refit {dates[o].date()}, train "
          f"{len(ds['train']['origin'])}, val {len(ds['val']['origin'])} windows, "
          f"inputs {names}, device {dev}", flush=True)

    out_dir = os.path.join(C.OUT_DIR, "yearly_expanding", "tuning")
    os.makedirs(out_dir, exist_ok=True)
    tag = os.environ.get("SLURM_JOB_ID", "local")
    path = os.path.join(out_dir, f"pilot_{args.inputs}_{tag}.csv")
    for cid, cfg, seed in jobs:
        print(f"\n[{cid}] seed {seed} {cfg}", flush=True)
        res = train_cfg(ds, n_obs, n_known, len(rv.columns), cfg, seed, dev,
                        args.max_epochs, R.PATIENCE)
        row = dict(inputs=args.inputs, config=cid, seed=seed, **cfg, **res)
        pd.DataFrame([row]).to_csv(path, mode="a", index=False,
                                   header=not os.path.exists(path))
        print(f"  -> best val {res['best_val_loss']:.4f} at epoch "
              f"{res['best_epoch']} ({res['secs']}s, {res['n_params']:,} params)",
              flush=True)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
