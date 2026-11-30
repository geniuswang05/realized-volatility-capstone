"""
diagnostics.py
--------------
Row-A diagnostics on top of evaluate.py (same forecasts, same common sample):

    calibration   per model x h: median forecast / RV (levels), mean log bias,
                  Mincer-Zarnowitz slope of ln RV on the log forecast, pooled
                  and within ticker (ticker means removed)
    seed DM       panel DM vs logHAR for every seed of every neural model
                  (TFT_A3_s0 ...), next to the seed ensemble
    MCS           Model Confidence Set (Hansen, Lunde & Nason 2011) on the
                  daily cross-sectional mean loss, per h and loss; main
                  candidate set = open-to-close models + neural ensembles,
                  then once per seed with the ensemble replaced by that seed

Every table is also computed without the COVID crash window
(target dates 2020-02-24 .. 2020-04-30), since that window drives the TFT
result.

MCS settings: 90% set (size 0.10), range statistic ("R"), stationary
bootstrap with mean block length 5, 2000 replications, fixed seed.

Neural set (decided 11-22): the main tables use the tuned rank-1 cells
(TFT_A3_tuned, CHAIN_A2_tuned, TFT_B3_tuned, CHAIN_B2_tuned); the
default-hyperparameter cells are the robustness run (--neural default).

Usage
    python baselines/diagnostics.py                   # tuned (main)
    -> results/baselines/yearly_expanding/diagnostics/*.csv
    python baselines/diagnostics.py --neural default  # robustness
    -> results/baselines/yearly_expanding/diagnostics_default/*.csv
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from arch.bootstrap import MCS

import common as C
from evaluate import dm

SCHEME = "yearly_expanding"
BENCH = "logHAR"
CRASH = (pd.Timestamp("2020-02-24"), pd.Timestamp("2020-04-30"))
MCS_MODELS = ["HAR", "logHAR", "HARX_B1", "GARCH", "FIGARCH", "RGARCH"]   # + neural ensembles
CELLS = ["TFT_A3", "CHAIN_A2", "TFT_B3", "CHAIN_B2", "TFT_C3", "CHAIN_C2"]
NEURAL_SETS = {"tuned": [c + "_tuned" for c in CELLS], "default": CELLS}
OUT_NAME = {"tuned": "diagnostics", "default": "diagnostics_default"}
MCS_SIZE, MCS_BLOCK, MCS_REPS = 0.10, 5, 2000


def load(neural):
    rv, _ = C.load_panel(verbose=False)
    act = rv.stack().rename("rv").reset_index().rename(columns={"date": "target"})
    files = sorted(glob.glob(os.path.join(C.fc_dir(SCHEME), "*.parquet")))
    fc = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    n_main = fc.model.nunique()
    seeds = [os.path.join(C.OUT_DIR, SCHEME, "tft", f"{n}_seeds.parquet")
             for n in neural]                   # only the set being diagnosed
    seeds = [f for f in seeds if os.path.exists(f)]
    fc = pd.concat([fc] + [pd.read_parquet(f) for f in seeds], ignore_index=True)
    fc = fc.merge(act, on=["target", "ticker"], how="inner")
    fc = fc[np.isfinite(fc.fc_rv) & (fc.fc_rv > 0) & np.isfinite(fc.fc_logrv)]
    # common sample defined on the main models, as in evaluate.py
    key = ["ticker", "target", "h"]
    main = fc[~fc.model.str.contains("_s[0-9]+$")]
    ok = main.groupby(key).model.nunique()
    ok = ok[ok == n_main].index
    fc = fc.set_index(key).loc[lambda d: d.index.isin(ok)].reset_index()
    ratio = fc.rv / fc.fc_rv
    fc["QLIKE"] = ratio - np.log(ratio) - 1
    fc["MSE_log"] = (np.log(fc.rv) - fc.fc_logrv) ** 2
    fc["crash"] = fc.target.between(*CRASH)
    return fc


def calibration(fc):
    rows = []
    for (m, h), g in fc.groupby(["model", "h"]):
        y, x = np.log(g.rv), g.fc_logrv
        yd = y - y.groupby(g.ticker).transform("mean")
        xd = x - x.groupby(g.ticker).transform("mean")
        rows.append(dict(model=m, h=h,
                         median_ratio=np.median(g.fc_rv / g.rv),
                         bias_log=(x - y).mean(),
                         mz_slope=np.polyfit(x, y, 1)[0],
                         mz_slope_within=(xd * yd).sum() / (xd * xd).sum()))
    return pd.DataFrame(rows)


def seed_dm(fc, neural):
    daily = fc.groupby(["model", "h", "target"])[["QLIKE", "MSE_log"]].mean()
    rows = []
    for m in sorted(fc.model.unique()):
        if not any(m == n or m.startswith(n + "_s") for n in neural):
            continue
        for h in C.HORIZONS:
            g, b = daily.loc[(m, h)], daily.loc[(BENCH, h)]
            for metric in ["QLIKE", "MSE_log"]:
                d = (g[metric] - b[metric]).dropna()
                rows.append(dict(model=m, h=h, metric=metric,
                                 rel_loss=g[metric].mean() / b[metric].mean(),
                                 dm_t=dm(d)))
    return pd.DataFrame(rows)


def mcs(fc, models, metric, h):
    L = (fc[(fc.h == h) & fc.model.isin(models)]
         .groupby(["target", "model"])[metric].mean().unstack("model")[models])
    m = MCS(L.values, size=MCS_SIZE, reps=MCS_REPS, block_size=MCS_BLOCK,
            method="R", bootstrap="stationary", seed=0)
    m.compute()
    pv = m.pvalues.copy()
    pv.index = [models[i] for i in pv.index]
    return pv["Pvalue"]


def mcs_tables(fc, neural):
    rows = []
    seeds = {n: [int(x.rsplit("_s", 1)[1]) for x in fc.model.unique()
                 if x.startswith(n + "_s")]
             for n in neural}
    econometric = MCS_MODELS + (["HARX_C1"] if "HARX_C1" in set(fc.model) else [])
    variants = [("ensemble", econometric + neural)]
    common_seeds = set.intersection(*(set(s) for s in seeds.values())) if seeds else set()
    for i in sorted(common_seeds):
        variants.append((f"seed {i}", econometric + [f"{n}_s{i}" for n in neural]))
    for label, models in variants:
        for metric in ["QLIKE", "MSE_log"]:
            for h in C.HORIZONS:
                pv = mcs(fc, models, metric, h)
                for mod, p in pv.items():
                    rows.append(dict(variant=label, metric=metric, h=h,
                                     model=mod.split("_s")[0] if label != "ensemble"
                                     and mod.startswith(tuple(neural)) else mod,
                                     pvalue=p, in_mcs=p >= MCS_SIZE))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", choices=list(NEURAL_SETS), default="tuned")
    args = ap.parse_args()
    fc = load(NEURAL_SETS[args.neural])
    neural = [n for n in NEURAL_SETS[args.neural] if n in set(fc.model)]
    out = os.path.join(C.OUT_DIR, SCHEME, OUT_NAME[args.neural])
    os.makedirs(out, exist_ok=True)
    print(f"Neural models: {neural}; seeds: "
          f"{sorted(m for m in fc.model.unique() if '_s' in m and m[-1].isdigit())}\n")

    for tag, d in [("all", fc), ("excl_crash", fc[~fc.crash])]:
        print(f"===== sample: {tag} " + "=" * 40)
        cal = calibration(d[~d.model.str.contains("_s[0-9]+$")])
        cal.to_csv(os.path.join(out, f"calibration_{tag}.csv"), index=False)
        show = cal[cal.model.isin(MCS_MODELS + neural + ["HARX_C1", "GARCH_cc"])]
        print("Calibration (h = 1 and 5)")
        print(show[show.h.isin([1, 5])].set_index(["model", "h"]).round(3)
              .to_string(), "\n")

        sd = seed_dm(d, neural)
        sd.to_csv(os.path.join(out, f"seed_dm_{tag}.csv"), index=False)
        print("Panel DM t vs logHAR, every seed (negative = beats logHAR)")
        for metric in ["QLIKE", "MSE_log"]:
            print(f"  {metric}")
            print(sd[sd.metric == metric].pivot(index="model", columns="h",
                  values="dm_t").round(2).to_string(), "\n")

        mt = mcs_tables(d, neural)
        mt.to_csv(os.path.join(out, f"mcs_{tag}.csv"), index=False)
        print(f"MCS p-values ({1 - MCS_SIZE:.0%} set: p >= {MCS_SIZE})")
        for metric in ["QLIKE", "MSE_log"]:
            print(f"  {metric}")
            print(mt[mt.metric == metric].pivot_table(
                index=["variant", "model"], columns="h", values="pvalue")
                .round(3).to_string(), "\n")

    print(f"Saved to {os.path.relpath(out, C.BASE_DIR)}/")


if __name__ == "__main__":
    main()
