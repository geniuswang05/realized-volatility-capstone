"""
evaluate.py
-----------
Scores every forecast file in results/baselines/<scheme>/forecasts/ on a common
sample (same ticker x target x h for all models), test window only.

Losses (target RV_{t+h}, open-to-close, cleaned)
    QLIKE   RV/F - ln(RV/F) - 1      on levels (fc_rv); robust to noisy
                                     proxy (Patton 2011)
    MSE_log (ln RV - fc_logrv)^2     on logs

Tests
    Panel DM vs a benchmark (default logHAR): loss differential averaged
    across tickers per target date, Newey-West t-stat with 5 lags.
    Negative t = model beats the benchmark.

Usage
    python baselines/evaluate.py [--scheme yearly_expanding] [--bench logHAR]
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

import common as C


def dm(diff, lags=5):
    x = diff.values
    m = x.mean()
    xc = x - m
    n = len(x)
    s = xc @ xc / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (xc[l:] @ xc[:-l]) / n
    return m / np.sqrt(s / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="logHAR")
    ap.add_argument("--scheme", default=C.DEFAULT_SCHEME, choices=C.SCHEMES)
    args = ap.parse_args()

    rv, _ = C.load_panel(verbose=False)
    act = rv.stack().rename("rv").reset_index().rename(columns={"date": "target"})

    files = sorted(glob.glob(os.path.join(C.fc_dir(args.scheme), "*.parquet")))
    fc = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    fc = fc.merge(act, on=["target", "ticker"], how="inner")
    fc = fc[np.isfinite(fc.fc_rv) & (fc.fc_rv > 0) & np.isfinite(fc.fc_logrv)]

    # common sample across models
    key = ["ticker", "target", "h"]
    n_models = fc.model.nunique()
    cnt = fc.groupby(key).model.transform("nunique")
    dropped = (cnt < n_models).sum()
    fc = fc[cnt == n_models].copy()

    ratio = fc.rv / fc.fc_rv
    fc["QLIKE"] = ratio - np.log(ratio) - 1
    fc["MSE_log"] = (np.log(fc.rv) - fc.fc_logrv) ** 2
    fc["bias_log"] = fc.fc_logrv - np.log(fc.rv)

    print(f"Models: {sorted(fc.model.unique())}")
    print(f"Common sample: {fc.groupby('model').size().iloc[0]:,} forecasts per "
          f"model ({fc.target.min().date()} .. {fc.target.max().date()}); "
          f"{dropped} rows dropped for missing coverage\n")

    # ── pooled table ──
    pooled = fc.groupby(["model", "h"])[["QLIKE", "MSE_log", "bias_log"]].mean()
    order = pooled.xs(1, level="h").QLIKE.sort_values().index
    for metric in ["QLIKE", "MSE_log", "bias_log"]:
        tab = pooled[metric].unstack("h").loc[order]
        print(f"{metric} (pooled over tickers x dates)")
        print(tab.round(4).to_string(), "\n")

    # ── panel DM vs benchmark ──
    daily = fc.groupby(["model", "h", "target"])[["QLIKE", "MSE_log"]].mean()
    rows = []
    for (m, h), g in daily.groupby(level=["model", "h"]):
        if m == args.bench:
            continue
        b = daily.loc[(args.bench, h)]
        g = g.droplevel([0, 1])
        for metric in ["QLIKE", "MSE_log"]:
            d = (g[metric] - b[metric]).dropna()
            rows.append(dict(model=m, h=h, metric=metric,
                             rel_loss=g[metric].mean() / b[metric].mean(),
                             dm_t=dm(d)))
    dmt = pd.DataFrame(rows)
    print(f"Panel DM vs {args.bench}: t-stat (negative = beats {args.bench}; "
          f"|t|>1.96 significant)")
    for metric in ["QLIKE", "MSE_log"]:
        print(f"  {metric}")
        print(dmt[dmt.metric == metric].pivot(index="model", columns="h",
              values="dm_t").reindex([m for m in order if m != args.bench])
              .round(2).to_string(), "\n")

    # ── per-ticker, h = 1 ──
    tk = fc[fc.h == 1].groupby(["ticker", "model"]).QLIKE.mean().unstack("model")
    tk = tk[order]
    tk["winner"] = tk.idxmin(axis=1)
    print("QLIKE by ticker, h=1")
    print(tk.round(4).to_string(), "\n")
    print("Wins (h=1, QLIKE):", tk.winner.value_counts().to_dict())

    out = os.path.join(C.OUT_DIR, args.scheme)
    pooled.to_csv(os.path.join(out, "metrics_pooled.csv"))
    dmt.to_csv(os.path.join(out, f"dm_vs_{args.bench}.csv"), index=False)
    fc.groupby(["model", "h", "ticker"])[["QLIKE", "MSE_log", "bias_log"]].mean() \
      .to_csv(os.path.join(out, "metrics_by_ticker.csv"))
    print(f"\nSaved tables to {os.path.relpath(out, C.BASE_DIR)}/")


if __name__ == "__main__":
    main()
