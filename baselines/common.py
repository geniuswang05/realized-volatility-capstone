"""
common.py
---------
Shared data layer for the baseline column of the 3x3 design
(input set A: ln RV history only).

Everything downstream reads the panel through `load_panel()`. Since
2026-11-03 this is the 86-stock panel panel/rv_panel_final.parquet (built by
build_rv_panel.py from the WRDS output; trade cleaning and the documented
manual corrections happen there, so no further cleaning is done here). The
10-stock placeholder results are archived in results/baselines_placeholder/.

Conventions
    rv_t      open-to-close 5-min realized variance on day t (9:30-16:00,
              13:00 on NYSE half days)
    r_t       daily log return for the GARCH family, chosen by load_panel(ret=):
                "oc" (main)  open-to-close ln(C_t / O_t), the same span as RV
                "cc"         close-to-close ln(C_t / C_{t-1}), includes the
                             overnight gap (robustness: target mismatch)
    origin t  forecast made after the close of day t
    target    RV_{t+h}, h = 1..5 (single day, not cumulative), scored on
              target dates inside the test window
"""

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PANEL_PATH = os.path.join(BASE_DIR, "panel", "rv_panel_final.parquet")
RET_COL = {"oc": "r_oc", "cc": "r_cc"}
# RESULTS_DIR overrides the output root (set on HPC so runs there never
# overwrite the local results when synced back); default unchanged.
OUT_DIR  = os.path.join(os.environ.get("RESULTS_DIR",
                                       os.path.join(BASE_DIR, "results")),
                        "baselines")

# Test window (by TARGET date). Forecast origins start on the last trading
# day of 2019, so every forecast for year Y is issued with information up to
# a date in Y-1 or Y.
TEST_START = pd.Timestamp("2020-01-01")
TEST_END   = pd.Timestamp("2023-12-31")

HORIZONS  = [1, 2, 3, 4, 5]
H_MAX     = max(HORIZONS)

# Estimation schemes (same for every model within a scheme)
#   yearly_expanding  (main)  refit on the last trading day of each year,
#                             using all data since the sample start; the
#                             parameters are then fixed for the next year
#   monthly_rolling   (robustness, econometric only) 1000-day window,
#                             refit every 21 trading days
SCHEMES = ("yearly_expanding", "monthly_rolling")
DEFAULT_SCHEME = "yearly_expanding"
WINDOW, REFIT_EVERY = 1000, 21


def fc_dir(scheme):
    d = os.path.join(OUT_DIR, scheme, "forecasts")
    os.makedirs(d, exist_ok=True)
    return d


def load_panel(ret="oc", verbose=True):
    """
    Returns
        rv   : wide (date x ticker) RV
        ret  : wide (date x ticker) daily log returns, "oc" or "cc" (see top)
    """
    long = pd.read_parquet(PANEL_PATH)
    rv = long.pivot(index="date", columns="ticker", values="rv").sort_index()
    r = long.pivot(index="date", columns="ticker", values=RET_COL[ret])
    r = r.reindex(index=rv.index, columns=rv.columns)
    if verbose:
        n = int((long.correction != "").sum())
        print(f"Panel: {rv.shape[1]} tickers x {rv.shape[0]} days "
              f"({rv.index[0].date()} .. {rv.index[-1].date()}); returns "
              f"{RET_COL[ret]}; {n} manually corrected stock-days")
    return rv, r


FACTOR_PATH = os.path.join(BASE_DIR, "data", "factors_daily.parquet")
EXOG = {   # input set -> exogenous regressors (beyond ln RV history)
    "A": [],
    "B": ["ln_iv", "cs", "ts", "abs_smb", "abs_hml", "abs_mom"],
}


def load_exog(dates, input_set):
    """
    Exogenous inputs of an input set, one row per date in `dates`, every
    value known at the close of that day (see build_factors.py; CS and TS are
    already lagged one day there). Transformations (decided 2026-11-16), the
    same for every column of the grid:
        ln_iv    ln(VIX^2 / 252) with VIX in decimals: daily implied
                 variance, same units as RV (HAR-IV, Busch et al. 2011)
        cs, ts   spreads in % points, levels
        abs_*    absolute daily factor return (SMB, HML, MOM)
    Returns a (len(dates), n) float array and the column names.
    """
    names = EXOG[input_set]
    if not names:
        return np.zeros((len(dates), 0)), names
    f = pd.read_parquet(FACTOR_PATH).set_index("date").reindex(dates)
    z = pd.DataFrame({
        "ln_iv": np.log((f.vix / 100.0) ** 2 / 252.0),
        "cs": f.cs, "ts": f.ts,
        "abs_smb": f.smb.abs(), "abs_hml": f.hml.abs(), "abs_mom": f.mom.abs(),
    }, index=dates)[names]
    assert np.isfinite(z.values).all(), "factor data missing on a panel date"
    return z.values.astype(float), names


def origin_positions(dates):
    """
    Forecast origins t: from the last trading day before TEST_START up to
    T-2 (so that t+1 is still in the sample).
    """
    first_test = dates.searchsorted(TEST_START)
    last = dates.searchsorted(TEST_END, side="right") - 1
    return np.arange(first_test - 1, last)


def refit_blocks(dates, origins, scheme):
    """
    Split origins into blocks that share one set of parameters, estimated
    with data up to and including the block's first origin.
      yearly : block = calendar year of t+1, so the first origin of each
               block is the last trading day of the previous year
      monthly: consecutive chunks of REFIT_EVERY origins
    """
    if scheme == "yearly_expanding":
        yr = dates[origins + 1].year
        return [origins[yr == y] for y in np.unique(yr)]
    return [origins[i:i + REFIT_EVERY]
            for i in range(0, len(origins), REFIT_EVERY)]


def est_start(o, first_valid, scheme):
    """First index of the estimation sample for a refit at origin o."""
    if scheme == "yearly_expanding":
        return first_valid
    return o - WINDOW + 1


def forecast_frame(model, ticker, dates, origin_pos, fc_log, fc_lvl):
    """
    Assemble a long forecast table.
    fc_log / fc_lvl : (n_origins, H_MAX) arrays of ln RV and RV forecasts.
    Rows whose target falls outside the test window are dropped.
    """
    rows = []
    T = len(dates)
    for j, h in enumerate(HORIZONS):
        tgt = origin_pos + h
        ok = tgt < T
        rows.append(pd.DataFrame({
            "model": model, "ticker": ticker, "h": h,
            "origin": dates[origin_pos[ok]], "target": dates[tgt[ok]],
            "fc_logrv": fc_log[ok, j], "fc_rv": fc_lvl[ok, j],
        }))
    df = pd.concat(rows, ignore_index=True)
    return df[(df.target >= TEST_START) & (df.target <= TEST_END)]


def save_forecasts(df, name, scheme):
    path = os.path.join(fc_dir(scheme), f"{name}.parquet")
    df.to_parquet(path, index=False)
    print(f"  saved {len(df):,} rows -> {os.path.relpath(path, BASE_DIR)}")
