"""
run_econometric.py
------------------
Column (1) of the 3x3 design, plus the GARCH-family baselines.
Estimation scheme (common.SCHEMES):
    yearly_expanding  (main) refit on the last trading day of each year on
                      all data since the sample start
    monthly_rolling   (robustness) 1000-day window, refit every 21 days
Between refits parameters are fixed and the filters are updated with each
new observation.

Models (all forecast RV_{t+h}, h = 1..5, from origin t)
    HAR        Corsi (2009) on RV levels, direct h-step OLS, insanity filter
    logHAR     same regressors in ln RV; level = exp(fc) * smearing (A1)
    HARX_B1    logHAR + the six input-set-B regressors at t (ln implied
               variance from VIX, credit and term spread, |SMB|, |HML|,
               |MOM|; common.load_exog), same OLS, window and smearing (B1)
    HARX_C1    logHAR + target-session calendar features at each origin (C1)
    GARCH      GARCH(1,1)-t on daily returns, sigma^2 as RV forecast
    FIGARCH    FIGARCH(1,d,1)-t, same
    *_sc       GARCH / FIGARCH rescaled by c = mean(RV) / mean(sigma^2) over
               the estimation window (remaining level gap to RV)
    RGARCH     log-linear Realized GARCH(1,1), Hansen et al. (2012)

Returns (--ret): "oc" open-to-close (main, same span as RV); "cc"
close-to-close (robustness, measures the target mismatch); models run on
"cc" get the suffix _cc (GARCH_cc, GARCH_cc_sc, ...), HAR models are skipped.

Usage
    python baselines/run_econometric.py                 # original baseline set
    python baselines/run_econometric.py --models HAR logHAR
    python baselines/run_econometric.py --scheme monthly_rolling
    python baselines/run_econometric.py --ret cc --models GARCH FIGARCH
"""

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from arch import arch_model

import common as C
import realized_garch as rg

warnings.filterwarnings("ignore")
ALL_MODELS = ["HAR", "logHAR", "HARX_B1", "GARCH", "FIGARCH", "RGARCH"]
MODEL_CHOICES = [*ALL_MODELS, "HARX_C1"]
SCALE = 100.0          # returns in %, variances in %^2


# ──────────────────────────────────────────
# HAR family
# ──────────────────────────────────────────

def har_features(v):
    s = pd.Series(v)
    return np.column_stack([np.ones(len(v)), v,
                            s.rolling(5).mean().values,
                            s.rolling(22).mean().values])


def run_har(v, blks, lo_of, log_space, Z=None, event_future=None):
    """
    v: RV array (levels); Z: optional (T, n) exogenous regressors at t
    (log space only). event_future holds origin-by-horizon regressors. Returns (fc_log, fc_lvl, params list).
    """
    y = np.log(v) if log_space else v
    X = har_features(y)
    if Z is not None and Z.shape[1]:
        X = np.column_stack([X, Z])
    fc = np.full((sum(map(len, blks)), C.H_MAX), np.nan)
    smear = np.ones_like(fc)
    params = []
    k = 0
    designs = [X] * C.H_MAX
    if event_future is not None:
        designs = [np.column_stack([X, event_future[:, j]]) for j in range(C.H_MAX)]
    for blk in blks:
        o = blk[0]
        lo = lo_of(o)
        for j, (h, design) in enumerate(zip(C.HORIZONS, designs)):
            t = np.arange(lo, o - h + 1)                   # targets t+h <= o
            t = t[~np.isnan(design[t]).any(1)]
            beta, *_ = np.linalg.lstsq(design[t], y[t + h], rcond=None)
            fc[k:k + len(blk), j] = design[blk] @ beta
            if log_space:
                smear[k:k + len(blk), j] = np.mean(np.exp(y[t + h] - design[t] @ beta))
            else:   # insanity filter (Bollerslev, Patton & Quaedvlieg 2016):
                    # forecasts outside the window's [min, max] -> window mean
                win = v[lo:o + 1]
                f = fc[k:k + len(blk), j]
                fc[k:k + len(blk), j] = np.where((f < win.min()) | (f > win.max()),
                                                 win.mean(), f)
            params.append(dict(origin=o, h=h, b0=beta[0], bd=beta[1],
                               bw=beta[2], bm=beta[3],
                               **{f"bx{i}": b for i, b in enumerate(beta[4:])}))
        k += len(blk)
    if log_space:
        return fc, np.exp(fc) * smear, params
    return np.log(fc), fc, params


# ──────────────────────────────────────────
# GARCH / FIGARCH (arch package)
# ──────────────────────────────────────────

def run_arch(v, r, blks, lo_of, vol):
    y = r * SCALE
    n = sum(map(len, blks))
    fc = np.full((n, C.H_MAX), np.nan)
    c = np.full(n, np.nan)
    params, k, prev = [], 0, None
    for blk in blks:
        o = blk[0]
        lo, hi = lo_of(o), blk[-1] + 1
        n_fit = o + 1 - lo
        am = arch_model(y[lo:hi], mean="Constant", vol=vol, p=1, q=1,
                        dist="t", rescale=False)
        res = am.fit(last_obs=n_fit, disp="off", starting_values=prev,
                     options={"maxiter": 500})
        if res.convergence_flag != 0 and prev is not None:
            res = am.fit(last_obs=n_fit, disp="off")
        prev = res.params.values
        f = res.forecast(horizon=C.H_MAX, start=n_fit - 1, reindex=False)
        var = f.variance.values / SCALE ** 2               # (len(blk), H)
        fc[k:k + len(blk)] = var
        sig2_in = (res.conditional_volatility[:n_fit] / SCALE) ** 2
        c[k:k + len(blk)] = v[lo:o + 1].mean() / np.nanmean(sig2_in)
        params.append(dict(origin=o, converged=res.convergence_flag == 0,
                           scale_c=c[k], **res.params.to_dict()))
        k += len(blk)
    return fc, c, params


# ──────────────────────────────────────────
# Realized GARCH
# ──────────────────────────────────────────

def run_rgarch(v, r, blks, lo_of):
    rr, xx = r * SCALE, v * SCALE ** 2
    n = sum(map(len, blks))
    fc = np.full((n, C.H_MAX), np.nan)
    smear = np.full(n, np.nan)
    params, k, prev = [], 0, None
    for blk in blks:
        o = blk[0]
        lo, hi = lo_of(o), blk[-1] + 1
        res = rg.fit(rr[lo:o + 1], xx[lo:o + 1], prev)
        prev = res.x
        lxf, s = rg.forecast(res.x, rr[lo:hi], xx[lo:hi], o + 1 - lo,
                             C.H_MAX)
        fc[k:k + len(blk)] = lxf - np.log(SCALE ** 2)       # back to RV units
        smear[k:k + len(blk)] = s
        params.append(dict(origin=o, converged=bool(res.success),
                           negll=res.fun, **dict(zip(rg.NAMES, res.x))))
        k += len(blk)
    return fc, np.exp(fc) * smear[:, None], params


# ──────────────────────────────────────────
# Driver
# ──────────────────────────────────────────

def run_ticker(args):
    ticker, dates, v, r, models, scheme, sfx, Z, event_future = args
    origins = C.origin_positions(dates)
    blks = C.refit_blocks(dates, origins, scheme)
    first_valid = int(np.argmax(np.isfinite(v) & np.isfinite(r)))
    lo_of = lambda o: C.est_start(o, first_valid, scheme)
    first = lo_of(origins[0])
    assert first >= first_valid and not np.isnan(v[first:]).any() \
        and not np.isnan(r[first:]).any(), f"{ticker}: gaps in window"

    out, prm, t0 = [], [], time.time()
    frame = lambda m, lg, lv: C.forecast_frame(m, ticker, dates, origins, lg, lv)

    for m, log_space, z in (("HAR", False, None), ("logHAR", True, None),
                            ("HARX_B1", True, Z), ("HARX_C1", True, None)):
        if m in models:
            events = event_future if m == "HARX_C1" else None
            lg, lv, p = run_har(v, blks, lo_of, log_space, z, events)
            out.append(frame(m, lg, lv))
            prm += [dict(model=m, ticker=ticker, **d) for d in p]

    for m, vol in (("GARCH", "GARCH"), ("FIGARCH", "FIGARCH")):
        if m in models:
            var, c, p = run_arch(v, r, blks, lo_of, vol)
            out.append(frame(m + sfx, np.log(var), var))
            sc = var * c[:, None]
            out.append(frame(m + sfx + "_sc", np.log(sc), sc))
            prm += [dict(model=m + sfx, ticker=ticker, **d) for d in p]

    if "RGARCH" in models:
        lg, lv, p = run_rgarch(v, r, blks, lo_of)
        out.append(frame("RGARCH" + sfx, lg, lv))
        prm += [dict(model="RGARCH" + sfx, ticker=ticker, **d) for d in p]

    print(f"  {ticker}: done in {time.time() - t0:.0f}s", flush=True)
    return pd.concat(out, ignore_index=True), pd.DataFrame(prm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS,
                    choices=MODEL_CHOICES)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--scheme", default=C.DEFAULT_SCHEME, choices=C.SCHEMES)
    ap.add_argument("--ret", default="oc", choices=sorted(C.RET_COL))
    args = ap.parse_args()
    sfx = "" if args.ret == "oc" else "_" + args.ret
    if sfx:
        args.models = [m for m in args.models if "HAR" not in m]

    rv, ret = C.load_panel(ret=args.ret)
    dates = rv.index
    origins = C.origin_positions(dates)
    print(f"Origins: {len(origins)} ({dates[origins[0]].date()} .. "
          f"{dates[origins[-1]].date()}), scheme {args.scheme}, refits per "
          f"ticker: {len(C.refit_blocks(dates, origins, args.scheme))}")

    Z = C.load_exog(dates, "B")[0] if "HARX_B1" in args.models else None
    event_future = None
    if "HARX_C1" in args.models:
        from event_inputs import load_event_inputs
        _, event_future = load_event_inputs(dates, rv.columns)
    jobs = [(t, dates, rv[t].values, ret[t].values, args.models,
             args.scheme, sfx, Z, None if event_future is None else event_future[:, i])
            for i, t in enumerate(rv.columns)]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(run_ticker, jobs))

    fc = pd.concat([f for f, _ in results], ignore_index=True)
    prm = pd.concat([p for _, p in results], ignore_index=True)
    for m in fc.model.unique():
        C.save_forecasts(fc[fc.model == m], m, args.scheme)
    # a partial run gets its own parameter file, so the full one is kept
    tag = "" if set(args.models) == set(ALL_MODELS) else "_" + "_".join(args.models)
    prm.to_parquet(f"{C.OUT_DIR}/{args.scheme}/params_econometric{sfx}{tag}.parquet",
                   index=False)
    if "converged" in prm:
        print("Non-converged refits:\n",
              prm.groupby("model").converged.apply(lambda s: (~s.astype(bool)).sum()))


if __name__ == "__main__":
    main()
