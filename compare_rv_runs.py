"""
compare_rv_runs.py
------------------
Compares two output folders of compute_rv_wrds.py stock-month by stock-month,
using only the stock-months both folders have finished (chunks/ and grid/).

Two uses:
    1. v2check: the rewritten (faster) query must reproduce the first test run
       exactly. Expect "IDENTICAL" at the bottom.
           python compare_rv_runs.py rv_out rv_out_v2check
    2. Sensitivity: how much RV moves when a cleaning rule is relaxed.
           python compare_rv_runs.py rv_out rv_out_allcond
           python compare_rv_runs.py rv_out rv_out_keeptrf

Prints a report and writes it to compare_<base>_vs_<other>.txt next to this
script; the per-stock-day differences go to compare_<base>_vs_<other>.csv.
"""

import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd

# pandas on WRDS prints spurious copy-on-write FutureWarnings; results unaffected
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-10   # relative tolerance for "identical" (floating-point noise only)
COUNTS = ["n_raw", "n_corr", "n_venue", "n_cond", "n_crsp", "n_clean", "n_empty"]
MEASURES = ["rv", "bv", "j", "p_open", "p_close"]


def load(folder, sub, tags):
    parts = [pd.read_parquet(os.path.join(folder, sub, f"{t}.parquet")) for t in tags]
    parts = [x for x in parts if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def rel_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    # relative to the larger of the two, so a zero in one run (e.g. J = 0) gives 1
    d = np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)
    d[both_nan] = 0.0
    d[np.isnan(a) ^ np.isnan(b)] = np.inf
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("other")
    a = ap.parse_args()
    base, other = (os.path.join(HERE, f) if not os.path.isabs(f) else f
                   for f in (a.base, a.other))

    tags = lambda f: {os.path.basename(x)[:-8] for x in
                      glob.glob(os.path.join(f, "chunks", "*.parquet"))}
    tb, to = tags(base), tags(other)
    common = sorted(tb & to)
    lines = []
    def log(s=""):
        print(s)
        lines.append(s)

    log(f"base  = {a.base}  ({len(tb)} stock-months)")
    log(f"other = {a.other}  ({len(to)} stock-months)")
    log(f"compared: {len(common)} stock-months in both "
        f"({len(tb - to)} only in base, {len(to - tb)} only in other)")
    if not common:
        raise SystemExit("Nothing to compare.")

    key = ["permno", "date"]
    db, do = load(base, "chunks", common), load(other, "chunks", common)
    m = db.merge(do, on=key, how="outer", suffixes=("_b", "_o"), indicator=True)
    only = m[m._merge != "both"]
    m = m[m._merge == "both"].copy()
    log(f"stock-days: {len(m):,} in both; {len(only)} in only one run")
    if len(only):
        log(only[key + ["_merge"]].head(20).to_string(index=False))

    # ── 1. Exact agreement ──
    log("\n1. Agreement (counts must match exactly; measures within "
        f"relative {TOL:g})")
    bad_days = pd.Series(False, index=m.index)
    for c in ["half_day", "n_ret"] + COUNTS:
        if f"{c}_b" not in m:
            continue
        x, y = m[f"{c}_b"], m[f"{c}_o"]
        diff = ~((x == y) | (x.isna() & y.isna()))
        bad_days |= diff
        log(f"   {c:<9} stock-days that differ: {diff.sum():>6,}")
    for c in MEASURES:
        if f"{c}_b" not in m:
            continue
        d = rel_diff(m[f"{c}_b"], m[f"{c}_o"])
        bad_days |= d > TOL
        log(f"   {c:<9} stock-days that differ: {(d > TOL).sum():>6,}   "
            f"max rel diff {np.max(d):.2e}")

    gb, go = load(base, "grid", common), load(other, "grid", common)
    g = gb.merge(go, on=key, suffixes=("_b", "_o"))
    pcols = [c[:-2] for c in g.columns if c.startswith("p") and c.endswith("_b")]
    gd = np.column_stack([rel_diff(g[f"{c}_b"], g[f"{c}_o"]) for c in pcols])
    n_grid_bad = int((gd > TOL).any(axis=1).sum())
    log(f"   grid prices: {len(g):,} stock-days x {len(pcols)} points; "
        f"stock-days with any point differing: {n_grid_bad:,}")

    identical = (not bad_days.any()) and n_grid_bad == 0 and only.empty
    m["differs"] = bad_days

    # ── 2. Size of the differences (the part that matters for sensitivity) ──
    log("\n2. How much RV moves (other / base)")
    ok = (m.rv_b > 0) & (m.rv_o > 0)
    lr = np.log(m.loc[ok, "rv_o"] / m.loc[ok, "rv_b"])
    q = np.exp(lr.quantile([0.01, 0.05, 0.5, 0.95, 0.99]))
    log("   RV ratio quantiles  1%: {:.3f}  5%: {:.3f}  50%: {:.3f}  "
        "95%: {:.3f}  99%: {:.3f}".format(*q))
    log(f"   share of stock-days with |ln ratio| > 5%: {(lr.abs() > 0.05).mean():.1%}; "
        f"> 20%: {(lr.abs() > 0.2).mean():.1%}")
    log(f"   corr(ln RV_base, ln RV_other): "
        f"{np.corrcoef(np.log(m.loc[ok, 'rv_b']), np.log(m.loc[ok, 'rv_o']))[0, 1]:.5f}")
    tick = m.loc[ok].assign(lr=lr)
    tick["ticker"] = tick.sym_root_b + tick.sym_suffix_b.fillna("").astype(str)
    by = tick.groupby("ticker").agg(
        median_ratio=("lr", lambda s: np.exp(s.median())),
        mean_abs_lnratio=("lr", lambda s: s.abs().mean()),
        clean_trades_base=("n_clean_b", "mean"),
        clean_trades_other=("n_clean_o", "mean"),
        empty_win_base=("n_empty_b", "mean"),
        empty_win_other=("n_empty_o", "mean"))
    log("   by stock:\n" + by.round(4).to_string())
    big = tick.reindex(tick.lr.abs().sort_values(ascending=False).index).head(10)
    log("   largest changes:\n" + big[["ticker", "date", "rv_b", "rv_o", "n_clean_b",
                                     "n_clean_o"]].to_string(index=False))

    log("\nRESULT: " + ("IDENTICAL - the two runs agree on every stock-day and grid "
                        "point." if identical else
                        f"DIFFERENT - {int(bad_days.sum()):,} stock-days and "
                        f"{n_grid_bad:,} grid rows differ (see the csv)."))

    name = f"compare_{os.path.basename(base.rstrip('/'))}_vs_" \
           f"{os.path.basename(other.rstrip('/'))}"
    with open(os.path.join(HERE, name + ".txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    cols = key + [f"{c}_{s}" for c in ["rv", "bv", "n_clean", "n_empty"]
                  for s in "bo"] + ["differs"]
    m[cols].to_csv(os.path.join(HERE, name + ".csv"), index=False)
    print(f"\nWrote {name}.txt and {name}.csv")


if __name__ == "__main__":
    main()
