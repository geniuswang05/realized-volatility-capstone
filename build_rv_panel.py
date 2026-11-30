"""
build_rv_panel.py
-----------------
Final daily panel for the 3x3 design, built from the WRDS output in rv_out/
(compute_rv_wrds.py). Applies the documented manual corrections (decided
2026-11-03) and writes one long table that everything downstream reads.

Corrections (listed per stock-day in panel/corrections.csv, for the appendix)
    nyse_open_2023  2023-01-24, all stocks: the NYSE opening malfunction left
                    erroneous prints in the first 5-15 minutes (31 of 86 stocks
                    with RV > 2x their 41-day median, T 311x), and CRSP's open
                    price is one of them for several stocks. The day starts at
                    9:45 instead (grid point 3):
                      RV, BV  from the 9:45-16:00 returns, divided by the stock's
                              share of RV after 9:45 over its previous 60 full
                              trading days (ratio of sums), so the level stays a
                              whole-day open-to-close RV
                      J       max(RV - BV, 0)
                      r_oc    ln(CRSP close / 9:45 price); r_on = r_cc - r_oc
    bad_print       AMGN 2021-01-28 14:20: one window ends on a print at 271.6
                    between 252.7 and 253.4 (CRSP's high includes it). The
                    14:20 grid price is replaced by the 14:15 one, i.e. the
                    window is treated as having no valid trade.

Output: panel/rv_panel_final.parquet, one row per stock-day
    permno, ticker (2009 ticker, stable across renames), date,
    rv, bv, j, logrv, r_oc, r_on, r_cc, half_day, n_ret, n_empty, n_clean,
    correction ('' if none)

Usage
    python build_rv_panel.py
"""

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "rv_out")
OUT = os.path.join(HERE, "panel")

NYSE_DAY = pd.Timestamp("2023-01-24")
NYSE_START = 3            # grid point 3 = 9:45
SHARE_LOOKBACK = 60       # full trading days used for the after-9:45 share
BAD_PRINTS = [            # (ticker, date, grid point replaced by the previous one)
    ("AMGN", "2021-01-28", 58),
]
PCOLS = [f"p{k:02d}" for k in range(79)]


def measures(P):
    """P: (n, 79) grid prices (NaN after the close on half days)."""
    r = np.diff(np.log(P), axis=1)
    r = np.where(np.isnan(r), 0.0, r)
    rv = (r ** 2).sum(1)
    bv = np.pi / 2 * (np.abs(r[:, 1:]) * np.abs(r[:, :-1])).sum(1)
    return rv, bv, r


def main():
    p = pd.read_parquet(os.path.join(SRC, "rv_panel.parquet"))
    g = pd.read_parquet(os.path.join(SRC, "rv_grid_prices.parquet"))
    p = p.merge(g, on=["permno", "date"], how="left", validate="1:1")
    p = p.sort_values(["permno", "date"]).reset_index(drop=True)
    p["correction"] = ""
    for c in ["r_oc", "r_on", "r_cc"]:
        p[c] = p[c].astype(float)
    notes = []

    # ── 2023-01-24: start at 9:45 ──
    for permno, s in p.groupby("permno"):
        i = s.index[s.date == NYSE_DAY]
        if not len(i):
            continue
        i = i[0]
        prev = s[(s.date < NYSE_DAY) & ~s.half_day].tail(SHARE_LOOKBACK)
        _, _, r = measures(prev[PCOLS].values.astype(float))
        share = (r[:, NYSE_START:] ** 2).sum() / (r ** 2).sum()
        P = p.loc[[i], PCOLS].values.astype(float)
        P[:, :NYSE_START] = np.nan
        rv, bv, _ = measures(P[:, NYSE_START:])
        old = p.loc[i, ["rv", "r_oc", "r_on"]].to_dict()
        p.loc[i, "rv"], p.loc[i, "bv"] = rv[0] / share, bv[0] / share
        p.loc[i, "r_oc"] = np.log(abs(p.loc[i, "prc"]) / p.loc[i, "p03"])
        p.loc[i, "r_on"] = p.loc[i, "r_cc"] - p.loc[i, "r_oc"]
        p.loc[i, "correction"] = "nyse_open_2023"
        notes.append(dict(ticker=p.loc[i, "ticker_2009"], date=NYSE_DAY.date(),
                          correction="nyse_open_2023", share_after_945=share,
                          rv_before=old["rv"], rv_after=p.loc[i, "rv"],
                          r_oc_before=old["r_oc"], r_oc_after=p.loc[i, "r_oc"],
                          r_on_before=old["r_on"], r_on_after=p.loc[i, "r_on"]))

    # ── single bad prints ──
    for tk, d, k in BAD_PRINTS:
        i = p.index[(p.ticker_2009 == tk) & (p.date == pd.Timestamp(d))]
        assert len(i) == 1, (tk, d)
        i = i[0]
        old = p.loc[i, "rv"]
        p.loc[i, f"p{k:02d}"] = p.loc[i, f"p{k - 1:02d}"]
        rv, bv, _ = measures(p.loc[[i], PCOLS].values.astype(float))
        p.loc[i, "rv"], p.loc[i, "bv"] = rv[0], bv[0]
        p.loc[i, "correction"] = "bad_print"
        notes.append(dict(ticker=tk, date=pd.Timestamp(d).date(),
                          correction=f"bad_print (grid point {k})",
                          rv_before=old, rv_after=p.loc[i, "rv"]))

    hit = p.correction != ""
    p.loc[hit, "j"] = np.maximum(p.loc[hit, "rv"] - p.loc[hit, "bv"], 0.0)
    p["logrv"] = np.log(p.rv)
    p = p.rename(columns={"ticker_2009": "ticker"})
    cols = ["permno", "ticker", "date", "rv", "bv", "j", "logrv", "r_oc", "r_on",
            "r_cc", "half_day", "n_ret", "n_empty", "n_clean", "correction"]
    out = p[cols]

    assert out.rv.gt(0).all() and out[["r_oc", "r_on", "r_cc"]].notna().all().all()
    assert out.groupby("permno").size().nunique() == 1
    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(os.path.join(OUT, "rv_panel_final.parquet"), index=False)
    nt = pd.DataFrame(notes)
    nt.to_csv(os.path.join(OUT, "corrections.csv"), index=False)

    print(f"Panel: {out.permno.nunique()} stocks x {out.date.nunique()} days = "
          f"{len(out):,} rows ({out.date.min().date()} .. {out.date.max().date()})")
    print(f"Corrected stock-days: {int(hit.sum())}")
    s = nt[nt.correction == "nyse_open_2023"]
    print(f"  2023-01-24: share of RV after 9:45 median {s.share_after_945.median():.3f} "
          f"(range {s.share_after_945.min():.3f}-{s.share_after_945.max():.3f}); "
          f"RV after/before median {np.median(s.rv_after / s.rv_before):.3f}, "
          f"min {np.min(s.rv_after / s.rv_before):.4f}")
    print(nt.sort_values("rv_before", ascending=False).head(8)
          [["ticker", "correction", "rv_before", "rv_after", "r_oc_before", "r_oc_after"]]
          .round(5).to_string(index=False))
    print(f"\nWrote {os.path.relpath(OUT, HERE)}/rv_panel_final.parquet and corrections.csv")


if __name__ == "__main__":
    main()
