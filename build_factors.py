"""
build_factors.py
----------------
Row-B inputs (decided 2026-11-16), downloaded from public sources, aligned
to the RV trading calendar 2010-2025. No WRDS needed.

    vix   CBOE VIX close, index points               FRED VIXCLS
    cs    credit spread  BAA - AAA, % points          FRED DBAA - DAAA
    ts    term spread    10y - 3m Treasury, % points  FRED DGS10 - DTB3
    smb   Fama-French SMB daily return, decimal       Ken French data library
    hml   Fama-French HML daily return, decimal       Ken French data library
    mom   momentum factor daily return, decimal       Ken French data library

All six series are daily, so there is no mixed-frequency step. Alignment:
every value in row t of the output is known at the close of trading day t.
    vix, smb, hml, mom   value of day t (VIX closes 16:15 ET; the factor
                         returns use day-t closing prices)
    cs, ts               value of day t-1: FRED publishes the H.15 Treasury
                         and Moody's yields for day t only on day t+1, after
                         the t+1 session has opened
Days with no observation (bond-market holidays such as Columbus and Veterans
Day, occasional VIX gaps) take the last available value; the *_filled flags
mark them. Transformations (ln VIX^2/252, |factor return|) are applied in the
model code, not here.

Raw downloads are kept in data/factors_raw/ for reproducibility.

Inputs  trading_calendar.csv (from build_earnings_wrds.py; extended to 2025
        with build_earnings_days.NYSE_HOLIDAYS_2025)
Output  data/factors_daily.parquet
Usage   python build_factors.py            (download + build)
        python build_factors.py --offline  (rebuild from data/factors_raw/)
"""

import argparse
import os
import subprocess
import zipfile

import numpy as np
import pandas as pd

from build_earnings_days import NYSE_HOLIDAYS_2025

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "factors_raw")
OUT = os.path.join(BASE, "data", "factors_daily.parquet")
DATE_FROM, DATE_TO = "2009-12-01", "2025-12-31"
FRED = ["VIXCLS", "DBAA", "DAAA", "DGS10", "DTB3"]
FRENCH = {"ff3": "F-F_Research_Data_Factors_daily_CSV.zip",
          "mom": "F-F_Momentum_Factor_daily_CSV.zip"}
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}&cosd={}&coed={}"


def fetch(url):
    """curl (FRED often times out for urllib); 3 tries."""
    r = subprocess.run(["curl", "-sSfL", "--retry", "3", "-m", "120", url],
                       capture_output=True, check=True)
    return r.stdout


def download():
    os.makedirs(RAW, exist_ok=True)
    for s in FRED:
        b = fetch(FRED_URL.format(s, DATE_FROM, DATE_TO))
        open(os.path.join(RAW, f"{s}.csv"), "wb").write(b)
    for k, f in FRENCH.items():
        open(os.path.join(RAW, f), "wb").write(fetch(FRENCH_URL + f))
    print(f"Downloaded {len(FRED)} FRED series and {len(FRENCH)} Ken French "
          f"files to {os.path.relpath(RAW, BASE)}/")


def read_fred(s):
    d = pd.read_csv(os.path.join(RAW, f"{s}.csv"), na_values=".")
    d.columns = ["date", s]
    d["date"] = pd.to_datetime(d.date)
    return d.set_index("date")[s].astype(float)


def read_french(fname):
    """Daily rows only (first field YYYYMMDD); percent -> decimal."""
    with zipfile.ZipFile(os.path.join(RAW, fname)) as z:
        txt = z.read(z.namelist()[0]).decode("latin-1")
    lines = txt.splitlines()
    head = next(i for i, l in enumerate(lines)
                if l.strip() and not l.split(",")[0].strip().isdigit()
                and i + 1 < len(lines)
                and lines[i + 1].split(",")[0].strip().isdigit())
    cols = [c.strip() for c in lines[head].split(",")][1:]
    rows = []
    for l in lines[head + 1:]:
        f = [x.strip() for x in l.split(",")]
        if len(f[0]) != 8 or not f[0].isdigit():
            break
        rows.append([f[0]] + [float(x) for x in f[1:]])
    d = pd.DataFrame(rows, columns=["date"] + cols)
    d["date"] = pd.to_datetime(d.date, format="%Y%m%d")
    return d.set_index("date") / 100.0


def calendar():
    cal = pd.DatetimeIndex(pd.read_csv(os.path.join(BASE, "trading_calendar.csv"),
                                       parse_dates=["date"]).date.sort_values())
    if cal[-1] < pd.Timestamp("2025-12-31"):
        extra = pd.bdate_range(cal[-1] + pd.Timedelta(days=1), "2025-12-31")
        cal = cal.append(extra[~extra.isin(pd.DatetimeIndex(NYSE_HOLIDAYS_2025))])
    return cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if not args.offline:
        download()

    f = {s: read_fred(s) for s in FRED}
    ff3, mom = read_french(FRENCH["ff3"]), read_french(FRENCH["mom"])
    mom.columns = ["MOM"]
    raw = pd.DataFrame({
        "vix": f["VIXCLS"],
        "cs": f["DBAA"] - f["DAAA"],
        "ts": f["DGS10"] - f["DTB3"],
    }).join(ff3[["SMB", "HML"]].rename(columns=str.lower), how="outer") \
      .join(mom.rename(columns=str.lower), how="outer").sort_index()

    cal = calendar()
    out = pd.DataFrame(index=cal)
    out.index.name = "date"
    for c in raw:
        s = raw[c].dropna()
        if c in ("cs", "ts"):
            # value known at the close of t = last observation dated before t
            v = s.reindex(s.index.union(cal)).ffill().shift(1).reindex(cal)
            # filled = the previous trading day itself has no observation
            obs = pd.Series(cal).shift(1).isin(s.index).values
        else:
            v = s.reindex(s.index.union(cal)).ffill().reindex(cal)
            obs = cal.isin(s.index)
        out[c] = v.values
        out[f"{c}_filled"] = ~np.asarray(obs)
    out = out[out.index >= "2010-01-01"]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.reset_index().to_parquet(OUT, index=False)
    vals = [c for c in out if not c.endswith("_filled")]
    print(f"\n{len(out)} trading days ({out.index[0].date()} .. "
          f"{out.index[-1].date()}); last raw observation per series:")
    print(raw.apply(lambda s: s.last_valid_index().date()).to_string())
    print("\nFilled (no observation that day) and still missing, by series:")
    print(pd.DataFrame({"filled": out[[c + "_filled" for c in vals]].sum().values,
                        "missing": out[vals].isna().sum().values}, index=vals)
          .to_string())
    print("\nSummary 2010-2023 (in-sample years only):")
    print(out.loc[:"2023-12-31", vals].describe().T.round(4).to_string())
    print(f"\nSaved {os.path.relpath(OUT, BASE)}")


if __name__ == "__main__":
    main()
