"""
build_earnings_days.py
----------------------
Local step after build_earnings_wrds.py: one earnings event per stock and
fiscal quarter, mapped to the trading day whose open-to-close RV first
reflects it. Runs offline on the three CSVs downloaded from WRDS.

Rules (decided 2026-11-08)
    match       I/B/E/S and Compustat records are the same quarter when the
                fiscal period ends (pends, datadate) are within 15 days
    date        I/B/E/S anndats when available, Compustat rdq otherwise
                (decided 2026-11-16, replacing the earlier-of-the-two rule of
                DellaVigna & Pollet 2009: of the 18 disagreements, rdq is one
                day early in 6 cases where the I/B/E/S date and its pre-open
                time stamp are right). Gaps over 3 days are flagged and listed
    time        I/B/E/S anntims (US Eastern) whenever the I/B/E/S date is used;
                00:00:00 or empty counts as unknown
    event day   d0 = first trading day on or after the announcement date
                before 16:00 (pre-open or intraday)  -> d0
                16:00 or later on a trading day        -> next trading day
                16:00 or later on a non-trading day    -> d0
    unknown     the stock's most common known timing (pre / post close)
                among its other events; no known events -> post close
                The RV panel is NOT used to set any label (no look-ahead and
                the 2024-2025 hold-out stays unseen); it only enters the check
                below, on 2010-2023

Check (2010-2023): for every event the candidate days are d0 and the next
trading day d1; the RV-implied day is the one with the larger ln RV minus the
stock's median ln RV over trading days -30 .. -6 before d0. Reported:
agreement between the assigned and the RV-implied day, by time source.

Inputs  earnings_ibes_raw.csv, earnings_comp_raw.csv, trading_calendar.csv
        (project root), panel/rv_panel_final.parquet
Output  data/earnings_events.parquet, data/earnings_events_report.txt
Usage   python build_earnings_days.py
"""

import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
PANEL = os.path.join(BASE, "panel", "rv_panel_final.parquet")
OUT = os.path.join(BASE, "data", "earnings_events.parquet")
REPORT = os.path.join(BASE, "data", "earnings_events_report.txt")
MATCH_TOL = pd.Timedelta(days=15)
GAP_FLAG = 3                      # calendar days between the two sources
CLOSE = 16 * 3600                 # seconds after midnight, Eastern
# NYSE full-day closures in 2025, used only if the CRSP calendar from WRDS
# stops before 2025 (CRSP daily on the account ended 2024-12-31 at download)
NYSE_HOLIDAYS_2025 = ["2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17",
                      "2025-04-18", "2025-05-26", "2025-06-19", "2025-07-04",
                      "2025-09-01", "2025-11-27", "2025-12-25"]


def seconds(x):
    """anntims in seconds after midnight; NaN if missing or 00:00:00."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        s = float(x)
    elif isinstance(x, pd.Timedelta):
        s = x.total_seconds()
    else:
        s = str(x).strip()
        if " " in s:                       # "0 days 16:05:00" or a datetime
            s = s.split(" ")[-1]
        h, m, *sec = s.split(":")
        s = int(h) * 3600 + int(m) * 60 + (float(sec[0]) if sec else 0)
    return np.nan if s == 0 else s


def load():
    ib = pd.read_csv(os.path.join(BASE, "earnings_ibes_raw.csv"),
                     parse_dates=["pends", "anndats"])
    cp = pd.read_csv(os.path.join(BASE, "earnings_comp_raw.csv"),
                     parse_dates=["datadate", "rdq"])
    cal = pd.DatetimeIndex(pd.read_csv(os.path.join(BASE, "trading_calendar.csv"),
                                       parse_dates=["date"]).date.sort_values())
    if cal[-1] < pd.Timestamp("2025-12-31"):
        extra = pd.bdate_range(max(cal[-1] + pd.Timedelta(days=1),
                                   pd.Timestamp("2025-01-01")), "2025-12-31")
        extra = extra[~extra.isin(pd.DatetimeIndex(NYSE_HOLIDAYS_2025))]
        print(f"CRSP calendar ends {cal[-1].date()}; appended {len(extra)} "
              f"NYSE trading days for 2025")
        cal = cal.append(extra)
    for d in (ib, cp):
        d["permno"] = d.permno.astype(int)
    ib["secs"] = ib.anntims.map(seconds)
    return ib, cp, cal


def match(ib, cp):
    """Outer match of I/B/E/S and Compustat quarters on PERMNO and period end."""
    ib = ib.sort_values("pends").rename(columns={"pends": "fpe"})
    cp = cp.sort_values("datadate").rename(columns={"datadate": "fpe"})
    m = pd.merge_asof(ib, cp[["permno", "fpe", "rdq", "gvkey"]].assign(
                          fpe_comp=cp.fpe),
                      on="fpe", by="permno", direction="nearest",
                      tolerance=MATCH_TOL)
    # a Compustat quarter may be claimed twice; keep the closer I/B/E/S row
    m["dist"] = (m.fpe - m.fpe_comp).abs()
    dup = m.fpe_comp.notna() & m.duplicated(["permno", "fpe_comp"], keep=False)
    keep = ~dup | (m.dist == m.groupby(["permno", "fpe_comp"]).dist
                   .transform("min"))
    m.loc[~keep, ["rdq", "gvkey", "fpe_comp"]] = np.nan
    used = m.dropna(subset=["fpe_comp"]).set_index(["permno", "fpe_comp"]).index
    rest = cp[~cp.set_index(["permno", "fpe"]).index.isin(used)]
    rest = rest.assign(fpe_comp=rest.fpe)[["permno", "fpe", "fpe_comp", "rdq",
                                          "gvkey"]]
    return pd.concat([m.drop(columns="dist"), rest], ignore_index=True)


def assign(ev, cal):
    both = ev.anndats.notna() & ev.rdq.notna()
    ev["ann_date"] = ev.anndats.fillna(ev.rdq)
    ev["gap_days"] = (ev.anndats - ev.rdq).dt.days.abs()
    ev["date_source"] = np.select(
        [both & (ev.anndats == ev.rdq), both, ev.anndats.notna()],
        ["both", "ibes_differs", "ibes_only"], "comp_only")
    use_time = ev.anndats.notna() & (ev.ann_date == ev.anndats) & ev.secs.notna()
    ev["ann_time_secs"] = ev.secs.where(use_time)

    # timing class: pre (before 16:00) / post (16:00 or later)
    ev["timing"] = np.where(ev.ann_time_secs.isna(), None,
                            np.where(ev.ann_time_secs >= CLOSE, "post", "pre"))
    ev["time_source"] = np.where(ev.timing.notna(), "ibes", None)
    modal = ev.dropna(subset=["timing"]).groupby("permno").timing.agg(
        lambda s: s.value_counts().idxmax())
    miss = ev.timing.isna()
    ev.loc[miss, "timing"] = ev.loc[miss, "permno"].map(modal)
    ev.loc[miss & ev.timing.notna(), "time_source"] = "modal"
    miss = ev.timing.isna()
    ev.loc[miss, ["timing", "time_source"]] = ["post", "default"]

    cal = cal.values
    pos = cal.searchsorted(ev.ann_date.values)                 # d0
    on_trading = (pos < len(cal)) & (cal[np.minimum(pos, len(cal) - 1)]
                                     == ev.ann_date.values)
    shift = ((ev.timing == "post") & on_trading).astype(int).values
    ev["d0"] = [cal[p] if p < len(cal) else pd.NaT for p in pos]
    ep = pos + shift
    ev["event_day"] = [cal[p] if p < len(cal) else pd.NaT for p in ep]
    ev["d1"] = [cal[p + 1] if p + 1 < len(cal) else pd.NaT for p in pos]
    return ev


def rv_check(ev):
    """RV-implied day (d0 or d1) on 2010-2023; diagnostic only."""
    p = pd.read_parquet(PANEL, columns=["permno", "ticker", "date", "logrv"])
    lr = p.pivot(index="date", columns="permno", values="logrv").sort_index()
    base = lr.shift(6).rolling(25, min_periods=20).median()   # days -30 .. -6
    ab = (lr - base).stack().rename("ab")
    e = ev.dropna(subset=["d0", "d1"])
    e = e[e.d1 <= lr.index[-1]]
    a0 = ab.reindex(pd.MultiIndex.from_arrays([e.d0, e.permno])).values
    a1 = ab.reindex(pd.MultiIndex.from_arrays([e.d1, e.permno])).values
    implied = pd.Series(np.where(a1 > a0, e.d1, e.d0), index=e.index)
    ok = np.isfinite(a0) & np.isfinite(a1)
    ev["rv_implied_day"] = implied.where(ok)
    ev["rv_agrees"] = (ev.rv_implied_day == ev.event_day).where(
        ev.rv_implied_day.notna())
    ev["ab_logrv_event"] = np.nan
    i = ev.index[ev.rv_implied_day.notna()]
    ev.loc[i, "ab_logrv_event"] = ab.reindex(pd.MultiIndex.from_arrays(
        [ev.loc[i, "event_day"], ev.loc[i, "permno"]])).values
    return ev, p.drop_duplicates("permno").set_index("permno").ticker


def main():
    ib, cp, cal = load()
    ev = assign(match(ib, cp), cal)
    ev, tick = rv_check(ev)
    ev["ticker"] = ev.permno.map(tick)
    ev = ev.dropna(subset=["event_day"]).sort_values(["permno", "event_day"])
    # two quarters landing on one day would be a matching error
    dup = ev.duplicated(["permno", "event_day"], keep=False)

    cols = ["permno", "ticker", "fpe", "anndats", "rdq", "ann_date",
            "date_source", "gap_days", "ann_time_secs", "timing", "time_source",
            "event_day", "rv_implied_day", "rv_agrees", "ab_logrv_event"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ev[cols].to_parquet(OUT, index=False)

    L = [f"Events: {len(ev)} ({ev.permno.nunique()} stocks, "
         f"{ev.event_day.min().date()} .. {ev.event_day.max().date()})",
         "", "Events per year:",
         ev.event_day.dt.year.value_counts().sort_index().to_string(),
         "", "Date source:", ev.date_source.value_counts().to_string(),
         "", "Time source x timing:",
         pd.crosstab(ev.time_source, ev.timing).to_string(),
         "", "RV check 2010-2023 (share of events whose assigned day has the "
         "larger abnormal ln RV of d0, d1):",
         ev.dropna(subset=["rv_agrees"]).groupby(["time_source", "timing"])
           .rv_agrees.agg(["mean", "size"]).round(3).to_string(),
         "", "Mean abnormal ln RV on the event day by time source:",
         ev.groupby("time_source").ab_logrv_event.mean().round(3).to_string()]
    big = ev[ev.gap_days > GAP_FLAG]
    L += ["", f"Source gap > {GAP_FLAG} days ({len(big)}; the I/B/E/S date is used):",
          big[["ticker", "fpe", "anndats", "rdq", "gap_days"]].to_string(index=False)
          if len(big) else "none"]
    L += ["", f"Two events on one day ({dup.sum()} rows):",
          ev[dup][["ticker", "fpe", "event_day"]].to_string(index=False)
          if dup.any() else "none"]
    n = ev.groupby([ev.ticker, ev.event_day.dt.year]).size().unstack(fill_value=0)
    thin = n[(n.loc[:, n.columns <= 2023] < 4).any(axis=1)]
    L += ["", f"Stocks with fewer than 4 events in a sample year ({len(thin)}):",
          thin.to_string() if len(thin) else "none"]
    txt = "\n".join(L)
    print(txt)
    with open(REPORT, "w") as f:
        f.write(txt + "\n")
    print(f"\nSaved {os.path.relpath(OUT, BASE)} and "
          f"{os.path.relpath(REPORT, BASE)}")


if __name__ == "__main__":
    main()
