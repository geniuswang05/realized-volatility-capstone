"""
build_fomc.py
-------------
FOMC events for row C (decided 2026-11-28, see PROJECT_OUTLINE decision log).

Source: Federal Reserve meeting calendars, entered by hand in
data/fomc_meetings.csv (one row per meeting, conference call or notation vote,
2010-2025, labels as on the Fed pages). The listings as retrieved are kept in
data/fomc_raw/fed_calendar_2010_2025.json; every hand-entered date is checked
against them here.

Rules
    event day     the statement day (last day of the meeting). Statements come
                  out at 14:15 ET (until 2012) or 14:00 ET (from 2013), inside
                  the open-to-close RV window, so the event day is that day.
                  Meeting first days and minutes releases are not events
    scheduled     meetings on the published schedule. These are the only FOMC
                  inputs a model may treat as known in advance. The schedule is
                  taken as published ex ante: the 2020-03-17/18 meeting,
                  cancelled after the 03-15 emergency cut, stays an event day
                  (held = False)
    unscheduled   conference calls, unscheduled meetings and notation votes
                  with a public statement; event day = first trading day on or
                  after the statement date (a Sunday statement -> Monday).
                  Flagged for analysis only, never a known-future input.
                  Calls / votes without a statement are listed but get no day

Check (2010-2023): mean abnormal ln RV around the event days, abnormal = ln RV
minus the stock's median ln RV over trading days -30 .. -6 (as for earnings),
stock-days that are earnings event days excluded.

Inputs  data/fomc_meetings.csv, data/fomc_raw/fed_calendar_2010_2025.json,
        trading_calendar.csv, data/earnings_events.parquet,
        panel/rv_panel_final.parquet
Output  data/fomc_events.parquet (one row per event day), data/fomc_report.txt
Usage   python build_fomc.py
"""

import json
import os
import re

import numpy as np
import pandas as pd

from build_earnings_days import NYSE_HOLIDAYS_2025

BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, "data")
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], 1)}
ABBR = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6, "Jul": 7,
        "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}


def calendar():
    cal = pd.DatetimeIndex(pd.read_csv(os.path.join(BASE, "trading_calendar.csv"),
                                       parse_dates=["date"]).date.sort_values())
    if cal[-1] < pd.Timestamp("2025-12-31"):
        extra = pd.bdate_range(max(cal[-1] + pd.Timedelta(days=1),
                                   pd.Timestamp("2025-01-01")), "2025-12-31")
        cal = cal.append(extra[~extra.isin(pd.DatetimeIndex(NYSE_HOLIDAYS_2025))])
    return cal


def parse_span(year, month_txt, days_txt):
    """('2013', 'April/May', '30-1') -> (2013-04-30, 2013-05-01)."""
    months = [MONTHS.get(m) or ABBR[m[:3]] for m in re.split(r"[/-]", month_txt)]
    d = [int(x) for x in re.findall(r"\d+", days_txt)]
    m1, m2 = months[0], months[-1]
    first = pd.Timestamp(int(year), m1, d[0])
    last = pd.Timestamp(int(year), m2, d[-1]) if len(d) > 1 else first
    return first, last


def raw_spans():
    raw = json.load(open(os.path.join(D, "fomc_raw", "fed_calendar_2010_2025.json")))
    rows = []
    for lab in raw["historical_labels"]:          # "July 31-August 1 Meeting - 2012"
        year = lab[-4:]
        m = re.match(r"([A-Za-z/]+) (\d+)(?:-([A-Za-z]+ )?(\d+))?", lab)
        mon1, d1, mon2, d2 = m.groups()
        month_txt = mon1 + ("/" + mon2.strip() if mon2 else "")
        days_txt = d1 + ("-" + d2 if d2 else "")
        f, l = parse_span(year, month_txt, days_txt)
        rows.append(dict(label=lab, first_raw=f, last_raw=l))
    for r in raw["recent"]:                       # "2024 | Apr/May | 30-1"
        year, month_txt, days_txt = [x.strip() for x in r.split("|")]
        f, l = parse_span(year, month_txt, days_txt.split(" ")[0].rstrip("*"))
        rows.append(dict(label=r, first_raw=f, last_raw=l))
    return pd.DataFrame(rows)


def check_against_raw(m):
    """Every hand-entered first day (and statement day of scheduled meetings)
    must match the Fed listing."""
    raw = raw_spans()
    assert len(raw) == len(m), f"{len(raw)} raw entries vs {len(m)} rows"
    hist = raw[~raw.label.str.contains(r"\|")].set_index("label")
    bad = []
    for _, r in m.iterrows():
        if r.label in hist.index:
            f, l = hist.loc[r.label, ["first_raw", "last_raw"]]
        else:
            hit = raw[raw.first_raw == r.first_day]
            if len(hit) != 1:
                bad.append(r.label); continue
            f, l = hit.iloc[0][["first_raw", "last_raw"]]
        if f != r.first_day:
            bad.append(r.label)
        if r.kind.startswith("scheduled") and l != r.statement_date:
            bad.append(r.label)
    assert not bad, f"dates differ from the Fed listing: {bad}"
    return len(m)


def build():
    m = pd.read_csv(os.path.join(D, "fomc_meetings.csv"),
                    parse_dates=["first_day", "statement_date"])
    n_checked = check_against_raw(m)
    cal = calendar()
    ev = m[m.statement_date.notna()].copy()
    pos = cal.searchsorted(ev.statement_date)
    ev["event_day"] = cal[pos]
    sched = ev.kind.str.startswith("scheduled")
    # a scheduled statement day must itself be a trading day
    assert (ev.event_day[sched] == ev.statement_date[sched]).all()
    ev["scheduled"] = sched
    ev["held"] = ev.kind != "scheduled_cancelled"
    ev = ev[["event_day", "scheduled", "held", "statement_date", "first_day",
             "label", "note"]].sort_values("event_day").reset_index(drop=True)
    assert not ev.event_day.duplicated().any()
    per_year = ev[ev.scheduled].groupby(ev.event_day.dt.year).size()
    assert (per_year == 8).all(), per_year
    return m, ev, n_checked


def rv_check(ev):
    p = pd.read_parquet(os.path.join(BASE, "panel", "rv_panel_final.parquet"),
                        columns=["ticker", "date", "logrv"])
    lr = p.pivot(index="date", columns="ticker", values="logrv").sort_index()
    base = lr.shift(6).rolling(25, min_periods=20).median()   # days -30 .. -6
    ab = lr - base
    earn = pd.read_parquet(os.path.join(D, "earnings_events.parquet"))
    tk_col = "ticker" if "ticker" in earn.columns else None
    if tk_col:
        e = earn[["ticker", "event_day"]].drop_duplicates()
        e = e[e.event_day.isin(ab.index) & e.ticker.isin(ab.columns)]
        for t, g in e.groupby("ticker"):
            ab.loc[g.event_day, t] = np.nan           # drop earnings stock-days
    idx = ab.index
    out = []
    for lab, sel in [("scheduled, held", ev.scheduled & ev.held),
                     ("scheduled, cancelled", ev.scheduled & ~ev.held),
                     ("unscheduled, statement", ~ev.scheduled)]:
        days = ev.event_day[sel]
        days = days[days.isin(idx)]
        row = dict(group=lab, n=len(days))
        for k in (-1, 0, 1):
            pos = idx.get_indexer(days) + k
            pos = pos[(pos >= 0) & (pos < len(idx))]
            row[f"d{k:+d}"] = np.nanmean(ab.iloc[pos].mean(axis=1))
        out.append(row)
    allday = np.nanmean(ab.mean(axis=1))
    return pd.DataFrame(out), allday, tk_col is not None


def main():
    m, ev, n_checked = build()
    ev.to_parquet(os.path.join(D, "fomc_events.parquet"), index=False)
    chk, allday, earn_ok = rv_check(ev)
    lines = [f"FOMC events 2010-2025 from data/fomc_meetings.csv "
             f"({len(m)} calendar entries, all {n_checked} checked against the "
             f"Fed listing)", "",
             "Event days by type and year:",
             ev.assign(year=ev.event_day.dt.year,
                       type=np.where(ev.scheduled, np.where(ev.held, "scheduled",
                                     "sched_cancelled"), "unscheduled"))
               .pivot_table(index="year", columns="type", values="label",
                            aggfunc="count", fill_value=0).to_string(), "",
             "Weekday of scheduled event days:",
             ev[ev.scheduled].event_day.dt.day_name().value_counts().to_string(), "",
             "Unscheduled with a statement / cancelled:",
             ev[~ev.scheduled | ~ev.held][["event_day", "statement_date", "label",
                                            "note"]].to_string(index=False), "",
             "Without a statement (no event day): " + ", ".join(
                 m[m.statement_date.isna() & ~m.kind.str.startswith("scheduled")]
                 .label.str.replace(r" \(.*\)| Conference Call| Meeting", "",
                                    regex=True)), "",
             "RV check 2010-2023: mean abnormal ln RV (ln RV minus the stock's "
             "median over days -30..-6), cross-section mean, then mean over "
             "events" + ("; earnings stock-days excluded" if earn_ok else ""),
             chk.round(3).to_string(index=False),
             f"all days: {allday:.3f}"]
    txt = "\n".join(lines)
    open(os.path.join(D, "fomc_report.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"\nSaved data/fomc_events.parquet ({len(ev)} event days)")


if __name__ == "__main__":
    main()
