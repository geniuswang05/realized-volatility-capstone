"""
build_taq_symbols.py
--------------------
PERMNO -> TAQ symbol map, by date, for the stocks in sp500_universe_final.csv.

TAQ identifies a security only by (sym_root, sym_suffix) on a given day, and
symbols change (e.g. Google class A: GOOG until 2014-04-02, GOOGL after; from
2014-04-03 "GOOG" is the class C share, a different PERMNO). So every RV query
must use the symbol valid on that date.

Steps
    1. Main source   WRDS CRSP-TAQ link table (CUSIP-based, daily), found
                     automatically in the WRDS libraries
    2. Cross-check   CRSP name history (crsp.dsenames): ticker valid on each date
    3. Combine       link table where it has a row; CRSP ticker otherwise;
                     every date where the two disagree is listed in the report.
                     Stretches with no link row are looked up in TAQ as both
                     TICKER and TICKE + suffix R (5-letter NASDAQ class tickers
                     are stored split, e.g. CMCSA -> CMCS + A, GOOGL -> GOOG + L)
    4. Verify        on check dates (first trading day of each quarter + the
                     last day before / first day after every symbol change),
                     the mapped symbol must have trades in TAQ and its median
                     price in 15:55-16:00 must be within 2% of the CRSP close

Outputs (in this folder)
    taq_symbol_map.csv       permno, sym_root, sym_suffix, start_date,
                             end_date, n_days, source
    taq_symbol_checks.csv    one row per permno x check date
    taq_symbol_report.txt    what was used, disagreements, failed checks

Run on WRDS JupyterHub, in the folder that holds sp500_universe_final.csv:
    python build_taq_symbols.py
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import wrds

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_FROM, SAMPLE_TO = "2010-01-01", "2023-12-31"
PRICE_TOL = 0.02          # |TAQ close / CRSP close - 1| allowed on check dates
MIN_TRADES = 100          # a large cap has thousands of trades per day


def log(msg, lines):
    print(msg, flush=True)
    lines.append(msg)


# ──────────────────────────────────────────
# 1. WRDS CRSP-TAQ link table
# ──────────────────────────────────────────

def find_link_table(db, lines):
    """Search WRDS libraries for a daily CRSP-TAQ (millisecond) link table."""
    libs = [l for l in db.list_libraries()
            if "taq" in l.lower() and ("link" in l.lower() or "wrdsapps" in l.lower())]
    libs += [l for l in db.list_libraries() if l.lower() == "wrdsapps"]
    tried = []
    for lib in dict.fromkeys(libs):
        try:
            tables = db.list_tables(library=lib)
        except Exception:
            continue
        # prefer the all-years table over per-year pieces (names with digits)
        tables = sorted(tables, key=lambda t: (any(c.isdigit() for c in t), t))
        for t in tables:
            if "link" not in t.lower() and "clink" not in t.lower():
                continue
            try:
                cols = set(db.describe_table(lib, t)["name"].str.lower())
            except Exception:
                continue
            tried.append(f"{lib}.{t}")
            if {"permno", "date", "sym_root"} <= cols:
                log(f"Link table: {lib}.{t}  (columns: {sorted(cols)})", lines)
                return lib, t, cols
    log(f"WARNING no daily CRSP-TAQ link table found (looked at {tried or libs});"
        f" falling back to CRSP names only", lines)
    return None


def load_link(db, found, plist, lines):
    lib, t, cols = found
    extra = ", match_lvl" if "match_lvl" in cols else ""
    sfx = "coalesce(sym_suffix, '')" if "sym_suffix" in cols else "''"
    link = db.raw_sql(f"""
        select permno, date, sym_root, {sfx} as sym_suffix{extra}
        from {lib}.{t}
        where permno in ({plist}) and date between '{SAMPLE_FROM}' and '{SAMPLE_TO}'
    """, date_cols=["date"])
    link["permno"] = link.permno.astype(int)
    link["sym_root"] = link.sym_root.str.strip()
    link["sym_suffix"] = link.sym_suffix.fillna("").str.strip()
    if len(link):
        log(f"  link rows: {len(link):,}; dates {link.date.min().date()} .. "
            f"{link.date.max().date()}", lines)
    return link


# ──────────────────────────────────────────
# 2. CRSP ticker on every trading day
# ──────────────────────────────────────────

def crsp_daily_ticker(db, plist, days):
    names = db.raw_sql(f"""
        select permno, namedt, nameendt, ticker
        from crsp.dsenames where permno in ({plist})
    """, date_cols=["namedt", "nameendt"])
    names["permno"] = names.permno.astype(int)
    names["ticker"] = names.ticker.fillna("").str.strip()
    grid = pd.MultiIndex.from_product([names.permno.unique(), days],
                                      names=["permno", "date"]).to_frame(index=False)
    out = pd.merge_asof(grid.sort_values("date"), names.sort_values("namedt"),
                        left_on="date", right_on="namedt", by="permno")
    out["ticker"] = out.ticker.fillna("")
    out.loc[out.date > out.nameendt, "ticker"] = ""
    return out[["permno", "date", "ticker"]]


# ──────────────────────────────────────────
# 3. combine
# ──────────────────────────────────────────

def pick_link_symbol(link, crsp):
    """One link symbol per permno-date: prefer = CRSP ticker, then no suffix,
    then best (lowest) match level."""
    if link.empty:
        return link
    l = link.merge(crsp, on=["permno", "date"], how="left")
    l["pref_ticker"] = (l.sym_root != l.ticker).astype(int)
    l["pref_suffix"] = (l.sym_suffix != "").astype(int)
    order = ["pref_ticker", "pref_suffix"] + (["match_lvl"] if "match_lvl" in l else [])
    cnt = (l.groupby(["permno", "date"]).size()
             .rename("n_link_candidates").reset_index())
    l = (l.sort_values(["permno", "date"] + order)
          .drop_duplicates(["permno", "date"])
          .merge(cnt, on=["permno", "date"]))
    return l[["permno", "date", "sym_root", "sym_suffix", "n_link_candidates"]]


def segments(daily):
    """Compress daily (permno, date, sym_root, sym_suffix, source) into runs."""
    d = daily.sort_values(["permno", "date"]).copy()
    key = d.sym_root + "|" + d.sym_suffix + "|" + d.source
    brk = (key != key.groupby(d.permno).shift()) | (d.permno != d.permno.shift())
    d["seg"] = brk.cumsum()
    return (d.groupby("seg")
             .agg(permno=("permno", "first"), sym_root=("sym_root", "first"),
                  sym_suffix=("sym_suffix", "first"), source=("source", "first"),
                  start_date=("date", "min"), end_date=("date", "max"),
                  n_days=("date", "size"))
             .reset_index(drop=True))


def taq_day(db, d, roots):
    """Trades per (sym_root, sym_suffix) on one day for the given roots."""
    rl = ",".join(f"'{r}'" for r in sorted(set(roots)))
    got = db.raw_sql(f"""
        select sym_root, coalesce(sym_suffix, '') as sym_suffix,
               count(*) as n_trades,
               percentile_cont(0.5) within group (order by price)
                   filter (where time_m >= '15:55:00') as taq_close,
               percentile_cont(0.5) within group (order by price)
                   as taq_median
        from taqm_{d.year}.ctm_{d.year}
        where date = '{d.date()}' and sym_root in ({rl})
          and time_m between '09:30:00' and '16:00:00' and price > 0
        group by 1, 2
    """)
    got["sym_suffix"] = got.sym_suffix.fillna("").str.strip()
    got["sym_root"] = got.sym_root.str.strip()
    return got


def resolve_crsp_only(db, daily, segs, lines):
    """
    Stretches with no link-table symbol use the CRSP ticker, which is not
    always how TAQ stores the symbol: 5-letter NASDAQ class tickers are split
    into root + suffix (CMCSA -> CMCS + A, GOOGL -> GOOG + L). For each such
    stretch, look up both forms in TAQ on its middle day and keep the one that
    trades at the CRSP price.
    """
    todo = segs[segs.source == "crsp"]
    if todo.empty:
        return daily
    log(f"\nResolving {len(todo)} stretch(es) without a link-table symbol:", lines)
    daily = daily.copy()
    for _, s in todo.iterrows():
        in_seg = ((daily.permno == s.permno) & (daily.date >= s.start_date)
                  & (daily.date <= s.end_date))
        seg_days = daily.loc[in_seg, "date"].sort_values()
        d = seg_days.iloc[len(seg_days) // 2]
        t = s.sym_root
        cands = [(t, "")] + ([(t[:-1], t[-1])] if len(t) >= 4 else [])
        got = taq_day(db, d, [c[0] for c in cands])
        close = db.raw_sql(f"""select abs(prc) as p from crsp.dsf
                               where permno = {s.permno} and date = '{d.date()}'""")
        close = float(close.iloc[0, -1]) if len(close) else np.nan
        got["vs_crsp"] = (got.taq_median / close).round(4)
        log(f"  permno {s.permno} CRSP ticker {t}, {s.start_date.date()}.."
            f"{s.end_date.date()} ({s.n_days} days); TAQ on {d.date()} "
            f"(CRSP close {close}):\n"
            + (got.to_string(index=False) if len(got) else "    no trades"), lines)
        pick = None
        for root, sfx in cands:
            r = got[(got.sym_root == root) & (got.sym_suffix == sfx)]
            if len(r) and r.n_trades.iloc[0] >= MIN_TRADES and \
                    abs(r.vs_crsp.iloc[0] - 1) <= 2.5 * PRICE_TOL:
                pick = (root, sfx)
                break
        if pick is None:
            log(f"  WARNING permno {s.permno}: no TAQ symbol found, left as {t}", lines)
            continue
        daily.loc[in_seg, ["sym_root", "sym_suffix"]] = pick
        daily.loc[in_seg, "source"] = "crsp+taq_probe"
        log(f"  -> using sym_root={pick[0]!r}, sym_suffix={pick[1]!r}", lines)
    return daily


# ──────────────────────────────────────────
# 4. verify against TAQ trades and CRSP prices
# ──────────────────────────────────────────

def check_dates(days, segs, every_months):
    s = pd.Series(days)
    first_of_q = s.groupby([s.dt.year, (s.dt.month - 1) // every_months]).min()
    dts = set(first_of_q)
    for p, g in segs.groupby("permno"):
        if len(g) > 1:                       # symbol changes: both sides
            dts |= set(g.start_date) | set(g.end_date)
    return sorted(dts)


def verify(db, daily, dates, plist, lines):
    px = db.raw_sql(f"""
        select permno, date, abs(prc) as crsp_close from crsp.dsf
        where permno in ({plist}) and date in ({",".join(f"'{d.date()}'" for d in dates)})
    """, date_cols=["date"])
    px["permno"] = px.permno.astype(int)
    rows, t0 = [], time.time()
    for i, d in enumerate(dates, 1):
        exp = daily[daily.date == d]
        got = taq_day(db, d, exp.sym_root)
        m = exp.merge(got, on=["sym_root", "sym_suffix"], how="left")
        m["date"] = d
        rows.append(m)
        if i % 10 == 0 or i == len(dates):
            print(f"  checked {i}/{len(dates)} dates ({time.time() - t0:.0f}s)",
                  flush=True)
    chk = pd.concat(rows, ignore_index=True).merge(px, on=["permno", "date"], how="left")
    chk["n_trades"] = chk.n_trades.fillna(0).astype(int)
    chk["px_ratio"] = chk.taq_close / chk.crsp_close
    # half days (13:00 close) have no 15:55-16:00 trades: fall back to the
    # day's median price with a wider tolerance
    med_ok = (chk.taq_median / chk.crsp_close - 1).abs() <= 2.5 * PRICE_TOL
    px_ok = np.where(chk.taq_close.notna(),
                     (chk.px_ratio - 1).abs() <= PRICE_TOL, med_ok)
    chk["ok"] = (chk.n_trades >= MIN_TRADES) & px_ok
    return chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=None)
    ap.add_argument("--check-every-months", type=int, default=3,
                    help="spacing of routine check dates (1 = monthly)")
    args = ap.parse_args()
    lines = []
    db = wrds.Connection(wrds_username=args.user)

    uni = pd.read_csv(os.path.join(HERE, "sp500_universe_final.csv"))
    uni["permno"] = uni.permno.astype(int)
    plist = ",".join(map(str, uni.permno))
    days = pd.DatetimeIndex(db.raw_sql(f"""
        select date from crsp.dsi where date between '{SAMPLE_FROM}' and '{SAMPLE_TO}'
        order by date""", date_cols=["date"]).date)
    log(f"Universe: {len(uni)} PERMNOs; {len(days)} trading days "
        f"{days[0].date()} .. {days[-1].date()}", lines)

    # 1-2
    found = find_link_table(db, lines)
    link = load_link(db, found, plist, lines) if found else pd.DataFrame(
        columns=["permno", "date", "sym_root", "sym_suffix"])
    crsp = crsp_daily_ticker(db, plist, days)
    link1 = pick_link_symbol(link, crsp)

    # 3
    daily = crsp.merge(link1, on=["permno", "date"], how="left")
    has_link = daily.sym_root.notna()
    daily["source"] = np.where(has_link, "link", "crsp")
    daily["sym_suffix"] = daily.sym_suffix.where(has_link, "")
    daily["sym_root"] = daily.sym_root.where(has_link, daily.ticker)
    agree = has_link & (daily.sym_root == daily.ticker) & (daily.sym_suffix == "")
    daily.loc[agree, "source"] = "link=crsp"

    dis = daily[has_link & ~agree]
    log(f"\nPermno-days: {len(daily):,}; link=crsp {agree.sum():,}; "
        f"link only/different {len(dis):,}; crsp only {(~has_link).sum():,}", lines)
    if len(dis):
        s = (dis.groupby(["permno", "ticker", "sym_root", "sym_suffix"])
                .date.agg(["min", "max", "size"]).reset_index())
        log("Link table disagrees with CRSP ticker (link symbol used):\n"
            + s.to_string(index=False), lines)
    empty = daily[daily.sym_root == ""]
    if len(empty):
        log(f"WARNING {len(empty)} permno-days with no symbol from either source:\n"
            + empty.groupby("permno").date.agg(["min", "max", "size"]).to_string(), lines)
    if "n_link_candidates" in daily and (daily.n_link_candidates > 1).any():
        n = int((daily.n_link_candidates > 1).sum())
        log(f"Note: {n} permno-days had several link symbols; picked the one "
            f"equal to the CRSP ticker / without suffix", lines)

    segs = segments(daily[daily.sym_root != ""])
    daily = resolve_crsp_only(db, daily, segs, lines)
    segs = segments(daily[daily.sym_root != ""])
    segs = segs.merge(uni[["permno", "ticker_2009", "comnam_2009"]], on="permno")
    changed = segs.groupby("permno").filter(
        lambda g: (g.sym_root + g.sym_suffix).nunique() > 1)
    log("\nSymbol changes within the sample:\n" + (changed[
        ["ticker_2009", "sym_root", "sym_suffix", "start_date", "end_date",
         "n_days", "source"]].to_string(index=False) if len(changed) else "  none"),
        lines)

    # 4
    dates = check_dates(days, segs, args.check_every_months)
    log(f"\nVerifying {len(dates)} check dates against TAQ trades ...", lines)
    chk = verify(db, daily[daily.sym_root != ""], dates, plist, lines)
    bad = chk[~chk.ok]
    log(f"Checks: {len(chk):,} permno-dates, {chk.ok.sum():,} ok, {len(bad):,} failed", lines)
    if len(bad):
        log("Failed checks:\n" + bad[["permno", "date", "sym_root", "sym_suffix",
            "n_trades", "taq_close", "taq_median", "crsp_close", "px_ratio"]]
            .round(4).to_string(index=False), lines)

    cols = ["permno", "ticker_2009", "sym_root", "sym_suffix", "start_date",
            "end_date", "n_days", "source", "comnam_2009"]
    segs[cols].to_csv(os.path.join(HERE, "taq_symbol_map.csv"), index=False)
    chk.to_csv(os.path.join(HERE, "taq_symbol_checks.csv"), index=False)
    with open(os.path.join(HERE, "taq_symbol_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nWrote taq_symbol_map.csv, taq_symbol_checks.csv, taq_symbol_report.txt")
    db.close()


if __name__ == "__main__":
    main()
