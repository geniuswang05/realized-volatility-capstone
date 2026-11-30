"""
compute_rv_wrds.py
------------------
Daily 5-minute realized variance (RV), bipower variation (BV) and jump
component (J) for the stocks in taq_symbol_map.csv, computed on the WRDS
server; only daily results are downloaded.

Trade cleaning (decided 2026-10-01; all filters run inside the SQL query):
    window       09:30:00 <= time <= 16:00:00, price > 0, size > 0
    correction   tr_corr = '00' (never corrected / cancelled / in error)
    venue        ex <> 'D' (drop FINRA TRF off-exchange reports)
    condition    every code in tr_scond is blank, '@', 'E' or 'F'
                 (BNHLS 2009 rule T2; drops late / out-of-sequence reports,
                 average-price and derivatively priced trades, odd lots,
                 auction and official open/close prints)
    CRSP band    price within [0.99 x CRSP daily low, 1.01 x CRSP daily high]
    outliers     |price - median of its 5-min window| <= 10 x the window's
                 mean absolute deviation (floor: one tick, $0.01)

Grid (decided 2026-10-01)
    points       9:30, 9:35, ..., 16:00 (79 points, 78 returns); on half
                 trading days the grid ends at 13:00 (43 points, 42 returns)
    price        9:30 = first clean trade of the day; every later point =
                 last clean trade at or before it (median price if several
                 trades share that last timestamp); an empty 5-minute window
                 carries the previous price forward (zero return), so a move
                 across a trading halt counts in the interval after it
    half days    the NYSE early-close (13:00) calendar, EARLY_CLOSES below
                 (decided 2026-11-03; replaces a per-stock rule, < 2% of clean
                 trades after 13:00, that flipped when the cleaning changed).
                 All US equity venues close at 13:00 on these days; prints
                 stamped after the close are ignored, as after 16:00 on normal
                 days. Single-stock halts are listed by --combine instead

Daily measures
    RV = sum r_i^2      BV = (pi/2) sum |r_i||r_{i-1}|      J = max(RV - BV, 0)

From CRSP (stored separately, never added into RV)
    r_oc = ln(close / open)     r_cc = ln(1 + ret)     r_on = r_cc - r_oc
    (splits and dividends happen overnight, so they fall into r_on)

Outputs (folder rv_out/)
    chunks/, grid/            one file per stock-month (resumable)
    crsp_daily.parquet, jobs_log.csv
    after --combine:
      rv_daily.parquet        one row per stock-day: RV, BV, J, filter counts
      rv_panel.parquet        rv_daily + CRSP returns (r_oc, r_on, r_cc)
      rv_grid_prices.parquet  the 79 grid prices per stock-day
      rv_report.txt           coverage, share removed by each rule, extreme days

Run on WRDS JupyterHub, in the folder that holds taq_symbol_map.csv:
    python compute_rv_wrds.py --test             # 2020, 9 stocks: timing + checks
    python compute_rv_wrds.py                    # full 2010-2023 run (resumable)
    python compute_rv_wrds.py --combine          # merge into the final files
If worker processes cannot connect (they would need a password), use
    python compute_rv_wrds.py --test --workers 1
For long runs: nohup python compute_rv_wrds.py > rv_run.log 2>&1 &
Stock-months computed before the half-day calendar (2026-11-03) are brought in
line with it, after the main run has finished, by
    python compute_rv_wrds.py --fix-halfdays     # deletes and recomputes those
Sensitivity variants (write to rv_out_<tag>/):
    python compute_rv_wrds.py --test --tag keeptrf --keep-trf
    python compute_rv_wrds.py --test --tag allcond --keep-all-cond
    python compute_rv_wrds.py --test --tag nooutlier --no-outlier
"""

import argparse
import getpass
import glob
import os
import time
import traceback
from multiprocessing import Pool

import warnings

import numpy as np
import pandas as pd

# pandas on WRDS prints spurious copy-on-write FutureWarnings; results unaffected
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
YEARS = range(2010, 2024)
K_FULL, K_HALF = 78, 42
# NYSE early closes (13:00), 2010-2025; checked against pandas_market_calendars
# (identical, 34 dates). Christmas Eve 2010 and 2021 and July 3 2015 and 2020
# were full holidays (the observed Christmas / Independence Day), not half days.
EARLY_CLOSES = frozenset(pd.to_datetime([
    "2010-11-26", "2011-11-25",
    "2012-07-03", "2012-11-23", "2012-12-24",
    "2013-07-03", "2013-11-29", "2013-12-24",
    "2014-07-03", "2014-11-28", "2014-12-24",
    "2015-11-27", "2015-12-24", "2016-11-25",
    "2017-07-03", "2017-11-24",
    "2018-07-03", "2018-11-23", "2018-12-24",
    "2019-07-03", "2019-11-29", "2019-12-24",
    "2020-11-27", "2020-12-24", "2021-11-26", "2022-11-25",
    "2023-07-03", "2023-11-24",
    "2024-07-03", "2024-11-29", "2024-12-24",
    "2025-07-03", "2025-11-28", "2025-12-24",
]))
# 2020 test set: the 8 stocks shared with the old 10-stock panel, plus CMCSA
# (stored in TAQ as root + suffix)
TEST_PERMNOS = [14593, 90319, 22111, 47896, 10107, 48725, 55976, 11850, 89525]

_DB = None   # one WRDS connection per worker process


def connect(user=None):
    global _DB
    if _DB is None:
        import wrds
        _DB = wrds.Connection(wrds_username=user)
    return _DB


# ──────────────────────────────────────────
# SQL: clean trades and reduce them to grid prices on the server
# ──────────────────────────────────────────

def _num(x):
    return "cast(null as double precision)" if pd.isna(x) else repr(float(x))


def chunk_sql(year, permno, root, sfx, d0, d1, opt, band=()):
    """
    One query per stock and date range; returns, per day, the grid prices
    (g = 1..78: last clean trade in each 5-minute window; g = -1: first clean
    trade) and the trade counts left after each filter.

    Written with window functions rather than joins back to aggregates: the
    columnar TAQ tables give the planner no row estimates, so such joins become
    nested loops whose cost grows with the square of the rows in the range.
    band: [(date, crsp_low, crsp_high), ...] passed in as literals so the query
    never touches the (large) CRSP table.
    """
    rows = ", ".join(
        f"(date '{d:%Y-%m-%d}', {_num(lo)}, {_num(hi)})" for d, lo, hi in band
    ) or "(date '1900-01-01', cast(null as double precision), cast(null as double precision))"
    ok_ex = "true" if opt["keep_trf"] else "(coalesce(t.ex, '') <> 'D')"
    ok_cond = ("true" if opt["keep_all_cond"]
               else "(translate(coalesce(t.tr_scond, ''), '@EF ', '') = '')")
    keep = "true" if opt["no_outlier"] else "ad <= 10 * greatest(mad, 0.01)"
    return f"""
    with raw as (
        select t.date, t.time_m, t.price,
               date_part('hour', t.time_m) * 3600 + date_part('minute', t.time_m) * 60
                 + date_part('microseconds', t.time_m) / 1e6 - 34200 as sec,
               (t.tr_corr = '00') as ok_corr,
               {ok_ex} as ok_ex,
               {ok_cond} as ok_cond,
               (d.bidlo is null or d.bidlo <= 0 or d.askhi <= 0 or
                t.price between d.bidlo * 0.99 and d.askhi * 1.01) as ok_crsp
        from taqm_{year}.ctm_{year} t
        left join (values {rows}) as d(date, bidlo, askhi) on d.date = t.date
        where t.date between '{d0}' and '{d1}'
          and t.sym_root = '{root}' and coalesce(t.sym_suffix, '') = '{sfx}'
          and t.time_m between time '09:30:00' and time '16:00:00'
          and t.price > 0 and t.size > 0
    ),
    f as (select date, time_m, price, sec,
                 cast(least(floor(sec / 300), 77) as integer) as win,
                 case when sec <= 0 then 0 else cast(ceil(sec / 300) as integer) end as g
          from raw where ok_corr and ok_ex and ok_cond and ok_crsp),
    med as (select date, win,
                   percentile_cont(0.5) within group (order by price) as m
            from f group by date, win),
    dev as (select f.*, abs(f.price - med.m) as ad
            from f join med on med.date = f.date and med.win = f.win),
    c as (select date, time_m, price, g from (
              select dev.*, avg(ad) over (partition by date, win) as mad from dev) z
          where {keep}),
    gg as (select c.*,
                  max(time_m) over (partition by date, g) as tmax,
                  count(*) over (partition by date, g) as nb,
                  min(time_m) over (partition by date) as tmin,
                  count(*) over (partition by date) as nday
           from c),
    lastp as (select date, g,
                     percentile_cont(0.5) within group (order by price) as p,
                     min(nb) as n, min(tmax) as tm, min(nday) as n_clean
              from gg where time_m = tmax group by date, g),
    firstp as (select date, -1 as g,
                      percentile_cont(0.5) within group (order by price) as p,
                      cast(0 as bigint) as n, min(tmin) as tm, min(nday) as n_clean
               from gg where time_m = tmin group by date),
    cnt as (select date, count(*) as n_raw,
                   count(*) filter (where ok_corr) as n_corr,
                   count(*) filter (where ok_corr and ok_ex) as n_venue,
                   count(*) filter (where ok_corr and ok_ex and ok_cond) as n_cond,
                   count(*) filter (where ok_corr and ok_ex and ok_cond
                                    and ok_crsp) as n_crsp
            from raw group by date)
    select x.date, x.g, x.p, x.n, x.tm,
           cnt.n_raw, cnt.n_corr, cnt.n_venue, cnt.n_cond, cnt.n_crsp, x.n_clean
    from (select * from lastp union all select * from firstp) x
    join cnt on cnt.date = x.date
    order by x.date, x.g
    """


def _secs(t):
    if pd.isna(t):
        return np.nan
    if hasattr(t, "hour"):
        return t.hour * 3600 + t.minute * 60 + t.second + getattr(t, "microsecond", 0) / 1e6
    return pd.Timedelta(str(t)).total_seconds()


def daily_from_rows(rows, permno, root, sfx):
    """rows: output of chunk_sql. Returns (daily DataFrame, grid DataFrame)."""
    daily, grid = [], []
    rows = rows.copy()
    rows["date"] = pd.to_datetime(rows["date"])
    for d, g in rows.groupby("date"):
        # half day from the exchange calendar; prints after its 13:00 close
        # are ignored, as trades after 16:00 are on normal days
        K = K_HALF if d in EARLY_CLOSES else K_FULL
        cnt = g.iloc[0][["n_raw", "n_corr", "n_venue", "n_cond", "n_crsp", "n_clean"]]
        first = g[g.g == -1]
        rec = dict(permno=permno, date=d, sym_root=root, sym_suffix=sfx,
                   half_day=K == K_HALF, n_ret=K,
                   **{k: (0 if pd.isna(v) else int(v)) for k, v in cnt.items()})
        if first.empty:
            daily.append(rec)
            continue
        last = g[(g.g >= 1) & (g.g <= K)].set_index("g")
        p = np.empty(K + 1)
        p[0] = float(first.p.iloc[0])
        for k in range(1, K + 1):
            p[k] = float(last.p.loc[k]) if k in last.index else p[k - 1]
        r = np.diff(np.log(p))
        rv = float(np.sum(r ** 2))
        bv = float(np.pi / 2 * np.sum(np.abs(r[1:]) * np.abs(r[:-1])))
        rec.update(rv=rv, bv=bv, j=max(rv - bv, 0.0),
                   n_empty=int(K - len(last)),
                   first_sec=_secs(first.tm.iloc[0]) - 34200,
                   last_sec=_secs(last.tm.max()) - 34200 if len(last) else np.nan,
                   p_open=p[0], p_close=p[-1])
        daily.append(rec)
        grid.append(dict(permno=permno, date=d,
                         **{f"p{k:02d}": (p[k] if k <= K else np.nan)
                            for k in range(K_FULL + 1)}))
    return pd.DataFrame(daily), pd.DataFrame(grid)


# ──────────────────────────────────────────
# Jobs: one per stock-month (a symbol change mid-month = two segments)
# ──────────────────────────────────────────

def build_jobs(smap, years, permnos):
    jobs = []
    for p, segs in smap[smap.permno.isin(permnos)].groupby("permno"):
        for y in years:
            for m in range(1, 13):
                m0 = pd.Timestamp(y, m, 1)
                m1 = m0 + pd.offsets.MonthEnd(0)
                parts = []
                for s in segs.itertuples():
                    a, b = max(m0, s.start_date), min(m1, s.end_date)
                    if a <= b:
                        parts.append((s.sym_root, s.sym_suffix, a.date(), b.date()))
                if parts:
                    jobs.append((int(p), y, m, parts))
    return jobs


_CRSP = None   # per worker: CRSP daily low / high, indexed by (permno, date)


def crsp_band(out, permno):
    global _CRSP
    if _CRSP is None:
        c = pd.read_parquet(os.path.join(out, "crsp_daily.parquet"),
                            columns=["permno", "date", "bidlo", "askhi"])
        _CRSP = {p: g.set_index("date").sort_index() for p, g in c.groupby("permno")}
    return _CRSP.get(permno, pd.DataFrame(columns=["bidlo", "askhi"]))


def run_job(args):
    (permno, y, m, parts), out, opt, user = args
    tag = f"{permno}_{y}{m:02d}"
    f_daily = os.path.join(out, "chunks", f"{tag}.parquet")
    if os.path.exists(f_daily):
        return tag, "skip", 0, 0.0
    t0 = time.time()
    try:
        db = connect(user)
        crsp = crsp_band(out, permno)
        ds, gs = [], []
        for root, sfx, d0, d1 in parts:
            c = crsp.loc[str(d0):str(d1)]
            band = list(zip(c.index, c.bidlo, c.askhi))
            rows = db.raw_sql(chunk_sql(y, permno, root, sfx, d0, d1, opt, band))
            if len(rows):
                d, g = daily_from_rows(rows, permno, root, sfx)
                ds.append(d)
                gs.append(g)
        daily = pd.concat(ds, ignore_index=True) if ds else pd.DataFrame()
        grid = pd.concat(gs, ignore_index=True) if gs else pd.DataFrame()
        grid.to_parquet(os.path.join(out, "grid", f"{tag}.parquet"), index=False)
        daily.to_parquet(f_daily, index=False)          # written last = done
        return tag, "ok", len(daily), time.time() - t0
    except Exception:
        return tag, "error: " + traceback.format_exc(limit=2), 0, time.time() - t0


def fix_halfdays(out):
    """
    Deletes the finished stock-months (chunk + grid) that hold a stock-day whose
    half-day flag disagrees with EARLY_CLOSES (computed under the old per-stock
    rule), so the next run recomputes them. Every other stock-day already equals
    what the calendar rule gives, since the rule only sets the grid length.
    """
    bad = []
    for f in sorted(glob.glob(os.path.join(out, "chunks", "*.parquet"))):
        d = pd.read_parquet(f, columns=["date", "half_day"])
        if len(d) and (d.half_day != pd.to_datetime(d.date).isin(EARLY_CLOSES)).any():
            bad.append(os.path.basename(f)[:-8])
    for tag in bad:
        for sub in ("chunks", "grid"):
            f = os.path.join(out, sub, f"{tag}.parquet")
            if os.path.exists(f):
                os.remove(f)
    print(f"--fix-halfdays: {len(bad)} stock-months disagreed with the NYSE "
          f"calendar and were deleted for recomputation"
          + (": " + ", ".join(bad[:30]) + (" ..." if len(bad) > 30 else "") if bad else ""))
    return bad


# ──────────────────────────────────────────
# CRSP daily returns: open-to-close, overnight, close-to-close
# ──────────────────────────────────────────

def crsp_daily(db, permnos, years):
    plist = ",".join(map(str, permnos))
    c = db.raw_sql(f"""
        select permno, date, openprc, prc, ret, bidlo, askhi, vol, shrout
        from crsp.dsf
        where permno in ({plist})
          and date between '{min(years)}-01-01' and '{max(years)}-12-31'
    """, date_cols=["date"]).copy()
    c["permno"] = c.permno.astype(int)
    c["close_is_quote"] = c.prc < 0          # CRSP: negative = bid/ask midpoint
    close = c.prc.abs()
    c["r_oc"] = np.log(close / c.openprc.where(c.openprc > 0))
    c["r_cc"] = np.log1p(c.ret)
    c["r_on"] = c.r_cc - c.r_oc
    return c


# ──────────────────────────────────────────
# Combine + report
# ──────────────────────────────────────────

def combine(out, smap):
    lines = []
    def log(s):
        print(s)
        lines.append(s)

    parts = [pd.read_parquet(f) for f in
             sorted(glob.glob(os.path.join(out, "chunks", "*.parquet")))]
    parts = [x for x in parts if len(x)]
    if not parts:
        raise SystemExit(f"No finished stock-months with data in {out}/chunks; "
                         "run the computation first (see jobs_log.csv for errors)")
    daily = pd.concat(parts, ignore_index=True)
    grid = pd.concat([x for x in (pd.read_parquet(f) for f in
                      sorted(glob.glob(os.path.join(out, "grid", "*.parquet")))) if len(x)],
                     ignore_index=True)
    crsp = pd.read_parquet(os.path.join(out, "crsp_daily.parquet"))
    crsp = crsp[crsp.permno.isin(daily.permno.unique())
                & crsp.date.dt.year.isin(daily.date.dt.year.unique())]
    daily = daily.sort_values(["permno", "date"])
    daily.to_parquet(os.path.join(out, "rv_daily.parquet"), index=False)
    grid.sort_values(["permno", "date"]).to_parquet(
        os.path.join(out, "rv_grid_prices.parquet"), index=False)
    panel = crsp.merge(daily, on=["permno", "date"], how="left")
    panel = panel.merge(smap.drop_duplicates("permno")[["permno", "ticker_2009"]],
                        on="permno", how="left")
    panel.to_parquet(os.path.join(out, "rv_panel.parquet"), index=False)

    log(f"Stock-days: CRSP {len(crsp):,}; with RV {daily.rv.notna().sum():,}; "
        f"CRSP days without RV {panel.rv.isna().sum():,}")
    miss = panel[panel.rv.isna()]
    if len(miss):
        log("Missing RV by stock (top 15):\n" + miss.groupby("ticker_2009").size()
            .sort_values(ascending=False).head(15).to_string())
    cal = daily.date.isin(EARLY_CLOSES)
    hd = sorted(daily.loc[cal, "date"].unique())
    log(f"\nMarket half days, NYSE calendar ({len(hd)}): "
        + ", ".join(pd.Timestamp(d).strftime("%Y-%m-%d") for d in hd))
    wrong = daily[daily.half_day != cal]
    log(f"Stock-days whose half-day flag disagrees with the calendar: {len(wrong)}"
        + ("  <-- run with --fix-halfdays, then --combine again" if len(wrong) else ""))
    # single-stock halts: last clean trade > 30 min before the close
    end = np.where(daily.half_day, 12600, 23400)
    odd = daily[daily.last_sec < end - 1800]
    if len(odd):
        log(f"Stock-days whose last clean trade is > 30 min before the close "
            f"(halts?): {len(odd)}\n"
            + odd[["permno", "date", "sym_root", "last_sec", "n_empty"]].head(20)
            .to_string(index=False))

    d = daily.copy()
    d["year"] = d.date.dt.year
    tot = d.groupby("year")[["n_raw", "n_corr", "n_venue", "n_cond", "n_crsp",
                             "n_clean"]].sum()
    share = pd.DataFrame({
        "corr": 1 - tot.n_corr / tot.n_raw,
        "venue": 1 - tot.n_venue / tot.n_corr,
        "condition": 1 - tot.n_cond / tot.n_venue,
        "crsp_band": 1 - tot.n_crsp / tot.n_cond,
        "outlier": 1 - tot.n_clean / tot.n_crsp,
        "kept": tot.n_clean / tot.n_raw})
    log("\nShare of trades removed by each rule (sequential), by year:\n"
        + (share * 100).round(2).to_string() + "\n(percent)")
    log("\nEmpty 5-min windows per day: " + d.n_empty.describe()
        .round(2).to_string().replace("\n", "; "))
    late = d[d.first_sec > 60]
    log(f"Days whose first clean trade is > 1 min after 9:30: {len(late)}")
    log(f"\nJump share J/RV: mean {(d.j / d.rv).mean():.3f}; "
        f"days with J/RV > 0.5: {(d.j / d.rv > 0.5).sum()}")
    top = (panel.dropna(subset=["rv"]).sort_values("rv", ascending=False)
           .groupby("ticker_2009").head(2)
           .sort_values("rv", ascending=False).head(30))
    log("\nLargest RV days (check against known events):\n"
        + top[["ticker_2009", "date", "rv", "bv", "j", "r_oc", "r_on", "n_clean",
               "n_empty"]].to_string(index=False))
    with open(os.path.join(out, "rv_report.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nWrote rv_daily.parquet, rv_panel.parquet, rv_grid_prices.parquet, "
          f"rv_report.txt in {out}")


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=None)
    ap.add_argument("--test", action="store_true",
                    help="2020 only, 9 stocks (timing and checks)")
    ap.add_argument("--years", type=int, nargs="+", default=None)
    ap.add_argument("--permnos", type=int, nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--keep-trf", action="store_true")
    ap.add_argument("--keep-all-cond", action="store_true")
    ap.add_argument("--no-outlier", action="store_true")
    ap.add_argument("--fix-halfdays", action="store_true",
                    help="recompute stock-months whose half-day flags disagree "
                         "with the NYSE calendar (run after the main run ends)")
    a = ap.parse_args()

    out = os.path.join(HERE, "rv_out" + (f"_{a.tag}" if a.tag else ""))
    for sub in ("chunks", "grid"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    smap = pd.read_csv(os.path.join(HERE, "taq_symbol_map.csv"),
                       parse_dates=["start_date", "end_date"], keep_default_na=False)
    smap["sym_suffix"] = smap.sym_suffix.astype(str).str.strip()

    if a.combine:
        combine(out, smap)
        return
    if a.fix_halfdays and not fix_halfdays(out):
        return

    years = a.years or ([2020] if a.test else list(YEARS))
    permnos = a.permnos or (TEST_PERMNOS if a.test else sorted(smap.permno.unique()))
    opt = dict(keep_trf=a.keep_trf, keep_all_cond=a.keep_all_cond,
               no_outlier=a.no_outlier)
    # workers cannot answer the username prompt, so always pass it explicitly
    a.user = a.user or getpass.getuser()
    print(f"WRDS user: {a.user}")
    db = connect(a.user)

    need = {"date", "time_m", "ex", "sym_root", "sym_suffix", "tr_scond", "size",
            "price", "tr_corr"}
    try:
        cols = set(db.describe_table(f"taqm_{years[0]}", f"ctm_{years[0]}")["name"]
                   .str.lower())
        if not need <= cols:
            raise SystemExit(f"ctm table lacks columns {need - cols}; "
                             f"found {sorted(cols)}")
    except SystemExit:
        raise
    except Exception as e:
        print(f"(could not describe ctm_{years[0]}: {e}; continuing)")

    crsp_file = os.path.join(out, "crsp_daily.parquet")
    if not os.path.exists(crsp_file):
        crsp_daily(db, sorted(smap.permno.unique()), YEARS).to_parquet(crsp_file, index=False)
        print("Saved CRSP daily returns (r_oc, r_on, r_cc)")

    jobs = build_jobs(smap, years, permnos)
    todo = [j for j in jobs if not os.path.exists(
        os.path.join(out, "chunks", f"{j[0]}_{j[1]}{j[2]:02d}.parquet"))]
    print(f"Jobs: {len(jobs)} stock-months, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to run with {a.workers} workers -> {out}", flush=True)

    global _DB
    db.close()          # workers open their own connections
    _DB = None
    log_file = os.path.join(out, "jobs_log.csv")
    t0, done, secs, n_err = time.time(), 0, [], 0
    args = [(j, out, opt, a.user) for j in todo]
    pool = Pool(a.workers) if a.workers > 1 else None
    results = pool.imap_unordered(run_job, args) if pool else map(run_job, args)
    try:
        for tag, status, n, s in results:
            done += 1
            secs.append(s)
            with open(log_file, "a") as fh:
                fh.write(f"{tag},{status.splitlines()[0]},{n},{s:.1f}\n")
            if status.startswith("error"):
                n_err += 1
                print(f"  {tag} FAILED:\n{status}", flush=True)
                if n_err == done and n_err >= 2 * max(a.workers, 1):
                    print(f"Stopping: the first {n_err} jobs all failed (see the error "
                          "above). Fix that first; finished chunks are kept.")
                    break
            if done % 10 == 0 or done == len(todo):
                el = time.time() - t0
                eta = el / done * (len(todo) - done)
                print(f"  {done}/{len(todo)} done, {el / 60:.1f} min elapsed, "
                      f"~{eta / 3600:.1f} h left (avg {np.mean(secs):.0f}s per job)",
                      flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    print("Finished. Re-run the same command to retry failed jobs; then run with "
          "--combine" + (" --tag " + a.tag if a.tag else "")
          + (" --test" if a.test else ""))


if __name__ == "__main__":
    main()
