"""
build_earnings_wrds.py
----------------------
Raw quarterly earnings announcement dates for the 86 panel stocks,
2010-2025 (sample and hold-out years), pulled on WRDS. Only raw records are
downloaded; the mapping to RV days and all checks happen locally in
build_earnings_days.py, so a change of rule never needs another WRDS run.

Sources (decided 2026-11-08)
    I/B/E/S     ibes.actu_epsus, quarterly EPS actuals (pdicity 'QTR',
                measure 'EPS'): announcement date anndats and time anntims
                PERMNO link: WRDS I/B/E/S-CRSP link table (ibcrsphist), date-
                valid on anndats, best score kept
    Compustat   comp.fundq report date rdq (INDL / STD / D / C)
                PERMNO link: CRSP-Compustat merged links (LU, LC; primary
                P, C), date-valid on datadate
    calendar    crsp.dsi trading days 2010-2025 (for the local mapping,
                since the RV panel ends in 2023)

Input (upload next to this script)
    sp500_universe_final.csv    86 PERMNOs of the RV panel

Outputs (in this folder; download all three)
    earnings_ibes_raw.csv       permno, ibes_ticker, pends, anndats, anntims,
                                link_score
    earnings_comp_raw.csv       permno, gvkey, datadate, fyearq, fqtr, rdq
    trading_calendar.csv        date (CRSP trading days 2010-2025)

Run (WRDS login is interactive; the password is typed by you, never stored
in this file):
    python build_earnings_wrds.py --user <your_wrds_username>
"""

import argparse
import os

import pandas as pd
import wrds

DATE_FROM = "2010-01-01"
DATE_TO   = "2025-12-31"
OUT_DIR   = os.path.dirname(os.path.abspath(__file__))
UNIVERSE  = os.path.join(OUT_DIR, "sp500_universe_final.csv")


def find_table(db, candidates):
    """First (library, table) in candidates that exists on this account."""
    for lib, tab in candidates:
        try:
            db.describe_table(lib, tab)
            return f"{lib}.{tab}"
        except Exception:
            continue
    raise RuntimeError(f"none of these tables is available: {candidates}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=None, help="WRDS username")
    args = ap.parse_args()

    uni = pd.read_csv(UNIVERSE)
    permnos = sorted(uni.permno.astype(int))
    assert len(permnos) == 86, f"expected 86 PERMNOs, got {len(permnos)}"
    plist = ",".join(map(str, permnos))
    db = wrds.Connection(wrds_username=args.user)

    # ── 1. I/B/E/S ──
    link_tab = find_table(db, [("wrdsapps_link_crsp_ibes", "ibcrsphist"),
                               ("wrdsapps", "ibcrsphist")])
    ibes = db.raw_sql(f"""
        select l.permno, a.ticker as ibes_ticker, a.pends, a.anndats,
               a.anntims, l.score as link_score
        from ibes.actu_epsus a
        join {link_tab} l
          on a.ticker = l.ticker
         and a.anndats between l.sdate and l.edate
        where l.permno in ({plist})
          and a.pdicity = 'QTR' and a.measure = 'EPS'
          and a.anndats between '{DATE_FROM}' and '{DATE_TO}'
    """, date_cols=["pends", "anndats"])
    n_raw = len(ibes)
    # one record per stock and fiscal quarter: best link score, then the
    # earliest announcement (duplicates are restated or re-sent records)
    ibes = (ibes.sort_values(["permno", "pends", "link_score", "anndats"])
                .drop_duplicates(["permno", "pends"]))
    print(f"I/B/E/S ({link_tab}): {n_raw} rows -> {len(ibes)} stock-quarters, "
          f"{ibes.permno.nunique()} of 86 PERMNOs")

    # ── 2. Compustat ──
    link_ccm = find_table(db, [("crsp", "ccmxpf_lnkhist"),
                               ("crsp", "ccmxpf_linktable")])
    comp = db.raw_sql(f"""
        select l.lpermno as permno, f.gvkey, f.datadate, f.fyearq, f.fqtr,
               f.rdq
        from comp.fundq f
        join {link_ccm} l
          on f.gvkey = l.gvkey
         and f.datadate >= l.linkdt
         and (l.linkenddt is null or f.datadate <= l.linkenddt)
        where l.lpermno in ({plist})
          and l.linktype in ('LU', 'LC') and l.linkprim in ('P', 'C')
          and f.indfmt = 'INDL' and f.datafmt = 'STD'
          and f.popsrc = 'D' and f.consol = 'C'
          and f.rdq between '{DATE_FROM}' and '{DATE_TO}'
    """, date_cols=["datadate", "rdq"])
    n_raw = len(comp)
    comp = (comp.sort_values(["permno", "datadate", "rdq"])
                .drop_duplicates(["permno", "datadate"]))
    print(f"Compustat ({link_ccm}): {n_raw} rows -> {len(comp)} stock-quarters, "
          f"{comp.permno.nunique()} of 86 PERMNOs")

    # ── 3. trading calendar ──
    cal = db.raw_sql(f"""
        select date from crsp.dsi
        where date between '{DATE_FROM}' and '{DATE_TO}' order by date
    """, date_cols=["date"])
    print(f"CRSP calendar: {len(cal)} trading days "
          f"({cal.date.min().date()} .. {cal.date.max().date()})")

    # ── coverage report ──
    for name, d, col in (("I/B/E/S", ibes, "anndats"), ("Compustat", comp, "rdq")):
        n = d.groupby([d.permno, d[col].dt.year]).size().unstack(fill_value=0)
        n = n.reindex(permnos, fill_value=0)
        thin = n[(n < 4).any(axis=1)]
        print(f"\n{name}: PERMNOs with fewer than 4 announcements in some year "
              f"({len(thin)}; expected for firms delisted in 2024-2025)")
        if len(thin):
            print(thin.to_string())
    missing = sorted(set(permnos) - set(ibes.permno) - set(comp.permno))
    if missing:
        print(f"\nWARNING no record in either source: {missing}")

    ibes.to_csv(os.path.join(OUT_DIR, "earnings_ibes_raw.csv"), index=False)
    comp.to_csv(os.path.join(OUT_DIR, "earnings_comp_raw.csv"), index=False)
    cal.to_csv(os.path.join(OUT_DIR, "trading_calendar.csv"), index=False)
    print("\nSaved earnings_ibes_raw.csv, earnings_comp_raw.csv, "
          "trading_calendar.csv")


if __name__ == "__main__":
    main()
