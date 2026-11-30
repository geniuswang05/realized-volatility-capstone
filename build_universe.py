"""
build_universe.py
-----------------
Stock universe for the RV panel (rule confirmed 2026-09-25):

    1. Candidates  = S&P 500 constituents on 2009-12-31 (CRSP membership table)
    2. Rank        = market cap on 2009-12-31 (last CRSP price on or before that
                     day x shares outstanding); share classes of the same firm
                     (PERMCO) are summed, and the firm is represented by its
                     largest share class
    3. Keep        = top 100 firms
    4. Survival    = drop firms whose representative PERMNO does not trade from
                     the first trading day of 2010 through the last trading day
                     of 2023 (survivorship bias reported as a limitation)

Only information available on 2009-12-31 is used for ranking; the future is
used only in step 4, and the dropped firms are listed in the report file.

Outputs (in this folder)
    sp500_universe_final.csv    survivors (expect ~80-90 rows) -- OVERWRITES
    sp500_universe_top100.csv   all 100 ranked firms with survival flag and
                                the reason for dropping (for the appendix)

Run (WRDS login is interactive; the password is typed by you, never stored
in this file):
    pip install wrds
    python build_universe.py --user <your_wrds_username>
It also runs unchanged in a WRDS Cloud Jupyter session.
"""

import argparse
import os

import pandas as pd
import wrds

RANK_DATE   = "2009-12-31"
SAMPLE_FROM = "2010-01-01"
SAMPLE_TO   = "2023-12-31"
TOP_N       = 100
OUT_DIR     = os.path.dirname(os.path.abspath(__file__))


def membership_table(db):
    """CIZ table if available, legacy SIZ otherwise (history is identical)."""
    for table, start, end in (("dsp500list_v2", "mbrstartdt", "mbrenddt"),
                              ("dsp500list", "start", "ending")):
        try:
            cols = set(db.describe_table("crsp", table)["name"].str.lower())
        except Exception:
            continue
        if {start, end} <= cols:
            return table, start, end
    raise RuntimeError("No S&P 500 membership table found in the crsp library")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=None, help="WRDS username")
    args = ap.parse_args()
    db = wrds.Connection(wrds_username=args.user)

    # ── 1. constituents on the ranking date ──
    table, start, end = membership_table(db)
    members = db.raw_sql(f"""
        select distinct permno, {start} as mbr_start, {end} as mbr_end
        from crsp.{table}
        where {start} <= '{RANK_DATE}' and {end} >= '{RANK_DATE}'
    """, date_cols=["mbr_start", "mbr_end"])
    print(f"S&P 500 members on {RANK_DATE} ({table}): {len(members)} PERMNOs")
    plist = ",".join(str(int(p)) for p in members.permno)

    # ── 2. market cap on (or just before) the ranking date ──
    # every traded share class of the member firms (PERMCO), last price in
    # the week up to the ranking date
    cap = db.raw_sql(f"""
        select a.permno, a.permco, a.date, abs(a.prc) * a.shrout * 1000 as mcap
        from crsp.dsf a
        join (select permno, max(date) as date from crsp.dsf
              where permco in (select distinct permco from crsp.dsf
                               where permno in ({plist})
                                 and date between '2009-12-21' and '{RANK_DATE}')
                and date between '2009-12-21' and '{RANK_DATE}'
                and prc is not null and shrout > 0
              group by permno) m
          on a.permno = m.permno and a.date = m.date
    """, date_cols=["date"])
    cap["member"] = cap.permno.isin(members.permno)
    stale = cap[cap.member & (cap.date < pd.Timestamp(RANK_DATE))]
    if len(stale):
        print(f"  {len(stale)} member PERMNO(s) priced before {RANK_DATE} "
              f"(no trade that day): {stale.permno.tolist()}")
    missing = set(members.permno) - set(cap.permno)
    if missing:
        print(f"  WARNING no CRSP price near {RANK_DATE}: {sorted(missing)}")

    # firm level: market cap = sum over all traded share classes; the firm is
    # represented by its largest share class that is an S&P 500 member
    cap = cap.sort_values("mcap", ascending=False)
    firm = (cap.groupby("permco")
               .agg(mcap_firm=("mcap", "sum"), n_share_classes=("permno", "size"))
               .join(cap[cap.member].groupby("permco").permno.first())
               .reset_index()
               .dropna(subset=["permno"])
               .sort_values("mcap_firm", ascending=False))
    firm["rank_mcap"] = range(1, len(firm) + 1)
    top = firm.head(TOP_N).merge(members, on="permno", how="left")
    print(f"Firms (PERMCO) among members: {len(firm)}; kept top {TOP_N}; "
          f"{(top.n_share_classes > 1).sum()} with several share classes")

    # ── 3. coverage over the sample ──
    tlist = ",".join(str(int(p)) for p in top.permno)
    cal = db.raw_sql(f"""
        select min(date) as first_day, max(date) as last_day,
               count(distinct date) as n_days
        from crsp.dsi where date between '{SAMPLE_FROM}' and '{SAMPLE_TO}'
    """, date_cols=["first_day", "last_day"]).iloc[0]
    cov = db.raw_sql(f"""
        select permno, min(date) as first_date, max(date) as last_date,
               count(*) as n_valid_days
        from crsp.dsf
        where permno in ({tlist}) and date between '{SAMPLE_FROM}' and
              '{SAMPLE_TO}' and prc is not null
        group by permno
    """, date_cols=["first_date", "last_date"])
    top = top.merge(cov, on="permno", how="left")
    top["n_valid_days"] = top.n_valid_days.fillna(0).astype(int)

    def reason(r):
        if pd.isna(r.last_date):
            return "no trades in sample"
        if r.first_date > cal.first_day:
            return f"starts {r.first_date.date()}"
        if r.last_date < cal.last_day:
            return f"ends {r.last_date.date()}"
        return ""
    top["drop_reason"] = top.apply(reason, axis=1)
    top["survives"] = top.drop_reason == ""

    # ── 4. names: ticker at the start and at the end of the sample ──
    names = db.raw_sql(f"""
        select permno, namedt, nameendt, ticker, comnam
        from crsp.dsenames where permno in ({tlist})
    """, date_cols=["namedt", "nameendt"])

    def name_on(day, col):
        d = pd.Timestamp(day)
        n = names[(names.namedt <= d) & (names.nameendt >= d)]
        return n.drop_duplicates("permno").set_index("permno")[col]
    top["ticker_2009"] = top.permno.map(name_on(RANK_DATE, "ticker"))
    top["ticker_2023"] = top.permno.map(name_on(cal.last_day, "ticker"))
    top["comnam_2009"] = top.permno.map(name_on(RANK_DATE, "comnam"))
    top["mcap_20091231_musd"] = (top.mcap_firm / 1e6).round(1)

    cols = ["rank_mcap", "permno", "permco", "ticker_2009", "ticker_2023",
            "comnam_2009", "mcap_20091231_musd", "n_share_classes",
            "mbr_start", "mbr_end", "first_date", "last_date", "n_valid_days"]
    top[cols + ["survives", "drop_reason"]].to_csv(
        os.path.join(OUT_DIR, "sp500_universe_top100.csv"), index=False)
    final = top.loc[top.survives, cols]
    final.to_csv(os.path.join(OUT_DIR, "sp500_universe_final.csv"), index=False)

    print(f"\nSample trading days {cal.first_day.date()}..{cal.last_day.date()}: "
          f"{cal.n_days}")
    print(f"Survivors: {len(final)} of {TOP_N}")
    dropped = top.loc[~top.survives, ["rank_mcap", "ticker_2009",
                                      "comnam_2009", "drop_reason"]]
    if len(dropped):
        print("Dropped:\n" + dropped.to_string(index=False))
    thin = final[final.n_valid_days < cal.n_days]
    if len(thin):
        print(f"\nSurvivors with missing days (check before building RV):\n"
              + thin[["ticker_2009", "n_valid_days"]].to_string(index=False))
    print("\nWrote sp500_universe_final.csv and sp500_universe_top100.csv")
    db.close()


if __name__ == "__main__":
    main()
