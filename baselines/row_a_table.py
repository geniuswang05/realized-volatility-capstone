"""
row_a_table.py
--------------
One-page summary of row A of the 3x3 grid (input set A = ln RV history only):
    A1 logHAR             econometric model
    A2 logHAR -> TFT      TFT learns the residual of the logHAR forecast
    A3 TFT                TFT alone
Same inputs, same test sample (86 stocks, 2020-2023, yearly expanding
refits), so the rows differ only in architecture.

Panel A  full test sample: QLIKE and MSE_log, panel DM t vs logHAR, number of
         horizons (of 5) in the 90% Model Confidence Set (QLIKE, from
         diagnostics.py, candidate set = all row-A and baseline models)
Panel B  h = 1 QLIKE and mean log error by period: COVID crash window
         (2020-02-24 .. 04-30), rest of 2020, 2021, 2022, 2023

Run diagnostics.py first (for the MCS file).
Usage    python baselines/row_a_table.py
Output   results/baselines/tables/row_a_summary.{tex,pdf}, row_a_by_period.csv
"""

import os
import subprocess

import numpy as np
import pandas as pd

import common as C
import diagnostics as D
from evaluate import dm

ROWS = [("logHAR", "A\\textcircled{\\scriptsize 1}", "logHAR"),
        ("CHAIN_A2", "A\\textcircled{\\scriptsize 2}", "logHAR $\\to$ TFT (residual)"),
        ("TFT_A3", "A\\textcircled{\\scriptsize 3}", "TFT")]
PERIODS = ["crash", "2020 rest", "2021", "2022", "2023"]
OUT = os.path.join(C.OUT_DIR, "tables")


def period(t):
    if D.CRASH[0] <= t <= D.CRASH[1]:
        return "crash"
    return "2020 rest" if t.year == 2020 else str(t.year)


def main():
    fc = D.load(D.NEURAL_SETS["default"])
    fc = fc[fc.model.isin([m for m, *_ in ROWS])].copy()
    fc["period"] = fc.target.map(period)
    fc["err"] = fc.fc_logrv - np.log(fc.rv)
    daily = fc.groupby(["model", "h", "target"])[["QLIKE", "MSE_log"]].mean()

    mcs = pd.read_csv(os.path.join(C.OUT_DIR, D.SCHEME, "diagnostics_default",
                                   "mcs_all.csv"))
    mcs = mcs[(mcs.variant == "ensemble") & (mcs.metric == "QLIKE")]
    n_in = mcs.groupby("model").in_mcs.sum()

    rows = []
    for m, *_ in ROWS:
        r = dict(model=m)
        for h in (1, 5):
            g = fc[(fc.model == m) & (fc.h == h)]
            r[f"QLIKE_h{h}"] = g.QLIKE.mean()
            r[f"MSE_log_h{h}"] = g.MSE_log.mean()
            d = (daily.loc[(m, h)].QLIKE - daily.loc[("logHAR", h)].QLIKE)
            r[f"DM_h{h}"] = np.nan if m == "logHAR" else dm(d.dropna())
        r["mcs_in"] = int(n_in.get(m, 0))
        rows.append(r)
    A = pd.DataFrame(rows).set_index("model")

    g1 = fc[fc.h == 1]
    B = g1.pivot_table(index="model", columns="period", values="QLIKE")[PERIODS]
    E = g1.pivot_table(index="model", columns="period", values="err")[PERIODS]
    os.makedirs(OUT, exist_ok=True)
    pd.concat({"QLIKE": B, "mean_log_error": E}, axis=1).to_csv(
        os.path.join(OUT, "row_a_by_period.csv"))
    print(A.round(4).to_string(), "\n")
    print(B.round(3).to_string(), "\n")
    print(E.round(3).to_string())

    f3 = lambda x: f"{x:.3f}"
    def bold_min(col, m, v):
        """bold every row that ties the column minimum at the printed precision"""
        return f"\\textbf{{{v}}}" if v == f3(col.min()) else v
    def cell(col, m):
        return bold_min(A[col], m, f3(A.loc[m, col]))
    sgn = lambda x: f"{x + 0.0:+.2f}".replace("-0.00", "+0.00")
    dmf = lambda x: "--" if np.isnan(x) else f"{x:+.2f}"

    L = [r"\documentclass[11pt]{article}",
         r"\usepackage[paperwidth=11in,paperheight=5in,margin=0.45in]{geometry}",
         r"\usepackage{booktabs,amssymb,multirow}",
         r"\pagestyle{empty}", r"\begin{document}", r"\begin{center}",
         r"{\large\bfseries Row A: same information, three architectures}\\[4pt]",
         r"{\small Input set A = $\ln RV$ history only. 86 stocks, test 2020--2023, "
         r"yearly expanding refits, forecast target $RV_{t+h}$.}\\[10pt]",
         r"\begin{tabular}{llcccccc}", r"\toprule",
         r"\multicolumn{8}{l}{\textit{Panel A. Full test sample}}\\",
         r"& & \multicolumn{2}{c}{QLIKE} & \multicolumn{2}{c}{DM $t$ vs logHAR (QLIKE)}"
         r" & MSE$_{\log}$ & in 90\% MCS \\",
         r"Cell & Model & $h=1$ & $h=5$ & $h=1$ & $h=5$ & $h=1$ & (of 5 $h$) \\",
         r"\midrule"]
    for m, cellname, name in ROWS:
        L.append(f"{cellname} & {name} & {cell('QLIKE_h1', m)} & {cell('QLIKE_h5', m)}"
                 f" & {dmf(A.loc[m, 'DM_h1'])} & {dmf(A.loc[m, 'DM_h5'])}"
                 f" & {cell('MSE_log_h1', m)} & {A.loc[m, 'mcs_in']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\\[14pt]",
          r"\begin{tabular}{llccccc}", r"\toprule",
          r"\multicolumn{7}{l}{\textit{Panel B. $h=1$ QLIKE by period "
          r"(mean log error in parentheses)}}\\",
          r"Cell & Model & COVID crash & 2020 rest & 2021 & 2022 & 2023 \\",
          r"& & \small 02-24 to 04-30 & & & & \\", r"\midrule"]
    for m, cellname, name in ROWS:
        cells = []
        for p in PERIODS:
            v = bold_min(B[p], m, f3(B.loc[m, p]))
            cells.append(f"{v} ({sgn(E.loc[m, p])})")
        L.append(f"{cellname} & {name} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\vspace{6pt}",
          r"\noindent{\footnotesize Bold: lowest loss in the column. DM: panel "
          r"Diebold--Mariano on the daily cross-sectional mean loss difference, "
          r"Newey--West (5 lags); negative = better than logHAR, $|t|>1.96$ "
          r"significant at 5\%. MCS: Hansen, Lunde \& Nason (2011), range statistic, "
          r"stationary bootstrap, candidate set = HAR, logHAR, GARCH, FIGARCH, "
          r"Realized GARCH, A\textcircled{\tiny 2}, A\textcircled{\tiny 3}. "
          r"TFT forecasts are the average of 3 seeds. Mean log error = "
          r"$\ln\widehat{RV}-\ln RV$ (negative = under-forecast).}",
          r"\end{document}"]
    tex = os.path.join(OUT, "row_a_summary.tex")
    with open(tex, "w") as f:
        f.write("\n".join(L) + "\n")
    subprocess.run(["tectonic", "--outdir", OUT, tex], check=True,
                   capture_output=True)
    print(f"\nSaved {os.path.relpath(tex, C.BASE_DIR)} (+ .pdf), row_a_by_period.csv")


if __name__ == "__main__":
    main()
