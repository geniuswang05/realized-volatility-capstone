"""
make_tables.py
--------------
LaTeX tables of pooled losses (average over tickers x test days) by model
and horizon, one table per estimation scheme. Reads the metrics_pooled.csv
written by evaluate.py.

    python baselines/make_tables.py
    -> results/baselines/tables/pooled_<scheme>.tex

Requires \\usepackage{booktabs} in the preamble. The best (lowest) value in
each column is set in bold.
"""

import os
import subprocess

import pandas as pd

import common as C

MODELS = [   # (key in csv, display name), in table order
    ("HAR",        "HAR"),
    ("logHAR",     "log-HAR"),
    ("HARX_B1",    "log-HAR-X (input set B)"),
    ("GARCH",      "GARCH(1,1)"),
    ("GARCH_sc",   "GARCH(1,1)$^{sc}$"),
    ("FIGARCH",    "FIGARCH(1,$d$,1)"),
    ("FIGARCH_sc", "FIGARCH(1,$d$,1)$^{sc}$"),
    ("GARCH_cc",      "GARCH(1,1), close-to-close"),
    ("GARCH_cc_sc",   "GARCH(1,1)$^{sc}$, close-to-close"),
    ("FIGARCH_cc",    "FIGARCH(1,$d$,1), close-to-close"),
    ("FIGARCH_cc_sc", "FIGARCH(1,$d$,1)$^{sc}$, close-to-close"),
    ("RGARCH",     "Realized GARCH(1,1)"),
    ("TFT_A3",     "TFT (input set A)"),
    ("CHAIN_A2",   "log-HAR $\\to$ TFT chain (input set A)"),
    ("TFT_B3",     "TFT (input set B)"),
    ("CHAIN_B2",   "log-HAR $\\to$ TFT chain (input set B)"),
]
PANELS = [("QLIKE", "Panel A: QLIKE"),
          ("MSE_log", "Panel B: MSE of $\\ln RV$")]

SCHEME_TEXT = {
    "yearly_expanding": (
        "yearly re-estimation, expanding window",
        "All models are re-estimated on the last trading day of each year "
        "(2019--2022) using all data since January 2010; parameters are then "
        "held fixed for the following year while the filters are updated "
        "daily. The TFT uses the final year before each refit for early "
        "stopping; its forecast is the P50 averaged over three seeds."),
    "monthly_rolling": (
        "monthly re-estimation, 1000-day rolling window",
        "Econometric models are re-estimated every 21 trading days on the "
        "most recent 1000 observations; parameters are held fixed between "
        "refits while the filters are updated daily."),
}


def fmt(x, best):
    s = f"{x:.4f}"
    return f"\\textbf{{{s}}}" if best else s


def table(scheme):
    df = pd.read_csv(os.path.join(C.OUT_DIR, scheme, "metrics_pooled.csv"))
    models = [(k, n) for k, n in MODELS if k in set(df.model)]
    hs = sorted(df.h.unique())
    title, note = SCHEME_TEXT[scheme]

    L = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Out-of-sample forecast losses, 2020--2023: {title}}}",
        f"\\label{{tab:pooled_{scheme}}}",
        "\\small",
        "\\begin{tabular}{l" + "c" * len(hs) + "}",
        "\\toprule",
        " & " + " & ".join(f"$h={h}$" for h in hs) + " \\\\",
    ]
    for metric, label in PANELS:
        wide = df.pivot(index="model", columns="h", values=metric)
        wide = wide.loc[[k for k, _ in models]]
        best = wide.min()
        L += ["\\midrule",
              f"\\multicolumn{{{len(hs) + 1}}}{{l}}{{\\textit{{{label}}}}} \\\\",
              "\\addlinespace[2pt]"]
        for k, name in models:
            cells = [fmt(wide.loc[k, h], f"{wide.loc[k, h]:.4f}" == f"{best[h]:.4f}")
                     for h in hs]
            L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    L += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip",
        "\\parbox{\\linewidth}{\\footnotesize \\textit{Notes:} Losses are "
        "averaged over all 86 stocks and target days in the test period "
        "(2020-01-02 to 2023-12-29); the target is the open-to-close 5-minute "
        "realized variance $RV_{t+h}$ of a single day, $h$ trading days after "
        "the forecast origin $t$. "
        "QLIKE $= RV/F - \\ln(RV/F) - 1$ with $F$ the variance forecast; "
        "MSE is computed on $\\ln RV$. "
        "GARCH-type models are estimated on open-to-close returns (same span "
        "as RV) unless marked close-to-close; superscript $sc$ rescales their forecasts by the in-sample ratio "
        "$\\overline{RV}/\\overline{\\hat\\sigma^2}$. " + note +
        " Bold marks the lowest loss in each column.}",
        "\\end{table}",
    ]
    return "\n".join(L) + "\n"


def main():
    out = os.path.join(C.OUT_DIR, "tables")
    os.makedirs(out, exist_ok=True)
    for scheme in C.SCHEMES:
        if not os.path.exists(os.path.join(C.OUT_DIR, scheme, "metrics_pooled.csv")):
            print(f"skip {scheme}: no metrics_pooled.csv (run evaluate.py --scheme {scheme})")
            continue
        path = os.path.join(out, f"pooled_{scheme}.tex")
        with open(path, "w") as f:
            f.write(table(scheme))
        print(f"saved {os.path.relpath(path, C.BASE_DIR)}")
    # standalone PDF of the main table (yearly expanding)
    doc = os.path.join(out, "results_tables.tex")
    with open(doc, "w") as f:
        f.write("\\documentclass[11pt]{article}\n\\usepackage{booktabs}\n"
                "\\usepackage[margin=1in]{geometry}\n\\pagestyle{empty}\n"
                "\\begin{document}\n\\input{pooled_yearly_expanding.tex}\n"
                "\\end{document}\n")
    subprocess.run(["tectonic", "results_tables.tex"], cwd=out, check=True,
                   capture_output=True)
    print(f"saved {os.path.relpath(doc[:-4] + '.pdf', C.BASE_DIR)}")


if __name__ == "__main__":
    main()
