"""Figure 1 of the progress report: monthly QLIKE (h=1), 86 stocks, 2020-2023."""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

SERIES = [("logHAR", "log-HAR", "#2a78d6"), ("RGARCH", "Realized GARCH", "#eb6834"),
          ("GARCH", "GARCH (open-to-close)", "#1baf7a"), ("TFT_A3", "TFT A3", "#eda100")]
rv, _ = C.load_panel(verbose=False)
act = rv.stack().rename("rv").reset_index().rename(columns={"date": "target"})
names = [s[0] for s in SERIES]
fc = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(C.fc_dir("yearly_expanding"), "*.parquet"))
                if os.path.basename(f)[:-8] in names])
fc = fc[fc.h == 1].merge(act, on=["target", "ticker"])
fc = fc[np.isfinite(fc.fc_rv) & (fc.fc_rv > 0)]
fc = fc[fc.groupby(["ticker", "target"]).model.transform("nunique") == fc.model.nunique()]
r = fc.rv / fc.fc_rv
fc["QLIKE"] = r - np.log(r) - 1
m = fc.groupby(["model", fc.target.dt.to_period("M")]).QLIKE.mean().unstack("model")
m.index = m.index.to_timestamp()

fig, ax = plt.subplots(figsize=(7.2, 2.7))
ax.axvspan(pd.Timestamp("2020-02-24"), pd.Timestamp("2020-04-30"), color="#e8e7e2", lw=0)
for key, label, col in SERIES:
    if key in m:
        ax.plot(m.index, m[key], color=col, lw=1.6, label=label)
ax.set_yscale("log")
ax.set_ylabel("QLIKE (monthly mean)", fontsize=8)
ax.tick_params(labelsize=8, colors="#555")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#999")
ax.grid(axis="y", color="#e5e5e5", lw=0.6, which="major")
ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_monthly_qlike.pdf")
fig.savefig(out)
fig.savefig(out[:-4] + ".png", dpi=160)
print(m.round(3).to_string())
