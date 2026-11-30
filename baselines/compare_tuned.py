"""Tuned vs default TFT cells: pooled loss, panel DM, per-seed DM, crash split.
Default cells + econometric from results/, tuned (rank 1-3) from results_hpc/.
Same conventions as evaluate.py / diagnostics.py (daily cross-sectional mean
loss, Newey-West DM with 5 lags, common sample on the main models)."""
import numpy as np, pandas as pd
import common as C
from evaluate import dm

OFF = C.BASE_DIR + "/results/baselines/yearly_expanding/"
HPC = C.BASE_DIR + "/results_hpc/baselines/yearly_expanding/"
CELLS = ["TFT_A3", "CHAIN_A2", "TFT_B3", "CHAIN_B2"]
TUNED = [c + s for c in CELLS for s in ["_tuned", "_tuned_r2", "_tuned_r3"]]
ECON = ["logHAR", "HARX_B1", "RGARCH"]
CRASH = (pd.Timestamp("2020-02-24"), pd.Timestamp("2020-04-30"))

files = [OFF + f"forecasts/{m}.parquet" for m in ECON + CELLS] + \
        [HPC + f"forecasts/{m}.parquet" for m in TUNED]
fc = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
n_main = fc.model.nunique()
seeds = [OFF + f"tft/{c}_seeds.parquet" for c in CELLS] + \
        [HPC + f"tft/{c}_tuned_seeds.parquet" for c in CELLS]
fc = pd.concat([fc] + [pd.read_parquet(f) for f in seeds], ignore_index=True)
rv, _ = C.load_panel(verbose=False)
act = rv.stack().rename("rv").reset_index().rename(columns={"date": "target"})
fc = fc.merge(act, on=["target", "ticker"])
fc = fc[np.isfinite(fc.fc_rv) & (fc.fc_rv > 0)]
key = ["ticker", "target", "h"]
main = fc[~fc.model.str.contains("_s[0-9]+$")]
ok = main.groupby(key).model.nunique()
ok = ok[ok == n_main].index
fc = fc.set_index(key).loc[lambda d: d.index.isin(ok)].reset_index()
r = fc.rv / fc.fc_rv
fc["QLIKE"] = r - np.log(r) - 1
fc["MSE_log"] = (np.log(fc.rv) - fc.fc_logrv) ** 2
fc["crash"] = fc.target.between(*CRASH)
daily = fc.groupby(["model", "h", "target"])[["QLIKE", "MSE_log"]].mean()
inw = lambda i: (i >= CRASH[0]) & (i <= CRASH[1])

def dmt(a, b, h, met="QLIKE", sample="all"):
    x = daily.loc[(a, h)][met] - daily.loc[(b, h)][met]
    if sample == "excl":
        x = x[~inw(x.index)]
    elif sample == "crash":
        x = x[inw(x.index)]
    return dm(x.dropna())

H = C.HORIZONS
pd.set_option("display.width", 220)
print(f"common sample rows per model/h: {len(ok):,}\n")
pq = fc[~fc.model.str.contains("_s[0-9]+$")].groupby(["model", "h"]).QLIKE.mean().unstack()
order = ECON + [m for c in CELLS for m in (c, c + "_tuned", c + "_tuned_r2", c + "_tuned_r3")]
print("Pooled QLIKE"); print(pq.loc[order].round(4).to_string())
pm = fc[~fc.model.str.contains("_s[0-9]+$")].groupby(["model", "h"]).MSE_log.mean().unstack()
print("\nPooled MSE_log"); print(pm.loc[order].round(4).to_string())

def table(pairs, met="QLIKE"):
    rows = []
    for lab, a, b in pairs:
        for smp in ["all", "excl"]:
            rows.append([lab, smp] + [round(dmt(a, b, h, met, smp), 2) for h in H])
    return pd.DataFrame(rows, columns=["pair", "sample"] + [f"h{h}" for h in H]).to_string(index=False)

print("\nDM vs logHAR, QLIKE (negative = better than logHAR)")
print(table([(m, m, "logHAR") for m in order if m not in ECON]))
print("\nDM vs logHAR, MSE_log")
print(table([(m, m, "logHAR") for m in CELLS + [c + "_tuned" for c in CELLS]], "MSE_log"))
print("\nDM tuned (rank 1) - default, QLIKE (negative = tuning helps)")
print(table([(c, c + "_tuned", c) for c in CELLS]))
print("\nDM B - A, QLIKE (positive = B worse)")
print(table([("B3-A3 default", "TFT_B3", "TFT_A3"), ("B3-A3 tuned", "TFT_B3_tuned", "TFT_A3_tuned"),
             ("B2-A2 default", "CHAIN_B2", "CHAIN_A2"), ("B2-A2 tuned", "CHAIN_B2_tuned", "CHAIN_A2_tuned")]))
print("\nDM tuned vs HARX_B1, QLIKE (negative = better than HARX_B1)")
print(table([(c + "_tuned", c + "_tuned", "HARX_B1") for c in CELLS]))

print("\nh=1 QLIKE in / outside the crash window")
c1 = fc[(fc.h == 1) & ~fc.model.str.contains("_s[0-9]+$")].groupby(["model", "crash"]).QLIKE.mean().unstack()
print(c1.loc[order].round(4).to_string())

print("\nPer-seed DM vs logHAR, QLIKE (10 seeds): min / median / max, #<-1.96, #<0, #>1.96")
rows = []
for c in CELLS:
    for base in [c, c + "_tuned"]:
        sm = sorted(m for m in daily.index.get_level_values(0).unique()
                    if m.startswith(base + "_s") and m[len(base) + 2:].isdigit())
        for smp in ["all", "excl"]:
            for h in H:
                t = np.array([dmt(m, "logHAR", h, "QLIKE", smp) for m in sm])
                rows.append(dict(model=base, n=len(sm), sample=smp, h=h, min=t.min(), med=np.median(t),
                                 max=t.max(), sig_better=(t < -1.96).sum(), neg=(t < 0).sum(),
                                 sig_worse=(t > 1.96).sum()))
print(pd.DataFrame(rows).round(2).to_string(index=False))
