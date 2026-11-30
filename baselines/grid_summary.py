"""Assemble the primary 3×3 grid and matched panel DM comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from evaluate import dm

GRID = {
    "A1": "logHAR", "A2": "CHAIN_A2_tuned", "A3": "TFT_A3_tuned",
    "B1": "HARX_B1", "B2": "CHAIN_B2_tuned", "B3": "TFT_B3_tuned",
    "C1": "HARX_C1", "C2": "CHAIN_C2_tuned", "C3": "TFT_C3_tuned",
}
METRICS = ["QLIKE", "MSE_log"]
KEY = ["ticker", "h", "origin", "target"]
CRASH = pd.Timestamp("2020-02-24"), pd.Timestamp("2020-04-30")


def main():
    root = Path(C.OUT_DIR) / C.DEFAULT_SCHEME
    rv, _ = C.load_panel(verbose=False)
    actual = rv.stack().rename("rv").reset_index().rename(columns={"date": "target"})
    daily, summaries = {}, []
    expected = None
    for cell, model in GRID.items():
        f = pd.read_parquet(root / "forecasts" / f"{model}.parquet").sort_values(KEY)
        idx = pd.MultiIndex.from_frame(f[KEY])
        if not idx.is_unique or (expected is not None and not expected.equals(idx)):
            raise ValueError(f"{model}: forecast keys do not match the common test panel")
        expected = idx
        f = f.merge(actual, on=["ticker", "target"], how="left", validate="many_to_one")
        ratio = f.rv / f.fc_rv
        if not (np.isfinite(ratio).all() and ratio.gt(0).all() and np.isfinite(f.fc_logrv).all()):
            raise ValueError(f"{model}: invalid forecast or realized variance")
        f["QLIKE"] = ratio - np.log(ratio) - 1
        f["MSE_log"] = (np.log(f.rv) - f.fc_logrv) ** 2
        daily[cell] = f.groupby(["h", "target"])[METRICS].mean()
        summary = f.groupby("h")[METRICS].mean()
        summary["median_forecast_to_rv"] = (1 / ratio).groupby(f.h).median()
        summaries.append(summary.assign(cell=cell, model=model).reset_index())

    comparisons = []
    for cell, by_day in daily.items():
        row, column = cell
        benchmarks = [f"{r}{column}" for r in "AB" if r < row]
        benchmarks += [f"{row}{c}" for c in "12" if c < column]
        for bench in benchmarks:
            diff = by_day - daily[bench]
            crash = diff.index.get_level_values("target").to_series().between(*CRASH).to_numpy()
            for label, sample in (("all", diff), ("exclude_crash", diff[~crash])):
                for h, series in sample.groupby(level="h"):
                    comparisons.extend(
                        dict(cell=cell, benchmark=bench, sample=label, h=h, metric=m,
                             mean_loss_difference=series[m].mean(), dm_t=dm(series[m]))
                        for m in METRICS
                    )
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(root / "grid_metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(root / "grid_dm.csv", index=False)
    print(summary.pivot(index="cell", columns="h", values="QLIKE").round(5).to_string())


if __name__ == "__main__":
    main()
