# Information or Architecture?

An NYU Shanghai data science capstone on forecasting daily realized variance.
The experiment crosses three information sets with three model designs to
measure how forecast accuracy changes at fixed inputs or fixed architecture.

| Inputs | Log-HAR / HAR-X | Log-HAR → residual TFT | Standalone TFT |
| --- | --- | --- | --- |
| A · Realized variance history | `logHAR` | `CHAIN_A2` | `TFT_A3` |
| B · A + six market factors | `HARX_B1` | `CHAIN_B2` | `TFT_B3` |
| C · A + earnings and scheduled FOMC events | `HARX_C1` | `CHAIN_C2` | `TFT_C3` |

The sample is a balanced panel of 86 stocks from 2010–2023. The target is
open-to-close five-minute realized variance on a single trading day, one to
five trading days ahead. Models refit annually on expanding windows and are
scored on 2020–2023. The primary neural specification selects hyperparameters
on 2019 validation loss and averages P50 forecasts from 10 CUDA seeds.
Rank 2 and rank 3 are sensitivity checks.

The earnings source records realized release dates. Using those dates for
future events assumes the effective release day was known at forecast origin.
Scheduled FOMC cancellations take effect from their announcement date.

## Results and documentation

Rank-1 C② has the lowest QLIKE among the nine primary cells at all five
horizons. Its QLIKE advantage over C① is detectable at horizons 2–5 by the
panel Diebold–Mariano test, while C① has lower log-MSE at every horizon.

- [Project outline, decisions, and results](PROJECT_OUTLINE.md)
- [Primary 3×3 results](results/baselines/yearly_expanding/grid_metrics.csv)
- [Matched comparisons across information sets and architectures](results/baselines/yearly_expanding/grid_dm.csv)
- [Pooled forecast losses](results/baselines/yearly_expanding/metrics_pooled.csv)
- [Panel Diebold–Mariano tests](results/baselines/yearly_expanding/dm_vs_logHAR.csv)
- [Calibration, per-seed tests, and Model Confidence Sets](results/baselines/yearly_expanding/diagnostics/)
- [Literature review](literature_review/src/lit_review.md)
- [Progress report source](progress_report/progress_report.tex)

## Reproducing the experiment

The Python pipeline uses NumPy, pandas, PyArrow, SciPy, statsmodels, arch, and
PyTorch. Data acquisition from WRDS also requires the `wrds` package and
institutional access. Use the source and build scripts to prepare the inputs
under `panel/` and `data/`. Raw market data, the derived stock-day panel,
row-level forecasts, and model binaries are kept in the research workspace.
The repository includes aggregate evaluation tables and training summaries.

With inputs in place, from the repository root:

```bash
python baselines/run_econometric.py
python baselines/run_econometric.py --models HARX_C1
python baselines/evaluate.py
python baselines/diagnostics.py --neural tuned
python baselines/grid_summary.py  # requires all nine primary forecasts
```

For the neural runs, see the Slurm templates under [hpc/](hpc/). Those scripts
use the project's NYU Torch paths and environment. Sync merged forecasts into
`results/baselines/yearly_expanding/forecasts/` and seed outputs into the
adjacent `tft/` directory before evaluation.
