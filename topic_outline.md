# Information or Architecture? Isolating the Source of Gains in Deep Learning Models for Realized Volatility Forecasting

**Topic outline**

Author #1 Name (NetID) — Major

## Supervision

- Supervisor #1 (email)

---

## Context

Volatility measures how much an asset's price fluctuates. It cannot be observed directly, so it
must be inferred from noisy data. That makes forecasting it both a hard problem in quantitative
finance and a demanding test for sequence models. The target is latent, the input carries very
little signal, and the standard benchmark is stronger than it looks.

That benchmark is the Heterogeneous Autoregressive model (HAR) of Corsi [1]. It is a linear
regression on three lagged averages of realized variance, taken over daily, weekly and monthly
horizons. HAR has four parameters and has resisted fifteen years of attempts to displace it.
Recent deep learning work reports beating it. Examples include the Temporal Fusion Transformer
(TFT) of Lim et al. [2], the dilated-convolution architecture of Moreno-Pino and Zohren [3],
and the machine-learning comparisons of Christensen et al. [4].

These comparisons are confounded along three axes that are rarely separated.

**Information asymmetry.** Neural models are usually fed realized measures built from intraday
data. GARCH-family baselines [5, 6] are estimated on daily returns. The two never see the same
information set, so a reported architectural gain may in fact be a data gain.

**Calibration.** The QLIKE loss used throughout this literature is sensitive to systematic
level bias. Patton [7] shows which loss functions preserve forecast rankings when the
volatility proxy is noisy. A model can still lose badly for reasons unrelated to forecasting
skill if its variance forecasts are mis-scaled against the evaluation target.

**Algorithmic randomness.** A trained network is a randomized decision rule. Refit it with a
different random seed and its forecasts change. The Diebold-Mariano test [8] used to certify
significance treats a forecast as a deterministic function of the data.

Preliminary work suggests all three matter in practice. The panel covers ten US large-cap
equities, using five-minute realized variance computed from raw WRDS TAQ data for 2010 to 2023.
An early comparison had a from-scratch TFT beating FIGARCH-X and GARCH-MIDAS on ten tickers out
of ten. That result reversed once HAR was restored to the benchmark set and the baselines'
level bias was measured. Both econometric models turned out to be mis-scaled by roughly a
factor of two, in opposite directions, and HAR outperformed the neural model. Across six random
seeds, the Diebold-Mariano verdict against HAR flipped on one.

This project asks the question those observations raise. **When a deep model beats an
econometric benchmark at volatility forecasting, does the gain come from the architecture or
from the information the architecture was given?**

## Objectives

The final deliverable is a reproducible evaluation framework that separates these two sources
of improvement on a common panel, together with the evidence it produces.

Two model classes are crossed with three input sets. The models are HAR, the linear benchmark,
and the TFT, the flexible alternative. The input sets grow in informational content. Set A is
realized variance history alone. Set B adds historical covariates, namely macroeconomic factors
(VIX, credit spread, term spread) and Fama-French-Carhart style factors. Set C adds scheduled
future events, namely earnings announcement and FOMC meeting dates, which enter through the
TFT's known-future input channel. Reading down a column measures the value of information.
Reading across a row measures the value of architecture at fixed information. All neural
results are reported as distributions over random seeds rather than single runs, and every
model comparison is preceded by an explicit calibration check.

The empirical panel cannot reveal why a given result occurs, so the framework is complemented
by a simulation study in which latent variance is known by construction. Filters are scored on
a normalized efficiency scale. A constant-variance filter scores zero, and the oracle
conditional variance under the true data-generating process scores one. The filters are ordered
by how much structure they assume, running from a correctly specified GARCH recursion through
intermediate parametric filters to an unrestricted flexible filter. This isolates the price of
correct specification in a high-noise regime and supplies the mechanism behind whatever the
empirical grid shows.

Work plan:

1. Consolidate the data layer, covering the realized variance panel, daily returns, and the
   event calendars. Earnings dates are aligned to trading days by announcement timing, and FOMC
   dates are collected for the full sample.
2. Establish the benchmark set and the evaluation protocol. Baselines are HAR, GARCH, FIGARCH-X
   and GARCH-MIDAS. Losses are QLIKE and log-MSE. Every model reports its median ratio of
   forecast to realized variance before any accuracy claim is made.
3. Implement seed-aware inference. All neural results use multi-seed training, and
   Diebold-Mariano and Model Confidence Set procedures are applied to seed distributions rather
   than single runs.
4. Run the input-set ablation grid across both model classes and quantify the three differences
   that carry the argument.
5. Extend the TFT to accept scheduled events in its known-future channel. Distance to the next
   earnings announcement and to the next FOMC decision are encoded so the multi-horizon decoder
   can condition on events falling inside the forecast window.
6. Build the simulation study. Data-generating processes span a misspecification dial running
   from a correctly specified GARCH process through regime-switching and jump contamination.
   Each filter is placed on the efficiency scale to identify whether and where the parametric
   and flexible filters cross.
7. Translate the statistical results into a risk-management metric. A Value-at-Risk backtest
   with Kupiec and Christoffersen coverage tests corrects for the mismatch between intraday
   realized variance and close-to-close returns.
8. Write up the framework, results and limitations, and prepare the Symposium presentation.

## References

[1] F. Corsi, "A simple approximate long-memory model of realized volatility," *Journal of
Financial Econometrics*, vol. 7, no. 2, pp. 174–196, 2009.

[2] B. Lim, S. Ö. Arık, N. Loeff, and T. Pfister, "Temporal fusion transformers for
interpretable multi-horizon time series forecasting," *International Journal of Forecasting*,
vol. 37, no. 4, pp. 1748–1764, 2021.

[3] F. Moreno-Pino and S. Zohren, "DeepVol: volatility forecasting from high-frequency data
with dilated causal convolutions," *Quantitative Finance*, vol. 24, no. 8, 2024.

[4] K. Christensen, M. Siggaard, and B. Veliyev, "A machine learning approach to volatility
forecasting," *Journal of Financial Econometrics*, vol. 21, no. 5, pp. 1680–1727, 2023.

[5] R. T. Baillie, T. Bollerslev, and H. O. Mikkelsen, "Fractionally integrated generalized
autoregressive conditional heteroskedasticity," *Journal of Econometrics*, vol. 74, no. 1,
pp. 3–30, 1996.

[6] R. F. Engle, E. Ghysels, and B. Sohn, "Stock market volatility and macroeconomic
fundamentals," *Review of Economics and Statistics*, vol. 95, no. 3, pp. 776–797, 2013.

[7] A. J. Patton, "Volatility forecast comparison using imperfect volatility proxies,"
*Journal of Econometrics*, vol. 160, no. 1, pp. 246–256, 2011.

[8] F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," *Journal of Business &
Economic Statistics*, vol. 13, no. 3, pp. 253–263, 1995.
