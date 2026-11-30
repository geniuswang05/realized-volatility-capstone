"""
tft_two_factor.py
-----------------
Stage 2 of the pipeline: Temporal Fusion Transformer for daily log-RV
forecasting with two groups of exogenous factors.

Architecture follows Lim, Arik, Loeff & Pfister (2020),
"Temporal Fusion Transformers for Interpretable Multi-horizon Time Series
Forecasting" (the paper in `TFT methodology.pdf`). Equation numbers in the
comments refer to that paper:

    - Gated Linear Unit (GLU)                      Eq (5)
    - Gated Residual Network (GRN)                 Eq (2)-(4)
    - Variable Selection Network (VSN)             Eq (6)-(8)
    - Static covariate encoders (cs, cc, ch, ce)   Sec 4.3
    - LSTM seq2seq locality enhancement            Eq (17)
    - Static enrichment                            Eq (18)
    - Interpretable multi-head attention           Eq (13)-(16), (19)-(20)
    - Position-wise feed-forward + final gate      Eq (21)-(22)
    - Quantile outputs                             Eq (23), loss Eq (24)

Input specification (mapped to the paper's input types):

    Static covariates  s        : ticker identity (entity embedding)
    Past observed inputs z_t    : log-RV (the target's own history, i.e.
                                  "present/past squared returns"),
                                  macro factors  [VIX, CS, TS],
                                  style factors  [SMB, HML, MOM]
    Known future inputs x_t     : calendar features (day-of-week, month)
                                  -- known over both encoder and decoder

    Target y_{t+1..t+tau}       : daily log-RV, tau = 5 horizons

Data files (all already in this folder):
    data/taq_processed/combined/log_rv_daily_taq_all.parquet  (date x ticker)
    macro_factors.parquet                                     (VIX, CS, TS)
    style_factors.parquet                                     (SMB, HML, MOM)

Train/Val/Test presets (--split):
    v4    (default) : Train 2010..2017 | Val 2018-2019 | Test 2020-2023
                      -- aligned with comparison_figarch_vs_midas_v4.py so
                         TFT, FIGARCH-X and GARCH-MIDAS are evaluated on
                         identical test windows
    full            : Train 2010..2018 | Val 2019-2020 | Test 2021-2023
    covid           : Train 2010..2017 | Val 2018-2019 | Test 2020

Output format (aligned with v4):
    data/comparison/v4/sigma2_hat_tft.parquet
        h=1 variance forecasts, wide (date x ticker) -- same schema as
        sigma2_hat_figarch_x.parquet / sigma2_hat_garch_midas.parquet,
        so all three models drop into the same evaluation.
    data/comparison/v4/comparison_results_tft.csv
        v4-style per-ticker QLIKE/MSE table with winner column, across
        every model whose sigma2_hat cache is present.

    python tft_two_factor.py --compare-only
        skips training and just rebuilds the comparison table from the
        saved sigma2_hat parquets (use after the v4 FIGARCH-X run lands).

Evaluation:
    MSE / RMSE on log-RV (h=1 and h=5), QLIKE on RV levels,
    plus head-to-head vs cached GARCH-MIDAS (h=1, same test dates).
    Variable-selection weights are averaged over the test set and printed
    -- this is the interpretability output supporting the macro-vs-style
    factor hypothesis.

Usage:
    python tft_two_factor.py                 # train + evaluate
    python tft_two_factor.py --loss mse      # point forecast variant
    python tft_two_factor.py --ablation rv   # RV-only ablation (no factors)
    python tft_two_factor.py --ablation rv_macro
    python tft_two_factor.py --ablation full # default: RV + macro + style
    python tft_two_factor.py --split covid   # 2020-only test window

Requirements:
    pip install torch pandas numpy pyarrow
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────

SPLITS = {
    # name : (train_end, val_end, test_start, test_end)
    "v4":    ("2017-12-31", "2019-12-31", "2020-01-01", "2023-12-29"),
    "full":  ("2018-12-31", "2020-12-31", "2021-01-01", "2023-12-31"),
    "covid": ("2017-12-31", "2019-12-31", "2020-01-01", "2020-12-31"),
}
# Defaults; overridden in main() by --split.
TRAIN_END, VAL_END, TEST_START, TEST_END = SPLITS["v4"]

ENCODER_LEN = 63          # k  : ~3 months of daily history
DECODER_LEN = 5           # tau: forecast horizons t+1 .. t+5

D_MODEL   = 32            # hidden size shared across TFT (small dataset!)
N_HEADS   = 4
DROPOUT   = 0.2
QUANTILES = [0.1, 0.5, 0.9]

BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE   = 1000000          # early stopping on val loss
LR         = 1e-3
GRAD_CLIP  = 1.0
SEED       = 42

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
RV_PATH    = os.path.join(BASE_DIR, "data", "taq_processed", "combined",
                          "log_rv_daily_taq_all.parquet")
MACRO_PATH = os.path.join(BASE_DIR, "macro_factors.parquet")
STYLE_PATH = os.path.join(BASE_DIR, "style_factors.parquet")
OUT_DIR    = os.path.join(BASE_DIR, "data", "tft")
# v4-aligned comparison folder: sigma2_hat_* caches for all models live here
CMP_DIR    = os.path.join(BASE_DIR, "data", "comparison", "v4")
CMP_LEGACY = os.path.join(BASE_DIR, "data", "comparison")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CMP_DIR, exist_ok=True)

MACRO_COLS = ["VIX", "CS", "TS"]
STYLE_COLS = ["SMB", "HML", "MOM"]

# Ablation configurations: which observed inputs the TFT sees.
ABLATIONS = {
    "rv":       ["log_rv"],
    "rv_macro": ["log_rv"] + MACRO_COLS,
    "rv_style": ["log_rv"] + STYLE_COLS,
    "full":     ["log_rv"] + MACRO_COLS + STYLE_COLS,
}


# ══════════════════════════════════════════
# Model components (faithful to the paper)
# ══════════════════════════════════════════

class GLU(nn.Module):
    """Gated Linear Unit, Eq (5):  GLU(g) = sigmoid(W4 g + b4) * (W5 g + b5)."""

    def __init__(self, d_model):
        super().__init__()
        self.fc_gate = nn.Linear(d_model, d_model)
        self.fc_val  = nn.Linear(d_model, d_model)

    def forward(self, x):
        return torch.sigmoid(self.fc_gate(x)) * self.fc_val(x)


class GRN(nn.Module):
    """
    Gated Residual Network, Eq (2)-(4):

        eta2 = ELU(W2 a + W3 c + b2)
        eta1 = W1 eta2 + b1
        GRN(a, c) = LayerNorm(a + GLU(eta1))

    `d_in` may differ from `d_model`; a linear skip projection is used in
    that case so the residual connection is well-defined (standard in TFT
    implementations, incl. the authors' open-source code).
    `d_out` allows the VSN weight-GRN to output m_x dims (Eq 6).
    """

    def __init__(self, d_in, d_model, d_out=None, d_context=None, dropout=0.1):
        super().__init__()
        d_out = d_out or d_model
        self.fc_a = nn.Linear(d_in, d_model)                 # W2
        self.fc_c = (nn.Linear(d_context, d_model, bias=False)
                     if d_context else None)                 # W3
        self.elu  = nn.ELU()
        self.fc_1 = nn.Linear(d_model, d_out)                # W1
        self.drop = nn.Dropout(dropout)
        self.glu  = GLU(d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, a, c=None):
        eta2 = self.fc_a(a)
        if self.fc_c is not None and c is not None:
            # context is broadcast over the time dimension when needed
            while c.dim() < eta2.dim():
                c = c.unsqueeze(1)
            eta2 = eta2 + self.fc_c(c)
        eta2 = self.elu(eta2)
        eta1 = self.drop(self.fc_1(eta2))
        return self.norm(self.skip(a) + self.glu(eta1))


class VariableSelectionNetwork(nn.Module):
    """
    Variable Selection Network, Eq (6)-(8).

    Each of the m variables arrives as a d_model embedding xi^(j).
    Selection weights: v = Softmax(GRN_v(flatten(Xi), c_s))       Eq (6)
    Per-variable processing: xi~^(j) = GRN_j(xi^(j))              Eq (7)
    Combination: sum_j v_j * xi~^(j)                              Eq (8)
    """

    def __init__(self, n_vars, d_model, d_context=None, dropout=0.1):
        super().__init__()
        self.n_vars = n_vars
        self.weight_grn = GRN(n_vars * d_model, d_model, d_out=n_vars,
                              d_context=d_context, dropout=dropout)
        self.var_grns = nn.ModuleList(
            [GRN(d_model, d_model, dropout=dropout) for _ in range(n_vars)]
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, xi, c=None):
        """
        xi : (..., n_vars, d_model)
        returns combined (..., d_model) and weights (..., n_vars)
        """
        flat = xi.flatten(start_dim=-2)                       # (..., m*d)
        v = self.softmax(self.weight_grn(flat, c))            # (..., m)
        processed = torch.stack(
            [g(xi[..., j, :]) for j, g in enumerate(self.var_grns)], dim=-2
        )                                                     # (..., m, d)
        combined = (v.unsqueeze(-1) * processed).sum(dim=-2)  # (..., d)
        return combined, v


class InterpretableMultiHeadAttention(nn.Module):
    """
    Interpretable multi-head attention, Eq (13)-(16).

    Unlike canonical multi-head attention, all heads SHARE the value
    projection W_V, and head outputs are averaged (not concatenated), so
    the averaged attention matrix A~ is directly interpretable as temporal
    importance. d_attn = d_V = d_model / n_heads.
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_attn  = d_model // n_heads
        self.w_q = nn.ModuleList(
            [nn.Linear(d_model, self.d_attn) for _ in range(n_heads)])
        self.w_k = nn.ModuleList(
            [nn.Linear(d_model, self.d_attn) for _ in range(n_heads)])
        self.w_v = nn.Linear(d_model, self.d_attn)   # shared across heads
        self.w_h = nn.Linear(self.d_attn, d_model)   # final mapping W_H
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        """
        q,k,v : (B, N, d_model);  mask : (N, N) with True = blocked.
        Returns (B, N, d_model) and mean attention (B, N, N).
        """
        v_shared = self.w_v(v)                                 # (B,N,d_attn)
        head_outs, attns = [], []
        for h in range(self.n_heads):
            scores = torch.matmul(self.w_q[h](q), self.w_k[h](k).transpose(-2, -1))
            scores = scores / (self.d_attn ** 0.5)             # Eq (10)
            if mask is not None:
                scores = scores.masked_fill(mask, float("-inf"))
            a = self.drop(torch.softmax(scores, dim=-1))
            head_outs.append(torch.matmul(a, v_shared))        # Eq (16)
            attns.append(a)
        h_tilde = torch.stack(head_outs).mean(dim=0)           # Eq (15)
        attn_mean = torch.stack(attns).mean(dim=0)
        return self.w_h(h_tilde), attn_mean


class TemporalFusionTransformer(nn.Module):
    """
    Full TFT (Fig 2 of the paper), adapted to this dataset:

        static     : ticker id (1 categorical)
        observed   : n_obs continuous series (log-RV + factor subset)
        known      : day-of-week, month (2 categoricals, span enc+dec)
        output     : len(QUANTILES) quantiles x DECODER_LEN horizons
    """

    def __init__(self, n_obs, n_tickers, d_model=D_MODEL, n_heads=N_HEADS,
                 dropout=DROPOUT, n_quantiles=len(QUANTILES)):
        super().__init__()
        self.d_model = d_model

        # ── Input embeddings ──
        # entity embeddings for categoricals, linear transforms for reals
        self.ticker_emb = nn.Embedding(n_tickers, d_model)
        self.dow_emb    = nn.Embedding(5,  d_model)   # Mon..Fri
        self.month_emb  = nn.Embedding(12, d_model)
        self.obs_proj = nn.ModuleList(
            [nn.Linear(1, d_model) for _ in range(n_obs)])

        n_known = 2   # dow, month

        # ── Variable selection networks (separate per input type) ──
        self.static_vsn = VariableSelectionNetwork(1, d_model, dropout=dropout)
        self.past_vsn   = VariableSelectionNetwork(
            n_obs + n_known, d_model, d_context=d_model, dropout=dropout)
        self.future_vsn = VariableSelectionNetwork(
            n_known, d_model, d_context=d_model, dropout=dropout)

        # ── Static covariate encoders (Sec 4.3): four context vectors ──
        self.grn_cs = GRN(d_model, d_model, dropout=dropout)  # var selection ctx
        self.grn_cc = GRN(d_model, d_model, dropout=dropout)  # LSTM cell init
        self.grn_ch = GRN(d_model, d_model, dropout=dropout)  # LSTM hidden init
        self.grn_ce = GRN(d_model, d_model, dropout=dropout)  # static enrichment

        # ── Locality enhancement: LSTM seq2seq (Sec 4.5.1) ──
        self.lstm_enc = nn.LSTM(d_model, d_model, batch_first=True)
        self.lstm_dec = nn.LSTM(d_model, d_model, batch_first=True)
        self.post_lstm_glu  = GLU(d_model)
        self.post_lstm_norm = nn.LayerNorm(d_model)           # Eq (17)

        # ── Static enrichment (Sec 4.5.2, Eq 18) ──
        self.enrich_grn = GRN(d_model, d_model, d_context=d_model,
                              dropout=dropout)

        # ── Temporal self-attention (Sec 4.5.3) ──
        self.attention = InterpretableMultiHeadAttention(
            d_model, n_heads, dropout=dropout)
        self.post_attn_glu  = GLU(d_model)
        self.post_attn_norm = nn.LayerNorm(d_model)           # Eq (20)

        # ── Position-wise feed-forward (Sec 4.5.4) ──
        self.ff_grn = GRN(d_model, d_model, dropout=dropout)  # Eq (21)
        self.final_glu  = GLU(d_model)
        self.final_norm = nn.LayerNorm(d_model)               # Eq (22)

        # ── Quantile output heads (Eq 23) ──
        self.output = nn.Linear(d_model, n_quantiles)

    def forward(self, obs_past, dow, month, ticker):
        """
        obs_past : (B, k, n_obs)   observed reals over encoder window
        dow      : (B, k+tau)      day-of-week ids over enc+dec
        month    : (B, k+tau)      month ids over enc+dec
        ticker   : (B,)            ticker id

        Returns:
            y_hat     : (B, tau, n_quantiles)
            vsn_past  : (B, k, n_obs+2)  past variable-selection weights
            attn      : (B, k+tau, k+tau)
        """
        B, k, n_obs = obs_past.shape
        tau = dow.shape[1] - k

        # ── Static: embed + VSN + 4 context vectors ──
        s_emb = self.ticker_emb(ticker).unsqueeze(1)           # (B,1,d)
        zeta, _ = self.static_vsn(s_emb)                       # (B,d)
        cs = self.grn_cs(zeta)
        cc = self.grn_cc(zeta)
        ch = self.grn_ch(zeta)
        ce = self.grn_ce(zeta)

        # ── Embed time-varying inputs ──
        dow_e   = self.dow_emb(dow)                            # (B,k+tau,d)
        month_e = self.month_emb(month)
        obs_e = torch.stack(
            [p(obs_past[..., j:j+1]) for j, p in enumerate(self.obs_proj)],
            dim=-2)                                            # (B,k,n_obs,d)

        # past VSN input: observed + known (known available in the past too)
        past_known = torch.stack([dow_e[:, :k], month_e[:, :k]], dim=-2)
        xi_past = torch.cat([obs_e, past_known], dim=-2)       # (B,k,m,d)
        xi_fut  = torch.stack([dow_e[:, k:], month_e[:, k:]], dim=-2)

        past_in, vsn_past = self.past_vsn(xi_past, cs)         # (B,k,d)
        fut_in,  _        = self.future_vsn(xi_fut, cs)        # (B,tau,d)

        # ── LSTM seq2seq, initialized with static contexts (cc, ch) ──
        h0 = ch.unsqueeze(0).contiguous()
        c0 = cc.unsqueeze(0).contiguous()
        enc_out, (h_n, c_n) = self.lstm_enc(past_in, (h0, c0))
        dec_out, _          = self.lstm_dec(fut_in, (h_n, c_n))
        lstm_out = torch.cat([enc_out, dec_out], dim=1)        # (B,k+tau,d)
        lstm_in  = torch.cat([past_in, fut_in],  dim=1)

        # gated skip over the seq2seq layer, Eq (17)
        phi = self.post_lstm_norm(lstm_in + self.post_lstm_glu(lstm_out))

        # ── Static enrichment, Eq (18) ──
        theta = self.enrich_grn(phi, ce)

        # ── Masked interpretable self-attention, Eq (19)-(20) ──
        N = k + tau
        causal_mask = torch.triu(
            torch.ones(N, N, dtype=torch.bool, device=theta.device),
            diagonal=1)
        b_attn, attn = self.attention(theta, theta, theta, causal_mask)
        delta = self.post_attn_norm(theta + self.post_attn_glu(b_attn))

        # ── Position-wise FF + gated skip over the whole block, Eq (21)-(22) ──
        psi = self.ff_grn(delta)
        psi_tilde = self.final_norm(phi + self.final_glu(psi))

        # ── Quantile outputs on decoder positions only, Eq (23) ──
        y_hat = self.output(psi_tilde[:, k:, :])               # (B,tau,Q)
        return y_hat, vsn_past, attn


def quantile_loss(y_hat, y, quantiles=QUANTILES):
    """Quantile (pinball) loss, Eq (24), summed over quantiles & horizons."""
    losses = []
    for i, q in enumerate(quantiles):
        err = y - y_hat[..., i]
        losses.append(torch.max(q * err, (q - 1) * err))
    return torch.stack(losses, dim=-1).mean()


# ══════════════════════════════════════════
# Dataset construction
# ══════════════════════════════════════════

class RVWindowDataset(Dataset):
    """
    Sliding windows over the (date x ticker) panel.

    A sample anchored at day t (per ticker):
        encoder  : days [t-k+1 .. t]   -> observed inputs
        decoder  : days [t+1 .. t+5]   -> targets + known calendar inputs

    Split assignment (no leakage):
        train : last target date <= TRAIN_END
        val   : first target date > TRAIN_END and last target <= VAL_END
        test  : first target date in [TEST_START, TEST_END]
    """

    def __init__(self, obs_panel, targets, dow, month, ticker_ids,
                 anchor_rows, forecast_dates):
        self.obs    = obs_panel        # (n_samples, k, n_obs) float32
        self.y      = targets          # (n_samples, tau)
        self.dow    = dow              # (n_samples, k+tau) int64
        self.month  = month
        self.ticker = ticker_ids       # (n_samples,) int64
        self.anchor_rows    = anchor_rows
        self.forecast_dates = forecast_dates   # date of t+1 per sample

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.obs[i], self.dow[i], self.month[i],
                self.ticker[i], self.y[i])


def build_datasets(ablation="full"):
    """Load panels, standardize on train stats only, cut windows."""
    print("Loading data ...")
    log_rv = pd.read_parquet(RV_PATH)
    macro  = pd.read_parquet(MACRO_PATH)
    style  = pd.read_parquet(STYLE_PATH)

    common = log_rv.index.intersection(macro.index).intersection(style.index)
    log_rv, macro, style = (df.loc[common] for df in (log_rv, macro, style))
    dates   = common
    tickers = log_rv.columns.tolist()
    print(f"  {len(tickers)} tickers x {len(dates)} days "
          f"({dates[0].date()} .. {dates[-1].date()})")

    train_mask = dates <= TRAIN_END

    # ── Standardization: train-period stats only (no look-ahead) ──
    # log-RV per ticker; factors globally.
    rv_mu  = log_rv[train_mask].mean()
    rv_sd  = log_rv[train_mask].std().clip(lower=1e-8)
    rv_z   = (log_rv - rv_mu) / rv_sd

    fac = pd.concat([macro, style], axis=1)
    fac_mu = fac[train_mask].mean()
    fac_sd = fac[train_mask].std().clip(lower=1e-8)
    fac_z  = (fac - fac_mu) / fac_sd

    obs_cols = ABLATIONS[ablation]
    n_obs = len(obs_cols)
    print(f"  Ablation '{ablation}': observed inputs = {obs_cols}")

    dow_arr   = dates.dayofweek.values.astype(np.int64)      # 0..4
    month_arr = (dates.month.values - 1).astype(np.int64)    # 0..11

    k, tau = ENCODER_LEN, DECODER_LEN
    T = len(dates)

    splits = {"train": [], "val": [], "test": []}

    for ti, tk in enumerate(tickers):
        rv_col = rv_z[tk].values.astype(np.float32)

        # per-sample observed matrix columns, in obs_cols order
        cols = []
        for c in obs_cols:
            if c == "log_rv":
                cols.append(rv_col)
            else:
                cols.append(fac_z[c].values.astype(np.float32))
        obs_mat = np.column_stack(cols)                       # (T, n_obs)

        for t in range(k - 1, T - tau):
            enc = slice(t - k + 1, t + 1)
            dec = slice(t + 1, t + 1 + tau)

            y = rv_col[dec]
            window_obs = obs_mat[enc]
            if not (np.isfinite(y).all() and np.isfinite(window_obs).all()):
                continue

            d_first, d_last = dates[t + 1], dates[t + tau]
            if d_last <= pd.Timestamp(TRAIN_END):
                split = "train"
            elif (d_first > pd.Timestamp(TRAIN_END)
                  and d_last <= pd.Timestamp(VAL_END)):
                split = "val"
            elif (pd.Timestamp(TEST_START) <= d_first
                  <= pd.Timestamp(TEST_END)):
                split = "test"
            else:
                continue

            splits[split].append((
                window_obs,
                dow_arr[t - k + 1: t + 1 + tau],
                month_arr[t - k + 1: t + 1 + tau],
                ti, y, t, d_first,
            ))

    datasets = {}
    for name, rows in splits.items():
        if not rows:
            raise RuntimeError(f"No samples in split '{name}'")
        obs    = torch.from_numpy(np.stack([r[0] for r in rows]))
        dow    = torch.from_numpy(np.stack([r[1] for r in rows]))
        month  = torch.from_numpy(np.stack([r[2] for r in rows]))
        tk_ids = torch.tensor([r[3] for r in rows], dtype=torch.int64)
        ys     = torch.from_numpy(np.stack([r[4] for r in rows]))
        anchors        = np.array([r[5] for r in rows])
        forecast_dates = pd.DatetimeIndex([r[6] for r in rows])
        datasets[name] = RVWindowDataset(obs, ys, dow, month, tk_ids,
                                         anchors, forecast_dates)
        print(f"  {name:5s}: {len(rows):6d} samples")

    norm = {"rv_mu": rv_mu, "rv_sd": rv_sd}
    return datasets, tickers, obs_cols, norm


# ══════════════════════════════════════════
# Training
# ══════════════════════════════════════════

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_epoch(model, loader, device, loss_mode, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for obs, dow, month, ticker, y in loader:
            obs, dow, month, ticker, y = (
                x.to(device) for x in (obs, dow, month, ticker, y))
            y_hat, _, _ = model(obs, dow, month, ticker)
            if loss_mode == "quantile":
                loss = quantile_loss(y_hat, y)
            else:   # pure point-forecast variant: train P50 head with MSE
                loss = ((y_hat[..., 1] - y) ** 2).mean()
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
    return total / n


def train_model(model, datasets, device, loss_mode):
    train_loader = DataLoader(datasets["train"], batch_size=BATCH_SIZE,
                              shuffle=True)
    val_loader   = DataLoader(datasets["val"], batch_size=1024)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best_val, best_state, bad_epochs = np.inf, None, 0

    print(f"\nTraining on {device} ...")
    for epoch in range(1, MAX_EPOCHS + 1):
        tr = run_epoch(model, train_loader, device, loss_mode, optimizer)
        va = run_epoch(model, val_loader,   device, loss_mode)
        marker = ""
        if va < best_val - 1e-5:
            best_val, bad_epochs = va, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            marker = "  *"
        else:
            bad_epochs += 1
        print(f"  epoch {epoch:3d} | train {tr:.4f} | val {va:.4f}{marker}")
        if bad_epochs >= PATIENCE:
            print(f"  early stop (no val improvement for {PATIENCE} epochs)")
            break

    model.load_state_dict(best_state)
    return model


# ══════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════

def qlike_np(rv_act, sigma2_fc):
    r = rv_act / np.clip(sigma2_fc, 1e-12, None)
    return float(np.nanmean(r - np.log(r) - 1))


def evaluate(model, datasets, tickers, obs_cols, norm, device):
    """Test-set metrics per horizon + VSN importance + v4-format export."""
    test = datasets["test"]
    loader = DataLoader(test, batch_size=1024)

    model.eval()
    preds, actuals, vsn_sum = [], [], None
    with torch.no_grad():
        for obs, dow, month, ticker, y in loader:
            y_hat, vsn, _ = model(obs.to(device), dow.to(device),
                                  month.to(device), ticker.to(device))
            preds.append(y_hat[..., 1].cpu().numpy())    # P50
            actuals.append(y.numpy())
            w = vsn.mean(dim=(0, 1)).cpu().numpy()       # avg over batch,time
            vsn_sum = w * len(y) if vsn_sum is None else vsn_sum + w * len(y)

    pred = np.concatenate(preds)                          # (n, tau) z-scored
    act  = np.concatenate(actuals)
    vsn_avg = vsn_sum / len(test)

    # de-standardize per ticker (back to log-RV units)
    tk_ids = test.ticker.numpy()
    mu = norm["rv_mu"].values[tk_ids][:, None]
    sd = norm["rv_sd"].values[tk_ids][:, None]
    pred_lrv = pred * sd + mu
    act_lrv  = act  * sd + mu

    print("\n" + "=" * 64)
    print(f"TFT TEST RESULTS  ({TEST_START} .. {TEST_END})")
    print("=" * 64)
    print(f"{'horizon':>8} {'MSE(logRV)':>12} {'RMSE':>8} {'QLIKE':>8}")
    for h in range(DECODER_LEN):
        e = pred_lrv[:, h] - act_lrv[:, h]
        mse  = float(np.mean(e ** 2))
        ql   = qlike_np(np.exp(act_lrv[:, h]), np.exp(pred_lrv[:, h]))
        print(f"  h={h+1:<4d} {mse:>12.4f} {np.sqrt(mse):>8.4f} {ql:>8.4f}")

    # ── Variable importance (past VSN, averaged over test set) ──
    var_names = obs_cols + ["day_of_week", "month"]
    print("\nPast-input variable selection weights (test-set average):")
    for name, w in sorted(zip(var_names, vsn_avg), key=lambda x: -x[1]):
        print(f"  {name:<12s} {w:.3f}  {'#' * int(round(w * 40))}")

    # ── Export h=1 forecasts in the v4 wide format (date x ticker) ──
    # exp(P50 of log-RV) = median RV forecast (monotone transform), stored
    # as variance levels -- same schema as sigma2_hat_figarch_x.parquet.
    h1 = pd.DataFrame({
        "date":   test.forecast_dates,
        "ticker": [tickers[i] for i in tk_ids],
        "sigma2": np.exp(pred_lrv[:, 0]),
    })
    sigma2_tft = h1.pivot_table(index="date", columns="ticker",
                                values="sigma2")
    sigma2_tft.index.name = "date"

    # save all-horizon forecasts for downstream analysis (DM tests, plots)
    out = pd.DataFrame({
        "date":   test.forecast_dates,
        "ticker": [tickers[i] for i in tk_ids],
        **{f"tft_lrv_h{h+1}": pred_lrv[:, h] for h in range(DECODER_LEN)},
        **{f"act_lrv_h{h+1}": act_lrv[:, h] for h in range(DECODER_LEN)},
    })
    return sigma2_tft, out, dict(zip(var_names, vsn_avg))


# ──────────────────────────────────────────
# v4-aligned multi-model comparison
# ──────────────────────────────────────────

def _find_cache(fname):
    """Look for a sigma2_hat cache in the v4 dir first, then legacy."""
    for d in (CMP_DIR, CMP_LEGACY):
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None


def compare_models():
    """
    v4-style evaluation table across every model whose one-step sigma2_hat
    cache is available. Mirrors evaluate() in
    comparison_figarch_vs_midas_v4.py: per-ticker QLIKE (RV levels) and
    MSE (log scale), per-model validity masks, winner by QLIKE.
    """
    log_rv = pd.read_parquet(RV_PATH)

    caches = {
        "TFT":         "sigma2_hat_tft.parquet",
        "FIGARCH-X":   "sigma2_hat_figarch_x.parquet",
        "GARCH-MIDAS": "sigma2_hat_garch_midas.parquet",
    }
    models = {}
    print("\nLoading sigma2_hat caches ...")
    for name, fname in caches.items():
        p = _find_cache(fname)
        if p is None:
            print(f"  {name:<12s}: not found -- skipped")
            continue
        models[name] = pd.read_parquet(p).reindex(log_rv.index)
        print(f"  {name:<12s}: {p}")

    if len(models) < 2:
        print("Fewer than two model caches available -- nothing to compare.")
        return None

    test_mask = (log_rv.index >= TEST_START) & (log_rv.index <= TEST_END)
    rv_test   = np.exp(log_rv[test_mask])

    records = []
    for ticker in log_rv.columns:
        rv_act = rv_test[ticker].values
        rec, ok_any = {"ticker": ticker}, True
        for name, s2 in models.items():
            fc = s2[ticker][test_mask].values
            ok = np.isfinite(rv_act) & np.isfinite(fc) & (fc > 0)
            if ok.sum() < 10:
                ok_any = False
                break
            rec[f"{name}_QLIKE"] = qlike_np(rv_act[ok], fc[ok])
            rec[f"{name}_MSE"]   = float(np.mean(
                (np.log(rv_act[ok]) - np.log(fc[ok])) ** 2))
            rec["n_obs"] = int(ok.sum())
        if ok_any:
            records.append(rec)

    df = pd.DataFrame(records)
    qcols = [f"{n}_QLIKE" for n in models]
    df["winner"] = df[qcols].idxmin(axis=1).str.replace("_QLIKE", "")

    print("\n" + "=" * 65)
    print(f"RESULTS: {' vs '.join(models)}  |  "
          f"Test: {TEST_START} to {TEST_END}")
    print("=" * 65)
    W = max(len(c) for c in qcols) + 2
    header = f"\n{'Ticker':<10}" + "".join(f"{c:>{W}}" for c in qcols) \
        + f"{'Winner':>14}"
    print(header)
    print("-" * len(header))
    for _, r in df.iterrows():
        print(f"{r['ticker']:<10}"
              + "".join(f"{r[c]:>{W}.4f}" for c in qcols)
              + f"{r['winner']:>14}")
    print("-" * len(header))
    m = df[[c for c in df.columns if c.endswith(("_QLIKE", "_MSE"))]].mean()
    print(f"{'MEAN':<10}" + "".join(f"{m[c]:>{W}.4f}" for c in qcols))
    mse_cols = [f"{n}_MSE" for n in models]
    print(f"{'MEAN MSE':<10}" + "".join(f"{m[c]:>{W}.4f}" for c in mse_cols))
    for name in models:
        wins = (df["winner"] == name).sum()
        print(f"{name} wins : {wins}/{len(df)} tickers")
    best = m[qcols].idxmin().replace("_QLIKE", "")
    print(f"\n→ Lowest mean QLIKE: {best}")

    out_path = os.path.join(CMP_DIR, "comparison_results_tft.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    return df


# ══════════════════════════════════════════
# Main
# ══════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", choices=list(ABLATIONS), default="full")
    ap.add_argument("--loss", choices=["quantile", "mse"], default="quantile")
    ap.add_argument("--split", choices=list(SPLITS), default="v4")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--compare-only", action="store_true",
                    help="skip training; rebuild the v4-style comparison "
                         "table from saved sigma2_hat caches")
    args = ap.parse_args()

    global TRAIN_END, VAL_END, TEST_START, TEST_END
    TRAIN_END, VAL_END, TEST_START, TEST_END = SPLITS[args.split]

    if args.compare_only:
        compare_models()
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 64)
    print("TFT (Lim et al. 2020)  |  log-RV + macro & style factors")
    print(f"Encoder {ENCODER_LEN}d | Horizons 1..{DECODER_LEN} | "
          f"d_model={D_MODEL} heads={N_HEADS} dropout={DROPOUT}")
    print(f"Loss: {args.loss} | Ablation: {args.ablation} | "
          f"Split: {args.split}")
    print(f"Train ..{TRAIN_END} | Val ..{VAL_END} | "
          f"Test {TEST_START}..{TEST_END}")
    print("=" * 64)

    datasets, tickers, obs_cols, norm = build_datasets(args.ablation)

    device = get_device()
    model = TemporalFusionTransformer(
        n_obs=len(obs_cols), n_tickers=len(tickers)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {n_params:,}")

    model = train_model(model, datasets, device, args.loss)

    sigma2_tft, forecasts, vsn = evaluate(
        model, datasets, tickers, obs_cols, norm, device)

    tag = f"{args.ablation}_{args.loss}_{args.split}"
    if args.seed != SEED:
        tag += f"_s{args.seed}"
    fc_path = os.path.join(OUT_DIR, f"tft_forecasts_{tag}.parquet")
    forecasts.to_parquet(fc_path, index=False)
    torch.save(model.state_dict(),
               os.path.join(OUT_DIR, f"tft_model_{tag}.pt"))
    pd.Series(vsn).to_csv(os.path.join(OUT_DIR, f"tft_vsn_{tag}.csv"))

    # v4-format cache: h=1 variance forecasts, wide (date x ticker).
    # Seed sweeps write their own caches so repeated runs don't clobber the
    # canonical one that compare_models() reads.
    s2_name = ("sigma2_hat_tft.parquet" if args.seed == SEED
               else f"sigma2_hat_tft_s{args.seed}.parquet")
    s2_path = os.path.join(CMP_DIR, s2_name)
    sigma2_tft.to_parquet(s2_path)
    print(f"\nSaved v4-format cache: {s2_path}")

    if args.seed == SEED:
        compare_models()

    print(f"\nSaved forecasts, model weights and VSN weights to {OUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
