"""
tft_run.py
----------
Columns (2) and (3) of the 3x3 design, input sets A, B and C (--inputs):
    A   observed = [ln RV]
    B   observed = [ln RV] + the six market series of common.load_exog
        (ln implied variance from VIX, credit spread, term spread, |SMB|,
        |HML|, |MOM|), the same transformed values HARX_B1 uses; they are
        common to all stocks and enter as past-observed inputs

    TFT_A3    stand-alone TFT, learns ln RV_{t+h} (TFT_B3 with --inputs B)
    CHAIN_A2  (--chain) HAR(A) -> TFT chain: the TFT learns the residual
              ln RV_{t+h} - logHAR_h(t). Stage 1 is logHAR estimated exactly
              as in run_econometric.py (same window, one regression per h),
              re-estimated at every refit; its in-sample fitted values give
              the residuals for the train / val windows (decided 11-06).
              Inputs, hyperparameters and seeds are those of TFT_A3, so the
              two cells differ only in the HAR stage. With a zero residual
              the chain forecast equals logHAR. CHAIN_B2 (--inputs B --chain)
              keeps the same stage 1 (A1's logHAR, decided 11-16), so A2 and
              B2 differ only in the stage-2 inputs.

Building blocks (GRN, VSN, interpretable attention, quantile loss) are
imported from ../tft_two_factor.py; this file only generalises the input
interface so that input sets B / C can be added without touching the model:

    static      ticker id (entity embedding)
    observed    n_obs real series, encoder window only   A: [ln RV]
    known       n_known real series, encoder + decoder   A/B: relative time
                                                         C: plus event features
                (C will add event dummies / days-to-event here)

The relative time index (position / k) is the one known input Lim et al.
(2020) always include; it carries no information about the series.

Estimation scheme: yearly_expanding, identical to the econometric models.
For the forecasts issued in year Y (refit origin o = last trading day of
Y-1), with all data since the sample start:
    train   windows whose last target <= 31 Dec of Y-2
    val     windows with all targets in Y-1 (early stopping)
    test    origins in the Y block (parameters then fixed for the year)
Inputs are standardized with statistics of data up to o: ln RV per ticker,
each market series over all dates (it is the same for every ticker). The target
is (ln RV_{t+h} - offset) / sd with offset = the ticker mean (A3) or the
logHAR fitted value (A2).
3 seeds per refit; the forecast is the seed-average of the P50.

    fc_logrv = offset + sd * mean_seed P50
    fc_rv    = exp(fc_logrv) * smearing_h,  smearing_h = mean of exp(y - P50)
               over the whole estimation sample (train + val), as for logHAR

Usage
    python baselines/tft_run.py                   # A3, seeds 0 1 2
    python baselines/tft_run.py --chain           # A2
    python baselines/tft_run.py --inputs B        # B3
    python baselines/tft_run.py --inputs B --chain   # B2
    python baselines/tft_run.py --seeds 0 --epochs 5   # quick check
    python baselines/tft_run.py --inputs B --tuned 1 --seeds 0 1 2 3 4 5 6 7 8 9
        # B3 with the rank-1 config of the search (select_config.py);
        # saved as TFT_B3_tuned (rank 2 / 3: TFT_B3_tuned_r2 / _r3)

Seeds split over processes / jobs (--parts, added 11-21): `--parts save`
trains only the given seeds and stores each (refit, seed) result in
<out_dir>/parts/<name>/<refit>_s<seed>.npz (existing files are skipped, so a
killed job is simply resubmitted); `--parts merge --seeds 0 ... 9` then builds
the outputs from the stored results with the same code as a single run, so
the merged files equal a single run over all seeds.
    python baselines/tft_run.py --inputs B --tuned 1 --parts save --seeds 0 5
    python baselines/tft_run.py --inputs B --tuned 1 --parts merge --seeds 0 1 2 3 4 5 6 7 8 9
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import common as C
from run_econometric import har_features

sys.path.insert(0, C.BASE_DIR)
from tft_two_factor import (GRN, GLU, VariableSelectionNetwork,     # noqa: E402
                            InterpretableMultiHeadAttention, quantile_loss,
                            get_device)

ENCODER_LEN = 63
D_MODEL, N_HEADS, DROPOUT = 32, 4, 0.2
QUANTILES = [0.1, 0.5, 0.9]
BATCH_SIZE, LR, GRAD_CLIP = 256, 1e-3, 1.0
MAX_EPOCHS, PATIENCE = 100, 10


class TFT(nn.Module):
    """Lim et al. (2020) TFT with real-valued observed and known inputs."""

    def __init__(self, n_obs, n_known, n_tickers, d=D_MODEL, n_heads=N_HEADS,
                 dropout=DROPOUT, n_q=len(QUANTILES)):
        super().__init__()
        self.ticker_emb = nn.Embedding(n_tickers, d)
        self.obs_proj = nn.ModuleList([nn.Linear(1, d) for _ in range(n_obs)])
        self.known_proj = nn.ModuleList([nn.Linear(1, d) for _ in range(n_known)])

        self.static_vsn = VariableSelectionNetwork(1, d, dropout=dropout)
        self.past_vsn = VariableSelectionNetwork(n_obs + n_known, d,
                                                 d_context=d, dropout=dropout)
        self.future_vsn = VariableSelectionNetwork(n_known, d, d_context=d,
                                                   dropout=dropout)
        self.grn_cs, self.grn_cc, self.grn_ch, self.grn_ce = (
            GRN(d, d, dropout=dropout) for _ in range(4))

        self.lstm_enc = nn.LSTM(d, d, batch_first=True)
        self.lstm_dec = nn.LSTM(d, d, batch_first=True)
        self.post_lstm_glu, self.post_lstm_norm = GLU(d), nn.LayerNorm(d)
        self.enrich_grn = GRN(d, d, d_context=d, dropout=dropout)
        self.attention = InterpretableMultiHeadAttention(d, n_heads, dropout)
        self.post_attn_glu, self.post_attn_norm = GLU(d), nn.LayerNorm(d)
        self.ff_grn = GRN(d, d, dropout=dropout)
        self.final_glu, self.final_norm = GLU(d), nn.LayerNorm(d)
        self.output = nn.Linear(d, n_q)

    @staticmethod
    def _embed(x, projs):
        return torch.stack([p(x[..., j:j + 1]) for j, p in enumerate(projs)],
                           dim=-2)

    def forward(self, obs, known, ticker):
        """obs (B,k,n_obs), known (B,k+tau,n_known), ticker (B,)"""
        k = obs.shape[1]
        zeta, _ = self.static_vsn(self.ticker_emb(ticker).unsqueeze(1))
        cs, cc, ch, ce = (g(zeta) for g in
                          (self.grn_cs, self.grn_cc, self.grn_ch, self.grn_ce))

        kn = self._embed(known, self.known_proj)               # (B,k+tau,m,d)
        xi_past = torch.cat([self._embed(obs, self.obs_proj), kn[:, :k]], -2)
        past_in, w_past = self.past_vsn(xi_past, cs)
        fut_in, _ = self.future_vsn(kn[:, k:], cs)

        enc, (h, c) = self.lstm_enc(past_in, (ch.unsqueeze(0).contiguous(),
                                              cc.unsqueeze(0).contiguous()))
        dec, _ = self.lstm_dec(fut_in, (h, c))
        lstm_in = torch.cat([past_in, fut_in], 1)
        phi = self.post_lstm_norm(lstm_in + self.post_lstm_glu(torch.cat([enc, dec], 1)))
        theta = self.enrich_grn(phi, ce)

        N = theta.shape[1]
        mask = torch.triu(torch.ones(N, N, dtype=torch.bool,
                                     device=theta.device), 1)
        b, attn = self.attention(theta, theta, theta, mask)
        delta = self.post_attn_norm(theta + self.post_attn_glu(b))
        psi = self.final_norm(phi + self.final_glu(self.ff_grn(delta)))
        return self.output(psi[:, k:]), w_past, attn


# ──────────────────────────────────────────
# Data
# ──────────────────────────────────────────

def build_inputs(rv, input_set):
    """
    Returns observed (T, n_tk, n_obs), standardized per ticker at each refit,
    plus calendar encoder/decoder inputs for C and their names.
    """
    lrv = np.log(rv).values[..., None]                          # (T, n_tk, 1)
    if input_set == "C":
        from event_inputs import NAMES, load_event_inputs
        history, future = load_event_inputs(rv.index, rv.columns)
        return lrv, history, future, ["ln_rv"], NAMES
    Z, z_names = C.load_exog(rv.index, input_set)               # (T, n_z)
    Z = np.repeat(Z[:, None, :], rv.shape[1], axis=1)           # same per ticker
    obs = np.concatenate([lrv, Z], axis=-1)
    return obs, None, None, ["ln_rv"] + z_names, []


def make_all_windows(rv, input_set):
    """
    Every (ticker, origin t) window, unstandardized:
        x (k, n_obs), known (k+tau, n_known), y (tau,) ln RV, NaN past T.
    """
    k, tau, T = ENCODER_LEN, C.H_MAX, len(rv)
    obs, event_history, event_future, obs_names, known_names = build_inputs(rv, input_set)
    lrv = np.log(rv).values
    rel_t = ((np.arange(k + tau) - (k - 1)) / k)[:, None]    # known: position
    lrv_pad = np.vstack([lrv, np.full((tau, lrv.shape[1]), np.nan)])

    X, TK, Y, O = [], [], [], []
    K = np.empty((rv.shape[1] * (T - k), k + tau, 1 + len(known_names)),
                 dtype=np.float32)
    for ti in range(rv.shape[1]):
        for t in range(k - 1, T - 1):
            x = obs[t - k + 1:t + 1, ti]
            if not np.isfinite(x).all():
                continue
            known = K[len(X)]
            known[:, :1] = rel_t
            if event_history is not None:
                known[:k, 1:] = event_history[t - k + 1:t + 1, ti]
                known[k:, 1:] = event_future[t, ti]
            X.append(x)
            TK.append(ti)
            Y.append(lrv_pad[t + 1:t + 1 + tau, ti])
            O.append(t)
    names = obs_names + ["rel_time"] + known_names
    return (np.array(X, np.float32), K[:len(X)], np.array(TK),
            np.array(Y, np.float32), np.array(O)), names


def har_fitted(lrv, o):
    """
    Stage 1 of the chain: logHAR estimated with data up to o, as in
    run_econometric.run_har (window from the sample start, one regression
    per h, targets t+h <= o). Returns fitted ln RV_{t+h | t}, shape
    (T, n_tk, H_MAX), for every t (NaN where the HAR lags are incomplete).
    """
    T, n_tk = lrv.shape
    out = np.full((T, n_tk, C.H_MAX), np.nan)
    for i in range(n_tk):
        X = har_features(lrv[:, i])
        for j, h in enumerate(C.HORIZONS):
            t = np.arange(0, o - h + 1)
            t = t[~np.isnan(X[t]).any(1)]
            beta, *_ = np.linalg.lstsq(X[t], lrv[t + h, i], rcond=None)
            out[:, i, j] = X @ beta
    return out


def refit_datasets(W, dates, o, blk, har=None):
    """
    Standardize with data up to o and cut train / val / test for one refit.
    har: output of har_fitted for this refit (chain) or None (stand-alone).
    """
    X, K, TK, Y, O = W
    tau = C.H_MAX
    yr = dates[o].year
    cut = dates.searchsorted(pd.Timestamp(f"{yr - 1}-12-31"), side="right") - 1
    # stats over dates <= o from the last encoder value of each window:
    # channel 0 (ln RV) per ticker, market channels pooled (same for all)
    last = X[:, -1, :]
    n_tk, n_obs = TK.max() + 1, X.shape[-1]
    mu = np.zeros((n_tk, n_obs), np.float32)      # float32 as X (MPS, and A
    sdx = np.ones((n_tk, n_obs), np.float32)      # reproduces bit for bit)
    for i in range(n_tk):
        sel = (TK == i) & (O <= o)
        mu[i, 0], sdx[i, 0] = last[sel, 0].mean(), last[sel, 0].std()
    if n_obs > 1:
        sel = O <= o
        mu[:, 1:] = last[sel, 1:].mean(0)
        sdx[:, 1:] = last[sel, 1:].std(0)
    sd = sdx[:, 0]
    offset = (np.repeat(mu[TK, 0, None], tau, 1) if har is None
              else har[O, TK]).astype(np.float32)

    masks = {"train": O + tau <= cut,
             "val": (O + 1 > cut) & (O + tau <= o),
             "test": np.isin(O, blk)}
    ds = {}
    for s, m in masks.items():
        m = m & (np.isfinite(Y - offset).all(1) if s != "test" else True)
        xz = (X[m] - mu[TK[m], None, :]) / sdx[TK[m], None, :]
        yz = (Y[m] - offset[m]) / sd[TK[m], None]
        ds[s] = dict(tensors=TensorDataset(torch.tensor(xz), torch.tensor(K[m]),
                                           torch.tensor(TK[m]), torch.tensor(yz)),
                     origin=O[m], ticker=TK[m], offset=offset[m])
    return ds, sd


# ──────────────────────────────────────────
# Train / predict
# ──────────────────────────────────────────

def run_epoch(model, loader, dev, opt=None):
    model.train(opt is not None)
    tot, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for x, kn, tk, y in loader:
            x, kn, tk, y = x.to(dev), kn.to(dev), tk.to(dev), y.to(dev)
            loss = quantile_loss(model(x, kn, tk)[0], y, QUANTILES)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
            tot += loss.item() * len(y)
            n += len(y)
    return tot / n


@torch.no_grad()
def predict(model, tensors, dev):
    model.eval()
    q, w = [], []
    for x, kn, tk, _ in DataLoader(tensors, batch_size=2048):
        yh, wp, _ = model(x.to(dev), kn.to(dev), tk.to(dev))
        q.append(yh.cpu().numpy())
        w.append(wp.mean(1).cpu().numpy())
    return np.concatenate(q), np.concatenate(w)       # (n,tau,Q), (n,m)


def train_one(ds, n_obs, n_known, n_tk, seed, dev, max_epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TFT(n_obs, n_known, n_tk, d=D_MODEL, n_heads=N_HEADS,
                dropout=DROPOUT).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    tr_loader = DataLoader(ds["train"]["tensors"], batch_size=BATCH_SIZE,
                           shuffle=True)
    va_loader = DataLoader(ds["val"]["tensors"], batch_size=2048)
    best, state, bad = np.inf, None, 0
    for ep in range(1, max_epochs + 1):
        tr = run_epoch(model, tr_loader, dev, opt)
        va = run_epoch(model, va_loader, dev)
        if va < best - 1e-5:
            best, bad = va, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"    seed {seed} epoch {ep:3d} | train {tr:.4f} | val {va:.4f}"
              f"{'  *' if bad == 0 else ''}", flush=True)
        if bad >= PATIENCE:
            break
    model.load_state_dict(state)
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="A", choices=["A", "B", "C"])
    ap.add_argument("--chain", action="store_true",
                    help="HAR(A) -> TFT chain (column 2) instead of stand-alone")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--tuned", type=int, default=None, metavar="RANK",
                    help="use this cell's rank-RANK config from the search "
                         "(select_config.ranking); default: fixed defaults")
    ap.add_argument("--parts", choices=["save", "merge"], default=None,
                    help="save: train --seeds, store per-seed results only; "
                         "merge: build the outputs from stored results")
    args = ap.parse_args()
    name = f"CHAIN_{args.inputs}2" if args.chain else f"TFT_{args.inputs}3"
    if args.tuned is not None:
        global D_MODEL, N_HEADS, DROPOUT, BATCH_SIZE, LR, GRAD_CLIP
        from select_config import ranking
        hp = ranking(name).set_index("rank").loc[args.tuned]
        D_MODEL, N_HEADS, DROPOUT = int(hp.d), int(hp.heads), float(hp.dropout)
        BATCH_SIZE, LR, GRAD_CLIP = int(hp.batch), float(hp.lr), float(hp.grad_norm)
        print(f"{name} rank-{args.tuned} config {int(hp.config)}: d {D_MODEL}, "
              f"heads {N_HEADS}, dropout {DROPOUT}, batch {BATCH_SIZE}, lr {LR}, "
              f"grad norm {GRAD_CLIP} (search mean val {hp.mean_val:.4f})")
        name += "_tuned" if args.tuned == 1 else f"_tuned_r{args.tuned}"
    scheme = "yearly_expanding"
    out_dir = os.path.join(C.OUT_DIR, scheme, "tft")
    os.makedirs(out_dir, exist_ok=True)

    rv, _ = C.load_panel()
    dates, tickers = rv.index, list(rv.columns)
    W, var_names = make_all_windows(rv, args.inputs)
    n_obs, n_known = W[0].shape[-1], W[1].shape[-1]
    dev = get_device()
    print(f"{name}: observed {var_names[:n_obs]}, known {var_names[n_obs:]}, "
          f"device {dev}")

    blks = C.refit_blocks(dates, C.origin_positions(dates), scheme)
    parts_dir = os.path.join(out_dir, "parts", name)
    part = lambda o, s: os.path.join(parts_dir, f"{dates[o].date()}_s{s}.npz")
    if args.parts == "save":
        os.makedirs(parts_dir, exist_ok=True)
    if args.parts == "merge":
        miss = [part(b[0], s) for b in blks for s in args.seeds
                if not os.path.exists(part(b[0], s))]
        if miss:
            raise FileNotFoundError(f"{len(miss)} parts missing, e.g. {miss[:3]}")
    frames, qframes, seed_frames, log, vsn = [], [], [], [], []
    for blk in blks:
        o = blk[0]
        har = har_fitted(np.log(rv.values), o) if args.chain else None
        ds, sd = refit_datasets(W, dates, o, blk, har)
        te, va = ds["test"], ds["val"]
        print(f"\nRefit at {dates[o].date()}: train {len(ds['train']['origin'])}, "
              f"val {len(va['origin'])}, test {len(te['origin'])} windows")

        destd = lambda q, tk, off: q * sd[tk][:, None, None] + off[..., None]
        q_test, q_in = [], []
        ins = torch.utils.data.ConcatDataset([ds["train"]["tensors"],
                                              va["tensors"]])
        ins_tk = np.concatenate([ds["train"]["ticker"], va["ticker"]])
        ins_off = np.concatenate([ds["train"]["offset"], va["offset"]])
        for s in args.seeds:
            if args.parts == "merge":
                z = np.load(part(o, s))
                r = dict(qt=z["qt"], qi=z["qi"], vsn=z["vsn"],
                         best=float(z["best"]), secs=int(z["secs"]))
            elif args.parts == "save" and os.path.exists(part(o, s)):
                print(f"  seed {s}: part exists, skipped")
                continue
            else:
                t0 = time.time()
                model, best = train_one(ds, n_obs, n_known, len(tickers), s,
                                        dev, args.epochs)
                qt, w = predict(model, te["tensors"], dev)
                qi, _ = predict(model, ins, dev)
                r = dict(qt=destd(qt, te["ticker"], te["offset"]),
                         qi=destd(qi, ins_tk, ins_off), vsn=w.mean(0),
                         best=best, secs=round(time.time() - t0))
                print(f"  seed {s}: best val loss {best:.4f} ({r['secs']}s)")
                if args.parts == "save":
                    tmp = part(o, s)[:-4] + ".tmp.npz"
                    np.savez(tmp, **r)
                    os.replace(tmp, part(o, s))        # never a half-written part
                    continue
            q_test.append(r["qt"])
            q_in.append(r["qi"])
            vsn.append(r["vsn"])
            log.append(dict(refit=dates[o].date(), seed=s, best_val_loss=r["best"],
                            secs=r["secs"]))
        if args.parts == "save":
            continue

        qt, qi = np.mean(q_test, 0), np.mean(q_in, 0)           # seed ensemble
        yi = np.concatenate([ds["train"]["tensors"].tensors[3].numpy(),
                             va["tensors"].tensors[3].numpy()])
        yi = yi * sd[ins_tk][:, None] + ins_off
        smear = np.mean(np.exp(yi - qi[..., 1]), axis=0)        # (tau,)
        print("  smearing by h:", np.round(smear, 3))

        for ti, tk in enumerate(tickers):
            m = te["ticker"] == ti
            org = te["origin"][m]
            p50 = qt[m, :, 1]
            frames.append(C.forecast_frame(name, tk, dates, org, p50,
                                           np.exp(p50) * smear))
            for qi, qn in enumerate(QUANTILES):
                g = C.forecast_frame(name, tk, dates, org, qt[m, :, qi], qt[m, :, qi])
                qframes.append(g.assign(q=qn)[["model", "ticker", "h", "origin",
                                               "target", "q", "fc_logrv"]])
            for s, q in zip(args.seeds, q_test):
                p = q[m, :, 1]
                seed_frames.append(C.forecast_frame(f"{name}_s{s}", tk, dates,
                                                    org, p, np.exp(p) * smear))

    if args.parts == "save":
        print(f"\nSaved parts for seeds {args.seeds} in {parts_dir}")
        return
    C.save_forecasts(pd.concat(frames, ignore_index=True), name, scheme)
    pd.concat(qframes, ignore_index=True).to_parquet(
        os.path.join(out_dir, f"{name}_quantiles.parquet"), index=False)
    pd.concat(seed_frames, ignore_index=True).to_parquet(
        os.path.join(out_dir, f"{name}_seeds.parquet"), index=False)
    pd.DataFrame(log).to_csv(os.path.join(out_dir, f"{name}_train_log.csv"),
                             index=False)
    print("  past-VSN weights:",
          dict(zip(var_names, np.round(np.mean(vsn, 0), 3))))


if __name__ == "__main__":
    main()
