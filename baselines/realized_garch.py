"""
realized_garch.py
-----------------
Log-linear Realized GARCH(1,1) of Hansen, Huang & Shek (2012, JAE), Gaussian.

    r_t      = mu + sqrt(h_t) z_t,                  z_t ~ N(0,1)
    log h_t  = omega + beta log h_{t-1} + gamma log x_{t-1}
    log x_t  = xi + phi log h_t + tau1 z_t + tau2 (z_t^2 - 1) + u_t,
                                                    u_t ~ N(0, sigma_u^2)

r_t is the close-to-close return (%) and x_t the open-to-close RV (%^2).
The measurement equation absorbs the level gap between the two (xi, phi), so
the model forecasts RV directly:

    E_t[log x_{t+k}] = xi + phi log h_{t+k}
    log h_{t+1}      = omega + beta log h_t + gamma log x_t      (known at t)
    log h_{t+k+1}    = omega + gamma xi + (beta + phi gamma) log h_{t+k}

Level forecasts use a smearing factor mean(exp(tau(z) + u)) from the window.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

LOG2PI = np.log(2 * np.pi)
NAMES = ["mu", "omega", "beta", "gamma", "xi", "phi", "tau1", "tau2",
         "log_sigma_u"]
X0 = np.array([0.05, 0.06, 0.55, 0.40, -0.2, 1.0, -0.07, 0.07, np.log(0.4)])
BOUNDS = [(-1, 1), (-5, 5), (0.0, 0.999), (0.0, 1.0), (-5, 5), (0.0, 3.0),
          (-1, 1), (-1, 1), (np.log(1e-3), np.log(5))]


def filter_logh(theta, r, lx):
    """Conditional log-variance path; logh[0] initialised at log var(r)."""
    mu, omega, beta, gamma = theta[:4]
    logh0 = np.log(np.var(r))
    logh = np.empty_like(r)
    logh[0] = logh0
    logh[1:] = lfilter([1.0], [1.0, -beta], omega + gamma * lx[:-1],
                       zi=[beta * logh0])[0]
    return logh


def pieces(theta, r, lx):
    mu, _, _, _, xi, phi, tau1, tau2, _ = theta
    logh = filter_logh(theta, r, lx)
    z = (r - mu) * np.exp(-0.5 * logh)
    u = lx - xi - phi * logh - tau1 * z - tau2 * (z ** 2 - 1)
    return logh, z, u


def negloglik(theta, r, lx):
    beta, gamma, phi = theta[2], theta[3], theta[5]
    if beta + phi * gamma >= 0.999:          # persistence of log h
        return 1e10
    logh, z, u = pieces(theta, r, lx)
    s2 = np.exp(2 * theta[8])
    ll = -0.5 * np.sum(LOG2PI + logh + z ** 2) \
         - 0.5 * np.sum(LOG2PI + np.log(s2) + u ** 2 / s2)
    return -ll if np.isfinite(ll) else 1e10


def fit(r, x, x0=None):
    """r: returns (%), x: RV (%^2), 1-d arrays of equal length."""
    lx = np.log(x)
    start = X0.copy() if x0 is None else x0
    if x0 is None:
        start[0] = r.mean()
    res = minimize(negloglik, start, args=(r, lx), method="L-BFGS-B",
                   bounds=BOUNDS, options={"maxiter": 2000})
    if not res.success and x0 is not None:     # retry from default start
        res2 = fit(r, x, None)
        if res2.fun < res.fun:
            return res2
    return res


def forecast(theta, r, x, n_fit, horizon):
    """
    Filter the full array (window + following block) with fixed theta and
    forecast from every origin at index >= n_fit - 1.

    Returns
        log_x_fc : (n_origins, horizon) E_t[log x_{t+k}]
        smear    : in-window mean(exp(tau(z) + u)) for level forecasts
    """
    _, omega, beta, gamma, xi, phi, tau1, tau2, _ = theta
    lx = np.log(x)
    logh, z, u = pieces(theta, r, lx)
    eta = tau1 * z[:n_fit] + tau2 * (z[:n_fit] ** 2 - 1) + u[:n_fit]
    smear = np.mean(np.exp(eta))

    origins = np.arange(n_fit - 1, len(r))
    lh = omega + beta * logh[origins] + gamma * lx[origins]   # log h_{t+1}
    out = np.empty((len(origins), horizon))
    for k in range(horizon):
        out[:, k] = xi + phi * lh
        lh = omega + gamma * xi + (beta + phi * gamma) * lh
    return out, smear
