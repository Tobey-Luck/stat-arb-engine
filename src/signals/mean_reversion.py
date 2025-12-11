# src/signals/mean_reversion.py

"""
Mean-reversion utilities for the stat-arb engine.

Provides:
- OUParams: container for Ornstein–Uhlenbeck parameters.
- estimate_ou_params: fit OU parameters from a time series via AR(1).
- zscore_from_ou: convert a series into z-scores.
- generate_positions_from_zscore: simple threshold-based trading rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass
class OUParams:
    """
    Parameters of a continuous-time OU process:

        dX_t = kappa (mu - X_t) dt + sigma dW_t

    plus the equivalent discrete-time AR(1) representation:

        X_{t+1} = a + b X_t + eps_t
    """

    kappa: float          # speed of mean reversion
    mu: float             # long-run mean
    sigma: float          # diffusion coefficient
    a: float              # AR(1) intercept
    b: float              # AR(1) coefficient
    sigma_eps: float      # std of AR(1) residuals
    half_life: float      # ln(2) / kappa


def estimate_ou_params(
    series: pd.Series,
    dt: float = 1.0,
) -> OUParams:
    """
    Estimate OU parameters from a time series by first fitting
    an AR(1) model:

        X_{t+1} = a + b X_t + eps_t

    and then mapping (a, b, sigma_eps) to (kappa, mu, sigma).

    Parameters
    ----------
    series : pandas.Series
        Time series to fit, e.g. log-price or spread.
    dt : float, default 1.0
        Time step between observations.

    Returns
    -------
    OUParams
        Estimated OU parameters.

    Notes
    -----
    Mapping between AR(1) and OU:

        b = exp(-kappa dt)
        a = mu (1 - exp(-kappa dt))

    and, using stationary variance relationships,

        sigma_X^2 = sigma^2 / (2 kappa)          (OU)
        sigma_X^2 = sigma_eps^2 / (1 - b^2)      (AR(1))

    which implies:

        sigma^2 = 2 kappa * sigma_eps^2 / (1 - b^2)
    """
    s = series.dropna().astype(float)
    if len(s) < 3:
        raise ValueError("Need at least 3 data points to fit OU parameters.")

    x = s.values[:-1]
    y = s.values[1:]

    # Design matrix for OLS: y = a + b x + eps
    X = np.vstack([np.ones_like(x), x]).T  # shape (n-1, 2)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b = float(beta[0]), float(beta[1])

    # Residuals and their standard deviation
    y_hat = X @ beta
    resid = y - y_hat
    if len(resid) > 1:
        sigma_eps = float(resid.std(ddof=1))
    else:
        sigma_eps = 0.0

    # Map AR(1) -> OU
    # Clamp b into a reasonable range to avoid log of non-positive
    b_clipped = float(np.clip(b, 1e-6, 1 - 1e-6))

    kappa = -np.log(b_clipped) / dt if b_clipped > 0 else 0.0

    # mu from a = mu (1 - b)
    if abs(1.0 - b) > 1e-8:
        mu = a / (1.0 - b)
    else:
        mu = float(s.mean())

    if kappa <= 0.0 or sigma_eps == 0.0:
        sigma = 0.0
    else:
        sigma = float(
            np.sqrt(2.0 * kappa * sigma_eps**2 / (1.0 - b_clipped**2))
        )

    half_life = float(np.log(2.0) / kappa) if kappa > 0.0 else np.inf

    return OUParams(
        kappa=kappa,
        mu=mu,
        sigma=sigma,
        a=a,
        b=b,
        sigma_eps=sigma_eps,
        half_life=half_life,
    )


def zscore_from_ou(
    series: pd.Series,
    params: OUParams,
    method: Literal["resid", "stationary"] = "resid",
) -> pd.Series:
    """
    Convert a series into z-scores using OU parameters.

    Parameters
    ----------
    series : pandas.Series
        Values to standardize (should correspond to the same process
        used when fitting the OU).
    params : OUParams
        OU parameters returned by estimate_ou_params.
    method : {"resid", "stationary"}, default "resid"
        - "resid": use empirical std of (X_t - mu).
        - "stationary": use theoretical stationary std sigma / sqrt(2 kappa).

    Returns
    -------
    z : pandas.Series
        Z-scores, same index as input series.
    """
    s = series.astype(float)
    centered = s - params.mu

    if method == "resid":
        denom = centered.std(ddof=1)
    elif method == "stationary":
        if params.kappa > 0.0:
            denom = params.sigma / np.sqrt(2.0 * params.kappa)
        else:
            denom = centered.std(ddof=1)
    else:
        raise ValueError("method must be 'resid' or 'stationary'.")

    if denom == 0 or np.isnan(denom):
        z = pd.Series(0.0, index=s.index)
    else:
        z = centered / denom

    z.name = "z"
    return z


def generate_positions_from_zscore(
    z: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    max_position: float = 1.0,
) -> pd.Series:
    """
    Simple threshold-based trading rule on z-scores.

    Logic (sign-conserving):
    - If flat and z >  entry_z: enter short (-max_position).
    - If flat and z < -entry_z: enter long  (+max_position).
    - If in a position and |z| < exit_z: close to 0.
    - Otherwise hold previous position.

    Parameters
    ----------
    z : pandas.Series
        Z-scores over time.
    entry_z : float, default 2.0
        Entry threshold.
    exit_z : float, default 0.5
        Exit threshold (should be < entry_z).
    max_position : float, default 1.0
        Position size magnitude.

    Returns
    -------
    positions : pandas.Series
        Position over time, same index as z.
    """
    if entry_z <= exit_z:
        raise ValueError("entry_z should be greater than exit_z.")

    z = z.astype(float)
    positions = []
    current = 0.0

    for val in z.values:
        if current == 0.0:
            if val > entry_z:
                current = -max_position
            elif val < -entry_z:
                current = max_position
        else:
            # in a position
            if abs(val) < exit_z:
                current = 0.0

        positions.append(current)

    pos_series = pd.Series(positions, index=z.index, name="position")
    return pos_series