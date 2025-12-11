"""
Portfolio performance metrics for the backtest module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

def compute_cagr(
    equity: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Compute Compound Annual Growth Rate (CAGR) from an equity curve.

    Parameters
    ----------
    equity : pandas.Series
        Equity curve (must be positive).
    periods_per_year : int, default 252
        Number of periods per year.

    Returns
    -------
    float
    """
    if len(equity) < 2:
        return 0.0

    equity = equity.astype(float)
    start = equity.iloc[0]
    end = equity.iloc[-1]

    if start <= 0 or end <= 0:
        return 0.0

    n_periods = len(equity) - 1
    years = n_periods / float(periods_per_year)
    if years <= 0:
        return 0.0

    return float((end / start) ** (1.0 / years) - 1.0)


def compute_annualized_vol(
    returns: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Annualized volatility.

    Parameters
    ----------
    returns : pandas.Series
        Periodic returns.
    periods_per_year : int, default 252

    Returns
    -------
    float
    """
    r = returns.astype(float)
    if len(r) < 2:
        return 0.0

    vol = r.std(ddof=1) * np.sqrt(periods_per_year)
    return float(vol)


def compute_sharpe(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Annualized Sharpe ratio.

    Parameters
    ----------
    returns : pandas.Series
        Periodic returns.
    risk_free_rate : float, default 0.0
        Annual risk-free rate (not used in detail here; we assume zero).
    periods_per_year : int, default 252

    Returns
    -------
    float
    """
    r = returns.astype(float)
    if len(r) < 2:
        return 0.0

    # Convert annual rf to per-period if needed (here rf=0 by default)
    mean_ret = r.mean()
    vol = r.std(ddof=1)
    if vol == 0:
        return 0.0

    sharpe = (mean_ret / vol) * np.sqrt(periods_per_year)
    return float(sharpe)


def compute_max_drawdown(equity: pd.Series) -> float:
    """
    Compute maximum drawdown from an equity curve.

    Parameters
    ----------
    equity : pandas.Series
        Equity curve (must be positive).

    Returns
    -------
    float
        Maximum drawdown as a negative number (e.g. -0.25 for -25%).
    """
    eq = equity.astype(float)
    if len(eq) == 0:
        return 0.0

    running_max = eq.cummax()
    drawdown = eq / running_max - 1.0
    return float(drawdown.min())