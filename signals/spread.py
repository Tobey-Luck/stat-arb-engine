"""
Spread and cointegration utilities.

This module provides:

- estimate_hedge_ratio: OLS hedge ratio for a pair of log-price series.
- compute_spread: build a linear spread from two log-price series.
- adf_test_spread: ADF stationarity test on a spread (Engle–Granger step 2).

Typical workflow:
-----------------
1. Take log-prices of two assets: logP1, logP2.
2. Estimate hedge ratio beta via OLS:
       logP1_t = alpha + beta * logP2_t + eps_t
3. Build spread:
       spread_t = logP1_t - beta * logP2_t
4. Test if spread is stationary with an ADF test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass
class HedgeResult:
    """
    Result of hedge ratio estimation.

    Attributes
    ----------
    beta : float
        Hedge ratio in regression: y = alpha + beta * x + eps.
    alpha : float
        Intercept of regression.
    """

    beta: float
    alpha: float


@dataclass
class StationarityTestResult:
    """
    Result of an ADF stationarity test on a spread.

    Attributes
    ----------
    is_stationary : bool
        True if the null of a unit root is rejected at the given significance.
    pvalue : float
        P-value of the test.
    test_stat : float
        ADF test statistic.
    crit_values : dict
        Critical values at common significance levels.
    """

    is_stationary: bool
    pvalue: float
    test_stat: float
    crit_values: dict


def _align_series(y: pd.Series, x: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """
    Align two series on their common index and drop NaNs.

    Returns
    -------
    y_aligned, x_aligned : pandas.Series
    """
    df = pd.concat([y, x], axis=1).dropna()
    if df.shape[0] < 3:
        raise ValueError("Not enough overlapping data points to estimate hedge ratio.")
    y_aligned = df.iloc[:, 0].astype(float)
    x_aligned = df.iloc[:, 1].astype(float)
    return y_aligned, x_aligned


def estimate_hedge_ratio(
    y: pd.Series,
    x: pd.Series,
) -> HedgeResult:
    """
    Estimate hedge ratio beta via OLS:

        y_t = alpha + beta * x_t + eps_t

    Typically y = log-price of asset to be hedged, x = log-price of hedge asset.

    Parameters
    ----------
    y : pandas.Series
        Dependent variable (e.g. logP1).
    x : pandas.Series
        Independent variable (e.g. logP2).

    Returns
    -------
    HedgeResult
        Contains beta and alpha.
    """
    y_aligned, x_aligned = _align_series(y, x)

    X = np.vstack([np.ones_like(x_aligned.values), x_aligned.values]).T
    beta_vec, *_ = np.linalg.lstsq(X, y_aligned.values, rcond=None)
    alpha_hat, beta_hat = float(beta_vec[0]), float(beta_vec[1])

    return HedgeResult(beta=beta_hat, alpha=alpha_hat)


def compute_spread(
    y: pd.Series,
    x: pd.Series,
    beta: float,
) -> pd.Series:
    """
    Compute linear spread:

        spread_t = y_t - beta * x_t

    Typically y and x are log-prices that have been aligned in time.

    Parameters
    ----------
    y : pandas.Series
        First series (e.g. logP1).
    x : pandas.Series
        Second series (e.g. logP2).
    beta : float
        Hedge ratio.

    Returns
    -------
    spread : pandas.Series
        Spread series with the common index of y and x.
    """
    y_aligned, x_aligned = _align_series(y, x)
    spread = y_aligned - beta * x_aligned
    spread.name = "spread"
    return spread


def adf_test_spread(
    spread: pd.Series,
    significance: float = 0.05,
    maxlag: Optional[int] = None,
    regression: str = "c",
) -> StationarityTestResult:
    """
    Run an Augmented Dickey-Fuller test on the given spread.

    This is the second step of Engle–Granger: if the spread is stationary,
    the original pair is considered cointegrated.

    Parameters
    ----------
    spread : pandas.Series
        Spread series (e.g. y - beta * x).
    significance : float, default 0.05
        Significance level for rejecting the unit root null.
    maxlag : int or None, default None
        Maximum lag to use in the ADF test. If None, statsmodels selects it.
    regression : {"c", "ct", "ctt", "nc"}, default "c"
        Type of deterministic terms to include in the ADF test.

    Returns
    -------
    StationarityTestResult
    """
    s = spread.dropna().astype(float)
    if len(s) < 10:
        raise ValueError("Need at least 10 observations to run ADF test.")

    adf_result = adfuller(s.values, maxlag=maxlag, regression=regression, autolag="AIC")
    test_stat, pvalue, usedlag, nobs, crit_values, icbest = adf_result

    is_stationary = bool(pvalue < significance)

    return StationarityTestResult(
        is_stationary=is_stationary,
        pvalue=float(pvalue),
        test_stat=float(test_stat),
        crit_values=dict(crit_values),
    )