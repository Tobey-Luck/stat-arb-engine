"""
Tools for scanning a universe of assets for cointegrated pairs.

This module builds on:
- signals.spread.estimate_hedge_ratio
- signals.spread.compute_spread
- signals.spread.adf_test_spread

Given a DataFrame of log-prices (columns = tickers), it will:
- Loop over all ticker pairs.
- Estimate hedge ratio for each pair.
- Compute the spread.
- Run an ADF test on the spread.
- Return a summary table sorted by ADF p-value.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional

import pandas as pd

from signals.spread import (
    HedgeResult,
    StationarityTestResult,
    estimate_hedge_ratio,
    compute_spread,
    adf_test_spread,
)


@dataclass
class PairCointegrationResult:
    """
    Result of a cointegration-style scan for a single pair (y, x).

    Attributes
    ----------
    y : str
        Label of the first asset (dependent variable).
    x : str
        Label of the second asset (independent variable).
    beta : float
        Hedge ratio in y = alpha + beta * x + eps.
    alpha : float
        Intercept of regression.
    adf_pvalue : float
        P-value from ADF test on spread y - beta * x.
    adf_stat : float
        ADF test statistic.
    is_stationary : bool
        Whether ADF rejects unit-root null at given significance.
    """

    y: str
    x: str
    beta: float
    alpha: float
    adf_pvalue: float
    adf_stat: float
    is_stationary: bool


def scan_pairs_cointegration(
    log_prices: pd.DataFrame,
    significance: float = 0.05,
    max_pairs: Optional[int] = None,
) -> pd.DataFrame:
    """
    Scan all distinct pairs of columns in a log-price matrix for cointegration.

    For each pair (y, x):
        1) Estimate hedge ratio via OLS:
               y_t = alpha + beta * x_t + eps_t
        2) Build spread:
               s_t = y_t - beta * x_t
        3) Run ADF test on s_t.

    Parameters
    ----------
    log_prices : pandas.DataFrame
        DataFrame of log-prices. Columns are asset tickers, index is time.
    significance : float, default 0.05
        Significance level used internally to flag is_stationary.
    max_pairs : int or None, default None
        Optional cap on number of pairs to evaluate (for large universes).
        Pairs are evaluated in the order produced by itertools.combinations.

    Returns
    -------
    results_df : pandas.DataFrame
        Table with one row per evaluated pair, columns:
            ["y", "x", "beta", "alpha", "adf_pvalue", "adf_stat", "is_stationary"]
        Sorted by ascending adf_pvalue.
    """
    if log_prices.shape[1] < 2:
        raise ValueError("Need at least two assets (columns) to scan pairs.")

    tickers: List[str] = list(log_prices.columns)
    results: List[PairCointegrationResult] = []

    pair_iter = combinations(tickers, 2)
    evaluated = 0

    for y_label, x_label in pair_iter:
        if max_pairs is not None and evaluated >= max_pairs:
            break

        y = log_prices[y_label]
        x = log_prices[x_label]

        try:
            hedge: HedgeResult = estimate_hedge_ratio(y, x)
            spread = compute_spread(y, x, beta=hedge.beta)
            stat: StationarityTestResult = adf_test_spread(
                spread,
                significance=significance,
            )
        except ValueError:
            # e.g., not enough overlapping observations
            continue

        results.append(
            PairCointegrationResult(
                y=y_label,
                x=x_label,
                beta=hedge.beta,
                alpha=hedge.alpha,
                adf_pvalue=stat.pvalue,
                adf_stat=stat.test_stat,
                is_stationary=stat.is_stationary,
            )
        )
        evaluated += 1

    if not results:
        raise ValueError("No valid pairs evaluated (insufficient data overlap?).")

    df = pd.DataFrame([r.__dict__ for r in results])

    # Sort by ADF p-value (smaller p => stronger evidence of stationarity)
    df = df.sort_values("adf_pvalue").reset_index(drop=True)

    return df