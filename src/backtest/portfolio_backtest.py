"""
Multi-asset portfolio backtesting.

This extends the single-asset backtester to handle a vector of assets with
time-varying weights. Typical use case: pairs / spread trades:

    weights_y = +position
    weights_x = -beta * position

where 'position' is the signal (e.g. from spread z-scores).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from backtest.metrics import (
    compute_annualized_vol,
    compute_cagr,
    compute_max_drawdown,
    compute_sharpe,
)


@dataclass
class PortfolioBacktestResult:
    """
    Container for multi-asset backtest outputs.

    Attributes
    ----------
    returns : pandas.Series
        Net portfolio returns per period.
    equity : pandas.Series
        Equity curve (starting from 1.0).
    weights : pandas.DataFrame
        Portfolio weights/positions per asset over time.
    trades : pandas.DataFrame
        Absolute change in weight per asset and period.
    summary : dict
        Dictionary with key metrics (CAGR, vol, Sharpe, max drawdown, etc.).
    """

    returns: pd.Series
    equity: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    summary: Dict[str, float]


def backtest_portfolio(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    proportional_cost_bps: float = 0.0,
    fee_per_trade: float = 0.0,
    periods_per_year: int = 252,
    value_weighted: bool = False,
) -> PortfolioBacktestResult:
    """
    Backtest a multi-asset portfolio.

    Parameters
    ----------
    prices : pandas.DataFrame
        Asset prices over time. Columns should be asset identifiers.
    weights : pandas.DataFrame
        Desired positions/weights over time, same columns as prices.
        Can have a coarser index; it will be reindexed to price index and
        forward-filled. Interpretation:

        - If value_weighted is False:
            weights are "units" of the asset (e.g. +1 share, -beta shares).
        - If value_weighted is True:
            weights are fractions of portfolio value allocated to each asset
            (they should sum to 1 in each row, but this is not enforced).

    proportional_cost_bps : float, default 0.0
        Proportional transaction cost in basis points of notional traded per asset.
        Example: 5 means 5 bps (0.0005) * |delta_weight| * |asset_return|.
        (This is a simple approximation; more advanced models can plug in later.)
    fee_per_trade : float, default 0.0
        Fixed cost per non-zero trade per asset, as fraction of capital.
    periods_per_year : int, default 252
        Number of periods per year for annualization.
    value_weighted : bool, default False
        If True, weights are interpreted as portfolio value fractions and we
        compute portfolio return as sum(weights_prev * asset_returns).
        If False, we treat weights as "units" and approximate portfolio
        return as sum(weights_prev * asset_returns).

    Returns
    -------
    PortfolioBacktestResult
    """
    # Clean and align inputs
    prices = prices.dropna(how="all").astype(float)
    weights = weights.astype(float)

    # Align weights to price index, forward-fill, start from 0 if missing
    weights = weights.reindex(prices.index).ffill().fillna(0.0)

    # Ensure columns match
    if not prices.columns.equals(weights.columns):
        # Try to align on common columns
        common_cols = prices.columns.intersection(weights.columns)
        if len(common_cols) == 0:
            raise ValueError("No overlapping asset columns between prices and weights.")
        prices = prices[common_cols]
        weights = weights[common_cols]

    # Asset returns
    asset_ret = prices.pct_change().fillna(0.0)

    # Weights in effect during period t are those chosen at t-1
    w_prev = weights.shift(1).fillna(0.0)

    # Portfolio gross return
    if value_weighted:
        # weights interpreted as portfolio fractions
        gross_ret = (w_prev * asset_ret).sum(axis=1)
    else:
        # weights as "units"; this is a linearized approximation
        gross_ret = (w_prev * asset_ret).sum(axis=1)

    # Trades and transaction costs per asset
    trades = (weights - w_prev).abs()

    cost_rate = proportional_cost_bps / 1e4
    # Simple proportional cost: cost_rate * |delta_weight|
    proportional_cost = trades * cost_rate
    fixed_cost = (trades > 0).astype(float) * fee_per_trade

    total_cost_per_asset = proportional_cost + fixed_cost
    total_cost = total_cost_per_asset.sum(axis=1)

    net_ret = gross_ret - total_cost

    # Equity curve
    equity = (1.0 + net_ret).cumprod()
    equity.name = "equity"

    # Summary metrics
    cagr = compute_cagr(equity, periods_per_year=periods_per_year)
    vol = compute_annualized_vol(net_ret, periods_per_year=periods_per_year)
    sharpe = compute_sharpe(net_ret, periods_per_year=periods_per_year)
    max_dd = compute_max_drawdown(equity)

    summary = {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "MaxDrawdown": max_dd,
    }

    return PortfolioBacktestResult(
        returns=net_ret.rename("return"),
        equity=equity,
        weights=weights,
        trades=trades,
        summary=summary,
    )