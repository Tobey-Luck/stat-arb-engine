"""
Simple single-asset backtesting utilities.

Core idea:
- You supply a price series and a position series (e.g. -1, 0, +1).
- We compute daily returns, apply transaction costs, and build an equity curve.

Portfolio return at time t:
    r_p(t) = position_{t-1} * asset_return_t - transaction_costs_t

Transaction costs:
- proportional_cost_bps: cost in basis points on notional traded
                         (e.g. 5 bps = 0.0005)
- fee_per_trade: fixed cost per non-zero trade as a fraction of capital
                 (e.g. 0.0001 = 1 bp of capital per time we change position)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from backtest.metrics import (
    compute_annualized_vol,
    compute_cagr,
    compute_max_drawdown,
    compute_sharpe,
)


@dataclass
class BacktestResult:
    """
    Container for backtest outputs.

    Attributes
    ----------
    returns : pandas.Series
        Net portfolio returns per period.
    equity : pandas.Series
        Equity curve (starting from 1.0).
    positions : pandas.Series
        Positions used in the backtest (after alignment and forward-fill).
    trades : pandas.Series
        Absolute change in position per period (|pos_t - pos_{t-1}|).
    summary : dict
        Dictionary with key metrics (CAGR, vol, Sharpe, max drawdown, etc.).
    """

    returns: pd.Series
    equity: pd.Series
    positions: pd.Series
    trades: pd.Series
    summary: Dict[str, float]


def backtest_signals(
    prices: pd.Series,
    positions: pd.Series,
    proportional_cost_bps: float = 0.0,
    fee_per_trade: float = 0.0,
    periods_per_year: int = 252,
) -> BacktestResult:
    """
    Backtest a single-asset trading strategy.

    Parameters
    ----------
    prices : pandas.Series
        Asset prices over time (e.g. daily close). Index should be datetime-like
        or at least ordered.
    positions : pandas.Series
        Desired positions over time (e.g. -1, 0, +1). Can have a coarser index;
        we will reindex to price index and forward-fill.
    proportional_cost_bps : float, default 0.0
        Proportional transaction cost in basis points of notional traded.
        Example: 5 means 5 bps (0.0005) on |delta_position|.
    fee_per_trade : float, default 0.0
        Fixed cost per non-zero trade as a fraction of capital.
        Example: 0.0001 means 1 bp of capital per time the position changes.
    periods_per_year : int, default 252
        Number of periods per year for annualization.

    Returns
    -------
    BacktestResult
    """
    # Clean and align inputs
    prices = prices.dropna().astype(float)
    positions = positions.astype(float)

    # Align positions to price index, forward-fill, start from 0 if missing
    positions = positions.reindex(prices.index).ffill().fillna(0.0)

    # Simple returns of the asset
    asset_ret = prices.pct_change().fillna(0.0)

    # Positions in effect during period t are those chosen at t-1
    pos_prev = positions.shift(1).fillna(0.0)

    # Gross portfolio returns
    gross_ret = pos_prev * asset_ret

    # Trades and transaction costs
    trades = (positions - pos_prev).abs()
    cost_rate = proportional_cost_bps / 1e4  # convert bps to fraction
    proportional_cost = trades * cost_rate
    fixed_cost = (trades > 0).astype(float) * fee_per_trade

    total_cost = proportional_cost + fixed_cost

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

    return BacktestResult(
        returns=net_ret.rename("return"),
        equity=equity,
        positions=positions.rename("position"),
        trades=trades.rename("trade"),
        summary=summary,
    )