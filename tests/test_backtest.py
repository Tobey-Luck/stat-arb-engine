# tests/test_backtest.py

import numpy as np
import pandas as pd

from backtest.simple_backtest import backtest_signals
from backtest.metrics import compute_cagr, compute_max_drawdown


def test_backtest_no_costs_long_only():
    # Simple deterministic price series: +10% each period
    idx = pd.RangeIndex(3)
    prices = pd.Series([100.0, 110.0, 121.0], index=idx, name="price")

    # Always fully long
    positions = pd.Series([1.0, 1.0, 1.0], index=idx, name="position")

    res = backtest_signals(
        prices=prices,
        positions=positions,
        proportional_cost_bps=0.0,
        fee_per_trade=0.0,
        periods_per_year=2,  # just for simplicity in this test
    )

    # Asset returns: [0.0, 0.1, 0.1]
    expected_returns = pd.Series([0.0, 0.1, 0.1], index=idx, name="return")
    pd.testing.assert_series_equal(res.returns, expected_returns)

    # Equity: [1.0, 1.1, 1.21]
    expected_equity = pd.Series([1.0, 1.1, 1.21], index=idx, name="equity")
    pd.testing.assert_series_equal(res.equity, expected_equity)

    # No trades after first period (pos_prev starts at 0)
    expected_trades = pd.Series([1.0, 0.0, 0.0], index=idx, name="trade")
    pd.testing.assert_series_equal(res.trades, expected_trades)

    # Simple sanity on summary metrics
    assert res.summary["CAGR"] > 0
    assert res.summary["MaxDrawdown"] <= 0


def test_backtest_with_transaction_costs():
    # Price series: still +10% each step
    idx = pd.RangeIndex(3)
    prices = pd.Series([100.0, 110.0, 121.0], index=idx, name="price")

    # Strategy: flat at t0, long from t1 onward
    positions = pd.Series([0.0, 1.0, 1.0], index=idx, name="position")

    res = backtest_signals(
        prices=prices,
        positions=positions,
        proportional_cost_bps=10.0,  # 10 bps = 0.001
        fee_per_trade=0.0,
        periods_per_year=2,
    )

    # Asset returns: [0.0, 0.1, 0.1]
    # Positions in effect: pos_prev = [0.0, 0.0, 1.0]
    # Gross portfolio returns: [0.0, 0.0, 0.1]
    # Trades: [0.0, 1.0, 0.0]
    # Proportional cost at t1: 0.001 * 1.0 = 0.001 (applied at t1)
    # Net returns: [0.0, -0.001, 0.1]

    expected_returns = pd.Series([0.0, -0.001, 0.1], index=idx, name="return")
    pd.testing.assert_series_equal(res.returns, expected_returns)

    # Equity: [1.0, 1.0 * (1 - 0.001) = 0.999, 0.999 * 1.1 = 1.0989]
    expected_equity = pd.Series([1.0, 0.999, 1.0989], index=idx, name="equity")
    pd.testing.assert_series_equal(
        res.equity.round(6), expected_equity.round(6)
    )

    # Trades as expected
    expected_trades = pd.Series([0.0, 1.0, 0.0], index=idx, name="trade")
    pd.testing.assert_series_equal(res.trades, expected_trades)


def test_max_drawdown_simple_case():
    idx = pd.RangeIndex(3)
    equity = pd.Series([1.0, 2.0, 1.0], index=idx, name="equity")

    max_dd = compute_max_drawdown(equity)
    # Peak 2.0 to trough 1.0 -> -50%
    assert np.isclose(max_dd, -0.5)