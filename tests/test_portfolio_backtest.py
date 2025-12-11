import numpy as np
import pandas as pd

from backtest.portfolio_backtest import backtest_portfolio


def test_portfolio_backtest_simple_long_short_pair():
    # Two assets with deterministic returns
    idx = pd.RangeIndex(4)
    # Asset A: +10% every step
    prices_a = pd.Series([100.0, 110.0, 121.0, 133.1], index=idx, name="A")
    # Asset B: flat
    prices_b = pd.Series([100.0, 100.0, 100.0, 100.0], index=idx, name="B")

    prices = pd.concat([prices_a, prices_b], axis=1)

    # Strategy: from t1 onward, long 1 unit of A, short 1 unit of B
    weights = pd.DataFrame(
        {
            "A": [0.0, 1.0, 1.0, 1.0],
            "B": [0.0, -1.0, -1.0, -1.0],
        },
        index=idx,
    )

    res = backtest_portfolio(
        prices=prices,
        weights=weights,
        proportional_cost_bps=0.0,
        fee_per_trade=0.0,
        periods_per_year=3,  # arbitrary small number for this toy example
    )

    # Asset returns:
    # A: [0, 0.1, 0.1, 0.1]
    # B: [0, 0,   0,   0  ]
    # Weights in effect (w_prev) at t:
    # t0: [0, 0]
    # t1: [0, 0]          -> ret 0
    # t2: [1, -1]         -> ret 0.1 * 1 + 0 * (-1) = 0.1
    # t3: [1, -1]         -> ret 0.1 * 1 + 0 * (-1) = 0.1
    expected_returns = pd.Series(
        [0.0, 0.0, 0.1, 0.1], index=idx, name="return"
    )
    pd.testing.assert_series_equal(res.returns, expected_returns)

    # Equity: [1.0, 1.0, 1.1, 1.21]
    expected_equity = pd.Series(
        [1.0, 1.0, 1.1, 1.21], index=idx, name="equity"
    )
    pd.testing.assert_series_equal(res.equity.round(6), expected_equity.round(6))

    # Trades:
    # A: [0, 1, 0, 0]
    # B: [0, 1, 0, 0] in absolute value
    expected_trades = pd.DataFrame(
        {
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 1.0, 0.0, 0.0],
        },
        index=idx,
    )
    pd.testing.assert_frame_equal(res.trades, expected_trades)


def test_portfolio_backtest_with_costs():
    idx = pd.RangeIndex(3)
    prices_a = pd.Series([100.0, 110.0, 121.0], index=idx, name="A")
    prices_b = pd.Series([50.0, 50.0, 50.0], index=idx, name="B")
    prices = pd.concat([prices_a, prices_b], axis=1)

    # Enter long A, short B at t1
    weights = pd.DataFrame(
        {
            "A": [0.0, 1.0, 1.0],
            "B": [0.0, -1.0, -1.0],
        },
        index=idx,
    )

    res = backtest_portfolio(
        prices=prices,
        weights=weights,
        proportional_cost_bps=10.0,  # 10 bps
        fee_per_trade=0.0,
        periods_per_year=2,
    )

    # Asset returns:
    # A: [0, 0.1, 0.1]
    # B: [0, 0,   0  ]
    # w_prev:
    # t0: [0, 0]
    # t1: [0, 0] -> ret 0
    # t2: [1, -1] -> ret 0.1
    # Trades:
    # t0: [0, 0]
    # t1: [1, 1]
    # t2: [0, 0]
    # Proportional cost per asset at t1: 0.001 * 1 = 0.001, total = 0.002
    expected_returns = pd.Series(
        [0.0, -0.002, 0.1], index=idx, name="return"
    )
    pd.testing.assert_series_equal(res.returns.round(6), expected_returns.round(6))