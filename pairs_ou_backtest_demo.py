"""
pairs_ou_backtest_demo.py

End-to-end demo of a simple pairs trading strategy:

- Load AAPL and MSFT prices via DataLoader.
- Estimate hedge ratio and build the spread.
- Run an ADF test on the spread.
- Fit an OU process to the spread.
- Generate z-scores and threshold-based positions.
- Construct long/short weights.
- Backtest the portfolio using backtest_portfolio.
- Plot price, spread, z-score, and equity curve.

Run from project root (with venv active):

    set PYTHONPATH=src
    python pairs_ou_backtest_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Make src/ importable when running as a script
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from data_loader import DataLoader  # type: ignore
from signals.spread import (  # type: ignore
    estimate_hedge_ratio,
    compute_spread,
    adf_test_spread,
)
from signals.mean_reversion import (  # type: ignore
    estimate_ou_params,
    zscore_from_ou,
    generate_positions_from_zscore,
)
from backtest.portfolio_backtest import backtest_portfolio  # type: ignore


def main() -> None:
    # -------------------------------------------------------------------------
    # 1) Load data
    # -------------------------------------------------------------------------
    loader = DataLoader(project_root=ROOT)

    prices = loader.load_prices(
        tickers=["AAPL", "MSFT"],
        start="2015-01-01",
        end="2024-01-01",
        interval="1d",
        auto_adjust=True,
    )

    # prices has MultiIndex columns: (ticker, field)
    print("Downloaded columns:", prices.columns)

    # Get a wide Close-price DataFrame with columns = tickers
    close_wide = prices.xs("Close", axis=1, level=1)
    close_wide = close_wide[["AAPL", "MSFT"]].dropna()

    aapl = close_wide["AAPL"]
    msft = close_wide["MSFT"]

    log_aapl = np.log(aapl)
    log_msft = np.log(msft)

    # -------------------------------------------------------------------------
    # 2) Hedge ratio and spread
    # -------------------------------------------------------------------------
    hedge = estimate_hedge_ratio(log_aapl, log_msft)
    print(f"Hedge ratio beta (AAPL vs MSFT): {hedge.beta:.4f}, alpha: {hedge.alpha:.4f}")

    spread = compute_spread(log_aapl, log_msft, beta=hedge.beta)

    # -------------------------------------------------------------------------
    # 3) Stationarity test on the spread
    # -------------------------------------------------------------------------
    stat = adf_test_spread(spread, significance=0.05)
    print("\nADF test on spread:")
    print(f"  test statistic = {stat.test_stat:.4f}")
    print(f"  p-value        = {stat.pvalue:.4g}")
    print(f"  is_stationary  = {stat.is_stationary}")
    print(f"  crit values    = {stat.crit_values}")

    # -------------------------------------------------------------------------
    # 4) Fit OU to the spread and compute z-scores
    # -------------------------------------------------------------------------
    ou_params = estimate_ou_params(spread, dt=1.0)
    print("\nEstimated OU parameters on spread:")
    print(f"  kappa     = {ou_params.kappa:.4f}")
    print(f"  mu        = {ou_params.mu:.4f}")
    print(f"  sigma     = {ou_params.sigma:.4f}")
    print(f"  half-life = {ou_params.half_life:.2f} days")

    z = zscore_from_ou(spread, ou_params, method="resid")

    # -------------------------------------------------------------------------
    # 5) Generate positions from z-scores
    # -------------------------------------------------------------------------
    positions = generate_positions_from_zscore(
        z,
        entry_z=2.0,
        exit_z=0.5,
        max_position=1.0,
    )

    print("\nPosition value counts:")
    print(positions.value_counts())

    # -------------------------------------------------------------------------
    # 6) Build long/short weights for the pair
    # -------------------------------------------------------------------------
    # Convention:
    #   If spread = log(AAPL) - beta * log(MSFT) is low (z < -entry),
    #   we expect it to revert up -> long spread:
    #       long AAPL, short MSFT
    #
    # Our generate_positions_from_zscore uses:
    #   z >  entry_z -> short (-1)
    #   z < -entry_z -> long  (+1)
    #
    # Here "long" means "long spread", so:
    #   position > 0 -> long AAPL, short beta * MSFT
    #   position < 0 -> short AAPL, long beta * MSFT
    weights = pd.DataFrame(
        {
            "AAPL": positions,
            "MSFT": -hedge.beta * positions,
        },
        index=spread.index,
    )

    # Align prices matrix to spread index for the backtest
    px_pair = close_wide.loc[spread.index, ["AAPL", "MSFT"]]

    # -------------------------------------------------------------------------
    # 7) Run the portfolio backtest
    # -------------------------------------------------------------------------
    result = backtest_portfolio(
        prices=px_pair,
        weights=weights,
        proportional_cost_bps=5.0,  # 5 bps per unit trade (very rough)
        fee_per_trade=0.0,
    )

    print("\nBacktest summary:")
    for k, v in result.summary.items():
        print(f"  {k:12s}: {v: .4f}")

    # -------------------------------------------------------------------------
    # 8) Plot: spread + bands, z-score, and equity curve
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    # Spread
    axes[0].plot(spread.index, spread.values)
    axes[0].axhline(ou_params.mu, linestyle="--")
    axes[0].set_ylabel("Spread")
    axes[0].set_title("AAPL–MSFT spread, z-score, and equity")

    # Z-score
    axes[1].plot(z.index, z.values)
    axes[1].axhline(2.0, linestyle="--")
    axes[1].axhline(-2.0, linestyle="--")
    axes[1].axhline(0.5, linestyle=":")
    axes[1].axhline(-0.5, linestyle=":")
    axes[1].set_ylabel("z-score")

    # Equity
    axes[2].plot(result.equity.index, result.equity.values)
    axes[2].set_ylabel("Equity")
    axes[2].set_xlabel("Date")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()