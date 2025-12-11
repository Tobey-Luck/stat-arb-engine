"""
single_asset_ou_demo.py

Quick end-to-end demo:

- Load AAPL daily data via DataLoader.
- Fit an OU process on log-prices.
- Compute z-scores and simple threshold-based positions.
- Plot price, z-scores, and positions.

Run from project root (with venv active and PYTHONPATH=src):

    set PYTHONPATH=src
    python single_asset_ou_demo.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Make src/ importable
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from data_loader import DataLoader  # type: ignore
from signals.mean_reversion import (  # type: ignore
    estimate_ou_params,
    zscore_from_ou,
    generate_positions_from_zscore,
)


def main():
    # 1) Load data
    loader = DataLoader(project_root=ROOT)

    prices = loader.load_prices(
        tickers=["AAPL"],
        start="2015-01-01",
        end="2024-01-01",
        interval="1d",
        auto_adjust=True,
        force_download=True,
    )

    # Inspect what columns we actually got
    print("Downloaded columns:", prices.columns)

    # MultiIndex columns: (ticker, field)
    close = prices["AAPL"]["Close"].dropna()
    close.name = "Close"

    # 2) Use log-price for OU
    log_price = np.log(close)
    log_price.name = "log_price"

    # 3) Estimate OU parameters
    params = estimate_ou_params(log_price, dt=1.0)

    print("Estimated OU parameters:")
    print(f"  kappa     = {params.kappa:.4f}")
    print(f"  mu        = {params.mu:.4f}")
    print(f"  sigma     = {params.sigma:.4f}")
    print(f"  half-life = {params.half_life:.2f} days")

    # 4) Compute z-scores
    z = zscore_from_ou(log_price, params, method="resid")

    # 5) Generate positions with simple thresholds
    positions = generate_positions_from_zscore(
        z,
        entry_z=2.0,
        exit_z=0.5,
        max_position=1.0,
    )

    # 6) Simple sanity check on positions
    print()
    print("Position value counts:")
    print(positions.value_counts())

    # 7) Plot
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8))

    # Price
    axes[0].plot(close.index, close.values)
    axes[0].set_ylabel("Price (AAPL)")
    axes[0].set_title("AAPL price, z-score, and positions")

    # Z-score
    axes[1].plot(z.index, z.values)
    axes[1].axhline(2.0, linestyle="--")
    axes[1].axhline(-2.0, linestyle="--")
    axes[1].axhline(0.5, linestyle=":")
    axes[1].axhline(-0.5, linestyle=":")
    axes[1].set_ylabel("z-score")

    # Positions
    axes[2].step(positions.index, positions.values, where="post")
    axes[2].set_ylabel("Position")
    axes[2].set_xlabel("Date")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()