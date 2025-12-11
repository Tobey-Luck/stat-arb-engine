# Stat Arb Engine: Mean-Reversion and Pairs Trading Research

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)]()
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains a small but complete research stack for statistical arbitrage:

- Data ingestion and caching from Yahoo Finance.
- Mean-reversion modelling via Ornstein–Uhlenbeck (OU) processes.
- Cointegration and spread construction for pairs.
- Single-asset and multi-asset backtesting with transaction costs.
- Unit-tested, modular Python code.

It is designed as a compact, self-contained “research sandbox” that mirrors how a junior quant or desk researcher would structure prototype trading ideas.

![AAPL–MSFT spread, z-score, and equity curve](img/pairs_equity.png)

## Project structure

```
stat-arb-engine/
├─ src/
│  ├─ data_loader.py
│  ├─ signals/
│  │  ├─ __init__.py
│  │  ├─ mean_reversion.py
│  │  └─ spread.py
│  ├─ backtest/
│  │  ├─ __init__.py
│  │  ├─ simple_backtest.py
│  │  └─ portfolio_backtest.py
│  └─ research/
│     ├─ __init__.py
│     └─ pair_selection.py
├─ tests/
│  ├─ test_backtest.py
│  ├─ test_data_loader.py
│  ├─ test_mean_reversion.py
│  ├─ test_spread.py
│  └─ test_pair_selection.py
├─ pairs_ou_backtest_demo.py
├─ single_asset_ou_demo.py
└─ README.md
```

## Environment and installation

Recommended Python version: **3.11+**.

Minimal dependencies:

```
numpy
pandas
yfinance
statsmodels
matplotlib
pytest
pyarrow
```

Example setup:

```
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install numpy pandas yfinance statsmodels matplotlib pytest pyarrow
```

## Components

### DataLoader
Fetches and caches OHLCV data with consistent formatting.

### Mean Reversion (OU)
Fits OU parameters and generates z-score trading signals.

### Spread & Cointegration
Hedge ratio estimation, spread construction, and ADF testing.

### Single & Multi-Asset Backtesting
Linearized PnL simulation with transaction costs and performance metrics.

### Pair Selection
Scans a universe for cointegrated pairs and ranks by ADF p-value.

## Demo Scripts

Run:

```
set PYTHONPATH=src
python single_asset_ou_demo.py
python pairs_ou_backtest_demo.py
```

## Tests

Run:

```
set PYTHONPATH=src
python -m pytest
```

## Extensions

- Rolling-window models
- Parameter sweeps
- Larger universes
- Kalman filter hedge ratios

## Notebooks

- `notebooks/pairs_trading_walkthrough.ipynb`  
End-to-end walkthrough of an AAPL–MSFT pairs strategy data loading, hedge ratio estimation, spread construction, ADF test, OU fit, z-score signal generation, and portfolio backtest with plots and performance summary.

  ## Interpretation

Key observations from this simple AAPL–MSFT spread strategy:

- The ADF p-value on the spread is around 0.19, so we do not reject the unit-root null at the 5% level; AAPL and MSFT are not strongly cointegrated.
- The OU half-life is on the order of 5–6 months, indicating slow mean reversion.
- The strategy with ±2 z-score entry and 0.5 exit, and 5 bps transaction cost,
  produces a modest Sharpe ratio (~0.6) with relatively low volatility and
  drawdown.

This behavior is consistent with expectations for a mechanically constructed pair in large-cap US equities. The main value of this notebook is to demonstrate a complete research pipeline (data → model → signal → backtest)
that can be reused for other, better-behaved pairs or extended with more advanced models (rolling windows, Kalman filters, etc.).