import numpy as np
import pandas as pd

from signals.spread import (
    estimate_hedge_ratio,
    compute_spread,
    adf_test_spread,
)


def _simulate_cointegrated_pair(
    n: int,
    beta: float,
    noise_std: float = 0.5,
    seed: int = 0,
) -> tuple[pd.Series, pd.Series]:
    """
    Simulate a simple cointegrated pair:

        x_t = x_{t-1} + u_t       (random walk)
        y_t = alpha + beta * x_t + e_t

    where e_t is stationary noise. Then the residual y - beta x is stationary.
    """
    rng = np.random.default_rng(seed)

    # random walk for x
    u = rng.normal(0.0, 1.0, size=n)
    x = np.cumsum(u)

    # stationary noise for the residual
    e = rng.normal(0.0, noise_std, size=n)
    alpha = 1.5

    y = alpha + beta * x + e

    idx = pd.RangeIndex(n)
    x_series = pd.Series(x, index=idx, name="x")
    y_series = pd.Series(y, index=idx, name="y")

    return y_series, x_series


def test_estimate_hedge_ratio_close_to_true():
    n = 2000
    true_beta = 1.8

    y, x = _simulate_cointegrated_pair(n=n, beta=true_beta, seed=42)
    result = estimate_hedge_ratio(y, x)

    # Estimated beta should be reasonably close to true_beta
    assert abs(result.beta - true_beta) < 0.05
    # Alpha should be finite
    assert np.isfinite(result.alpha)


def test_compute_spread_shape_and_values():
    n = 100
    beta = 2.0

    y, x = _simulate_cointegrated_pair(n=n, beta=beta, seed=123)
    spread = compute_spread(y, x, beta=beta)

    # Index and length should match
    assert len(spread) == n
    assert spread.index.equals(y.index)

    # Spread should be y - beta * x
    expected = y - beta * x
    pd.testing.assert_series_equal(spread, expected.rename("spread"))


def test_stationarity_detection():
    n = 500
    beta = 1.5

    # Cointegrated pair -> stationary spread
    y, x = _simulate_cointegrated_pair(n=n, beta=beta, noise_std=0.5, seed=7)
    spread = compute_spread(y, x, beta=beta)

    stat_result = adf_test_spread(spread, significance=0.05)
    assert stat_result.is_stationary
    assert stat_result.pvalue < 0.05

    # Non-stationary series (pure random walk) -> should not be strongly stationary
    rng = np.random.default_rng(123)
    rw = np.cumsum(rng.normal(0.0, 1.0, size=n))
    rw_series = pd.Series(rw, index=spread.index, name="rw")

    stat_result_rw = adf_test_spread(rw_series, significance=0.05)
    # We expect not to see very strong evidence of stationarity
    assert not stat_result_rw.is_stationary or stat_result_rw.pvalue > 0.01