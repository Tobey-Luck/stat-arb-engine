import numpy as np
import pandas as pd

from signals.mean_reversion import (
    OUParams,
    estimate_ou_params,
    zscore_from_ou,
    generate_positions_from_zscore,
)


def _simulate_ou_series(
    n: int,
    kappa: float,
    mu: float,
    sigma: float,
    dt: float = 1.0,
    seed: int = 0,
) -> pd.Series:
    """
    Simulate a discrete-time OU process:

        dX_t = kappa (mu - X_t) dt + sigma dW_t

    via its exact AR(1) form:

        X_{t+1} = a + b X_t + eps_t
    """
    rng = np.random.default_rng(seed)

    b = np.exp(-kappa * dt)
    a = mu * (1.0 - b)

    # Exact discrete-time noise variance
    # sigma_eps^2 = sigma^2 * (1 - exp(-2 kappa dt)) / (2 kappa)
    sigma_eps = sigma * np.sqrt((1.0 - np.exp(-2.0 * kappa * dt)) / (2.0 * kappa))

    x = np.empty(n, dtype=float)
    x[0] = mu  # start at mean

    for t in range(n - 1):
        eps = rng.normal(0.0, sigma_eps)
        x[t + 1] = a + b * x[t] + eps

    idx = pd.RangeIndex(n)
    return pd.Series(x, index=idx, name="X")


def test_estimate_ou_params_recovers_true_params():
    # True parameters
    true_kappa = 0.3
    true_mu = 10.0
    true_sigma = 1.2
    dt = 1.0

    series = _simulate_ou_series(
        n=2000,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        dt=dt,
        seed=123,
    )

    est = estimate_ou_params(series, dt=dt)

    # Check that estimates are reasonably close
    assert abs(est.mu - true_mu) < 0.2
    assert abs(est.kappa - true_kappa) < 0.05


def test_zscore_has_reasonable_mean_and_std():
    true_kappa = 0.5
    true_mu = 0.0
    true_sigma = 1.0
    dt = 1.0

    series = _simulate_ou_series(
        n=1000,
        kappa=true_kappa,
        mu=true_mu,
        sigma=true_sigma,
        dt=dt,
        seed=42,
    )

    params = estimate_ou_params(series, dt=dt)
    z = zscore_from_ou(series, params, method="resid")

    # z-scores should be roughly zero mean and unit-ish std
    assert abs(z.mean()) < 0.1
    assert 0.8 < z.std(ddof=1) < 1.2


def test_generate_positions_threshold_logic():
    idx = pd.RangeIndex(8)
    # Construct z so we cross entry/exit thresholds in a controlled way
    z = pd.Series(
        [0.0, 1.0, 2.5, 2.0, 0.4, -2.5, -2.0, 0.4],
        index=idx,
        name="z",
    )

    positions = generate_positions_from_zscore(
        z,
        entry_z=2.0,
        exit_z=1.0,
        max_position=1.0,
    )

    # Expected logic:
    # t=0: z=0.0  -> flat
    # t=1: z=1.0  -> still flat
    # t=2: z=2.5  -> enter short (-1)
    # t=3: z=2.0  -> stay short
    # t=4: z=0.4  -> |z| < exit_z -> flat
    # t=5: z=-2.5 -> enter long (+1)
    # t=6: z=-2.0 -> stay long
    # t=7: z=0.4  -> |z| < exit_z -> flat
    expected = pd.Series(
        [0.0, 0.0, -1.0, -1.0, 0.0, 1.0, 1.0, 0.0],
        index=idx,
        name="position",
    )

    pd.testing.assert_series_equal(positions, expected)