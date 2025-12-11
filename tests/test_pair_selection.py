import numpy as np
import pandas as pd

from research.pair_selection import scan_pairs_cointegration


def _simulate_cointegrated_pair(
    n: int,
    beta: float,
    noise_std: float = 0.3,
    seed: int = 0,
) -> tuple[pd.Series, pd.Series]:
    """
    Simulate a simple cointegrated pair:

        x_t = x_{t-1} + u_t       (random walk)
        y_t = alpha + beta * x_t + e_t

    where e_t is stationary noise.
    """
    rng = np.random.default_rng(seed)

    u = rng.normal(0.0, 1.0, size=n)
    x = np.cumsum(u)

    e = rng.normal(0.0, noise_std, size=n)
    alpha = 2.0
    y = alpha + beta * x + e

    idx = pd.RangeIndex(n)
    return (
        pd.Series(y, index=idx, name="Y"),
        pd.Series(x, index=idx, name="X"),
    )


def test_scan_pairs_cointegration_ranks_true_pair_best():
    n = 500
    true_beta = 1.7

    # Cointegrated pair (A, B)
    y_AB, x_AB = _simulate_cointegrated_pair(n=n, beta=true_beta, seed=42)

    # Another random walk C, not cointegrated with A or B
    rng = np.random.default_rng(123)
    w = np.cumsum(rng.normal(0.0, 1.0, size=n))
    c_series = pd.Series(w + 5.0, index=y_AB.index, name="C")

    log_prices = pd.DataFrame(
        {
            "A": y_AB,
            "B": x_AB,
            "C": c_series,
        }
    )

    results = scan_pairs_cointegration(log_prices, significance=0.05)

    # There are 3 pairs: (A,B), (A,C), (B,C).
    # We expect the cointegrated pair (A,B) to have the smallest p-value.
    best_pair = results.iloc[0]

    pair_labels = {best_pair["y"], best_pair["x"]}
    assert pair_labels == {"A", "B"}

    # Sanity check on p-values: top pair should have fairly small p-value.
    assert best_pair["adf_pvalue"] < 0.05