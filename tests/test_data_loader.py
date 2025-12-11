import pandas as pd
import numpy as np
import pytest

from data_loader import DataLoader


def _fake_yf_download(ticker, start, end, interval, auto_adjust, progress):
    """
    Simple deterministic fake for yfinance.download.

    Returns a small OHLCV DataFrame with a known index and values
    so tests can assert on structure and content.
    """
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    # Make values depend on ticker so we can distinguish them
    base = float(sum(ord(c) for c in ticker))  # simple per-ticker base

    df = pd.DataFrame(
        {
            "Open": base + np.arange(len(idx), dtype=float),
            "High": base + 1 + np.arange(len(idx), dtype=float),
            "Low": base - 1 + np.arange(len(idx), dtype=float),
            "Close": base + 0.5 + np.arange(len(idx), dtype=float),
            "Volume": 1_000_000 + np.arange(len(idx)),
        },
        index=idx,
    )
    df.index.name = "Date"
    return df


@pytest.fixture
def loader(tmp_path, monkeypatch):
    """
    DataLoader fixture with a temporary project_root and a patched
    yfinance.download that returns fake data.
    """
    # Patch yfinance.download in the data_loader module
    monkeypatch.setattr(
        "data_loader.yf.download",
        _fake_yf_download,
        raising=True,
    )

    dl = DataLoader(project_root=tmp_path)
    return dl


def test_load_prices_basic_structure(loader):
    tickers = ["AAPL", "MSFT"]
    df = loader.load_prices(
        tickers=tickers,
        start="2020-01-01",
        end="2020-01-10",
        interval="1d",
    )

    # Index
    assert isinstance(df.index, pd.DatetimeIndex)
    # We created 5 rows in the fake downloader
    assert len(df) == 5

    # Columns should be MultiIndex: (ticker, field)
    assert isinstance(df.columns, pd.MultiIndex)
    top_level = df.columns.get_level_values(0)
    second_level = df.columns.get_level_values(1)

    # Both tickers present
    for t in tickers:
        assert t in top_level

    # Expected fields present
    for field in ["Open", "High", "Low", "Close", "Volume"]:
        assert field in second_level

    # Example: check that we can select close prices for one ticker
    aapl_close = df["AAPL"]["Close"]
    assert len(aapl_close) == 5
    assert aapl_close.isna().sum() == 0


def test_load_prices_column_filter(loader):
    tickers = ["AAPL"]
    df = loader.load_prices(
        tickers=tickers,
        start="2020-01-01",
        end="2020-01-10",
        interval="1d",
        columns=["Close", "Volume"],
    )

    # Only the requested columns should be present
    assert set(df.columns.get_level_values(1)) == {"Close", "Volume"}


def test_caching_behavior(loader, monkeypatch):
    """
    First call should trigger 'download', second call (same args)
    should load from cached file and not call the downloader again.

    We test this by swapping the patched downloader between calls
    and confirming the data does NOT change.
    """
    tickers = ["AAPL"]
    start = "2020-01-01"
    end = "2020-01-10"
    interval = "1d"

    # First call uses the fake downloader defined above
    df1 = loader.load_prices(
        tickers=tickers,
        start=start,
        end=end,
        interval=interval,
    )

    # Now patch yfinance.download to a *different* fake that would
    # produce a different DataFrame if it were called.
    def _different_fake(*args, **kwargs):
        idx = pd.date_range("2020-01-01", periods=5, freq="D")
        return pd.DataFrame(
            {
                "Open": np.zeros(len(idx)),
                "High": np.zeros(len(idx)),
                "Low": np.zeros(len(idx)),
                "Close": np.zeros(len(idx)),
                "Volume": np.zeros(len(idx)),
            },
            index=idx,
        )

    monkeypatch.setattr(
        "data_loader.yf.download",
        _different_fake,
        raising=True,
    )

    # Second call with same args should load from cache
    df2 = loader.load_prices(
        tickers=tickers,
        start=start,
        end=end,
        interval=interval,
    )

    # If caching is used, df2 should still equal df1
    pd.testing.assert_frame_equal(df1, df2, check_freq=False)

