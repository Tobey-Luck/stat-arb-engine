"""
data_loader.py

Utility for downloading, caching, and loading historical market data
for your statistical arbitrage project.

Main entry point:
    DataLoader.load_prices(...)

Design:
- Uses yfinance as the data source.
- Caches one file per (ticker, interval) in data/raw/ as Parquet.
- Returns a wide DataFrame with index = Date, columns = MultiIndex (ticker, field).

Usage example
-------------
from pathlib import Path
from data_loader import DataLoader

loader = DataLoader(project_root=Path("."))

df = loader.load_prices(
    tickers=["AAPL", "MSFT"],
    start="2015-01-01",
    end="2024-01-01",
    interval="1d",
)

print(df.head())
print(df.columns)  # MultiIndex: (ticker, field)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

import pandas as pd

try:
    import yfinance as yf
except ImportError:  # graceful failure if yfinance not installed
    yf = None


DateLike = Union[str, pd.Timestamp]


@dataclass
class DataLoader:
    """
    Helper class for loading and caching historical market data.

    Parameters
    ----------
    project_root : Path or str, optional
        Root of your project. If None, uses current working directory.
        Data will be stored in project_root / "data" / "raw".
    data_dirname : str, default "data"
        Name of the top-level data directory.
    raw_subdir : str, default "raw"
        Subdirectory under data_dirname where raw files are stored.
    """

    project_root: Optional[Path] = None
    data_dirname: str = "data"
    raw_subdir: str = "raw"

    def __post_init__(self) -> None:
        if self.project_root is None:
            self.project_root = Path.cwd()
        else:
            self.project_root = Path(self.project_root)

        self.data_dir = self.project_root / self.data_dirname
        self.raw_dir = self.data_dir / self.raw_subdir

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        if yf is None:
            raise ImportError(
                "yfinance is not installed. Install it with `pip install yfinance`."
            )

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def load_prices(
        self,
        tickers: Sequence[str],
        start: DateLike,
        end: DateLike,
        interval: str = "1d",
        columns: Optional[Sequence[str]] = None,
        auto_adjust: bool = True,
        force_download: bool = False,
    ) -> pd.DataFrame:
        """
        Load historical OHLCV data for a list of tickers.

        Parameters
        ----------
        tickers : sequence of str
            List of tickers (e.g. ["AAPL", "MSFT"]).
        start : str or pandas.Timestamp
            Start date, e.g. "2015-01-01".
        end : str or pandas.Timestamp
            End date, e.g. "2024-01-01".
        interval : str, default "1d"
            yfinance interval string. Common options: "1d", "1h", "5m".
        columns : sequence of str, optional
            Subset of columns to keep (e.g. ["Open", "High", "Low", "Close", "Volume"]).
            If None, keeps all available columns.
        auto_adjust : bool, default True
            If True, download adjusted prices (dividends, splits).
        force_download : bool, default False
            If True, always re-download from yfinance, ignoring cached files.

        Returns
        -------
        prices : pandas.DataFrame
            Wide DataFrame with Date index and MultiIndex columns (ticker, field).

            Example:
                index: DatetimeIndex
                columns: MultiIndex (ticker, field) like:
                    ("AAPL", "Close"), ("AAPL", "Volume"),
                    ("MSFT", "Close"), ("MSFT", "Volume"), ...
        """
        tickers = list(dict.fromkeys([t.strip().upper() for t in tickers]))

        start_ts = pd.to_datetime(start)
        end_ts = pd.to_datetime(end)

        per_ticker_frames: List[pd.DataFrame] = []

        for ticker in tickers:
            df_t = self._load_single_ticker(
                ticker=ticker,
                start=start_ts,
                end=end_ts,
                interval=interval,
                auto_adjust=auto_adjust,
                force_download=force_download,
            )

            if df_t.empty:
                print(f"[WARN] No data for {ticker} in requested range.")
                continue

            # Filter columns if requested
            if columns is not None:
                col_names = [str(c) for c in df_t.columns]
                mask = [name in columns for name in col_names]
                if not any(mask):
                    print(f"[WARN] No matching columns for {ticker} given {columns}")
                    continue
                df_t = df_t.loc[:, mask]

            # Flatten columns to simple strings
            flat_cols = [str(c) for c in df_t.columns]

            # Attach ticker as top-level column
            df_t.columns = pd.MultiIndex.from_product([[ticker], flat_cols])

            per_ticker_frames.append(df_t)

        if not per_ticker_frames:
            raise ValueError("No data returned for requested tickers and date range.")

        # Align on index and concatenate along columns
        prices = pd.concat(per_ticker_frames, axis=1).sort_index()

        # Restrict to requested date window (just in case)
        prices = prices.loc[(prices.index >= start_ts) & (prices.index <= end_ts)]

        return prices

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _raw_file_path(self, ticker: str, interval: str, auto_adjust: bool) -> Path:
        """
        Construct path to raw cached file for a given ticker and interval.
        """
        suffix = "adj" if auto_adjust else "raw"
        filename = f"{ticker}_{interval}_{suffix}.parquet"
        return self.raw_dir / filename

    def _load_single_ticker(
        self,
        ticker: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        interval: str,
        auto_adjust: bool,
        force_download: bool,
    ) -> pd.DataFrame:
        """
        Load a single ticker, using cache if available.

        Strategy:
        - If cached file exists and force_download is False:
            * Load cached DataFrame.
            * Return the slice between [start, end].
        - Otherwise:
            * Download from yfinance for [start, end].
            * Cache to Parquet.
            * Return the DataFrame.
        """
        path = self._raw_file_path(ticker, interval, auto_adjust)

        if path.exists() and not force_download:
            df = pd.read_parquet(path)
            df = self._ensure_datetime_index(df)
            # Slice to requested range
            df = df.loc[(df.index >= start) & (df.index <= end)]
            return df

        # Need to download
        df = self._download_from_yahoo(
            ticker=ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=auto_adjust,
        )

        if df.empty:
            return df

        # Cache full result
        df.to_parquet(path)

        return df

    @staticmethod
    def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure DataFrame index is a DatetimeIndex with name 'Date'.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            df = df.copy()
            df.index = pd.to_datetime(df.index)

        df.index.name = "Date"
        return df

    @staticmethod
    def _download_from_yahoo(
        ticker: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        interval: str,
        auto_adjust: bool,
    ) -> pd.DataFrame:
        """
        Download data for a single ticker from Yahoo Finance via yfinance.

        Returns a DataFrame with DateTimeIndex and OHLCV columns.

        We normalize columns so that, regardless of how yfinance structures
        them (Index, MultiIndex, tuples, etc.), we end up with simple
        field names like "Open", "High", "Low", "Close", "Volume", ...
        """
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=auto_adjust,
            progress=False,
        )

        if df is None or df.empty:
            print(f"[WARN] No data returned for {ticker}.")
            return pd.DataFrame()

        # Ensure datetime index
        df = DataLoader._ensure_datetime_index(df)
        df = df.sort_index()

        # Flatten columns:
        # yfinance may return a MultiIndex like ('Close', 'AAPL') or even
        # weirder structures; we just take the first element if it's a tuple/list.
        flat_cols = []
        for c in df.columns:
            if isinstance(c, (tuple, list)) and len(c) > 0:
                flat_cols.append(str(c[0]))
            else:
                flat_cols.append(str(c))

        df.columns = pd.Index(flat_cols)

        return df