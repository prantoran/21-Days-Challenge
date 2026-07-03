"""Data fetching utilities with proper error propagation.

Previously, all fetch functions silently swallowed errors by catching exceptions,
printing them, and returning empty DataFrames. Callers had no way to distinguish
between "no data found" and "a network/parsing error occurred", leading to subtle
downstream bugs (e.g. empty ticker lists, NaN-filled computations).

This module raises typed exceptions so callers can decide how to handle failures.
"""

import logging
import time
from io import StringIO
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


class DataFetchError(Exception):
    """Raised when data fetching or parsing fails."""

    def __init__(self, message: str, source: Optional[str] = None, cause: Optional[Exception] = None):
        self.source = source
        self.cause = cause
        super().__init__(message)


class NoDataFoundError(DataFetchError):
    """Raised when the request succeeds but no usable data is present."""


def fetch_ipo_data(year: Optional[int] = None, category: str = "listed") -> pd.DataFrame:
    """Fetch IPO data from stockanalysis.com.

    Args:
        year: The IPO year to fetch (e.g. 2024). None fetches all.
        category: One of "listed", "withdrawn". Defaults to "listed".

    Returns:
        DataFrame with IPO data.

    Raises:
        DataFetchError: On network errors, HTTP errors, or parsing failures.
        NoDataFoundError: When the page contains no parseable tables.
        ValueError: On invalid arguments.
    """
    valid_categories = ("listed", "withdrawn")
    if category not in valid_categories:
        raise ValueError(f"category must be one of {valid_categories}, got {category!r}")

    if category == "withdrawn":
        url = "https://stockanalysis.com/ipos/withdrawn/"
    elif year is not None:
        url = f"https://stockanalysis.com/ipos/{year}/"
    else:
        url = "https://stockanalysis.com/ipos/"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/58.0.3029.110 Safari/537.3"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.Timeout as e:
        raise DataFetchError(
            f"Request to {url} timed out", source=url, cause=e
        ) from e
    except requests.exceptions.ConnectionError as e:
        raise DataFetchError(
            f"Connection error fetching {url}", source=url, cause=e
        ) from e
    except requests.exceptions.HTTPError as e:
        raise DataFetchError(
            f"HTTP {response.status_code} from {url}", source=url, cause=e
        ) from e
    except requests.exceptions.RequestException as e:
        raise DataFetchError(
            f"Request failed for {url}: {e}", source=url, cause=e
        ) from e

    try:
        html_io = StringIO(response.text)
        tables = pd.read_html(html_io)
    except ValueError as e:
        raise NoDataFoundError(
            f"No tables found at {url}", source=url, cause=e
        ) from e
    except Exception as e:
        raise DataFetchError(
            f"Failed to parse HTML tables from {url}: {e}", source=url, cause=e
        ) from e

    if not tables:
        raise NoDataFoundError(f"No tables found at {url}", source=url)

    return tables[0]


def fetch_ticker_history(
    ticker: str,
    period: str = "max",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch historical price data for a single ticker via yfinance.

    Args:
        ticker: The ticker symbol (e.g. "AAPL").
        period: Data period (default "max").
        interval: Data interval (default "1d").

    Returns:
        DataFrame with OHLCV data indexed by date.

    Raises:
        DataFetchError: If yfinance returns empty data or raises an error.
        ValueError: If ticker is empty.
    """
    if not ticker or not ticker.strip():
        raise ValueError("ticker must be a non-empty string")

    try:
        import yfinance as yf
    except ImportError as e:
        raise DataFetchError(
            "yfinance is not installed. Run: pip install yfinance",
            source=ticker,
            cause=e,
        ) from e

    try:
        ticker_obj = yf.Ticker(ticker)
        history = ticker_obj.history(period=period, interval=interval)
    except Exception as e:
        raise DataFetchError(
            f"Failed to fetch history for {ticker!r}: {e}",
            source=ticker,
            cause=e,
        ) from e

    if history is None or history.empty:
        raise NoDataFoundError(
            f"No historical data returned for {ticker!r}. "
            "The ticker may be delisted or invalid.",
            source=ticker,
        )

    return history


def fetch_multiple_tickers(
    tickers: list[str],
    period: str = "max",
    interval: str = "1d",
    delay_seconds: float = 1.0,
    on_error: str = "warn",
) -> tuple[pd.DataFrame, list[tuple[str, DataFetchError]]]:
    """Fetch historical data for multiple tickers with error isolation.

    Unlike the original loop that crashed entirely when a single ticker failed,
    this function isolates per-ticker failures and reports them.

    Args:
        tickers: List of ticker symbols.
        period: Data period passed to yfinance.
        interval: Data interval passed to yfinance.
        delay_seconds: Pause between requests to avoid rate limiting.
        on_error: How to handle per-ticker failures:
            - "warn": Log a warning and continue (default).
            - "raise": Raise immediately on first failure.
            - "skip": Silently skip failed tickers.

    Returns:
        A tuple of (combined_dataframe, list_of_errors).
        Each error entry is (ticker, DataFetchError).

    Raises:
        ValueError: If tickers list is empty or on_error is invalid.
        DataFetchError: If on_error="raise" and any ticker fails.
    """
    if not tickers:
        raise ValueError("tickers list must not be empty")
    valid_on_error = ("warn", "raise", "skip")
    if on_error not in valid_on_error:
        raise ValueError(f"on_error must be one of {valid_on_error}, got {on_error!r}")

    frames: list[pd.DataFrame] = []
    errors: list[tuple[str, DataFetchError]] = []

    for i, ticker in enumerate(tickers):
        try:
            df = fetch_ticker_history(ticker, period=period, interval=interval)
            df["Ticker"] = ticker
            frames.append(df)
        except DataFetchError as e:
            if on_error == "raise":
                raise
            elif on_error == "warn":
                logger.warning("Failed to fetch %s (%d/%d): %s", ticker, i + 1, len(tickers), e)
            errors.append((ticker, e))

        if i < len(tickers) - 1:
            time.sleep(delay_seconds)

    if not frames:
        combined = pd.DataFrame()
    else:
        combined = pd.concat(frames, ignore_index=False)

    return combined, errors
