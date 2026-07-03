"""Shared utilities for Stock Market Analytics ZoomCamp 2025 homework.

This module consolidates duplicated patterns found across notebook cells:
- Web scraping from stockanalysis.com
- yfinance ticker data downloads
- Growth feature computation
- DataFrame merging with date alignment
- FRED economic data fetching
- Forward-fill helpers
"""

import time
from datetime import date
from io import StringIO
from typing import Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# Common headers for web scraping
_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/58.0.3029.110 Safari/537.3"
    )
}


# ---------------------------------------------------------------------------
# Web Scraping Utilities
# ---------------------------------------------------------------------------


def fetch_stockanalysis_table(
    url_path: str, timeout: int = 10
) -> pd.DataFrame:
    """Fetch the first HTML table from a stockanalysis.com page.

    Parameters
    ----------
    url_path : str
        The path portion of the URL (e.g. "ipos/2024/", "ipos/withdrawn/").
    timeout : int
        Request timeout in seconds.

    Returns
    -------
    pd.DataFrame
        The first table found on the page, or an empty DataFrame on failure.
    """
    url = f"https://stockanalysis.com/{url_path.strip('/')}/"
    try:
        response = requests.get(url, headers=_DEFAULT_HEADERS, timeout=timeout)
        response.raise_for_status()
        html_io = StringIO(response.text)
        tables = pd.read_html(html_io)
        if not tables:
            raise ValueError(f"No tables found at {url}")
        return tables[0]
    except requests.exceptions.RequestException as e:
        print(f"Request failed for {url}: {e}")
    except ValueError as ve:
        print(f"Data error: {ve}")
    except Exception as ex:
        print(f"Unexpected error fetching {url}: {ex}")
    return pd.DataFrame()


def get_ipos_by_year(year: int) -> pd.DataFrame:
    """Fetch IPO data for a given year from stockanalysis.com."""
    return fetch_stockanalysis_table(f"ipos/{year}")


def get_withdrawn_ipos() -> pd.DataFrame:
    """Fetch withdrawn IPO data from stockanalysis.com."""
    return fetch_stockanalysis_table("ipos/withdrawn")


# ---------------------------------------------------------------------------
# yfinance Utilities
# ---------------------------------------------------------------------------


def download_ticker_history(
    symbol: str, period: str = "max", interval: str = "1d"
) -> pd.DataFrame:
    """Download historical price data for a ticker via yfinance.

    Parameters
    ----------
    symbol : str
        Ticker symbol (e.g. "^GSPC", "GC=F", "BTC-USD").
    period : str
        Data period (default "max").
    interval : str
        Data interval (default "1d").

    Returns
    -------
    pd.DataFrame
        Historical price data.
    """
    ticker_obj = yf.Ticker(symbol)
    return ticker_obj.history(period=period, interval=interval)


def download_multiple_tickers(
    tickers: list,
    period: str = "max",
    interval: str = "1d",
    sleep_seconds: float = 0.5,
) -> dict:
    """Download history for multiple tickers with rate limiting.

    Returns a dict mapping ticker symbol -> DataFrame.
    """
    results = {}
    for i, ticker in enumerate(tickers):
        print(f"{i}/{len(tickers)} Downloading {ticker}")
        try:
            results[ticker] = download_ticker_history(ticker, period, interval)
        except Exception as e:
            print(f"  Error downloading {ticker}: {e}")
            results[ticker] = pd.DataFrame()
        if sleep_seconds > 0 and i < len(tickers) - 1:
            time.sleep(sleep_seconds)
    return results


# ---------------------------------------------------------------------------
# Growth Feature Computation
# ---------------------------------------------------------------------------

_GROWTH_PERIODS = [1, 3, 7, 30, 90, 365]


def compute_growth_features(
    df: pd.DataFrame,
    prefix: str,
    periods: Optional[list] = None,
    price_col: str = "Close",
) -> pd.DataFrame:
    """Compute multi-period growth features from a price column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a price column.
    prefix : str
        Prefix for the growth column names (e.g. "dax", "snp500").
    periods : list of int, optional
        Look-back periods in days. Defaults to [1, 3, 7, 30, 90, 365].
    price_col : str
        Name of the price column to use.

    Returns
    -------
    pd.DataFrame
        DataFrame containing only the growth columns.
    """
    if periods is None:
        periods = _GROWTH_PERIODS
    result = df.copy()
    for i in periods:
        result[f"growth_{prefix}_{i}d"] = (
            result[price_col] / result[price_col].shift(i)
        )
    growth_keys = [k for k in result.columns if k.startswith("growth")]
    return result[growth_keys]


# ---------------------------------------------------------------------------
# DataFrame Merge Utilities
# ---------------------------------------------------------------------------


def prepare_for_merge(df: pd.DataFrame) -> pd.DataFrame:
    """Remove timezone info from a DataFrame's DatetimeIndex for merge compatibility.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame whose index may be timezone-aware.

    Returns
    -------
    pd.DataFrame
        DataFrame with timezone-naive index.
    """
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_localize(None)
    return df


def merge_on_date(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: str = "Date",
    how: str = "left",
    validate: str = "many_to_one",
) -> pd.DataFrame:
    """Merge two DataFrames on a date column, handling timezone differences.

    The right DataFrame's index is used as the join key. Timezone info is
    automatically removed from the right DataFrame's index if present.

    Parameters
    ----------
    left : pd.DataFrame
        Left DataFrame with a date column.
    right : pd.DataFrame
        Right DataFrame with a DatetimeIndex.
    left_on : str
        Column name in left DataFrame to join on.
    how : str
        Type of merge (default "left").
    validate : str
        Merge validation rule (default "many_to_one").

    Returns
    -------
    pd.DataFrame
        Merged DataFrame.
    """
    right = prepare_for_merge(right)
    return pd.merge(
        left,
        right,
        how=how,
        left_on=left_on,
        right_index=True,
        validate=validate,
    )


def sequential_merge(
    base_df: pd.DataFrame,
    merge_dfs: list,
    left_on: str = "Date",
) -> pd.DataFrame:
    """Sequentially merge multiple DataFrames onto a base DataFrame.

    Parameters
    ----------
    base_df : pd.DataFrame
        Starting DataFrame.
    merge_dfs : list of pd.DataFrame
        DataFrames to merge sequentially (each joined on its index).
    left_on : str
        Column in base_df to join on.

    Returns
    -------
    pd.DataFrame
        Result after all merges.
    """
    result = base_df
    for df in merge_dfs:
        result = merge_on_date(result, df, left_on=left_on)
    return result


# ---------------------------------------------------------------------------
# FRED Economic Data Utilities
# ---------------------------------------------------------------------------


def fetch_fred_series(
    series_id: str, start: Optional[date] = None
) -> pd.DataFrame:
    """Fetch a FRED economic data series via pandas_datareader.

    Parameters
    ----------
    series_id : str
        FRED series identifier (e.g. "GDPPOT", "FEDFUNDS", "DGS10").
    start : date, optional
        Start date for the data. Defaults to 70 years ago.

    Returns
    -------
    pd.DataFrame
        FRED data series.
    """
    import pandas_datareader as pdr

    if start is None:
        end = date.today()
        start = date(year=end.year - 70, month=end.month, day=end.day)
    return pdr.DataReader(series_id, "fred", start=start)


def fetch_fred_with_growth(
    series_id: str,
    yoy_shift: int,
    mom_shift: int,
    start: Optional[date] = None,
) -> pd.DataFrame:
    """Fetch a FRED series and compute year-over-year and month-over-month growth.

    Parameters
    ----------
    series_id : str
        FRED series identifier.
    yoy_shift : int
        Number of periods for year-over-year calculation.
    mom_shift : int
        Number of periods for month/quarter-over-month/quarter calculation.
    start : date, optional
        Start date.

    Returns
    -------
    pd.DataFrame
        DataFrame with original series plus _yoy and _qoq/_mom columns.
    """
    df = fetch_fred_series(series_id, start)
    col = series_id
    prefix = col.lower()
    df[f"{prefix}_us_yoy"] = df[col] / df[col].shift(yoy_shift) - 1
    df[f"{prefix}_us_qoq"] = df[col] / df[col].shift(mom_shift) - 1
    return df


# ---------------------------------------------------------------------------
# Forward-Fill Utilities
# ---------------------------------------------------------------------------


def ffill_fields(df: pd.DataFrame, fields: list) -> pd.DataFrame:
    """Forward-fill specified columns in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    fields : list of str
        Column names to forward-fill.

    Returns
    -------
    pd.DataFrame
        DataFrame with specified fields forward-filled.
    """
    df = df.copy()
    for field in fields:
        df[field] = df[field].ffill()
    return df


# ---------------------------------------------------------------------------
# Stock Feature Engineering
# ---------------------------------------------------------------------------


def generate_stock_features(
    history_df: pd.DataFrame, ticker: str
) -> pd.DataFrame:
    """Generate standard stock features from yfinance history data.

    Adds ticker, date, month, growth, and volatility columns.

    Parameters
    ----------
    history_df : pd.DataFrame
        Raw history from yfinance.
    ticker : str
        Ticker symbol.

    Returns
    -------
    pd.DataFrame
        DataFrame with engineered features.
    """
    df = history_df.copy()
    df["Ticker"] = ticker
    df["Date"] = df.index
    df["Month"] = df["Date"].dt.month

    # Growth features
    for i in [7, 30, 90, 252]:
        df[f"growth_{i}d"] = df["Close"] / df["Close"].shift(i)

    # Volatility (rolling 30-day std of daily returns)
    daily_returns = df["Close"].pct_change()
    df["volatility"] = daily_returns.rolling(window=30).std() * np.sqrt(252)

    # Future growth columns
    for i in range(1, 13):
        df[f"future_growth_{i}m"] = (
            df["Close"].shift(-i * 21) / df["Close"]
        )

    # 30-day future growth
    df["growth_future_30d"] = df["Close"].shift(-30) / df["Close"]
    df["is_positive_growth_30d_future"] = df["growth_future_30d"] > 1

    return df


# ---------------------------------------------------------------------------
# Price Parsing Utilities
# ---------------------------------------------------------------------------


def parse_price_range(price_range: str) -> Optional[float]:
    """Parse a price range string (e.g. '$10-$12') into an average price.

    Parameters
    ----------
    price_range : str
        Price range string like "$10-$12" or "$15" or "-".

    Returns
    -------
    float or None
        Average price, or None if unparseable.
    """
    if price_range == "-":
        return None
    parts = price_range.split("-")
    if len(parts) == 1:
        return float(parts[0].replace("$", ""))
    return (float(parts[0].replace("$", "")) + float(parts[1].replace("$", ""))) / 2
