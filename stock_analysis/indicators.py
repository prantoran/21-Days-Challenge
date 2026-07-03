"""Data processing and indicator computation with proper validation.

Previously, functions like calc_avg_price() would silently produce None on
unexpected input formats, and the stock processing loops had no validation —
crashing mid-iteration with opaque pandas/numpy errors.

This module validates inputs and raises descriptive errors.
"""

import logging
import re
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class InvalidDataError(ValueError):
    """Raised when input data does not meet expected format or constraints."""


# --- Company Classification ---

COMPANY_CLASSES = ["Acq.Corp", "Inc", "Group", "Limited", "Holdings", "Other"]

_COMPANY_MAPPINGS = {
    "acquisition corp": 0,
    "acquisition corporation": 0,
    "inc": 1,
    "incorporated": 1,
    "group": 2,
    "ltd": 3,
    "limited": 3,
    "holdings": 4,
    "others": 5,
}


def classify_company(company_name: str) -> str:
    """Classify a company by its name suffix.

    Args:
        company_name: The company name string.

    Returns:
        A classification string from COMPANY_CLASSES.

    Raises:
        InvalidDataError: If company_name is None or not a string.
    """
    if company_name is None:
        raise InvalidDataError("company_name cannot be None")
    if not isinstance(company_name, str):
        raise InvalidDataError(
            f"company_name must be a string, got {type(company_name).__name__}"
        )

    lowered = company_name.lower()
    for key, idx in _COMPANY_MAPPINGS.items():
        if key in lowered:
            return COMPANY_CLASSES[idx]
    return "Other"


# --- Price Parsing ---


def calc_avg_price(price_range: str) -> Optional[float]:
    """Parse a price range string like '$10-$15' into an average price.

    Args:
        price_range: A string like "$10-$15", "$10", or "-" (no price).

    Returns:
        The average price as a float, or None if the value indicates missing data.

    Raises:
        InvalidDataError: If the price_range format is unrecognizable.
    """
    if price_range is None:
        raise InvalidDataError("price_range cannot be None")
    if not isinstance(price_range, str):
        raise InvalidDataError(
            f"price_range must be a string, got {type(price_range).__name__}"
        )

    stripped = price_range.strip()
    if stripped in ("-", "", "N/A", "n/a"):
        return None

    parts = stripped.split("-")
    try:
        if len(parts) == 1:
            return float(parts[0].replace("$", "").strip())
        elif len(parts) == 2:
            low = float(parts[0].replace("$", "").strip())
            high = float(parts[1].replace("$", "").strip())
            return (low + high) / 2
        else:
            raise InvalidDataError(
                f"Unexpected price range format with {len(parts)} parts: {price_range!r}"
            )
    except ValueError as e:
        raise InvalidDataError(
            f"Cannot parse numeric value from price range {price_range!r}: {e}"
        ) from e


# --- Growth Feature Computation ---

_REQUIRED_OHLCV_COLUMNS = {"Open", "High", "Low", "Close", "Volume"}


def _validate_ohlcv(df: pd.DataFrame, context: str = "") -> None:
    """Validate that a DataFrame has required OHLCV columns."""
    if df is None:
        raise InvalidDataError(f"DataFrame cannot be None{' (' + context + ')' if context else ''}")
    if not isinstance(df, pd.DataFrame):
        raise InvalidDataError(
            f"Expected a DataFrame, got {type(df).__name__}{' (' + context + ')' if context else ''}"
        )
    if df.empty:
        raise InvalidDataError(
            f"DataFrame is empty{' (' + context + ')' if context else ''}"
        )
    missing = _REQUIRED_OHLCV_COLUMNS - set(df.columns)
    if missing:
        raise InvalidDataError(
            f"DataFrame missing required columns: {sorted(missing)}"
            f"{' (' + context + ')' if context else ''}"
        )


def compute_growth_features(
    df: pd.DataFrame,
    periods: Optional[list[int]] = None,
    future_period: int = 30,
) -> pd.DataFrame:
    """Compute historical and future growth features on price data.

    Args:
        df: DataFrame with at least a 'Close' column and a DatetimeIndex.
        periods: List of lookback periods in days. Defaults to [1, 3, 7, 30, 90, 252, 365].
        future_period: Number of days forward for future growth. Defaults to 30.

    Returns:
        The input DataFrame augmented with growth columns.

    Raises:
        InvalidDataError: If the DataFrame is missing required columns or is empty.
    """
    if "Close" not in df.columns:
        raise InvalidDataError("DataFrame must have a 'Close' column for growth computation")
    if df.empty:
        raise InvalidDataError("Cannot compute growth features on an empty DataFrame")

    if periods is None:
        periods = [1, 3, 7, 30, 90, 252, 365]

    result = df.copy()
    for period in periods:
        col_name = f"growth_{period}d"
        shifted = result["Close"].shift(period)
        with np.errstate(divide="ignore", invalid="ignore"):
            result[col_name] = result["Close"] / shifted

    future_col = f"growth_future_{future_period}d"
    shifted_future = result["Close"].shift(-future_period)
    with np.errstate(divide="ignore", invalid="ignore"):
        result[future_col] = shifted_future / result["Close"]

    return result


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute basic technical indicators (SMA, volatility) on price data.

    Args:
        df: DataFrame with OHLCV columns.

    Returns:
        The input DataFrame augmented with technical indicator columns.

    Raises:
        InvalidDataError: If required columns are missing or DataFrame is empty.
    """
    _validate_ohlcv(df, context="compute_technical_indicators")

    result = df.copy()

    result["SMA10"] = result["Close"].rolling(10).mean()
    result["SMA20"] = result["Close"].rolling(20).mean()
    result["growing_moving_average"] = np.where(
        result["SMA10"] > result["SMA20"], 1, 0
    )
    result["high_minus_low_relative"] = (result["High"] - result["Low"]) / result["Close"]
    result["volatility"] = result["Close"].rolling(30).std() * np.sqrt(252)

    return result


# --- Maturity Parsing (Eurostat yield curve) ---


def extract_maturity_months(maturity_code: str) -> int:
    """Parse a maturity code like 'Y10_M2' into total months.

    Args:
        maturity_code: A string like "Y10_M2", "M3", "Y1".

    Returns:
        Total months as an integer.

    Raises:
        InvalidDataError: If the maturity code is None, empty, or unparseable.
    """
    if not maturity_code or not isinstance(maturity_code, str):
        raise InvalidDataError(
            f"maturity_code must be a non-empty string, got {maturity_code!r}"
        )

    y_match = re.search(r"Y(\d+)", maturity_code)
    m_match = re.search(r"M(\d+)", maturity_code)

    if not y_match and not m_match:
        raise InvalidDataError(
            f"Cannot parse maturity from {maturity_code!r}: "
            "expected format like 'Y10', 'M3', or 'Y10_M2'"
        )

    years = int(y_match.group(1)) if y_match else 0
    months = int(m_match.group(1)) if m_match else 0

    return years * 12 + months
