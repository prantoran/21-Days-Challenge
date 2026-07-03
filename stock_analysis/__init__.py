"""Stock analysis utilities with proper error handling."""

from stock_analysis.data_fetching import (
    DataFetchError,
    fetch_ipo_data,
    fetch_ticker_history,
    fetch_multiple_tickers,
)
from stock_analysis.indicators import (
    calc_avg_price,
    classify_company,
    compute_growth_features,
    compute_technical_indicators,
)

__all__ = [
    "DataFetchError",
    "fetch_ipo_data",
    "fetch_ticker_history",
    "fetch_multiple_tickers",
    "calc_avg_price",
    "classify_company",
    "compute_growth_features",
    "compute_technical_indicators",
]
