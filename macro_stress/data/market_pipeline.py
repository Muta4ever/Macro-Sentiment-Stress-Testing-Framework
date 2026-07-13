"""Sector-ETF market pipeline.

Fetches daily adjusted-close prices for the SPDR sector ETFs from Yahoo Finance
via ``yfinance`` and derives log returns. Daily granularity is preserved here;
resampling to monthly happens in ``merge.py`` so the transformation stays
explicit and testable.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yfinance as yf

from ..config import SECTOR_ETFS

logger = logging.getLogger(__name__)


def fetch_sector_etfs(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Download sector ETF prices and compute daily log returns.

    Parameters
    ----------
    tickers:
        List of ETF tickers. Defaults to the keys of ``config.SECTOR_ETFS``
        (the full 11-sector SPDR suite).
    start, end:
        Date window (YYYY-MM-DD). ``None`` returns the full available history.

    Returns
    -------
    pd.DataFrame
        Two-level column index: top level groups ``price`` and ``log_return``,
        second level is the ticker. Indexed by trading date (daily).
    """
    tickers = tickers if tickers is not None else list(SECTOR_ETFS.keys())
    ticker_str = " ".join(tickers)

    logger.info("Downloading %d sector ETFs from Yahoo Finance...", len(tickers))
    raw = yf.download(ticker_str, start=start, end=end, auto_adjust=False, progress=False)

    # When a single ticker is requested yfinance returns flat columns; normalize
    # so the rest of the function can assume a MultiIndex.
    if isinstance(raw.columns, pd.Index) and not isinstance(raw.columns, pd.MultiIndex):
        raw = pd.concat({tickers[0]: raw}, axis=1)

    # Prefer Adj Close for total-return correctness.
    if "Adj Close" in raw.columns.get_level_values(0):
        prices = raw["Adj Close"][tickers]
    else:
        prices = raw["Close"][tickers]
    prices = prices.sort_index()
    prices.index.name = "date"

    n_missing = int(prices.isna().sum().sum())
    logger.info("Sector prices: %d rows, %d missing cells", len(prices), n_missing)

    # Daily log returns — standard for VAR on financial series (additive, more
    # stationary than prices). The first row is all-NaN by definition.
    log_returns = np.log(prices / prices.shift(1))

    out = pd.concat({"price": prices, "log_return": log_returns}, axis=1)
    out.columns = out.columns.reorder_levels([0, 1])
    return out
