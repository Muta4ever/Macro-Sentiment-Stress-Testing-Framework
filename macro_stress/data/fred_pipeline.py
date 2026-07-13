"""FRED macro-indicator pipeline.

Fetches the macro series defined in ``config.FRED_SERIES`` from the St. Louis
Fed's FRED API and returns them as one wide, datetime-indexed DataFrame.
"""

from __future__ import annotations

import logging

import pandas as pd
from fredapi import Fred

from ..config import FRED_SERIES, get_fred_api_key

logger = logging.getLogger(__name__)


def fetch_fred_series(
    series_map: dict[str, str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Pull multiple FRED series and combine them into a single DataFrame.

    Parameters
    ----------
    series_map:
        Mapping of friendly column name -> FRED series ID. Defaults to the
        canonical set in ``config.FRED_SERIES``.
    start, end:
        Observation window (YYYY-MM-DD strings). ``None`` lets FRED return the
        full history of each series.

    Returns
    -------
    pd.DataFrame
        Wide DataFrame indexed by ``observation_date`` (month-start for these
        monthly series), one column per friendly name. Missing-value counts are
        logged; series that fail to return are skipped with a warning.
    """
    series_map = series_map if series_map is not None else FRED_SERIES
    api_key = get_fred_api_key()
    fred = Fred(api_key=api_key)

    frames: list[pd.DataFrame] = []
    for friendly_name, series_id in series_map.items():
        try:
            series = fred.get_series(series_id, observation_start=start, observation_end=end)
        except Exception as exc:  # fredapi raises generic Exception on HTTP errors
            logger.warning("FRED series %s (%s) failed: %s", series_id, friendly_name, exc)
            continue

        series.name = friendly_name
        n_missing = int(series.isna().sum())
        if n_missing:
            logger.info("FRED series %s: %d missing values", friendly_name, n_missing)
        else:
            logger.info("FRED series %s: OK (%d observations)", friendly_name, len(series))

        frames.append(series.to_frame())

    if not frames:
        raise RuntimeError("No FRED series could be retrieved — check the API key and series IDs.")

    macro = pd.concat(frames, axis=1)
    macro.index.name = "observation_date"
    return macro
