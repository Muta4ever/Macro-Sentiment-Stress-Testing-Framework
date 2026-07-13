"""Alignment, validation, and orchestration for the merged dataset.

This module is the single entry point for Step 1: it pulls macro data from FRED
and market data from Yahoo Finance, resamples the daily market series to match
FRED's monthly cadence, joins them on a shared datetime index, and runs a set
of data-validation checks. Downstream steps (sentiment, VAR, IRF) only need
:func:`build_dataset`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import DEFAULT_END, DEFAULT_START
from .fred_pipeline import fetch_fred_series
from .market_pipeline import fetch_sector_etfs

logger = logging.getLogger(__name__)

# --- Sanity-range bounds used by validate_merged() ------------------------
# Column name substring -> (min, max). Values outside the range are flagged.
RANGE_CHECKS: dict[str, tuple[float, float]] = {
    "federal_funds_rate": (-1.0, 25.0),     # %, allow mild negative (ECB-style)
    "cpi": (0.0, np.inf),                   # index, strictly positive
    "industrial_production": (0.0, np.inf), # index, strictly positive
}
# Any column containing "_return" is checked against these bounds (daily/monthly
# log returns beyond +/-50% would indicate a data error, not a real move).
RETURN_BOUNDS = (-0.5, 0.5)


def resample_market_to_monthly(market: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily sector log returns to month-end monthly returns.

    Summing daily log returns over a month yields the monthly log return
    (log returns are additive). Month-end timestamping aligns naturally with
    FRED's monthly observations snapped to the first of the following month.

    Returns
    -------
    pd.DataFrame
        One column per ticker named ``<TICKER>_return``, indexed by month-end.
    """
    returns = market["log_return"].copy()
    # Skip the all-NaN first row from the diff before resampling.
    # min_count=1 keeps all-NaN months as NaN instead of coercing them to 0.0.
    # This matters for XLC/XLRE, which didn't exist before 2018/2015 — a 0.0
    # there would be a fabricated "no change" return and silently corrupt the VAR.
    monthly = returns.resample("ME").sum(min_count=1)
    monthly = monthly.add_suffix("_return")
    monthly.index.name = "month_end"
    return monthly


def _snap_to_month_end(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Move month-start timestamps (FRED convention) to month-end."""
    return idx.to_period("M").to_timestamp("M")


def merge_macro_market(macro: pd.DataFrame, market_monthly: pd.DataFrame) -> pd.DataFrame:
    """Inner-join macro and monthly market data on calendar month.

    Both indices are normalized to the month-end timestamp, then inner-joined so
    the result contains only months present in *both* sources (no spurious NaNs
    from non-overlapping tails).
    """
    macro = macro.copy()
    market_monthly = market_monthly.copy()

    macro.index = _snap_to_month_end(macro.index)
    market_monthly.index = market_monthly.index.normalize()

    merged = macro.join(market_monthly, how="inner")
    merged.index.name = "month_end"
    return merged


def validate_merged(df: pd.DataFrame) -> bool:
    """Run basic data-validation checks and log a summary report.

    Returns ``True`` if no hard errors were found, ``False`` otherwise. Warnings
    (e.g. a small number of missing values) do not flip the result.

    Checks:
      * Duplicate index entries.
      * Expected monthly row count for the sample window.
      * Missing-value report per column (and fully-empty columns).
      * Range/sanity checks on macro levels and sector returns.
    """
    ok = True
    lines: list[str] = ["", "=" * 60, "Merged dataset — validation report", "=" * 60]

    # --- Duplicate index -------------------------------------------------
    dup = df.index.duplicated().sum()
    if dup:
        ok = False
        lines.append(f"  [FAIL] Duplicate index entries: {int(dup)}")
    else:
        lines.append("  [OK]   No duplicate index entries.")

    # --- Row count -------------------------------------------------------
    if len(df) >= 2:
        span_months = (df.index[-1].year - df.index[0].year) * 12 + (
            df.index[-1].month - df.index[0].month
        ) + 1
        lines.append(f"  [INFO] {len(df)} months present spanning ~{span_months} months.")

    # --- Missing values --------------------------------------------------
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        lines.append("  [OK]   No missing values.")
    else:
        lines.append("  [WARN] Missing values per column:")
        for col, n in missing.items():
            lines.append(f"           {col}: {int(n)}")

    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        ok = False
        lines.append(f"  [FAIL] Fully empty columns: {empty_cols}")

    # --- Range checks ----------------------------------------------------
    for substr, (lo, hi) in RANGE_CHECKS.items():
        col = next((c for c in df.columns if c == substr), None)
        if col is None or df[col].dropna().empty:
            continue
        out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
        if out_of_range:
            ok = False
            lines.append(
                f"  [FAIL] {col}: {int(out_of_range)} values outside [{lo}, {hi}]"
            )
        else:
            lines.append(f"  [OK]   {col}: within [{lo}, {hi}].")

    return_cols = [c for c in df.columns if c.endswith("_return")]
    for col in return_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            lines.append(f"  [WARN] {col}: entirely NaN — ticker may not have listed yet.")
            continue
        # Flag exact zeros: real monthly returns are essentially never exactly
        # 0.0, so a cluster of them usually signals fabricated all-NaN->0 rows.
        n_zeros = int((non_null == 0.0).sum())
        if n_zeros:
            ok = False
            lines.append(f"  [FAIL] {col}: {n_zeros} exact 0.0 returns (possible all-NaN aggregation bug).")
        # Coverage below 90% hints at a ticker that listed mid-sample (e.g. XLC/XLRE).
        coverage = len(non_null) / len(df) if len(df) else 1.0
        if coverage < 0.90:
            lines.append(f"  [WARN] {col}: {coverage:.0%} coverage — likely listed mid-sample.")
        lo, hi = RETURN_BOUNDS
        out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
        if out_of_range:
            lines.append(f"  [WARN] {col}: {int(out_of_range)} returns beyond ±{hi:.0%}")
        else:
            lines.append(f"  [OK]   {col}: returns within ±{hi:.0%}.")

    lines.append("=" * 60)
    logger.info("\n".join(lines))
    return ok


def build_dataset(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
) -> pd.DataFrame:
    """End-to-end Step 1 pipeline: FRED + Yahoo Finance -> validated DataFrame.

    Returns the cleaned, datetime-aligned monthly DataFrame. Logs a validation
    report and raises ``RuntimeError`` if hard validation checks fail.
    """
    macro = fetch_fred_series(start=start, end=end)
    market = fetch_sector_etfs(start=start, end=end)
    market_monthly = resample_market_to_monthly(market)

    merged = merge_macro_market(macro, market_monthly)
    if not validate_merged(merged):
        raise RuntimeError(
            "Merged dataset failed hard validation checks — see log above."
        )
    return merged


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    df = build_dataset()
    print(df.head())
    print(f"\nFinal shape: {df.shape}")
