"""Central configuration for the Macro-Sentiment Stress-Testing Framework.

Holds the FRED series IDs, sector-ETF universe, sample window, and API-key
loading. Keeping these in one place lets every pipeline module import the same
source of truth instead of hardcoding tickers/IDs.
"""

from __future__ import annotations

import os
from datetime import date

from dotenv import load_dotenv

# Load variables from a local .env file if present (gitignored). This is where
# the FRED_API_KEY lives in development.
load_dotenv()

# --- Sample window ---------------------------------------------------------
# Spans multiple rate cycles (ZIRP, 2015-2018 hikes, 2020 cut, 2022-2023 hike
# cycle) so the VAR in Step 3 sees a meaningful range of policy regimes.
DEFAULT_START: str = "2010-01-01"
DEFAULT_END: str = date.today().isoformat()

# --- FRED macro series -----------------------------------------------------
# Friendly name -> FRED series ID. All three are monthly, seasonally adjusted
# where applicable, and are the canonical choices in monetary-policy VAR
# literature. See notebooks/step1_economic_rationale.md for the justification.
FRED_SERIES: dict[str, str] = {
    "federal_funds_rate": "FEDFUNDS",        # Policy rate (monthly, %)
    "cpi": "CPIAUCSL",                       # CPI All Urban Consumers (SA, index)
    "industrial_production": "INDPRO",       # Industrial Production Index (SA)
}

# --- Sector ETF universe (SPDR Select Sector) ------------------------------
# Full 11-sector SPDR family. Step 4 focuses on Tech/Financials/Energy, but we
# pull the whole suite now so the dashboard (Step 5) can offer every sector.
SECTOR_ETFS: dict[str, str] = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLE": "Energy",
    "XLV": "Health Care",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLU": "Utilities",
    "XLC": "Communication Services",
    "XLRE": "Real Estate",
}

# --- API key ---------------------------------------------------------------
def get_fred_api_key() -> str:
    """Return the FRED API key from the environment.

    Raises a clear, actionable error if it isn't set, rather than letting
    ``fredapi`` fail later with an opaque message.
    """
    key = os.getenv("FRED_API_KEY")
    if not key:
        raise RuntimeError(
            "FRED_API_KEY not found. Get a free key at "
            "https://fred.stlouisfed.org/docs/api/api_key.html and put it in a "
            ".env file as FRED_API_KEY=<your_key>."
        )
    return key


# --- FOMC scraper ----------------------------------------------------------
# Individual FOMC statement pages follow a stable URL pattern:
#   https://www.federalreserve.gov/newsevents/pressreleases/monetaryYYYYMMDDa.htm
# Each year's index of releases lives at:
#   https://www.federalreserve.gov/newsevents/pressreleases/YYYY-press-fomc.htm
FOMC_BASE: str = "https://www.federalreserve.gov"
FOMC_YEAR_INDEX: str = FOMC_BASE + "/newsevents/pressreleases/{year}-press-fomc.htm"
# Descriptive UA so the Fed's logs can identify the bot and we play nice with
# their rate expectations.
FOMC_USER_AGENT: str = (
    "MacroStressFramework/0.1 (educational quant-research project; "
    "+https://github.com/) python-requests"
)
# FOMC default: 8 scheduled meetings/yr. Within a year's index page, several
# releases can share a date (statement + projections). We keep only the
# statement ("monetary...a.htm") and skip projections/longer-run-goals entries.

# --- Sentiment model -------------------------------------------------------
# karoldobiczek/roberta-large-fomc — RoBERTa-large fine-tuned on FOMC
# communications for hawkish/dovish/neutral stance. Openly downloadable
# (not gated), with explicit human-readable labels: {0:dovish, 1:hawkish,
# 2:neutral}. Chosen after the original gtfintechlab/FOMC-RoBERTa proved gated
# and ZiweiChen/FinBERT-FOMC turned out to emit Positive/Negative/Neutral
# (wrong task). See notebooks/step2_sentiment_approach.md.
FOMC_SENTIMENT_MODEL: str = "karoldobiczek/roberta-large-fomc"
