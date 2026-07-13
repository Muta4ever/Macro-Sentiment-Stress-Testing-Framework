# Macroeconomic Shock & Fed Sentiment Stress-Testing Framework

An institutional-grade framework that combines time-series econometrics (VAR)
with NLP sentiment analysis to model how Federal Reserve policy shifts propagate
into equity sectors. Built step-by-step; **Step 1 (data pipeline) is complete**.

## Project roadmap

| Step | Status | Description |
|------|--------|-------------|
| 1. Data pipeline | ✅ Done | FRED macro indicators + sector ETFs → validated, datetime-aligned DataFrame |
| 2. NLP sentiment | ⏳ Next | Scrape FOMC statements; FinBERT hawkish-dovish scoring |
| 3. VAR modeling | ⏳ | ADF stationarity, differencing, lag selection, VAR estimation |
| 4. IRF & stress tests | ⏳ | Impulse responses for a 1-σ hawkish shock & 50bps scenario |
| 5. Risk dashboard | ⏳ | Streamlit + Plotly interactive resilience viewer |

See [`notebooks/step1_economic_rationale.md`](notebooks/step1_economic_rationale.md)
for why each variable was chosen.

## Quick start (Step 1)

### 1. Install dependencies
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure your FRED API key
Get a free key at <https://fred.stlouisfed.org/docs/api/api_key.html>, then:
```bash
cp config/.env.example .env
# edit .env and set FRED_API_KEY=your_actual_key
```

### 3. Build the dataset
```python
import logging
logging.basicConfig(level=logging.INFO)

from macro_stress.data.merge import build_dataset

df = build_dataset()      # fetches FRED + yfinance, aligns, validates
print(df.head())
print(df.shape)
```

Or from the command line:
```bash
python -m macro_stress.data.merge
```

## What Step 1 produces

A monthly DataFrame indexed by month-end, with columns:

| Column | Source | Meaning |
|--------|--------|---------|
| `federal_funds_rate` | FRED `FEDFUNDS` | Policy rate (%) |
| `cpi` | FRED `CPIAUCSL` | CPI level, SA |
| `industrial_production` | FRED `INDPRO` | IP index, SA |
| `<TICKER>_return` | yfinance | Monthly log return for each of the 11 sector ETFs |

## Project layout
```
macro_stress/
├── config.py                 # series IDs, ETF tickers, API-key loading
├── data/
│   ├── fred_pipeline.py      # FRED fetcher
│   ├── market_pipeline.py    # yfinance fetcher
│   └── merge.py              # alignment, validation, build_dataset()
notebooks/
└── step1_economic_rationale.md
config/.env.example
requirements.txt
```
