# Macroeconomic Shock & Fed Sentiment Stress-Testing Framework

An institutional-grade framework that combines time-series econometrics (VAR)
with NLP sentiment analysis to model how Federal Reserve policy shifts propagate
into equity sectors. Built step-by-step; **Step 1 (data pipeline) is complete**.

## Project roadmap

| Step | Status | Description |
|------|--------|-------------|
| 1. Data pipeline | ✅ Done | FRED macro indicators + sector ETFs → validated, datetime-aligned DataFrame |
| 2. NLP sentiment | ✅ Done | Scrape FOMC statements; FOMC-RoBERTa hawkish-dovish scoring |
| 3. VAR modeling | ⏳ Next | ADF stationarity, differencing, lag selection, VAR estimation |
| 4. IRF & stress tests | ⏳ | Impulse responses for a 1-σ hawkish shock & 50bps scenario |
| 5. Risk dashboard | ⏳ | Streamlit + Plotly interactive resilience viewer |

See [`notebooks/step1_economic_rationale.md`](notebooks/step1_economic_rationale.md)
for the macro variable choices and
[`notebooks/step2_sentiment_approach.md`](notebooks/step2_sentiment_approach.md)
for the hawkish-dovish model choice and scoring methodology.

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
├── config.py                 # series IDs, ETF tickers, FOMC + model config
├── data/
│   ├── fred_pipeline.py      # FRED fetcher
│   ├── market_pipeline.py    # yfinance fetcher
│   └── merge.py              # alignment, validation, build_dataset()
├── nlp/
│   ├── fomc_scraper.py       # FOMC statement scraper
│   └── sentiment.py          # FOMC-RoBERTa hawkish-dovish scorer
notebooks/
├── step1_economic_rationale.md
└── step2_sentiment_approach.md
config/.env.example
requirements.txt
```

## Step 2: FOMC sentiment (hawkish-dovish scoring)

Already installed the Step 1 deps? Step 2 adds `transformers`, `torch`,
`beautifulsoup4`, `requests`, and `nltk`:

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt   # optional but improves sentence splitting
```

Then score FOMC statements on a [-1, +1] hawkish-dovish scale:

```python
import logging
logging.basicConfig(level=logging.INFO)

from macro_stress.nlp.fomc_scraper import build_fomc_corpus
from macro_stress.nlp.sentiment import FOMCSentimentScorer

corpus = build_fomc_corpus(years=range(2023, 2025))   # date | url | text
scorer = FOMCSentimentScorer()                         # loads FOMC-RoBERTa once
scores = scorer.score_corpus(corpus)                   # date | score | hds | ...
print(scores.head())
```

The first run downloads the FOMC stance model (~1.4GB for roberta-large, cached
by Hugging Face thereafter). See
[`notebooks/step2_sentiment_approach.md`](notebooks/step2_sentiment_approach.md)
for why a hawkish/dovish-specific model replaces generic FinBERT and how the
score is computed.
