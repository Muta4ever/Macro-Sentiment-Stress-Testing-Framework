# Step 1 — Economic Rationale & Variable Selection

This note explains *why* each macro indicator and sector ETF was chosen for the
monetary-policy shock framework, and previews the lag structure that Step 3's
VAR modeling will quantify. The goal of the project is to measure how a shift
in Federal Reserve sentiment and policy transmits to different equity sectors —
so every variable below earns its place by illuminating one channel of that
transmission.

---

## 1. Macroeconomic indicators (FRED)

All three are monthly, which sets the cadence of the merged dataset. They are
also the canonical "policy block" in monetary VARs (Christiano–Eichenbaum–Evans
and successors).

### Federal Funds Rate — `FEDFUNDS`
- **Role in the model:** the policy instrument itself — the *impulse source*.
  A "1-σ hawkish shock" in Step 4 is, at the macro level, a surprise move in
  this rate (or in the sentiment that predicts it).
- **Economic channel:** the Fed's primary tool. It anchors the short end of the
  yield curve and, via expectations, the whole term structure that discounts
  equity cash flows.
- **Why monthly:** the FOMC sets the target 8 times a year, but the effective
  rate is observed daily and aggregated to a monthly average by FRED — the right
  frequency to pair with CPI and Industrial Production.

### Consumer Price Index (CPI) — `CPIAUCSL`
- **Role in the model:** the inflation/real-economy channel.
- **Economic channel:** monetary policy reacts to inflation (Taylor principle),
  and inflation erodes nominal cash flows. CPI therefore links the policy stance
  to the discount rate applied to equity valuations. We use the All-Urban-Consumers
  headline series, seasonally adjusted — the series the FOMC actually watches.
- **Transformation note:** for the VAR (Step 3) we'll take the log/month-over-month
  difference to get an inflation *rate*; the level is fetched here so the
  transformation is explicit and reversible.

### Industrial Production — `INDPRO`
- **Role in the model:** the real-activity control.
- **Economic channel:** captures output and demand that drive corporate earnings.
  Including it lets the VAR distinguish a *sector's* response to a rate hike from
  the broader output contraction the hike causes — essential for separating
  sector-specific sensitivity from the market-wide effect.
- **Why not GDP:** IP is monthly; GDP is quarterly. Monthly granularity keeps the
  sample large enough for lag selection in Step 3.

---

## 2. Sector ETFs (Yahoo Finance / SPDR)

We pull the full 11-sector SPDR Select Sector family so the Step 5 dashboard can
offer every sector, but the analysis centers on three that respond very
differently to the same shock — which is the whole point of a *stress test*:

| Ticker | Sector | Sensitivity to a hawkish shock |
|--------|--------|-------------------------------|
| **XLK** | Technology | **Long-duration / growth** — cash flows are far out, so higher discount rates hit valuations hardest. Expected large negative response. |
| **XLF** | Financials | **Rate-sensitive but earnings-positive** — net-interest-margin expansion can offset discount-rate drag. Ambiguous sign, fast transmission. |
| **XLE** | Energy | **Commodity-linked** — driven by demand (IP) and oil prices, only indirectly by rates. Slower, output-coupled response. |

Supporting cast (for dashboard completeness): `XLV` Health Care, `XLY` Consumer
Discretionary, `XLP` Consumer Staples, `XLI` Industrials, `XLB` Materials,
`XLU` Utilities, `XLC` Communication Services, `XLRE` Real Estate.

### Returns, not prices
We compute **log returns** in `market_pipeline.py`. Rationale:
1. Stationarity — prices are ~random walks; returns are the natural stationary
   transform, which is exactly what VAR requires (Step 3 will confirm with ADF).
2. Additivity — log returns aggregate cleanly from daily to monthly by simple
   summation, which is how `merge.resample_market_to_monthly` works.

---

## 3. Frequency alignment

FRED macro series are observed at **month-start**; ETF returns aggregate to
**month-end**. `merge.merge_macro_market` snaps both to the month-end timestamp
and inner-joins, so each row represents one calendar month with policy stance,
inflation, output, and sector returns measured over the same period.

---

## 4. Lag rationale (preview — implemented in Step 3)

Monetary policy transmits with **recognizable, variable delays**, which is why a
*dynamic* model (VAR) rather than a static regression is the right tool:

- **Financial sector (XLF):** near-instant, ~1–3 months. Banks reprice assets and
  liabilities at the first FOMC move.
- **Discount-rate effect on growth stocks (XLK):** 1–6 months. The yield curve
  repriced within days, but equity portfolios rotate over weeks/months.
- **Real economy (CPI, IP):** 6–18 months. The classic "long and variable lags"
  (Friedman). Demand and output take time to respond to financing conditions.

The VAR's lag-selection step (AIC/BIC/HQIC in `statsmodels`) will quantify the
optimal lag length from the data rather than imposing these priors — but the
priors explain *why* we expect a VAR with several lags to fit, and *why* the
12-month IRF horizon in Step 4 is the relevant window for comparing sectors.

---

## 5. What Step 1 does *not* decide yet

- **Sentiment series:** FOMC-text hawkish-dovish scores arrive in Step 2 and will
  enter the VAR as an additional endogenous variable (or an exogenous shock).
- **Differencing of macro levels:** ADF tests in Step 3 will determine whether
  CPI/IP need first-differencing before estimation. We fetch levels here to keep
  that choice explicit and data-driven.
