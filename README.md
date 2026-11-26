# Impact of Crude Oil Price Shocks on the Indian Stock Market

**Capstone Project 1 · Swapnil Agnihotri · 2026**

Python, SQL and Power BI analysis of 19 years of real data (September 2007 to October 2026).

> **Question:** Do crude oil price shocks move Indian equities, and has that relationship changed, including during the 2026 Gulf oil shock?

![Dashboard page 1](dashboard/screenshots/page1.png)
![Dashboard page 2](dashboard/screenshots/page2.png)

> Add your two Power BI screenshots as `dashboard/screenshots/page1.png` and `page2.png`, then this section will show them.

## Short answer

There is **no single oil effect**. The link between weekly Brent and NIFTY 50 moves changes sign with the kind of shock:

| Period | Brent–NIFTY weekly correlation | What was happening |
|---|---|---|
| 2007–2013 | **+0.37** | Financial crisis and recovery; oil moved with global demand |
| 2014–2019 | +0.07 | Shale glut, cheap oil |
| 2020–2021 | +0.32 | COVID collapse and recovery |
| 2022–2025 | −0.05 | Russia–Ukraine war, inflation |
| 2026 YTD | **−0.50** | Gulf supply shock: oil up, stocks down |

A model fitted on 2007–2025 predicted a gain of about **+10%** for 2026, but NIFTY 50 actually fell about **−11%** (out-of-sample R² = −0.26).

## Key findings

1. **The relationship flips with the type of shock.** Demand-driven periods show a positive link; the 2026 supply shock shows a negative one.
2. **23 oil shocks** were identified (Brent moves of ±20% over 20 trading days; 11 up, 12 down, 3 in 2026).
3. **Oil does not lead NIFTY.** Granger tests of Brent → NIFTY are not significant at 1 to 4 weeks (p = 0.23 to 0.66).
4. **Sectors split.** Per +1% Brent, relative to NIFTY: Energy & PSU (CPSE) +0.068 and Resources & Energy +0.059; FMCG −0.040 and Auto & Transport −0.029.
5. **March 2026 sector scorecard.** NIFTY −11.3%; Energy & PSU −2.5%; Pharma −4.9%; IT −5.0%; Auto & Transport −14.0%; Banks −17.0%; **PSU Banks −19.8%**.
6. **The rupee channel appeared in 2026.** Brent in rupees reached a record of about ₹12,848 per barrel on 7 April 2026.

## Data

All public. Source details are in `data/source_manifest.csv`.

| Series | Provider |
|---|---|
| Brent and WTI spot (USD/bbl) | US EIA |
| USD/INR | US Federal Reserve H.10 via FRED |
| NIFTY 50 index | NSE history file |
| NIFTY 50 extension and sector proxies | AMFI NAV history (index-fund and sector-fund NAVs) |
| VIX (control) | CBOE |

Data-quality steps: the raw NIFTY file ends on 13 April 2026, so it is continued using the daily returns of a Nifty 50 index fund (0.9997 daily correlation with the index); an ETF unit split that looked like a −90% day was detected and adjusted; WTI's negative price on 20 April 2020 is why **Brent** is used for all return calculations.

## Method

1. Weekly (Friday close) log returns for NIFTY, Brent and USD/INR.
2. Five fixed calendar periods, set before looking at results.
3. Correlation by period and a rolling 52-week correlation.
4. Shock detection: Brent 20-day move beyond ±20%, with a 40-day cool-off.
5. Event study around each shock, compared with random dates.
6. OLS regression of NIFTY on Brent and USD/INR with **Newey-West (HAC, 4 lags)** standard errors; full sample, each period, and ex-COVID.
7. Granger causality tests (lags 1 to 4, both directions).
8. Sector sensitivity and the 2026 scorecard.
9. Out-of-sample test: fit on 2007–2025, predict 2026.
10. The core analysis repeated in **SQL** (window functions, shock detection) and cross-checked against Python: the same 23 events.
11. A two-page **Power BI** dashboard with DAX measures.

## Repository layout

```
├── README.md
├── requirements.txt
├── LICENSE
├── notebooks/        Oil_Shock_Preprocessing.ipynb   (cleaning and weekly returns)
│                     Oil_Shock_Analysis_Code.ipynb   (analysis, runnable end to end)
├── src/              the original Python scripts (01 to 04)
├── sql/              oil_shock_analysis.sql
├── data/             clean daily and weekly panels, results/ tables
├── raw/              the downloaded source files
├── dashboard/        Power BI file (.pbix), screenshots, icons
└── docs/             proposal and explanation documents
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

1. Open `notebooks/Oil_Shock_Preprocessing.ipynb` and run all cells. It reads `raw/` and writes cleaned files to `data/`.
2. Open `notebooks/Oil_Shock_Analysis_Code.ipynb` and run all cells. It reads `data/`, `raw/` and `sql/`.

Start Jupyter from the repository root or from the `notebooks/` folder. Python 3.10 or newer.

*SQL note:* the SQL queries use `LN`, `EXP` and `SQRT`. Some SQLite builds lack them, so the notebook registers them in Python before running the queries.

## Dashboard (Power BI)

Open the `.pbix` file in `dashboard/`. Page 1 has the period slicer, KPI cards (Brent in USD, Brent in rupees, NIFTY drawdown, correlation), an indexed line chart, a rolling correlation chart, the Brent vs NIFTY scatter and the shock events table. Page 2 covers sector sensitivity and the 2026 scorecard. The DAX measures are described in `docs/`.

## Limitations

- **Association, not causation.** Oil and stocks both respond to global events.
- **Few episodes:** 23 shocks, only 3 in 2026. The 2026 estimates use 42 weeks and may change.
- **NIFTY 50 is a price index.** After 13 April 2026 it is chained from an index-fund NAV, which includes dividends (tracking difference about 0.4% a year).
- **Sector proxies are ETFs and mutual funds, not exact indices.** Active funds add manager choice and fees.
- Brent (London close) and NIFTY (Mumbai close) are not simultaneous; weekly data reduces but does not remove this.

## Author

**Swapnil Agnihotri** · Capstone Project 1

## Licence

Code: MIT (see `LICENSE`). Data belongs to its original providers; check each provider's terms before reuse.
