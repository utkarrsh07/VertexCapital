# VertexCapital

[![CI](https://github.com/utkarrsh07/VertexCapital/actions/workflows/ci.yml/badge.svg)](https://github.com/utkarrsh07/VertexCapital/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![Next.js](https://img.shields.io/badge/Next.js-15-black) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)

A quantitative equity research terminal. VertexCapital ranks 567 S&P 500 and TSX 60 stocks every day by combining a machine-learning model of price and volume behaviour with sector-relative fundamentals, tests the model walk-forward over two decades of data it never trained on, and shows the tested strategy's live portfolio in a web terminal alongside a market heatmap and news.

> Research and education project. Not investment advice; no orders are ever placed.

## What it does

- **Ranks the whole universe daily** on a 0-100 score and assigns relative signals (Strong buy, Buy, Hold, Reduce, Sell).
- **Machine-learning model** (ridge regression + histogram gradient boosting) trained on 20 price/volume features from the academic literature, validated with a purged, expanding-window walk-forward test.
- **Fundamental model**: nine factors (valuation, growth, profitability, balance sheet, risk, momentum) ranked within each GICS sector.
- **Evidence-weighted blend**: the machine-learning share of each score is set every scan by its own out-of-sample t-statistic (25% with no edge, up to 65%).
- **Trade levels** from volatility (ATR): entry zone, stop and target for every stock.
- **Six versions of the strategy, tested side by side** over the same years: Focused (25 stocks), Full (top 20%), Size-tilted, Core + strategy (half in the 25 largest companies), Skip crowded themes, and **Buffett-style**: large, profitable US companies ranked half by the model and half by quality, value and low risk (after *Buffett's Alpha*, Frazzini, Kabiller & Pedersen 2018), using SEC filings that are only used once they were public. Every rule was fixed before it was tested.
- **Crash awareness**: momentum-crowding and market-stress features inside the model, plus risk rules that group stocks into themes by how they move together (catching bets that cross sectors, like chips, data-centre builders and utilities trading as one AI trade) and skip crowded themes and stretched stocks.
- **One tested rule, shown live**: on the last trading day of each month the strategy holds the model's top 20% (or a focused top 25) in equal weights, keeping a stock while it stays in the top 40% (top 50). The Strategy tab's holdings, trades and month-to-date return come from the same function as the backtest, and every new month's portfolio is saved on the day to build a live record that is never backfilled.
- **Portfolio construction**: top-ranked names sized by score, volatility and company size, sector and theme caps, Ledoit-Wolf covariance, a volatility target and a market-regime filter.
- **Web terminal** (Next.js): the Strategy tab (current holdings, this month's trades, where each holding ranks against the buy and sell lines, live record), a sector heatmap with market breadth, a charting terminal, and a Model page that compares the strategy with the S&P 500, Nasdaq, Dow, Russell 2000, TSX and MSCI World.

## Architecture

```mermaid
flowchart LR
  Y[(Yahoo Finance)] --> S[vertex_screener.py<br/>prices, fundamentals, ATR levels]
  S --> F[vertex_ml.py<br/>features, walk-forward training,<br/>evaluation, regime]
  F --> C[Composite score<br/>evidence-weighted blend]
  S --> C
  C --> P[Signals and portfolio<br/>Ledoit-Wolf, vol target]
  P --> J[(data/vertex/screener.json)]
  J --> A[Next.js API routes]
  Y -. live quotes, news .-> A
  A --> U[Terminal UI<br/>Strategy, Market,<br/>Strategy Terminal, Model]
```

## How the model works

**Universe and data.** 567 stocks (S&P 500 and TSX 60), up to 27 years of daily adjusted prices (back to 1999, so the test covers the dot-com bust and 2008) and current fundamentals from Yahoo Finance, refreshed by each scan.

**Features.** Every month, each feature is ranked across all stocks (rank-normalised to [-0.5, 0.5]) so the model learns relative, not absolute, patterns and is robust to outliers.

| Feature | Research basis |
|---|---|
| 12-1 month momentum | Jegadeesh & Titman (1993) |
| 6-1 month momentum | Jegadeesh & Titman (1993) |
| 3 month momentum | Jegadeesh & Titman (1993) |
| 1 month reversal | Jegadeesh (1990) |
| 3M volatility | Ang, Hodrick, Xing & Zhang (2006) |
| 3M downside volatility | Ang, Chen & Xing (2006) |
| 1Y beta | Frazzini & Pedersen (2014) |
| Idiosyncratic volatility | Ang, Hodrick, Xing & Zhang (2006) |
| Distance to 52W high | George & Hwang (2004) |
| Price vs 50-day avg | Brock, Lakonishok & LeBaron (1992) |
| Price vs 200-day avg | Brock, Lakonishok & LeBaron (1992) |
| Max daily return (lottery) | Bali, Cakici & Whitelaw (2011) |
| Amihud illiquidity | Amihud (2002) |
| Volume shock 20d/120d | Gervais, Kaniel & Mingelgrin (2001) |
| RSI(14) | Wilder (1978) |
| Sector-relative momentum | Moskowitz & Grinblatt (1999) |
| Residual momentum | Blitz, Huij & Martens (2011) |
| Industry momentum | Moskowitz & Grinblatt (1999) |
| 3-year reversal | De Bondt & Thaler (1985) |
| Momentum crowding | Daniel & Moskowitz (2016); Lou & Polk (2022) |

**Target.** Each stock's next-21-trading-day return minus the universe median, rank-normalised. Predicting relative performance removes the market's direction, which no stock-level model can forecast reliably.

**Market state.** The S&P 500's 3-month volatility and drawdown are added unranked, with two interaction terms (momentum x stress, crowding x stress), so the model can learn that crowded winners behave differently in stressed markets.

**Models.** Ridge regression (linear, interpretable) and histogram gradient boosting (non-linear interactions), combined by averaging their cross-sectional ranks.

**Validation.** Expanding-window walk-forward on a fixed calendar (last trading day of each month): the first 24 months train the model, which then predicts the next month, retraining every 3 months. A one-month purge gap stops training labels overlapping the test month (Lopez de Prado, 2018). Turnover is charged 10 basis points each way, and holdings use a buffer rule (keep names while they stay in the top 40%) to avoid trading on small rank changes.

**Calibration.** The out-of-sample average excess return and hit rate of each model quintile become each stock's "expected 1-month excess" and "beat the universe" figures, so expectations come from measured history rather than assumptions.

## Results
Walk-forward, out-of-sample: **2002-12-31 to 2026-10-30** (287 monthly rebalances on the last trading day of each month, ~23.9 years). The model never saw a month before predicting it. Generated from the scan of 2026-12-07.

| Metric | Value |
|---|---|
| Rank information coefficient (ensemble) | +0.033 (t-stat 4.29, positive in 62% of months) |
| Strategy vs equal-weight universe | +6.0% per year |
| Average monthly turnover | 26% |

| Line | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| VertexCapital, focused (25 stocks, net of costs) | +30.1% | 20.7% | 1.46 | -44.5% |
| VertexCapital, full (top 20%, net of costs) | +23.5% | 17.9% | 1.31 | -49.0% |
| Equal-weight universe | +17.5% | 15.4% | 1.14 | -45.5% |
| Nasdaq 100 (QQQ) | +15.6% | 18.1% | 0.86 | -49.7% |
| S&P 500 (SPY) | +11.2% | 14.4% | 0.78 | -50.8% |
| Dow Jones (DIA) | +10.2% | 13.9% | 0.73 | -47.0% |
| TSX 60 (XIU) | +10.2% | 12.6% | 0.81 | -43.1% |
| Russell 2000 (IWM) | +10.0% | 19.5% | 0.51 | -52.5% |

**How to read this.** The fair comparison is the strategy against the equal-weight universe, because both share the same stock list (and the same survivorship bias, below). A rank IC around 0.03-0.05 with a t-stat above 2 is generally considered a useful signal; the current t-stat of 4.29 meets that bar, which is why the score gives the machine-learning model a weight set by its own evidence.

## Limitations

- **Survivorship bias.** The universe is today's index members, so companies that were removed or went bankrupt are missing. This flatters every backtest on this page, often by 1-3% a year over a decade.
- **Not point-in-time data.** Yahoo adjusted prices can be revised; a professional system would use a point-in-time database.
- **Fundamentals are not backtested.** Free data only provides current values, so the nine fundamental factors cannot be validated historically.
- Past out-of-sample performance does not guarantee future results.

## Tech stack

Python (pandas, NumPy, scikit-learn, yfinance) for data, modelling and backtesting; Next.js 15 / React 19 / TypeScript for the terminal; hand-built SVG charts; GitHub Actions for tests.

## Running locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install scikit-learn yfinance pandas numpy scipy pytest
python -u backend/vertex_screener.py --root .     # full scan: ~30-40 minutes, 27 years of prices (--years 13 is faster)
cd terminal; npm install; npm run dev              # open http://localhost:3000/vertex
```

Tests: `python -m pytest tests/test_vertex_screener.py` (offline, synthetic data, including a check that the walk-forward model finds a planted signal and finds nothing in pure noise).

## Key files

| Path | Purpose |
|---|---|
| `backend/vertex_screener.py` | Scan pipeline: data, fundamentals, trade levels, scoring, signals, portfolio, report |
| `backend/vertex_variants.py` | The six strategy versions: rules, weights, backtest and live holdings |
| `backend/vertex_sec.py` | Point-in-time company financials from SEC EDGAR (XBRL frames) for the Buffett-style version |
| `backend/vertex_ml.py` | Features, walk-forward training, evaluation, calibration, regime, benchmarks |
| `terminal/app/vertex/page.tsx` | Terminal UI |
| `terminal/app/api/vertex/` | API routes: report, candles, live quotes, market snapshot, news, scan |
| `track_record/strategy_live.json` | Each month's portfolio, saved by the scan on the day it was chosen (the live record) |
| `tests/` | Offline tests for the pipeline, the model, the monthly strategy rule and the live record |

## References

Jegadeesh & Titman (1993); Jegadeesh (1990); De Bondt & Thaler (1985); Daniel & Moskowitz (2016), "Momentum Crashes"; Lou & Polk (2022), "Comomentum"; Barroso & Santa-Clara (2015); Moskowitz & Grinblatt (1999); Blitz, Huij & Martens (2011); George & Hwang (2004); Ang, Hodrick, Xing & Zhang (2006); Frazzini & Pedersen (2014); Frazzini, Kabiller & Pedersen (2018), "Buffett's Alpha"; Novy-Marx (2013); Bali, Cakici & Whitelaw (2011); Amihud (2002); Novy-Marx (2013); Asness, Frazzini & Pedersen (2019); Gu, Kelly & Xiu (2020), "Empirical Asset Pricing via Machine Learning"; Ledoit & Wolf (2004); Lopez de Prado (2018), *Advances in Financial Machine Learning*.
