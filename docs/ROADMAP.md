# AlphaPulse Roadmap

Phased build with an approval gate before each phase. Phase 1 is complete and
verified.

## ✅ Phase 1 — Foundation + core vertical slice
Reddit → LLM → Score → API/Dashboard, mock-first. Credibility, spam/bot filters,
ticker extraction, explainable opportunity score, Alembic, Docker, CI, tests.

## ✅ Phase 2 — Async collection & intelligence
- Celery + Redis workers + beat scheduling (eager mode for dev/test, no broker).
- Embedding service (mock feature-hashing ↔ live sentence-transformers).
- Duplicate-post clustering + signal dedup (anti-inflation).
- Cross-run mention-velocity time series (`TickerStat`) feeding the scorer.
- Emerging-theme detection via embedding clustering (`ThemeSnapshot`) with growth.

Remaining Phase 2 stretch (fold into a later pass): live PRAW ingestion at scale,
deeper comment-tree sampling.

## ✅ Phase 3 — Market data, technicals & fundamentals
- Market backend (mock ↔ yfinance; Polygon/Databento would implement the same
  interface): OHLCV, RSI, MACD, EMA/SMA, ADX, Bollinger, VWAP, ATR, beta, 52w
  range, volatility — all indicators in pure numpy.
- Fundamentals: growth, margins, FCF, PE/PS/EV-EBITDA, ROE/ROIC.
- Technical (stance-aware) + fundamental scoring components join the master blend
  with dynamic weight renormalization.
- Direction-aware entry/stop/target trade levels from price + ATR.

## ✅ Phase 4 — News corroboration
- News backend (mock ↔ NewsAPI). Matches news lean + shared catalysts against the
  Reddit thesis → `news` scoring component + opportunity confidence boost/penalty.
- Articles persisted; opportunities carry supporting headlines + shared catalysts.

## ✅ Phase 5 — Machine learning
- Market-derived feature engineering (returns, RSI, MACD, SMA ratios, volatility,
  volume z-score, ATR%), computed identically for training + serving.
- Return models (1/5/20/60-day): dependency-free numpy ridge (default + serving)
  plus optional RF / GradientBoosting / LogReg / MLP / XGBoost / LightGBM.
- Direction accuracy + feature importance per horizon; per-opportunity forecast.
- `alphapulse train` / `POST /ml/train`, `/ml/metrics`, `/ml/predict`, ML page.

Follow-up: fold accumulating alt-data (`TickerStat` mention-velocity/sentiment
time series) into the ML labels once enough run history exists.

## ✅ Phase 6 — Backtesting & paper trading
- Vectorized numpy/pandas backtester (no vectorbt dep): top-N, long-only &
  long/short, equal/risk-adjusted sizing, momentum or ML signal, vs SPY.
- Sharpe, Sortino, max DD, win rate, profit factor, CAGR, exposure, turnover,
  alpha/beta; equity curve + trade log.
- Paper account: rebalance into top bullish opportunities, mark-to-market,
  positions / cash / equity curve / trade log.

## Phase 7 — Live trading (gated)
- Abstract broker interface: Alpaca, IBKR (Binance later). **Never** executes
  without explicit confirmation.

## Phase 8 — Alerts & multi-agent analysts
- Discord/Telegram/email alerts on score/theme/sentiment/breakout triggers.
- Specialized agents (sentiment, news, technicals, fundamentals, macro, risk)
  debate; a portfolio-manager agent issues the final recommendation.

## Stretch
X sentiment, YouTube transcripts, SEC filings, earnings calls, insider trades,
options flow, macro indicators, sector rotation, RL portfolio allocation.
