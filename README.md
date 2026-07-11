# AlphaPulse

**AI-powered alternative-data investment research platform.**

AlphaPulse mines investor discussion (Reddit as *Bloomberg-style alternative
data*), runs each post through an LLM analyst, scores ticker-level opportunities
with an explainable model, and surfaces them in an API and dashboard. Reddit is
**never** a sole signal — it is one noisy input blended with LLM quality, author
credibility, engagement, mention velocity, market technicals + fundamentals,
news corroboration, and ML return forecasts.

> **Scope: US stock equities only.** Crypto is excluded end-to-end (subreddits,
> ticker extraction, and opportunities); index ETFs are used only as the backtest
> benchmark, never surfaced as tradable ideas.

> ⚠️ Research tooling, not investment advice. Live trading is gated behind
> explicit confirmation.

---

## Status — Phases 1–6 complete ✅

The end-to-end loop works today, **mock-first (zero API keys required)**:

```
Reddit → spam/bot filter → classify → ticker extraction → LLM analysis →
duplicate clustering → mention velocity → theme detection →
market data + technicals + fundamentals → news corroboration →
opportunity score (+ ML return forecast) → API + dashboard
              ↳ backtesting engine · paper-trading account
```

**Phase 1 — foundation + core vertical slice**
- **Reddit ingestion** with a swappable backend (`mock` ↔ live PRAW).
- **Spam/bot filtering** + **author credibility** (0–100) scoring.
- **Ticker extraction** (precision-first regex + LLM-surfaced long tail).
- **LLM analysis** (`mock` ↔ live Anthropic/OpenAI): summary, stance, confidence,
  sentiment, catalysts, risks, horizon, themes, quality score.
- **Master opportunity score** (0–100), fully explainable, configurable weights.

**Phase 2 — async + intelligence**
- **Celery + Redis** async workers and **beat** scheduling (periodic runs). Runs
  inline with **no broker** when `CELERY_EAGER=true` (dev/test default).
- **Embedding service** (`mock` feature-hashing ↔ live sentence-transformers).
- **Duplicate-post clustering** — collapses reposts/pumps so coordinated
  duplication can't inflate mention counts.
- **Cross-run mention velocity** — a persisted `TickerStat` time series feeds an
  *acceleration* signal into the scorer.
- **Emerging-theme detection** — embedding clusters, labeled and tracked for
  run-over-run growth.

**Phase 3 — market data, technicals & fundamentals**
- **Market backend** (`mock` deterministic OHLCV ↔ live **yfinance**; Polygon/
  Databento would implement the same interface).
- **Technical indicators** in pure numpy — RSI, MACD, SMA/EMA, ADX, ATR,
  Bollinger, VWAP, returns, 52-week position (no TA-Lib dependency).
- **Fundamentals** — growth, margins, FCF, PE/PS/EV-EBITDA, ROE/ROIC.
- **Technical + fundamental scoring components** join the master blend (Reddit is
  never the sole signal); the technical score is *stance-aware* (does the chart
  confirm the thesis?). Missing market data renormalizes weights over what's left.
- **Trade plan** per opportunity — direction-aware entry / stop / target from
  price + ATR, with reward:risk.

**Phase 4 — news corroboration**
- **News backend** (`mock` deterministic ↔ live **NewsAPI**).
- **Reddit↔news corroboration** — matches news directional lean and shared
  catalysts against the Reddit thesis; agreement boosts opportunity confidence
  and feeds a `news` scoring component, conflict reduces it. Cross-checking the
  alt-data signal, so Reddit is never trusted alone.
- Opportunities carry supporting headlines + shared catalysts; articles persisted.

**Phase 5 — machine learning**
- **Feature engineering** from market history (trailing returns, RSI, MACD, SMA
  ratios, volatility, volume z-score, ATR%) — computed identically for training
  and serving (no train/serve skew).
- **Return models** for 1/5/20/60-day horizons. Default is a **dependency-free
  numpy ridge** (also the serving model, persisted to the DB); RandomForest,
  GradientBoosting, LogisticReg, MLP, **XGBoost**, **LightGBM** are optional via
  the `ml` extra, used for metric/feature-importance comparison.
- **Direction accuracy + feature importance** per horizon; opportunities carry a
  **return forecast**. Train with `alphapulse train` or `POST /ml/train`.

**Phase 6 — backtesting & paper trading**
- **Vectorized backtester** (numpy/pandas — no vectorbt dependency): top-N,
  long-only or long/short, equal or risk-adjusted sizing, momentum **or** the
  Phase-5 ML forecast as the signal, benchmarked vs SPY.
- **Metrics** — Sharpe, Sortino, max drawdown, CAGR, win rate, profit factor,
  exposure, turnover, alpha/beta — plus an equity curve and trade log.
- **Paper account** — rebalances into the current top bullish opportunities,
  marks to market, tracks cash / positions / equity curve / trade log. Never
  touches a real broker (that's Phase 7, behind explicit confirmation).

**Tooling:** FastAPI, Streamlit (11 pages incl. Backtests + Portfolio), CLI,
Alembic (6 migrations), Docker Compose (db/redis/api/dashboard/worker/beat), CI,
**pytest (90 tests)**, Ruff/Black/mypy.

Later phases: live trading (gated), alerts, multi-agent debate. See
[`docs/ROADMAP.md`](docs/ROADMAP.md).

---

## Quickstart (no keys needed)

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# One-command demo: create tables + run the pipeline on mock data
alphapulse seed

# Explore the results
alphapulse serve         # API + docs at http://localhost:8000/docs
alphapulse dashboard     # dashboard at http://localhost:8501
```

Or the whole stack (Postgres + Redis + API + dashboard) in Docker:

```bash
docker compose up --build
```

### CLI

| Command | Description |
|---|---|
| `alphapulse init-db` | Create tables |
| `alphapulse run` | Run the pipeline once |
| `alphapulse seed` | init-db + run (demo) |
| `alphapulse serve` | FastAPI server |
| `alphapulse dashboard` | Streamlit dashboard |
| `alphapulse train` | Train ML return models (`--model`, `--horizons`) |
| `alphapulse backtest` | Backtest a strategy (`--top-n`, `--direction`, `--signal`) |
| `alphapulse paper` | Rebalance the paper account into top opportunities |
| `alphapulse worker` | Celery worker (needs Redis + `CELERY_EAGER=false`) |
| `alphapulse beat` | Celery beat scheduler (periodic runs) |

### API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness + backend/DB status |
| GET | `/opportunities` | Ranked opportunities (+ technicals, trade plan) |
| GET | `/market/{symbol}` | Price, technicals, fundamentals, trade levels |
| GET | `/news` | Collected news (`?symbol=`, `?run_id=`) |
| POST | `/ml/train` | Train return models (`?model=`, `?horizons=`) |
| GET | `/ml/metrics` | Per-horizon accuracy + feature importance |
| GET | `/ml/predict/{symbol}` | Predicted forward returns |
| POST | `/backtest` | Run a backtest; `GET /backtest` history |
| GET/POST | `/paper`, `/paper/rebalance` | Paper account state / rebalance |
| GET | `/themes` | Detected themes (`?emerging_only=true`) |
| GET | `/tickers/velocity` | Tickers ranked by mention acceleration |
| GET | `/tickers/{symbol}/history` | Mention time series across runs |
| GET | `/runs` | Pipeline run history |
| POST | `/runs/trigger` | Run the pipeline (`?async_mode=true` → Celery) |

### Async / scheduling

```bash
# With Redis running and CELERY_EAGER=false:
alphapulse worker      # process tasks
alphapulse beat        # fire the pipeline every CELERY_BEAT_INTERVAL_SECONDS
# Or the whole async stack:
docker compose up --build     # brings up worker + beat alongside api/dashboard
```

---

## Going live (swap mocks for real data)

Everything is mock-first. Flip a backend and provide the matching keys in `.env`
(copy from [`.env.example`](.env.example)):

```bash
REDDIT_BACKEND=live      # + REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET
LLM_BACKEND=live         # + ANTHROPIC_API_KEY (or OPENAI_API_KEY, LLM_PROVIDER=openai)
```

Then install the extras: `pip install -e ".[reddit,llm]"`. No pipeline code
changes — the factories (`get_reddit_backend`, `get_llm_backend`) pick the
backend from config and every backend emits the same DTOs.

---

## Configuration

All configuration is environment-driven and validated by pydantic
([`app/config/settings.py`](app/config/settings.py)). Highlights:

- `DATABASE_URL` — SQLite by default; Postgres via one line.
- `REDDIT_BACKEND` / `LLM_BACKEND` — `mock` or `live`.
- `SCORE_WEIGHT_*` — opportunity-score component weights (auto-normalized).
- `OPPORTUNITY_MIN_SCORE` — threshold to surface an opportunity.

---

## Development

```bash
make install-dev     # editable install + all extras
make test            # pytest + coverage
make lint            # ruff
make format          # ruff --fix + black
make typecheck       # mypy
make migrate         # alembic upgrade head
pre-commit install   # enable hooks
```

Architecture and design decisions: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## License

Proprietary — portfolio / research use.
