# AlphaPulse Architecture

## Design principles

1. **Reddit is alternative data, never a sole signal.** The opportunity score
   blends five components; Reddit sentiment is one, deliberately capped by
   weight. Market/news/ML inputs slot into the same scorer in later phases.
2. **Mock-first, live-ready.** Every external dependency sits behind an
   interface with a deterministic mock backend, so the whole system runs, tests,
   and demos with zero API keys. Going live is a config flip.
3. **Explainable by construction.** Every opportunity carries its component
   breakdown; every LLM read carries reasoning, catalysts, and risks.
4. **Typed, tested, modular.** Pydantic DTOs at every boundary, SQLAlchemy 2.0
   models, service factories, and a thin read layer shared by API + dashboard.

## Layered layout

```
app/
  config/      Typed settings (pydantic-settings), single source of truth
  core/        Logging (structlog), exception hierarchy
  database/    Engine, session scope, declarative base + timestamp mixin
  models/      ORM: Author, RedditPost/Comment, Ticker, Mention, Analysis,
               Opportunity, PipelineRun  (+ string enums)
  services/
    reddit/    Backend (mock|PRAW) · ticker extraction · spam/bot filters ·
               credibility · content classifier · factory
    llm/       Backend (mock|Anthropic|OpenAI) · prompts · structured schema ·
               factory
    embeddings/ Vectorization (mock ↔ sentence-transformers) + clustering
    themes/    Emerging-theme detection (embedding clusters + growth)
    market/    OHLCV/technicals/fundamentals (mock ↔ yfinance) + context glue
    news/      Financial news (mock ↔ NewsAPI) + Reddit↔news corroboration
    backtesting/ Vectorized top-N engine + performance metrics
    portfolio/ Paper-trading account (rebalance, mark-to-market)
    scoring/   Opportunity score + technical/fundamental ratings + trade levels
    queries.py Read-side accessors for API + dashboard
  pipelines/   core_pipeline (+ clustering, velocity) end-to-end orchestration
  api/         FastAPI factory + routers (health, opportunities, market, news,
               themes, tickers, runs)
  dashboard/   Streamlit multi-page UI (8 pages)
  worker.py    Celery app + beat schedule    tasks.py  Celery tasks
  cli.py       `alphapulse` entrypoint
  ml/          Features + return models (numpy default; sklearn/xgb/lgbm optional)
               + trainer + predictor
```

## Phase 2 additions — async + intelligence

- **Embeddings** (`services/embeddings`) — an `EmbeddingBackend` (mock
  feature-hashing ↔ live sentence-transformers) plus numpy-only greedy cosine
  clustering. No scikit-learn needed in mock mode.
- **Duplicate clustering** (`pipelines/clustering`) — near-duplicate posts share
  a `cluster_id`; a ticker's signals are collapsed to one-per-cluster so
  coordinated reposting can't inflate mentions.
- **Mention velocity** (`pipelines/velocity`) — compares each ticker to its count
  in the previous successful run, persists a `TickerStat` row (the time series),
  and returns a 0-100 velocity that *replaces* the within-run velocity component
  in the scorer once history exists.
- **Emerging themes** (`services/themes`) — embedding clusters labeled by top
  terms / dominant ticker, tracked run-over-run; growth ≥ threshold (or first
  appearance) flags `is_emerging`. Persisted as `ThemeSnapshot`.
- **Async execution** (`app/worker.py`, `app/tasks.py`) — a Celery app with a
  beat schedule fires `run_pipeline_task` every N seconds. `CELERY_EAGER=true`
  runs tasks inline with no broker, so dev/test exercise the same code path.

## Phase 3 additions — market data, technicals & fundamentals

- **Market backend** (`services/market`) — a `MarketBackend` (mock synthetic
  OHLCV ↔ live yfinance) supplying history, snapshot, and fundamentals. Technical
  indicators (`indicators.py`) are pure numpy — RSI, MACD, SMA/EMA, ADX, ATR,
  Bollinger, VWAP, returns, 52-week position — so no TA-Lib/scikit-learn is
  needed in mock mode.
- **Market/scoring glue** (`services/market/context.py`) — builds a
  `MarketContext`: technicals + `technical_score` (stance-aware confirmation) +
  `fundamental_score` (quality/value blend) + direction-aware `TradeLevels`
  (entry/stop/target from ATR). Kept out of `market/__init__` to keep the import
  graph acyclic (scoring imports market schemas, not vice-versa).
- **Dynamic scoring** — `score_ticker` now accepts optional `technical` /
  `fundamental` ratings. Present components are blended with weights
  **renormalized over whatever is present**, so a non-tradable symbol simply
  reallocates weight to the Reddit components, and Phase 1/2 behavior is exact
  when market data is absent. Reddit is never the sole signal when it is present.

## Phase 4 additions — news corroboration

- **News backend** (`services/news`) — a `NewsBackend` (mock deterministic ↔ live
  NewsAPI) returning catalyst-bearing headlines per ticker with a directional lean.
- **Corroboration** (`services/news/corroboration.py`) — compares a ticker's news
  against its Reddit stance and catalysts: agreement (matching lean + shared
  catalyst terms) raises a 0-100 corroboration score and an opportunity
  **confidence boost**; conflicting news reduces both. The score joins the master
  blend as the optional `news` component (renormalized like the market ones).
- **Persistence** — articles are stored per run (`NewsArticle`); opportunities
  carry `news_score`, `news_corroborates`, `shared_catalysts`, and supporting
  headlines for the card. This is how AlphaPulse cross-checks alt-data against
  reported news — Reddit is never trusted alone.

## Phase 5 additions — machine learning

- **Features** (`ml/features.py`) — market-derived features (trailing returns,
  RSI, MACD%, SMA ratios, volatility, volume z-score, ATR%) built the same way
  for training labels and live serving, avoiding train/serve skew.
- **Models** (`ml/models.py`) — the default **numpy ridge** is dependency-free
  and JSON-serializable, so it's also the *serving* model (persisted to the DB,
  usable in any process). RandomForest / GradientBoosting / LogReg / MLP /
  XGBoost / LightGBM are optional (lazy-imported) for metric + feature-importance
  comparison.
- **Trainer / predictor** (`ml/trainer.py`, `ml/predictor.py`) — pool features
  across a universe, train one model per horizon, evaluate on a holdout, persist
  an `MLTrainingRun` (metrics + importance + serving blob). The pipeline attaches
  a return forecast to each opportunity *iff* models exist (so zero-setup runs are
  unchanged). ML is an informational overlay, not a score component — it never
  gates the mock-first pipeline.

## Phase 6 additions — backtesting & paper trading

- **Backtester** (`services/backtesting`) — a vectorized numpy/pandas engine (no
  vectorbt/Backtrader dependency): at each rebalance it ranks the universe by a
  signal (momentum, or the Phase-5 ML forecast), forms an equal- or
  risk-weighted top-N long-only / long-short book, holds for `holding_days`, and
  compounds actual forward moves into an equity curve vs SPY. `metrics.py`
  computes Sharpe / Sortino / max DD / CAGR / win rate / profit factor / exposure
  / turnover / alpha / beta. Results persist as `BacktestRun`.
- **Paper trading** (`services/portfolio/paper.py`) — a long-only paper account
  that rebalances into the current top bullish opportunities at (mock or live)
  prices, records `PaperTrade`s, maintains `PaperPosition`s and cash, and
  snapshots a `PaperEquityPoint` curve. It never calls a broker — live execution
  is Phase 7, behind explicit confirmation.

## Data flow (Phases 1–6)

```
                 ┌─────────────┐
 subreddits ───▶ │ RedditBackend│ (mock | live PRAW)  → RawPost DTOs
                 └──────┬──────┘
                        ▼
        credibility + spam/bot filter  ──▶ persist Author, RedditPost (audit even if spam)
                        ▼ (non-spam)
             content classifier + regex ticker extraction
                        ▼
                 ┌─────────────┐
                 │ LLMBackend  │ (mock | live) → LLMAnalysis (structured)
                 └──────┬──────┘
                        ▼
        persist Analysis + Mentions (regex/LLM)   accumulate PostSignal[ticker]
                        ▼ (after all posts)
        cluster near-duplicate posts → set cluster_id ; dedupe signals per ticker
                        ▼
        mention velocity vs previous run → persist TickerStat time series
                        ▼
        emerging-theme detection (embedding clusters) → persist ThemeSnapshot
                        ▼
   per ticker: build MarketContext (technicals + fundamentals + trade levels)
                        ▼
   per ticker: fetch news → corroborate vs Reddit stance (persist NewsArticle)
                        ▼
  scoring.score_ticker(velocity + market + news) → 0–100 master + breakdown
                        ▼
  if ML models trained: attach forward-return forecast (predict_returns)
                        ▼
  persist Opportunity (+ market + trade plan + news + ML forecast), finalize run
                        ▼
  API /opportunities · /market · /news · /ml · /backtest · /paper · /themes · …
```

Separate, on-demand steps operate on the accumulated data:
- **Train** (`alphapulse train` / `POST /ml/train`) — pool market history, fit
  per-horizon models.
- **Backtest** (`alphapulse backtest` / `POST /backtest`) — simulate a strategy
  on price history.
- **Paper** (`alphapulse paper` / `POST /paper/rebalance`) — rebalance the paper
  account into the latest top opportunities.

The whole pipeline also runs asynchronously: Celery **beat** fires
`run_pipeline_task` on a schedule; a **worker** executes it (or inline when
`CELERY_EAGER=true`).

## The opportunity score

`score_ticker(signals, ...)` produces a 0–100 master score as a weighted sum of
components, each normalized to 0–100 (weights from `settings.score_weights`,
renormalized over the components actually present):

| Component | Phase | Meaning |
|---|---|---|
| `sentiment` | 1 | conviction-weighted directional strength |
| `llm_quality` | 1 | mean post-quality rating from the LLM |
| `credibility` | 1 | mean author credibility |
| `engagement` | 1 | log-scaled upvotes + comments |
| `mention_velocity` | 1→2 | recency count, upgraded to cross-run acceleration |
| `technical` | 3 | stance-aware chart confirmation (RSI/MACD/ADX/trend) |
| `fundamental` | 3 | quality/value blend (growth, margins, ROE, valuation) |
| `news` | 4 | corroboration of the thesis by reported news |

Direction (`stance`) is reported separately via a conviction-weighted vote, so a
high score can be a strong **short** as well as a strong long. The persisted
`Opportunity.components` keeps both the weighted contributions and the raw
component values (`_raw`) for full auditability.

## Backend selection

`get_reddit_backend()` / `get_llm_backend()` read `settings.*_backend`. Live
backends import their SDKs lazily and raise `BackendNotAvailable` if the key or
optional dependency is missing — the mock path never needs them installed.

## Persistence & migrations

SQLAlchemy 2.0 (`Mapped[...]`) models, portable across SQLite (default local)
and Postgres (Docker/prod). `init_db()` bootstraps tables for local/mock use;
**Alembic** owns schema in production (`alembic upgrade head`, batch mode for
SQLite).

## Testing

`pytest` runs fully offline against the mock backends with an isolated temp
SQLite DB and per-test schema reset. Coverage spans extraction, filters,
credibility, LLM analysis, classification, scoring, the end-to-end pipeline
(including dedup + spam handling), and the API.

## Roadmap hooks

Empty-but-intentional packages (`services/news`, `market`, `portfolio`,
`backtesting`, `execution`, `alerts`, `ml`) mark where later phases plug in
without disturbing the Phase 1 vertical slice. See `docs/ROADMAP.md`.
