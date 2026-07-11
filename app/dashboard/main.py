"""AlphaPulse Streamlit dashboard.

Pages: Overview · Top Opportunities · Reddit Trends · Emerging Themes ·
Mention Velocity · Runs. Reads via the shared query layer. Run with:

    alphapulse dashboard          # or: streamlit run app/dashboard/main.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.config import settings
from app.database import init_db, session_scope
from app.models import Mention, RedditPost, Ticker
from app.pipelines import run_pipeline
from app.services import queries

st.set_page_config(page_title="AlphaPulse", page_icon="📈", layout="wide")

STANCE_COLOR = {"bullish": "#16c784", "bearish": "#ea3943", "neutral": "#8a8f98"}


def _rating(score: float | None) -> str:
    """Map a 0-100 score to a letter-ish label for a metric widget."""
    if score is None:
        return "—"
    if score >= 75:
        return f"Strong ({score:.0f})"
    if score >= 55:
        return f"Good ({score:.0f})"
    if score >= 40:
        return f"Neutral ({score:.0f})"
    return f"Weak ({score:.0f})"


def _px(value: float | None) -> str:
    return f"${value:,.2f}" if value else "—"


def _ensure_db() -> None:
    init_db()


def sidebar() -> str:
    st.sidebar.title("📈 AlphaPulse")
    st.sidebar.caption("Alternative-data investment research")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Overview",
            "Top Opportunities",
            "Market Heatmap",
            "Reddit Trends",
            "Emerging Themes",
            "Mention Velocity",
            "News",
            "ML Metrics",
            "Backtests",
            "Portfolio",
            "Runs",
        ],
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Backends**  \nreddit: `{settings.reddit_backend}`  \n" f"llm: `{settings.llm_backend}`"
    )
    if st.sidebar.button("▶ Run pipeline now", use_container_width=True):
        with st.spinner("Running pipeline..."), session_scope() as session:
            result = run_pipeline(session)
        st.sidebar.success(f"Run #{result.run_id}: {result.opportunities_created} opportunities")
    if st.sidebar.button("🧠 Train ML models", use_container_width=True):
        from app.ml import train

        with st.spinner("Training return models..."), session_scope() as session:
            reports = train(session)
        st.sidebar.success(
            "Trained: " + ", ".join(f"{r.horizon}d {r.direction_accuracy:.0%}" for r in reports)
        )
    return page


def page_overview() -> None:
    st.header("Overview")
    with session_scope() as session:
        s = queries.stats(session)
        run = queries.latest_run(session)
        themes = queries.theme_counts(session)

    cols = st.columns(5)
    for col, (label, key) in zip(
        cols,
        [
            ("Posts", "posts"),
            ("Analyses", "analyses"),
            ("Tickers", "tickers"),
            ("Opportunities", "opportunities"),
            ("Runs", "runs"),
        ],
        strict=True,
    ):
        col.metric(label, s[key])

    if run is None:
        st.info("No pipeline runs yet — click **Run pipeline now** in the sidebar.")
        return

    st.subheader("Latest run")
    st.write(
        f"Run **#{run.id}** · status `{run.status}` · "
        f"{run.posts_collected} collected → {run.posts_kept} kept → "
        f"{run.opportunities_created} opportunities"
    )
    mcols = st.columns(4)
    mcols[0].metric("Duplicate clusters", run.duplicate_clusters)
    mcols[1].metric("Themes detected", run.themes_detected)
    mcols[2].metric("Emerging themes", run.emerging_themes)
    mcols[3].metric("News articles", run.news_articles)

    if themes:
        st.subheader("Themes in play")
        tdf = pd.DataFrame({"theme": list(themes), "count": list(themes.values())})
        st.plotly_chart(
            px.bar(tdf, x="count", y="theme", orientation="h").update_layout(
                yaxis={"categoryorder": "total ascending"}, height=320
            ),
            use_container_width=True,
        )


def _opportunity_card(opp: dict) -> None:
    color = STANCE_COLOR.get(opp["stance"], "#8a8f98")
    with st.container(border=True):
        top = st.columns([1, 3, 1])
        top[0].markdown(f"### {opp['ticker']}")
        top[1].markdown(
            f"**{opp['summary']}**  \n"
            f":gray[{opp['asset_type']} · {opp['num_mentions']} mentions]"
        )
        top[2].markdown(
            f"<div style='text-align:right'>"
            f"<span style='font-size:2rem;font-weight:700'>{opp['score']:.0f}</span>"
            f"<br><span style='color:{color};font-weight:600'>{opp['stance'].upper()}</span>"
            f"<br><span style='color:#888'>conf {opp['confidence']:.0%}</span></div>",
            unsafe_allow_html=True,
        )
        # Ratings + trade plan
        r = st.columns(5)
        r[0].metric("Technical", _rating(opp.get("technical_score")))
        r[1].metric("Fundamental", _rating(opp.get("fundamental_score")))
        r[2].metric("Entry", _px(opp.get("entry")))
        r[3].metric("Stop", _px(opp.get("stop_loss")))
        r[4].metric("Target", _px(opp.get("target_price")))
        mkt = opp.get("market") or {}
        if opp.get("sector") or mkt:
            st.caption(
                f"Sector: {opp.get('sector') or '—'} · "
                f"RSI {mkt.get('rsi_14', float('nan')):.0f} · "
                f"P/E {mkt.get('pe', float('nan')):.0f} · "
                f"RevGrowth {(mkt.get('revenue_growth') or 0) * 100:.0f}% · "
                f"R:R {mkt.get('rr_ratio', 0)}"
            )

        comp = opp["raw_components"]
        if comp:
            cdf = pd.DataFrame({"component": list(comp), "value": list(comp.values())})
            st.plotly_chart(
                px.bar(cdf, x="component", y="value", range_y=[0, 100]).update_layout(
                    height=200, margin={"t": 10, "b": 10}
                ),
                use_container_width=True,
                key=f"comp_{opp['id']}",
            )
        c1, c2 = st.columns(2)
        c1.markdown("**Catalysts**")
        for cat in opp["catalysts"] or ["—"]:
            c1.markdown(f"- {cat}")
        c2.markdown("**Risks**")
        for r in opp["risks"] or ["—"]:
            c2.markdown(f"- {r}")
        if opp["themes"]:
            st.caption("Themes: " + " · ".join(opp["themes"]))

        # News corroboration
        n = opp.get("news_count", 0)
        if n:
            badge = "✅ corroborated" if opp.get("news_corroborates") else "⚠️ mixed / unconfirmed"
            shared = opp.get("shared_catalysts") or []
            st.markdown(
                f"**News** ({n} articles) — {badge}"
                + (f" · shared: {', '.join(shared)}" if shared else "")
            )
            for art in (opp.get("supporting_news") or [])[:3]:
                mark = {"bullish": "🟢", "bearish": "🔴"}.get(art.get("lean"), "⚪")
                title = art.get("title", "")
                url = art.get("url") or "#"
                st.markdown(f"{mark} [{title}]({url}) — :gray[{art.get('source', '')}]")

        # ML return forecast
        ml = opp.get("ml_prediction") or {}
        if ml:
            items = sorted(ml.items(), key=lambda kv: int(kv[0]))
            cols = st.columns(len(items))
            for col, (h, val) in zip(cols, items, strict=True):
                col.metric(f"ML {h}d", f"{val * 100:+.1f}%")


def page_opportunities() -> None:
    st.header("Top Opportunities")
    from app.api.routes.opportunities import _serialize

    with session_scope() as session:
        opps = queries.top_opportunities(session, limit=50)
        data = [_serialize(o).model_dump() for o in opps]

    if not data:
        st.info("No opportunities yet — run the pipeline from the sidebar.")
        return

    min_score = st.slider("Minimum score", 0, 100, 0)
    for opp in data:
        if opp["score"] >= min_score:
            _opportunity_card(opp)


def page_market_heatmap() -> None:
    st.header("Market Heatmap")
    st.caption("Technical vs fundamental ratings for the latest run's opportunities.")
    from app.api.routes.opportunities import _serialize

    with session_scope() as session:
        opps = queries.top_opportunities(session, limit=100)
        rows = [
            {
                "ticker": o.ticker.symbol,
                "sector": d["sector"] or "Unknown",
                "score": d["score"],
                "technical": d["technical_score"] or 0,
                "fundamental": d["fundamental_score"] or 0,
                "stance": d["stance"],
                "rsi": (d["market"] or {}).get("rsi_14"),
                "pe": (d["market"] or {}).get("pe"),
            }
            for o in opps
            for d in [_serialize(o).model_dump()]
        ]
    if not rows:
        st.info("No opportunities yet — run the pipeline.")
        return

    df = pd.DataFrame(rows)
    st.plotly_chart(
        px.scatter(
            df,
            x="technical",
            y="fundamental",
            size="score",
            color="stance",
            hover_name="ticker",
            text="ticker",
            color_discrete_map=STANCE_COLOR,
            range_x=[0, 100],
            range_y=[0, 100],
        )
        .update_traces(textposition="top center")
        .update_layout(height=460),
        use_container_width=True,
    )
    st.plotly_chart(
        px.treemap(
            df,
            path=["sector", "ticker"],
            values="score",
            color="technical",
            color_continuous_scale="RdYlGn",
            range_color=[0, 100],
        ).update_layout(height=420),
        use_container_width=True,
    )
    st.dataframe(df, use_container_width=True, hide_index=True)


def page_reddit_trends() -> None:
    st.header("Reddit Trends")
    from sqlalchemy import func, select

    with session_scope() as session:
        mention_rows = session.execute(
            select(Ticker.symbol, func.count(Mention.id))
            .join(Mention, Mention.ticker_id == Ticker.id)
            .group_by(Ticker.symbol)
            .order_by(func.count(Mention.id).desc())
            .limit(20)
        ).all()
        ct_rows = session.execute(
            select(RedditPost.content_type, func.count(RedditPost.id)).group_by(
                RedditPost.content_type
            )
        ).all()

    if not mention_rows:
        st.info("No mentions yet — run the pipeline.")
        return

    c1, c2 = st.columns(2)
    mdf = pd.DataFrame(mention_rows, columns=["ticker", "mentions"])
    c1.subheader("Most-mentioned tickers")
    c1.plotly_chart(
        px.bar(mdf, x="mentions", y="ticker", orientation="h").update_layout(
            yaxis={"categoryorder": "total ascending"}, height=500
        ),
        use_container_width=True,
    )
    cdf = pd.DataFrame(ct_rows, columns=["content_type", "count"])
    c2.subheader("Content types")
    c2.plotly_chart(px.pie(cdf, names="content_type", values="count"), use_container_width=True)


def page_themes() -> None:
    st.header("Emerging Themes")
    st.caption("Discussion clusters (embedding-based) with run-over-run growth.")
    with session_scope() as session:
        snaps = queries.themes(session)
        rows = [
            {
                "theme": t.label,
                "size": t.size,
                "prev": t.prev_size,
                "velocity": t.velocity,
                "emerging": t.is_emerging,
                "sentiment": t.avg_sentiment,
                "tickers": ", ".join(t.tickers or []),
                "top_terms": ", ".join((t.top_terms or [])[:5]),
            }
            for t in snaps
        ]
    if not rows:
        st.info("No themes yet — run the pipeline.")
        return

    df = pd.DataFrame(rows)
    emerging = df[df["emerging"]]
    if not emerging.empty:
        st.subheader("🔥 Emerging")
        for _, r in emerging.iterrows():
            st.markdown(
                f"**{r['theme']}** · size {r['size']} (was {r['prev']}, "
                f"{r['velocity']}x) · tickers: {r['tickers'] or '—'}  \n"
                f":gray[{r['top_terms']}]"
            )

    st.subheader("All themes (this run)")
    st.plotly_chart(
        px.bar(
            df,
            x="theme",
            y="size",
            color="emerging",
            color_discrete_map={True: "#16c784", False: "#5b6673"},
        ).update_layout(height=420),
        use_container_width=True,
    )
    st.dataframe(df.drop(columns=["top_terms"]), use_container_width=True, hide_index=True)


def page_velocity() -> None:
    st.header("Mention Velocity")
    st.caption("Run-over-run acceleration in ticker mentions (alternative-data momentum).")
    with session_scope() as session:
        stats = queries.top_velocity(session, limit=25)
        rows = [
            {
                "ticker": s.ticker.symbol,
                "mentions": s.mentions,
                "prev": s.prev_mentions,
                "delta": s.delta,
                "velocity_x": s.velocity,
                "velocity_score": s.velocity_score,
                "unique_authors": s.unique_authors,
                "avg_sentiment": s.avg_sentiment,
            }
            for s in stats
        ]
    if not rows:
        st.info("No velocity data yet — run the pipeline at least once.")
        return
    df = pd.DataFrame(rows)
    st.plotly_chart(
        px.bar(
            df, x="ticker", y="velocity_score", color="delta", color_continuous_scale="RdYlGn"
        ).update_layout(height=380),
        use_container_width=True,
    )

    symbols = df["ticker"].tolist()
    chosen = st.selectbox("Ticker history", symbols)
    with session_scope() as session:
        hist = queries.ticker_history(session, chosen)
        hrows = [{"run_id": h.run_id, "mentions": h.mentions} for h in hist]
    if len(hrows) > 1:
        st.plotly_chart(
            px.line(pd.DataFrame(hrows), x="run_id", y="mentions", markers=True).update_layout(
                height=300, title=f"{chosen} mentions over runs"
            ),
            use_container_width=True,
        )
    else:
        st.caption("Need ≥2 runs to chart a trend.")
    st.dataframe(df, use_container_width=True, hide_index=True)


def page_news() -> None:
    st.header("News")
    st.caption("Financial news collected this run, matched to tickers and leaned.")
    with session_scope() as session:
        arts = queries.news(session, limit=200)
        rows = [
            {
                "published": a.published_at,
                "lean": a.lean,
                "ticker": ", ".join(a.tickers or []),
                "source": a.source,
                "title": a.title,
                "url": a.url,
            }
            for a in arts
        ]
    if not rows:
        st.info("No news yet — run the pipeline.")
        return
    df = pd.DataFrame(rows)
    counts = df["lean"].value_counts().reset_index()
    counts.columns = ["lean", "count"]
    st.plotly_chart(
        px.pie(
            counts, names="lean", values="count", color="lean", color_discrete_map=STANCE_COLOR
        ).update_layout(height=280),
        use_container_width=True,
    )
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={"url": st.column_config.LinkColumn("url")},
    )


def page_ml_metrics() -> None:
    st.header("ML Metrics")
    st.caption("Return-prediction models: direction accuracy + feature importance.")
    from sqlalchemy import desc, select

    from app.models import MLTrainingRun

    with session_scope() as session:
        rows = session.scalars(select(MLTrainingRun).order_by(desc(MLTrainingRun.id))).all()
        seen: set[int] = set()
        latest = []
        for r in rows:
            if r.horizon in seen:
                continue
            seen.add(r.horizon)
            latest.append(
                {
                    "horizon": r.horizon,
                    "model": r.model_name,
                    "direction_accuracy": r.direction_accuracy,
                    "n_samples": r.n_samples,
                    "importance": dict(r.feature_importance or {}),
                    "metrics": dict(r.metrics or {}),
                }
            )
    if not latest:
        st.info("No models trained yet — click **🧠 Train ML models** in the sidebar.")
        return

    latest.sort(key=lambda d: d["horizon"])
    acc = pd.DataFrame(
        [
            {"horizon": f"{d['horizon']}d", "direction_accuracy": d["direction_accuracy"]}
            for d in latest
        ]
    )
    st.subheader("Direction accuracy by horizon")
    st.plotly_chart(
        px.bar(acc, x="horizon", y="direction_accuracy", range_y=[0, 1])
        .add_hline(y=0.5, line_dash="dash", line_color="#888")
        .update_layout(height=320),
        use_container_width=True,
    )

    st.subheader("Feature importance")
    horizon_labels = [f"{d['horizon']}d" for d in latest]
    chosen = st.selectbox("Horizon", horizon_labels)
    sel = latest[horizon_labels.index(chosen)]
    imp = sel["importance"]
    if imp:
        idf = pd.DataFrame({"feature": list(imp), "importance": list(imp.values())})
        st.plotly_chart(
            px.bar(idf, x="importance", y="feature", orientation="h").update_layout(
                yaxis={"categoryorder": "total ascending"}, height=380
            ),
            use_container_width=True,
        )
    st.json(sel["metrics"])


def page_backtests() -> None:
    st.header("Backtests")
    st.caption("Vectorized top-N portfolio simulation vs SPY (mock price history).")
    from app.services.backtesting import BacktestConfig, persist_backtest, run_backtest

    c = st.columns(4)
    top_n = c[0].number_input("Top N", 1, 50, 10)
    direction = c[1].selectbox("Direction", ["long_only", "long_short"])
    signal = c[2].selectbox("Signal", ["momentum", "ml"])
    holding = c[3].number_input("Holding days", 1, 120, 10)

    if st.button("▶ Run backtest", use_container_width=True):
        cfg = BacktestConfig(
            top_n=int(top_n), direction=direction, signal=signal, holding_days=int(holding)
        )
        with st.spinner("Backtesting..."), session_scope() as session:
            result = run_backtest(cfg, session=session)
            persist_backtest(session, result)
        m = result.metrics
        cols = st.columns(6)
        cols[0].metric("Sharpe", m["sharpe"])
        cols[1].metric("CAGR", f"{m['cagr']:.1%}")
        cols[2].metric("Max DD", f"{m['max_drawdown']:.1%}")
        cols[3].metric("Win rate", f"{m['win_rate']:.1%}")
        cols[4].metric("Alpha", f"{m['alpha']:.1%}")
        cols[5].metric("Beta", m["beta"])

        curve = pd.DataFrame([p.model_dump() for p in result.equity_curve])
        long_df = curve.melt("day", ["equity", "benchmark"], "series", "value")
        st.plotly_chart(
            px.line(long_df, x="day", y="value", color="series").update_layout(height=380),
            use_container_width=True,
        )
        st.json(m)


def page_portfolio() -> None:
    st.header("Portfolio — Paper Account")
    from app.services.portfolio import get_or_create_account, mark_to_market, rebalance

    cols = st.columns(2)
    if cols[0].button("🔄 Rebalance into top opportunities", use_container_width=True):
        with st.spinner("Rebalancing..."), session_scope() as session:
            acct = get_or_create_account(session)
            summary = rebalance(session, acct)
        st.success(f"Rebalanced: {summary}")
    if cols[1].button("📈 Mark to market", use_container_width=True):
        with session_scope() as session:
            acct = get_or_create_account(session)
            mark_to_market(session, acct)
        st.success("Equity snapshot recorded.")

    from app.api.routes.paper import _state

    with session_scope() as session:
        acct = get_or_create_account(session)
        state = _state(session, acct).model_dump()

    m = st.columns(4)
    m[0].metric("Equity", f"${state['equity']:,.0f}")
    m[1].metric("Cash", f"${state['cash']:,.0f}")
    m[2].metric("Total return", f"{state['total_return']:.1%}")
    m[3].metric("Positions", len(state["positions"]))

    if state["equity_curve"]:
        ec = pd.DataFrame(state["equity_curve"])
        st.plotly_chart(
            px.line(ec.reset_index(), x="index", y="equity", markers=True).update_layout(
                height=320, title="Equity curve"
            ),
            use_container_width=True,
        )
    if state["positions"]:
        st.subheader("Positions")
        st.dataframe(pd.DataFrame(state["positions"]), use_container_width=True, hide_index=True)
    if state["recent_trades"]:
        st.subheader("Trade Log")
        st.dataframe(
            pd.DataFrame(state["recent_trades"]), use_container_width=True, hide_index=True
        )


def page_runs() -> None:
    st.header("Pipeline Runs")
    with session_scope() as session:
        runs = queries.run_history(session, limit=50)
        rows = [
            {
                "id": r.id,
                "status": r.status,
                "started": r.started_at,
                "collected": r.posts_collected,
                "kept": r.posts_kept,
                "dup_clusters": r.duplicate_clusters,
                "tickers": r.tickers_found,
                "analyses": r.analyses_created,
                "opportunities": r.opportunities_created,
                "themes": r.themes_detected,
                "emerging": r.emerging_themes,
                "news": r.news_articles,
            }
            for r in runs
        ]
    if not rows:
        st.info("No runs yet.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


PAGES = {
    "Overview": page_overview,
    "Top Opportunities": page_opportunities,
    "Market Heatmap": page_market_heatmap,
    "Reddit Trends": page_reddit_trends,
    "Emerging Themes": page_themes,
    "Mention Velocity": page_velocity,
    "News": page_news,
    "ML Metrics": page_ml_metrics,
    "Backtests": page_backtests,
    "Portfolio": page_portfolio,
    "Runs": page_runs,
}


def main() -> None:
    _ensure_db()
    page = sidebar()
    PAGES[page]()


main()
