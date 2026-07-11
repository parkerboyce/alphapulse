"""API smoke tests via FastAPI TestClient."""

from __future__ import annotations

import pytest
from app.api.app import create_app
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["db_ok"] is True
    assert body["backends"]["reddit"] == "mock"


def test_root(client):
    assert client.get("/").json()["name"] == "AlphaPulse"


def test_trigger_run_then_list_opportunities(client):
    trig = client.post("/runs/trigger", params={"limit": 20})
    assert trig.status_code == 200
    run = trig.json()
    assert run["posts_collected"] > 0

    runs = client.get("/runs").json()
    assert len(runs) >= 1

    opps = client.get("/opportunities", params={"limit": 10}).json()
    assert isinstance(opps, list)
    for opp in opps:
        assert 0.0 <= opp["score"] <= 100.0
        assert opp["ticker"]
        assert set(opp["raw_components"]) <= {
            "sentiment",
            "llm_quality",
            "credibility",
            "engagement",
            "mention_velocity",
            "technical",
            "fundamental",
            "news",
        }
        # Phase 3: opportunities carry market context + a trade plan.
        assert opp["technical_score"] is not None
        assert opp["fundamental_score"] is not None
        assert opp["entry"] and opp["stop_loss"] and opp["target_price"]
        # Phase 4: news corroboration fields present.
        assert "news_score" in opp and "news_corroborates" in opp


def test_market_endpoint(client):
    ctx = client.get("/market/NVDA").json()
    assert ctx["symbol"] == "NVDA"
    assert 0 <= ctx["technical_score"] <= 100
    assert ctx["technicals"]["price"] > 0
    assert ctx["levels"]["entry"] > 0
    # Direction flows through to the levels.
    short = client.get("/market/NVDA", params={"stance": "bearish"}).json()
    assert short["levels"]["stop_loss"] > short["levels"]["entry"]


def test_run_out_has_phase2_counters(client):
    client.post("/runs/trigger", params={"limit": 20})
    run = client.get("/runs").json()[0]
    for key in ("duplicate_clusters", "themes_detected", "emerging_themes", "news_articles"):
        assert key in run


def test_news_endpoint(client):
    trig = client.post("/runs/trigger", params={"limit": 25}).json()
    assert trig["news_articles"] > 0

    articles = client.get("/news", params={"limit": 20}).json()
    assert isinstance(articles, list) and len(articles) >= 1
    assert {"source", "title", "lean", "tickers"} <= set(articles[0])

    # Symbol filter narrows results to that ticker.
    filtered = client.get("/news", params={"symbol": "NVDA"}).json()
    assert all("NVDA" in a["tickers"] for a in filtered)


def test_themes_and_velocity_endpoints(client):
    client.post("/runs/trigger", params={"limit": 30})

    themes = client.get("/themes").json()
    assert isinstance(themes, list) and len(themes) >= 1
    t = themes[0]
    assert {"label", "size", "velocity", "is_emerging", "top_terms"} <= set(t)

    vel = client.get("/tickers/velocity", params={"limit": 10}).json()
    assert isinstance(vel, list) and len(vel) >= 1
    assert "velocity_score" in vel[0]

    hist = client.get(f"/tickers/{vel[0]['symbol']}/history").json()
    assert isinstance(hist, list) and len(hist) >= 1


def test_async_trigger_runs_eager(client):
    resp = client.post("/runs/trigger", params={"limit": 15, "async_mode": True})
    assert resp.status_code == 200
    assert resp.json()["posts_collected"] > 0


def test_ml_train_metrics_and_predict(client):
    trained = client.post("/ml/train", params={"model": "ridge", "horizons": "5,20"}).json()
    assert trained["n_samples"] > 100
    assert trained["horizons"] == [5, 20]

    metrics = client.get("/ml/metrics").json()
    assert len(metrics) == 2
    assert all(0.0 <= m["direction_accuracy"] <= 1.0 for m in metrics)
    assert metrics[0]["feature_importance"]

    preds = client.get("/ml/predict/NVDA").json()
    assert set(preds) == {"5", "20"}


def test_ml_predictions_attach_to_opportunities(client):
    client.post("/ml/train", params={"model": "ridge", "horizons": "5,20"})
    client.post("/runs/trigger", params={"limit": 25})
    opps = client.get("/opportunities", params={"limit": 5}).json()
    assert opps
    assert any(o["ml_prediction"] for o in opps)


def test_backtest_endpoint(client):
    res = client.post(
        "/backtest", params={"top_n": 5, "direction": "long_only", "holding_days": 10}
    ).json()
    assert "sharpe" in res["metrics"]
    assert len(res["equity_curve"]) > 10
    assert res["n_trades"] > 0

    history = client.get("/backtest").json()
    assert len(history) >= 1
    detail = client.get(f"/backtest/{history[0]['id']}").json()
    assert detail["equity_curve"]


def test_paper_rebalance_flow(client):
    client.post("/runs/trigger", params={"limit": 25})
    state = client.post("/paper/rebalance", params={"top_n": 5}).json()
    assert state["positions"]
    assert state["equity"] > 0
    assert state["cash"] < state["starting_cash"]

    # State endpoint reflects the open positions.
    again = client.get("/paper").json()
    assert len(again["positions"]) == len(state["positions"])
    assert again["recent_trades"]
