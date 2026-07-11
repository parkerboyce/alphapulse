"""ML training + prediction end-to-end (mock market data)."""

from __future__ import annotations

from app.ml import has_models, predict_returns, train
from app.models import MLTrainingRun
from sqlalchemy import func, select

_SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMD", "TSLA", "GOOGL"]


def test_train_persists_runs_and_metrics(session):
    reports = train(session, model_name="ridge", horizons=[5, 20], symbols=_SYMBOLS)
    session.flush()

    assert len(reports) == 2
    for r in reports:
        assert r.n_samples > 100
        assert 0.0 <= r.direction_accuracy <= 1.0
        assert set(r.feature_importance)  # non-empty importance

    rows = session.scalar(select(func.count()).select_from(MLTrainingRun))
    assert rows == 2
    run = session.scalars(select(MLTrainingRun)).first()
    assert run.serving_blob  # numpy model persisted for serving


def test_predict_before_training_is_empty(session):
    assert has_models(session) is False
    assert predict_returns(session, "NVDA") == {}


def test_predict_after_training_returns_finite(session):
    train(session, model_name="ridge", horizons=[5, 20], symbols=_SYMBOLS)
    session.flush()
    assert has_models(session) is True

    preds = predict_returns(session, "NVDA")
    assert set(preds) == {"5", "20"}
    for v in preds.values():
        assert isinstance(v, float)
        assert -1.0 < v < 1.0
