"""Serve return predictions from the latest persisted models."""

from __future__ import annotations

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core import get_logger
from app.ml.features import latest_feature_row
from app.ml.models import NumpyRidgeModel
from app.models import MLTrainingRun
from app.services.market import get_market_backend
from app.services.market.schemas import OHLCVBar

log = get_logger(__name__)


def _latest_models(session: Session) -> dict[int, NumpyRidgeModel]:
    """Latest servable model per horizon (numpy ridge blobs)."""
    rows = session.scalars(select(MLTrainingRun).order_by(desc(MLTrainingRun.id))).all()
    models: dict[int, NumpyRidgeModel] = {}
    for row in rows:
        if row.horizon in models or not row.serving_blob:
            continue
        models[row.horizon] = NumpyRidgeModel.from_dict(row.serving_blob)
    return models


def load_models(session: Session) -> dict[int, NumpyRidgeModel]:
    """Public accessor: latest servable model per horizon."""
    return _latest_models(session)


def has_models(session: Session) -> bool:
    return session.scalar(select(MLTrainingRun.id).limit(1)) is not None


def predict_returns(
    session: Session, symbol: str, bars: list[OHLCVBar] | None = None
) -> dict[str, float]:
    """Predicted forward return per horizon, e.g. ``{"5": 0.021, "20": 0.043}``.

    Returns ``{}`` when no models are trained or features can't be built.
    """
    models = _latest_models(session)
    if not models:
        return {}
    if bars is None:
        from app.config import settings

        bars = get_market_backend().get_history(symbol, settings.market_history_days)
    row = latest_feature_row(bars)
    if row is None:
        return {}

    x = row.reshape(1, -1)
    return {str(h): round(float(model.predict(x)[0]), 4) for h, model in sorted(models.items())}
