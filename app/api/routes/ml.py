"""Machine-learning endpoints: train, metrics, predict."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.api.schemas import MLMetricOut, MLTrainResponse
from app.database import get_session
from app.ml import predict_returns, train
from app.models import MLTrainingRun

router = APIRouter(prefix="/ml", tags=["ml"])


@router.post("/train", response_model=MLTrainResponse)
def train_models(
    model: str | None = Query(None, description="ridge|random_forest|xgboost|..."),
    horizons: str | None = Query(None, description="e.g. 1,5,20,60"),
    session: Session = Depends(get_session),
) -> MLTrainResponse:
    hz = [int(h) for h in horizons.split(",")] if horizons else None
    from app.config import settings

    reports = train(session, model_name=model, horizons=hz)
    session.commit()
    return MLTrainResponse(
        model_name=model or settings.ml_model,
        horizons=[r.horizon for r in reports],
        n_samples=reports[0].n_samples if reports else 0,
        reports=[r.__dict__ for r in reports],
    )


@router.get("/metrics", response_model=list[MLMetricOut])
def metrics(session: Session = Depends(get_session)) -> list[MLMetricOut]:
    """Latest training run per horizon."""
    rows = session.scalars(select(MLTrainingRun).order_by(desc(MLTrainingRun.id))).all()
    seen: set[int] = set()
    out: list[MLMetricOut] = []
    for r in rows:
        if r.horizon in seen:
            continue
        seen.add(r.horizon)
        out.append(
            MLMetricOut(
                model_name=r.model_name,
                horizon=r.horizon,
                n_samples=r.n_samples,
                n_features=r.n_features,
                direction_accuracy=r.direction_accuracy,
                metrics=r.metrics or {},
                feature_importance=r.feature_importance or {},
                trained_at=r.created_at,
            )
        )
    return sorted(out, key=lambda m: m.horizon)


@router.get("/predict/{symbol}", response_model=dict[str, float])
def predict(symbol: str, session: Session = Depends(get_session)) -> dict[str, float]:
    """Predicted forward returns per horizon for a symbol (empty if untrained)."""
    return predict_returns(session, symbol.upper())
