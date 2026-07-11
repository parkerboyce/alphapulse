"""Persisted ML training runs (Phase 5).

One row per (model, horizon) training. Stores evaluation metrics + feature
importance for the dashboard, and a JSON ``serving_blob`` (the numpy ridge model)
so predictions work in any process without a model file on disk.
"""

from __future__ import annotations

from sqlalchemy import JSON, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, TimestampMixin


class MLTrainingRun(Base, TimestampMixin):
    __tablename__ = "ml_training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(32), index=True)
    horizon: Mapped[int] = mapped_column(Integer, index=True)  # forward-return days
    n_samples: Mapped[int] = mapped_column(Integer, default=0)
    n_features: Mapped[int] = mapped_column(Integer, default=0)
    direction_accuracy: Mapped[float] = mapped_column(Float, default=0.0)  # headline metric

    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    feature_importance: Mapped[dict] = mapped_column(JSON, default=dict)
    symbols: Mapped[list] = mapped_column(JSON, default=list)
    serving_blob: Mapped[dict] = mapped_column(JSON, default=dict)  # numpy ridge params
