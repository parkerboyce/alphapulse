"""Train return-prediction models on the market-data universe.

Pools historical features across symbols, trains one model per horizon, evaluates
on a holdout, and persists an :class:`MLTrainingRun` per horizon (metrics +
feature importance + a numpy serving blob for prediction).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.core import get_logger
from app.ml.features import FEATURE_COLUMNS, build_training_frame
from app.ml.models import NumpyRidgeModel, get_model
from app.models import MLTrainingRun
from app.services.market import get_market_backend

log = get_logger(__name__)

# A representative training universe (mock backend has data for any symbol).
DEFAULT_UNIVERSE: list[str] = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "AMD",
    "TSLA",
    "SMCI",
    "AVGO",
    "MU",
    "PLTR",
    "MSTR",
    "COIN",
    "LMT",
    "RTX",
    "JPM",
    "XOM",
    "SPY",
    "QQQ",
]


@dataclass
class HorizonReport:
    horizon: int
    n_samples: int
    direction_accuracy: float
    metrics: dict[str, float]
    feature_importance: dict[str, float]


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2)) or 1e-9
    return {
        "direction_accuracy": float(np.mean(np.sign(y_pred) == np.sign(y_true))),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": 1.0 - ss_res / ss_tot,
    }


def _classification_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    up = (y_true > 0).astype(int)
    pred = (proba > 0.5).astype(int)
    return {
        "direction_accuracy": float(np.mean(pred == up)),
        "accuracy": float(np.mean(pred == up)),
        "positive_rate": float(np.mean(up)),
    }


def _build_dataset(
    symbols: list[str], horizons: list[int], history_days: int
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    backend = get_market_backend()
    feats: list[np.ndarray] = []
    labels: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    for sym in symbols:
        bars = backend.get_history(sym, history_days)
        frame = build_training_frame(bars, horizons)
        if frame.empty:
            continue
        feats.append(frame[FEATURE_COLUMNS].to_numpy(dtype=float))
        for h in horizons:
            labels[h].append(frame[f"fwd_{h}"].to_numpy(dtype=float))
    if not feats:
        return np.empty((0, len(FEATURE_COLUMNS))), {h: np.empty(0) for h in horizons}
    x = np.vstack(feats)
    y = {h: np.concatenate(labels[h]) for h in horizons}
    return x, y


def train(
    session: Session,
    model_name: str | None = None,
    horizons: list[int] | None = None,
    symbols: list[str] | None = None,
    history_days: int | None = None,
) -> list[HorizonReport]:
    """Train + persist one model per horizon; return per-horizon reports."""
    model_name = model_name or settings.ml_model
    horizons = horizons or settings.ml_horizon_list
    symbols = symbols or DEFAULT_UNIVERSE
    history_days = history_days or settings.ml_history_days

    x, y_by_h = _build_dataset(symbols, horizons, history_days)
    if x.shape[0] < 50:
        raise ValueError(f"Insufficient training data ({x.shape[0]} rows).")

    rng = np.random.default_rng(0)
    idx = rng.permutation(x.shape[0])
    split = int(0.8 * len(idx))
    train_idx, test_idx = idx[:split], idx[split:]

    reports: list[HorizonReport] = []
    for h in horizons:
        y = y_by_h[h]
        x_tr, y_tr, x_te, y_te = x[train_idx], y[train_idx], x[test_idx], y[test_idx]

        model = get_model(model_name, alpha=settings.ml_ridge_alpha)
        model.fit(x_tr, y_tr)
        preds = model.predict(x_te)
        metrics = (
            _classification_metrics(y_te, preds)
            if model.is_classifier
            else _regression_metrics(y_te, preds)
        )

        imp = model.importance()
        importance = (
            {c: round(float(w), 4) for c, w in zip(FEATURE_COLUMNS, imp, strict=False)}
            if imp.size
            else {}
        )

        # Serving model: numpy ridge fit on ALL data (works in any process).
        serving = NumpyRidgeModel(alpha=settings.ml_ridge_alpha)
        serving.fit(x, y)

        session.add(
            MLTrainingRun(
                model_name=model_name,
                horizon=h,
                n_samples=int(x.shape[0]),
                n_features=len(FEATURE_COLUMNS),
                direction_accuracy=round(metrics["direction_accuracy"], 4),
                metrics={k: round(v, 4) for k, v in metrics.items()},
                feature_importance=importance,
                symbols=symbols,
                serving_blob=serving.to_dict(),
            )
        )
        reports.append(
            HorizonReport(
                horizon=h,
                n_samples=int(x.shape[0]),
                direction_accuracy=round(metrics["direction_accuracy"], 4),
                metrics={k: round(v, 4) for k, v in metrics.items()},
                feature_importance=importance,
            )
        )

    session.flush()
    log.info("ml.trained", model=model_name, horizons=horizons, rows=int(x.shape[0]))
    return reports
