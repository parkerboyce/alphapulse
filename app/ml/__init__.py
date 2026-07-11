"""Machine-learning subsystem: features, models, training, prediction."""

from app.ml.features import (
    FEATURE_COLUMNS,
    build_price_features,
    build_training_frame,
    latest_feature_row,
)
from app.ml.models import NumpyRidgeModel, ReturnModel, get_model
from app.ml.predictor import has_models, predict_returns
from app.ml.trainer import DEFAULT_UNIVERSE, HorizonReport, train

__all__ = [
    "DEFAULT_UNIVERSE",
    "FEATURE_COLUMNS",
    "HorizonReport",
    "NumpyRidgeModel",
    "ReturnModel",
    "build_price_features",
    "build_training_frame",
    "get_model",
    "has_models",
    "latest_feature_row",
    "predict_returns",
    "train",
]
