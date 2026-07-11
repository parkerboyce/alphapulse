"""Return-prediction models.

The **numpy ridge** model is the dependency-free default and the *serving* model
(fully JSON-serializable, so it round-trips through the DB and predicts in any
process). Heavier families (scikit-learn, XGBoost, LightGBM) are optional and
used for metric/feature-importance comparison — imported lazily so the default
path needs none of them.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from app.core.exceptions import BackendNotAvailable


class ReturnModel(Protocol):
    is_classifier: bool

    def fit(self, x: np.ndarray, y: np.ndarray) -> None: ...
    def predict(self, x: np.ndarray) -> np.ndarray: ...
    def importance(self) -> np.ndarray: ...


class NumpyRidgeModel:
    """Closed-form ridge regression on standardized features (no dependencies)."""

    is_classifier = False

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.coef: np.ndarray | None = None
        self.intercept: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0) + 1e-9
        xs = (x - self.mean) / self.std
        xb = np.hstack([np.ones((xs.shape[0], 1)), xs])
        reg = self.alpha * np.eye(xb.shape[1])
        reg[0, 0] = 0.0  # don't penalize the intercept
        w = np.linalg.solve(xb.T @ xb + reg, xb.T @ y)
        self.intercept = float(w[0])
        self.coef = w[1:]

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.coef is not None and self.mean is not None and self.std is not None
        xs = (x - self.mean) / self.std
        return xs @ self.coef + self.intercept

    def importance(self) -> np.ndarray:
        assert self.coef is not None
        a = np.abs(self.coef)
        total = a.sum()
        return a / total if total > 0 else a

    def to_dict(self) -> dict:
        assert self.coef is not None and self.mean is not None and self.std is not None
        return {
            "type": "ridge",
            "alpha": self.alpha,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, d: dict) -> NumpyRidgeModel:
        m = cls(alpha=d.get("alpha", 1.0))
        m.mean = np.array(d["mean"], dtype=float)
        m.std = np.array(d["std"], dtype=float)
        m.coef = np.array(d["coef"], dtype=float)
        m.intercept = float(d["intercept"])
        return m


class _SklearnModel:
    """Adapter over an optional scikit-learn / XGBoost / LightGBM estimator."""

    def __init__(self, estimator: object, is_classifier: bool) -> None:
        self._est = estimator
        self.is_classifier = is_classifier

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        target = (y > 0).astype(int) if self.is_classifier else y
        self._est.fit(x, target)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.is_classifier and hasattr(self._est, "predict_proba"):
            return self._est.predict_proba(x)[:, 1]
        return np.asarray(self._est.predict(x), dtype=float)

    def importance(self) -> np.ndarray:
        if hasattr(self._est, "feature_importances_"):
            imp = np.asarray(self._est.feature_importances_, dtype=float)
        elif hasattr(self._est, "coef_"):
            imp = np.abs(np.asarray(self._est.coef_, dtype=float).ravel())
        else:
            return np.array([])
        total = imp.sum()
        return imp / total if total > 0 else imp


def _build_sklearn(name: str) -> _SklearnModel:
    try:
        from sklearn.ensemble import (
            GradientBoostingRegressor,
            RandomForestRegressor,
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPRegressor
    except ImportError as exc:  # pragma: no cover - optional extra
        raise BackendNotAvailable(
            f"Model '{name}' needs scikit-learn. Install: pip install 'alphapulse[ml]'"
        ) from exc

    if name == "random_forest":
        return _SklearnModel(RandomForestRegressor(n_estimators=200, random_state=0), False)
    if name == "gradient_boosting":
        return _SklearnModel(GradientBoostingRegressor(random_state=0), False)
    if name == "neural_net":
        return _SklearnModel(MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=500), False)
    if name == "logistic":
        return _SklearnModel(LogisticRegression(max_iter=1000), True)
    raise BackendNotAvailable(f"Unknown sklearn model '{name}'")


def _build_boosted(name: str) -> _SklearnModel:  # pragma: no cover - optional extra
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise BackendNotAvailable(
                "xgboost not installed. Install: pip install 'alphapulse[ml]'"
            ) from exc
        return _SklearnModel(XGBRegressor(n_estimators=200, max_depth=4, verbosity=0), False)
    from lightgbm import LGBMRegressor

    return _SklearnModel(LGBMRegressor(n_estimators=200, verbose=-1), False)


def get_model(name: str, alpha: float = 1.0) -> ReturnModel:
    """Factory. ``ridge`` is dependency-free; others need the ``ml`` extra."""
    if name == "ridge":
        return NumpyRidgeModel(alpha=alpha)
    if name in {"random_forest", "gradient_boosting", "neural_net", "logistic"}:
        return _build_sklearn(name)
    if name in {"xgboost", "lightgbm"}:
        return _build_boosted(name)
    raise BackendNotAvailable(f"Unknown model '{name}'")
