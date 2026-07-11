"""Return-prediction models (default numpy ridge)."""

from __future__ import annotations

import numpy as np
from app.ml.models import NumpyRidgeModel, get_model


def _linear_data(n: int = 400):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 3))
    y = 2.0 * x[:, 0] - 1.0 * x[:, 1] + 0.1 * rng.normal(size=n)
    return x, y


def test_ridge_learns_linear_signal():
    x, y = _linear_data()
    m = NumpyRidgeModel(alpha=1.0)
    m.fit(x, y)
    preds = m.predict(x)
    # Predictions strongly correlate with the target.
    corr = np.corrcoef(preds, y)[0, 1]
    assert corr > 0.9
    # Direction accuracy well above chance.
    assert np.mean(np.sign(preds) == np.sign(y)) > 0.8


def test_ridge_importance_ranks_dominant_feature():
    x, y = _linear_data()
    m = NumpyRidgeModel()
    m.fit(x, y)
    imp = m.importance()
    assert imp.shape == (3,)
    assert abs(imp.sum() - 1.0) < 1e-6
    assert imp[0] == imp.max()  # x0 has the largest coefficient


def test_ridge_serialization_roundtrip():
    x, y = _linear_data()
    m = NumpyRidgeModel(alpha=0.5)
    m.fit(x, y)
    restored = NumpyRidgeModel.from_dict(m.to_dict())
    assert np.allclose(m.predict(x), restored.predict(x))


def test_factory_default_is_dependency_free():
    assert isinstance(get_model("ridge"), NumpyRidgeModel)
