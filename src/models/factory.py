"""Pembuat model. Setiap model = Pipeline(preprocessing + estimator).

Jika log_target=True, model dibungkus TransformedTargetRegressor sehingga dilatih pada
log1p(harga) dan prediksinya otomatis dikembalikan ke Rupiah dengan expm1.
Harga rumah sangat miring ke kanan, jadi transformasi ini biasanya membantu.
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.features.preprocess import build_preprocessor

KINDS = ("dummy", "ridge", "rf", "xgb")


def _estimator(kind, params, random_state):
    if kind == "dummy":
        return DummyRegressor(strategy="median")
    if kind == "ridge":
        return Ridge(random_state=random_state, **params)
    if kind == "rf":
        return RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    if kind == "xgb":
        try:
            from xgboost import XGBRegressor
        except ImportError as err:  # pragma: no cover
            raise ImportError("xgboost belum terpasang: pip install xgboost") from err
        return XGBRegressor(random_state=random_state, n_jobs=-1, **params)
    raise ValueError(f"model tidak dikenal: {kind} (pilihan: {KINDS})")


def build_model(kind, params=None, log_target=True, random_state=42):
    """Bangun model siap fit. `params` diteruskan ke estimator."""
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(random_state)),
            ("model", _estimator(kind, dict(params or {}), random_state)),
        ]
    )
    if not log_target:
        return pipe
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1
    )


def inner_pipeline(model):
    """Ambil Pipeline terlatih, baik model dibungkus log-target atau tidak."""
    return model.regressor_ if hasattr(model, "regressor_") else model
