"""Test untuk preprocessing, model, metrik, plot, dan aturan promosi (peran B)."""
import numpy as np
import pandas as pd
import pytest

from src.features.preprocess import FEATURES, TARGET, build_preprocessor
from src.models.factory import build_model, inner_pipeline
from src.models.metrics import compute_metrics
from src.models.plots import save_run_plots
from src.models.promotion import passes_registry_gate, should_promote

CITIES = ["Jakarta Barat", "Jakarta Pusat", "Jakarta Selatan", "Jakarta Timur",
          "Jakarta Utara"]


@pytest.fixture(scope="module")
def data():
    """Data sintetis kecil: harga naik dengan luas bangunan dan tergantung kota."""
    rng = np.random.default_rng(0)
    n = 300
    city = rng.choice(CITIES, n)
    land = rng.uniform(40, 500, n)
    build = land * rng.uniform(0.8, 1.6, n)
    base = {c: 1.0 + i * 0.3 for i, c in enumerate(CITIES)}
    price = np.array([base[c] for c in city]) * 1e7 * build * rng.uniform(0.9, 1.1, n)
    df = pd.DataFrame(
        {
            "district": rng.choice([f"D{i}" for i in range(15)], n),
            "city": city,
            "bed_rooms": rng.integers(1, 7, n),
            "bath_rooms": rng.integers(1, 6, n),
            "carport": rng.integers(0, 4, n),
            "land_area": land,
            "building_area": build,
            TARGET: price,
        }
    )
    return df[FEATURES], df[TARGET]


def test_preprocessor_output_shape(data):
    X, y = data
    out = build_preprocessor().fit_transform(X, y)
    # 2 luas + 3 hitungan + 5 kota (one-hot) + 1 district (target encoding)
    assert out.shape == (len(X), 11)
    assert not np.isnan(out).any()


def test_preprocessor_handles_unseen_district(data):
    X, y = data
    prep = build_preprocessor().fit(X, y)
    new = X.iloc[:3].copy()
    new["district"] = "KecamatanBaruYangBelumPernahAda"
    assert not np.isnan(prep.transform(new)).any()


@pytest.mark.parametrize(
    "kind,params,log_target,must_be_positive",
    [
        ("dummy", {}, False, True),
        # Ridge pada harga mentah boleh menghasilkan harga negatif: itulah salah
        # satu alasan memakai log target (dibahas di laporan).
        ("ridge", {"alpha": 1.0}, False, False),
        ("ridge", {"alpha": 1.0}, True, True),
        ("rf", {"n_estimators": 20, "max_depth": 6}, True, True),
    ],
)
def test_model_output_shape_and_positive(
    data, kind, params, log_target, must_be_positive
):
    X, y = data
    model = build_model(kind, params, log_target).fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all()
    if must_be_positive:
        assert (pred > 0).all()


def test_xgb_model_if_installed(data):
    pytest.importorskip("xgboost")
    X, y = data
    model = build_model("xgb", {"n_estimators": 20, "max_depth": 3}).fit(X, y)
    assert (model.predict(X) > 0).all()


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("tidak-ada")


def test_log_target_beats_baseline_on_small_sample(data):
    """Tes perilaku model: RF harus jauh lebih baik dari baseline median."""
    X, y = data
    base = build_model("dummy", log_target=False).fit(X, y)
    rf = build_model("rf", {"n_estimators": 30, "max_depth": 8}).fit(X, y)
    mae_base = compute_metrics(y, base.predict(X))["mae"]
    mae_rf = compute_metrics(y, rf.predict(X))["mae"]
    assert passes_registry_gate(mae_rf, mae_base, 0.85)


def test_compute_metrics_known_values():
    m = compute_metrics([100.0, 200.0], [110.0, 180.0])
    assert m["mae"] == pytest.approx(15.0)
    assert m["mdape"] == pytest.approx(10.0)  # error 10% dan 10%
    assert m["rmse"] == pytest.approx(np.sqrt((100 + 400) / 2))
    assert set(m) == {"mae", "mdape", "rmse", "r2"}


def test_registry_gate():
    assert passes_registry_gate(84, 100)
    assert passes_registry_gate(85, 100)  # tepat di batas masih lolos
    assert not passes_registry_gate(86, 100)


def test_should_promote_accepts_clear_improvement():
    ok, d = should_promote(v1_new=100, v2_new=90, v1_old=50, v2_old=50.5)
    assert ok and d["ok_new"] and d["ok_old"]


def test_should_promote_rejects_small_improvement():
    ok, d = should_promote(v1_new=100, v2_new=97, v1_old=50, v2_old=50)
    assert not ok and not d["ok_new"]


def test_should_promote_rejects_regression_on_old_test():
    ok, d = should_promote(v1_new=100, v2_new=80, v1_old=50, v2_old=52)  # +4%
    assert not ok and d["ok_new"] and not d["ok_old"]


def test_plots_are_saved(data, tmp_path):
    X, y = data
    model = build_model("rf", {"n_estimators": 10, "max_depth": 4}).fit(X, y)
    paths = save_run_plots(inner_pipeline(model), X, y, model.predict(X), tmp_path)
    names = {p.name for p in paths}
    assert names == {"pred_vs_actual.png", "residuals.png", "feature_importance.png"}
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
