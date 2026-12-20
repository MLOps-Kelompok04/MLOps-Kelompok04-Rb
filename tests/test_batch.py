"""Tes utilitas retraining (tidak butuh MLflow)."""
import numpy as np
import pandas as pd
import pytest

from src.features.preprocess import FEATURES, TARGET
from src.models.batch import (
    load_new_batch_parts,
    merge_new_train,
    model_config_from_run_params,
    parse_value,
    retrain_settings,
    split_new_batch,
)


def _frame(n, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "city": rng.choice(["Jakarta Utara", "Jakarta Timur"], n),
            "district": rng.choice(["A", "B", "C"], n),
            "bed_rooms": rng.integers(1, 6, n),
            "bath_rooms": rng.integers(1, 5, n),
            "carport": rng.integers(0, 4, n),
            "land_area": rng.integers(40, 400, n),
            "building_area": rng.integers(30, 500, n),
        }
    )
    df[TARGET] = df["building_area"] * 10_000_000
    return df[FEATURES + [TARGET]]


def test_split_new_batch_is_disjoint_and_complete():
    df = _frame(100)
    new_train, holdout = split_new_batch(df, 0.5, random_state=1)
    assert len(new_train) == 50 and len(holdout) == 50
    assert set(new_train.index).isdisjoint(holdout.index)
    assert set(new_train.index) | set(holdout.index) == set(df.index)


def test_split_new_batch_is_deterministic():
    df = _frame(80)
    a_train, a_hold = split_new_batch(df, 0.5, random_state=7)
    b_train, b_hold = split_new_batch(df, 0.5, random_state=7)
    assert a_train.index.equals(b_train.index)
    assert a_hold.index.equals(b_hold.index)


def test_split_new_batch_rejects_bad_fraction():
    with pytest.raises(ValueError):
        split_new_batch(_frame(10), 1.0)


def test_retrain_settings_defaults_and_override():
    base = {"train": {"random_state": 42}}
    assert retrain_settings(base) == (0.5, 42)
    custom = {**base, "retrain": {"new_train_frac": 0.6, "random_state": 3}}
    assert retrain_settings(custom) == (0.6, 3)


def test_retrain_and_promote_use_the_same_holdout(tmp_path):
    path = tmp_path / "new_batch.csv"
    _frame(60).to_csv(path, index=False)
    params = {"train": {"random_state": 42}}
    first = load_new_batch_parts(path, params)
    second = load_new_batch_parts(path, params)
    assert first[1].equals(second[1])


def test_merge_new_train_appends_rows_and_keeps_val_test():
    old = _frame(40, seed=1)
    new = _frame(10, seed=2)
    splits = {
        "train": (old[FEATURES], old[TARGET]),
        "val": (old[FEATURES].head(5), old[TARGET].head(5)),
        "test": (old[FEATURES].head(6), old[TARGET].head(6)),
    }
    merged = merge_new_train(splits, new)
    assert len(merged["train"][0]) == 50 and len(merged["train"][1]) == 50
    assert merged["val"] is splits["val"] and merged["test"] is splits["test"]
    assert len(splits["train"][0]) == 40  # input tidak berubah


def test_parse_value_restores_types():
    assert parse_value("300") == 300
    assert parse_value("0.75") == 0.75
    assert parse_value("True") is True
    assert parse_value("None") is None
    assert parse_value("squared_error") == "squared_error"


def test_model_config_from_run_params():
    raw = {
        "model": "rf",
        "log_target": "True",
        "n_estimators": "492",
        "max_depth": "23",
        "max_features": "0.687",
    }
    kind, log_target, hyper = model_config_from_run_params(raw)
    assert kind == "rf" and log_target is True
    assert hyper == {"n_estimators": 492, "max_depth": 23, "max_features": 0.687}
    assert "model" in raw  # input tidak dimodifikasi


def test_model_config_rejects_foreign_run():
    with pytest.raises(ValueError):
        model_config_from_run_params({"n_estimators": "10"})
