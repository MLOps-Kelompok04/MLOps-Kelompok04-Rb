"""Utilitas data baru dan konfigurasi model untuk retraining (tanpa MLflow, mudah dites).

Dipakai bersama oleh `retrain.py` (melatih v2) dan `promote.py` (membandingkan v1 dan v2),
sehingga keduanya membagi `new_batch.csv` dengan CARA YANG SAMA:

    new_batch.csv --+--> new_train   (default 50%): ikut melatih v2
                    +--> new_holdout (default 50%): TIDAK dipakai melatih,
                                                    dipakai menguji v1 dan v2

Tanpa pembagian ini, v2 akan diuji pada data yang ikut dipakai melatihnya, dan hasil
promosinya tidak adil terhadap v1.
"""
import ast

import pandas as pd
from sklearn.model_selection import train_test_split

from src.features.preprocess import FEATURES, TARGET

DEFAULT_NEW_TRAIN_FRAC = 0.5


def split_new_batch(df, new_train_frac=DEFAULT_NEW_TRAIN_FRAC, random_state=42):
    """Bagi batch baru menjadi (new_train, new_holdout). Deterministik untuk seed yang sama."""
    if not 0 < new_train_frac < 1:
        raise ValueError("new_train_frac harus di antara 0 dan 1")
    new_train, new_holdout = train_test_split(
        df, train_size=new_train_frac, random_state=random_state
    )
    return new_train.sort_index(), new_holdout.sort_index()


def retrain_settings(params):
    """Ambil (new_train_frac, random_state) dari params.yaml; punya nilai bawaan."""
    cfg = params.get("retrain", {})
    frac = cfg.get("new_train_frac", DEFAULT_NEW_TRAIN_FRAC)
    seed = cfg.get("random_state", params["train"]["random_state"])
    return frac, seed


def load_new_batch_parts(path, params):
    """Baca new_batch.csv, lalu kembalikan (new_train, new_holdout) sesuai params."""
    frac, seed = retrain_settings(params)
    return split_new_batch(pd.read_csv(path), frac, seed)


def merge_new_train(splits, new_train):
    """Gabungkan train lama dengan new_train. val dan test lama dibiarkan apa adanya."""
    x_old, y_old = splits["train"]
    merged = dict(splits)
    merged["train"] = (
        pd.concat([x_old, new_train[FEATURES]], ignore_index=True),
        pd.concat([y_old, new_train[TARGET]], ignore_index=True),
    )
    return merged


def parse_value(text):
    """MLflow menyimpan parameter sebagai teks ('300', '0.5', 'True'). Kembalikan tipe aslinya."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def model_config_from_run_params(raw):
    """Pulihkan (jenis model, log_target, hiperparameter) dari parameter sebuah run MLflow."""
    raw = dict(raw)
    if "model" not in raw:
        raise ValueError("run tidak punya parameter 'model'; bukan run hasil train.py")
    kind = raw.pop("model")
    log_target = bool(parse_value(raw.pop("log_target", "True")))
    hyper = {key: parse_value(value) for key, value in raw.items()}
    return kind, log_target, hyper
