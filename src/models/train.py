"""Eksperimen model dengan MLflow (K2): baseline, Ridge, RandomForest, XGBoost, Optuna.

Jalankan dari root repo (setelah `dvc repro` menghasilkan data/processed/*.csv):

    python -m src.models.train

Urutan run:
  1      dummy_median            baseline wajib (tanpa log target)
  2-3    ridge_raw, ridge_log    tanpa dan dengan log target
  4-5    rf_small, rf_large      2 konfigurasi RandomForest
  6-7    xgb_small, xgb_large    2 konfigurasi XGBoost
  8+     tuning Optuna           1 parent run + N trial sebagai nested run + 1 run final

Setiap run mencatat parameter, metrik train/val/test, tag data_hash dan git_commit,
artefak plot, dan modelnya. Model TERBAIK dipilih berdasarkan MAE VALIDASI
(test hanya dicatat untuk laporan dan gerbang registry, bukan untuk memilih model).
"""
import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from src.data.config import load_params
from src.features.preprocess import FEATURES, TARGET
from src.models.factory import build_model, inner_pipeline
from src.models.metrics import compute_metrics
from src.models.plots import save_run_plots

SPLITS = ("train", "val", "test")


def load_splits(data_dir):
    """Muat train/val/test. Mengembalikan {nama: (X, y)}."""
    out = {}
    for name in SPLITS:
        df = pd.read_csv(Path(data_dir) / f"{name}.csv")
        out[name] = (df[FEATURES], df[TARGET])
    return out


def data_version(data_dir):
    """Hash singkat isi file split, dicatat sebagai tag data_hash."""
    md5 = hashlib.md5()
    for name in SPLITS:
        md5.update((Path(data_dir) / f"{name}.csv").read_bytes())
    return md5.hexdigest()[:12]


def git_commit():
    """Commit Git saat ini (atau 'unknown' bila tidak di repo Git)."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_model_compat(model):
    """Catat model ke MLflow; kompatibel dengan MLflow 2.x dan 3.x."""
    trusted_types = [
        "sklearn.tree._tree.Tree",
        "xgboost.core.Booster",
        "xgboost.sklearn.XGBRegressor",
    ]

    try:
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=trusted_types,
        )
    except TypeError:
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            skops_trusted_types=trusted_types,
        )


def run_experiment(
    run_name,
    kind,
    params,
    log_target,
    splits,
    tags,
    random_state,
    nested=False,
    full=True,
):
    """Latih satu model dan catat ke MLflow. Mengembalikan (run_id, metrik val)."""
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.set_tags(tags)
        mlflow.log_params({"model": kind, "log_target": log_target, **params})

        model = build_model(kind, params, log_target, random_state)
        X_train, y_train = splits["train"]
        model.fit(X_train, y_train)

        all_metrics = {}
        preds = {}
        for name in SPLITS:
            X, y = splits[name]
            preds[name] = model.predict(X)
            for key, value in compute_metrics(y, preds[name]).items():
                all_metrics[f"{name}_{key}"] = value
        mlflow.log_metrics(all_metrics)

        if full:  # plot dan model hanya untuk run utama, bukan tiap trial Optuna
            with tempfile.TemporaryDirectory() as tmp:
                X_val, y_val = splits["val"]
                for path in save_run_plots(
                    inner_pipeline(model), X_val, y_val, preds["val"], tmp
                ):
                    mlflow.log_artifact(str(path))
            log_model_compat(model)

        print(f"{run_name:<22} val MAE = Rp{all_metrics['val_mae'] / 1e9:.3f} miliar")
        return run.info.run_id, all_metrics["val_mae"]


def tune(family, splits, tags, cfg, n_trials):
    """Tuning Optuna: 1 parent run, tiap trial nested run, lalu 1 run final."""
    import optuna

    rs = cfg["random_state"]

    def suggest(trial):
        if family == "rf":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 5, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0),
            }
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }

    with mlflow.start_run(run_name=f"optuna_{family}"):
        mlflow.set_tags({**tags, "role": "tuning_parent"})
        mlflow.log_params({"family": family, "n_trials": n_trials})

        def objective(trial):
            params = suggest(trial)
            _, val_mae = run_experiment(
                f"trial_{trial.number:02d}",
                family,
                params,
                True,
                splits,
                {**tags, "role": "tuning_trial"},
                rs,
                nested=True,
                full=False,
            )
            return val_mae

        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=rs)
        )
        study.optimize(objective, n_trials=n_trials)
        mlflow.log_metric("best_val_mae", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

        return run_experiment(
            f"tuned_{family}",
            family,
            study.best_params,
            True,
            splits,
            {**tags, "role": "candidate"},
            rs,
            nested=True,
            full=True,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--skip-tuning", action="store_true")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    args = parser.parse_args(argv)

    cfg = load_params(args.params)["train"]
    n_trials = args.n_trials or cfg["n_trials"]
    rs = cfg["random_state"]

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(cfg["experiment_name"])

    splits = load_splits(cfg["data_dir"])
    tags = {"data_hash": data_version(cfg["data_dir"]), "git_commit": git_commit()}

    plan = [
        ("dummy_median", "dummy", {}, False, "baseline"),
        ("ridge_raw", "ridge", cfg["ridge"], False, "candidate"),
        ("ridge_log", "ridge", cfg["ridge"], True, "candidate"),
        ("rf_small", "rf", cfg["rf_small"], True, "candidate"),
        ("rf_large", "rf", cfg["rf_large"], True, "candidate"),
        ("xgb_small", "xgb", cfg["xgb_small"], True, "candidate"),
        ("xgb_large", "xgb", cfg["xgb_large"], True, "candidate"),
    ]
    results = {}
    for run_name, kind, params, log_target, role in plan:
        _, val_mae = run_experiment(
            run_name, kind, params, log_target, splits, {**tags, "role": role}, rs
        )
        results[run_name] = (kind, val_mae)

    if not args.skip_tuning:
        trees = {n: v for n, v in results.items() if v[0] in ("rf", "xgb")}
        best_name = min(trees, key=lambda n: trees[n][1])
        family = trees[best_name][0]
        print(f"Tuning Optuna pada keluarga model: {family} ({n_trials} trial)")
        tune(family, splits, tags, cfg, n_trials)


if __name__ == "__main__":
    main()
