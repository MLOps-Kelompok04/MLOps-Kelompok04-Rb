"""Latih ulang model (v2) memakai data baru lalu daftarkan sebagai challenger (K6).

    python -m src.models.retrain

Dijalankan setelah monitoring (anggota D) memicu retraining. Langkah:
1. Ambil konfigurasi model champion (v1): jenis model, log_target, hiperparameter.
2. Bagi new_batch.csv menjadi new_train dan new_holdout (lihat batch.py).
3. Latih v2 dengan konfigurasi YANG SAMA pada train lama + new_train. Hanya datanya yang
   berbeda, jadi selisih performa berasal dari data, bukan dari penyetelan ulang.
4. Daftarkan v2 sebagai versi baru dengan alias `challenger`.

Setelah itu jalankan `python -m src.models.promote` untuk memutuskan v2 menggantikan v1 atau tidak.
"""
import argparse
import hashlib
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from src.data.config import load_params
from src.models.batch import (
    load_new_batch_parts,
    merge_new_train,
    model_config_from_run_params,
)
from src.models.register import best_candidate
from src.models.train import data_version, git_commit, load_splits, run_experiment


def champion_config(client, cfg):
    """Konfigurasi model champion. Kembalikan (versi, jenis, log_target, hiperparameter)."""
    name = cfg["model_name"]
    version = client.get_model_version_by_alias(name, "champion")
    run_id = version.run_id
    if not run_id:  # cadangan: ambil kandidat terbaik di experiment
        run_id = best_candidate(cfg["experiment_name"])[0].run_id
    kind, log_target, hyper = model_config_from_run_params(
        client.get_run(run_id).data.params
    )
    return version, kind, log_target, hyper


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--new-batch", default="data/new_batch/new_batch.csv")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    args = parser.parse_args(argv)

    params = load_params(args.params)
    cfg = params["train"]
    if not Path(args.new_batch).exists():
        raise SystemExit(f"File tidak ditemukan: {args.new_batch} (jalankan dvc repro)")

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(cfg["experiment_name"])
    client = MlflowClient()

    v1, kind, log_target, hyper = champion_config(client, cfg)
    print(f"Champion saat ini: v{v1.version} ({kind}, log_target={log_target})")
    print(f"Hiperparameter    : {hyper}")

    new_train, new_holdout = load_new_batch_parts(args.new_batch, params)
    splits = merge_new_train(load_splits(cfg["data_dir"]), new_train)
    print(
        f"Data latih v2     : {len(splits['train'][0])} baris "
        f"({len(new_train)} dari batch baru; {len(new_holdout)} baris batch baru disisihkan untuk uji)"
    )

    tags = {
        "role": "challenger",
        "data_hash": data_version(cfg["data_dir"]),
        "new_batch_hash": hashlib.md5(Path(args.new_batch).read_bytes()).hexdigest()[:12],
        "new_batch_rows_used": str(len(new_train)),
        "parent_version": str(v1.version),
        "git_commit": git_commit(),
    }
    run_id, _ = run_experiment(
        "retrain_v2", kind, hyper, log_target, splits, tags, cfg["random_state"]
    )

    version = mlflow.register_model(f"runs:/{run_id}/model", cfg["model_name"])
    client.set_registered_model_alias(cfg["model_name"], "challenger", version.version)
    print(f"Terdaftar: {cfg['model_name']} v{version.version} -> alias 'challenger'")
    print("Lanjutkan dengan: python -m src.models.promote")


if __name__ == "__main__":
    main()
