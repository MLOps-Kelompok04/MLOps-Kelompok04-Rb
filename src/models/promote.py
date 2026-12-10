"""Promosikan challenger menjadi champion jika lolos kriteria (K7).

    python -m src.models.promote

Membandingkan model beralias `champion` (v1) dan `challenger` (v2) pada:
- data BARU  (data/new_batch/new_batch.csv): MAE v2 harus turun >= 5% dari v1
- test LAMA  (data/processed/test.csv)     : MAE v2 tidak boleh memburuk > 3%
Jika lolos, alias `champion` dipindah ke v2. Jika tidak, v1 tetap champion.
API cukup di-restart untuk memuat model baru (kode tidak berubah).
"""
import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from src.data.config import load_params
from src.features.preprocess import FEATURES, TARGET
from src.models.metrics import compute_metrics
from src.models.promotion import should_promote


def mae_on(model, csv_path):
    """MAE model pada sebuah file CSV."""
    df = pd.read_csv(csv_path)
    return compute_metrics(df[TARGET], model.predict(df[FEATURES]))["mae"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--new-batch", default="data/new_batch/new_batch.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    args = parser.parse_args(argv)

    params = load_params(args.params)
    name, promo = params["train"]["model_name"], params["promotion"]
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()

    v1 = client.get_model_version_by_alias(name, "champion")
    v2 = client.get_model_version_by_alias(name, "challenger")
    m1 = mlflow.sklearn.load_model(f"models:/{name}@champion")
    m2 = mlflow.sklearn.load_model(f"models:/{name}@challenger")

    for path in (args.new_batch, args.test):
        if not Path(path).exists():
            raise SystemExit(f"File tidak ditemukan: {path} (jalankan dvc pull / repro)")

    v1_new, v2_new = mae_on(m1, args.new_batch), mae_on(m2, args.new_batch)
    v1_old, v2_old = mae_on(m1, args.test), mae_on(m2, args.test)

    ok, d = should_promote(
        v1_new,
        v2_new,
        v1_old,
        v2_old,
        promo["min_improvement_new"],
        promo["max_regression_old"],
    )
    print(f"{'':<16}{'v' + v1.version + ' (champion)':>18}{'v' + v2.version + ' (challenger)':>20}")
    print(f"{'MAE data baru':<16}{v1_new / 1e9:>15.3f} M{v2_new / 1e9:>17.3f} M")
    print(f"{'MAE test lama':<16}{v1_old / 1e9:>15.3f} M{v2_old / 1e9:>17.3f} M")
    print(f"Perbaikan data baru : {d['improvement_new']:+.1%} (perlu >= {promo['min_improvement_new']:.0%})")
    print(f"Perubahan test lama : {d['regression_old']:+.1%} (maks +{promo['max_regression_old']:.0%})")

    if ok:
        client.set_registered_model_alias(name, "champion", v2.version)
        print(f"DIPROMOSIKAN: v{v2.version} sekarang champion. Restart API untuk memuatnya.")
    else:
        print(f"DITOLAK: v{v1.version} tetap champion.")


if __name__ == "__main__":
    main()
