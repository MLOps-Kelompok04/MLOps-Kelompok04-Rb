"""Promosikan challenger menjadi champion jika lolos kriteria (K7).

    python -m src.models.promote

Membandingkan model beralias `champion` (v1) dan `challenger` (v2) pada:
- data BARU  (bagian holdout dari new_batch.csv): MAE v2 harus turun >= 5% dari v1
- test LAMA  (data/processed/test.csv)           : MAE v2 tidak boleh memburuk > 3%
Bagian new_train dari batch baru ikut melatih v2 (lihat retrain.py), jadi TIDAK dipakai
untuk menguji. Pembagian dilakukan oleh src/models/batch.py agar sama dengan retrain.py.
Jika lolos, alias `champion` dipindah ke v2. Jika tidak, v1 tetap champion.
API cukup di-restart untuk memuat model baru (kode tidak berubah).

Hasilnya dicatat di:
- reports/v1_vs_v2.md          : tabel perbandingan lengkap (MAE, MdAPE, RMSE, R2)
- reports/promotion_log.jsonl  : satu baris per keputusan (versi, angka, waktu, alasan)
"""
import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from src.data.config import load_params
from src.features.preprocess import FEATURES, TARGET
from src.models.batch import load_new_batch_parts
from src.models.metrics import compute_metrics
from src.models.promotion import (
    append_decision_log,
    comparison_table,
    decision_reasons,
    should_promote,
)


def metrics_on(model, df):
    """Semua metrik (mae, mdape, rmse, r2) model pada sebuah DataFrame."""
    return compute_metrics(df[TARGET], model.predict(df[FEATURES]))


def run_ref(version):
    """Rujukan run MLflow (8 karakter pertama run_id) untuk tabel laporan."""
    run_id = getattr(version, "run_id", None)
    return f"`{run_id[:8]}`" if run_id else "-"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--new-batch", default="data/new_batch/new_batch.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--val", default="data/processed/val.csv")
    parser.add_argument("--report-dir", default="reports")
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

    for path in (args.new_batch, args.test, args.val):
        if not Path(path).exists():
            raise SystemExit(f"File tidak ditemukan: {path} (jalankan dvc pull / repro)")

    _, new_holdout = load_new_batch_parts(args.new_batch, params)
    old_test = pd.read_csv(args.test)
    old_val = pd.read_csv(args.val)
    print(f"Data uji baru: {len(new_holdout)} baris (holdout), test lama: {len(old_test)} baris")

    data_sets = (
        ("validasi lama", old_val),
        ("batch baru (holdout)", new_holdout),
        ("test lama", old_test),
    )
    models = ((f"v{v1.version} (champion)", m1, v1), (f"v{v2.version} (challenger)", m2, v2))
    rows, result = [], {}
    for label, model, version in models:
        for data_label, df in data_sets:
            m = metrics_on(model, df)
            rows.append((label, data_label, m, run_ref(version)))
            result[(label, data_label)] = m
    v1_new = result[(models[0][0], "batch baru (holdout)")]["mae"]
    v2_new = result[(models[1][0], "batch baru (holdout)")]["mae"]
    v1_old = result[(models[0][0], "test lama")]["mae"]
    v2_old = result[(models[1][0], "test lama")]["mae"]

    ok, d = should_promote(
        v1_new,
        v2_new,
        v1_old,
        v2_old,
        promo["min_improvement_new"],
        promo["max_regression_old"],
    )
    # versi bisa bertipe int (MLflow 3.x) atau str (MLflow 2.x), jadi pakai f-string
    print(f"{'':<16}{f'v{v1.version} (champion)':>18}{f'v{v2.version} (challenger)':>20}")
    print(f"{'MAE data baru':<16}{v1_new / 1e9:>15.3f} M{v2_new / 1e9:>17.3f} M")
    print(f"{'MAE test lama':<16}{v1_old / 1e9:>15.3f} M{v2_old / 1e9:>17.3f} M")
    print(f"Perbaikan data baru : {d['improvement_new']:+.1%} (perlu >= {promo['min_improvement_new']:.0%})")
    print(f"Perubahan test lama : {d['regression_old']:+.1%} (maks +{promo['max_regression_old']:.0%})")

    if ok:
        client.set_registered_model_alias(name, "champion", str(v2.version))
        print(f"DIPROMOSIKAN: v{v2.version} sekarang champion. Restart API untuk memuatnya.")
    else:
        print(f"DITOLAK: v{v1.version} tetap champion.")

    reasons = decision_reasons(d, promo["min_improvement_new"], promo["max_regression_old"])
    for line in reasons:
        print(f"  - {line}")

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    decision = "DIPROMOSIKAN" if ok else "DITOLAK"
    (report_dir / "v1_vs_v2.md").write_text(
        comparison_table(rows) + f"\nKeputusan: **{decision}**. " + "; ".join(reasons) + ".\n",
        encoding="utf-8",
    )
    append_decision_log(
        report_dir / "promotion_log.jsonl",
        {
            "waktu_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": name,
            "champion_lama": str(v1.version),
            "challenger": str(v2.version),
            "keputusan": decision,
            "mae_data_baru": {"v1": v1_new, "v2": v2_new},
            "mae_test_lama": {"v1": v1_old, "v2": v2_old},
            "perbaikan_data_baru": d["improvement_new"],
            "perubahan_test_lama": d["regression_old"],
            "alasan": reasons,
            "ambang": promo,
        },
    )
    print(f"Tabel disimpan di {report_dir / 'v1_vs_v2.md'}; log di {report_dir / 'promotion_log.jsonl'}")


if __name__ == "__main__":
    main()