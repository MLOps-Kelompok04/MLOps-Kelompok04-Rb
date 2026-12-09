"""Daftarkan model terbaik ke MLflow Model Registry dengan alias `champion` (K3).

    python -m src.models.register

Langkah:
1. Ambil semua run kandidat di experiment (role=candidate), pilih MAE validasi terendah.
2. Gerbang registry: MAE test <= 85% MAE baseline (aturan di proposal, params.yaml).
3. Jika lolos: daftarkan sebagai `harga-rumah` dan beri alias `champion`.
   Jika tidak: keluar dengan kode 1, tidak ada yang didaftarkan.
"""
import argparse
import os
import sys

import mlflow
from mlflow import MlflowClient

from src.data.config import load_params
from src.models.promotion import passes_registry_gate


def best_candidate(experiment_name):
    """Kembalikan (run kandidat terbaik berdasar val MAE, run baseline)."""
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string="attributes.status = 'FINISHED'",
        output_format="pandas",
    )
    role = runs["tags.role"]
    cands = runs[(role == "candidate") & runs["metrics.val_mae"].notna()]
    base = runs[(role == "baseline") & runs["metrics.val_mae"].notna()]
    if cands.empty or base.empty:
        raise SystemExit("Run kandidat atau baseline belum ada. Jalankan train dulu.")
    return cands.sort_values("metrics.val_mae").iloc[0], base.iloc[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    args = parser.parse_args(argv)

    params = load_params(args.params)
    cfg, promo = params["train"], params["promotion"]
    mlflow.set_tracking_uri(args.tracking_uri)

    best, base = best_candidate(cfg["experiment_name"])
    model_mae = best["metrics.test_mae"]
    base_mae = base["metrics.test_mae"]
    ratio = model_mae / base_mae
    print(f"Kandidat terbaik : {best['tags.mlflow.runName']} (run {best.run_id})")
    print(f"MAE test model   : Rp{model_mae / 1e9:.3f} miliar")
    print(f"MAE test baseline: Rp{base_mae / 1e9:.3f} miliar")
    print(f"Rasio            : {ratio:.2%} (batas {promo['registry_max_ratio']:.0%})")

    if not passes_registry_gate(model_mae, base_mae, promo["registry_max_ratio"]):
        print("DITOLAK: belum memenuhi gerbang registry.")
        sys.exit(1)

    version = mlflow.register_model(f"runs:/{best.run_id}/model", cfg["model_name"])
    MlflowClient().set_registered_model_alias(
        cfg["model_name"], "champion", version.version
    )
    print(f"Terdaftar: {cfg['model_name']} v{version.version} -> alias 'champion'")


if __name__ == "__main__":
    main()
