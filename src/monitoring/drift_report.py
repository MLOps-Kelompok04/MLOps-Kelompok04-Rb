"""Laporan Evidently DataDriftPreset dan metrik batch baru (K6).

Contoh pemakaian:
    python -m src.monitoring.drift_report \
        --reference data/processed/train.csv \
        --current data/new_batch/new_batch.csv \
        --output-html reports/drift_report.html \
        --output-json reports/drift_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "district",
    "city",
    "bed_rooms",
    "bath_rooms",
    "carport",
    "land_area",
    "building_area",
]
NUMERIC_FEATURES = [
    "bed_rooms",
    "bath_rooms",
    "carport",
    "land_area",
    "building_area",
]
MAIN_FEATURES = ["land_area", "building_area", "district"]
TARGET_COLUMN = "price"


def load_current_data(path: str | Path) -> pd.DataFrame:
    """Muat data produksi dari CSV atau JSONL (`logs/predictions.jsonl`)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {file_path}")

    if file_path.suffix.lower() != ".jsonl":
        return pd.read_csv(file_path)

    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if isinstance(record.get("input"), dict):
                flat = dict(record["input"])
                output_val = record.get("output")
                if isinstance(output_val, dict):
                    if "prediksi_harga" in output_val:
                        flat["predicted_price"] = output_val["prediksi_harga"]
                elif output_val is not None:
                    flat["predicted_price"] = output_val
                elif "prediksi_harga" in record:
                    flat["predicted_price"] = record["prediksi_harga"]
                if "price" in record:
                    flat["price"] = record["price"]
                rows.append(flat)
            else:
                rows.append(record)
    return pd.DataFrame(rows)


def compute_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Hitung Population Stability Index (PSI) untuk fitur numerik atau kategorikal."""
    ref = reference.dropna()
    cur = current.dropna()
    if ref.empty or cur.empty:
        return 0.0

    if pd.api.types.is_numeric_dtype(ref):
        quantiles = np.linspace(0.0, 1.0, bins + 1)
        edges = np.unique(np.quantile(ref.to_numpy(dtype=float), quantiles))
        if len(edges) < 2:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref.to_numpy(dtype=float), bins=edges)
        cur_counts, _ = np.histogram(cur.to_numpy(dtype=float), bins=edges)
        ref_pct = np.clip(ref_counts / len(ref), eps, None)
        cur_pct = np.clip(cur_counts / len(cur), eps, None)
    else:
        categories = sorted(set(ref.astype(str)).union(set(cur.astype(str))))
        ref_freq = ref.astype(str).value_counts(normalize=True)
        cur_freq = cur.astype(str).value_counts(normalize=True)
        ref_pct = np.array([max(float(ref_freq.get(c, 0.0)), eps) for c in categories])
        cur_pct = np.array([max(float(cur_freq.get(c, 0.0)), eps) for c in categories])

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Hitung MAE, MdAPE (%), RMSE, dan R2 pada harga asli."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    nonzero = yt != 0
    if np.any(nonzero):
        mdape = float(np.median(abs_err[nonzero] / np.abs(yt[nonzero])) * 100.0)
    else:
        mdape = 0.0
    return {"mae": mae, "mdape": mdape, "rmse": rmse, "r2": r2}


def _run_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_html: Path,
) -> None:
    """Jalankan Evidently DataDriftPreset dan simpan HTML ke `output_html`."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report([DataDriftPreset()])
        snapshot = report.run(current_df, reference_df)
        snapshot.save_html(str(output_html))
    except ImportError:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df, current_data=current_df)
        report.save_html(str(output_html))


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_html: str | Path = "reports/drift_report.html",
    output_json: str | Path | None = "reports/drift_summary.json",
    val_mae: float | None = None,
    pred_col: str = "predicted_price",
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Buat laporan HTML Evidently, hitung PSI fitur, serta MAE/MdAPE jika tersedia."""
    cols = [c for c in FEATURE_COLUMNS if c in reference_df.columns and c in current_df.columns]
    if not cols:
        raise ValueError("Tidak ada kolom fitur yang cocok antara data referensi dan produksi.")

    html_path = Path(output_html)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    _run_evidently_report(reference_df[cols], current_df[cols], html_path)

    psi_by_feature = {
        col: compute_psi(reference_df[col], current_df[col]) for col in cols
    }
    main_cols = [c for c in MAIN_FEATURES if c in psi_by_feature]
    psi_pool = main_cols if main_cols else cols
    max_psi = max(psi_by_feature[c] for c in psi_pool)

    summary: dict[str, Any] = {
        "n_reference": len(reference_df),
        "n_current": len(current_df),
        "features": cols,
        "main_features": psi_pool,
        "psi_by_feature": psi_by_feature,
        "max_psi": float(max_psi),
        "report_html": str(html_path),
    }

    if target_col in current_df.columns and pred_col in current_df.columns:
        valid = current_df[[target_col, pred_col]].dropna()
        if not valid.empty:
            metrics = compute_regression_metrics(valid[target_col], valid[pred_col])
            summary["mae_new"] = metrics["mae"]
            summary["mdape_new"] = metrics["mdape"]
            summary["rmse_new"] = metrics["rmse"]
            summary["r2_new"] = metrics["r2"]
            if val_mae is not None and val_mae > 0:
                ratio = float((metrics["mae"] - val_mae) / val_mae)
                summary["mae_val"] = float(val_mae)
                summary["mae_increase_ratio"] = ratio
                summary["mae_increase_pct"] = ratio * 100.0

    if output_json is not None:
        json_path = Path(output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference", default="data/processed/train.csv")
    parser.add_argument("--current", default="data/new_batch/new_batch.csv")
    parser.add_argument("--output-html", default="reports/drift_report.html")
    parser.add_argument("--output-json", default="reports/drift_summary.json")
    parser.add_argument("--val-mae", type=float, default=None)
    parser.add_argument("--pred-col", default="predicted_price")
    parser.add_argument("--target-col", default=TARGET_COLUMN)
    args = parser.parse_args(argv)

    ref_df = pd.read_csv(args.reference)
    cur_df = load_current_data(args.current)
    summary = generate_drift_report(
        reference_df=ref_df,
        current_df=cur_df,
        output_html=args.output_html,
        output_json=args.output_json,
        val_mae=args.val_mae,
        pred_col=args.pred_col,
        target_col=args.target_col,
    )
    print(f"Laporan HTML tersimpan: {summary['report_html']}")
    print(f"Max PSI fitur utama   : {summary['max_psi']:.4f}")
    if "mae_new" in summary:
        print(f"MAE batch baru        : Rp{summary['mae_new']:,.0f}")
        print(f"MdAPE batch baru      : {summary['mdape_new']:.2f}%")


if __name__ == "__main__":
    main()
