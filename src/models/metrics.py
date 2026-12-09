"""Metrik evaluasi, selalu dihitung pada harga asli (Rupiah).

- MAE   : metrik utama, "rata-rata meleset Rp X"
- MdAPE : median persentase error, adil untuk rentang harga yang sangat lebar
- RMSE  : menghukum error besar
- R2    : perbandingan umum (tidak dipakai sendirian)
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred):
    """Hitung MAE, MdAPE (%), RMSE, dan R2. Mengembalikan dict float."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1.0)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mdape": float(np.median(ape) * 100),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }
