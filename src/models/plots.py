"""Plot artefak yang dicatat ke MLflow di setiap run."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # tanpa layar, aman di CI dan Docker
import matplotlib.pyplot as plt
import numpy as np


def plot_pred_vs_actual(y_true, y_pred, path):
    """Scatter prediksi vs aktual (miliar Rupiah), skala log agar semua terlihat."""
    y_true = np.asarray(y_true, dtype=float) / 1e9
    y_pred = np.asarray(y_pred, dtype=float) / 1e9
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.4)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Harga aktual (miliar Rp)")
    ax.set_ylabel("Harga prediksi (miliar Rp)")
    ax.set_title("Prediksi vs aktual (validasi)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_residuals(y_true, y_pred, path):
    """Histogram residual (aktual - prediksi) dalam miliar Rupiah."""
    resid = (np.asarray(y_true, float) - np.asarray(y_pred, float)) / 1e9
    lo, hi = np.percentile(resid, [1, 99])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(np.clip(resid, lo, hi), bins=50)
    ax.axvline(0, color="r", lw=1)
    ax.set_xlabel("Residual (miliar Rp), dipotong di persentil 1-99")
    ax.set_ylabel("Jumlah")
    ax.set_title("Distribusi residual (validasi)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_feature_importance(names, importances, path, top=15):
    """Bar chart feature importance (hanya untuk model berbasis pohon)."""
    order = np.argsort(importances)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([names[i] for i in order], np.asarray(importances)[order])
    ax.set_title("Feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_run_plots(model_pipeline, X_val, y_val, y_pred, out_dir):
    """Simpan semua plot ke out_dir, kembalikan daftar path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    p = out / "pred_vs_actual.png"
    plot_pred_vs_actual(y_val, y_pred, p)
    paths.append(p)
    p = out / "residuals.png"
    plot_residuals(y_val, y_pred, p)
    paths.append(p)
    est = model_pipeline.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        names = list(model_pipeline.named_steps["prep"].get_feature_names_out())
        p = out / "feature_importance.png"
        plot_feature_importance(names, est.feature_importances_, p)
        paths.append(p)
    return paths
