"""Aturan promosi model (murni logika, tanpa MLflow, mudah dites).

Angka ambang berasal dari proposal dan dibaca dari params.yaml bagian `promotion`.
"""
import json
from pathlib import Path


def passes_registry_gate(model_mae, baseline_mae, max_ratio=0.85):
    """Model boleh masuk registry jika MAE <= max_ratio x MAE baseline."""
    return model_mae <= max_ratio * baseline_mae


def should_promote(
    v1_new, v2_new, v1_old, v2_old, min_improvement=0.05, max_regression=0.03
):
    """Putuskan apakah v2 menggantikan v1 sebagai champion.

    Syarat (keduanya harus terpenuhi):
    1. MAE v2 pada data BARU turun >= min_improvement dibanding v1
    2. MAE v2 pada test set LAMA tidak memburuk > max_regression dibanding v1

    Mengembalikan (keputusan: bool, rincian: dict).
    """
    improvement_new = (v1_new - v2_new) / v1_new
    regression_old = (v2_old - v1_old) / v1_old
    ok_new = improvement_new >= min_improvement
    ok_old = regression_old <= max_regression
    details = {
        "improvement_new": improvement_new,
        "regression_old": regression_old,
        "ok_new": ok_new,
        "ok_old": ok_old,
    }
    return bool(ok_new and ok_old), details


def decision_reasons(details, min_improvement=0.05, max_regression=0.03):
    """Alasan keputusan promosi dalam kalimat, berdasarkan rincian dari should_promote."""
    reasons = []
    imp, reg = details["improvement_new"], details["regression_old"]
    if details["ok_new"]:
        reasons.append(f"MAE data baru turun {imp:.1%} (syarat >= {min_improvement:.0%})")
    else:
        reasons.append(
            f"MAE data baru hanya berubah {imp:+.1%} (syarat turun >= {min_improvement:.0%})"
        )
    if details["ok_old"] and reg <= 0:
        reasons.append(
            f"MAE test lama membaik {-reg:.1%} (batas memburuk <= {max_regression:.0%})"
        )
    elif details["ok_old"]:
        reasons.append(
            f"MAE test lama memburuk {reg:.1%}, masih dalam batas <= {max_regression:.0%}"
        )
    else:
        reasons.append(
            f"MAE test lama memburuk {reg:+.1%} (batas <= {max_regression:.0%})"
        )
    return reasons


def comparison_table(rows):
    """Tabel Markdown v1 vs v2. `rows` = [(model, data, metrik_dict, rujukan_run), ...].

    Metrik: dict berisi mae, mdape (%), rmse, r2 (hasil compute_metrics, harga dalam Rupiah).
    """
    lines = [
        "| Model | Data evaluasi | MAE (Rp miliar) | MdAPE (%) | RMSE (Rp miliar) | R2 | Run MLflow |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, data, m, run in rows:
        lines.append(
            f"| {model} | {data} | {m['mae'] / 1e9:.3f} | {m['mdape']:.1f} | "
            f"{m['rmse'] / 1e9:.3f} | {m['r2']:.3f} | {run} |"
        )
    return "\n".join(lines) + "\n"


def append_decision_log(path, record):
    """Tambahkan satu keputusan promosi (satu baris JSON) ke berkas log."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")