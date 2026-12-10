"""Aturan promosi model (murni logika, tanpa MLflow, mudah dites).

Angka ambang berasal dari proposal dan dibaca dari params.yaml bagian `promotion`.
"""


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
