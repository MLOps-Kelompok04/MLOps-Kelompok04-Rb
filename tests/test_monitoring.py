"""Unit dan integration test untuk modul monitoring Evidently dan trigger (K6)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring.check_trigger import evaluate_trigger
from src.monitoring.check_trigger import main as trigger_main
from src.monitoring.drift_report import (
    compute_psi,
    compute_regression_metrics,
    generate_drift_report,
    load_current_data,
)


def _sample_df(n: int = 80, land_shift: float = 0.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = ["Jakarta Selatan", "Jakarta Pusat", "Jakarta Barat"]
    land = rng.uniform(60, 200, n) + land_shift
    build = land * 1.1
    price = build * 15_000_000
    return pd.DataFrame(
        {
            "district": rng.choice(["Tebet", "Menteng", "Kebayoran"], n),
            "city": rng.choice(cities, n),
            "bed_rooms": rng.integers(2, 5, n),
            "bath_rooms": rng.integers(1, 4, n),
            "carport": rng.integers(0, 3, n),
            "land_area": land,
            "building_area": build,
            "price": price,
            "predicted_price": price * 1.05,
        }
    )


def test_compute_psi_identical_vs_drifted():
    ref = pd.Series(np.linspace(50, 200, 100))
    same = pd.Series(np.linspace(50, 200, 100))
    drifted = pd.Series(np.linspace(250, 500, 100))
    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, drifted) > 0.2


def test_compute_regression_metrics():
    m = compute_regression_metrics([100.0, 200.0], [110.0, 180.0])
    assert m["mae"] == pytest.approx(15.0)
    assert m["mdape"] == pytest.approx(10.0)
    assert m["rmse"] == pytest.approx(np.sqrt((100.0 + 400.0) / 2))
    assert m["r2"] == pytest.approx(1.0 - (500.0 / 5000.0))


def test_load_current_data_jsonl(tmp_path):
    log_file = tmp_path / "predictions.jsonl"
    records = [
        {
            "input": {
                "district": "Tebet",
                "city": "Jakarta Selatan",
                "bed_rooms": 3,
                "bath_rooms": 2,
                "carport": 1,
                "land_area": 120.0,
                "building_area": 140.0,
            },
            "output": {"prediksi_harga": 2_100_000_000.0, "model_version": "1"},
            "time": "2026-12-10T09:00:00Z",
            "model_version": "1",
        }
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    df = load_current_data(log_file)
    assert len(df) == 1
    assert df.loc[0, "district"] == "Tebet"
    assert df.loc[0, "predicted_price"] == pytest.approx(2_100_000_000.0)


def test_generate_drift_report_creates_html_and_summary(tmp_path):
    ref_df = _sample_df(n=80, land_shift=0.0, seed=1)
    cur_df = _sample_df(n=80, land_shift=150.0, seed=2)
    html_out = tmp_path / "drift_report.html"
    json_out = tmp_path / "drift_summary.json"

    summary = generate_drift_report(
        reference_df=ref_df,
        current_df=cur_df,
        output_html=html_out,
        output_json=json_out,
        val_mae=100_000_000.0,
    )

    assert html_out.exists() and html_out.stat().st_size > 0
    assert json_out.exists()
    assert summary["max_psi"] > 0.2
    assert summary["main_features"] == ["land_area", "building_area", "district"]
    assert all(k in summary for k in ("mae_new", "mdape_new", "rmse_new", "r2_new"))


def test_evaluate_trigger_rules():
    decision_ok, reasons_ok = evaluate_trigger(max_psi=0.1, mae_new=105, mae_val=100)
    assert decision_ok == "OK"
    assert reasons_ok == []

    decision_psi, _ = evaluate_trigger(max_psi=0.25, mae_new=100, mae_val=100)
    assert decision_psi == "RETRAIN"

    decision_mae, _ = evaluate_trigger(max_psi=0.05, mae_new=115, mae_val=100)
    assert decision_mae == "RETRAIN"


def test_check_trigger_cli_reads_summary(tmp_path, capsys):
    retrain_file = tmp_path / "drift_retrain.json"
    retrain_file.write_text(
        json.dumps({"max_psi": 0.35, "mae_new": 120.0, "mae_val": 100.0}),
        encoding="utf-8",
    )
    trigger_main(["--summary", str(retrain_file)])
    assert capsys.readouterr().out.startswith("RETRAIN")

    ok_file = tmp_path / "drift_ok.json"
    ok_file.write_text(
        json.dumps({"max_psi": 0.05, "mae_new": 104.0, "mae_val": 100.0}),
        encoding="utf-8",
    )
    trigger_main(["--summary", str(ok_file)])
    assert capsys.readouterr().out.strip() == "OK"
