"""Tes pelaporan promosi: alasan, tabel Markdown, dan log keputusan (tanpa MLflow)."""
import json

from src.models.promotion import (
    append_decision_log,
    comparison_table,
    decision_reasons,
    should_promote,
)

METRICS = {"mae": 2_210_000_000.0, "mdape": 16.4, "rmse": 5_100_000_000.0, "r2": 0.812}


def test_decision_reasons_for_promotion():
    _, d = should_promote(100, 90, 50, 49)
    reasons = decision_reasons(d)
    assert len(reasons) == 2
    assert "turun 10.0%" in reasons[0]
    assert "membaik 2.0%" in reasons[1]


def test_decision_reasons_small_regression_within_limit():
    _, d = should_promote(100, 90, 50, 51)  # +2% di test lama, masih <= 3%
    assert "masih dalam batas" in decision_reasons(d)[1]


def test_decision_reasons_for_rejection_names_the_failed_rule():
    _, d = should_promote(100, 97, 50, 52)
    reasons = decision_reasons(d)
    assert "hanya berubah" in reasons[0]
    assert "memburuk" in reasons[1]


def test_comparison_table_has_header_and_one_row_per_entry():
    rows = [
        ("v1 (champion)", "test lama", METRICS, "`abc12345`"),
        ("v2 (challenger)", "test lama", METRICS, "-"),
    ]
    lines = comparison_table(rows).strip().splitlines()
    assert lines[0].startswith("| Model | Data evaluasi |")
    assert len(lines) == 2 + len(rows)
    assert "2.210" in lines[2] and "16.4" in lines[2] and "0.812" in lines[2]
    assert lines[2].endswith("`abc12345` |")


def test_append_decision_log_appends_json_lines(tmp_path):
    path = tmp_path / "reports" / "promotion_log.jsonl"
    append_decision_log(path, {"keputusan": "DIPROMOSIKAN", "champion_lama": "1"})
    append_decision_log(path, {"keputusan": "DITOLAK", "champion_lama": "2"})
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["keputusan"] for r in records] == ["DIPROMOSIKAN", "DITOLAK"]
