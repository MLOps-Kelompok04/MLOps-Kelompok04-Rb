"""Evaluasi pemicu retraining berdasarkan PSI fitur dan kenaikan MAE (K6).

Aturan pemicu (Kontrak bersama):
- PSI fitur utama > 0.2, ATAU
- MAE batch baru naik > 10% dibanding MAE validasi v1.

Contoh pemakaian:
    python -m src.monitoring.check_trigger --summary reports/drift_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_PSI_THRESHOLD = 0.2
DEFAULT_MAE_INCREASE_THRESHOLD = 0.10


def evaluate_trigger(
    max_psi: float | None = None,
    mae_new: float | None = None,
    mae_val: float | None = None,
    psi_threshold: float = DEFAULT_PSI_THRESHOLD,
    mae_increase_threshold: float = DEFAULT_MAE_INCREASE_THRESHOLD,
) -> tuple[str, list[str]]:
    """Tentukan keputusan `RETRAIN` atau `OK` beserta alasannya."""
    reasons: list[str] = []

    if max_psi is not None and max_psi > psi_threshold:
        reasons.append(f"PSI {max_psi:.4f} > {psi_threshold}")

    if mae_new is not None and mae_val is not None and mae_val > 0:
        increase = (mae_new - mae_val) / mae_val
        if increase > mae_increase_threshold:
            reasons.append(
                f"MAE naik {increase:.1%} (> {mae_increase_threshold:.0%})"
            )

    decision = "RETRAIN" if reasons else "OK"
    return decision, reasons


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--summary", default="reports/drift_summary.json")
    parser.add_argument("--psi", type=float, default=None)
    parser.add_argument("--mae-new", type=float, default=None)
    parser.add_argument("--mae-val", type=float, default=None)
    parser.add_argument("--psi-threshold", type=float, default=DEFAULT_PSI_THRESHOLD)
    parser.add_argument(
        "--mae-threshold", type=float, default=DEFAULT_MAE_INCREASE_THRESHOLD
    )
    args = parser.parse_args(argv)

    summary_data: dict = {}
    summary_path = Path(args.summary)
    if summary_path.exists():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))

    max_psi = args.psi if args.psi is not None else summary_data.get("max_psi")
    mae_new = args.mae_new if args.mae_new is not None else summary_data.get("mae_new")
    mae_val = args.mae_val if args.mae_val is not None else summary_data.get("mae_val")

    decision, reasons = evaluate_trigger(
        max_psi=max_psi,
        mae_new=mae_new,
        mae_val=mae_val,
        psi_threshold=args.psi_threshold,
        mae_increase_threshold=args.mae_threshold,
    )
    print(decision)
    for reason in reasons:
        print(f"- {reason}")


if __name__ == "__main__":
    main()
