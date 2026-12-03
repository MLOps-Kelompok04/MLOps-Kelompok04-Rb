"""
Monitoring data drift menggunakan Evidently.
Anggota D: Ridho Benedictus Togi Manik
NIM: 123450060
"""

import argparse
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def load_data(reference_path, current_path):
    """Membaca data referensi dan data baru."""

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    if reference.empty or current.empty:
        raise ValueError("Data referensi atau data baru kosong.")

    # Hanya gunakan kolom yang tersedia pada kedua dataset.
    common_columns = [
        col for col in reference.columns
        if col in current.columns
    ]

    if not common_columns:
        raise ValueError("Tidak ada kolom yang sama pada kedua dataset.")

    reference = reference[common_columns].copy()
    current = current[common_columns].copy()

    return reference, current


def generate_drift_report(reference, current, output_path):
    """Membuat laporan data drift menggunakan Evidently."""

    report = Report([
        DataDriftPreset()
    ])

    report.run(
        reference_data=reference,
        current_data=current
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.save_html(str(output_path))

    print("Monitoring berhasil dijalankan.")
    print(f"Laporan tersimpan di: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Monitoring Data Drift"
    )

    parser.add_argument(
        "--reference",
        required=True,
        help="Lokasi data training"
    )

    parser.add_argument(
        "--current",
        required=True,
        help="Lokasi data baru"
    )

    parser.add_argument(
        "--output",
        default="reports/data_drift.html",
        help="Lokasi penyimpanan laporan"
    )

    args = parser.parse_args()

    reference, current = load_data(
        args.reference,
        args.current
    )

    generate_drift_report(
        reference,
        current,
        args.output
    )


if _name_ == "_main_":
    main()
