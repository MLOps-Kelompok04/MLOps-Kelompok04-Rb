"""Pembersihan dan validasi skema data rumah Jakarta dengan Pandera (K1).

Jalankan dari root repo:
    python -m src.data.clean_validate
"""
import argparse
from pathlib import Path

import pandas as pd

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa

from src.data.config import load_params

REQUIRED_COLUMNS = [
    "price",
    "district",
    "city",
    "bed_rooms",
    "bath_rooms",
    "carport",
    "land_area",
    "building_area",
]

DEFAULT_CLEAN_CFG = {
    "raw_path": "data/raw/jakarta_house.csv",
    "clean_path": "data/processed/clean.csv",
    "min_price": 1e8,
    "max_price": 1e11,
    "min_rooms": 1,
    "max_rooms": 20,
    "min_carport": 0,
    "max_carport": 10,
    "min_area": 10.0,
    "max_area": 10000.0,
}

SCHEMA = pa.DataFrameSchema(
    {
        "price": pa.Column(float, pa.Check.in_range(1e8, 1e11), nullable=False, coerce=True),
        "district": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
        "city": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
        "bed_rooms": pa.Column(int, pa.Check.in_range(1, 20), nullable=False, coerce=True),
        "bath_rooms": pa.Column(int, pa.Check.in_range(1, 20), nullable=False, coerce=True),
        "carport": pa.Column(int, pa.Check.in_range(0, 10), nullable=False, coerce=True),
        "land_area": pa.Column(float, pa.Check.gt(0), nullable=False, coerce=True),
        "building_area": pa.Column(float, pa.Check.gt(0), nullable=False, coerce=True),
    },
    strict=False,
)


def clean_data(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Bersihkan data mentah dari duplikat, nilai hilang, dan outlier ekstrem."""
    opts = {**DEFAULT_CLEAN_CFG, **(cfg or {})}
    cleaned = df.copy()
    if "index" in cleaned.columns:
        cleaned = cleaned.drop(columns=["index"])

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_cols}")

    cleaned = cleaned[REQUIRED_COLUMNS].copy()

    for col in ("district", "city"):
        cleaned[col] = cleaned[col].where(cleaned[col].notna(), pd.NA)
        mask = cleaned[col].notna()
        cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
        cleaned[col] = cleaned[col].replace("", pd.NA)

    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)
    cleaned = cleaned.drop_duplicates()

    cleaned = cleaned[
        cleaned["price"].between(opts["min_price"], opts["max_price"])
        & cleaned["bed_rooms"].between(opts["min_rooms"], opts["max_rooms"])
        & cleaned["bath_rooms"].between(opts["min_rooms"], opts["max_rooms"])
        & cleaned["carport"].between(opts["min_carport"], opts["max_carport"])
        & cleaned["land_area"].between(opts["min_area"], opts["max_area"])
        & cleaned["building_area"].between(opts["min_area"], opts["max_area"])
    ].copy()

    for col in ("price", "land_area", "building_area"):
        cleaned[col] = cleaned[col].astype(float)
    for col in ("bed_rooms", "bath_rooms", "carport"):
        cleaned[col] = cleaned[col].astype(int)
    for col in ("district", "city"):
        cleaned[col] = cleaned[col].astype(str)

    return cleaned.reset_index(drop=True)


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validasi DataFrame terhadap skema Pandera."""
    return SCHEMA.validate(df, lazy=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)

    cfg = {**DEFAULT_CLEAN_CFG, **load_params(args.params).get("clean", {})}
    raw_df = pd.read_csv(cfg["raw_path"])
    cleaned = clean_data(raw_df, cfg)
    validated = validate_data(cleaned)

    out_path = Path(cfg["clean_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_csv(out_path, index=False)
    print(
        f"Cleaning & validasi selesai: {len(raw_df)} -> {len(validated)} baris "
        f"tersimpan di {out_path}"
    )


if __name__ == "__main__":
    main()
