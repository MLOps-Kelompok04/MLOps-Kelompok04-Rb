"""Unit test untuk modul data, validasi Pandera, dan split (peran A)."""
from pathlib import Path

import pandas as pd
import pytest

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa

from src.data.clean_validate import REQUIRED_COLUMNS, clean_data, validate_data
from src.data.config import load_params
from src.data.split import split_and_simulate

FIXTURE_PATH = Path("tests/fixtures/jakarta_house_sample.csv")


def _sample_valid_df(n: int = 30) -> pd.DataFrame:
    cities = [
        "Jakarta Selatan",
        "Jakarta Pusat",
        "Jakarta Barat",
        "Jakarta Timur",
        "Jakarta Utara",
    ]
    rows = []
    for i in range(n):
        rows.append(
            {
                "index": i + 1,
                "price": float(1_500_000_000 + i * 100_000_000),
                "district": f"Kecamatan {i % 6}",
                "city": cities[i % len(cities)],
                "bed_rooms": 3 + (i % 3),
                "bath_rooms": 2 + (i % 2),
                "carport": i % 3,
                "land_area": float(90 + i * 5),
                "building_area": float(110 + i * 6),
            }
        )
    return pd.DataFrame(rows)


def test_load_params_reads_yaml():
    params = load_params("params.yaml")
    assert "clean" in params
    assert "split" in params
    assert "train" in params
    assert "promotion" in params


def test_clean_data_removes_dirty_rows_and_duplicates():
    df = _sample_valid_df(10)
    duplicate = df.iloc[[0]].copy()
    duplicate["index"] = 999  # index berbeda tetap dianggap duplikat setelah drop index
    bad_price = df.iloc[[1]].copy()
    bad_price["price"] = 1_850_000  # outlier terlalu murah
    bad_room = df.iloc[[2]].copy()
    bad_room["bed_rooms"] = 0
    bad_nan = df.iloc[[3]].copy()
    bad_nan["land_area"] = None

    raw = pd.concat([df, duplicate, bad_price, bad_room, bad_nan], ignore_index=True)
    cleaned = clean_data(raw)

    assert "index" not in cleaned.columns
    assert list(cleaned.columns) == REQUIRED_COLUMNS
    assert len(cleaned) == 10
    assert (cleaned["bed_rooms"] >= 1).all()


def test_validate_data_accepts_valid_dataframe():
    cleaned = clean_data(_sample_valid_df(10))
    validated = validate_data(cleaned)
    assert len(validated) == 10


@pytest.mark.parametrize(
    "col,bad_value",
    [
        ("price", -100.0),
        ("price", 1e6),
        ("land_area", 0.0),
        ("building_area", -5.0),
        ("bed_rooms", 0),
        ("bath_rooms", 25),
        ("carport", -1),
        ("city", ""),
        ("district", None),
    ],
)
def test_validate_data_rejects_bad_rows(col, bad_value):
    cleaned = clean_data(_sample_valid_df(5))
    cleaned.loc[0, col] = bad_value
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        validate_data(cleaned)


def test_split_sizes_and_reproducibility():
    cleaned = clean_data(_sample_valid_df(50))
    cfg = load_params("params.yaml")["split"]

    first = split_and_simulate(cleaned, cfg)
    second = split_and_simulate(cleaned, cfg)

    assert len(first["new_batch"]) == 10  # 20% dari 50
    hist_total = len(first["train"]) + len(first["val"]) + len(first["test"])
    assert hist_total == 40  # 80% historis
    assert len(first["train"]) == 24  # 60% dari 40
    assert len(first["val"]) == 8  # 20% dari 40
    assert len(first["test"]) == 8  # 20% dari 40

    for key in ("train", "val", "test", "new_batch"):
        pd.testing.assert_frame_equal(first[key], second[key])


def test_fixture_pipeline_end_to_end():
    raw_df = pd.read_csv(FIXTURE_PATH)
    params = load_params("params.yaml")
    cleaned = clean_data(raw_df, params["clean"])
    validated = validate_data(cleaned)
    parts = split_and_simulate(validated, params["split"])

    assert len(validated) == 200  # 4 baris kotor/duplikat dari 204 dibuang
    assert len(parts["new_batch"]) == 40
    assert len(parts["train"]) + len(parts["val"]) + len(parts["test"]) == 160
    assert parts["new_batch"]["price"].mean() > parts["train"]["price"].mean()
