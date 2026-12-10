"""Preprocessing fitur untuk model harga rumah.

Semua langkah dibungkus ColumnTransformer yang nanti menjadi bagian dari satu
sklearn.Pipeline bersama model. Dengan begitu preprocessing ikut tersimpan di MLflow
dan API tidak perlu mengulang transformasi (mencegah training-serving skew).

Pilihan desain:
- luas tanah/bangunan sangat miring ke kanan -> log1p lalu standardisasi
- kamar dan carport -> standardisasi
- city (5 nilai) -> OneHotEncoder
- district (253 nilai) -> TargetEncoder (one-hot akan membuat 253 kolom).
  Kategori yang belum pernah dilihat saat training otomatis diberi rata-rata target.
"""
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
    TargetEncoder,
)

TARGET = "price"
AREA_FEATURES = ["land_area", "building_area"]
COUNT_FEATURES = ["bed_rooms", "bath_rooms", "carport"]
ONEHOT_FEATURES = ["city"]
TARGET_ENC_FEATURES = ["district"]
FEATURES = AREA_FEATURES + COUNT_FEATURES + ONEHOT_FEATURES + TARGET_ENC_FEATURES


def _target_encoder(random_state):
    """TargetEncoder yang reproduksibel di berbagai versi scikit-learn.

    scikit-learn >= 1.9 menghapus `random_state` dari TargetEncoder dan meminta
    generator cross-validation lewat argumen `cv`.
    """
    version = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
    if version >= (1, 9):
        cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
        return TargetEncoder(target_type="continuous", cv=cv)
    return TargetEncoder(target_type="continuous", random_state=random_state)


def build_preprocessor(random_state=42):
    """Bangun ColumnTransformer untuk seluruh fitur."""
    area = Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("area", area, AREA_FEATURES),
            ("count", StandardScaler(), COUNT_FEATURES),
            (
                "city",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ONEHOT_FEATURES,
            ),
            ("district", _target_encoder(random_state), TARGET_ENC_FEATURES),
        ]
    )
