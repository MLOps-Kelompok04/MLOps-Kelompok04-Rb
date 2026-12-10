"""Pembaca konfigurasi params.yaml."""
from pathlib import Path

import yaml


def load_params(path: str | Path = "params.yaml") -> dict:
    """Muat file konfigurasi YAML sebagai dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
