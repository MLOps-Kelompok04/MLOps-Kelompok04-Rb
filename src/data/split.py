"""Pembagian data historis (train/val/test) dan simulasi batch bulan depan (K1).

Jalankan dari root repo:
    python -m src.data.split
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.config import load_params

DEFAULT_SPLIT_CFG = {
    "clean_path": "data/processed/clean.csv",
    "processed_dir": "data/processed",
    "new_batch_path": "data/new_batch/new_batch.csv",
    "random_state": 42,
    "new_batch_ratio": 0.20,
    "train_ratio": 0.60,
    "val_ratio": 0.20,
    "test_ratio": 0.20,
    "favored_cities": ["Jakarta Selatan", "Jakarta Pusat"],
    "favored_weight": 2.5,
    "price_shift": 0.25,
}


def split_and_simulate(
    df: pd.DataFrame, cfg: dict | None = None
) -> dict[str, pd.DataFrame]:
    """Pisahkan 20% batch baru dengan drift lalu bagi 80% historis (60/20/20)."""
    opts = {**DEFAULT_SPLIT_CFG, **(cfg or {})}
    rs = int(opts["random_state"])
    rng = np.random.default_rng(rs)

    n_total = len(df)
    n_new = max(1, round(n_total * float(opts["new_batch_ratio"])))

    favored = set(opts.get("favored_cities") or [])
    favored_weight = float(opts["favored_weight"])
    weights = np.where(df["city"].isin(favored), favored_weight, 1.0)
    probs = weights / weights.sum()

    new_pos = rng.choice(n_total, size=n_new, replace=False, p=probs)
    new_mask = np.zeros(n_total, dtype=bool)
    new_mask[new_pos] = True

    new_batch = df.iloc[new_mask].copy().reset_index(drop=True)
    new_batch["price"] = (
        new_batch["price"] * (1.0 + float(opts["price_shift"]))
    ).round(0)

    hist_df = df.iloc[~new_mask].copy().reset_index(drop=True)
    train_ratio = float(opts["train_ratio"])
    val_ratio = float(opts["val_ratio"])
    test_ratio = float(opts["test_ratio"])

    train_df, temp_df = train_test_split(
        hist_df,
        train_size=train_ratio,
        test_size=(val_ratio + test_ratio),
        random_state=rs,
    )
    val_share_of_temp = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_share_of_temp,
        random_state=rs,
    )

    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
        "new_batch": new_batch,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)

    cfg = {**DEFAULT_SPLIT_CFG, **load_params(args.params).get("split", {})}
    df = pd.read_csv(cfg["clean_path"])
    parts = split_and_simulate(df, cfg)

    proc_dir = Path(cfg["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        parts[name].to_csv(proc_dir / f"{name}.csv", index=False)

    new_batch_path = Path(cfg["new_batch_path"])
    new_batch_path.parent.mkdir(parents=True, exist_ok=True)
    parts["new_batch"].to_csv(new_batch_path, index=False)

    print(
        "Split selesai -> "
        f"train={len(parts['train'])}, val={len(parts['val'])}, "
        f"test={len(parts['test'])}, new_batch={len(parts['new_batch'])}"
    )


if __name__ == "__main__":
    main()
