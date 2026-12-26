"""Verify the schema before doing any expensive work."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.paths import RAW, digest


def verify(source=RAW):
    if not source.is_file():
        raise FileNotFoundError(f"Place Bengaluru_House_Data.csv at {source}")
    frame = pd.read_csv(source)
    missing = {"location", "total_sqft", "size", "price", "bath"} - set(frame)
    if frame.empty or missing:
        raise ValueError(f"Empty dataset or missing required columns {sorted(missing)}")
    return frame


if __name__ == "__main__":
    data = verify()
    print(f"{len(data):,} rows, {data.shape[1]} columns\nSHA-256 {digest(RAW)}")
    print(data.isna().sum().to_string())
