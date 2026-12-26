"""Row-local rules only. Learned transformations live in the fitted pipeline."""

import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.verify_dataset import verify
from src.paths import CLEAN, RAW, digest, write_json

FEATURES = ["location", "total_sqft", "bhk", "bath", "balcony", "area_type"]
TYPES = ["Super built-up Area", "Built-up Area", "Plot Area", "Carpet Area"]


def sqft(raw):
    """Accept square feet or the midpoint of a quoted range. Skip ambiguous units."""
    text = str(raw).strip().replace(",", "")
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?", text)
    if not match:
        return np.nan
    lo, hi = match.groups()
    return (float(lo) + float(hi or lo)) / 2


def clean(frame):
    missing = {"location", "price", "total_sqft"} - set(frame)
    if missing or not ({"bhk", "size"} & set(frame)):
        raise ValueError("Expected location, price (lakhs), total_sqft and bhk or size")
    data = pd.DataFrame(index=frame.index)
    data["location"] = (
        frame.location.fillna("")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )
    data["total_sqft"] = frame.total_sqft.map(sqft)
    data["bhk"] = pd.to_numeric(
        frame["bhk"]
        if "bhk" in frame
        else frame["size"].astype(str).str.extract(r"^\s*(\d+)", expand=False),
        errors="coerce",
    )
    for col in ["bath", "balcony", "price"]:
        data[col] = pd.to_numeric(frame.get(col, np.nan), errors="coerce")
    types = frame.get("area_type", pd.Series(TYPES[0], index=frame.index))
    mapping = {s.lower(): s for s in TYPES}
    data["area_type"] = (
        types.fillna(TYPES[0])
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .map(mapping)
    )
    data = data[FEATURES + ["price"]]
    valid = (
        data.location.str.len().between(1, 100)
        & data.area_type.notna()
        & data.total_sqft.between(300, 10000)
        & data.bhk.isin(range(1, 11))
        & (data.total_sqft >= 150 * data.bhk)
        & (data.bath.isna() | data.bath.isin(range(1, 13)))
        & (data.balcony.isna() | data.balcony.isin(range(0, 4)))
        & (data.price > 0)
        & np.isfinite(data.price)
    )
    out = data.loc[valid].drop_duplicates().reset_index(drop=True)
    if out.empty:
        raise ValueError("No valid rows. Check the dataset schema and units.")
    out["bhk"] = out.bhk.astype(int)
    report = dict(
        raw_rows=len(data),
        invalid_or_outside_scope=int((~valid).sum()),
        duplicates=int(valid.sum() - len(out)),
        retained=len(out),
        locations=int(out.location.nunique()),
        missing=out.isna().sum().to_dict(),
    )
    return out, report


def prepare():
    data, report = clean(verify())
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(CLEAN, index=False)
    write_json(
        CLEAN.with_name("cleaning_report.json"),
        dict(report, source_sha256=digest(RAW), cleaned_sha256=digest(CLEAN)),
    )
    print(report)


if __name__ == "__main__":
    prepare()
