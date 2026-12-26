"""Paths resolve from the project, independent of the terminal's working directory."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/Bengaluru_House_Data.csv"
CLEAN = ROOT / "data/processed/cleaned_house_data.csv"
MODEL = ROOT / "models/best_house_price_model.pkl"
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"


def digest(path):
    with path.open("rb") as source:
        return hashlib.sha256(source.read()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
