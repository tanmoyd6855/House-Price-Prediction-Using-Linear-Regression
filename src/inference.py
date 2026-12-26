"""Input contract, batch inference, conformal bounds and drift checks."""

from typing import List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy.stats import ks_2samp

from src.data.prepare import FEATURES
from src.models.core import explain, interval, predict
from src.paths import METRICS, MODEL, digest, read_json


class Property(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    location: str = Field(min_length=1, max_length=100, examples=["Whitefield"])
    total_sqft: float = Field(ge=300, le=10000, examples=[1350])
    bhk: int = Field(ge=1, le=10, examples=[3])
    bath: Optional[int] = Field(None, ge=1, le=12, examples=[2])
    balcony: Optional[int] = Field(None, ge=0, le=3, examples=[1])
    area_type: Literal["Super built-up Area", "Built-up Area", "Plot Area", "Carpet Area"] = (
        "Super built-up Area"
    )

    @field_validator("location")
    @classmethod
    def tidy(cls, value):
        if not any(c.isalpha() for c in value) or value.startswith(("=", "+", "-", "@")):
            raise ValueError("Enter a neighbourhood name")
        return " ".join(value.split()).title()

    @field_validator("total_sqft", "bhk", "bath", "balcony", mode="before")
    @classmethod
    def numeric(cls, value):
        if isinstance(value, bool):
            raise ValueError("Use a number")
        return value

    @model_validator(mode="after")
    def reasonable(self):
        if self.total_sqft < 150 * self.bhk:
            raise ValueError("Enter at least 150 square feet per bedroom")
        return self


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    properties: List[Property] = Field(min_length=1, max_length=200)


def load_model():
    if not MODEL.exists():
        raise FileNotFoundError("Run python -m src.models.train_models first")
    expected = read_json(METRICS / "manifest.json")
    if digest(MODEL) != expected["pipeline_sha256"]:
        raise RuntimeError("Model and manifest disagree. Restore a matching trusted run.")
    # Only load trusted local project artifacts. The digest detects mix-ups, not malicious edits.
    model = joblib.load(MODEL)
    if model.metadata_ != read_json(METRICS / "final_model_report.json"):
        raise RuntimeError("Model metadata mismatch. Restart after restoring a complete run.")
    return model


def as_frame(values):
    df = pd.DataFrame([v.model_dump() for v in values], columns=FEATURES)
    return df.astype({"bath": "float64", "balcony": "float64"})


def estimate(model, values):
    points = predict(model, as_frame(values))
    low, high = interval(points, model.metadata_["conformal_q"])
    results = []
    for prop, point, left, right in zip(values, points, low, high):
        n = model.locations_.get(prop.location, 0)
        alerts = []
        if not n:
            alerts.append("Unseen location. The model used its citywide location fallback.")
        elif n < 10:
            alerts.append(f"Only {n} fitting records for this neighbourhood.")
        if prop.total_sqft > 3500 or prop.bhk >= 6:
            alerts.append("Large properties are uncommon in the training data.")
        if point <= 0:
            alerts.append("Outside the supported price range. Treat this estimate as unreliable.")
        results.append(
            dict(
                property=prop.model_dump(),
                price_lakh=round(float(point), 2),
                lower_lakh=round(float(left), 2),
                upper_lakh=round(float(right), 2),
                price_inr=round(float(point) * 100000),
                location_records=n,
                warnings=alerts,
                version=model.metadata_["version"],
            )
        )
    return results


def breakdown(model, value):
    grouped, base = explain(model, as_frame([value]))
    effects = grouped.iloc[0].to_dict()
    raw = base + sum(effects.values())
    return dict(
        base_lakh=base, effects_lakh=effects, raw_lakh=raw, price_lakh=round(max(raw, 0), 2)
    )


def monitor(model, rows):
    counts = len(rows)
    stats = {
        "observations": counts,
        "window": 500,
        "minimum": 30,
        "status": "collecting",
        "features": {},
    }
    if not rows:
        return stats
    data = {
        "bhk": [v["property"]["bhk"] for v in rows],
        "total_sqft": [v["property"]["total_sqft"] for v in rows],
        "estimate": [v["price_lakh"] for v in rows],
    }
    stats["mean_prediction_lakh"] = float(np.mean(data["estimate"]))
    stats["unseen_share"] = float(np.mean([v["location_records"] == 0 for v in rows]))
    if counts >= 30:
        for key, values in data.items():
            ks = float(ks_2samp(model.reference_[key], values, method="asymp").statistic)
            stats["features"][key] = dict(ks=round(ks, 4), alert=ks > 0.2)
        alert = any(v["alert"] for v in stats["features"].values()) or stats["unseen_share"] > 0.1
        stats["status"] = "review" if alert else "stable"
    return stats
