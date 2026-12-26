"""Reusable training and inference primitives. No code here reads test labels."""

import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, TargetEncoder

from src.data.prepare import FEATURES

SEED = 42
ALPHA = 0.10


def groups(X):
    return X[FEATURES].groupby(FEATURES, sort=False, dropna=False).ngroup().to_numpy()


def partition(X):
    """Cut a shuffled sequence of intact profiles near the requested row counts."""
    g = groups(X)
    sequence = np.random.default_rng(SEED).permutation(np.unique(g))
    cumulative = np.bincount(g)[sequence].cumsum()
    cuts = [1 + int(abs(cumulative - n * len(X)).argmin()) for n in (0.70, 0.775, 0.85)]
    return tuple(np.flatnonzero(np.isin(g, block)) for block in np.split(sequence, cuts))


def engineer(frame):
    X = frame[FEATURES].copy()
    X["sqft_per_bedroom"] = X.total_sqft / X.bhk
    X["bath_missing"] = X.bath.isna().astype(int)
    X["balcony_missing"] = X.balcony.isna().astype(int)
    return X


def pipeline(model):
    numeric = [
        "total_sqft",
        "bhk",
        "bath",
        "balcony",
        "sqft_per_bedroom",
        "bath_missing",
        "balcony_missing",
    ]
    transform = ColumnTransformer(
        [
            ("numbers", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
            ("area", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["area_type"]),
            # During fit_transform each training row uses an out-of-fold neighbourhood mean.
            (
                "place",
                TargetEncoder(target_type="continuous", smooth=8, cv=5, random_state=SEED),
                ["location"],
            ),
        ],
        verbose_feature_names_out=False,
    )
    # LightGBM validates column names at predict time. Preserve them for that estimator.
    if model.__class__.__name__ == "LGBMRegressor":
        transform.set_output(transform="pandas")
    return Pipeline(
        [
            ("features", FunctionTransformer(engineer, validate=False)),
            ("encode", transform),
            ("model", model),
        ]
    )


def scores(y, pred):
    return {
        k: float(v)
        for k, v in dict(
            mae=mean_absolute_error(y, pred),
            mse=mean_squared_error(y, pred),
            rmse=np.sqrt(mean_squared_error(y, pred)),
            r2=r2_score(y, pred),
        ).items()
    }


def predict(pipe, X):
    return np.maximum(0.0, np.asarray(pipe.predict(X), dtype=float))


def calibrate(y, pred):
    # The floor keeps the scale well-defined for unusually small point estimates.
    error = np.abs(np.asarray(y) - pred) / np.maximum(pred, 20.0)
    rank = math.ceil((len(error) + 1) * (1 - ALPHA))
    if rank > len(error):
        raise ValueError("Need more independent calibration examples")
    return float(np.sort(error)[rank - 1])


def interval(pred, q):
    radius = q * np.maximum(pred, 20.0)
    return np.maximum(pred - radius, 0.0), pred + radius


def explain(pipe, X):
    """Additive explanations in lakhs, grouped by the original model inputs."""
    import shap

    model = pipe.named_steps["model"]
    matrix = pipe[:-1].transform(X)
    columns = pipe.named_steps["encode"].get_feature_names_out()
    if hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, pipe.explanation_background_)
    else:
        explainer = shap.TreeExplainer(model)
    result = explainer(matrix)
    grouped = pd.DataFrame(result.values, columns=columns)
    area = [c for c in columns if c.startswith("area_type_")]
    grouped["area_type"] = grouped[area].sum(axis=1)
    grouped.drop(columns=area, inplace=True)
    base = np.asarray(result.base_values).reshape(-1)
    raw = grouped.sum(axis=1).to_numpy() + base
    if not np.allclose(raw, model.predict(matrix), rtol=1e-4, atol=0.01):
        raise RuntimeError("SHAP additivity check failed")
    return grouped, float(base[0])
