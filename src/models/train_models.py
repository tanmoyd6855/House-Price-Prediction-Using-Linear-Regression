"""Part 3. Run with python -m src.models.train_models from the project root."""

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from xgboost import XGBRegressor

from src.data.prepare import FEATURES, clean, prepare
from src.models.core import (
    ALPHA,
    SEED,
    calibrate,
    groups,
    interval,
    partition,
    pipeline,
    predict,
    scores,
)
from src.models.restore import activate
from src.paths import CLEAN, REPORTS, ROOT, digest, write_json


def candidates(quick):
    parallel = dict(n_jobs=2, random_state=SEED)
    trees = [30] if quick else [140, 240]
    forest = dict(
        n_estimators=trees,
        max_depth=[10, 16, None],
        min_samples_leaf=[1, 2, 4, 7],
        max_features=[0.75, 1.0],
    )
    boosting = dict(
        n_estimators=trees,
        learning_rate=[0.035, 0.06, 0.1],
        colsample_bytree=[0.8, 1.0],
        reg_lambda=[1, 5, 15],
    )
    return [
        ("Linear Regression", LinearRegression(), dict(fit_intercept=[True, False])),
        ("Random Forest", RandomForestRegressor(**parallel), forest),
        ("Extra Trees", ExtraTreesRegressor(**parallel), forest),
        (
            "XGBoost",
            XGBRegressor(**parallel, tree_method="hist"),
            dict(boosting, max_depth=[3, 5, 7], min_child_weight=[2, 6, 10]),
        ),
        (
            "LightGBM",
            LGBMRegressor(**parallel, verbosity=-1, deterministic=True, force_col_wise=True),
            dict(boosting, num_leaves=[12, 24, 40], min_child_samples=[8, 15, 25]),
        ),
    ]


def log(event, **kwargs):
    print(json.dumps(dict(event=event, **kwargs)), flush=True)


def fit(X, y, train, select, run_dir, quick):
    rows, best, lowest = [], None, float("inf")
    Xt, yt = X.iloc[train], y.iloc[train]
    splits = GroupKFold(n_splits=3).split(Xt, yt, groups(Xt))
    folds = list(splits)
    for name, model, space in candidates(quick):
        start = time.monotonic()
        size = 1 if quick else (2 if name == "Linear Regression" else 6)
        search = RandomizedSearchCV(
            pipeline(model),
            {"model__" + k: v for k, v in space.items()},
            n_iter=size,
            cv=folds,
            random_state=SEED,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(Xt, yt)
        candidate = search.best_estimator_
        train_score = scores(yt, predict(candidate, Xt))
        valid_score = scores(y.iloc[select], predict(candidate, X.iloc[select]))
        rows.append(
            dict(
                model=name,
                cv_rmse=-search.best_score_,
                **{"train_" + k: v for k, v in train_score.items()},
                **{"validation_" + k: v for k, v in valid_score.items()},
                seconds=round(time.monotonic() - start, 2),
                params=json.dumps(search.best_params_, sort_keys=True),
            )
        )
        pd.DataFrame(search.cv_results_).to_csv(
            run_dir / (name.replace(" ", "_") + "_cv.csv"), index=False
        )
        log("candidate", **rows[-1])
        if valid_score["rmse"] < lowest:
            best, lowest = clone(candidate), valid_score["rmse"]
    table = pd.DataFrame(rows).sort_values("validation_rmse")
    table.to_csv(run_dir / "validation_model_comparison.csv", index=False)
    return best, table


def train(path=CLEAN, quick=False):
    from src.models.reporting import reports

    if path == CLEAN and not path.is_file():
        prepare()
    frame, cleaning = clean(pd.read_csv(path))
    if len(frame) < 300 or len(np.unique(groups(frame))) < 100:
        raise ValueError("Expected at least 300 records and 100 distinct profiles")
    X, y = frame[FEATURES], frame.price
    tr, sel, cal, test = partition(X)
    now = datetime.now(timezone.utc)
    version = now.strftime("%Y%m%dT%H%M%S%fZ")
    run = ROOT / "runs" / version
    run.mkdir(parents=True)
    counts = dict(train=len(tr), selection=len(sel), calibration=len(cal), test=len(test))
    log("split", **counts)
    best, table = fit(X, y, tr, sel, run, quick)
    develop = np.concatenate([tr, sel])
    best.fit(X.iloc[develop], y.iloc[develop])
    best.explanation_background_ = best[:-1].transform(X.iloc[develop[:100]])
    q = calibrate(y.iloc[cal], predict(best, X.iloc[cal]))
    # The independent test partition first enters evaluation here.
    point = predict(best, X.iloc[test])
    low, high = interval(point, q)
    truth = y.iloc[test].to_numpy()
    metrics = dict(
        **scores(truth, point),
        coverage=float(((low <= truth) & (truth <= high)).mean()),
        mean_width=float((high - low).mean()),
        median_ae=float(np.median(abs(point - truth))),
    )
    summary = dict(
        version=version,
        trained_utc=now.isoformat(),
        model=str(table.iloc[0].model),
        params=json.loads(table.iloc[0].params),
        seed=SEED,
        quick=quick,
        rows=len(frame),
        splits=counts,
        sklearn=sklearn.__version__,
        python=sys.version.split()[0],
        input_sha256=digest(path),
        input_name=path.name,
        cleaning=cleaning,
        features=FEATURES,
        target="price",
        unit="INR lakh",
        test=metrics,
        nominal_coverage=1 - ALPHA,
        conformal_q=q,
    )
    pd.DataFrame([dict(model=summary["model"], **metrics)]).to_csv(
        run / "final_test_metrics.csv", index=False
    )
    log("test", **metrics, model=summary["model"])
    label = np.empty(len(frame), dtype=object)
    for idx, part in zip([tr, sel, cal, test], counts):
        label[idx] = part
    pd.DataFrame({"clean_index": np.arange(len(frame)), "partition": label}).to_csv(
        run / "split.csv", index=False
    )
    best.metadata_ = summary
    best.locations_ = X.iloc[develop].location.value_counts().to_dict()
    best.reference_ = {
        "total_sqft": X.iloc[develop].total_sqft.tolist(),
        "bhk": X.iloc[develop].bhk.tolist(),
        "estimate": predict(best, X.iloc[develop]).round(3).tolist(),
    }
    reports(run, best, table, frame, test, point, low, high)
    write_json(run / "final_model_report.json", summary)
    joblib.dump(best, run / "pipeline.pkl", compress=3)
    fingerprint = digest(run / "pipeline.pkl")
    write_json(run / "manifest.json", {"pipeline_sha256": fingerprint, "version": version})
    activate(version)
    ledger = REPORTS / "experiments.csv"
    with ledger.open("a", newline="", encoding="utf-8") as handle:
        row = dict(
            version=version,
            model=summary["model"],
            mode="quick" if quick else "full",
            data=summary["input_sha256"],
            validation_rmse=table.iloc[0].validation_rmse,
            **metrics,
            params=table.iloc[0].params,
        )
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    log("published_locally", run=version, sha256=fingerprint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=CLEAN, help="Cleaned CSV. Price in INR lakhs."
    )
    parser.add_argument(
        "--quick", action="store_true", help="One setting per family. Replaces active model."
    )
    args = parser.parse_args()
    train(args.input, args.quick)
