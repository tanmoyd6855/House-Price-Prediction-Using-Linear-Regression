import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.data.prepare import FEATURES, clean, sqft
from src.data.verify_dataset import verify
from src.inference import load_model
from src.models.core import (
    calibrate,
    explain,
    groups,
    interval,
    partition,
    pipeline,
    predict,
    scores,
)
from src.paths import CLEAN, METRICS, ROOT, read_json


@pytest.mark.parametrize("text,value", [("1200-1400", 1300), ("1,230.5", 1230.5), (" 970 ", 970)])
def test_parse(text, value):
    assert sqft(text) == value


def test_unclear_units():
    assert np.isnan(sqft("90 Sq. Meter"))


def test_raw_to_processed():
    frame, report = clean(verify())
    pd.testing.assert_frame_equal(frame, pd.read_csv(CLEAN), check_dtype=False)
    assert (
        report["retained"] + report["invalid_or_outside_scope"] + report["duplicates"]
        == report["raw_rows"]
    )
    assert not frame.duplicated().any()


def test_legacy_clean_file_and_target_leakage():
    source = pd.DataFrame(
        dict(
            location=["whitefield", "Whitefield ", "A city"],
            bhk=[3, 3, 8],
            total_sqft=[1600, 1600, 400],
            price=[100, 100, 900],
            price_per_sqft=[6231, 6231, 42],
        )
    )
    result, _ = clean(source)
    assert len(result) == 1 and list(result) == FEATURES + ["price"]
    assert result.iloc[0].location == "Whitefield"


def test_groups_disjoint():
    frame = pd.read_csv(CLEAN)
    pieces = partition(frame)
    g = groups(frame)
    assert np.array_equal(np.sort(np.concatenate(pieces)), np.arange(len(frame)))
    for i, block in enumerate(pieces):
        for other in pieces[i + 1 :]:
            assert not np.intersect1d(g[block], g[other]).size
    assert abs(len(pieces[0]) / len(frame) - 0.7) < 0.01


def test_finite_sample_rank_and_floor():
    p = np.full(19, 100.0)
    assert calibrate(p + np.arange(1, 20), p) == pytest.approx(0.18)
    low, high = interval(np.array([2.0, 100.0]), 0.5)
    assert list(low) == [0.0, 50.0] and list(high) == [12.0, 150.0]
    with pytest.raises(ValueError):
        calibrate(np.ones(2), np.ones(2))


def test_linear_explanation():
    data = pd.read_csv(CLEAN).iloc[:150]
    X = data[FEATURES]
    estimator = pipeline(LinearRegression()).fit(X, data.price)
    estimator.explanation_background_ = estimator[:-1].transform(X.iloc[:20])
    effect, base = explain(estimator, X.iloc[:3])
    np.testing.assert_allclose(base + effect.sum(axis=1), estimator.predict(X.iloc[:3]))


def test_reproduce_held_out_metrics():
    model = load_model()
    meta = model.metadata_
    rows = pd.read_csv(METRICS / "test_predictions.csv")
    yhat = predict(model, rows[FEATURES])
    np.testing.assert_allclose(yhat, rows.prediction, rtol=1e-5)
    for key, value in scores(rows.price, yhat).items():
        assert value == pytest.approx(meta["test"][key], rel=1e-5)
    assert rows.covered.mean() == pytest.approx(meta["test"]["coverage"])
    assert len(rows) == meta["splits"]["test"]
    table = pd.read_csv(METRICS / "validation_model_comparison.csv")
    assert len(table) == 5
    assert table.loc[table.validation_rmse.idxmin(), "model"] == meta["model"]
    assert read_json(ROOT / "runs" / meta["version"] / "manifest.json") == read_json(
        METRICS / "manifest.json"
    )


def test_restore_rejects_path_traversal():
    from src.models.restore import activate

    with pytest.raises(ValueError):
        activate("../invalid")
