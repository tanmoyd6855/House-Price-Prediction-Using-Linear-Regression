"""Part 4. Holdout diagnostics, local and global SHAP, historical neighbourhoods."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.core import SEED, explain
from src.paths import write_json

INK, TEAL, GOLD = "#152f40", "#047c72", "#c75732"


def reports(run, model, table, frame, test, point, low, high):
    figs = run / "figures"
    figs.mkdir()
    data = frame.iloc[test].copy()
    data["prediction"] = point
    data["residual"] = data.price - point
    data["abs_error"] = data.residual.abs()
    data["sq_error"] = data.residual**2
    data["lower"], data["upper"] = low, high
    data["covered"] = (low <= data.price) & (data.price <= high)
    data["size_band"] = pd.cut(
        data.total_sqft,
        [0, 1000, 1500, 2500, 10000],
        labels=["Up to 1,000", "1,001–1,500", "1,501–2,500", "Above 2,500"],
    )
    data["price_band"] = pd.cut(
        data.price,
        [0, 50, 100, 200, 500, np.inf],
        labels=["Up to 50", "50–100", "100–200", "200–500", "Above 500"],
    )
    data.to_csv(run / "test_predictions.csv", index_label="clean_index")
    for col in ["location", "size_band", "price_band", "bhk"]:
        stats = data.groupby(col, observed=True).agg(
            n=("price", "size"),
            mae=("abs_error", "mean"),
            mse=("sq_error", "mean"),
            bias=("residual", "mean"),
            coverage=("covered", "mean"),
        )
        stats["rmse"] = np.sqrt(stats.pop("mse"))
        stats.sort_values("n", ascending=False).to_csv(run / ("error_by_" + col + ".csv"))
    # Descriptive statistics are computed after model evaluation and never fed to it.
    market = (
        frame.assign(rate=frame.price * 100000 / frame.total_sqft)
        .groupby("location")
        .agg(
            listings=("price", "size"),
            median_lakh=("price", "median"),
            median_sqft=("total_sqft", "median"),
            median_rate=("rate", "median"),
            q25=("price", lambda s: s.quantile(0.25)),
            q75=("price", lambda s: s.quantile(0.75)),
        )
        .sort_values("listings", ascending=False)
    )
    market.round(2).to_csv(run / "market.csv")
    sample = data.sample(n=min(160, len(data)), random_state=SEED)
    vals, base = explain(model, sample)
    imp = vals.abs().mean().sort_values(ascending=False).rename("mean_abs_shap_lakh")
    imp.to_csv(run / "importance.csv", index_label="feature")
    write_json(
        run / "example_explanation.json",
        dict(
            base_lakh=base,
            property=json.loads(sample.iloc[0][model.metadata_["features"]].to_json()),
            contributions_lakh=vals.iloc[0].to_dict(),
            raw_lakh=float(base + vals.iloc[0].sum()),
            sample_size=len(sample),
        ),
    )
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a7b8bc",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    axes[0].scatter(data.price, point, color=TEAL, s=10, alpha=0.5, edgecolors="none")
    end = max(data.price.max(), point.max())
    axes[0].plot([0, end], [0, end], ls="--", color=GOLD)
    axes[0].set(
        xlabel="Recorded price (lakh)", ylabel="Estimate (lakh)", title="Held-out properties"
    )
    axes[1].scatter(point, data.residual, color=TEAL, s=10, alpha=0.5, edgecolors="none")
    axes[1].axhline(0, ls="--", color=GOLD)
    axes[1].set(
        xlabel="Estimate (lakh)",
        ylabel="Recorded minus estimated (lakh)",
        title="Residuals by estimate",
    )
    fig.savefig(figs / "test_diagnostics.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, series, name in [
        (axes[0], table.set_index("model").validation_rmse, "Validation RMSE"),
        (axes[1], imp, "Mean absolute SHAP value"),
    ]:
        bars = ax.barh(
            [s.replace("_", " ").title() if "_" in s else s for s in series.index],
            series,
            color=[TEAL] + [INK] * (len(series) - 1),
            height=0.58,
        )
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.2f", padding=5)
        ax.set(xlabel="INR lakh", title=name, xlim=(0, max(0.1, series.max() * 1.32)))
    fig.savefig(figs / "comparison_and_shap.png", dpi=150)
    plt.close(fig)
