"""Activate a complete, locally trusted training run while services are stopped."""

import argparse
import os
import re
import shutil

from src.paths import METRICS, MODEL, REPORTS, ROOT, digest, read_json


def activate(version):
    if not re.fullmatch(r"[0-9]{8}T[0-9]{12}Z", version):
        raise ValueError("Expected a run folder name from the runs directory")
    run = ROOT / "runs" / version
    manifest = read_json(run / "manifest.json")
    if (
        manifest["version"] != version
        or digest(run / "pipeline.pkl") != manifest["pipeline_sha256"]
    ):
        raise ValueError("The run failed the artifact integrity check")
    if read_json(run / "final_model_report.json")["version"] != version:
        raise ValueError("Report version mismatch")
    for filename in [
        "market.csv",
        "importance.csv",
        "validation_model_comparison.csv",
        "error_by_location.csv",
        "error_by_bhk.csv",
        "error_by_size_band.csv",
        "error_by_price_band.csv",
        "figures/test_diagnostics.png",
    ]:
        if not (run / filename).is_file():
            raise FileNotFoundError(filename)
    METRICS.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    for p in run.glob("*.csv"):
        if not p.name.endswith("_cv.csv") and p.name != "split.csv":
            shutil.copy2(p, METRICS / p.name)
    for p in run.glob("*.json"):
        shutil.copy2(p, METRICS / p.name)
    shutil.copytree(run / "figures", REPORTS / "figures", dirs_exist_ok=True)
    shutil.copy2(run / "pipeline.pkl", MODEL.with_suffix(".tmp"))
    os.replace(MODEL.with_suffix(".tmp"), MODEL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", help="Folder name in runs/")
    version = parser.parse_args().version
    activate(version)
    print("Active version", version)
