# Verification record | 25 December 2026

The shipped model is version `20261225T150732292989Z`. The complete application was exercised locally on Linux x86-64. The figures below refer to this version. A later retraining run can differ slightly across hardware.

| Check | Result |
|---|---|
| Source notebook | Byte-identical to the GitHub notebook, Git blob `4a8bbfcce839fc72ec7e84dac2985a8d272b2d4e` |
| Dataset | 13,320 raw records and 12,381 retained. Input schema, examples and missing counts checked against the notebook. |
| Model development | Five families, 26 settings, three cross-validation folds, Extra Trees chosen by validation RMSE |
| Independent rebuild | A separate clean build from the raw CSV selected the same winner and reproduced test metrics to floating-point precision. |
| Reduced search | Separate Python 3.12 run completed with one setting per model. The active full model was preserved. |
| Restoration | Loaded a complete versioned run with its model digest and matching reports. |
| Python 3.9.25 and 3.12.16 | 34 tests passed on each with a test PostgreSQL server enabled. Dependency checks passed. |
| Data stores | Temporary SQLite files and an isolated PostgreSQL 16.2 database tested with real inserts and reads. |
| Dashboard | Headless Chromium exercised the default estimate, SHAP explanation, comparison, neighbourhood chart, CSV upload, performance, drivers and history. A 390-pixel-wide view was inspected. Desktop captures are in [screenshots](screenshots/). |
| Startup | Started the API and dashboard from the Python launcher, checked health and stopped both processes. |
| Deployment files | Docker Compose v2.39.4 parsed and validated all three services. The Docker daemon was unavailable. No image build, hosted CI run or cloud deployment was performed. |
| Windows | Checked Windows x64 Python 3.12 wheel resolution. The Windows batch wrapper has not been run natively. |
| Installer repair | Reproduced the version exclusion using pip. Ran the setup helper on Linux with Python 3.9.7 and pip 25.3 from a project path containing spaces. The private runtime was Python 3.12.13. Both application services passed a first and repeat health check. The original virtual environment retained only pip and setuptools. |

## Repeat verification

From the extracted root, run `python -m pytest -q` with the project interpreter. Expect 33 passed and one skipped with no PostgreSQL test URI. Set `TEST_POSTGRES_URL` to a disposable PostgreSQL database and run the suite again to exercise all 34. See [deployment notes](DEPLOYMENT.md).

Run `python scripts/start.py --check` to test service health without leaving servers running. For detailed outputs, inspect [test metrics](../reports/metrics/final_test_metrics.csv), [prediction rows](../reports/metrics/test_predictions.csv) and the [active manifest](../reports/metrics/manifest.json).

[Python 3.9 packages](python39-linux.txt) · [Python 3.12 packages](python312-linux.txt). These are Linux environment snapshots for audit. Use the root [requirements file](../requirements.txt) on Windows so the platform-specific XGBoost dependency is selected correctly.
