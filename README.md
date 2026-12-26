# Nivasa | Bengaluru House Price Prediction

A local machine learning project by **Tanmoy Dhar**. Estimate a home's historical price, compare two properties, and see how size, area type and location influence the model. The project extends my [linear regression notebook](notebooks/data-Copy3.ipynb) into a tested application with a saved model, FastAPI service and Streamlit dashboard.

![The working estimator showing a 1,350 sq ft Whitefield home](docs/screenshots/estimate.png)

## Start here on Windows

1. Extract the ZIP to a **new folder** such as `C:\Projects\real-estate-price-intelligence`. Leave your earlier project untouched. Keep all folders together.
2. Double-click **`Start-Windows.cmd`**. Leave the terminal open. Internet is needed on the first launch. The launcher checks the exact Python version and chooses a compatible 64-bit interpreter. If necessary, it uses uv to download Python 3.12 privately into `.nivasa` and installs the application in `.nivasa\env`. The original Python installation, `.venv`, model and data stay in place. No retraining is required.
3. Open [the dashboard](http://127.0.0.1:8501) and [the API explorer](http://127.0.0.1:8000/docs). The example is read-only. Click **Estimate price** to add a history record, then **Explain this estimate** to see local contributions.
4. Use **Compare homes** to compare Whitefield with Hebbal. Upload [homes.csv](examples/homes.csv) under **Batch estimates**, download the results, and open **History & drift**. This walkthrough creates seven records in a fresh session.
5. Press **Ctrl+C** in the terminal to stop both services. Browser reloads start a new UI session. Download your session history before reloading.

### Why the previous installer stopped on Python 3.9.7

[Streamlit 1.50.0 on PyPI](https://pypi.org/project/streamlit/1.50.0/) explicitly excludes Python 3.9.7. Python 3.9.25 passed the original test suite, but a general 3.9 check missed the exception. The launcher now tests the full version before installing. Keep the Streamlit version pinned. If the private runtime download is blocked, install 64-bit CPython 3.12 using the Python launcher option and run the corrected launcher again.

### VS Code and PowerShell

Open the extracted project folder that contains `requirements.txt`. If using the repair ZIP, place both files together in that folder and replace the original launcher. Open a new PowerShell terminal there. This command is equivalent to a double-click.

```powershell
.\Start-Windows.cmd
```

After installation, choose `.nivasa\env\Scripts\python.exe` under **Python → Select Interpreter**. To check both services without leaving them running, stop the existing session and use `.\Start-Windows.cmd --check`.

### Optional manual installation with Python 3.12

Use this approach only for a fresh installation with 64-bit Python 3.12 available. Start in the folder containing `requirements.txt`.

```powershell
py -3.12 -m venv .nivasa\env
$python = '.\.nivasa\env\Scripts\python.exe'
& $python -m pip install --upgrade "pip<26"
& $python -m pip install --only-binary=:all: -r requirements.txt
& $python -m pip check
& $python scripts\start.py
```

For separate server logs, stop the launcher first. Run each command in a different terminal at the same folder.

```powershell
.\.nivasa\env\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
.\.nivasa\env\Scripts\python.exe -m streamlit run app\dashboard.py --server.address 127.0.0.1 --server.port 8501
```

## Problem and scope

Homes with the same bedroom count can differ substantially in price. A useful tool lets someone compare similar listings, see which inputs change the model estimate, and judge the uncertainty against past errors. Nivasa uses an archived Bengaluru dataset. It cannot establish the value of a property today. There is no verified transaction date, current market feed, legal title check or inspection.

**Try this benchmark** — Whitefield, 1,350 sq ft, 3 BHK, two bathrooms, one balcony, Super built-up Area. The packaged model returns **₹75.04 lakh**, a 90% interval of **₹39.55–110.52 lakh**, and approximately **₹5,558 per sq ft**. The historical median in Whitefield is ₹5,609 per sq ft across 508 records. The interval is wide because similar inputs can represent very different properties.

## Results

The search used `RandomizedSearchCV` with identical three-fold grouped splits for five model families. Lower RMSE wins. Amounts below use INR lakh, with ₹1 lakh = ₹100,000 and ₹1 crore = 100 lakh.

| Candidate | CV RMSE | Train RMSE | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|---:|---:|
| **Extra Trees** | **83.75** | 59.75 | 31.92 | **94.17** | **0.511** |
| Random Forest | 83.99 | 57.50 | 32.74 | 95.00 | 0.502 |
| LightGBM | 85.68 | 58.65 | 32.77 | 95.51 | 0.497 |
| XGBoost | 85.47 | 63.87 | 32.85 | 95.90 | 0.493 |
| Linear Regression | 89.01 | 82.28 | 40.07 | 99.28 | 0.456 |

The winner was refitted before calibration. The test results below come from **1,857 separately held-out properties**. Validation and test errors differ because the splits contain different properties, particularly large outliers.

| Test metric | Result |
|---|---:|
| Median absolute error | ₹13.01 lakh |
| Mean absolute error | ₹30.39 lakh |
| RMSE | ₹70.42 lakh |
| MSE | 4,959.22 lakh² |
| R² | 0.691 |
| Nominal 90% interval coverage | 1,674 of 1,857, or 90.15% |
| Mean interval width | ₹108.58 lakh |

**Where it struggles** — In the 39 test records above ₹5 crore, MAE reached ₹256.42 lakh and only 61.54% of intervals covered the price. In the 802 records priced above ₹50 lakh and up to ₹1 crore, MAE was ₹15.51 lakh. The overall R² is a regression statistic, not a percentage of correct predictions.

![Validation comparison and feature importance](reports/figures/comparison_and_shap.png)

[Model card and data source](docs/MODEL_CARD.md) · [Detailed comparison](reports/metrics/validation_model_comparison.csv) · [Residual plots](reports/figures/test_diagnostics.png) · [Individual test predictions](reports/metrics/test_predictions.csv)

## Architecture

```mermaid
flowchart TD
    A[Raw Bengaluru CSV] --> B[Clean and deduplicate]
    B --> C[Group property profiles]
    C --> D[Training folds and selection]
    C --> E[Calibration rows]
    C --> F[Held-out test rows]
    D --> G[Refit selected pipeline]
    G --> H[Calibrate intervals]
    E --> H
    H --> I[Evaluate and explain]
    F --> I
    I --> J[Versioned model and reports]
    J --> K[FastAPI]
    L[Streamlit] <-->|HTTP| K
    K <--> M[(SQLite or PostgreSQL)]
    K --> N[History and drift checks]
```

| Project area | Where to look |
|---|---|
| Original baseline | `notebooks/data-Copy3.ipynb`, archived and outside the app workflow |
| Parts 1–2 | `src/data/`, `data/raw/`, `data/processed/` |
| Parts 3–4 | `src/models/train_models.py`, `core.py`, `reporting.py` |
| Part 5 | `runs/`, `reports/experiments.csv`, `src/models/restore.py`, `src/inference.py` |
| Part 6 | `src/api.py`, `src/storage.py`, `.env.example` |
| Part 7 | `app/dashboard.py`, local SVG artwork, CSS, Streamlit and Plotly |
| Part 8 | `tests/`, `scripts/`, Dockerfile, Compose, GitHub Actions |
| Part 9 | [Portfolio and interview guide](docs/PORTFOLIO.md), [screenshots](docs/screenshots/) |

## Verify, retrain and restore

Run these PowerShell commands from the project root. Standard tests create their own temporary SQLite file. A separate PostgreSQL test is skipped unless `TEST_POSTGRES_URL` names an isolated test database.

```powershell
$python = '.\.nivasa\env\Scripts\python.exe'
& $python -m src.data.verify_dataset
& $python -m pytest -q
& $python scripts\start.py --check
```

To rebuild from raw data, stop the servers first. The following commands regenerate the processed CSV and write a new version, updated charts and an active pipeline. Start the services again to load it.

```powershell
& $python -m src.data.prepare
& $python -m src.models.train_models
& $python -m pytest -q
& $python scripts\start.py
```

If you have your own Part 2 CSV, put it alongside the bundled file under a different name and run `& $python -m src.models.train_models --input .\data\processed\my_house_data.csv`. See [the input contract](docs/MODEL_CARD.md). The `--quick` option exercises all five families with a reduced search and also replaces the active model. Use it in a separate copy or restore the full version afterwards.

```powershell
Get-ChildItem .\runs -Directory
& $python -m src.models.restore 20261225T150732292989Z
```

Training uses scikit-learn, XGBoost, LightGBM, NumPy, pandas and SHAP on CPU. JSON, CSV and timestamped artifact folders preserve the search history. The runtime reads a trusted local joblib file and checks its digest. Never replace it with an untrusted pickle. The dashboard sends requests to FastAPI and does no training.

## Services and deployment

- [API requests, schemas, database and monitoring](docs/API.md)
- [Docker, PostgreSQL, Railway and continuous integration](docs/DEPLOYMENT.md)
- [Verification record and platform limits](docs/VERIFICATION.md)
- [Application screenshots](docs/screenshots/estimate.png) · [Neighbourhood analysis](docs/screenshots/areas.png) · [Performance](docs/screenshots/performance.png) · [Explainability](docs/screenshots/drivers.png) · [History](docs/screenshots/history.png)

## Troubleshooting

| Symptom | What to do |
|---|---|
| Python opens a path inside Microsoft VS Code | Open the extracted project folder. Run `Get-Location` and confirm `Test-Path .\requirements.txt` returns `True`. |
| A module from the old training script is still requested | Check `Resolve-Path .\src\models\train_models.py`. Use the fresh copy and its own `.nivasa`. Avoid merging the old environment or scripts. |
| Missing modules or interpreter mismatch | Run `.\.nivasa\env\Scripts\python.exe -m pip install -r requirements.txt` and `.\.nivasa\env\Scripts\python.exe -m pip check`. |
| Windows path or wheel error | Extract to a short local path. Use 64-bit CPython 3.12. For a missing MSVC runtime DLL, install the [Microsoft x64 redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). |
| Port occupied or API unavailable | Close any previous launcher, check `http://127.0.0.1:8000/health` and read the API log. Use the same `API_KEY` in both services. |
| Database error | For local SQLite, leave `DATABASE_URL` blank and ensure the folder is writable. A configured but unavailable PostgreSQL service produces an error so records do not silently switch databases. |
| Manifest mismatch | Stop both services, restore a complete trusted run, then restart. Rebuild containers after changing model files. |

## Further work

A useful next experiment would collect timestamped sales, evaluate on a later period and add verified distance-to-transit and building-age features. Larger high-value samples could support separate interval calibration and more reliable evaluation of luxury properties.
