# Using the prediction service

Start the project as described in [the README](../README.md). Interactive documentation is available at [Swagger UI](http://127.0.0.1:8000/docs) and [ReDoc](http://127.0.0.1:8000/redoc). The [OpenAPI snapshot](openapi.json) can also be imported into an API client.

## PowerShell walkthrough

Use a new PowerShell terminal in the project folder while the services are running. The default configuration needs no key. When using a configured key, supply `X-API-Key` through a secure environment variable.

```powershell
$base = 'http://127.0.0.1:8000'
$headers = @{'X-Session-ID' = 'demo-client'}
if ($env:API_KEY) { $headers['X-API-Key'] = $env:API_KEY }
Invoke-RestMethod "$base/health"

$home = @{
    location = 'Whitefield'
    total_sqft = 1350
    bhk = 3
    bath = 2
    balcony = 1
    area_type = 'Super built-up Area'
}
$body = $home | ConvertTo-Json
Invoke-RestMethod "$base/predict" -Method Post -Headers $headers -ContentType 'application/json' -Body $body
Invoke-RestMethod "$base/explain" -Method Post -Headers $headers -ContentType 'application/json' -Body $body

$homes = @(Import-Csv .\examples\homes.csv)
$batch = @{properties = $homes} | ConvertTo-Json -Depth 5
$result = Invoke-RestMethod "$base/batch-predict" -Method Post -Headers $headers -ContentType 'application/json' -Body $batch
$result.predictions | Select-Object price_lakh, lower_lakh, upper_lakh, price_inr
Invoke-RestMethod "$base/prediction-history?limit=10" -Headers $headers
Invoke-RestMethod "$base/monitor" -Headers $headers
```

## Routes

| Method | Route | Behaviour |
|---|---|---|
| GET | `/health` | Returns status, active version and database backend after checking connectivity. |
| GET | `/model-info` | Returns split counts, winning parameters, metrics, comparison, feature importance and segment errors. |
| GET | `/market` | Historical quartiles, medians and counts for areas with at least five records. |
| POST | `/preview` | One validated estimate without writing history. |
| POST | `/predict` | One estimate and a stored history record. |
| POST | `/batch-predict` | JSON object with a `properties` array of 1–200 homes. One transaction, input order preserved. |
| POST | `/explain` | Base value, signed local contributions, raw prediction and displayed estimate, all in lakhs. |
| GET | `/prediction-history` | Session records in reverse insertion order. Optional `limit` from 1 to 500, default 50. |
| GET | `/monitor` | Same-session monitoring for the active version using the most recent 500 estimates. |

The dashboard converts a UTF-8 CSV to JSON and accepts files up to 2 MB. For API clients, send JSON directly. See [input constraints](MODEL_CARD.md). Unknown keys are rejected. Leave optional fields out or supply null for unavailable bath and balcony counts. Omit `area_type` to use the default.

Example request for `/predict`

```json
{
  "location": "Whitefield",
  "total_sqft": 1350,
  "bhk": 3,
  "bath": 2,
  "balcony": 1,
  "area_type": "Super built-up Area"
}
```

The saved model returns `price_lakh` 75.04, `lower_lakh` 39.55, `upper_lakh` 110.52 and `price_inr` 7503532. Rupees are calculated before rounding the displayed lakhs. Each result includes the normalized property, warning list, fitting-record count for its location and model version. A 422 response identifies invalid fields, 401 indicates an API key mismatch, and 503 indicates unavailable storage. If the configured database is unreachable at startup the app stops before serving requests.

## Storage and monitoring

A blank `DATABASE_URL` selects SQLite at `var/predictions.sqlite3` or the location set in `SQLITE_PATH`. For PostgreSQL, set `DATABASE_URL` to a valid PostgreSQL URI. Each saved item stores its session, UTC timestamp, model version, submitted home and returned estimate. The application creates the table and index automatically. Provide a role with permissions to create them.

The server accepts `X-Session-ID` containing letters, digits, hyphens or underscores up to 80 characters. The default is `local`. The Streamlit client generates a fresh random identifier per browser session. Stored estimates persist after a tab closes, but a new session has a different identifier. Caller-supplied identifiers separate demo histories and do not implement user authentication. Use synthetic client identifiers and keep addresses and personal information out of the location field.

The monitor reports mean prediction and the proportion of unseen locations. At 30 observations, it compares bedroom count, floor area and estimated prices with the fitting reference using the two-sample Kolmogorov–Smirnov distance. Distance greater than 0.20 or unseen share greater than 10% triggers review. These are practical demonstration thresholds. A change can reflect the properties a visitor chose to compare. It does not measure predictive error or automatically retrain the model. Measuring performance drift requires independently observed sale prices.

## Run records

- `runs/<version>/` retains the fitted pipeline, parameter searches, fold scores, group split assignments, model metadata, hash, predictions and figures.
- `models/best_house_price_model.pkl` and `reports/` contain the current serving copy and reports. `reports/experiments.csv` tracks completed runs.
- The API emits JSON request timings with path, method, status and duration through the application logger. Training emits JSON for split sizes, candidate results and the active version. Neither service needs a tracking server.
- Stop both services before switching versions. Ensure only one process runs training or restoration at a time. History records keep their original model version.
