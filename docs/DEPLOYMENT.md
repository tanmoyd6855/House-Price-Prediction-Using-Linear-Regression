# Running the services

## Local containers with PostgreSQL

Use Docker Desktop with Linux containers and Compose v2, or Docker Engine with Compose. The provided image uses 64-bit Linux, Python 3.12 and CPU inference. Its serving files contain the fitted pipeline, reports, UI and API. The original dataset and notebook stay outside the image.

1. In the extracted folder copy `.env.example` to `.env` if you do not already have a configuration file.
2. Before the first start, set `POSTGRES_PASSWORD` to a long random URL-safe value. Both Compose services use it. Set a separate `API_KEY` if desired. Avoid committing `.env`. Local demo defaults are for loopback-only use.
3. Run these commands in PowerShell with Docker running.

```powershell
docker compose config --quiet
docker compose up --build --detach --wait
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
Start-Process http://127.0.0.1:8501
```

The database starts first, the API follows the database readiness check, and the dashboard follows the API check. Only the UI and API bind to host loopback. Compose uses a named volume for database history. Use `docker compose logs --tail 80 api dashboard db` to investigate startup. Use `docker compose down` to stop the stack and keep the data. Changing the environment password after database initialization also requires updating the database credentials.

To use a local PostgreSQL installation without Docker, create an empty database with a dedicated user, set `DATABASE_URL` in `.env` and use the normal local launcher. The UI can use SQLite without an additional database process.

## Optional cloud demo on Railway

Railway is one low-cost option for a short-lived portfolio demonstration. Check the [current pricing](https://docs.railway.com/pricing) and set spending alerts before provisioning. Running three services and loading the model or SHAP can exceed small instance limits. The ZIP has no cloud credentials. No deployment or publication was performed.

1. Create a private Git repository with the project **contents at its root** when ready. Confirm the active model, reports, `.streamlit` folder and Dockerfile are tracked. Keep secrets, real client history and virtual environments out of Git.
2. Create a Railway project and add [PostgreSQL](https://docs.railway.com/databases/postgresql). Create two services from the same repository named `api` and `dashboard`. The root [Dockerfile](https://docs.railway.com/builds/dockerfiles) is shared. Leave the start command at its image default.
3. Set the variables below, using the platform's variable reference picker for database credentials. Select a strong shared API key. Keep the API and database on [private networking](https://docs.railway.com/networking/private-networking).
4. Check API readiness at `/health` and dashboard readiness at `/_stcore/health`. Verify the private hostname and API port match the service names and variables. For an IPv6-only deployment configure an IPv6-capable listener in `scripts/serve.py` first.
5. For a shared demo, add an access gate, request limits and a data-retention policy. Then create a [domain](https://docs.railway.com/networking/public-networking) for the dashboard service only. Confirm the example estimate, batch download and history. Review resource usage, rotate any exposed secrets and stop the demo when finished.

| Variable | API | Dashboard |
|---|---|---|
| `SERVICE` | `api` | `dashboard` |
| `PORT` | `8000` | `8501` |
| `DATABASE_URL` | Private database URL reference | Omit |
| `API_URL` | Omit | `http://api.railway.internal:8000` |
| `API_KEY` | Private shared secret | Same secret, server-side only |

A shared API key protects service calls. It does not authenticate dashboard visitors. Keep this as a private demo until you add user identity, authorization and privacy controls. Avoid exposing the database or Swagger UI publicly. The model file is loaded at process startup. Retrain offline, review the reports and rebuild both images to roll out an approved version.

## Continuous integration

[The workflow](../.github/workflows/test.yml) is configured for pushes and pull requests. It installs packages on a Windows Python 3.9 runner and a Linux Python 3.12 runner, checks dependencies, runs pytest and verifies service startup. The Windows job also calls the launcher in check mode. The Linux job also performs a reduced retraining run in the disposable checkout. A separate job uses a temporary PostgreSQL database and starts the Compose stack to check both health endpoints.

For a manual PostgreSQL integration test, set `TEST_POSTGRES_URL` to a **disposable** database. The test creates a table and inserts rows. It does not touch your normal database unless you point it there.

```powershell
.\.nivasa\env\Scripts\python.exe -m pytest -q tests\test_postgres.py
```

The configuration has been validated locally. A successful hosted run or Docker build is not claimed.
