import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.inference import Property, as_frame
from src.models.core import predict

HOME = dict(location="Whitefield", total_sqft=1350, bhk=3, bath=2, balcony=1)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DATABASE_URL", "")
        mp.setenv("SQLITE_PATH", str(tmp_path_factory.mktemp("test") / "history.sqlite3"))
        mp.setenv("API_KEY", "")
        with TestClient(app) as test:
            yield test


def test_startup(client):
    assert client.get("/health").json()["database"] == "sqlite"
    assert client.get("/docs").status_code == 200
    assert "/batch-predict" in client.get("/openapi.json").json()["paths"]
    assert len(client.get("/model-info").json()["comparison"]) == 5
    assert all(r["listings"] >= 5 for r in client.get("/market").json())


def test_parity_and_explanation(client):
    value = client.post("/predict", json=HOME).json()
    point = predict(app.state.model, as_frame([Property(**HOME)]))[0]
    assert value["price_lakh"] == round(point, 2)
    assert value["lower_lakh"] <= value["price_lakh"] <= value["upper_lakh"]
    assert value["price_inr"] == round(point * 100000)
    why = client.post("/explain", json=HOME).json()
    assert why["base_lakh"] + sum(why["effects_lakh"].values()) == pytest.approx(point, abs=0.01)


def test_missing_and_unseen(client):
    result = client.post(
        "/preview", json=dict(location="A New Locality", total_sqft=1000, bhk=2)
    ).json()
    assert result["location_records"] == 0 and result["warnings"]
    assert result["price_lakh"] > 0


@pytest.mark.parametrize(
    "change",
    [
        dict(total_sqft=0),
        dict(total_sqft=440, bhk=5),
        dict(bhk=True),
        dict(bath=-1),
        dict(location="   "),
        dict(location="=cmd"),
        dict(price_per_sqft=6000),
        dict(price=50),
        dict(area_type="Carport"),
        dict(balcony=4),
    ],
)
def test_bad_property(client, change):
    assert client.post("/predict", json={**HOME, **change}).status_code == 422


def test_isolation_and_atomic_batch(client):
    session = {"X-Session-ID": "client-A"}
    for batch in [[], [HOME] * 201, [HOME, {**HOME, "bhk": 0}]]:
        assert (
            client.post("/batch-predict", headers=session, json={"properties": batch}).status_code
            == 422
        )
    assert client.get("/prediction-history", headers=session).json() == []
    result = client.post(
        "/batch-predict",
        headers=session,
        json={"properties": [HOME, dict(HOME, location="Hebbal")]},
    )
    assert result.json()["count"] == 2
    rows = client.get("/prediction-history", headers=session).json()
    assert rows[0]["property"]["location"] == "Hebbal" and rows[0]["id"] > rows[1]["id"]
    assert client.get("/prediction-history", headers={"X-Session-ID": "client-B"}).json() == []


def test_alert(client):
    session = {"X-Session-ID": "shifted"}
    assert client.get("/monitor", headers=session).json()["status"] == "collecting"
    client.post("/batch-predict", headers=session, json={"properties": [HOME] * 30})
    assert client.get("/monitor", headers=session).json()["status"] == "review"


def test_auth(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "example-test-only")
    assert client.get("/model-info").status_code == 401
    assert client.get("/model-info", headers={"X-API-Key": "example-test-only"}).status_code == 200


def test_database_failure(client, monkeypatch):
    import sqlite3

    def broken(*args):
        raise sqlite3.OperationalError("private internal detail")

    monkeypatch.setattr(app.state.storage, "append", broken)
    r = client.post("/predict", json=HOME)
    assert r.status_code == 503 and "private internal detail" not in r.text
