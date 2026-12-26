import os
import uuid

import pytest
from fastapi.testclient import TestClient

from src.api import app

HOME = dict(location="Whitefield", total_sqft=1350, bhk=3, bath=2, balcony=1)


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_URL"), reason="Set TEST_POSTGRES_URL for isolated PostgreSQL"
)
def test_postgres(monkeypatch):
    # Use only a disposable test database.
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_POSTGRES_URL"])
    monkeypatch.setenv("API_KEY", "")
    session = {"X-Session-ID": uuid.uuid4().hex}
    with TestClient(app) as test:
        assert test.get("/health").json()["database"] == "postgresql"
        assert test.post("/predict", headers=session, json=HOME).status_code == 200
        assert (
            test.post(
                "/batch-predict", headers=session, json={"properties": [HOME, HOME]}
            ).status_code
            == 200
        )
        assert len(test.get("/prediction-history", headers=session).json()) == 3
        assert test.get("/monitor", headers=session).json()["observations"] == 3
