"""Backend fixtures. The default test client cannot write to a live database."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("GNSS_TEST_SQLITE_PATH", str(tmp_path / "health.db"))
    with TestClient(app) as test_client:
        yield test_client
