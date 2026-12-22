"""Shared persistence checks. PostgreSQL is only exercised by step16_verify.psql."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import traceback

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from pydantic import SecretStr
from sqlalchemy.exc import IntegrityError, OperationalError

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "backend"))

from app.config import Settings, settings
from app.core.storage import AppBase, AppRepository, PROTECTED_SQLITE
from app.main import app


def counts(repo):
    with repo.engine.connect() as conn:
        return {t.name: conn.scalar(select(func.count()).select_from(t))
                for t in AppBase.metadata.sorted_tables}


def checksum(repo):
    digest = hashlib.sha256()
    with repo.engine.connect() as conn:
        for table in AppBase.metadata.sorted_tables:
            rows = conn.execute(select(table).order_by(*table.primary_key.columns))
            for row in rows:
                digest.update(json.dumps(dict(row._mapping), sort_keys=True, default=str).encode())
    return digest.hexdigest()


def verify_database(backend, schema=None):
    # Fail closed if the caller did not isolate this run before FastAPI startup.
    with TestClient(app) as client:
        repo = app.state.repo
        assert repo.storage_backend == backend
        if schema:
            with repo.engine.connect() as conn:
                assert conn.scalar(text("SELECT current_schema()")) == schema
        assert sum(counts(repo).values()) == 0
        health = client.get("/health").json()
        assert health["status"] == "healthy"
        assert health["db"]["storage_backend"] == backend
        assert health["db"]["postgresql_connected"] == (backend == "postgresql")
        for url in ("/", "/api/v1/health", "/api/models", "/api/samples",
                    "/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
            assert client.get(url).status_code == 200, url
        tid = "step16_sample"
        for _ in range(2):
            loaded = client.post("/api/samples/load/trajectory_01",
                                 params={"custom_id": tid, "max_epochs": 300})
            assert loaded.status_code == 200 and loaded.json()["point_count"] == 300
        raw = repo.get_trajectory(tid)["raw_points"]
        upload = client.post("/api/upload-gnss", json={"trajectory_id": "step16_json", "points": raw})
        assert upload.status_code == 200
        assert len(client.get("/api/trajectories").json()["trajectories"]) == 2
        ids = []
        for _ in range(2):
            result = client.post("/api/process-trajectory",
                                 json={"trajectory_id": tid, "compare_all_models": True})
            assert result.status_code == 200
            body = result.json()
            ids.append({k: v["run_id"] for k, v in body["comparison_by_tier"].items()})
            assert len(ids[-1]) == 3
            assert counts(repo) == {"gnss_trajectories": 2, "gnss_processing_runs": 3,
                                    "gnss_classification_points": 93}
        assert ids[0] == ids[1]
        assert client.get("/api/classification-summary").json()["total_unique_runs"] == 3
        for tier in ids[0]:
            read = client.get(f"/api/results/{tid}", params={"model_tier": tier}).json()
            assert read["latest_run"]["run_id"] == ids[0][tier]
            assert len(read["points"]) == 31
        before = checksum(repo)
        # A duplicate epoch in the second tier must undo the first tier and its processed flag.
        outputs = repo.get_latest_results(tid, model_tier="primary")
        with repo.engine.connect() as conn:
            table = AppBase.metadata.tables["gnss_processing_runs"]
            meta = dict(conn.execute(select(table).where(table.c.run_id == ids[0]["primary"])).mappings().one())
        points = [dict(p, trajectory_id="step16_json") for p in outputs["points"]]
        first = dict(meta, trajectory_id="step16_json", run_id="new_run")
        duplicate = [*points[:-1], points[0]]
        with pytest.raises(IntegrityError):
            repo.save_runs([(first, points), (dict(first, run_id="bad_run"), duplicate)], batch_size=10)
        assert not repo.get_trajectory("step16_json")["is_processed"]
        assert checksum(repo) == before
        # Failure while replacing a run must preserve that run's original points and metadata.
        with pytest.raises(IntegrityError):
            repo.save_run(meta, [dict(p, trajectory_id=tid) for p in duplicate], batch_size=10)
        assert checksum(repo) == before
        totals = counts(repo)
    with TestClient(app) as restarted:
        fresh = app.state.repo
        assert fresh is not repo and fresh.storage_backend == backend
        assert counts(fresh) == totals and checksum(fresh) == before
        assert restarted.get(f"/api/results/{tid}").json()["is_processed"]
    return {"counts": totals, "sha256": before, "backend": backend,
            "replay": "passed", "rollback": "passed", "app_restart": "passed",
            "application_routes": 11, "documentation_routes": 4}


def test_step16_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("GNSS_TEST_SQLITE_PATH", str(tmp_path / "step16.db"))
    print(verify_database("sqlite_test"))


def test_fallback_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "POSTGRES_PASSWORD", None)
    path = tmp_path / "fallback.db"
    monkeypatch.setattr(settings, "SQLITE_FALLBACK_PATH", str(path))
    monkeypatch.setattr(settings, "ALLOW_SQLITE_FALLBACK", False)
    with pytest.raises(RuntimeError, match="disabled"):
        AppRepository()
    assert not path.exists()
    monkeypatch.setattr(settings, "ALLOW_SQLITE_FALLBACK", True)
    repo = AppRepository()
    try:
        status = repo.db_status()
        assert status["storage_backend"] == "sqlite_fallback"
        assert status["available"] and not status["postgresql_connected"]
    finally:
        repo.close()


@pytest.mark.parametrize("path", PROTECTED_SQLITE)
def test_protected_sqlite_rejected(path):
    with pytest.raises(ValueError, match="Protected"):
        AppRepository(path)


def test_credential_redaction_and_special_characters():
    value = secrets.token_urlsafe(22) + "/@%?#:"
    config = Settings(_env_file=None, POSTGRES_PASSWORD=value)
    url = config.SYNC_POSTGRES_URL
    assert url.password == value
    assert value not in str(url) and value not in repr(config)
    assert value not in config.model_dump_json()


def test_unavailable_postgres_falls_back_only_when_enabled(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from sqlalchemy import create_engine as real_create_engine

    marker = secrets.token_urlsafe(24)
    engine = Mock()
    engine.connect.side_effect = OperationalError("connect", None, Exception(marker))
    monkeypatch.setattr("app.core.storage.create_engine",
                        lambda url, **kw: engine if url.get_backend_name() == "postgresql"
                        else real_create_engine(url, **kw))

    monkeypatch.setattr(settings, "POSTGRES_PASSWORD", SecretStr(marker))
    monkeypatch.setattr(settings, "SQLITE_FALLBACK_PATH", str(tmp_path / "outage.db"))
    monkeypatch.setattr(settings, "ALLOW_SQLITE_FALLBACK", False)
    with pytest.raises(RuntimeError) as failure:
        AppRepository()
    assert marker not in str(failure.value)
    monkeypatch.setattr(settings, "ALLOW_SQLITE_FALLBACK", True)
    repo = AppRepository()
    try:
        status = repo.db_status()
        assert marker not in str(status)
        assert status["storage_backend"] == "sqlite_fallback"
        assert not status["postgresql_connected"]
        assert engine.dispose.call_count == 2
    finally:
        repo.close()


def test_health_detects_lost_connection():
    from unittest.mock import Mock

    repo = AppRepository.__new__(AppRepository)
    repo.engine = Mock()
    repo.storage_backend = "postgresql"
    repo.connection_note = "Connected"
    repo.engine.connect.side_effect = OperationalError("connect", None, Exception())
    status = repo.db_status()
    assert not status["available"] and not status["postgresql_connected"]
    assert status["storage_backend"] == "postgresql"
    assert status["connection_note"] == "Storage unavailable."


def verify_postgres():
    schema = os.environ.get("GNSS_STEP16_SCHEMA", "")
    if not __debug__ or not re.fullmatch(r"gnss_step16_[0-9]+_[0-9]+", schema):
        raise RuntimeError("Launch with step16_verify.psql")
    os.environ.pop("GNSS_TEST_SQLITE_PATH", None)
    os.environ["PGOPTIONS"] = "-csearch_path=public"
    settings.ALLOW_SQLITE_FALLBACK = False
    primary = AppRepository()
    try:
        with primary.engine.connect() as conn:
            assert conn.scalar(text("SELECT current_database() = 'gnss_map_matching' AND current_user = 'gnss_user'"))
            version = conn.scalar(text("SHOW server_version"))
            assert version.startswith("18.")
            assert conn.scalar(text("""SELECT NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication
                OR rolbypassrls OR has_schema_privilege('public','CREATE')
                OR has_database_privilege(current_database(), 'CREATE'))
                FROM pg_roles WHERE rolname = current_user"""))
            for table in AppBase.metadata.sorted_tables:
                for perm in ("SELECT", "INSERT", "UPDATE" if table.name == "gnss_trajectories" else "DELETE"):
                    assert conn.scalar(text("SELECT has_table_privilege(:name, :perm)"),
                                       {"name": table.name, "perm": perm})
            assert conn.scalar(text("SELECT has_sequence_privilege('gnss_classification_points_id_seq','USAGE')"))
        original = counts(primary)
        os.environ["PGOPTIONS"] = "-csearch_path=" + schema
        results = verify_database("postgresql", schema)
        assert original == counts(primary)
        return dict(results, status="PASS", version=version, public_counts=original)
    finally:
        primary.close()


if __name__ == "__main__":
    try:
        report = verify_postgres()
    except Exception as exc:
        # Never log exception strings, connection URLs, query parameters or input data.
        report = {"status": "FAIL", "error": type(exc).__name__,
                  "frames": [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)]}
        cause = getattr(exc, "orig", None)
        if cause is not None:
            report["sqlstate"] = getattr(cause, "sqlstate", None)
    (ROOT / "cache").mkdir(exist_ok=True)
    (ROOT / "cache/step16_postgresql_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("STEP 16", report)
    sys.exit(0 if report["status"] == "PASS" else 1)
