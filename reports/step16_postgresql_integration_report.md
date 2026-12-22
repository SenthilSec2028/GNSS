# Step 16 | PostgreSQL 18 integration

**DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD**

21 December 2026 · FastAPI · SQLAlchemy · psycopg 3.3.10

## Outcome

**Live PostgreSQL verification pending.** Local setup and the restricted login check succeeded. This execution session received Windows socket error 10013 before it could connect to PostgreSQL. FastAPI reads, writes, rollback, replay and restart on PostgreSQL still require the isolated host verification. The SQLite results are independent.

The Windows session connected through psql 18.7 and committed the schema and grants. The setup helper writes the local configuration only after signing in through psycopg and selecting from all three application tables. The configuration is present and points at the intended database. No password or connection string is included here.

| Setting | Value |
| --- | --- |
| Database | `gnss_map_matching` |
| Schema | `public` |
| Primary engine | PostgreSQL on Windows, loopback port 5432 |
| Runtime identity | Dedicated login, separate from the schema owner |
| SQLite fallback | Opt-in at startup, currently disabled |
| Migration | None. The SQLite histories remain separate. |

## Schema and access

| Object | Required operations | Data integrity |
| --- | --- | --- |
| `gnss_trajectories` | SELECT, INSERT, UPDATE | Primary key on trajectory ID. Stores epoch metadata and JSONB. |
| `gnss_processing_runs` | SELECT, INSERT, DELETE | Primary key on run ID and foreign key to the trajectory. |
| `gnss_classification_points` | SELECT, INSERT, DELETE | Foreign keys to run and trajectory. Unique pair of run ID and epoch index. |
| `gnss_classification_points_id_seq` | USAGE | Generates point identifiers. |

The administrator owns the schema objects. The application has CONNECT and schema USAGE, with no superuser, role creation, database creation, replication, bypass-RLS or schema creation privileges granted. Startup checks all mapped columns with zero-row reads. Only the administrator applies schema changes. An offline comparison matched the names of all 61 mapped columns, including five JSONB fields and one BIGSERIAL key.

## Application behavior

- `backend/app/config.py` reads credentials from environment variables or the local ignored `.env`. Secret values are masked in settings and SQLAlchemy receives a structured URL. SQL parameters are hidden in database errors.
- `backend/app/core/storage.py` stores the requested tiers and processed flag in one transaction. A failed batch reverses the whole operation, including replacement of any previous run. Per-trajectory locking serializes PostgreSQL run writes.
- `backend/app/services/pipeline_service.py` derives the run ID from the trajectory, model artifacts, options, context and predictions. Exact replays reuse a run ID. Processing timestamps and timings can change. The frozen model files and inference rules were left intact.
- `GET /health` retains the existing `db.storage_backend`, `db.postgresql_connected` and `db.connection_note` fields. The additional `db.available` flag reports a live query. An outage after startup reports `degraded` and keeps the selected backend. Application shutdown disposes of the connection pool.
- Trajectories over 15,000 epochs continue to use CSV files with a JSON preview. PostgreSQL uses a separate cache directory under `data/runtime/postgresql/trajectories`. Back up that directory with the database when it contains uploads.

## Operations

From the project root in PowerShell, start the application with the project environment.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Check `GET /health` for `storage_backend = postgresql`, `postgresql_connected = true` and `available = true`. If startup checks fail with fallback disabled, the app stops before accepting writes. To use a separate local fallback intentionally, set `ALLOW_SQLITE_FALLBACK=true` and restart. The configured fallback file is `data/runtime/gnss_step16_fallback.db`. The two protected SQLite paths are rejected as writable targets. Fallback writes are never synchronized automatically.

The one-time setup is already complete. Do not rerun `step16_setup.psql` on this database. The verification command and exact results appear in `step16_database_test_results.md`.

## Preservation and scope

The existing application SQLite database holds 4 trajectories, 6 runs and 1,506 classification points. Those records remain in SQLite. No records were imported or overwritten. The Step 14 database, original data, human labels, reports and frozen models passed their checksum checks. Step 17 has not started.
