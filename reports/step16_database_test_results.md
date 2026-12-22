# Step 16 | Database test results

21 December 2026 · GNSS FastAPI backend · Python 3.12.10 · pytest 9.2.0

## Results by engine

**Live PostgreSQL verification pending.** Local setup and the restricted login check succeeded. This execution session received Windows socket error 10013 before it could connect to PostgreSQL. FastAPI reads, writes, rollback, replay and restart on PostgreSQL still require the isolated host verification. The SQLite results are independent.

The complete backend suite passed **22 of 22 tests** in 93.38 seconds, with zero failures, errors or skips. It used isolated SQLite databases and simulated outages. The standalone health test and the prior two suites also passed together in a separate 15-test run. The PostgreSQL verification is a separate integration check and is excluded from the pytest total.

| Test file | Passed | Coverage |
| --- | ---: | --- |
| `test_health.py` | 1 | Synchronous TestClient and legacy health response |
| `test_step13_pipeline.py` | 8 | Endpoint compatibility, errors, feature parity, reproducibility and file hashes |
| `test_step15_reliability.py` | 6 | Missing features, road taxonomy, 20,000-epoch input, shared HMM, dashboard and protected hashes |
| `test_step16_database.py` | 7 | Replay, rollback, persistence, fallback, both protected database paths, redaction and connection loss |

The installed Starlette version issued one deprecation warning for the HTTPX TestClient adapter. The Windows execution session cannot use Python's local socket pair for asyncio. A test-process-only event loop used a threading event to wake the in-process TestClient. The application, storage queries and test assertions ran unchanged. No network server was started for these tests.

## Verified record counts

The following counts were read from the final test databases. They show committed rows remaining after retries and rollback tests, excluding failed inserts. Each suite used a different temporary file.

| SQLite suite | Trajectories | Runs | Classification points |
| --- | ---: | ---: | ---: |
| Step 13 | 4 | 5 | 685 |
| Step 15 | 2 | 6 | 6,756 |
| Step 16 | 2 | 3 | 93 |
| **Total** | **8** | **14** | **7,534** |

The standalone health and two fallback test databases were empty. All six test databases passed SQLite integrity checks, with no foreign key violations or repeated run/epoch pairs.

### Step 16 transaction checks

- The sample loader stored 300 epochs under the same ID twice. A separate JSON upload created the second trajectory. Processing the first trajectory twice returned the same three run IDs with 31 ordered anchors per tier.
- A duplicate epoch in a later tier caused a unique-key error. The earlier tier and processed flag rolled back. A second failed transaction replacing a committed run preserved the previous run and points.
- A fresh FastAPI lifespan and a new SQLAlchemy pool reopened the same database. Counts and the SHA-256 of all three tables in primary-key order matched before and after both failures and the restart. The SQLite digest for this run was `5de211a67a94d5a1f4d22482b0ae8828402ae3109d58abde1a9566d048d69bca`. Timestamps make this a within-run comparison.
- The restart test covers application restart. It does not restart the PostgreSQL Windows service.
- Missing credentials and simulated connection failure stopped startup when fallback was disabled. Explicit opt-in selected the separate SQLite file. An unavailable live connection changed the availability and connection flags. Tests checked masking with special characters and prevented writes to both existing SQLite paths.

## Endpoint coverage

| Method | Routes exercised |
| --- | --- |
| GET | `/`, `/health`, `/api/v1/health`, `/api/models`, `/api/samples`, `/api/trajectories`, `/api/results/{trajectory_id}`, `/api/classification-summary` |
| POST | `/api/samples/load/{trajectory_id}`, `/api/upload-gnss`, `/api/process-trajectory` |
| GET documentation | `/docs`, `/redoc`, `/openapi.json`, `/docs/oauth2-redirect` |

## Existing databases and protected files

Both original databases were opened with read-only, immutable SQLite connections. Their contents remained unchanged. Each passed integrity and foreign-key checks and had zero duplicate run/epoch groups. The 20 protected Step 15 SHA-256 references all matched, including the frozen models, labels, datasets, validation database and reports.

| File | Trajectories / runs / points | SHA-256 before and after |
| --- | --- | --- |
| `gnss_app_local.db` | 4 / 6 / 1,506 | `841d2129664dd179827409a744dd3b5de93ddd3eff4fab7193ca4e26edce8867` |
| `step14_full_validation.db` | 4 / 12 / 91,875 | `c2daa68130db29a41b09caad4973a8fcb6aa45289316bc0d89a5e8886717a40d` |

## Reproduction on the Windows host

Run the normal backend suite from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pytest -q backend/tests
```

For the live PostgreSQL check, run the following in the local administrator psql session.

```sql
\i E:/GNSS/backend/sql/step16_verify.psql
```

The script creates a separate schema, applies the project SQL and grants the application role access only to perform its normal operations. The Python verifier checks the public tables and privileges, runs the endpoint and persistence checks in the isolated schema, and compares public counts. The psql script drops the newly created schema after the Python process returns. Check for both a PASS status and successful cleanup. The password-free result is saved in `cache/step16_postgresql_result.json`.
